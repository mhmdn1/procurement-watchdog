"""
scorer.py
---------
Combines red-flag columns produced by red_flags.py into a single composite
risk score (0-100) per tender, assigns a risk tier, and generates a
human-readable summary of which flags fired.

Weights (sum = 100, so the raw weighted sum IS the 0-100 score):
    flag_single_bid     35 pts  Strongest empirical signal.
    flag_repeat_winner  25 pts  Structural capture (CPV 66xx excluded).
    flag_abnormal_price 20 pts  Price outlier within CPV category.
    flag_price_mismatch 20 pts  Award value > 2x lowest bid (raised from 15;
                                freed from flag_missing_docs removal).

flag_missing_docs is still computed (for watchlist export) but is NOT scored --
it fired on 60,585 pre-award tenders (no docs expected) and only 70 genuine cases.

Risk tiers:
    HIGH    score >= 50   Two or more medium-weight flags, or single_bid + any other
    MEDIUM  score 25-49   One significant flag or two minor flags
    LOW     score <  25   Clean or only the noisy missing_docs flag
"""

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Points per flag (values sum to 100 so score is already on a 0-100 scale)
FLAG_WEIGHTS: dict[str, int] = {
    "flag_single_bid":     35,
    "flag_repeat_winner":  25,
    "flag_abnormal_price": 20,
    "flag_price_mismatch": 20,
}

MAX_SCORE: int = sum(FLAG_WEIGHTS.values())  # 100

# Human-readable short labels used in the flags_triggered string
FLAG_LABELS: dict[str, str] = {
    "flag_single_bid":     "single_bid",
    "flag_repeat_winner":  "repeat_winner",
    "flag_abnormal_price": "abnormal_price",
    "flag_price_mismatch": "price_mismatch",
}

# Risk tier thresholds
TIER_HIGH:   int = 50
TIER_MEDIUM: int = 25


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score every tender on a 0-100 risk scale and return the DataFrame sorted
    highest-risk first.

    Steps
    -----
    1. Resolve *effective* flag values:
       - All flags: NaN treated as False (un-flagged).
       - flag_missing_docs: only counts for awarded tenders (award_count > 0),
         because pre-award tenders legitimately have no notice documents yet.

    2. Compute risk_score = weighted sum of effective flags (0-100).

    3. Classify into risk_level: HIGH / MEDIUM / LOW.

    4. Build flags_triggered: comma-separated readable names of fired flags,
       e.g. "single_bid, repeat_winner".

    5. Sort by risk_score descending and reset the index.

    Columns added
    -------------
        risk_score      float   0-100 composite score
        risk_level      str     HIGH / MEDIUM / LOW
        flags_triggered str     e.g. "single_bid, abnormal_price"

    Args:
        df: DataFrame from apply_red_flags() containing flag_* boolean columns.

    Returns:
        The same DataFrame with three new columns, sorted by risk_score desc.
    """
    df = df.copy()

    # ── 1. Effective flag resolution ──────────────────────────────────────
    # Build a dict of {col -> boolean Series} representing whether each flag
    # *counts* for scoring purposes on each row.
    effective: dict[str, pd.Series] = {}

    for col in FLAG_WEIGHTS:
        if col not in df.columns:
            log.debug("scorer: flag column '%s' not found -- treated as False", col)
            effective[col] = pd.Series(False, index=df.index)
            continue

        flag = df[col].fillna(False).astype(bool)
        effective[col] = flag

    # ── 2. Risk score (0-100) ─────────────────────────────────────────────
    score = pd.Series(0.0, index=df.index)
    for col, weight in FLAG_WEIGHTS.items():
        score += effective[col].astype(float) * weight

    df["risk_score"] = score.clip(0, MAX_SCORE)

    # ── 3. Risk tier ──────────────────────────────────────────────────────
    conditions = [
        df["risk_score"] >= TIER_HIGH,
        df["risk_score"] >= TIER_MEDIUM,
    ]
    df["risk_level"] = np.select(conditions, ["HIGH", "MEDIUM"], default="LOW")

    # ── 4. flags_triggered readable string ────────────────────────────────
    # Build one boolean column per flag then join the labels row-wise.
    label_cols: list[pd.Series] = []
    for col, label in FLAG_LABELS.items():
        # Map True -> label string, False -> empty string
        label_cols.append(effective[col].map({True: label, False: ""}))

    label_df = pd.concat(label_cols, axis=1)
    label_df.columns = list(FLAG_LABELS.keys())

    df["flags_triggered"] = label_df.apply(
        lambda row: ", ".join(v for v in row if v),
        axis=1,
    )

    # ── 5. Sort descending ────────────────────────────────────────────────
    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)

    # ── 6. Summary ────────────────────────────────────────────────────────
    _print_score_summary(df, effective)

    return df


def _print_score_summary(df: pd.DataFrame, effective: dict[str, pd.Series]) -> None:
    """Print a concise risk-score distribution summary to stdout."""
    n_total  = len(df)
    n_high   = int((df["risk_level"] == "HIGH").sum())
    n_medium = int((df["risk_level"] == "MEDIUM").sum())
    n_low    = int((df["risk_level"] == "LOW").sum())

    def pct(n: int) -> str:
        return f"{n / n_total * 100:.1f}%" if n_total else "0.0%"

    print("\n" + "=" * 62)
    print("  RISK SCORE SUMMARY")
    print("=" * 62)
    print(f"  Total tenders scored : {n_total:,}")
    print(f"  Score range          : {df['risk_score'].min():.0f} - {df['risk_score'].max():.0f}")
    print(f"  Mean / Median score  : {df['risk_score'].mean():.1f} / {df['risk_score'].median():.1f}")
    print()
    print(f"  {'Tier':<10}  {'Count':>8}  {'%':>7}  {'Bar (each # = 2%)'}")
    print("  " + "-" * 54)

    for tier, n in [("HIGH", n_high), ("MEDIUM", n_medium), ("LOW", n_low)]:
        p = n / n_total * 100 if n_total else 0.0
        bar = "#" * int(p / 2) + "." * (50 - int(p / 2))
        print(f"  {tier:<10}  {n:>8,}  {p:>6.1f}%  [{bar}]")

    print()
    print("  Flag contribution (effective hits, post award_count filter):")
    print(f"  {'Flag':<20}  {'Hits':>8}  {'% of total':>10}")
    print("  " + "-" * 44)
    for col, label in FLAG_LABELS.items():
        if col in effective:
            n_hit = int(effective[col].sum())
            print(f"  {label:<20}  {n_hit:>8,}  {pct(n_hit):>10}")

    print()
    print("  Top 5 highest-risk tenders:")
    print("  " + "-" * 62)
    top_cols = [c for c in ["buyer_name", "supplier_names", "risk_score",
                             "risk_level", "flags_triggered"] if c in df.columns]
    for _, row in df[top_cols].head(5).iterrows():
        buyer = str(row.get("buyer_name", ""))[:35]
        score = row.get("risk_score", 0)
        level = row.get("risk_level", "")
        flags = row.get("flags_triggered", "")
        print(f"  [{level:^6}] {score:>5.0f} pts  {buyer:<35}  {flags}")

    print("=" * 62 + "\n")


# ---------------------------------------------------------------------------
# Backward-compatible wrapper (called by main.py)
# ---------------------------------------------------------------------------

def compute_scores(df: pd.DataFrame, source: str = "ocds") -> pd.DataFrame:
    """
    Wrapper around calculate_risk_score() for compatibility with main.py.

    Calls calculate_risk_score() and additionally maps the new column names
    to the names report.py expects:
        risk_score  -> risk_score_final  (kept alongside new name)
        risk_level  -> risk_tier         (kept alongside new name)
    """
    result = calculate_risk_score(df)

    # Alias columns so report.py keeps working unchanged
    result["risk_score_final"] = result["risk_score"]
    result["risk_tier"]        = result["risk_level"]

    return result
