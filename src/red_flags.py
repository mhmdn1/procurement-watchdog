"""
red_flags.py
------------
Rules engine for procurement corruption detection.

Each public function accepts a DataFrame (as produced by pipeline.py) and
returns it with one or more new columns appended.  Columns added:

    flag_single_bid         bool   Only 1 unique bidder on the tender
    repeat_winner_count     int    Number of contracts won by this supplier
    flag_repeat_winner      bool   Supplier won > threshold contracts
    price_vs_median_ratio   float  award_value / CPV-category median
    flag_abnormal_price     bool   Price > multiplier x CPV-category median
    flag_missing_docs       bool   No awardNotice document found
    flag_price_mismatch     bool   Award value > multiplier x lowest bid

Column sources (OCDS pipeline.py output):
    tenderer_count          unique tenderers per tender
    bid_count               bid records per tender
    supplier_ids            pipe-separated winning supplier ID hashes
    supplier_names          pipe-separated winning supplier display names
    award_value_amount      sum of numeric award values per tender
    tender_primary_cpv      first CPV code on the tender
    has_award_notice        True if an awardNotice document URL exists
    lowest_bid_amount       minimum bid value submitted
"""

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal print helper
# ---------------------------------------------------------------------------

def _report(flag_col: str, n_flagged: int, total: int, description: str) -> None:
    """Print a one-line flag summary to stdout."""
    pct = n_flagged / total * 100 if total else 0.0
    print(f"  [{flag_col}]  {n_flagged:>7,} / {total:,} tenders flagged"
          f"  ({pct:.1f}%)  -- {description}")


# ---------------------------------------------------------------------------
# 1. Single-bid flag
# ---------------------------------------------------------------------------

def flag_single_bid(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag tenders where the number of unique bidders is exactly 1.

    Uses `tenderer_count` (unique tenderer IDs from bids_details_tenderers)
    as the primary source.  Falls back to `bid_count` (raw bid record count)
    when tenderer_count is NaN.  Rows where both are NaN are left False.

    Adds column:
        flag_single_bid  bool
    """
    df = df.copy()

    # OCDS: tenderer_count / bid_count
    # GPPD: lot_bidscount (lot-level, preferred) -> tender_recordedbidscount (tender-level fallback)
    count = _coalesce(df, "tenderer_count", "bid_count", "lot_bidscount", "tender_recordedbidscount")

    # Only flag when a confirmed award value exists (> 0).
    # Rows with no award_value are open/cancelled/framework tenders -- not reliable signal.
    val_col = next((c for c in ["award_value_amount", "tender_finalprice"] if c in df.columns), None)
    if val_col is not None:
        has_award = df[val_col].notna() & (df[val_col] > 0)
        df["flag_single_bid"] = (count == 1) & has_award
    else:
        df["flag_single_bid"] = (count == 1)

    _report("flag_single_bid", int(df["flag_single_bid"].sum()),
            len(df), "unique bidder count == 1 AND award value confirmed")
    return df


# ---------------------------------------------------------------------------
# 2. Repeat-winner flag
# ---------------------------------------------------------------------------

def flag_repeat_winner(df: pd.DataFrame, threshold: int = 10) -> pd.DataFrame:
    """
    Flag tenders won by a supplier that appears as a winner more than
    `threshold` times in this dataset.

    Supplier identity is taken from `supplier_ids` (stable hash IDs from
    pipeline.py); the first ID in a pipe-separated list is used so that
    joint-venture rows are attributed to the lead supplier.
    Falls back to `supplier_names` if `supplier_ids` is absent.

    Adds columns:
        repeat_winner_count  int    Number of wins recorded for this supplier
        flag_repeat_winner   bool   repeat_winner_count > threshold
    """
    df = df.copy()

    # OCDS: supplier_ids / supplier_names   GPPD: bidder_masterid / bidder_name
    if "supplier_ids" in df.columns:
        id_series = df["supplier_ids"].str.split("|").str[0].str.strip()
    elif "supplier_names" in df.columns:
        id_series = df["supplier_names"].str.split("|").str[0].str.strip()
    elif "bidder_masterid" in df.columns:
        id_series = df["bidder_masterid"].astype(str).str.strip()
    elif "bidder_name" in df.columns:
        id_series = df["bidder_name"].astype(str).str.strip()
    else:
        log.warning("flag_repeat_winner: no supplier/bidder identity column -- skipping")
        df["repeat_winner_count"] = 0
        df["flag_repeat_winner"] = False
        _report("flag_repeat_winner", 0, len(df), f"supplier wins > {threshold}")
        return df

    # Count wins per supplier across the whole dataset
    win_counts = id_series.value_counts()

    # Map count back to each row; rows with no supplier get 0
    df["repeat_winner_count"] = (
        id_series.map(win_counts).fillna(0).astype(int)
    )
    df["flag_repeat_winner"] = (
        (df["repeat_winner_count"] > threshold) & id_series.notna()
    )

    # Exclude financial/insurance services (CPV 66xxxx).
    # Ethias, Dexia/Belfius, KBC etc. dominate public-sector finance by design;
    # repeat wins there reflect regulated market structure, not capture.
    cpv_col = next((c for c in ["tender_primary_cpv", "tender_maincpv"] if c in df.columns), None)
    if cpv_col is not None:
        cpv_str = df[cpv_col].astype(str).str.split(".").str[0]
        is_financial = cpv_str.str.startswith("66")
        df["flag_repeat_winner"] = df["flag_repeat_winner"] & ~is_financial

    _report("flag_repeat_winner", int(df["flag_repeat_winner"].sum()),
            len(df), f"supplier won > {threshold} contracts in dataset (CPV 66xx excluded)")
    return df


# ---------------------------------------------------------------------------
# 3. Abnormal price flag
# ---------------------------------------------------------------------------

def flag_abnormal_price(df: pd.DataFrame, multiplier: float = 3.0) -> pd.DataFrame:
    """
    Flag tenders whose award value is an outlier within their CPV category.

    For each CPV code in `tender_primary_cpv`, the median of
    `award_value_amount` is computed across all tenders in that category
    that have a valid (non-null, positive) price.  A tender is flagged when:

        award_value_amount > multiplier * category_median

    Rows without a price or without a CPV code receive NaN for the ratio
    and False for the flag -- they are NOT dropped.

    Adds columns:
        price_vs_median_ratio  float  award_value / category_median (NaN if not computable)
        flag_abnormal_price    bool   ratio > multiplier
    """
    df = df.copy()
    df["price_vs_median_ratio"] = np.nan
    df["flag_abnormal_price"] = False

    # OCDS: award_value_amount + tender_primary_cpv
    # GPPD: tender_finalprice (or bid_price) + tender_maincpv
    val_col = next((c for c in ["award_value_amount", "tender_finalprice", "bid_price"]
                    if c in df.columns), None)
    cpv_col = next((c for c in ["tender_primary_cpv", "tender_maincpv"]
                    if c in df.columns), None)

    # Guard: both columns must exist
    if val_col is None or cpv_col is None:
        log.warning("flag_abnormal_price: required columns absent -- skipping")
        _report("flag_abnormal_price", 0, len(df),
                f"award > {multiplier}x CPV-category median")
        return df

    # Normalise CPV to string so numeric-parsed codes group correctly
    cpv_str = df[cpv_col].dropna().astype(str).str.split(".").str[0]  # drop ".0" suffix
    df["_cpv_str"] = df[cpv_col].where(df[cpv_col].isna(),
                                        df[cpv_col].astype(str).str.split(".").str[0])

    # Rows eligible to contribute to median calculation
    has_both = df[val_col].notna() & df["_cpv_str"].notna() & (df[val_col] > 0)

    if not has_both.any():
        log.warning("flag_abnormal_price: no rows with both price and CPV -- skipping")
        df.drop(columns=["_cpv_str"], inplace=True)
        _report("flag_abnormal_price", 0, len(df),
                f"award > {multiplier}x CPV-category median")
        return df

    n_cpv_cats = df.loc[has_both, "_cpv_str"].nunique()
    log.info("flag_abnormal_price: computing medians across %d CPV categories "
             "from %d priced tenders ...", n_cpv_cats, has_both.sum())

    # Per-category median (computed only on rows with valid data)
    cpv_medians = (
        df.loc[has_both]
        .groupby("_cpv_str")[val_col]
        .median()
    )

    # Map median back to every row
    row_median = df["_cpv_str"].map(cpv_medians)

    # Compute ratio and flag only where both price and a category median exist
    computable = df[val_col].notna() & row_median.notna() & (row_median > 0)
    df.loc[computable, "price_vs_median_ratio"] = (
        df.loc[computable, val_col] / row_median[computable]
    )
    df.loc[computable, "flag_abnormal_price"] = (
        df.loc[computable, "price_vs_median_ratio"] > multiplier
    )

    df.drop(columns=["_cpv_str"], inplace=True)

    n_flagged = int(df["flag_abnormal_price"].sum())
    n_eligible = int(computable.sum())
    pct_of_eligible = n_flagged / n_eligible * 100 if n_eligible else 0.0
    _report("flag_abnormal_price", n_flagged, len(df),
            f"award > {multiplier}x CPV median  "
            f"(computed on {n_eligible:,} priced rows; "
            f"{pct_of_eligible:.1f}% of those flagged)")
    return df


# ---------------------------------------------------------------------------
# 4. Missing documents flag
# ---------------------------------------------------------------------------

def flag_missing_documents(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag tenders that have no award-notice document on record.

    Uses `has_award_notice` (bool column added by pipeline.py from
    awards_documents.csv).  Rows where the column is:
        True   -> has at least one awardNotice URL  -> NOT flagged
        False  -> has award records but no notice   -> flagged
        NaN    -> no award document records at all  -> flagged

    Adds column:
        flag_missing_docs  bool
    """
    df = df.copy()

    if "has_award_notice" not in df.columns:
        log.warning("flag_missing_documents: 'has_award_notice' column absent -- skipping")
        df["flag_missing_docs"] = False
        _report("flag_missing_docs", 0, len(df), "no awardNotice document found")
        return df

    # True → not flagged; False or NaN → flagged
    has_notice = df["has_award_notice"].where(df["has_award_notice"].notna(), False).astype(bool)
    df["flag_missing_docs"] = ~has_notice

    _report("flag_missing_docs", int(df["flag_missing_docs"].sum()),
            len(df), "no awardNotice document found in awards_documents")
    return df


# ---------------------------------------------------------------------------
# 5. Award-vs-bid price mismatch flag
# ---------------------------------------------------------------------------

def flag_award_bid_mismatch(df: pd.DataFrame, multiplier: float = 2.0) -> pd.DataFrame:
    """
    Flag tenders where the awarded contract value is more than `multiplier`
    times the lowest bid submitted.

    In normal procurement the contract is awarded at or near the lowest valid
    bid.  A large upward divergence suggests post-award price manipulation,
    scope inflation, or that the award went to a higher bidder without
    justification.

    Uses:
        award_value_amount   sum of awarded values (from awards.csv)
        lowest_bid_amount    min numeric bid value (from bids_details.csv)

    Rows where either column is NaN or lowest_bid_amount <= 0 are left
    False (cannot compute the ratio).

    Adds column:
        flag_price_mismatch  bool
    """
    df = df.copy()
    df["flag_price_mismatch"] = False

    # OCDS: award_value_amount vs lowest_bid_amount
    # GPPD: tender_finalprice (awarded) vs bid_price (submitted bid)
    award_col = next((c for c in ["award_value_amount", "tender_finalprice"]
                      if c in df.columns), None)
    bid_col   = next((c for c in ["lowest_bid_amount", "bid_price"]
                      if c in df.columns), None)

    if award_col is None or bid_col is None:
        log.warning("flag_award_bid_mismatch: required columns absent -- skipping")
        _report("flag_price_mismatch", 0, len(df),
                f"award > {multiplier}x lowest bid")
        return df

    computable = (
        df[award_col].notna() &
        df[bid_col].notna() &
        (df[bid_col] > 0) &
        (df[award_col] > 10_000)   # floor: sub-10K awards are likely unit-mismatch noise
    )

    df.loc[computable, "flag_price_mismatch"] = (
        df.loc[computable, award_col] > multiplier * df.loc[computable, bid_col]
    )

    n_flagged  = int(df["flag_price_mismatch"].sum())
    n_eligible = int(computable.sum())
    pct_of_eligible = n_flagged / n_eligible * 100 if n_eligible else 0.0
    _report("flag_price_mismatch", n_flagged, len(df),
            f"award > {multiplier}x lowest bid  "
            f"(computed on {n_eligible:,} rows with both values; "
            f"{pct_of_eligible:.1f}% of those flagged)")
    return df


# ---------------------------------------------------------------------------
# Rule registry
# ---------------------------------------------------------------------------
# Each entry: (output_col, function, kwargs)
# apply_red_flags() calls fn(df, **kwargs) in order and accumulates columns.

RULES: list[tuple[str, callable, dict]] = [
    ("flag_single_bid",      flag_single_bid,        {}),
    ("flag_repeat_winner",   flag_repeat_winner,     {"threshold": 10}),
    ("flag_abnormal_price",  flag_abnormal_price,    {"multiplier": 3.0}),
    ("flag_missing_docs",    flag_missing_documents, {}),
    ("flag_price_mismatch",  flag_award_bid_mismatch,{"multiplier": 2.0}),
]

# Scored flag columns (used for flag_count aggregation).
# flag_missing_docs is computed (for watchlist export) but NOT counted here --
# it was removed from the risk score and is handled separately in main.py.
FLAG_COLS = [col for col, _, _ in RULES if col != "flag_missing_docs"]


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------

def apply_red_flags(df: pd.DataFrame, source: str = "ocds") -> pd.DataFrame:
    """
    Run all rules in RULES against df and return the enriched DataFrame.

    Each rule function receives the current DataFrame (already containing
    columns added by earlier rules) and returns it with new columns appended.
    If a rule raises an exception its flag column is set to False and
    execution continues with the next rule.

    A summary column `flag_count` (number of flags raised per row) is added
    at the end.

    Args:
        df:      DataFrame from pipeline.load_ocds() or load_gppd().
        source:  Informational tag used in log messages ('ocds' / 'gppd').
    """
    print(f"\n--- Applying red-flag rules [{source.upper()}] ---")
    result = df.copy()

    for col_name, rule_fn, kwargs in RULES:
        try:
            result = rule_fn(result, **kwargs)
        except Exception as exc:
            log.error("[%s] Rule for %s failed: %s", source, col_name, exc)
            if col_name not in result.columns:
                result[col_name] = False

    # Aggregate flag count (count only the primary flag columns, not ratio cols)
    present_flags = [c for c in FLAG_COLS if c in result.columns]
    result["flag_count"] = result[present_flags].sum(axis=1)

    any_flagged = int((result["flag_count"] > 0).sum())
    print(f"\n  Total tenders with >= 1 flag: {any_flagged:,} / {len(result):,}"
          f"  ({any_flagged / len(result) * 100:.1f}%)")
    print("--- Done ---\n")
    return result


# ---------------------------------------------------------------------------
# Internal utility
# ---------------------------------------------------------------------------

def _coalesce(df: pd.DataFrame, *cols: str) -> pd.Series:
    """
    Return the first non-null value across the named columns, left to right.
    Columns absent from df are skipped.
    """
    result = pd.Series(np.nan, index=df.index)
    for col in reversed(cols):          # fill right-to-left so leftmost wins
        if col in df.columns:
            result = result.where(df[col].isna(), df[col])
    return result
