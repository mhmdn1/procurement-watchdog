"""
features.py
-----------
Shared feature-engineering pipeline for Phase 3 ML layer.

Primary entry point
-------------------
    X, y, meta = build_feature_matrix(ocds_df, gppd_df=None)

Both DataFrames should be at "post-scorer" stage (output of main.py pipeline),
meaning they have the flag columns and risk_score column present.  The function
also works with the normalized report CSVs (flagged_contracts_*.csv) but some
features will be NaN (doc counts, temporal, raw supplier columns) since the
report CSV drops those columns.

Target variable (y)
-------------------
GPPD rows:   CRI directly (float 0-1, already validated, 0% missing)
OCDS rows:   risk_score / 100 as proxy label (float 0-1)

The combined y is always float [0, 1].  For classification tasks, binarize
at threshold 0.5 using `y_binary = (y >= 0.5).astype(int)`.

Missing value strategy
----------------------
1. CPV-group median: impute within the 2-digit CPV prefix group.
2. Global median fallback: for rows with unknown CPV (prefix == -1) or
   CPV groups with too few members to compute a reliable median.
3. Binary flags always fill to 0 (absence of evidence = not flagged).

Known data quality caveats
--------------------------
- GPPD tender_maincpv shows "t"/"f" instead of real CPV codes, so
  price_vs_cpv_median / price_vs_cpv_p75 collapse to 2 groups for GPPD.
  This is noted in the printed summary but not treated as an error.
- corr_singleb has mixed types (float + string "nan") in the GPPD file.
  Always coerce with pd.to_numeric(..., errors='coerce').

Backward-compat stubs
---------------------
build_features(df)       → thin wrapper (single-DataFrame API for iep1_risk_model.py)
get_labels(df)           → binary HIGH/non-HIGH from risk_level column
save_feature_schema(p)   → persist FEATURE_COLS to JSON
load_and_align(df, p)    → align inference-time DataFrame to training schema
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column resolution chains (OCDS first, GPPD fallback, report CSV last)
# ---------------------------------------------------------------------------
_AWARD_COLS      = ["award_value_amount", "tender_finalprice", "award_value",  "bid_price"]
_BID_COUNT_COLS  = ["tenderer_count",     "lot_bidscount",     "tender_recordedbidscount", "num_bidders"]
_LOWEST_BID_COLS = ["lowest_bid_amount",  "bid_price"]
_CPV_COLS        = ["tender_primary_cpv", "tender_maincpv",    "cpv_code", "award_cpv_codes"]
_SUPPLIER_COLS   = ["supplier_names",     "bidder_name",       "supplier_name"]
_SUPPLIER_ID_COLS= ["supplier_ids",       "bidder_masterid"]
_TENDER_ID_COLS  = ["_link",              "tender_id",         "persistent_id"]
_DEADLINE_COLS   = ["tender_biddeadline"]
_CFT_COLS        = ["tender_publications_firstcallfortenderdate"]

# Features actually fed to the ML model (canonical list written to feature_columns.json)
FEATURE_COLS: list[str] = [
    # COMPETITION
    "num_bidders",
    "single_bid",
    "log_num_bidders",
    "bidder_concentration",
    # PRICE
    "award_value_log",
    "price_vs_cpv_median",
    "price_vs_cpv_p75",
    "bid_award_ratio",
    "has_price",
    # SUPPLIER
    "supplier_win_count",
    "supplier_win_rate_cpv",
    "supplier_is_repeat",
    # BUYER
    "buyer_tender_count",
    "buyer_single_bid_rate",
    "buyer_supplier_concentration",
    # DOCUMENT / TRANSPARENCY
    "has_award_notice",
    "doc_count",
    # TEMPORAL
    "tender_duration_days",
    "tender_duration_log",
    "is_short_window",
    # GPPD pre-computed (NaN for OCDS rows)
    "corr_singleb",
    "corr_proc",
]

# Scored rule flags (kept as features in the legacy build_features API)
_SCORED_FLAGS = ["flag_single_bid", "flag_repeat_winner", "flag_abnormal_price", "flag_price_mismatch"]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _num(df: pd.DataFrame, *cols: str) -> pd.Series:
    """Return the first existing column as float; NaN Series if none found."""
    for c in cols:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _cpv_prefix(series: pd.Series) -> pd.Series:
    """
    Extract the first 2 digits of CPV code as int (-1 = unknown).

    Handles floats (45210000.0), ints ('45210000'), booleans ('t'/'f'),
    and NaN gracefully.
    """
    def _parse(v) -> int:
        if pd.isna(v):
            return -1
        s = str(v).split(".")[0].strip()
        if len(s) < 2 or not s[:2].isdigit():
            return -1
        return int(s[:2])
    return series.map(_parse).astype(int)


def _parse_bool_col(series: pd.Series) -> pd.Series:
    """
    Convert a string/bool/int boolean column to 0.0 / 1.0 / NaN.
    Handles: True/False, 'true'/'false', '1'/'0', 't'/'f', 'yes'/'no'.
    Note: 't'/'f' that appear in CPV columns should NOT pass through here.
    """
    s = series.astype(str).str.lower().str.strip()
    return pd.Series(
        np.where(s.isin(["true",  "1", "yes"]),  1.0,
        np.where(s.isin(["false", "0", "no"]),   0.0, np.nan)),
        index=series.index, dtype=float,
    )


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse a date column; return NaT for unparseable values."""
    return pd.to_datetime(series, errors="coerce", utc=False)


def _first_token(series: pd.Series, sep: str = "|") -> pd.Series:
    """Take the first pipe-separated token; useful for supplier_names."""
    return series.astype(str).str.split(sep).str[0].str.strip()


# ---------------------------------------------------------------------------
# Step 1: Normalize each source to a common internal schema
# ---------------------------------------------------------------------------

def _normalize(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Map source-specific column names to a unified internal schema.
    All internal columns are prefixed with '_' to avoid collision.

    Returns a DataFrame with columns:
        _tender_id, _buyer_key, _supplier_key,
        _award_value, _bid_value,
        _num_bidders, _cpv_prefix,
        _deadline, _cft_date,
        _has_award_notice, _doc_count,
        _is_winning,
        _risk_score, _cri, _corr_singleb, _corr_proc,
        _source
    """
    n = pd.DataFrame(index=df.index)

    n["_tender_id"]    = _num(df, *_TENDER_ID_COLS).astype(str).where(
                            _num(df, *_TENDER_ID_COLS).notna(), df.index.astype(str))
    n["_buyer_key"]    = df["buyer_name"].astype(str).str.strip() \
                         if "buyer_name" in df.columns else "unknown"
    n["_award_value"]  = _num(df, *_AWARD_COLS)
    n["_bid_value"]    = _num(df, *_LOWEST_BID_COLS)
    n["_num_bidders"]  = _num(df, *_BID_COUNT_COLS)
    n["_cpv_prefix"]   = _cpv_prefix(_num(df, *_CPV_COLS)
                            if not any(c in df.columns for c in _CPV_COLS)
                            else df[[c for c in _CPV_COLS if c in df.columns][0]])

    # Supplier key: prefer ID for dedup, fall back to name
    sup_raw = None
    for col in _SUPPLIER_ID_COLS + _SUPPLIER_COLS:
        if col in df.columns:
            sup_raw = df[col]
            break
    if sup_raw is not None:
        n["_supplier_key"] = _first_token(sup_raw).replace({"nan": np.nan, "": np.nan})
    else:
        n["_supplier_key"] = np.nan

    # Temporal
    n["_deadline"] = _parse_dates(df[_DEADLINE_COLS[0]]) \
                     if _DEADLINE_COLS[0] in df.columns else pd.NaT
    n["_cft_date"] = _parse_dates(df[_CFT_COLS[0]]) \
                     if _CFT_COLS[0] in df.columns else pd.NaT

    # Documents / transparency
    if "has_award_notice" in df.columns:
        n["_has_award_notice"] = _parse_bool_col(df["has_award_notice"].astype(str))
    else:
        n["_has_award_notice"] = np.nan

    doc_cols = [c for c in ["award_doc_count", "tender_doc_count", "doc_count"] if c in df.columns]
    if doc_cols:
        n["_doc_count"] = sum(_num(df, c) for c in doc_cols).clip(lower=0)
    else:
        n["_doc_count"] = np.nan

    # Winning bid indicator (GPPD only)
    if "bid_iswinning" in df.columns:
        n["_is_winning"] = _parse_bool_col(df["bid_iswinning"].astype(str))
    else:
        # OCDS: each row is a tender result → implicitly a win
        n["_is_winning"] = 1.0 if source == "ocds" else np.nan

    # Labels
    n["_risk_score"]    = _num(df, "risk_score")
    n["_cri"]           = pd.to_numeric(df["cri"],          errors="coerce") \
                          if "cri" in df.columns else np.nan
    n["_corr_singleb"]  = pd.to_numeric(df["corr_singleb"], errors="coerce") \
                          if "corr_singleb" in df.columns else np.nan
    n["_corr_proc"]     = pd.to_numeric(df["corr_proc"],    errors="coerce") \
                          if "corr_proc" in df.columns else np.nan
    n["_source"]        = source

    return n


# ---------------------------------------------------------------------------
# Step 2: Per-group aggregate features
# ---------------------------------------------------------------------------

def _cpv_price_stats(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame indexed by _cpv_prefix with columns:
        cpv_median, cpv_p75
    Computed on rows with valid award value.
    """
    priced = combined[combined["_award_value"].notna() & (combined["_cpv_prefix"] != -1)]
    stats = (
        priced.groupby("_cpv_prefix")["_award_value"]
        .agg(cpv_median="median", cpv_p75=lambda x: x.quantile(0.75))
        .reset_index()
    )
    return stats


def _supplier_win_stats(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Return supplier-level stats:
        _supplier_key, supplier_win_count, (winner rows per supplier)
    For GPPD, count only rows where _is_winning == 1.
    For OCDS, all rows are wins.
    """
    wins = combined[
        combined["_supplier_key"].notna() &
        (combined["_is_winning"].fillna(1.0) == 1.0)
    ]
    counts = wins["_supplier_key"].value_counts().reset_index()
    counts.columns = ["_supplier_key", "supplier_win_count"]
    return counts


def _supplier_cpv_win_rate(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Return (supplier, cpv_prefix) → win_rate = wins_in_cpv / total_in_cpv.
    """
    wins = combined[
        combined["_supplier_key"].notna() &
        (combined["_cpv_prefix"] != -1) &
        (combined["_is_winning"].fillna(1.0) == 1.0)
    ]
    sup_cpv = wins.groupby(["_supplier_key", "_cpv_prefix"]).size().reset_index(name="sup_cpv_wins")
    cpv_tot = combined[combined["_cpv_prefix"] != -1].groupby("_cpv_prefix").size() \
                                                      .reset_index(name="cpv_total")
    sup_cpv = sup_cpv.merge(cpv_tot, on="_cpv_prefix", how="left")
    sup_cpv["supplier_win_rate_cpv"] = sup_cpv["sup_cpv_wins"] / sup_cpv["cpv_total"]
    return sup_cpv[["_supplier_key", "_cpv_prefix", "supplier_win_rate_cpv"]]


def _buyer_stats(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Return buyer-level features:
        _buyer_key, buyer_tender_count, buyer_single_bid_rate,
        buyer_supplier_concentration (Herfindahl index)

    Herfindahl = sum(share_i^2) per buyer over their supplier distribution.
    HHI = 1.0  → buyer always awards to the same supplier.
    HHI ≈ 0    → buyer distributes across many suppliers.
    """
    by_buyer = combined.groupby("_buyer_key")

    # Total tenders per buyer
    buyer_counts = by_buyer.size().reset_index(name="buyer_tender_count")

    # Single-bid rate per buyer
    sb = combined.copy()
    sb["_is_single"] = (sb["_num_bidders"] == 1).astype(float)
    sb_rate = sb.groupby("_buyer_key")["_is_single"].mean().reset_index(name="buyer_single_bid_rate")

    # Herfindahl across suppliers
    valid_pairs = combined[combined["_supplier_key"].notna() &
                           (combined["_is_winning"].fillna(1.0) == 1.0)]
    pair_counts = valid_pairs.groupby(["_buyer_key", "_supplier_key"]).size() \
                             .reset_index(name="pair_count")
    buyer_totals = pair_counts.groupby("_buyer_key")["pair_count"].sum() \
                              .reset_index(name="buyer_total")
    pair_counts  = pair_counts.merge(buyer_totals, on="_buyer_key")
    pair_counts["share"]    = pair_counts["pair_count"] / pair_counts["buyer_total"]
    pair_counts["share_sq"] = pair_counts["share"] ** 2
    hhi = pair_counts.groupby("_buyer_key")["share_sq"].sum() \
                     .reset_index(name="buyer_supplier_concentration")

    result = buyer_counts \
        .merge(sb_rate, on="_buyer_key", how="left") \
        .merge(hhi,     on="_buyer_key", how="left")
    return result


# ---------------------------------------------------------------------------
# Step 3: Build the feature matrix
# ---------------------------------------------------------------------------

def _build_X(combined: pd.DataFrame) -> pd.DataFrame:
    """
    Assemble all feature columns from the normalised combined DataFrame
    and the pre-computed aggregate lookup tables.
    """
    # ── Price group stats ────────────────────────────────────────────────────
    cpv_stats    = _cpv_price_stats(combined)
    sup_wins     = _supplier_win_stats(combined)
    sup_cpv_rate = _supplier_cpv_win_rate(combined)
    buyer_stats  = _buyer_stats(combined)

    df = combined.copy()

    # Join aggregate tables
    df = df.merge(cpv_stats,    on="_cpv_prefix",   how="left")
    df = df.merge(sup_wins,     on="_supplier_key",  how="left")
    df = df.merge(sup_cpv_rate, on=["_supplier_key", "_cpv_prefix"], how="left")
    df = df.merge(buyer_stats,  on="_buyer_key",     how="left")

    X = pd.DataFrame(index=df.index)

    # ── COMPETITION ──────────────────────────────────────────────────────────
    nb = df["_num_bidders"].clip(lower=0)
    X["num_bidders"]         = nb
    X["single_bid"]          = (nb == 1).astype(float)
    X["log_num_bidders"]     = np.log1p(nb)
    X["bidder_concentration"] = (1.0 / nb.replace(0, np.nan)).clip(upper=1.0)

    # ── PRICE ────────────────────────────────────────────────────────────────
    av  = df["_award_value"].clip(lower=0)
    bv  = df["_bid_value"].clip(lower=0)
    X["award_value_log"]     = np.log1p(av)
    X["has_price"]           = av.notna().astype(float)

    cpv_med = df["cpv_median"].clip(lower=1)   # avoid division by zero
    cpv_p75 = df["cpv_p75"].clip(lower=1)
    X["price_vs_cpv_median"] = (av / cpv_med).replace([np.inf, -np.inf], np.nan).clip(upper=50)
    X["price_vs_cpv_p75"]    = (av / cpv_p75).replace([np.inf, -np.inf], np.nan).clip(upper=50)

    bid_award = (av / bv.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    X["bid_award_ratio"]     = bid_award.clip(upper=50)

    # ── SUPPLIER ─────────────────────────────────────────────────────────────
    sc = df["supplier_win_count"].fillna(0).clip(lower=0)
    X["supplier_win_count"]   = sc
    X["supplier_is_repeat"]   = (sc > 10).astype(float)
    X["supplier_win_rate_cpv"]= df["supplier_win_rate_cpv"].fillna(0).clip(0, 1)

    # ── BUYER ────────────────────────────────────────────────────────────────
    X["buyer_tender_count"]          = df["buyer_tender_count"].fillna(0)
    X["buyer_single_bid_rate"]       = df["buyer_single_bid_rate"].fillna(0).clip(0, 1)
    X["buyer_supplier_concentration"]= df["buyer_supplier_concentration"].fillna(0).clip(0, 1)

    # ── DOCUMENTS / TRANSPARENCY ─────────────────────────────────────────────
    X["has_award_notice"] = df["_has_award_notice"].fillna(0)
    X["doc_count"]        = np.log1p(df["_doc_count"].fillna(0).clip(lower=0))

    # ── TEMPORAL ─────────────────────────────────────────────────────────────
    dur = (df["_deadline"] - df["_cft_date"]).dt.days
    dur = dur.where((dur > 0) & (dur < 3650), other=np.nan)   # sanity-clip at 10 yr
    X["tender_duration_days"] = dur
    X["tender_duration_log"]  = np.log1p(dur.clip(lower=0))
    X["is_short_window"]      = (dur < 14).astype(float).where(dur.notna(), np.nan)

    # ── GPPD PRE-COMPUTED INDICATORS ─────────────────────────────────────────
    X["corr_singleb"] = df["_corr_singleb"]
    X["corr_proc"]    = df["_corr_proc"]

    return X[FEATURE_COLS]


# ---------------------------------------------------------------------------
# Step 4: Imputation
# ---------------------------------------------------------------------------

def _impute(X: pd.DataFrame, cpv_prefix: pd.Series) -> pd.DataFrame:
    """
    Two-level median imputation:
        1. Median within the 2-digit CPV prefix group.
        2. Global median fallback for remaining NaNs.

    Binary flags (single_bid, has_price, etc.) are filled with 0.
    """
    BINARY_COLS = {"single_bid", "has_price", "supplier_is_repeat",
                   "has_award_notice", "is_short_window", "corr_singleb", "corr_proc"}

    X = X.copy()

    # Step 1: CPV-group median
    X["__cpv"] = cpv_prefix.values
    valid_cpv  = X["__cpv"] != -1
    for col in X.columns:
        if col == "__cpv" or col in BINARY_COLS:
            continue
        if X[col].isna().any():
            cpv_medians = X.loc[valid_cpv].groupby("__cpv")[col].transform("median")
            X.loc[valid_cpv, col] = X.loc[valid_cpv, col].fillna(cpv_medians)

    X = X.drop(columns=["__cpv"])

    # Step 2: Global median fallback
    for col in X.columns:
        if col in BINARY_COLS:
            X[col] = X[col].fillna(0.0)
        else:
            gm = X[col].median()
            X[col] = X[col].fillna(gm if pd.notna(gm) else 0.0)

    return X


# ---------------------------------------------------------------------------
# Step 5: Build target variable y
# ---------------------------------------------------------------------------

def _build_y(combined: pd.DataFrame) -> pd.Series:
    """
    Build the continuous target variable y ∈ [0, 1].

    GPPD rows: use _cri (already validated 0-1, 0% missing).
    OCDS rows: use _risk_score / 100 as proxy (0-1).

    If a GPPD row has no CRI (shouldn't happen), falls back to risk_score/100.
    """
    is_gppd = combined["_source"] == "gppd"

    y = pd.Series(np.nan, index=combined.index, name="y")
    y[is_gppd]  = combined.loc[is_gppd,  "_cri"].clip(0, 1)
    y[~is_gppd] = (combined.loc[~is_gppd, "_risk_score"] / 100).clip(0, 1)

    # Fallback: fill any remaining NaN with risk_score / 100
    still_nan = y.isna()
    y[still_nan] = (combined.loc[still_nan, "_risk_score"] / 100).clip(0, 1)

    return y.fillna(0.0)


# ---------------------------------------------------------------------------
# Step 6: Build meta DataFrame
# ---------------------------------------------------------------------------

def _build_meta(combined: pd.DataFrame, ocds_df: pd.DataFrame,
                gppd_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Return non-feature context columns for reporting.
    """
    meta = pd.DataFrame(index=combined.index)
    meta["tender_id"]         = combined["_tender_id"]
    meta["buyer_name"]        = combined["_buyer_key"]
    meta["supplier_name"]     = combined["_supplier_key"]
    meta["award_value_amount"]= combined["_award_value"]
    meta["cpv_code"]          = combined["_cpv_prefix"].replace(-1, np.nan)
    meta["source"]            = combined["_source"]
    meta["risk_score_rules"]  = combined["_risk_score"]   # rules-engine score for baseline comparison
    return meta


# ---------------------------------------------------------------------------
# Summary printer
# ---------------------------------------------------------------------------

def _print_summary(X: pd.DataFrame, y: pd.Series, combined: pd.DataFrame) -> None:
    n_ocds = (combined["_source"] == "ocds").sum()
    n_gppd = (combined["_source"] == "gppd").sum()
    print("\n" + "=" * 72)
    print("  FEATURE MATRIX SUMMARY")
    print("=" * 72)
    print(f"  Shape              : {X.shape[0]:,} rows  x  {X.shape[1]} features")
    print(f"  Sources            : OCDS={n_ocds:,}  GPPD={n_gppd:,}")
    print(f"  Target (y) range   : {y.min():.3f} - {y.max():.3f}  "
          f"mean={y.mean():.3f}  median={y.median():.3f}")
    print(f"  High-risk (y>=0.5) : {(y >= 0.5).sum():,}  ({(y >= 0.5).mean()*100:.1f}%)")

    # Missing % per feature
    miss = X.isna().mean() * 100
    if miss.max() > 0:
        print(f"\n  Features with missing values:")
        print(f"  {'Feature':<32}  {'Missing%':>9}")
        for col, pct in miss[miss > 0].sort_values(ascending=False).items():
            print(f"  {col:<32}  {pct:>8.1f}%")
    else:
        print(f"\n  No missing values (imputation complete).")

    # Top 10 correlations with y
    print(f"\n  Top 10 features by |Pearson r| with y:")
    print(f"  {'Feature':<32}  {'r':>8}")
    try:
        corrs = X.corrwith(y).abs().sort_values(ascending=False).head(10)
        for feat, r in corrs.items():
            direction = "+" if X[feat].corr(y) >= 0 else "-"
            print(f"  {feat:<32}  {direction}{r:.4f}")
    except Exception:
        print("  (could not compute correlations)")

    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# PRIMARY PUBLIC API
# ---------------------------------------------------------------------------

def build_feature_matrix(
    ocds_df: pd.DataFrame,
    gppd_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Build a clean numeric feature matrix from OCDS and/or GPPD DataFrames.

    Parameters
    ----------
    ocds_df : pd.DataFrame
        Post-scorer OCDS DataFrame (output of main.py pipeline).
        Must have at minimum: risk_score, risk_level, flag columns.

    gppd_df : pd.DataFrame, optional
        Post-scorer GPPD DataFrame.  When provided, rows are appended to
        the OCDS rows; GPPD rows use CRI as the label (not risk_score).

    Returns
    -------
    X    : pd.DataFrame  shape (N, 23)  — imputed numeric feature matrix
    y    : pd.Series     shape (N,)     — continuous target [0, 1]
    meta : pd.DataFrame  shape (N, 6)   — tender_id, buyer_name, supplier_name,
                                          award_value_amount, cpv_code, source
    """
    log.info("features: normalising OCDS (%d rows) ...", len(ocds_df))
    norm_ocds = _normalize(ocds_df, "ocds")

    parts = [norm_ocds]
    if gppd_df is not None:
        log.info("features: normalising GPPD (%d rows) ...", len(gppd_df))
        norm_gppd = _normalize(gppd_df, "gppd")
        parts.append(norm_gppd)

    combined = pd.concat(parts, ignore_index=True)
    log.info("features: combined = %d rows", len(combined))

    # Build raw feature matrix (may contain NaN)
    log.info("features: engineering %d features ...", len(FEATURE_COLS))
    X_raw = _build_X(combined)

    # Impute
    log.info("features: imputing missing values ...")
    X = _impute(X_raw, combined["_cpv_prefix"].reset_index(drop=True))

    # Target
    y    = _build_y(combined)
    meta = _build_meta(combined, ocds_df, gppd_df)

    _print_summary(X, y, combined)
    return X, y, meta


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_feature_schema(path: Path) -> None:
    """Persist the FEATURE_COLS list to JSON for inference-time alignment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"feature_columns": FEATURE_COLS}, indent=2))
    log.info("Feature schema saved -> %s", path)


def load_and_align(df: pd.DataFrame, schema_path: Path) -> pd.DataFrame:
    """
    Build features for a single-source DataFrame and align to the saved schema.
    Used by iep1_risk_model.py for inference.
    """
    schema = json.loads(Path(schema_path).read_text())
    saved_cols: list[str] = schema.get("feature_columns", FEATURE_COLS)

    # Use the new pipeline; gppd_df=None means OCDS-only path
    X, _, _ = build_feature_matrix(df)
    for col in saved_cols:
        if col not in X.columns:
            X[col] = np.nan
    return X[saved_cols]


# ---------------------------------------------------------------------------
# Backward-compat stubs (used by iep1_risk_model.py)
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backward-compatible wrapper.  Delegates to build_feature_matrix(df).
    Returns X only (no y or meta).
    """
    X, _, _ = build_feature_matrix(df)
    return X


def get_labels(df: pd.DataFrame) -> pd.Series:
    """
    Return binary 0/1 labels from risk_level (HIGH=1, other=0).
    Backward-compatible stub for iep1_risk_model.py.
    """
    if "risk_level" not in df.columns:
        raise ValueError(
            "get_labels: 'risk_level' column not found. "
            "Run scorer.py compute_scores() before calling get_labels()."
        )
    return (df["risk_level"] == "HIGH").astype(int).rename("label")
