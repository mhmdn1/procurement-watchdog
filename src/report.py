"""
report.py
---------
Builds the final output report from the scored DataFrame.

Output columns (standardised across OCDS and GPPD sources):
    tender_id         Unique tender identifier
    buyer_name        Contracting authority
    supplier_name     Winning supplier / leading bidder
    award_value       Awarded contract value
    cpv_code          Primary CPV sector code
    num_bidders       Number of distinct bidders recorded
    risk_score        Composite score 0-100
    risk_level        HIGH / MEDIUM / LOW
    flags_triggered   Readable list of fired flags
    flag_single_bid        )
    flag_repeat_winner     )  Individual flag booleans
    flag_abnormal_price    )
    flag_missing_docs      )
    flag_price_mismatch    )

Column resolution:  OCDS and GPPD use different source column names for the
same concepts.  _resolve() picks the first available candidate so the same
export_report() function works on both DataFrames.
"""

import logging
import sys
from pathlib import Path

import pandas as pd


def _safe(text: str, width: int) -> str:
    """Truncate to width and replace characters unencodable on this console."""
    enc = sys.stdout.encoding or "ascii"
    return str(text)[:width].encode(enc, errors="replace").decode(enc)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column resolution: concept -> ordered list of candidate source columns
# ---------------------------------------------------------------------------
COLUMN_MAP: dict[str, list[str]] = {
    "tender_id":      ["tender_id",    "_link",                    "persistent_id"],
    "buyer_name":     ["buyer_name"],
    "supplier_name":  ["supplier_names", "bidder_name"],
    "award_value":    ["award_value_amount", "tender_finalprice",  "bid_price"],
    "cpv_code":       ["tender_primary_cpv", "tender_maincpv",     "award_cpv_codes"],
    "num_bidders":    ["tenderer_count", "tender_recordedbidscount", "bid_count"],
}

# Flag columns written verbatim (same name in both OCDS and GPPD outputs)
FLAG_COLS: list[str] = [
    "flag_single_bid",
    "flag_repeat_winner",
    "flag_abnormal_price",
    "flag_missing_docs",
    "flag_price_mismatch",
]

# Bonus passthrough columns present only in GPPD (NaN for OCDS rows)
GPPD_BONUS_COLS: list[str] = [
    "corr_singleb",   # GPPD pre-computed single-bidder indicator (0/1)
    "cri",            # GPPD Composite Risk Index (0.0 – 1.0)
]

# Final column order in the CSV
REPORT_COL_ORDER: list[str] = [
    "tender_id",
    "buyer_name",
    "supplier_name",
    "award_value",
    "cpv_code",
    "num_bidders",
    "corr_singleb",
    "cri",
    "risk_score",
    "risk_level",
    "flags_triggered",
    "flag_single_bid",
    "flag_repeat_winner",
    "flag_abnormal_price",
    "flag_missing_docs",
    "flag_price_mismatch",
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def export_report(df: pd.DataFrame, output_path: Path) -> None:
    """
    Select, normalise, and export the final report.

    Steps
    -----
    1. Normalise OCDS/GPPD source column names into a shared schema.
    2. Append flag boolean columns.
    3. Sort by risk_score descending (already sorted by scorer, but
       re-sort here in case sources were concatenated).
    4. Write to output_path as UTF-8 CSV (BOM for Excel compatibility).
    5. Print the top 20 highest-risk contracts as a readable console table.

    Args:
        df:           Scored DataFrame from compute_scores() / calculate_risk_score().
        output_path:  Destination .csv path; parent directories are created if needed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── 1. Build normalised report DataFrame ──────────────────────────────
    report_df = _build_report_df(df)

    # ── 2. Sort ───────────────────────────────────────────────────────────
    if "risk_score" in report_df.columns:
        report_df = report_df.sort_values("risk_score", ascending=False)

    # ── 3. Write CSV ──────────────────────────────────────────────────────
    report_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n  Report saved -> {output_path}  ({len(report_df):,} rows, "
          f"{len(report_df.columns)} columns)")

    # ── 4. Console preview ────────────────────────────────────────────────
    _print_top_contracts(report_df, n=20)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve(df: pd.DataFrame, concept: str) -> pd.Series:
    """
    Return the first available candidate column for a given concept.
    If no candidate exists, returns a Series of empty strings.
    """
    for col in COLUMN_MAP.get(concept, []):
        if col in df.columns:
            return df[col]
    return pd.Series("", index=df.index, dtype=object)


def _build_report_df(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble the normalised report DataFrame from raw scored DataFrame."""
    out: dict[str, pd.Series] = {}

    # Normalised concept columns
    for concept in ["tender_id", "buyer_name", "supplier_name",
                    "award_value", "cpv_code", "num_bidders"]:
        out[concept] = _resolve(df, concept)

    # GPPD bonus columns (NaN for OCDS; present as-is when available)
    for col in GPPD_BONUS_COLS:
        out[col] = df[col] if col in df.columns else pd.Series(pd.NA, index=df.index, dtype="Float64")

    # Score and tier columns (same name regardless of source)
    for col in ["risk_score", "risk_level", "flags_triggered"]:
        out[col] = df[col] if col in df.columns else pd.Series("", index=df.index)

    # Flag boolean columns
    for col in FLAG_COLS:
        out[col] = df[col].fillna(False).astype(bool) if col in df.columns \
                   else pd.Series(False, index=df.index)

    report_df = pd.DataFrame(out, index=df.index)

    # Enforce final column order (only include those present)
    ordered = [c for c in REPORT_COL_ORDER if c in report_df.columns]
    return report_df[ordered]


def _print_top_contracts(df: pd.DataFrame, n: int = 20) -> None:
    """Print the top-n highest-risk rows as a fixed-width console table."""
    top = df.head(n).copy()
    if top.empty:
        print("  (no rows to display)")
        return

    # Column display specs: (header, source_col, width, right_align)
    specs = [
        ("Risk",        "risk_level",        6,  True),
        ("Score",       "risk_score",        5,  True),
        ("Buyer",       "buyer_name",        32, False),
        ("Supplier",    "supplier_name",     28, False),
        ("Award EUR",   "award_value",       12, True),
        ("CPV",         "cpv_code",          10, False),
        ("Bidders",     "num_bidders",        7, True),
        ("Flags",       "flags_triggered",   42, False),
    ]

    # Build header and separator
    header_parts = []
    sep_parts = []
    for hdr, _, width, right in specs:
        header_parts.append(f"{hdr:>{width}}" if right else f"{hdr:<{width}}")
        sep_parts.append("-" * width)
    header = "  " + "  ".join(header_parts)
    sep    = "  " + "  ".join(sep_parts)

    print(f"\n  Top {n} highest-risk contracts:")
    print("  " + "=" * (len(sep) - 2))
    print(header)
    print(sep)

    for _, row in top.iterrows():
        parts = []
        for _, col, width, right in specs:
            raw = row.get(col, "")
            # Format numeric fields
            if col == "risk_score":
                cell = f"{float(raw):.0f}" if pd.notna(raw) and raw != "" else ""
            elif col == "award_value":
                try:
                    cell = f"{float(raw):,.0f}" if pd.notna(raw) and raw != "" else ""
                except (ValueError, TypeError):
                    cell = str(raw)[:width]
            elif col == "num_bidders":
                try:
                    cell = f"{int(float(raw))}" if pd.notna(raw) and raw != "" else ""
                except (ValueError, TypeError):
                    cell = ""
            else:
                cell = str(raw) if pd.notna(raw) else ""

            # Truncate, replace unencodable chars, pad
            cell = _safe(cell, width)
            parts.append(f"{cell:>{width}}" if right else f"{cell:<{width}}")

        print("  " + "  ".join(parts))

    print("  " + "=" * (len(sep) - 2) + "\n")
