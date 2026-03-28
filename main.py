"""
main.py
-------
Entry point for the procurement corruption detection tool.

Pipeline stages (run per source):
  1. load_ocds / load_gppd   -- pipeline.py
  2. apply_red_flags          -- red_flags.py
  3. calculate_risk_score     -- scorer.py
  4. export_report            -- report.py

Usage:
    python main.py                        # run both OCDS and GPPD
    python main.py --source ocds          # OCDS only
    python main.py --source gppd          # GPPD only (all countries)
    python main.py --source gppd --country BE   # single country
    python main.py --min-score 25         # only report score >= 25
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.pipeline import load_ocds, load_gppd
from src.red_flags import apply_red_flags
from src.scorer import calculate_risk_score
from src.report import export_report

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE      = Path(__file__).parent          # always the procurement-watchdog/ folder
DATA_DIR   = _HERE / "data"
OUTPUT_DIR = _HERE / "output"

# ---------------------------------------------------------------------------
# Logging  (INFO to stdout; suppress noisy sub-library warnings)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Procurement corruption watchdog")
    p.add_argument(
        "--source", choices=["ocds", "gppd", "both"], default="both",
        help="Dataset(s) to process (default: both)",
    )
    p.add_argument(
        "--country", default=None,
        help="ISO-2 code to load a single GPPD country file (e.g. BE)",
    )
    p.add_argument(
        "--min-score", type=float, default=0.0,
        help="Exclude rows below this risk_score from the report (0-100)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def _export_missing_docs_watchlist(flagged: pd.DataFrame, source_name: str) -> None:
    """
    Export awarded tenders that have no award-notice document to a separate CSV.

    These are tenders where flag_missing_docs is True AND award_count > 0 --
    i.e. the contract was actually awarded but there is no published notice.
    The flag is no longer scored, so this file is the only way to surface them.
    """
    if "flag_missing_docs" not in flagged.columns:
        return

    # award_count > 0 means the tender has been awarded (OCDS only)
    if "award_count" in flagged.columns:
        is_awarded = flagged["award_count"].fillna(0).astype(float) > 0
    else:
        # For sources without award_count, treat all missing_docs rows as genuine
        is_awarded = pd.Series(True, index=flagged.index)

    watchlist = flagged[flagged["flag_missing_docs"] & is_awarded].copy()

    if watchlist.empty:
        log.info("[%s] No awarded tenders with missing docs -- watchlist skipped", source_name)
        return

    keep_cols = [c for c in [
        "_link", "tender_id", "buyer_name", "supplier_names", "bidder_name",
        "award_value_amount", "tender_primary_cpv", "award_count",
        "flag_single_bid", "flag_repeat_winner",
    ] if c in watchlist.columns]

    out_path = OUTPUT_DIR / "missing_docs_watchlist.csv"
    watchlist[keep_cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info("[%s] Missing-docs watchlist -> %s  (%d rows)", source_name, out_path, len(watchlist))


def run_source(source_name: str, df, min_score: float) -> dict:
    """Run stages 2-4 for one source DataFrame; return summary stats."""
    log.info("[%s] %d rows loaded -- running red-flag rules ...", source_name, len(df))
    flagged = apply_red_flags(df, source=source_name)

    _export_missing_docs_watchlist(flagged, source_name)

    log.info("[%s] Calculating risk scores ...", source_name)
    scored = calculate_risk_score(flagged)

    # Apply min-score filter before export
    if min_score > 0:
        before = len(scored)
        scored = scored[scored["risk_score"] >= min_score].copy()
        log.info("[%s] Score filter (>= %.0f): %d -> %d rows",
                 source_name, min_score, before, len(scored))

    out_path = OUTPUT_DIR / f"flagged_contracts_{source_name}.csv"
    log.info("[%s] Exporting report -> %s ...", source_name, out_path)
    export_report(scored, out_path)

    return {
        "source":    source_name,
        "total":     len(scored),
        "high":      int((scored["risk_level"] == "HIGH").sum()),
        "medium":    int((scored["risk_level"] == "MEDIUM").sum()),
        "low":       int((scored["risk_level"] == "LOW").sum()),
        "scored_df": scored,
    }


def print_final_summary(results: list[dict]) -> None:
    """Print an aggregated summary across all processed sources."""
    grand_total  = sum(r["total"]  for r in results)
    grand_high   = sum(r["high"]   for r in results)
    grand_medium = sum(r["medium"] for r in results)
    grand_low    = sum(r["low"]    for r in results)

    print("\n" + "=" * 62)
    print("  FINAL SUMMARY")
    print("=" * 62)
    print(f"  Sources processed    : {', '.join(r['source'].upper() for r in results)}")
    print(f"  Total tenders        : {grand_total:,}")
    print()
    print(f"  {'Tier':<10}  {'Count':>8}  {'%':>7}")
    print("  " + "-" * 30)
    for tier, n in [("HIGH", grand_high), ("MEDIUM", grand_medium), ("LOW", grand_low)]:
        pct = n / grand_total * 100 if grand_total else 0.0
        print(f"  {tier:<10}  {n:>8,}  {pct:>6.1f}%")
    print()

    # Top 5 across all sources combined
    all_scored = pd.concat([r["scored_df"] for r in results], ignore_index=True)
    all_scored = all_scored.sort_values("risk_score", ascending=False)

    print("  Top 5 riskiest contracts (all sources):")
    print("  " + "-" * 62)
    cols = ["buyer_name", "supplier_names", "risk_score", "risk_level", "flags_triggered"]
    # fall back to GPPD columns if OCDS columns absent
    buyer_col    = "buyer_name"
    supplier_col = next((c for c in ["supplier_names", "bidder_name"] if c in all_scored.columns), None)

    for i, (_, row) in enumerate(all_scored.head(5).iterrows(), 1):
        buyer    = str(row.get(buyer_col, ""))[:40]
        supplier = str(row.get(supplier_col, ""))[:30] if supplier_col else ""
        score    = row.get("risk_score", 0)
        level    = row.get("risk_level", "")
        flags    = row.get("flags_triggered", "")
        print(f"  {i}. [{level:^6}] {score:>3.0f} pts  {buyer}")
        if supplier:
            print(f"          Supplier : {supplier}")
        print(f"          Flags    : {flags}")
    print("=" * 62 + "\n")


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    results = []

    # ── Stage 1: Load ────────────────────────────────────────────────────
    if args.source in ("ocds", "both"):
        log.info("Loading OCDS data ...")
        ocds_df = load_ocds(DATA_DIR / "ocds")
        result = run_source("ocds", ocds_df, args.min_score)
        results.append(result)

    if args.source in ("gppd", "both"):
        log.info("Loading GPPD data ...")
        gppd_df = load_gppd(DATA_DIR / "gppd", country=args.country)
        result = run_source("gppd", gppd_df, args.min_score)
        results.append(result)

    if not results:
        log.error("No data sources were loaded. Check --source argument.")
        sys.exit(1)

    # ── Final summary ────────────────────────────────────────────────────
    print_final_summary(results)

    out_files = [OUTPUT_DIR / f"flagged_contracts_{r['source']}.csv" for r in results]
    log.info("Done. Output files:")
    for f in out_files:
        log.info("  %s", f)


if __name__ == "__main__":
    main()
