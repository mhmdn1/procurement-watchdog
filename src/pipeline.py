"""
pipeline.py
-----------
Loads raw CSV data from both sources and produces an analysis-ready
DataFrame for each source.

OCDS structure (star schema --multiple files joined on _link / _link_main):
    main.csv                     one row per tender (hub); primary key = _link
    awards.csv                   award value + date       (FK: _link_main)
    awards_suppliers.csv         winning supplier names   (FK: _link_main)
    awards_items.csv             CPV codes on awards      (FK: _link_main)
    awards_documents.csv         award-notice URLs        (FK: _link_main)
    bids_details.csv             individual bid values    (FK: _link_main)
    bids_details_tenderers.csv   tenderer names/IDs       (FK: _link_main)
    bids_statistics.csv          aggregate bid counts     (FK: _link_main)
    tender_items.csv             CPV codes on tender      (FK: _link_main)
    tender_documents.csv         tender-notice URLs       (FK: _link_main)
    parties.csv                  all party entities       (FK: _link_main)

GPPD structure (flat --one row per bid on a lot, 126 columns):
    {CC}_DIB_2023.csv            one file per country (CC = ISO-2 code)
    Supported layouts:
        flat   : {folder}/{CC}_DIB_2023.csv
        nested : {folder}/{CC}_DIB_2023.csv/{CC}_DIB_2023.csv
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Columns produced by load_ocds --key columns for downstream stages
OCDS_KEY_COLS = [
    "buyer_name",
    "tender_value_amount",
    "award_value_amount",
    "supplier_names",
    "tender_primary_cpv",
    "tenderer_count",
    "bid_count",
]

# Columns kept from GPPD files (user-specified subset)
GPPD_COLS = [
    "tender_id",
    "buyer_name",
    "buyer_country",
    "bidder_name",
    "bidder_masterid",          # stable bidder ID for repeat-winner detection
    "tender_finalprice",
    "bid_price",
    "bid_iswinning",            # True for the winning bid row
    "tender_biddeadline",
    "tender_publications_firstcallfortenderdate",
    "lot_bidscount",            # bid count at lot level (preferred over tender_recordedbidscount)
    "tender_recordedbidscount",
    "tender_maincpv",
    "corr_singleb",
    "corr_proc",
    "corr_subm",
    "cri",
    "tender_description_length",
    "tender_year",
]

# GPPD columns that must be numeric after loading (stored as str to survive
# mixed-type parsing on large files)
GPPD_NUMERIC_COLS = [
    "tender_finalprice",
    "bid_price",
    "lot_bidscount",
    "tender_recordedbidscount",
    "corr_singleb",
    "corr_proc",
    "corr_subm",
    "cri",
    "tender_description_length",
    "tender_year",
]


# ---------------------------------------------------------------------------
# Shared low-level helpers
# ---------------------------------------------------------------------------

def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV; try utf-8 (with replacement) then fall back to latin-1."""
    defaults = dict(low_memory=False, on_bad_lines="skip")
    defaults.update(kwargs)
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", **defaults)
    except Exception:
        log.warning("utf-8 parse failed for %s --retrying with latin-1", path.name)
        return pd.read_csv(path, encoding="latin-1", **defaults)


def _safe_num(series: pd.Series) -> pd.Series:
    """Coerce a Series to float; non-parseable values become NaN."""
    return pd.to_numeric(series, errors="coerce")


def _pipe_join(series: pd.Series) -> str:
    """Aggregate helper: join unique non-null string values with '|'."""
    vals = series.dropna().astype(str).unique()
    return "|".join(vals) if len(vals) else np.nan


def _agg(df: pd.DataFrame, group_col: str, spec: dict) -> pd.DataFrame:
    """Group df by group_col and aggregate with a NamedAgg spec dict."""
    return df.groupby(group_col, as_index=False).agg(**spec)


# ---------------------------------------------------------------------------
# OCDS loader
# ---------------------------------------------------------------------------

def load_ocds(folder_path: Path) -> pd.DataFrame:
    """
    Load all OCDS CSV files and join them into one tender-level DataFrame.

    Each satellite table is aggregated to tender level (one row per _link_main)
    before being left-joined onto main.csv on main._link = satellite._link_main.

    Columns added beyond main.csv fields:
        award_value_amount     Sum of numeric award values (EUR/local currency)
        award_value_currency   Currency of the award
        award_date             Date of the first award record
        award_count            Number of award records per tender
        supplier_names         Pipe-separated unique winning supplier names
        supplier_ids           Pipe-separated unique winning supplier IDs
        supplier_count         Number of unique winning suppliers
        award_cpv_codes        Pipe-separated CPV codes from awarded items
        award_doc_count        Total award-related documents
        has_award_notice       True if an awardNotice document URL exists
        bid_count              Number of individual bid records
        lowest_bid_amount      Minimum numeric bid value
        highest_bid_amount     Maximum numeric bid value
        bid_values             Pipe-separated raw bid amounts (string)
        tenderer_count         Number of unique tenderers (= distinct bidders)
        tenderer_names         Pipe-separated unique tenderer names
        stat_<measure>         Pivoted bids_statistics columns (e.g.
                               stat_electronicBids, stat_validBids, ...)
        tender_cpv_codes       Pipe-separated CPV codes from tender items
        tender_primary_cpv     First CPV code listed on the tender
        tender_doc_count       Total tender-related documents
        has_tender_notice      True if a tenderNotice document URL exists
        buyer_country          Buyer's country from parties.csv
        buyer_postcode         Buyer's postcode from parties.csv
    """
    folder_path = Path(folder_path)

    # Auto-discover: walk subdirectories until we find main.csv.
    # This handles nested layouts like data/ocds/belgium_digiwhist_full.csv/full/main.csv
    if not (folder_path / "main.csv").exists():
        matches = list(folder_path.rglob("main.csv"))
        if not matches:
            raise FileNotFoundError(
                f"load_ocds: could not find main.csv under '{folder_path}'. "
                "Make sure the OCDS CSV files are placed inside data/ocds/."
            )
        folder_path = matches[0].parent
        log.info("OCDS: auto-discovered CSV folder at '%s'", folder_path)

    # ── 1. Hub ────────────────────────────────────────────────────────────
    log.info("OCDS: reading main.csv ...")
    main = _read_csv(folder_path / "main.csv")
    # Coerce numeric fields from main.csv
    main["tender_value_amount"] = _safe_num(main["tender_value_amount"])

    # ── 2. Awards ─────────────────────────────────────────────────────────
    log.info("OCDS: aggregating awards.csv ...")
    awards = _read_csv(folder_path / "awards.csv")
    awards["_val"] = _safe_num(awards["value_amount"])
    awards_agg = _agg(awards, "_link_main", {
        "award_value_amount":   pd.NamedAgg("_val",           lambda x: x.sum() if x.notna().any() else np.nan),
        "award_value_currency": pd.NamedAgg("value_currency", "first"),
        "award_date":           pd.NamedAgg("date",           "first"),
        "award_count":          pd.NamedAgg("id",             "count"),
    })

    # ── 3. Suppliers ──────────────────────────────────────────────────────
    log.info("OCDS: aggregating awards_suppliers.csv ...")
    suppliers = _read_csv(folder_path / "awards_suppliers.csv")
    suppliers_agg = _agg(suppliers, "_link_main", {
        "supplier_names": pd.NamedAgg("name", _pipe_join),
        "supplier_ids":   pd.NamedAgg("id",   _pipe_join),
        "supplier_count": pd.NamedAgg("id",   "nunique"),
    })

    # ── 4. Award CPV codes ────────────────────────────────────────────────
    log.info("OCDS: aggregating awards_items.csv (CPV) ...")
    award_items = _read_csv(folder_path / "awards_items.csv")
    is_cpv = award_items["classification_scheme"].fillna("").str.upper() == "CPV"
    award_cpvs_agg = _agg(award_items[is_cpv], "_link_main", {
        "award_cpv_codes": pd.NamedAgg("classification_id", _pipe_join),
    })

    # ── 5. Award documents ────────────────────────────────────────────────
    log.info("OCDS: aggregating awards_documents.csv ...")
    award_docs = _read_csv(folder_path / "awards_documents.csv")
    award_docs_agg = _agg(award_docs, "_link_main", {
        "award_doc_count":    pd.NamedAgg("id",           "count"),
        "has_award_notice":   pd.NamedAgg("documentType", lambda x: (x == "awardNotice").any()),
    })

    # ── 6. Bids ───────────────────────────────────────────────────────────
    log.info("OCDS: aggregating bids_details.csv ...")
    bids = _read_csv(folder_path / "bids_details.csv")
    bids["_val"] = _safe_num(bids["value_amount"])
    bids_agg = _agg(bids, "_link_main", {
        "bid_count":          pd.NamedAgg("id",           "count"),
        "lowest_bid_amount":  pd.NamedAgg("_val",         "min"),
        "highest_bid_amount": pd.NamedAgg("_val",         "max"),
        "bid_values":         pd.NamedAgg("value_amount", _pipe_join),
    })

    # ── 7. Tenderers ──────────────────────────────────────────────────────
    log.info("OCDS: aggregating bids_details_tenderers.csv ...")
    tenderers = _read_csv(folder_path / "bids_details_tenderers.csv")
    tenderers_agg = _agg(tenderers, "_link_main", {
        "tenderer_count": pd.NamedAgg("id",   "nunique"),
        "tenderer_names": pd.NamedAgg("name", _pipe_join),
    })

    # ── 8. Bid statistics --pivot measure -> columns ───────────────────────
    log.info("OCDS: pivoting bids_statistics.csv ...")
    bids_stats = _read_csv(folder_path / "bids_statistics.csv")
    bids_stats["value"] = _safe_num(bids_stats["value"])
    # Deduplicate (link_main, measure) before pivoting to avoid ValueError
    stats_dedup = (
        bids_stats
        .groupby(["_link_main", "measure"], as_index=False)["value"]
        .first()
    )
    stats_pivot = (
        stats_dedup
        .pivot(index="_link_main", columns="measure", values="value")
        .reset_index()
    )
    stats_pivot.columns.name = None
    measure_cols = [c for c in stats_pivot.columns if c != "_link_main"]
    stats_pivot = stats_pivot.rename(columns={c: f"stat_{c}" for c in measure_cols})

    # ── 9. Tender CPV codes ───────────────────────────────────────────────
    log.info("OCDS: aggregating tender_items.csv (CPV) ...")
    tender_items = _read_csv(folder_path / "tender_items.csv")
    is_cpv = tender_items["classification_scheme"].fillna("").str.upper() == "CPV"
    tender_cpvs_agg = _agg(tender_items[is_cpv], "_link_main", {
        "tender_cpv_codes":  pd.NamedAgg("classification_id", _pipe_join),
        "tender_primary_cpv": pd.NamedAgg("classification_id", "first"),
    })

    # ── 10. Tender documents ──────────────────────────────────────────────
    log.info("OCDS: aggregating tender_documents.csv ...")
    tender_docs = _read_csv(folder_path / "tender_documents.csv")
    tender_docs_agg = _agg(tender_docs, "_link_main", {
        "tender_doc_count":  pd.NamedAgg("id",           "count"),
        "has_tender_notice": pd.NamedAgg("documentType", lambda x: (x == "tenderNotice").any()),
    })

    # ── 11. Parties --buyer country enrichment ────────────────────────────
    log.info("OCDS: aggregating parties.csv (buyer country) ...")
    parties = _read_csv(folder_path / "parties.csv")
    is_buyer = parties["roles"].fillna("").str.contains("buyer", case=False)
    buyers_agg = _agg(parties[is_buyer], "_link_main", {
        "buyer_country":  pd.NamedAgg("address_countryName", "first"),
        "buyer_postcode": pd.NamedAgg("address_postalCode",  "first"),
    })

    # ── 12. Join all satellite tables onto main ───────────────────────────
    satellites = [
        awards_agg,
        suppliers_agg,
        award_cpvs_agg,
        award_docs_agg,
        bids_agg,
        tenderers_agg,
        stats_pivot,
        tender_cpvs_agg,
        tender_docs_agg,
        buyers_agg,
    ]
    log.info("OCDS: merging %d satellite tables onto main (%d rows) ...",
             len(satellites), len(main))
    df = main.copy()
    for sat in satellites:
        df = df.merge(sat, left_on="_link", right_on="_link_main", how="left")
        # Drop the duplicate join-key column that each satellite brings in
        if "_link_main" in df.columns:
            df = df.drop(columns=["_link_main"])

    _print_ocds_summary(df)
    return df


def _print_ocds_summary(df: pd.DataFrame) -> None:
    key_cols = [
        "buyer_name",
        "tender_value_amount",
        "award_value_amount",
        "supplier_names",
        "tender_primary_cpv",
        "tenderer_count",
        "bid_count",
    ]
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce").dropna()
        date_min = dates.min().date() if not dates.empty else "?"
        date_max = dates.max().date() if not dates.empty else "?"
    else:
        date_min = date_max = "?"

    print("\n" + "=" * 62)
    print("  OCDS DATA SUMMARY")
    print("=" * 62)
    print(f"  Total tenders loaded : {len(df):,}")
    print(f"  Total columns        : {len(df.columns)}")
    print(f"  Date range           : {date_min}  ->  {date_max}")
    print()
    print("  Missing values (%) -- key columns:")
    print(f"  {'Column':<30} {'Missing %':>9}  {'Bar (each # = 5%)'}")
    print("  " + "-" * 58)
    for col in key_cols:
        if col in df.columns:
            pct = df[col].isna().mean() * 100
            filled = int(pct / 5)
            bar = "#" * filled + "." * (20 - filled)
            print(f"  {col:<30} {pct:>8.1f}%  [{bar}]")
        else:
            print(f"  {col:<30}  {'(column absent)'}")
    print("=" * 62 + "\n")


# ---------------------------------------------------------------------------
# GPPD loader
# ---------------------------------------------------------------------------

def load_gppd(folder_path: Path, country: str | None = None) -> pd.DataFrame:
    """
    Load one or more GPPD country CSVs, keeping only GPPD_COLS columns.

    File discovery:
        Flat   layout: {folder_path}/BE_DIB_2023.csv
        Nested layout: {folder_path}/BE_DIB_2023.csv/BE_DIB_2023.csv
                       (the original GTI download structure)

    All columns are initially read as strings to survive the mixed-type data
    common in large GPPD files; numeric columns are coerced to float afterward.

    Args:
        folder_path:  Directory containing the GPPD CSV file(s).
        country:      ISO-2 code to load a single country (e.g. 'BE').
                      If None, all *_DIB_2023.csv files found are loaded.

    Returns:
        DataFrame with exactly the columns in GPPD_COLS plus 'gppd_country',
        one row per bid/lot record. Any requested column absent from a source
        file is filled with NaN and logged as a warning.
    """
    folder_path = Path(folder_path)
    glob_pat = f"{country}_DIB_2023.csv" if country else "*_DIB_2023.csv"

    # Discover files under both supported layouts; exclude directories
    flat_files   = [p for p in folder_path.glob(glob_pat)             if p.is_file()]
    nested_files = [p for p in folder_path.glob(f"{glob_pat}/{glob_pat}") if p.is_file()]
    # Deduplicate by resolved path
    all_files = sorted({f.resolve() for f in flat_files + nested_files},
                       key=lambda p: p.name)

    if not all_files:
        log.error(
            "load_gppd: no *_DIB_2023.csv files found in '%s'. "
            "Copy GPPD CSV(s) into this directory and retry.",
            folder_path,
        )
        return pd.DataFrame(columns=GPPD_COLS)

    log.info("GPPD: discovered %d file(s): %s",
             len(all_files), [f.name for f in all_files])

    # ── Read and stack ─────────────────────────────────────────────────────
    chunks: list[pd.DataFrame] = []
    for path in all_files:
        size_mb = path.stat().st_size / 1_048_576
        log.info("GPPD: reading %-25s  (%.0f MB) ...", path.name, size_mb)

        raw = _read_gppd_file(path)
        if raw is None:
            continue

        # Identify which requested columns are present / absent
        present = [c for c in GPPD_COLS if c in raw.columns]
        absent  = [c for c in GPPD_COLS if c not in raw.columns]
        if absent:
            log.warning("GPPD: %s --%d columns not found (filled NaN): %s",
                        path.name, len(absent), absent)

        chunk = raw[present].copy()
        for col in absent:
            chunk[col] = np.nan
        chunk = chunk[GPPD_COLS]  # enforce column order

        # Country tag: first two chars of stem, e.g. 'BE_DIB_2023' -> 'BE'
        chunk["gppd_country"] = path.stem[:2].upper()
        chunks.append(chunk)
        log.info("GPPD: %-25s  -> %d rows loaded", path.name, len(chunk))

    if not chunks:
        log.error("GPPD: every file failed to load --returning empty DataFrame.")
        return pd.DataFrame(columns=GPPD_COLS)

    # ── Concatenate ────────────────────────────────────────────────────────
    df = pd.concat(chunks, ignore_index=True)

    # ── Coerce numeric columns ─────────────────────────────────────────────
    for col in GPPD_NUMERIC_COLS:
        if col in df.columns:
            df[col] = _safe_num(df[col])

    _print_gppd_summary(df)
    return df


def _read_gppd_file(path: Path) -> pd.DataFrame | None:
    """
    Read a single GPPD country file robustly.

    All columns are read as str (dtype=str) to prevent pandas from choking
    on columns that contain both numbers and text in very large files.
    Numeric coercion happens after concatenation in load_gppd().

    Encoding strategy: utf-8 with byte-level error replacement -> latin-1.
    Bad lines are skipped rather than crashing the entire load.
    """
    read_kw = dict(dtype=str, low_memory=False, on_bad_lines="skip")
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", **read_kw)
    except Exception as e1:
        log.warning("GPPD: utf-8 failed for %s (%s) --retrying latin-1 ...",
                    path.name, e1)
    try:
        return pd.read_csv(path, encoding="latin-1", **read_kw)
    except Exception as e2:
        log.error("GPPD: cannot read %s: %s", path.name, e2)
        return None


def _print_gppd_summary(df: pd.DataFrame) -> None:
    summary_cols = [
        "tender_id",
        "buyer_name",
        "buyer_country",
        "bidder_name",
        "tender_finalprice",
        "bid_price",
        "tender_maincpv",
        "cri",
        "corr_singleb",
        "corr_proc",
        "corr_subm",
    ]

    print("\n" + "=" * 62)
    print("  GPPD DATA SUMMARY")
    print("=" * 62)
    print(f"  Total rows loaded  : {len(df):,}")
    if "tender_id" in df.columns:
        print(f"  Unique tenders     : {df['tender_id'].nunique():,}")
    if "tender_year" in df.columns:
        years = df["tender_year"].dropna().astype(str).str[:4]
        if not years.empty:
            print(f"  Year range         : {years.min()}  ->  {years.max()}")
    if "gppd_country" in df.columns:
        counts = df["gppd_country"].value_counts()
        print(f"  Countries loaded   : {len(counts)}")
        for cc, n in counts.items():
            print(f"    {cc}: {n:,} rows")

    print()
    print("  Missing values (%) -- key columns:")
    print(f"  {'Column':<48} {'Missing %':>9}  {'Bar (each # = 5%)'}")
    print("  " + "-" * 74)
    for col in summary_cols:
        if col in df.columns:
            pct = df[col].isna().mean() * 100
            filled = int(pct / 5)
            bar = "#" * filled + "." * (20 - filled)
            print(f"  {col:<48} {pct:>8.1f}%  [{bar}]")

    if "cri" in df.columns:
        cri = df["cri"].dropna()
        if not cri.empty:
            print(f"\n  CRI -- {len(cri):,} non-null values:")
            print(f"    mean={cri.mean():.3f}  median={cri.median():.3f}  "
                  f"p90={cri.quantile(0.9):.3f}  max={cri.max():.3f}")
        hi = (cri >= 0.6).sum()
        print(f"    High-risk rows (CRI >= 0.6): {hi:,}  "
              f"({hi / len(df) * 100:.1f}% of total)")

    print("=" * 62 + "\n")
