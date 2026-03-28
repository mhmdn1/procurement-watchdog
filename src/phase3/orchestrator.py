"""
orchestrator.py  -  FastAPI service combining IEP1 + IEP2
----------------------------------------------------------
Exposes a REST API so dashboards, audit management systems, and notebooks can
request AI risk scores and narrative explanations without importing the Python
modules directly.

Endpoints
---------
POST /analyze
    Score and optionally explain a single contract by ID.
    Looks up the contract in the in-memory OCDS/GPPD DataFrames, runs IEP1
    (XGBoost + IsolationForest), then calls IEP2 (Groq/Claude explanation)
    if include_explanation=True.

POST /analyze/batch
    Score up to 50 contracts at once.
    Results sorted by risk_score descending.
    Rate-limited to 10 requests per minute per client IP.

GET /health
    Returns model version, last-trained date, and dataset stats.

GET /stats
    Returns today's analysis totals: count, HIGH/MEDIUM/LOW distribution,
    top-5 riskiest contracts seen today.

Startup
-------
On startup the server:
  1. Loads models/risk_model.pkl (IEP1 bundle)
  2. Loads output/flagged_contracts_ocds.csv and output/flagged_contracts_gppd.csv
     into memory for O(1) contract lookup.
  3. Logs "Models loaded. Ready to analyse contracts."

Usage
-----
    uvicorn src.phase3.orchestrator:app --host 0.0.0.0 --port 8000 --reload

    # or from the project root:
    python -m uvicorn src.phase3.orchestrator:app --port 8000
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status

# Load .env at import time (override=True so .env always wins over stale shell vars)
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)

_ROOT       = Path(__file__).resolve().parents[2]
_OUTPUT_DIR = _ROOT / "output"

# ---------------------------------------------------------------------------
# Global singletons (populated at startup)
# ---------------------------------------------------------------------------
_bundle:    Any       = None   # RiskModelBundle
_ocds_df:   pd.DataFrame | None = None
_gppd_df:   pd.DataFrame | None = None
_load_ts:   str       = ""     # ISO timestamp of last model load

# Today's rolling stats (reset at midnight)
_stats: dict = {
    "date":              str(date.today()),
    "total_analyzed":    0,
    "risk_distribution": {"HIGH": 0, "MEDIUM": 0, "LOW": 0},
    "top_today":         [],   # list of {contract_id, risk_score, risk_level}
}

# Phase 2 dataset-level counts (computed once at startup from loaded CSVs)
_dataset_stats: dict = {
    "total":        0,
    "distribution": {"HIGH": 0, "MEDIUM": 0, "LOW": 0},
}

# ---------------------------------------------------------------------------
# Per-IP rate limiter  (10 batch requests / 60 s)
# ---------------------------------------------------------------------------
_rate_store: dict[str, list[float]] = defaultdict(list)
_RATE_LIMIT  = 10
_RATE_WINDOW = 60   # seconds


def _check_rate_limit(ip: str) -> bool:
    now     = time.monotonic()
    bucket  = _rate_store[ip]
    # Evict timestamps outside the window
    _rate_store[ip] = [t for t in bucket if now - t < _RATE_WINDOW]
    if len(_rate_store[ip]) >= _RATE_LIMIT:
        return False
    _rate_store[ip].append(now)
    return True


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bundle, _ocds_df, _gppd_df, _load_ts, _dataset_stats

    # Load IEP1 model
    try:
        from src.phase3.iep1_risk_model import load_model
        _bundle  = load_model()
        _load_ts = datetime.now(timezone.utc).isoformat()
        log.info("IEP1 model loaded  version=%s", _bundle.model_version)
    except Exception as exc:
        log.warning("Could not load IEP1 model: %s  -- /analyze will return 503", exc)

    # Load OCDS contracts into memory
    ocds_path = _OUTPUT_DIR / "flagged_contracts_ocds.csv"
    if ocds_path.exists():
        _ocds_df = pd.read_csv(ocds_path, low_memory=False)
        log.info("OCDS contracts loaded: %d rows", len(_ocds_df))
    else:
        log.warning("OCDS CSV not found at %s", ocds_path)

    # Load GPPD contracts into memory
    gppd_path = _OUTPUT_DIR / "flagged_contracts_gppd.csv"
    if gppd_path.exists():
        _gppd_df = pd.read_csv(gppd_path, low_memory=False)
        log.info("GPPD contracts loaded: %d rows", len(_gppd_df))
    else:
        log.warning("GPPD CSV not found at %s", gppd_path)

    # Pre-compute dataset-level risk distribution from loaded CSVs
    dfs_for_stats = [df for df in [_ocds_df, _gppd_df] if df is not None]
    if dfs_for_stats:
        combined = pd.concat(dfs_for_stats, ignore_index=True)
        vc = combined["risk_level"].value_counts().to_dict() if "risk_level" in combined.columns else {}
        _dataset_stats["total"]        = len(combined)
        _dataset_stats["distribution"] = {
            "HIGH":   int(vc.get("HIGH",   0)),
            "MEDIUM": int(vc.get("MEDIUM", 0)),
            "LOW":    int(vc.get("LOW",    0)),
        }
        log.info("Dataset stats: total=%d  HIGH=%d  MEDIUM=%d  LOW=%d",
                 _dataset_stats["total"],
                 _dataset_stats["distribution"]["HIGH"],
                 _dataset_stats["distribution"]["MEDIUM"],
                 _dataset_stats["distribution"]["LOW"])

    # Re-load .env inside lifespan so the key is available even if the module
    # was imported before the file existed (e.g. during hot-reload).
    _env_path = _ROOT / ".env"
    if _env_path.exists():
        load_dotenv(_env_path, override=True)
        log.info(".env loaded from %s", _env_path)
    else:
        log.warning(".env not found at %s — set GROQ_API_KEY as an environment variable", _env_path)

    # Log API key status so startup failures are visible in the console
    for var in ("GROQ_API_KEY", "GROK_API_KEY", "ANTHROPIC_API_KEY"):
        val = os.environ.get(var)
        if val:
            log.info("%s is SET (%s...)", var, val[:8])
        else:
            log.warning("%s is NOT SET — AI explanations will fail if this backend is active", var)

    log.info("Models loaded. Ready to analyse contracts.")
    yield
    log.info("Orchestrator shutting down.")


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title       = "Procurement Watchdog API",
    description = "Phase 3 AI risk scoring and explanation layer (IEP1 + IEP2).",
    version     = "1.0.0",
    lifespan    = lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["http://localhost:3000", "http://localhost:8080",
                         "http://127.0.0.1:3000", "http://127.0.0.1:8080"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler  (never expose stack traces)
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def _global_exc_handler(request: Request, exc: Exception) -> JSONResponse:
    log.error("Unhandled error on %s %s: %s", request.method, request.url, exc,
              exc_info=True)
    return JSONResponse(
        status_code = 500,
        content     = {"detail": "Internal server error. Please contact the system administrator."},
    )


# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def _log_requests(request: Request, call_next):
    t0       = time.monotonic()
    response = await call_next(request)
    ms       = int((time.monotonic() - t0) * 1000)
    log.info("%s %s  status=%d  %dms",
             request.method, request.url.path, response.status_code, ms)
    return response


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    contract_id:         str
    source:              str  = Field(default="auto", pattern="^(ocds|gppd|auto)$")
    include_explanation: bool = True


class BatchAnalyzeRequest(BaseModel):
    contract_ids:        list[str]
    source:              str  = Field(default="auto", pattern="^(ocds|gppd|auto)$")
    include_explanation: bool = False   # default False for batch — saves API credits

    @field_validator("contract_ids")
    @classmethod
    def _max_50(cls, v: list[str]) -> list[str]:
        if len(v) > 50:
            raise ValueError("Maximum 50 contract IDs per batch request.")
        return v


class AuditReport(BaseModel):
    contract_id:        str
    buyer_name:         str | None
    supplier_name:      str | None
    award_value:        float | None
    cpv_code:           str | None
    risk_score:         float    = Field(description="Blended ML risk score 0-1")
    risk_level:         str      = Field(description="HIGH / MEDIUM / LOW")
    top_factors:        list[dict[str, Any]] = Field(default_factory=list)
    explanation:        dict | None = None
    anomaly_score:      float
    flags_triggered:    list[str]
    processing_time_ms: int
    model_version:      str
    data_source:        str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_BOOL_ARTIFACTS = {"t", "f", "true", "false", "nan", "none", ""}

def _clean_cpv(raw: Any) -> str | None:
    """Normalise CPV codes from both sources.

    - OCDS stores them as floats (e.g. 90910000.0) → strip '.0'
    - GPPD tender_maincpv is a boolean flag (True/False → 't'/'f') → return None
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s.lower() in _BOOL_ARTIFACTS or len(s) <= 1:
        return None
    return s


def _score_df_upload(df: pd.DataFrame, bundle: Any, source: str) -> pd.DataFrame:
    """
    Direct inference path for uploaded CSVs.

    Bypasses build_feature_matrix() so the verbose FEATURE MATRIX SUMMARY is
    never printed and the target y is never computed (inference needs no labels).
    """
    from src.phase3.features import _normalize, _build_X, _impute
    from src.phase3.iep1_risk_model import _enrich_aggregates, XGB_BLEND, ISO_BLEND

    norm      = _normalize(df, source)
    X_raw     = _build_X(norm)
    X         = _impute(X_raw, norm["_cpv_prefix"].reset_index(drop=True))
    _enrich_aggregates(df, X)

    xgb_scores = bundle.xgb_score(X)
    iso_scores  = bundle.iso_score(X)
    final       = XGB_BLEND * xgb_scores + ISO_BLEND * iso_scores

    out = df.copy()
    out["ml_score"]    = np.round(final, 4)
    out["ml_risk"]     = bundle.tier(final)
    out["ml_xgb_prob"] = np.round(xgb_scores, 4)
    return out


def _explain_shap_upload(
    df: pd.DataFrame,
    bundle: Any,
    source: str,
    top_n: int = 5,
) -> list[dict]:
    """
    SHAP for uploaded CSVs using the direct inference path (no build_feature_matrix).
    df should already be the pre-filtered subset of rows to explain.
    """
    import shap as shap_lib
    from src.phase3.features import _normalize, _build_X, _impute
    from src.phase3.iep1_risk_model import _enrich_aggregates

    norm  = _normalize(df, source)
    X_raw = _build_X(norm)
    X     = _impute(X_raw, norm["_cpv_prefix"].reset_index(drop=True))
    _enrich_aggregates(df, X)

    X_xgb      = X[bundle.xgb_feature_cols]
    explainer  = shap_lib.TreeExplainer(bundle.xgb)
    shap_vals  = explainer.shap_values(X_xgb.values)
    base_value = float(explainer.expected_value)

    results = []
    for i in range(len(df)):
        sv      = shap_vals[i]
        row_x   = X_xgb.values[i]
        top_idx = np.argsort(np.abs(sv))[::-1][:top_n]
        results.append({
            "top_features": [
                {
                    "feature":       bundle.xgb_feature_cols[j],
                    "feature_value": round(float(row_x[j]), 4),
                    "shap_value":    round(float(sv[j]), 5),
                }
                for j in top_idx
            ],
            "base_value": base_value,
        })
    return results


def _require_model():
    if _bundle is None:
        raise HTTPException(
            status_code = 503,
            detail      = "IEP1 model not loaded. Run: python -m src.phase3.iep1_risk_model train",
        )


def _lookup_contract(contract_id: str, source: str) -> tuple[pd.Series, str]:
    """Find the contract row by ID.  Returns (row, actual_source).  Raises 404 if not found.

    When source='auto', tries OCDS then GPPD.
    When source='ocds' or 'gppd', tries the specified dataset first, then falls
    back to the other so that mismatched source hints don't cause spurious 404s.
    """
    if source == "gppd":
        candidates = [("gppd", _gppd_df), ("ocds", _ocds_df)]
    else:  # "ocds" or "auto"
        candidates = [("ocds", _ocds_df), ("gppd", _gppd_df)]

    for src_name, df in candidates:
        if df is None:
            continue
        id_col = "tender_id" if "tender_id" in df.columns else df.columns[0]
        matches = df[df[id_col].astype(str) == str(contract_id)]
        if not matches.empty:
            return matches.iloc[0], src_name

    raise HTTPException(
        status_code = 404,
        detail      = f"Contract '{contract_id}' not found in any loaded dataset.",
    )


def _parse_flags(flags_str: Any) -> list[str]:
    """Parse 'single_bid, repeat_winner' → ['single_bid', 'repeat_winner']."""
    if not flags_str or (isinstance(flags_str, float) and np.isnan(flags_str)):
        return []
    return [f.strip() for f in str(flags_str).split(",") if f.strip()]


def _update_stats(report: AuditReport) -> None:
    """Update rolling daily stats.  Thread-safe enough for single-process use."""
    today = str(date.today())
    if _stats["date"] != today:
        _stats["date"]              = today
        _stats["total_analyzed"]    = 0
        _stats["risk_distribution"] = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
        _stats["top_today"]         = []

    _stats["total_analyzed"] += 1
    _stats["risk_distribution"][report.risk_level] = (
        _stats["risk_distribution"].get(report.risk_level, 0) + 1
    )

    _stats["top_today"].append({
        "contract_id": report.contract_id,
        "risk_score":  report.risk_score,
        "risk_level":  report.risk_level,
        "buyer_name":  report.buyer_name,
    })
    # Keep only top 5 by risk_score
    _stats["top_today"].sort(key=lambda x: x["risk_score"], reverse=True)
    _stats["top_today"] = _stats["top_today"][:5]


async def _score_contract(row: pd.Series, source: str) -> dict:
    """
    Run IEP1 on a single contract row in a thread pool so the event loop
    isn't blocked by CPU-bound scikit-learn / XGBoost inference.
    """
    from src.phase3.iep1_risk_model import predict_df, explain_shap

    loop   = asyncio.get_event_loop()
    df_row = pd.DataFrame([row.to_dict()])

    # Rename report CSV columns to match pipeline expected names so aggregate
    # lookup keys (buyer_name, supplier_name) are preserved
    scored = await loop.run_in_executor(
        None, lambda: predict_df(df_row, bundle=_bundle)
    )
    shap_result = await loop.run_in_executor(
        None, lambda: explain_shap(df_row, bundle=_bundle, top_n=3)
    )

    scored_row = scored.iloc[0]
    top_factors = [
        {
            "feature":   f["feature"],
            "value":     f["feature_value"],
            "shap_value": f["shap_value"],
            "direction": "increases_risk" if f["shap_value"] > 0 else "decreases_risk",
        }
        for f in (shap_result[0]["top_features"] if shap_result else [])
    ]

    return {
        "risk_score":    float(scored_row["ml_score"]),
        "risk_level":    str(scored_row["ml_risk"]),
        "anomaly_score": float(scored_row["ml_score"])
                         - float(scored_row["ml_xgb_prob"]) * 0.7,
        "xgb_score":     float(scored_row["ml_xgb_prob"]),
        "top_factors":   top_factors,
        "model_version": _bundle.model_version,
    }


async def _explain_contract(row: pd.Series, iep1_result: dict) -> dict | None:
    """Call IEP2 generate_explanation() asynchronously."""
    try:
        from src.phase3.iep2_explainer import generate_explanation
        loop         = asyncio.get_event_loop()
        contract_dict = {k: v for k, v in row.to_dict().items()
                         if v is not None and v == v}   # drop NaN
        explanation  = await loop.run_in_executor(
            None,
            lambda: generate_explanation(contract_dict, iep1_result),
        )
        return explanation
    except Exception as exc:
        log.warning("IEP2 explanation failed: %s", exc)
        return {"summary": "Explanation unavailable", "error": str(exc)}


def _build_report(
    contract_id:    str,
    row:            pd.Series,
    iep1_result:    dict,
    explanation:    dict | None,
    source:         str,
    elapsed_ms:     int,
) -> AuditReport:
    return AuditReport(
        contract_id        = contract_id,
        buyer_name         = str(row.get("buyer_name", "")) or None,
        supplier_name      = str(row.get("supplier_name", "")) or None,
        award_value        = float(row["award_value"])
                             if "award_value" in row.index
                             and row["award_value"] == row["award_value"]
                             else None,
        cpv_code           = _clean_cpv(row.get("cpv_code")),
        risk_score         = round(iep1_result["risk_score"], 4),
        risk_level         = iep1_result["risk_level"],
        top_factors        = iep1_result.get("top_factors", []),
        explanation        = explanation,
        anomaly_score      = round(float(iep1_result.get("anomaly_score", 0)), 4),
        flags_triggered    = _parse_flags(row.get("flags_triggered")),
        processing_time_ms = elapsed_ms,
        model_version      = iep1_result.get("model_version", "unknown"),
        data_source        = source.upper(),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Return model status, version, dataset sizes, and last-loaded timestamp."""
    return {
        "status":         "ok",
        "model_loaded":   _bundle is not None,
        "model_version":  _bundle.model_version if _bundle else None,
        "last_loaded":    _load_ts,
        "ocds_rows":      len(_ocds_df) if _ocds_df is not None else 0,
        "gppd_rows":      len(_gppd_df) if _gppd_df is not None else 0,
        "explainer_backend": os.environ.get("EXPLAINER_BACKEND", "groq"),
        "groq_key_set":   bool(os.environ.get("GROQ_API_KEY")),
    }


@app.get("/stats")
async def stats():
    """Return today's AI analysis totals plus Phase 2 dataset-level counts."""
    return {
        "date":              _stats["date"],
        "total_analyzed":    _stats["total_analyzed"],
        "risk_distribution": _stats["risk_distribution"],
        "top_5_today":       _stats["top_today"],
        # Phase 2 flagged dataset totals (always non-zero once CSVs are loaded)
        "dataset_total":        _dataset_stats["total"],
        "dataset_distribution": _dataset_stats["distribution"],
    }


@app.get("/contracts")
async def get_contracts(
    min_score:  float       = Query(default=0,     ge=0, le=100),
    limit:      int         = Query(default=50,    ge=1, le=500),
    page:       int         = Query(default=1,     ge=1),
    source:     str         = Query(default="all", pattern="^(ocds|gppd|all)$"),
    risk_level: str | None  = Query(default=None),
    search:     str         = Query(default=""),
):
    """
    Return paginated Phase 2 flagged contracts sorted by risk_score descending.
    Used by the dashboard to populate the main table without calling IEP1.
    """
    # Assemble requested sources
    frames: list[pd.DataFrame] = []
    if source in ("ocds", "all") and _ocds_df is not None:
        tmp = _ocds_df.copy()
        tmp["_source"] = "OCDS"
        frames.append(tmp)
    if source in ("gppd", "all") and _gppd_df is not None:
        tmp = _gppd_df.copy()
        tmp["_source"] = "GPPD"
        frames.append(tmp)

    if not frames:
        return {"contracts": [], "total": 0, "page": page, "pages": 0}

    df = pd.concat(frames, ignore_index=True)

    # ── Deduplicate: keep one row per tender_id (highest risk_score wins) ────
    # GPPD has one row per lot/bid so the same tender_id can appear 100+ times.
    df = (
        df.sort_values("risk_score", ascending=False, na_position="last")
          .drop_duplicates(subset="tender_id", keep="first")
    )

    # ── Filters ──────────────────────────────────────────────────────────────
    if min_score > 0 and "risk_score" in df.columns:
        df = df[df["risk_score"] >= min_score]

    if risk_level and risk_level.upper() in ("HIGH", "MEDIUM", "LOW"):
        df = df[df["risk_level"] == risk_level.upper()]

    if search:
        s    = search.strip().lower()
        mask = (
            df["buyer_name"].fillna("").str.lower().str.contains(s, regex=False)
            | df["supplier_name"].fillna("").str.lower().str.contains(s, regex=False)
        )
        df = df[mask]

    # Already sorted by risk_score from dedup step above; re-sort to be safe.
    df = df.sort_values("risk_score", ascending=False, na_position="last")

    total = len(df)
    pages = max(1, math.ceil(total / limit))
    df    = df.iloc[(page - 1) * limit : page * limit]

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _val(row: pd.Series, col: str, default: Any = None) -> Any:
        v = row.get(col, default)
        return None if (v != v) else v   # NaN → None

    # ── Serialize ─────────────────────────────────────────────────────────────
    contracts = [
        {
            "contract_id":     str(_val(row, "tender_id", "")),
            "buyer_name":      _val(row, "buyer_name"),
            "supplier_name":   _val(row, "supplier_name"),
            "award_value":     float(_val(row, "award_value", 0)) if _val(row, "award_value") is not None else None,
            "cpv_code":        _clean_cpv(_val(row, "cpv_code")),
            "risk_score":      float(_val(row, "risk_score", 0)),
            "risk_level":      str(_val(row, "risk_level", "LOW")),
            "flags_triggered": _parse_flags(_val(row, "flags_triggered")),
            "source":          str(row.get("_source", "")),
        }
        for _, row in df.iterrows()
    ]

    return {"contracts": contracts, "total": total, "page": page, "pages": pages}


_GPPD_SIGNALS = frozenset({
    "corr_singleb", "cri", "lot_bidscount", "tender_finalprice",
    "bidder_name", "lot_id", "bid_price",
})
_IDENTITY_COLS = frozenset({
    "buyer_name", "supplier_name", "tender_id", "id", "bidder_name",
})
_VALUE_COLS = frozenset({
    "award_value", "tender_finalprice", "value_amount", "award_value_amount",
})


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    """
    Accept a CSV file with procurement data, run IEP1 AI scoring on all rows,
    and return results sorted by risk_score descending.

    - Auto-detects OCDS vs GPPD format from column names.
    - Max file size: 50 MB.
    - Processing timeout: 120 s.
    """
    _require_model()

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    # Read + size check
    data = await file.read()
    if len(data) > 200 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 200 MB limit.")

    # Parse CSV
    try:
        df = pd.read_csv(io.BytesIO(data), low_memory=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV contains no data rows.")

    # Validate that it looks like procurement data
    lower_cols = {c.lower() for c in df.columns}
    if not (lower_cols & _IDENTITY_COLS) and not (lower_cols & _VALUE_COLS):
        raise HTTPException(
            status_code=400,
            detail=(
                "CSV must contain at least one of: "
                "buyer_name, supplier_name, tender_id, award_value, tender_finalprice."
            ),
        )

    # Detect source
    detected_source = "gppd" if lower_cols & _GPPD_SIGNALS else "ocds"

    # Run IEP1 via direct inference path (bypasses build_feature_matrix / _print_summary)
    t0   = time.monotonic()
    loop = asyncio.get_event_loop()

    try:
        scored = await asyncio.wait_for(
            loop.run_in_executor(None, lambda: _score_df_upload(df, _bundle, detected_source)),
            timeout=300.0,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Processing timed out after 300 seconds.")

    # SHAP — best-effort, capped to top 200 rows by ml_score so it completes quickly
    # and provides SHAP data for the highest-risk contracts (the ones users will click on).
    shap_rows: list[dict] = [{"top_features": []}] * len(scored)
    try:
        n_shap  = min(200, len(scored))
        top_pos = scored["ml_score"].nlargest(n_shap).index.tolist()
        df_top  = df.iloc[top_pos].reset_index(drop=True)
        raw_shap = await asyncio.wait_for(
            loop.run_in_executor(
                None,
                lambda: _explain_shap_upload(df_top, _bundle, detected_source, top_n=5),
            ),
            timeout=30.0,
        )
        for enum_i, orig_pos in enumerate(top_pos):
            shap_rows[orig_pos] = raw_shap[enum_i]
    except asyncio.TimeoutError:
        log.warning("SHAP timed out on uploaded CSV (%d rows) — skipping", len(df))
    except Exception as exc:
        log.warning("SHAP failed on uploaded CSV: %s", exc)

    elapsed_ms = int((time.monotonic() - t0) * 1000)

    # Serialize
    contracts = []
    for pos, (_, row) in enumerate(scored.iterrows()):
        # Contract ID — try several column names
        tid = ""
        for id_col in ("tender_id", "_link_main", "id", "lot_id"):
            v = row.get(id_col)
            if v is not None and v == v:   # not NaN
                tid = str(v)
                break
        if not tid:
            tid = str(pos + 1)

        # Award value — try multiple column names
        av: float | None = None
        for vc in ("award_value", "tender_finalprice", "award_value_amount", "value_amount"):
            v = row.get(vc)
            if v is not None and v == v:
                try:
                    av = float(v)
                    break
                except (TypeError, ValueError):
                    pass

        # Supplier name — GPPD may use bidder_name
        supplier = str(row.get("supplier_name") or row.get("bidder_name") or "") or None

        # SHAP top factors
        top_factors = []
        if pos < len(shap_rows) and shap_rows[pos]:
            for f in shap_rows[pos].get("top_features", []):
                top_factors.append({
                    "feature":    f["feature"],
                    "value":      f["feature_value"],
                    "shap_value": f["shap_value"],
                    "direction":  "increases_risk" if f["shap_value"] > 0 else "decreases_risk",
                })

        contracts.append({
            "contract_id":     tid,
            "buyer_name":      str(row.get("buyer_name", "")) or None,
            "supplier_name":   supplier,
            "award_value":     av,
            "cpv_code":        _clean_cpv(row.get("cpv_code") or row.get("tender_maincpv")),
            "ai_score":        round(float(row["ml_score"]), 4),
            "ai_level":        str(row["ml_risk"]),
            "flags_triggered": _parse_flags(row.get("flags_triggered")),
            "top_factors":     top_factors,
            "source":          detected_source.upper(),
        })

    contracts.sort(key=lambda c: c["ai_score"], reverse=True)

    high_count   = sum(1 for c in contracts if c["ai_level"] == "HIGH")
    medium_count = sum(1 for c in contracts if c["ai_level"] == "MEDIUM")
    low_count    = sum(1 for c in contracts if c["ai_level"] == "LOW")

    log.info(
        "upload: %d rows  source=%s  HIGH=%d  MED=%d  LOW=%d  %dms",
        len(contracts), detected_source.upper(),
        high_count, medium_count, low_count, elapsed_ms,
    )

    return {
        "contracts":          contracts,
        "total":              len(contracts),
        "high_count":         high_count,
        "medium_count":       medium_count,
        "low_count":          low_count,
        "detected_source":    detected_source.upper(),
        "processing_time_ms": elapsed_ms,
    }


class ExplainDirectRequest(BaseModel):
    contract:    dict[str, Any]
    iep1_result: dict[str, Any]


@app.post("/explain-direct")
async def explain_direct(req: ExplainDirectRequest):
    """
    Generate an IEP2 narrative explanation from a full contract dict.

    Unlike POST /analyze this does NOT look up a contract by ID — the caller
    passes the contract data directly.  Used by the upload results page where
    contracts come from user-uploaded CSVs that are not in the pre-loaded datasets.
    """
    t0 = time.monotonic()
    explanation = await _explain_contract(pd.Series(req.contract), req.iep1_result)
    return {
        "explanation":        explanation,
        "processing_time_ms": int((time.monotonic() - t0) * 1000),
    }


@app.post("/analyze", response_model=AuditReport)
async def analyze_single(req: AnalyzeRequest, request: Request):
    """
    Score and (optionally) explain a single contract by ID.

    Steps:
      a. Look up the contract row from the in-memory DataFrame.
      b. Run IEP1 (XGBoost + IsolationForest) in a thread pool.
      c. If include_explanation=True: call IEP2 (Groq/Claude) after IEP1.
      d. Return a merged AuditReport.
    """
    _require_model()
    t0           = time.monotonic()
    row, src     = _lookup_contract(req.contract_id, req.source)

    # Step b — IEP1
    iep1_result = await _score_contract(row, src)

    # Step c — IEP2 (async, after IEP1 result is ready)
    explanation: dict | None = None
    if req.include_explanation:
        explanation = await _explain_contract(row, iep1_result)

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    report     = _build_report(
        req.contract_id, row, iep1_result, explanation, src, elapsed_ms
    )
    _update_stats(report)

    log.info(
        "analyze contract_id=%s  risk_level=%s  score=%.4f  ms=%d",
        req.contract_id, report.risk_level, report.risk_score, elapsed_ms,
    )
    return report


@app.post("/analyze/batch")
async def analyze_batch(req: BatchAnalyzeRequest, request: Request) -> list[AuditReport]:
    """
    Score up to 50 contracts in one request.
    Rate-limited to 10 calls per minute per client IP.
    Results are sorted by risk_score descending.
    """
    _require_model()

    # Rate limit check
    client_ip = request.client.host if request.client else "unknown"
    if not _check_rate_limit(client_ip):
        raise HTTPException(
            status_code = status.HTTP_429_TOO_MANY_REQUESTS,
            detail      = f"Rate limit exceeded: max {_RATE_LIMIT} batch requests per {_RATE_WINDOW}s.",
        )

    t0 = time.monotonic()

    # Run all contracts concurrently
    async def _process_one(contract_id: str) -> AuditReport | None:
        try:
            row, src    = _lookup_contract(contract_id, req.source)
            iep1_result = await _score_contract(row, src)
            explanation = await _explain_contract(row, iep1_result) \
                          if req.include_explanation else None
            ct_ms  = int((time.monotonic() - t0) * 1000)
            report = _build_report(
                contract_id, row, iep1_result, explanation, src, ct_ms
            )
            _update_stats(report)
            return report
        except HTTPException:
            raise
        except Exception as exc:
            log.warning("Batch: error on contract %s: %s", contract_id, exc)
            return None

    tasks   = [_process_one(cid) for cid in req.contract_ids]
    results = await asyncio.gather(*tasks, return_exceptions=False)

    # Filter None (errors) and sort by risk_score descending
    reports = [r for r in results if r is not None]
    reports.sort(key=lambda r: r.risk_score, reverse=True)

    log.info(
        "batch: %d contracts in %dms  HIGH=%d  MEDIUM=%d  LOW=%d",
        len(reports),
        int((time.monotonic() - t0) * 1000),
        sum(1 for r in reports if r.risk_level == "HIGH"),
        sum(1 for r in reports if r.risk_level == "MEDIUM"),
        sum(1 for r in reports if r.risk_level == "LOW"),
    )
    return reports


# ---------------------------------------------------------------------------
# Backward-compat endpoints (old design, kept for existing clients)
# ---------------------------------------------------------------------------

@app.get("/predict")
async def predict_redirect():
    """Legacy endpoint — use POST /analyze instead."""
    return {"detail": "This endpoint has been replaced. Use POST /analyze."}
