"""
iep1_risk_model.py  –  Brain 1: Supervised + Unsupervised Risk Scoring
-----------------------------------------------------------------------
Two models are trained and blended into a single 0-1 risk score:

  Part A  XGBRegressor (supervised)
      Pseudo-labels: CRI (GPPD rows) or rules_score/100 (OCDS rows).
      Excludes "has_price" feature — its r=0.276 correlation with y is a
      data artifact from CRI zero-inflation on unpriced GPPD rows, not a
      genuine risk signal.  IsolationForest still uses it.
      Class imbalance (~10% positive): handled via sample_weight=9 for
      positive rows (y >= 0.5), equivalent to scale_pos_weight=9.

  Part B  IsolationForest (unsupervised)
      Uses all features including has_price.
      Anomaly score is -score_samples(X), min-max normalised to [0,1].

  Blending
      final_score = 0.70 * xgb_score + 0.30 * anomaly_score

  Part C  Inference on a single contract dict
      Runs both models, computes SHAP top-3 features, returns a structured dict.
      Note: buyer/supplier aggregate features default to 0 for unseen entities
      (production deployment would replace these with a lookup service).

  Part D  Evaluation vs rules-engine baseline
      Binarises y at 0.5, computes Precision/Recall/F1/ROC-AUC for both
      the AI model and the rules-engine threshold, produces output/model_vs_baseline.csv.

CLI
---
  python -m src.phase3.iep1_risk_model train    [--ocds path] [--gppd path]
  python -m src.phase3.iep1_risk_model selftest
  python -m src.phase3.iep1_risk_model evaluate [--input path]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_ROOT        = Path(__file__).resolve().parents[2]
_MODELS_DIR  = _ROOT / "models"
_OUTPUT_DIR  = _ROOT / "output"
MODEL_PATH       = _MODELS_DIR / "risk_model.pkl"
ANOMALY_PATH     = _MODELS_DIR / "anomaly_detector.pkl"
SCHEMA_PATH      = _MODELS_DIR / "feature_columns.json"
AGGREGATES_PATH  = _MODELS_DIR / "aggregates.pkl"

# Cached aggregate lookup tables (buyer/supplier → feature values).
# Populated on first call to _load_aggregates().
_AGG: dict | None = None


def _norm_name(s: Any) -> str:
    """
    Normalize a buyer/supplier name to a stable ASCII lowercase lookup key.

    Strips accents (é→e, î→i, ř→r …), lowercases, and strips whitespace so
    names like "SPF Intérieur" and "SPF Interieur" resolve to the same key.
    Applied both when building aggregates.pkl and at inference time.
    """
    import unicodedata
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = s.encode("ascii", "ignore").decode("ascii")
    return s.strip().lower()

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

# "has_price" excluded from XGB — data-artifact correlation with y
XGB_EXCLUDE = {"has_price"}

XGB_PARAMS: dict[str, Any] = dict(
    n_estimators        = 2100,
    max_depth           = 6,
    learning_rate       = 0.05,
    subsample           = 0.8,
    colsample_bytree    = 0.8,
    reg_alpha           = 0.1,
    reg_lambda          = 1.0,
    eval_metric         = "rmse",
    early_stopping_rounds = 50,
    random_state        = 42,
    n_jobs              = -1,
)

ISO_PARAMS: dict[str, Any] = dict(
    n_estimators  = 200,
    contamination = 0.05,
    random_state  = 42,
    n_jobs        = -1,
)

XGB_BLEND        = 0.70
ISO_BLEND        = 0.30
HIGH_THRESHOLD   = 0.50
MEDIUM_THRESHOLD = 0.25
POS_LABEL_WEIGHT = 9.0    # sample weight for positive rows (y >= 0.5)
CV_FOLDS         = 5


# ---------------------------------------------------------------------------
# Model bundle
# ---------------------------------------------------------------------------

@dataclass
class RiskModelBundle:
    """
    All artefacts produced by training, bundled for joblib serialisation.

    Fields
    ------
    xgb              : trained XGBRegressor
    iso              : trained IsolationForest
    xgb_feature_cols : feature list without XGB_EXCLUDE columns
    all_feature_cols : complete FEATURE_COLS list (for IsolationForest)
    iso_min_score    : min of -score_samples on training data (for normalisation)
    iso_max_score    : max of -score_samples on training data
    feature_importance : dict feature → mean |SHAP| on test set
    class_prior      : fraction of positive rows in training set
    model_version    : ISO-8601 timestamp string
    cv_rmse_mean     : mean RMSE across CV folds
    cv_rmse_std      : std  RMSE across CV folds
    test_rmse        : RMSE on held-out test set
    """
    xgb:               Any
    iso:               Any
    xgb_feature_cols:  list[str]
    all_feature_cols:  list[str]
    iso_min_score:     float
    iso_max_score:     float
    feature_importance: dict[str, float] = field(default_factory=dict)
    class_prior:       float = 0.0
    model_version:     str   = ""
    cv_rmse_mean:      float = float("nan")
    cv_rmse_std:       float = float("nan")
    test_rmse:         float = float("nan")

    # ── Scoring helpers ────────────────────────────────────────────────────

    def _iso_norm(self, raw: np.ndarray) -> np.ndarray:
        span = self.iso_max_score - self.iso_min_score + 1e-10
        return np.clip((raw - self.iso_min_score) / span, 0.0, 1.0)

    def xgb_score(self, X: pd.DataFrame) -> np.ndarray:
        Xx = X[self.xgb_feature_cols].values
        return np.clip(self.xgb.predict(Xx), 0.0, 1.0)

    def iso_score(self, X: pd.DataFrame) -> np.ndarray:
        raw = -self.iso.score_samples(X[self.all_feature_cols].values)
        return self._iso_norm(raw)

    def final_score(self, X: pd.DataFrame) -> np.ndarray:
        return XGB_BLEND * self.xgb_score(X) + ISO_BLEND * self.iso_score(X)

    @staticmethod
    def tier(scores: np.ndarray) -> np.ndarray:
        return np.where(scores >= HIGH_THRESHOLD,   "HIGH",
               np.where(scores >= MEDIUM_THRESHOLD, "MEDIUM", "LOW"))


# ---------------------------------------------------------------------------
# Part A – Supervised model (XGBoost Regressor)
# ---------------------------------------------------------------------------

def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
) -> RiskModelBundle:
    """
    Train XGBRegressor on the feature matrix produced by build_feature_matrix().

    Parameters
    ----------
    X    : numeric feature matrix, shape (N, len(FEATURE_COLS))
    y    : continuous target [0,1] — CRI for GPPD, rules_score/100 for OCDS
    meta : identifier columns (tender_id, source, risk_score_rules, ...)

    Returns
    -------
    RiskModelBundle  (XGB trained, ISO not yet fitted — call train_anomaly_detector next)
    """
    from xgboost import XGBRegressor
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.metrics import mean_squared_error

    y_binary = (y >= HIGH_THRESHOLD).astype(int)
    n_pos = int(y_binary.sum())
    n_tot = len(y_binary)
    log.info("IEP1 train: n=%d  positive (y>=0.5)=%d (%.1f%%)", n_tot, n_pos, n_pos/n_tot*100)

    # ── Train / test split ─────────────────────────────────────────────────
    idx = np.arange(len(X))
    idx_tr, idx_te = train_test_split(
        idx, test_size=0.20, random_state=42, stratify=y_binary
    )
    X_tr, X_te = X.iloc[idx_tr], X.iloc[idx_te]
    y_tr, y_te = y.iloc[idx_tr], y.iloc[idx_te]
    y_binary_tr = y_binary.iloc[idx_tr]

    # ── Feature lists ──────────────────────────────────────────────────────
    from src.phase3.features import FEATURE_COLS, save_feature_schema
    all_cols = list(FEATURE_COLS)
    xgb_cols = [c for c in all_cols if c not in XGB_EXCLUDE]
    log.info("IEP1: XGB features = %d (excluded: %s)", len(xgb_cols), sorted(XGB_EXCLUDE))

    X_tr_xgb = X_tr[xgb_cols]
    X_te_xgb = X_te[xgb_cols]

    # ── Sample weights: upweight positive rows ─────────────────────────────
    sw_tr = np.where(y_tr >= HIGH_THRESHOLD, POS_LABEL_WEIGHT, 1.0)

    # ── XGBoost with early stopping ────────────────────────────────────────
    log.info("IEP1: fitting XGBRegressor ...")
    xgb = XGBRegressor(**XGB_PARAMS)
    xgb.fit(
        X_tr_xgb, y_tr,
        sample_weight   = sw_tr,
        eval_set        = [(X_te_xgb, y_te)],
        verbose         = False,
    )
    best_iter = xgb.best_iteration
    log.info("IEP1: XGB best_iteration=%d", best_iter)

    # ── Test RMSE ──────────────────────────────────────────────────────────
    y_pred_te = np.clip(xgb.predict(X_te_xgb.values), 0, 1)
    test_rmse = float(np.sqrt(mean_squared_error(y_te, y_pred_te)))
    log.info("IEP1: test RMSE = %.4f", test_rmse)

    # ── 5-fold stratified cross-validation ────────────────────────────────
    log.info("IEP1: running %d-fold stratified CV ...", CV_FOLDS)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    # Use a lighter model for CV (no early stopping)
    xgb_cv_params = {k: v for k, v in XGB_PARAMS.items()
                     if k not in ("early_stopping_rounds",)}
    xgb_cv_params["n_estimators"] = max(best_iter, 100)
    xgb_cv = XGBRegressor(**xgb_cv_params)

    X_cv  = X[xgb_cols].values
    y_cv  = y.values
    sw_cv = np.where(y_cv >= HIGH_THRESHOLD, POS_LABEL_WEIGHT, 1.0)
    fold_rmses = []
    for tr_idx, val_idx in skf.split(X_cv, y_binary):
        _m = XGBRegressor(**xgb_cv_params)
        _m.fit(X_cv[tr_idx], y_cv[tr_idx], sample_weight=sw_cv[tr_idx])
        _p = np.clip(_m.predict(X_cv[val_idx]), 0, 1)
        fold_rmses.append(float(np.sqrt(mean_squared_error(y_cv[val_idx], _p))))
    cv_rmse = np.array(fold_rmses)
    log.info("IEP1: CV RMSE = %.4f ± %.4f", cv_rmse.mean(), cv_rmse.std())

    print(f"\n  {'-'*52}")
    print(f"  XGBoost training complete")
    print(f"  Best iteration    : {best_iter}")
    print(f"  Test RMSE         : {test_rmse:.4f}")
    print(f"  CV RMSE (5-fold)  : {cv_rmse.mean():.4f} ± {cv_rmse.std():.4f}")
    print(f"  {'-'*52}\n")

    # ── SHAP feature importance (on test set) ──────────────────────────────
    shap_imp, shap_fig_path = _compute_shap(xgb, X_te_xgb, xgb_cols)

    # ── Build initial bundle (ISO filled in by train_anomaly_detector) ─────
    bundle = RiskModelBundle(
        xgb               = xgb,
        iso               = None,     # filled by train_anomaly_detector()
        xgb_feature_cols  = xgb_cols,
        all_feature_cols  = all_cols,
        iso_min_score     = 0.0,
        iso_max_score     = 1.0,
        feature_importance= shap_imp,
        class_prior       = n_pos / n_tot,
        model_version     = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        cv_rmse_mean      = float(cv_rmse.mean()),
        cv_rmse_std       = float(cv_rmse.std()),
        test_rmse         = test_rmse,
    )

    # Attach test indices so evaluate_vs_baseline can use them externally
    bundle._idx_te   = idx_te        # type: ignore[attr-defined]
    bundle._X_te     = X_te          # type: ignore[attr-defined]
    bundle._y_te     = y_te          # type: ignore[attr-defined]
    bundle._meta_te  = meta.iloc[idx_te].reset_index(drop=True)  # type: ignore[attr-defined]

    # Save schema
    save_feature_schema(SCHEMA_PATH)

    return bundle


def _compute_shap(
    xgb_model,
    X_te: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[dict[str, float], Path]:
    """
    Compute SHAP values on the test set, save a beeswarm plot, return mean |SHAP| dict.
    """
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log.info("IEP1: computing SHAP values on %d test rows ...", len(X_te))
    explainer = shap.TreeExplainer(xgb_model)
    sv = explainer.shap_values(X_te.values)  # shape (N, F)

    mean_abs = dict(zip(feature_cols, np.abs(sv).mean(axis=0)))

    # ── Beeswarm summary plot ──────────────────────────────────────────────
    fig_path = _OUTPUT_DIR / "shap_summary.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        shap.summary_plot(sv, X_te.values, feature_names=feature_cols,
                          show=False, max_display=20)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=120, bbox_inches="tight")
        plt.close("all")
        log.info("IEP1: SHAP summary plot saved -> %s", fig_path)
    except Exception as e:
        log.warning("IEP1: could not save SHAP plot: %s", e)

    # Print top 10
    print("  Top 10 features by mean |SHAP|:")
    print(f"  {'Feature':<30}  {'Mean |SHAP|':>12}")
    print("  " + "-" * 44)
    for feat, imp in sorted(mean_abs.items(), key=lambda x: -x[1])[:10]:
        print(f"  {feat:<30}  {imp:>12.5f}")
    print()

    return mean_abs, fig_path


# ---------------------------------------------------------------------------
# Part B – Anomaly detection (IsolationForest)
# ---------------------------------------------------------------------------

def train_anomaly_detector(
    X: pd.DataFrame,
    bundle: RiskModelBundle,
) -> RiskModelBundle:
    """
    Fit an IsolationForest on ALL features (including has_price) and
    attach it to the bundle.  Updates bundle in-place and saves to disk.

    Parameters
    ----------
    X      : full feature matrix (all FEATURE_COLS)
    bundle : partially-trained bundle from train_model()

    Returns
    -------
    The same bundle with iso, iso_min_score, iso_max_score populated.
    """
    from sklearn.ensemble import IsolationForest

    log.info("IEP1: fitting IsolationForest on %d rows x %d features ...",
             len(X), len(bundle.all_feature_cols))

    iso = IsolationForest(**ISO_PARAMS)
    iso.fit(X[bundle.all_feature_cols].values)

    raw = -iso.score_samples(X[bundle.all_feature_cols].values)
    iso_min = float(raw.min())
    iso_max = float(raw.max())

    anomaly_rate = (iso.predict(X[bundle.all_feature_cols].values) == -1).mean()
    log.info("IEP1: IsoForest detected anomaly rate = %.1f%%", anomaly_rate * 100)

    bundle.iso           = iso
    bundle.iso_min_score = iso_min
    bundle.iso_max_score = iso_max

    # Save both model artefacts
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    log.info("IEP1: model bundle saved -> %s", MODEL_PATH)

    return bundle


# ---------------------------------------------------------------------------
# Part C – Inference on a single contract dict
# ---------------------------------------------------------------------------

def predict(
    contract_dict: dict[str, Any],
    bundle: RiskModelBundle | None = None,
) -> dict[str, Any]:
    """
    Score a single contract.

    Parameters
    ----------
    contract_dict : raw contract fields — accepts both pipeline column names
                    (award_value_amount, tenderer_count, ...) and report CSV
                    column names (award_value, num_bidders, ...).
    bundle        : pre-loaded RiskModelBundle; loaded from disk if None.

    Returns
    -------
    dict with keys:
        risk_score    float [0,1]   blended final score
        risk_level    str           HIGH / MEDIUM / LOW
        anomaly_score float [0,1]   Isolation Forest signal
        xgb_score     float [0,1]   XGBoost signal
        top_factors   list[dict]    top-3 SHAP features
        model_version str
    """
    import shap

    if bundle is None:
        bundle = load_model()

    from src.phase3.features import build_feature_matrix

    # Convert single dict → one-row DataFrame
    row_df = pd.DataFrame([contract_dict])

    # build_feature_matrix needs at least a risk_score or risk_level
    # (used to build y proxy); provide a fallback if absent
    if "risk_score" not in row_df.columns:
        row_df["risk_score"] = 0.0
    if "risk_level" not in row_df.columns:
        row_df["risk_level"] = "LOW"

    X_row, _, _ = build_feature_matrix(row_df)

    # Overwrite aggregate cols with training-set lookup values (fixes near-zero
    # defaults that occur when build_feature_matrix sees only 1 row)
    _enrich_aggregates(row_df, X_row)

    # ── XGBoost score ──────────────────────────────────────────────────────
    x_xgb_arr = X_row[bundle.xgb_feature_cols].values
    xgb_s     = float(np.clip(bundle.xgb.predict(x_xgb_arr)[0], 0.0, 1.0))

    # ── IsolationForest score ──────────────────────────────────────────────
    x_iso_arr = X_row[bundle.all_feature_cols].values
    raw_iso   = float(-bundle.iso.score_samples(x_iso_arr)[0])
    iso_s     = float(bundle._iso_norm(np.array([raw_iso]))[0])

    # ── Blend ──────────────────────────────────────────────────────────────
    final_s = XGB_BLEND * xgb_s + ISO_BLEND * iso_s
    level   = ("HIGH"   if final_s >= HIGH_THRESHOLD else
               "MEDIUM" if final_s >= MEDIUM_THRESHOLD else "LOW")

    # ── SHAP top-3 ────────────────────────────────────────────────────────
    explainer  = shap.TreeExplainer(bundle.xgb)
    sv         = explainer.shap_values(x_xgb_arr)[0]   # shape (F,)
    top3_idx   = np.argsort(np.abs(sv))[::-1][:3]
    top_factors = [
        {
            "feature":   bundle.xgb_feature_cols[j],
            "value":     round(float(x_xgb_arr[0, j]), 4),
            "shap":      round(float(sv[j]), 5),
            "direction": "increases_risk" if sv[j] > 0 else "decreases_risk",
        }
        for j in top3_idx
    ]

    return {
        "risk_score":    round(final_s, 4),
        "risk_level":    level,
        "anomaly_score": round(iso_s, 4),
        "xgb_score":     round(xgb_s, 4),
        "top_factors":   top_factors,
        "model_version": bundle.model_version,
    }


# ---------------------------------------------------------------------------
# Part C2 – Batch inference on a DataFrame (used by orchestrator + evaluate)
# ---------------------------------------------------------------------------

def predict_df(
    df:     pd.DataFrame,
    bundle: RiskModelBundle | None = None,
) -> pd.DataFrame:
    """
    Score a DataFrame of contracts with IEP1 (XGBoost + IsolationForest).

    Returns df with three new columns appended:
        ml_score     float [0,1]  blended risk score
        ml_risk      str          HIGH / MEDIUM / LOW
        ml_xgb_prob  float [0,1]  raw XGBoost output (before blending)

    Parameters
    ----------
    df     : DataFrame in pipeline column format (award_value_amount, etc.)
             or report CSV format (award_value, num_bidders, …).
             Missing columns are handled by build_feature_matrix imputation.
    bundle : pre-loaded RiskModelBundle; loaded from disk if None.
    """
    if bundle is None:
        bundle = load_model()

    from src.phase3.features import build_feature_matrix

    df_work = df.copy()
    if "risk_score" not in df_work.columns:
        df_work["risk_score"] = 0.0
    if "risk_level" not in df_work.columns:
        df_work["risk_level"] = "LOW"

    X, _, _ = build_feature_matrix(df_work)

    # Overwrite aggregate cols with training-set lookup values
    _enrich_aggregates(df_work, X)

    xgb_scores = bundle.xgb_score(X)                    # shape (N,)
    iso_scores  = bundle.iso_score(X)                    # shape (N,)
    final       = XGB_BLEND * xgb_scores + ISO_BLEND * iso_scores

    out = df.copy()
    out["ml_score"]    = np.round(final, 4)
    out["ml_risk"]     = bundle.tier(final)
    out["ml_xgb_prob"] = np.round(xgb_scores, 4)
    return out


def explain_shap(
    df:     pd.DataFrame,
    bundle: RiskModelBundle | None = None,
    top_n:  int = 5,
) -> list[dict]:
    """
    Compute per-row SHAP values for a DataFrame of contracts.

    Returns a list (same length as df) of dicts:
        {
          "top_features": [
              {"feature": str, "feature_value": float, "shap_value": float},
              ...                # sorted by |shap_value| descending
          ],
          "base_value": float    # SHAP base (expected model output)
        }

    Parameters
    ----------
    df     : same format as predict_df.
    bundle : pre-loaded RiskModelBundle; loaded from disk if None.
    top_n  : number of top features to return per row.
    """
    import shap as shap_lib

    if bundle is None:
        bundle = load_model()

    from src.phase3.features import build_feature_matrix

    df_work = df.copy()
    if "risk_score" not in df_work.columns:
        df_work["risk_score"] = 0.0
    if "risk_level" not in df_work.columns:
        df_work["risk_level"] = "LOW"

    X, _, _ = build_feature_matrix(df_work)
    _enrich_aggregates(df_work, X)   # fix feature values for single-row inference
    X_xgb   = X[bundle.xgb_feature_cols]

    explainer  = shap_lib.TreeExplainer(bundle.xgb)
    shap_vals  = explainer.shap_values(X_xgb.values)   # shape (N, F)
    base_value = float(explainer.expected_value)

    results = []
    for i in range(len(df)):
        sv      = shap_vals[i]                          # shape (F,)
        row_x   = X_xgb.values[i]
        top_idx = np.argsort(np.abs(sv))[::-1][:top_n]
        top_features = [
            {
                "feature":       bundle.xgb_feature_cols[j],
                "feature_value": round(float(row_x[j]), 4),
                "shap_value":    round(float(sv[j]), 5),
            }
            for j in top_idx
        ]
        results.append({"top_features": top_features, "base_value": base_value})

    return results


# ---------------------------------------------------------------------------
# Part D – Evaluation vs rules-engine baseline
# ---------------------------------------------------------------------------

def evaluate_vs_baseline(
    X_test:    pd.DataFrame,
    y_test:    pd.Series,
    meta_test: pd.DataFrame,
    bundle:    RiskModelBundle,
) -> pd.DataFrame:
    """
    Compare AI model against the rules-engine baseline on the held-out test set.

    Uses meta_test["risk_score_rules"] (rules engine score 0-100) as the
    baseline predictor.  y_test is binarised at 0.5 to form true labels.

    Prints a formatted comparison table and saves:
        output/model_vs_baseline.csv    metrics comparison
        output/plots/roc_curves.png     ROC curves for both models

    Returns
    -------
    pd.DataFrame  with metrics for both models.
    """
    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        roc_auc_score, confusion_matrix,
    )

    y_true = (y_test >= HIGH_THRESHOLD).astype(int).values

    # ── AI model predictions ───────────────────────────────────────────────
    ai_scores  = bundle.final_score(X_test)
    ai_binary  = (ai_scores >= HIGH_THRESHOLD).astype(int)
    ai_auc     = float(roc_auc_score(y_true, ai_scores))

    # ── Rules-engine baseline ──────────────────────────────────────────────
    if "risk_score_rules" in meta_test.columns:
        rules_scores_raw = pd.to_numeric(meta_test["risk_score_rules"], errors="coerce").fillna(0)
        rules_binary     = (rules_scores_raw >= 50).astype(int).values
        rules_scores_norm = (rules_scores_raw / 100).clip(0, 1).values
        rules_auc         = float(roc_auc_score(y_true, rules_scores_norm))
    else:
        log.warning("evaluate: 'risk_score_rules' not in meta — skipping rules baseline")
        rules_binary     = np.zeros(len(y_true), dtype=int)
        rules_auc        = float("nan")

    # ── Metrics ───────────────────────────────────────────────────────────
    def safe_metric(fn, y_t, y_p, **kw):
        try:
            return round(float(fn(y_t, y_p, **kw)), 4)
        except Exception:
            return float("nan")

    rows = []
    for name, binary, auc in [
        ("AI Model",      ai_binary,    ai_auc),
        ("Rules Engine",  rules_binary, rules_auc),
    ]:
        rows.append({
            "model":     name,
            "precision": safe_metric(precision_score, y_true, binary, zero_division=0),
            "recall":    safe_metric(recall_score,    y_true, binary, zero_division=0),
            "f1":        safe_metric(f1_score,        y_true, binary, zero_division=0),
            "roc_auc":   round(auc, 4) if not np.isnan(auc) else float("nan"),
            "tp": int(np.sum((binary == 1) & (y_true == 1))),
            "fp": int(np.sum((binary == 1) & (y_true == 0))),
            "fn": int(np.sum((binary == 0) & (y_true == 1))),
            "tn": int(np.sum((binary == 0) & (y_true == 0))),
        })

    comparison = pd.DataFrame(rows).set_index("model")

    # ── Novel discoveries & corrected false positives ─────────────────────
    ai_only_high   = int(np.sum((ai_binary == 1)    & (rules_binary == 0) & (y_true == 1)))
    rules_fp_fixed = int(np.sum((rules_binary == 1) & (ai_binary == 0)    & (y_true == 0)))

    # ── Print ─────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  EVALUATION: AI Model vs Rules-Engine Baseline")
    print(f"  Test set: {len(y_true):,} rows  |  True HIGH: {y_true.sum():,} ({y_true.mean()*100:.1f}%)")
    print("=" * 70)
    print(f"\n  {'Metric':<14} {'AI Model':>12} {'Rules Engine':>14}")
    print("  " + "-" * 42)
    for col in ["precision", "recall", "f1", "roc_auc"]:
        ai_v = comparison.loc["AI Model", col]
        ru_v = comparison.loc["Rules Engine", col]
        ai_s = f"{ai_v:.4f}" if not np.isnan(ai_v) else "  N/A"
        ru_s = f"{ru_v:.4f}" if not np.isnan(ru_v) else "  N/A"
        print(f"  {col.upper():<14} {ai_s:>12} {ru_s:>14}")

    print(f"\n  Confusion matrices (rows=actual, cols=predicted):")
    for name, binary in [("AI Model", ai_binary), ("Rules Engine", rules_binary)]:
        cm = confusion_matrix(y_true, binary)
        print(f"\n  {name}:")
        print(f"    {'':10}  {'Pred 0':>8}  {'Pred 1':>8}")
        print(f"    {'Actual 0':<10}  {cm[0,0]:>8,}  {cm[0,1]:>8,}")
        print(f"    {'Actual 1':<10}  {cm[1,0]:>8,}  {cm[1,1]:>8,}")

    print(f"\n  HIGH-risk contracts AI finds that rules engine MISSES : {ai_only_high:,}")
    print(f"  FALSE POSITIVES rules engine has that AI rejects      : {rules_fp_fixed:,}")
    print("=" * 70 + "\n")

    # ── Save CSV ───────────────────────────────────────────────────────────
    out_path = _OUTPUT_DIR / "model_vs_baseline.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.reset_index().to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info("Evaluation saved -> %s", out_path)

    # ── ROC curves ────────────────────────────────────────────────────────
    _plot_roc(y_true, ai_scores, rules_scores_norm if "risk_score_rules" in meta_test.columns
              else None)

    return comparison


def _plot_roc(y_true, ai_scores, rules_scores=None) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve, roc_auc_score as _roc_auc

        fig, ax = plt.subplots(figsize=(7, 6))
        fpr, tpr, _ = roc_curve(y_true, ai_scores)
        auc = float(_roc_auc(y_true, ai_scores))
        ax.plot(fpr, tpr, lw=2, label=f"AI Model (AUC={auc:.3f})")

        if rules_scores is not None:
            fpr_r, tpr_r, _ = roc_curve(y_true, rules_scores)
            auc_r = float(_roc_auc(y_true, rules_scores))
            ax.plot(fpr_r, tpr_r, lw=2, ls="--", label=f"Rules Engine (AUC={auc_r:.3f})")

        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curves: AI Model vs Rules Engine")
        ax.legend()
        out = _OUTPUT_DIR / "plots" / "roc_curves.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        log.info("ROC plot saved -> %s", out)
    except Exception as e:
        log.warning("Could not save ROC plot: %s", e)


# ---------------------------------------------------------------------------
# Aggregate lookup tables  (fix for single-row inference)
# ---------------------------------------------------------------------------
# When predict() or predict_df() is called on 1-3 rows, build_feature_matrix()
# can only see that handful of rows, so buyer_tender_count, supplier_win_count,
# etc. collapse to 0 or 1.  The fix: save per-buyer/supplier aggregate stats
# once at training time and look them up at inference time.

def _save_aggregate_tables(X: pd.DataFrame, meta: pd.DataFrame) -> None:
    """
    Build per-buyer and per-supplier aggregate lookup tables from the training
    feature matrix and save to models/aggregates.pkl.

    Called once at the end of _cli_train().  The saved tables are used by
    _enrich_aggregates() at inference time.

    Parameters
    ----------
    X    : training feature matrix (22 cols), index aligned with meta.
    meta : metadata DataFrame from build_feature_matrix(), contains
           buyer_name and supplier_name columns.
    """
    df = X.copy()
    # Normalise keys at build time so inference lookups match even when the
    # source CSV has different encoding (é vs e, leading/trailing spaces, etc.)
    df["_buyer_key"]    = meta["buyer_name"].map(_norm_name)
    df["_supplier_key"] = meta["supplier_name"].map(_norm_name)
    df["_cpv"]          = meta["cpv_code"].values

    # Replace empty strings produced by _norm_name with NaN so dropna works
    df["_buyer_key"]    = df["_buyer_key"].replace("", np.nan)
    df["_supplier_key"] = df["_supplier_key"].replace("", np.nan)

    # Buyer lookup: all rows for the same buyer carry identical aggregate values,
    # so .first() is correct.
    buyer_cols = ["buyer_tender_count", "buyer_single_bid_rate",
                  "buyer_supplier_concentration"]
    buyer_agg = (
        df.dropna(subset=["_buyer_key"])
          .groupby("_buyer_key")[buyer_cols]
          .first()
          .to_dict(orient="index")
    )

    # Supplier lookup
    sup_cols = ["supplier_win_count", "supplier_is_repeat"]
    sup_agg = (
        df.dropna(subset=["_supplier_key"])
          .groupby("_supplier_key")[sup_cols]
          .first()
          .to_dict(orient="index")
    )

    # Supplier + CPV win rate
    sup_cpv_agg = (
        df.dropna(subset=["_supplier_key", "_cpv"])
          .groupby(["_supplier_key", "_cpv"])["supplier_win_rate_cpv"]
          .first()
          .to_dict()   # keys are (normalised_supplier_name, cpv_prefix) tuples
    )
    # Convert tuple keys to strings so joblib serialises them safely
    sup_cpv_agg = {str(k): float(v) for k, v in sup_cpv_agg.items()}

    tables = {
        "buyer":        buyer_agg,
        "supplier":     sup_agg,
        "supplier_cpv": sup_cpv_agg,
    }
    AGGREGATES_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tables, AGGREGATES_PATH)
    log.info(
        "Aggregate tables saved -> %s  (%d buyers, %d suppliers)",
        AGGREGATES_PATH, len(buyer_agg), len(sup_agg),
    )


def _load_aggregates() -> dict | None:
    """Load aggregate tables from disk (cached after first call)."""
    global _AGG
    if _AGG is None and AGGREGATES_PATH.exists():
        _AGG = joblib.load(AGGREGATES_PATH)
    return _AGG


def _invalidate_agg_cache() -> None:
    """Force the next _load_aggregates() call to reload from disk."""
    global _AGG
    _AGG = None


def _enrich_aggregates(input_df: pd.DataFrame, X: pd.DataFrame) -> None:
    """
    Overwrite buyer/supplier aggregate feature columns in X in-place using
    the saved lookup tables.

    For each row, looks up buyer_name → buyer aggregate stats and
    supplier_name → supplier aggregate stats.  Falls back to the feature
    matrix value (near-zero for unknown entities) when no match is found.

    Parameters
    ----------
    input_df : raw input DataFrame passed to predict_df() or predict().
               Must have buyer_name and/or supplier_name columns.
    X        : feature matrix aligned with input_df; modified in-place.
    """
    agg = _load_aggregates()
    if agg is None:
        return

    buyer_agg    = agg.get("buyer", {})
    sup_agg      = agg.get("supplier", {})
    sup_cpv_agg  = agg.get("supplier_cpv", {})

    buyer_feat_cols  = ["buyer_tender_count", "buyer_single_bid_rate",
                        "buyer_supplier_concentration"]
    sup_feat_cols    = ["supplier_win_count", "supplier_is_repeat"]

    for i in range(len(input_df)):
        row = input_df.iloc[i]

        # ── Buyer features ────────────────────────────────────────────────
        buyer_key = _norm_name(row.get("buyer_name") or "")
        if buyer_key and buyer_key in buyer_agg:
            b = buyer_agg[buyer_key]
            for col in buyer_feat_cols:
                if col in X.columns:
                    X.iat[i, X.columns.get_loc(col)] = float(b.get(col, X.iat[i, X.columns.get_loc(col)]))

        # ── Supplier features ─────────────────────────────────────────────
        sup_key = _norm_name(row.get("supplier_name") or row.get("bidder_name") or "")
        if sup_key and sup_key in sup_agg:
            s = sup_agg[sup_key]
            for col in sup_feat_cols:
                if col in X.columns:
                    X.iat[i, X.columns.get_loc(col)] = float(s.get(col, X.iat[i, X.columns.get_loc(col)]))

        # ── Supplier + CPV win rate ───────────────────────────────────────
        cpv = row.get("cpv_code")
        if sup_key and cpv is not None and not (isinstance(cpv, float) and np.isnan(cpv)):
            key = str((sup_key, cpv))
            if key in sup_cpv_agg and "supplier_win_rate_cpv" in X.columns:
                X.iat[i, X.columns.get_loc("supplier_win_rate_cpv")] = sup_cpv_agg[key]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_model() -> RiskModelBundle:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. "
            "Run: python -m src.phase3.iep1_risk_model train"
        )
    # The model was pickled while iep1_risk_model ran as __main__, so
    # RiskModelBundle is stored with module='__main__'.  Temporarily remap
    # sys.modules['__main__'] so joblib can find the class regardless of
    # which module is __main__ at load time.
    _this = sys.modules.get(__name__)
    _prev = sys.modules.get("__main__")
    if _this is not None:
        sys.modules["__main__"] = _this
    try:
        return joblib.load(MODEL_PATH)
    finally:
        if _prev is not None:
            sys.modules["__main__"] = _prev
        elif "main" in sys.modules and sys.modules["__main__"] is _this:
            pass   # leave it; restoring None would break things


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli_train(ocds_path: str, gppd_path: str | None) -> RiskModelBundle:
    from src.phase3.features import build_feature_matrix

    log.info("Loading OCDS from %s ...", ocds_path)
    ocds = pd.read_csv(ocds_path, encoding="utf-8-sig", low_memory=False)
    ocds = ocds.rename(columns={
        "award_value":   "award_value_amount",
        "num_bidders":   "tenderer_count",
        "cpv_code":      "tender_primary_cpv",
        "supplier_name": "supplier_names",
    })

    gppd = None
    if gppd_path:
        log.info("Loading GPPD from %s ...", gppd_path)
        gppd = pd.read_csv(gppd_path, encoding="utf-8-sig", low_memory=False)
        gppd = gppd.rename(columns={
            "award_value":   "tender_finalprice",
            "num_bidders":   "lot_bidscount",
            "cpv_code":      "tender_maincpv",
            "supplier_name": "bidder_name",
        })

    log.info("Building feature matrix ...")
    X, y, meta = build_feature_matrix(ocds, gppd)
    _save_aggregate_tables(X, meta)

    log.info("Part A: training XGBoost ...")
    bundle = train_model(X, y, meta)

    log.info("Part B: training IsolationForest ...")
    bundle = train_anomaly_detector(X, bundle)

    log.info("Part D: evaluating on held-out test set ...")
    evaluate_vs_baseline(bundle._X_te, bundle._y_te, bundle._meta_te, bundle)

    print(f"\nModel version : {bundle.model_version}")
    print(f"Saved to      : {MODEL_PATH}")
    return bundle


def _cli_selftest():
    ocds_path = str(_OUTPUT_DIR / "flagged_contracts_ocds.csv")
    gppd_path = str(_OUTPUT_DIR / "flagged_contracts_gppd.csv")
    bundle = _cli_train(ocds_path, gppd_path)

    # Quick single-row inference check
    sample = {
        "award_value_amount": 2_500_000,
        "tenderer_count":     1,
        "flag_single_bid":    True,
        "flag_repeat_winner": True,
        "flag_abnormal_price":True,
        "flag_price_mismatch":False,
        "risk_score":         75,
        "risk_level":         "HIGH",
    }
    log.info("Running predict() on a sample HIGH-risk contract ...")
    result = predict(sample, bundle)
    print("\n  Sample prediction:")
    print(f"    risk_score   = {result['risk_score']}")
    print(f"    risk_level   = {result['risk_level']}")
    print(f"    xgb_score    = {result['xgb_score']}")
    print(f"    anomaly_score= {result['anomaly_score']}")
    print("    top_factors:")
    for f in result["top_factors"]:
        print(f"      {f['feature']:<30} shap={f['shap']:+.4f}  ({f['direction']})")


if __name__ == "__main__":
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt = "%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="IEP1 risk model")
    parser.add_argument("command", choices=["train", "selftest", "evaluate", "build-aggregates"])
    parser.add_argument("--ocds", default=str(_OUTPUT_DIR / "flagged_contracts_ocds.csv"))
    parser.add_argument("--gppd", default=str(_OUTPUT_DIR / "flagged_contracts_gppd.csv"))
    args = parser.parse_args()

    if args.command in ("train", "selftest"):
        gppd_arg = args.gppd if Path(args.gppd).exists() else None
        if args.command == "selftest":
            _cli_selftest()
        else:
            _cli_train(args.ocds, gppd_arg)
    elif args.command == "evaluate":
        bundle = load_model()
        evaluate_vs_baseline(bundle._X_te, bundle._y_te, bundle._meta_te, bundle)
    elif args.command == "build-aggregates":
        # Rebuild aggregate lookup tables from existing CSVs without retraining.
        # Useful after the model is already trained and you just need aggregates.pkl.
        from src.phase3.features import build_feature_matrix
        gppd_arg = args.gppd if Path(args.gppd).exists() else None
        log.info("Loading OCDS from %s ...", args.ocds)
        ocds = pd.read_csv(args.ocds, encoding="utf-8-sig", low_memory=False)
        ocds = ocds.rename(columns={
            "award_value":   "award_value_amount",
            "num_bidders":   "tenderer_count",
            "cpv_code":      "tender_primary_cpv",
            "supplier_name": "supplier_names",
        })
        gppd = None
        if gppd_arg:
            log.info("Loading GPPD from %s ...", gppd_arg)
            gppd = pd.read_csv(gppd_arg, encoding="utf-8-sig", low_memory=False)
            gppd = gppd.rename(columns={
                "award_value":   "tender_finalprice",
                "num_bidders":   "lot_bidscount",
                "cpv_code":      "tender_maincpv",
                "supplier_name": "bidder_name",
            })
        log.info("Building feature matrix (for aggregates only) ...")
        X, y, meta = build_feature_matrix(ocds, gppd)
        _save_aggregate_tables(X, meta)
        log.info("Done.")
