"""
evaluate.py  -  Full Evaluation: AI Model vs Phase 2 Rules-Engine Baseline
---------------------------------------------------------------------------
Uses the 20% held-out test set saved inside the RiskModelBundle to compare
the XGBoost + IsolationForest AI model against the rules-engine baseline.

Evaluation axes
---------------
1. Precision / Recall / F1 / ROC-AUC
   True labels: y_te >= 0.5 (binarised continuous target).
   AI predictions: final_score >= HIGH_THRESHOLD (0.5).
   Rules predictions: risk_score_rules >= 50.

2. Discovery & false-positive correction
   - Contracts AI flags HIGH that rules engine misses entirely (novel detections).
   - Contracts rules engine flags HIGH that AI correctly rejects (FP correction).

3. Disagreement deep-dives (5 cases, both directions)
   - AI HIGH / Rules LOW: model spotted a pattern rules didn't encode.
   - Rules HIGH / AI LOW: likely false positive the model de-weighted.
   Per-case SHAP top-5 features explain *why* the AI diverged.

4. Score correlation (Spearman rank) and tier confusion matrix.

Outputs
-------
  output/phase3_evaluation.csv     full test set with ai/rules scores + category
  output/plots/roc_curves.png      regenerated from evaluate_vs_baseline()
  output/plots/eval_confusion.png  tier confusion matrix (3x3)

CLI
---
  python -m src.phase3.evaluate
  python -m src.phase3.evaluate --threshold 0.45   # adjust HIGH threshold
"""

from __future__ import annotations

import io
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_ROOT       = Path(__file__).resolve().parents[2]
_OUTPUT_DIR = _ROOT / "output"
_PLOTS_DIR  = _OUTPUT_DIR / "plots"

# Rules-engine weights from scorer.py (for feature-importance comparison)
RULES_WEIGHTS = {
    "flag_single_bid":     35,
    "flag_repeat_winner":  25,
    "flag_abnormal_price": 20,
    "flag_price_mismatch": 20,
}


# ---------------------------------------------------------------------------
# SHAP helper — works directly on a feature matrix slice
# ---------------------------------------------------------------------------

def _shap_top(
    X_subset: pd.DataFrame,
    bundle:   Any,
    top_n:    int = 5,
) -> list[list[dict]]:
    """
    Compute per-row SHAP values for X_subset.

    Returns a list (len == len(X_subset)) of lists of dicts:
        [{"feature": str, "value": float, "shap": float, "direction": str}, ...]
    Sorted by |shap| descending.
    """
    import shap as shap_lib

    X_xgb = X_subset[bundle.xgb_feature_cols]
    explainer = shap_lib.TreeExplainer(bundle.xgb)
    sv = explainer.shap_values(X_xgb.values)   # (N, F)

    results = []
    for i in range(len(X_subset)):
        row_sv  = sv[i]
        row_x   = X_xgb.values[i]
        top_idx = np.argsort(np.abs(row_sv))[::-1][:top_n]
        results.append([
            {
                "feature":   bundle.xgb_feature_cols[j],
                "value":     round(float(row_x[j]), 4),
                "shap":      round(float(row_sv[j]), 5),
                "direction": "increases_risk" if row_sv[j] > 0 else "decreases_risk",
            }
            for j in top_idx
        ])
    return results


# ---------------------------------------------------------------------------
# Disagreement finder
# ---------------------------------------------------------------------------

def _find_disagreements(
    X_te:    pd.DataFrame,
    y_te:    pd.Series,
    meta_te: pd.DataFrame,
    bundle:  Any,
    n_each:  int = 3,
) -> pd.DataFrame:
    """
    Find the most interesting cases where AI and rules engine disagree,
    annotate each with SHAP top-5 features, and return a DataFrame.

    Two disagreement types:
      ai_only_HIGH   : AI >= HIGH_THRESHOLD, rules < 25  (novel detection)
      rules_only_HIGH: rules >= 50, AI < MEDIUM_THRESHOLD (FP caught by AI)

    n_each cases are selected from each type (sorted by disagreement magnitude).
    """
    from src.phase3.iep1_risk_model import HIGH_THRESHOLD, MEDIUM_THRESHOLD

    ai_scores    = bundle.final_score(X_te)
    rules_scores = pd.to_numeric(meta_te["risk_score_rules"], errors="coerce").fillna(0)

    # ── AI HIGH / Rules LOW ────────────────────────────────────────────────
    ai_mask   = (ai_scores >= HIGH_THRESHOLD) & (rules_scores < 25)
    ai_idx    = np.where(ai_mask)[0]
    # Sort by ai_score descending (most confident AI-only detections first)
    ai_idx    = ai_idx[np.argsort(ai_scores[ai_idx])[::-1]][:n_each]

    # ── Rules HIGH / AI LOW ────────────────────────────────────────────────
    rules_mask = (rules_scores >= 50) & (ai_scores < MEDIUM_THRESHOLD)
    rules_idx  = np.where(rules_mask)[0]
    # Sort by (rules_score - ai_score*100) descending — biggest disagreement first
    disagreement = rules_scores.values[rules_idx] - ai_scores[rules_idx] * 100
    rules_idx    = rules_idx[np.argsort(disagreement)[::-1]][:n_each]

    all_idx  = np.concatenate([ai_idx, rules_idx])
    dis_types = (["AI_HIGH_Rules_LOW"] * len(ai_idx)
                + ["Rules_HIGH_AI_LOW"] * len(rules_idx))

    if len(all_idx) == 0:
        return pd.DataFrame()

    X_sub = X_te.iloc[all_idx].reset_index(drop=True)
    shap_rows = _shap_top(X_sub, bundle, top_n=5)

    rows = []
    for local_i, (global_i, dtype) in enumerate(zip(all_idx, dis_types)):
        m   = meta_te.iloc[global_i]
        sf  = shap_rows[local_i]
        rows.append({
            "disagreement_type":  dtype,
            "tender_id":          m.get("tender_id", ""),
            "buyer_name":         m.get("buyer_name", ""),
            "supplier_name":      m.get("supplier_name", ""),
            "award_value":        m.get("award_value_amount", ""),
            "cpv_code":           m.get("cpv_code", ""),
            "source":             m.get("source", ""),
            "ai_score":           round(float(ai_scores[global_i]), 4),
            "rules_score":        float(rules_scores.iloc[global_i]),
            "true_label":         round(float(y_te.iloc[global_i]), 4),
            "top_shap_features":  json.dumps(sf),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature importance table (XGBoost gain vs rules-engine weights)
# ---------------------------------------------------------------------------

def _feature_importance_table(bundle: Any) -> pd.DataFrame:
    """Compare XGBoost gain % with rules-engine hand-crafted weights."""
    from src.phase3.features import FEATURE_COLS

    gain      = bundle.xgb.get_booster().get_score(importance_type="gain")
    total     = sum(gain.values()) or 1.0
    xgb_names = bundle.xgb_feature_cols   # f0, f1, ... or actual names

    rows = []
    for i, col in enumerate(xgb_names):
        # XGBoost may store features as f0..fN when trained from numpy arrays
        fkey = f"f{i}" if f"f{i}" in gain else col
        g    = gain.get(fkey, 0.0)
        rw   = RULES_WEIGHTS.get(col, 0)
        rows.append({
            "feature":      col,
            "xgb_gain":     round(g, 2),
            "xgb_gain_pct": round(g / total * 100, 2),
            "rules_weight": rw,
            "delta":        round(g / total * 100 - rw, 2),
            "mean_shap":    round(bundle.feature_importance.get(col, 0.0), 5),
        })
    return pd.DataFrame(rows).sort_values("mean_shap", ascending=False)


# ---------------------------------------------------------------------------
# Confusion-matrix plot (tier 3x3)
# ---------------------------------------------------------------------------

def _plot_tier_confusion(
    y_true_tier:   np.ndarray,   # "HIGH"/"MEDIUM"/"LOW"
    y_pred_tier:   np.ndarray,
    title:         str,
    output_path:   Path,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = ["LOW", "MEDIUM", "HIGH"]
        matrix = np.zeros((3, 3), dtype=int)
        lmap   = {l: i for i, l in enumerate(labels)}
        for t, p in zip(y_true_tier, y_pred_tier):
            if t in lmap and p in lmap:
                matrix[lmap[t], lmap[p]] += 1

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(labels)
        ax.set_yticks(range(3)); ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted tier")
        ax.set_ylabel("True tier  (y >= 0.5 = HIGH)")
        ax.set_title(title)
        plt.colorbar(im, ax=ax)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i,j]:,}",
                        ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() * 0.5 else "black",
                        fontsize=9)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        log.info("Plot saved -> %s", output_path)
    except Exception as exc:
        log.warning("Could not save tier confusion plot: %s", exc)


# ---------------------------------------------------------------------------
# Main evaluation runner
# ---------------------------------------------------------------------------

def run_full_evaluation(high_threshold: float = 0.5) -> None:
    """
    Load the trained model, extract the 20% held-out test set, run the full
    AI-vs-baseline comparison, and print results + save outputs.

    Parameters
    ----------
    high_threshold : float
        Score threshold above which a contract is classified HIGH.
        Default 0.5 (matches training convention).
    """
    from sklearn.metrics import (
        precision_score, recall_score, f1_score, roc_auc_score,
    )
    from scipy.stats import spearmanr

    from src.phase3.iep1_risk_model import (
        load_model, evaluate_vs_baseline,
        HIGH_THRESHOLD, MEDIUM_THRESHOLD,
    )

    # ── Load model + test set ─────────────────────────────────────────────
    log.info("Loading model ...")
    bundle = load_model()

    # Test-set artefacts are attached to the bundle at training time
    if not (hasattr(bundle, "_X_te") and bundle._X_te is not None):
        raise RuntimeError(
            "No test set found in bundle.  "
            "Retrain the model with: python -m src.phase3.iep1_risk_model train"
        )

    X_te    = bundle._X_te
    y_te    = bundle._y_te
    meta_te = bundle._meta_te

    n_test    = len(X_te)
    n_pos     = int((y_te >= 0.5).sum())

    log.info("Test set: %d rows  (%d positive, %.1f%%)", n_test, n_pos, n_pos/n_test*100)

    # ── Compute scores ────────────────────────────────────────────────────
    ai_scores    = bundle.final_score(X_te)
    rules_raw    = pd.to_numeric(meta_te["risk_score_rules"], errors="coerce").fillna(0)
    rules_norm   = (rules_raw / 100).clip(0, 1).values

    y_true       = (y_te >= 0.5).astype(int).values
    ai_binary    = (ai_scores >= high_threshold).astype(int)
    rules_binary = (rules_raw.values >= 50).astype(int)

    # ── Metrics ───────────────────────────────────────────────────────────
    def safe(fn, yt, yp, **kw):
        try:   return round(float(fn(yt, yp, **kw)), 4)
        except: return float("nan")

    ai_prec  = safe(precision_score, y_true, ai_binary,    zero_division=0)
    ai_rec   = safe(recall_score,    y_true, ai_binary,    zero_division=0)
    ai_f1    = safe(f1_score,        y_true, ai_binary,    zero_division=0)
    ai_auc   = safe(roc_auc_score,   y_true, ai_scores)

    ru_prec  = safe(precision_score, y_true, rules_binary, zero_division=0)
    ru_rec   = safe(recall_score,    y_true, rules_binary, zero_division=0)
    ru_f1    = safe(f1_score,        y_true, rules_binary, zero_division=0)
    ru_auc   = safe(roc_auc_score,   y_true, rules_norm)

    # Novel detections + FP corrections
    ai_only_high    = int(np.sum((ai_binary == 1) & (rules_binary == 0) & (y_true == 1)))
    rules_fp_fixed  = int(np.sum((rules_binary == 1) & (ai_binary == 0) & (y_true == 0)))
    both_high       = int(np.sum((ai_binary == 1) & (rules_binary == 1)))

    # Score correlation
    sp_r, sp_p = spearmanr(ai_scores, rules_raw.values)

    # ── Print comparison table ────────────────────────────────────────────
    sep = "=" * 70
    print(f"\n{sep}")
    print("  PHASE 3 EVALUATION: AI Model vs Rules-Engine Baseline")
    print(f"  Test set: {n_test:,} rows  |  True HIGH: {n_pos:,} ({n_pos/n_test*100:.1f}%)")
    print(sep)

    print(f"\n  {'Metric':<14}  {'AI Model':>12}  {'Rules Engine':>14}")
    print("  " + "-" * 44)
    print(f"  {'PRECISION':<14}  {ai_prec:>12.4f}  {ru_prec:>14.4f}")
    print(f"  {'RECALL':<14}  {ai_rec:>12.4f}  {ru_rec:>14.4f}")
    print(f"  {'F1':<14}  {ai_f1:>12.4f}  {ru_f1:>14.4f}")
    print(f"  {'ROC-AUC':<14}  {ai_auc:>12.4f}  {ru_auc:>14.4f}")

    print(f"\n  Contracts AI finds that rules engine MISSES  (true HIGH) : {ai_only_high:,}")
    print(f"  Rules engine FPs that AI correctly rejects   (true LOW)  : {rules_fp_fixed:,}")
    print(f"  Agreed HIGH (both flag, any true label)                  : {both_high:,}")
    print(f"\n  Score correlation  Spearman r = {sp_r:.4f}  (p={sp_p:.2e})")
    if sp_r > 0.9:
        print("  -> Very high correlation: AI closely mirrors rules engine.")
    elif sp_r > 0.6:
        print("  -> Moderate correlation: AI adds non-linear refinement on top of rules.")
    else:
        print("  -> Low correlation: AI and rules engine are complementary signals.")

    # ── Tier confusion matrices ────────────────────────────────────────────
    ai_tier    = bundle.tier(ai_scores)
    rules_tier = np.where(rules_raw.values >= 50, "HIGH",
                 np.where(rules_raw.values >= 25, "MEDIUM", "LOW"))
    true_tier  = np.where(y_true == 1, "HIGH", "LOW")

    print(f"\n  AI Model tier confusion (rows=true, cols=predicted):")
    _print_confusion(true_tier, ai_tier)

    print(f"\n  Rules Engine tier confusion (rows=true, cols=predicted):")
    _print_confusion(true_tier, rules_tier)

    _plot_tier_confusion(
        true_tier, ai_tier,
        "AI Model: True Tier vs Predicted Tier",
        _PLOTS_DIR / "eval_confusion_ai.png",
    )
    _plot_tier_confusion(
        true_tier, rules_tier,
        "Rules Engine: True Tier vs Predicted Tier",
        _PLOTS_DIR / "eval_confusion_rules.png",
    )

    # ── Feature importance ─────────────────────────────────────────────────
    imp_df = _feature_importance_table(bundle)
    print(f"\n  Top 10 features  (mean |SHAP| vs rules-engine weight):")
    print(f"  {'Feature':<32}  {'mean|SHAP|':>10}  {'XGB gain%':>10}  {'Rules wt':>9}")
    print("  " + "-" * 67)
    for _, row in imp_df.head(10).iterrows():
        print(f"  {row['feature']:<32}  {row['mean_shap']:>10.5f}"
              f"  {row['xgb_gain_pct']:>9.1f}%  {row['rules_weight']:>9.0f}")

    # ── 5 Interesting disagreement cases ─────────────────────────────────
    print(f"\n{sep}")
    print("  DISAGREEMENT DEEP-DIVE  (5 cases where AI and rules diverge)")
    print(sep)

    dis_df = _find_disagreements(X_te, y_te, meta_te, bundle, n_each=3)

    if dis_df.empty:
        print("  No strong disagreements found in the test set.")
    else:
        for _, row in dis_df.iterrows():
            dtype    = row["disagreement_type"]
            ai_s     = row["ai_score"]
            ru_s     = row["rules_score"]
            buyer    = str(row.get("buyer_name", ""))[:45]
            supplier = str(row.get("supplier_name", ""))[:35]
            tid      = str(row.get("tender_id", ""))[:28]
            sf       = json.loads(row["top_shap_features"])

            print(f"\n  [{dtype}]")
            print(f"  ID       : {tid}")
            print(f"  Buyer    : {buyer}")
            print(f"  Supplier : {supplier}")
            print(f"  Value    : {row.get('award_value', 'N/A')}")
            print(f"  AI score : {ai_s:.4f}  ({_tier(ai_s)})  |  "
                  f"Rules score: {ru_s:.0f}  ({_rules_tier(ru_s)})")
            print(f"  True label (y): {row['true_label']:.3f}")

            if dtype == "AI_HIGH_Rules_LOW":
                print(f"  Why AI flagged it (top SHAP drivers):")
            else:
                print(f"  Why AI rejected the rules-engine flag (SHAP context):")

            for f in sf:
                bar = "+" if f["shap"] > 0 else "-"
                print(f"    {bar} {f['feature']:<30}  value={f['value']:<8.4g}  "
                      f"SHAP={f['shap']:+.5f}  ({f['direction']})")

    # ── Save evaluation CSV ───────────────────────────────────────────────
    print(f"\n{sep}")
    _save_evaluation_csv(
        X_te, y_te, meta_te, bundle, ai_scores, rules_raw, dis_df
    )

    # ── Final summary ─────────────────────────────────────────────────────
    recall_pct  = round(ai_rec * 100, 1)
    ai_prec_pct = round(ai_prec * 100, 1)
    ru_prec_pct = round(ru_prec * 100, 1)

    print(f"\n  SUMMARY")
    print(f"  AI model achieves {ai_prec_pct}% precision vs {ru_prec_pct}% for the rules engine "
          f"at {recall_pct}% recall threshold.")
    print(f"  ROC-AUC: AI={ai_auc:.4f}  Rules={ru_auc:.4f}  "
          f"(+{round((ai_auc-ru_auc)*100,1)} pp improvement)")
    print(f"  AI finds {ai_only_high:,} true HIGH contracts the rules engine misses.")
    print(f"  AI rejects {rules_fp_fixed:,} false positives the rules engine incorrectly flags.")
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tier(score: float) -> str:
    from src.phase3.iep1_risk_model import HIGH_THRESHOLD, MEDIUM_THRESHOLD
    if score >= HIGH_THRESHOLD:   return "HIGH"
    if score >= MEDIUM_THRESHOLD: return "MEDIUM"
    return "LOW"


def _rules_tier(score: float) -> str:
    if score >= 50: return "HIGH"
    if score >= 25: return "MEDIUM"
    return "LOW"


def _print_confusion(true_tier: np.ndarray, pred_tier: np.ndarray) -> None:
    labels = ["LOW", "MEDIUM", "HIGH"]
    lmap   = {l: i for i, l in enumerate(labels)}
    mat    = np.zeros((3, 3), dtype=int)
    for t, p in zip(true_tier, pred_tier):
        if t in lmap and p in lmap:
            mat[lmap[t], lmap[p]] += 1
    print(f"  {'':8}  {'Pred LOW':>10}  {'Pred MED':>10}  {'Pred HIGH':>10}")
    for i, lbl in enumerate(labels):
        print(f"  {'True '+lbl:<8}  {mat[i,0]:>10,}  {mat[i,1]:>10,}  {mat[i,2]:>10,}")


def _save_evaluation_csv(
    X_te:       pd.DataFrame,
    y_te:       pd.Series,
    meta_te:    pd.DataFrame,
    bundle:     Any,
    ai_scores:  np.ndarray,
    rules_raw:  pd.Series,
    dis_df:     pd.DataFrame,
) -> None:
    """Save the full test-set results to output/phase3_evaluation.csv."""
    from src.phase3.iep1_risk_model import HIGH_THRESHOLD, MEDIUM_THRESHOLD

    ai_tier    = bundle.tier(ai_scores)
    rules_tier = np.where(rules_raw.values >= 50, "HIGH",
                 np.where(rules_raw.values >= 25, "MEDIUM", "LOW"))
    y_true     = (y_te >= 0.5).astype(int).values

    # Category: characterise each row
    def _cat(i):
        at = ai_tier[i]; rt = rules_tier[i]; yt = y_true[i]
        if at == "HIGH" and rt != "HIGH" and rules_raw.iloc[i] < 25:
            return "AI_only_HIGH"
        if rt == "HIGH" and at != "HIGH" and ai_scores[i] < MEDIUM_THRESHOLD:
            return "Rules_only_HIGH"
        if at == "HIGH" and rt == "HIGH":
            return "Both_HIGH"
        if at == rt:
            return "Agreement"
        return "Partial_disagreement"

    out = meta_te.copy().reset_index(drop=True)
    out["y_true"]       = y_te.values
    out["ai_score"]     = np.round(ai_scores, 4)
    out["ai_level"]     = ai_tier
    out["rules_score"]  = rules_raw.values
    out["rules_level"]  = rules_tier
    out["category"]     = [_cat(i) for i in range(len(out))]

    path = _OUTPUT_DIR / "phase3_evaluation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log.info("Evaluation CSV saved -> %s  (%d rows)", path, len(out))

    # Category counts
    cat_counts = out["category"].value_counts()
    print(f"  Saved {len(out):,} rows to {path.name}")
    print(f"  Category breakdown:")
    for cat, n in cat_counts.items():
        print(f"    {cat:<28}  {n:>8,}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt = "%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Phase 3 evaluation")
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="HIGH classification threshold (default 0.5)",
    )
    args = parser.parse_args()

    run_full_evaluation(high_threshold=args.threshold)
