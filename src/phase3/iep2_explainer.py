"""
iep2_explainer.py  -  Brain 2: Text Explanation Service
--------------------------------------------------------
Takes a contract's raw field data + IEP1 risk scoring result and returns a
structured, grounded audit explanation in plain English.

Backend
-------
Controlled by EXPLAINER_BACKEND at module level (change one variable to switch):

  "grok"    xAI grok-3 via OpenAI-compatible API.
            Requires env var GROK_API_KEY.
            Client: openai.OpenAI(base_url="https://api.x.ai/v1")

  "claude"  Anthropic claude-sonnet-4-6 via the Anthropic SDK.
            Requires env var ANTHROPIC_API_KEY.

Public API
----------
  generate_explanation(contract_dict, iep1_result) -> dict
      Synchronous single-contract explanation.
      Retries once on rate-limit (429); falls back gracefully on JSON/other errors.

  batch_explain(contracts_list, iep1_results_list, max_concurrent=3) -> list
      Async concurrent explanations using asyncio + httpx (via AsyncOpenAI /
      AsyncAnthropic).  A semaphore caps concurrency to respect rate limits.
      tqdm progress bar shows live status.

Output schema (all keys always present)
---------------------------------------
  {
    "summary":            str,   # one sentence - what is suspicious
    "key_findings":       [{"finding": str, "evidence": str}, ...],  # 2-4 items
    "recommended_action": str,   # "Immediate investigation" | "Enhanced monitoring"
                                 # "Flag for review" | "Low priority"
    "confidence":         str,   # "HIGH" | "MEDIUM" | "LOW"
    "data_limitations":   str    # what missing data would improve the assessment
  }

CLI test
--------
  python -m src.phase3.iep2_explainer
  python -m src.phase3.iep2_explainer --top 5
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Backend config  --  change this one variable to switch backends
# ---------------------------------------------------------------------------
EXPLAINER_BACKEND: str = "groq"   # "groq" | "grok" | "claude"

_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------------
_GROQ_MODEL   = "llama-3.3-70b-versatile"   # Groq Cloud (gsk_ key)
_GROK_MODEL   = "grok-3"                     # xAI Grok  (xai- key)
_CLAUDE_MODEL = "claude-sonnet-4-6"

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a procurement fraud analyst assistant. Your job is to explain "
    "why a specific contract has been flagged as potentially suspicious.\n"
    "You must:\n"
    "- Only reference facts that are explicitly present in the contract data provided\n"
    "- Cite the specific field name when making a claim (e.g. \"num_bidders=1\")\n"
    "- Never speculate beyond what the data shows\n"
    "- Structure your response in exactly the JSON format specified\n"
    "- Be concise - maximum 3 sentences per section\n"
    "- Use plain English that a non-technical auditor can understand"
)

_OUTPUT_SCHEMA = """{
  "summary": "One sentence: what is suspicious about this contract",
  "key_findings": [
    {"finding": "plain English finding", "evidence": "field_name=value that supports it"}
  ],
  "recommended_action": "One of: Immediate investigation | Enhanced monitoring | Flag for review | Low priority",
  "confidence": "HIGH | MEDIUM | LOW",
  "data_limitations": "What data is missing that would improve this assessment"
}"""

_FALLBACK: dict[str, Any] = {
    "summary":            "Explanation unavailable",
    "key_findings":       [],
    "recommended_action": "Flag for review",
    "confidence":         "LOW",
    "data_limitations":   "API explanation could not be generated",
}

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_user_prompt(contract_dict: dict, iep1_result: dict) -> str:
    """Format the user-turn message with contract fields and IEP1 scores."""
    # Drop None / NaN to keep the prompt compact
    clean = {
        k: v for k, v in contract_dict.items()
        if v is not None and v == v   # v == v is False for NaN floats
    }

    # Top factors as a readable list
    factors_text = ""
    for fac in iep1_result.get("top_factors", []):
        direction = fac.get("direction", "increases")
        factors_text += (
            f"  - {fac['feature']}={fac.get('value', 'N/A')} "
            f"(SHAP {fac.get('shap', 0):+.4f}, {direction} risk)\n"
        )
    if not factors_text:
        factors_text = "  (not available)\n"

    return (
        "Contract Data:\n"
        f"{json.dumps(clean, indent=2, default=str)}\n\n"
        "Risk Assessment from scoring model:\n"
        f"- Overall risk score: {iep1_result.get('risk_score', 'N/A')}/100\n"
        f"- Risk level: {iep1_result.get('risk_level', 'N/A')}\n"
        f"- XGBoost score: {iep1_result.get('xgb_score', 'N/A')}\n"
        f"- Anomaly score: {iep1_result.get('anomaly_score', 'N/A')}\n"
        f"- Top contributing factors:\n{factors_text}\n"
        "Generate a structured audit explanation in this exact JSON format:\n"
        f"{_OUTPUT_SCHEMA}"
    )

# ---------------------------------------------------------------------------
# JSON parser  (handles markdown code fences)
# ---------------------------------------------------------------------------

def _parse_json_response(text: str) -> dict:
    """Extract a JSON object from model output; strips ```json...``` fences."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)

# ---------------------------------------------------------------------------
# Client factories
# ---------------------------------------------------------------------------

def _sync_client():
    if EXPLAINER_BACKEND == "groq":
        from openai import OpenAI
        return OpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
    if EXPLAINER_BACKEND == "grok":
        from openai import OpenAI
        return OpenAI(
            api_key=os.environ["GROK_API_KEY"],
            base_url="https://api.x.ai/v1",
        )
    if EXPLAINER_BACKEND == "claude":
        import anthropic
        return anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    raise ValueError(f"Unknown EXPLAINER_BACKEND: {EXPLAINER_BACKEND!r}")


def _async_client():
    if EXPLAINER_BACKEND == "groq":
        from openai import AsyncOpenAI
        return AsyncOpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
    if EXPLAINER_BACKEND == "grok":
        from openai import AsyncOpenAI
        return AsyncOpenAI(
            api_key=os.environ["GROK_API_KEY"],
            base_url="https://api.x.ai/v1",
        )
    if EXPLAINER_BACKEND == "claude":
        import anthropic
        return anthropic.AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    raise ValueError(f"Unknown EXPLAINER_BACKEND: {EXPLAINER_BACKEND!r}")

# ---------------------------------------------------------------------------
# Raw API calls
# ---------------------------------------------------------------------------

def _call_sync(client: Any, user_prompt: str) -> str:
    if EXPLAINER_BACKEND in ("groq", "grok"):
        model = _GROQ_MODEL if EXPLAINER_BACKEND == "groq" else _GROK_MODEL
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=800,
        )
        return resp.choices[0].message.content or ""
    # claude
    resp = client.messages.create(
        model=_CLAUDE_MODEL,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.1,
        max_tokens=800,
    )
    return resp.content[0].text


async def _call_async(client: Any, user_prompt: str) -> str:
    if EXPLAINER_BACKEND in ("groq", "grok"):
        model = _GROQ_MODEL if EXPLAINER_BACKEND == "groq" else _GROK_MODEL
        resp = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=800,
        )
        return resp.choices[0].message.content or ""
    # claude
    resp = await client.messages.create(
        model=_CLAUDE_MODEL,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.1,
        max_tokens=800,
    )
    return resp.content[0].text

# ---------------------------------------------------------------------------
# Public sync function
# ---------------------------------------------------------------------------

def generate_explanation(
    contract_dict: dict,
    iep1_result:   dict,
) -> dict:
    """
    Generate a structured audit explanation for a single contract.

    Parameters
    ----------
    contract_dict : raw contract fields from any pipeline CSV.
    iep1_result   : dict from iep1_risk_model.predict() containing
                    risk_score, risk_level, xgb_score, anomaly_score, top_factors.

    Returns
    -------
    dict with keys: summary, key_findings, recommended_action, confidence,
    data_limitations.  On error, summary carries error text.

    Error handling
    --------------
    - Rate limit (429)       -> sleep 60 s, retry once.
    - Invalid JSON response  -> fallback with raw text in "summary".
    - Any other error        -> fallback with "error" key added.
    """
    client      = _sync_client()
    user_prompt = _build_user_prompt(contract_dict, iep1_result)

    for attempt in range(2):
        try:
            raw  = _call_sync(client, user_prompt)
            result = _parse_json_response(raw)
            for k, v in _FALLBACK.items():
                result.setdefault(k, v)
            return result

        except Exception as exc:
            s = str(exc)
            if ("429" in s or "rate_limit" in s.lower()) and attempt == 0:
                log.warning("Rate limit hit -- waiting 60 s before retry ...")
                time.sleep(60)
                continue
            if isinstance(exc, json.JSONDecodeError):
                log.warning("JSON parse error: %s", exc)
                out = dict(_FALLBACK)
                out["summary"] = f"[raw] {getattr(exc, 'doc', '')[:500]}"
                return out
            log.exception("generate_explanation failed: %s", exc)
            out = dict(_FALLBACK)
            out["error"]   = s
            out["summary"] = f"Error: {s}"
            return out

    return dict(_FALLBACK)

# ---------------------------------------------------------------------------
# Async batch function
# ---------------------------------------------------------------------------

async def _explain_one(
    sem:           asyncio.Semaphore,
    client:        Any,
    contract_dict: dict,
    iep1_result:   dict,
    pbar:          Any,
) -> dict:
    async with sem:
        user_prompt = _build_user_prompt(contract_dict, iep1_result)
        result      = dict(_FALLBACK)

        for attempt in range(2):
            try:
                raw    = await _call_async(client, user_prompt)
                result = _parse_json_response(raw)
                for k, v in _FALLBACK.items():
                    result.setdefault(k, v)
                break
            except Exception as exc:
                s = str(exc)
                if ("429" in s or "rate_limit" in s.lower()) and attempt == 0:
                    log.warning("Rate limit (async) -- sleeping 60 s ...")
                    await asyncio.sleep(60)
                    continue
                if isinstance(exc, json.JSONDecodeError):
                    result["summary"] = f"[raw] {getattr(exc, 'doc', '')[:500]}"
                else:
                    log.exception("_explain_one failed: %s", exc)
                    result["error"]   = s
                    result["summary"] = f"Error: {s}"
                break

        pbar.update(1)
        return result


def batch_explain(
    contracts_list:    list[dict],
    iep1_results_list: list[dict],
    max_concurrent:    int = 3,
) -> list[dict]:
    """
    Generate explanations for a list of contracts concurrently.

    Uses asyncio with AsyncOpenAI / AsyncAnthropic (both backed by httpx).
    An asyncio.Semaphore limits concurrency to max_concurrent simultaneous
    in-flight API calls to stay within rate limits.
    A tqdm progress bar shows live completion count.

    Parameters
    ----------
    contracts_list    : list of contract field dicts.
    iep1_results_list : list of IEP1 result dicts, same order and length.
    max_concurrent    : max simultaneous API calls (default 3).

    Returns
    -------
    list of explanation dicts in the same order as the input.
    """
    if len(contracts_list) != len(iep1_results_list):
        raise ValueError(
            f"contracts_list ({len(contracts_list)}) and iep1_results_list "
            f"({len(iep1_results_list)}) must be the same length"
        )

    try:
        from tqdm import tqdm
    except ImportError:
        class tqdm:  # type: ignore[no-redef]
            def __init__(self, total=0, **_):
                self._n = 0; self._total = total
            def update(self, n=1):
                self._n += n
                print(f"\r  {self._n}/{self._total}", end="", flush=True)
            def __enter__(self): return self
            def __exit__(self, *_): print()

    async def _run_all() -> list[dict]:
        client = _async_client()
        sem    = asyncio.Semaphore(max_concurrent)
        with tqdm(total=len(contracts_list), desc="Generating explanations",
                  unit="contract") as pbar:
            tasks = [
                _explain_one(sem, client, c, r, pbar)
                for c, r in zip(contracts_list, iep1_results_list)
            ]
            return await asyncio.gather(*tasks)

    return asyncio.run(_run_all())

# ---------------------------------------------------------------------------
# Backward-compat: Explainer class used by orchestrator / older code
# ---------------------------------------------------------------------------

class Explainer:
    """
    Thin wrapper kept for backward compatibility with orchestrator.py.
    Delegates to generate_explanation() internally.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None):
        # api_key and model are accepted but ignored -- client is built from
        # EXPLAINER_BACKEND and the corresponding env var.
        pass

    def explain(
        self,
        contract_row:  dict,
        shap_result:   dict,
        rules_flags:   dict,
        ml_score:      float,
        rules_score:   float | None = None,
    ) -> dict:
        """Thin adapter: builds an iep1_result dict and calls generate_explanation."""
        top_factors = [
            {
                "feature":   f["feature"],
                "value":     f.get("feature_value", "N/A"),
                "shap":      f.get("shap_value", 0.0),
                "direction": "increases" if f.get("shap_value", 0) > 0 else "decreases",
            }
            for f in shap_result.get("top_features", [])
        ]
        iep1_result = {
            "risk_score":    round(ml_score, 1),
            "risk_level":    "HIGH" if ml_score >= 70 else "MEDIUM" if ml_score >= 40 else "LOW",
            "xgb_score":     round(ml_score / 100, 4),
            "anomaly_score": 0.0,
            "top_factors":   top_factors,
        }
        # Merge rules flags into contract_row so the prompt sees them
        contract_with_flags = {**contract_row, **rules_flags}
        if rules_score is not None:
            contract_with_flags["rules_score"] = rules_score
        return generate_explanation(contract_with_flags, iep1_result)


def explain_row(
    row:       "pd.Series",
    shap_info: dict,
    explainer: Explainer | None = None,
) -> dict:
    """Convenience wrapper: explain a single pandas Series (one contract row)."""
    if explainer is None:
        explainer = Explainer()

    flag_cols = [
        "flag_single_bid", "flag_repeat_winner",
        "flag_abnormal_price", "flag_price_mismatch", "flag_missing_docs",
    ]
    rules_flags = {c: bool(row.get(c, False)) for c in flag_cols if c in row.index}
    contract_fields = {
        "tender_id":     row.get("tender_id"),
        "buyer_name":    row.get("buyer_name"),
        "supplier_name": row.get("supplier_name"),
        "award_value":   row.get("award_value"),
        "cpv_code":      row.get("cpv_code"),
        "num_bidders":   row.get("num_bidders"),
        "cri":           row.get("cri"),
        "corr_singleb":  row.get("corr_singleb"),
    }
    return explainer.explain(
        contract_row = contract_fields,
        shap_result  = shap_info,
        rules_flags  = rules_flags,
        ml_score     = float(row.get("ml_score", 0)) * 100,
        rules_score  = float(row.get("risk_score", 0)) if "risk_score" in row.index else None,
    )

# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

def _cli_test(top_n: int = 3) -> None:
    """
    Load the top N highest-risk OCDS contracts, score with IEP1, then call
    generate_explanation() on each one and print the full JSON result.
    """
    import io

    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    ocds_path = _ROOT / "output" / "flagged_contracts_ocds.csv"
    if not ocds_path.exists():
        print(f"[ERROR] Not found: {ocds_path}")
        sys.exit(1)

    import pandas as pd
    log.info("Loading %s ...", ocds_path)
    df = pd.read_csv(ocds_path, low_memory=False)
    top = df.nlargest(top_n, "risk_score").reset_index(drop=True)

    # Try to get proper IEP1 scores; fall back to rules-engine proxy
    try:
        from src.phase3.iep1_risk_model import predict_df, explain_shap, load_model
        log.info("Loading IEP1 model ...")
        bundle       = load_model()
        scored       = predict_df(top, bundle)
        shap_results = explain_shap(top, bundle, top_n=3)

        iep1_results = []
        for i, row in scored.iterrows():
            sf = shap_results[i] if i < len(shap_results) else {}
            top_factors = [
                {
                    "feature":   f["feature"],
                    "value":     f["feature_value"],
                    "shap":      f["shap_value"],
                    "direction": "increases" if f["shap_value"] > 0 else "decreases",
                }
                for f in sf.get("top_features", [])
            ]
            iep1_results.append({
                "risk_score":    round(float(row["ml_score"]) * 100, 1),
                "risk_level":    row["ml_risk"],
                "xgb_score":     round(float(row["ml_xgb_prob"]), 4),
                "anomaly_score": round(
                    float(row["ml_score"]) - float(row["ml_xgb_prob"]) * 0.7, 4
                ),
                "top_factors":   top_factors,
                "model_version": bundle.model_version,
            })

    except Exception as exc:
        log.warning("IEP1 unavailable (%s) -- using rules-engine proxy", exc)
        iep1_results = []
        for _, row in top.iterrows():
            flags = [
                f for f in ["flag_single_bid", "flag_repeat_winner",
                             "flag_abnormal_price", "flag_price_mismatch"]
                if row.get(f) is True or row.get(f) == 1
            ]
            iep1_results.append({
                "risk_score":    float(row.get("risk_score", 0)),
                "risk_level":    str(row.get("risk_level", "UNKNOWN")),
                "xgb_score":     float(row.get("risk_score", 0)) / 100,
                "anomaly_score": 0.0,
                "top_factors":   [
                    {"feature": fl, "value": 1, "shap": 0.1, "direction": "increases"}
                    for fl in flags[:3]
                ],
                "model_version": "rules-proxy",
            })

    sep = "=" * 72
    for idx, (_, contract_row) in enumerate(top.iterrows()):
        contract_dict = contract_row.dropna().to_dict()
        iep1_result   = iep1_results[idx]

        print(f"\n{sep}")
        print(f"  CONTRACT {idx + 1} of {top_n}")
        print(f"  ID       : {contract_dict.get('tender_id', 'N/A')}")
        print(f"  Buyer    : {contract_dict.get('buyer_name', 'N/A')}")
        print(f"  Supplier : {contract_dict.get('supplier_name', 'N/A')}")
        print(f"  Value    : {contract_dict.get('award_value', 'N/A')}")
        print(f"  Risk     : {iep1_result['risk_level']}  "
              f"({iep1_result['risk_score']}/100)")
        print(sep)

        log.info(
            "Calling %s for contract %d/%d ...",
            EXPLAINER_BACKEND, idx + 1, top_n,
        )
        explanation = generate_explanation(contract_dict, iep1_result)
        print(json.dumps(explanation, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="IEP2 Explainer -- test mode")
    parser.add_argument(
        "--top", type=int, default=3,
        help="Number of highest-risk contracts to explain (default 3)",
    )
    args = parser.parse_args()
    _cli_test(top_n=args.top)
