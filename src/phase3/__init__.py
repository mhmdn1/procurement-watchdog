"""
Phase 3 – AI layer on top of the rules engine.

Package layout
--------------
features.py       Shared feature-engineering pipeline (rules engine output → ML matrix).
iep1_risk_model.py  Brain 1: XGBoost classifier + Isolation Forest + SHAP explanations.
iep2_explainer.py   Brain 2: Claude API narrative explanation of a scored contract.
orchestrator.py     FastAPI service combining IEP1 scoring and IEP2 explanation.
evaluate.py         Alignment metrics between the ML model and the rules-engine baseline.

Quick-start
-----------
Train model:
    python -m src.phase3.iep1_risk_model train

Start API:
    uvicorn src.phase3.orchestrator:app --reload

Run evaluation:
    python -m src.phase3.evaluate
"""
