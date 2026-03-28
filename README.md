# Procurement Watchdog

An AI-powered audit tool that scores Belgian public procurement contracts for corruption risk using a rules engine, XGBoost model, and IsolationForest anomaly detector. It provides a ranked risk dashboard, per-contract SHAP explanations, and Groq-powered narrative audit reports for investigators.

---

## How to Run Locally

### Prerequisites

- Python 3.11+
- Node.js 20+
- A [Groq API key](https://console.groq.com) (free tier works)

### 1. Clone and set up the backend

```bash
git clone <repo-url>
cd procurement-watchdog

# Install Python dependencies
pip install -r requirements.txt

# Copy the env template and add your Groq key
cp .env.example .env
# Edit .env → set GROQ_API_KEY=gsk_...
```

### 2. Run the Phase 2 pipeline (if output CSVs are missing)

```bash
python main.py
# Produces: output/flagged_contracts_ocds.csv
#           output/flagged_contracts_gppd.csv
```

### 3. Train the Phase 3 AI model (if models/ is missing)

```bash
python -m src.phase3.iep1_risk_model train
# Produces: models/risk_model.pkl
#           models/anomaly_detector.pkl
#           models/aggregates.pkl
```

### 4. Start the FastAPI backend

```bash
python -m uvicorn src.phase3.orchestrator:app --port 8000
```

Verify at [http://localhost:8000/health](http://localhost:8000/health)

### 5. Start the Next.js frontend

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000)

---

## How to Run with Docker

```bash
# 1. Add your Groq key
cp .env.example .env
# Edit .env → set GROQ_API_KEY=gsk_...

# 2. Build and start both services
docker compose up --build
```

- Frontend: [http://localhost:3000](http://localhost:3000)
- Backend API: [http://localhost:8000](http://localhost:8000)

The `docker-compose.yml` wires the frontend's `NEXT_PUBLIC_API_URL` to the backend service name (`http://backend:8000`) automatically. The backend loads pre-built models and output CSVs from the `models/` and `output/` directories — these are bind-mounted read-only.

---

## Project Structure

```
procurement-watchdog/
├── main.py                        Phase 2 pipeline entry point
├── requirements.txt
├── .env                           Backend secrets (GROQ_API_KEY)
├── .env.example                   Template — copy to .env
├── docker-compose.yml
├── Dockerfile.backend
│
├── src/
│   ├── pipeline.py                Stage 1 — data loading (OCDS + GPPD)
│   ├── red_flags.py               Stage 2 — 5 corruption detection rules
│   ├── scorer.py                  Stage 3 — 0-100 risk scoring
│   ├── report.py                  Stage 4 — CSV export
│   └── phase3/
│       ├── features.py            Feature engineering (22 features)
│       ├── iep1_risk_model.py     XGBoost + IsolationForest training & inference
│       ├── iep2_explainer.py      Groq/Claude narrative explanation
│       └── orchestrator.py        FastAPI app (REST API)
│
├── models/                        Trained model artefacts (git-ignored)
├── output/                        Phase 2 flagged CSVs (git-ignored)
│
└── frontend/                      Next.js 14 dashboard
    ├── app/
    │   ├── page.tsx               Risk dashboard
    │   ├── contract/[id]/         Per-contract audit report
    │   ├── upload/                Batch CSV upload & scoring
    │   └── about/                 Tool documentation
    ├── components/
    │   ├── ContractTable.tsx      Filterable/sortable contract list
    │   ├── AuditReport.tsx        Full audit report card
    │   ├── ShapFactors.tsx        SHAP bar chart (Recharts)
    │   ├── UploadZone.tsx         Drag-and-drop CSV uploader
    │   └── Sidebar.tsx            Navigation sidebar
    └── Dockerfile
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Model status, dataset sizes |
| `GET` | `/stats` | Phase 2 distribution counts |
| `GET` | `/contracts` | Paginated flagged contracts (filterable) |
| `POST` | `/analyze` | AI score + optional explanation for one contract |
| `POST` | `/analyze/batch` | Batch AI scoring (up to 50 IDs) |
| `POST` | `/upload` | Score an uploaded CSV (any size, auto-detects format) |

---

## Model Performance

Evaluated on 60,390 held-out test rows:

| Metric | Rules Engine | XGBoost (Phase 3) |
|--------|-------------|-------------------|
| ROC-AUC | 0.719 | **0.878** (+15.9pp) |
| Precision @0.5 | — | 49.3% |
| Recall @0.5 | — | 45.8% |
