# Procurement Watchdog — Complete Project Explanation

---

## What Is This Project?

Procurement Watchdog is an AI-powered corruption detection system for public procurement contracts.

When a government buys something — a road, a cleaning service, software, medical equipment — it runs
a procurement process: it publishes a tender, companies submit bids, and the cheapest or best bid
wins. This process is supposed to be fair and transparent.

In reality, corruption happens constantly:
- A buyer awards a contract to a friend's company without real competition.
- A supplier inflates prices far beyond market rate.
- The same supplier wins every contract from the same buyer year after year.
- Only one company bothers to bid — because competitors were quietly told not to.

Auditors catch this manually today. They read through thousands of contracts, look for red flags,
and write reports. It is slow, expensive, and they miss a lot.

This project automates that process. It reads procurement data, scores every contract with a
machine learning model, explains why each contract looks suspicious, and presents everything in a
web dashboard so auditors can focus their attention on the highest-risk cases.

---

## Who Is It For?

- **Public auditors** at national audit offices (like the Belgian Court of Audit)
- **Anti-corruption investigators** who need to prioritise where to look
- **Researchers** studying procurement fraud patterns across countries
- **Government procurement officers** who want to self-audit their own data

---

## The Data: Where Does It Come From?

The system works with two international procurement datasets:

### 1. OCDS — Open Contracting Data Standard
- Belgian government procurement contracts
- ~100,000+ contracts published by Belgian federal and regional authorities
- Structured format: buyer name, supplier name, award value, CPV code, number of bidders
- CPV code = a standardised 8-digit code that describes what was purchased
  (e.g. 90910000 = cleaning services, 45000000 = construction works)

### 2. GPPD — Government Procurement and Public Data
- Multi-country dataset covering ~40 countries (Armenia, Austria, Belgium, France, Germany, Poland...)
- 204,000+ contract rows
- Includes a field called `corr_singleb` — a binary signal for single-bid contracts
- Includes `cri` — Corruption Risk Index, a pre-computed academic corruption score (0–1)
- This `cri` field is extremely valuable: it gives us real labels to train the AI on

---

## The Architecture: Three Phases

The project is built in three sequential phases. Each phase feeds into the next.

```
Raw OCDS / GPPD CSV files
        |
        v
   [ PHASE 1 ]  Data collection & normalisation
        |
        v
   [ PHASE 2 ]  Rules-based flagging engine
        |
        v
   [ PHASE 3 ]  AI risk scoring + explanation + web dashboard
```

---

## Phase 1 — Data Collection and Normalisation

**What it does:**
Loads raw CSV files from OCDS and GPPD, cleans them, and standardises the column names so both
datasets can flow through the same pipeline.

**Why it is needed:**
OCDS and GPPD use completely different column names for the same concepts. OCDS calls the winning
company `supplier_name`; GPPD calls it `bidder_name`. OCDS has `award_value`; GPPD has
`tender_finalprice`. Without normalisation, the ML model would see them as different things.

**Key operations:**
- Rename columns to a unified schema
- Parse and clean award values (remove currency symbols, convert to float)
- Parse dates and extract year
- Remove duplicate contracts
- Handle missing values (null, "N/A", empty string)

---

## Phase 2 — Rules-Based Flagging Engine

**What it does:**
Applies four hand-written business rules to every contract and computes a rules-based risk score.

**Why it is needed:**
Before training any ML model, we need to know which contracts look suspicious. Phase 2 creates
those initial labels. It also produces a baseline that we can compare the AI against.

### The Four Flags

| Flag | Weight | What It Detects |
|---|---|---|
| `flag_single_bid` | 35 points | Only one company submitted a bid. No competition = high corruption risk. |
| `flag_repeat_winner` | 25 points | The same supplier has won many contracts from the same buyer. May indicate a captured relationship. |
| `flag_abnormal_price` | 20 points | The contract value is far above the median price for contracts with the same CPV code. |
| `flag_price_mismatch` | 20 points | The final award price differs significantly from the originally published estimate. |

**Scoring:**
```
risk_score = sum of weights for each triggered flag
risk_level = HIGH   if score >= 50
             MEDIUM if score >= 25
             LOW    if score < 25
```

**Example:**
A contract with `flag_single_bid` (35) + `flag_abnormal_price` (20) = 55 points → HIGH risk.

**Why these weights?**
Single bid is weighted highest because academic research consistently shows it is the strongest
individual predictor of procurement corruption. A single bid means no real competition happened,
which is either collusion or deliberate manipulation of the tender process.

**Output:**
- `output/flagged_contracts_ocds.csv` — Belgian contracts with flags and risk scores
- `output/flagged_contracts_gppd.csv` — Multi-country contracts with flags and risk scores

---

## Phase 3 — AI Risk Scoring, Explanation, and Dashboard

This is the core of the project. Phase 3 has five components: the feature engineering pipeline,
the ML model (IEP1), the AI explanation engine (IEP2), the REST API, and the frontend dashboard.

---

### Component 1 — Feature Engineering (`features.py`)

**What it does:**
Transforms raw contract data into 22 numerical features that the ML model can actually learn from.

**Why it is needed:**
A machine learning model cannot read text or understand that "€3.8M" is a large value for a
cleaning contract. Everything must be converted into numbers that capture meaningful signals.

### The 22 Features

| Feature | How It Is Computed | Why It Matters |
|---|---|---|
| `num_bidders` | Raw count of bidders | Fewer bidders = less competition |
| `single_bid` | Binary: 1 if only 1 bidder | Strongest individual corruption signal |
| `log_num_bidders` | log(num_bidders + 1) | Log-scale handles the skew (most contracts have 1-3 bidders, a few have 50+) |
| `bidder_concentration` | 1 / num_bidders | High when few bidders; 1.0 = monopoly |
| `award_value_log` | log(award_value + 1) | Normalises the huge range of contract values (€1K to €100M) |
| `price_vs_cpv_median` | award_value / median award_value for same CPV | Is this contract unusually expensive for its category? |
| `price_vs_cpv_p75` | award_value / 75th percentile for same CPV | How far into the tail of the distribution is this price? |
| `bid_award_ratio` | award_value / estimated_value | Did the final price differ from the published estimate? |
| `has_price` | Binary: 1 if award_value is not null | Missing prices are themselves a signal |
| `supplier_win_count` | How many times this supplier has won | High count may indicate a captured relationship |
| `buyer_tender_count` | How many tenders this buyer has issued | Low count buyers may have less oversight |
| `buyer_supplier_concentration` | Fraction of buyer's contracts going to this one supplier | 1.0 = every contract to same supplier |
| `corr_singleb` | GPPD direct field | Academic-sourced single-bid corruption indicator |
| `cri_proxy` | CRI from GPPD or rules_score/100 from OCDS | The pseudo-label also used as a feature signal |
| ...and 8 more derived statistics | | |

**Missing value strategy:**
1. Impute within the same 2-digit CPV prefix group (e.g. all "45xxxxxxxx" construction contracts)
2. Fall back to global median if CPV group is too small
3. Binary flags always fill to 0 (no flag = not triggered)

---

### Component 2 — IEP1: The Machine Learning Risk Model (`iep1_risk_model.py`)

IEP1 stands for **Intelligence Engine Phase 1**. This is the brain that produces the 0–1 risk score.

It combines two completely different types of models and blends their scores together.

---

#### Part A — XGBoost (Supervised Learning)

**What it is:**
XGBoost (Extreme Gradient Boosting) is an ensemble of decision trees. It learns patterns from
labelled training data.

**How it is trained:**
```
Training data:  OCDS + GPPD contracts (post Phase 2 flagging)
Labels (y):     GPPD rows → use the CRI field directly (0-1 scale)
                OCDS rows → use rules_score / 100 as a proxy label
Training size:  ~204,000 rows
```

**Why CRI as the label?**
The Corruption Risk Index (CRI) in GPPD was computed by academic researchers using a validated
methodology. It is the closest thing we have to a ground-truth corruption signal. Using it as the
training target means the AI is learning from real corruption research, not just our own rules.

**Hyperparameters chosen:**
```
n_estimators:       2100 trees
max_depth:          6 levels per tree
learning_rate:      0.05 (slow learning = better generalisation)
subsample:          0.8 (each tree sees 80% of rows, reduces overfitting)
colsample_bytree:   0.8 (each tree sees 80% of features)
early_stopping:     50 rounds (stops if validation loss stops improving)
```

**Class imbalance fix:**
Only ~10% of contracts are genuinely high-risk. If we trained naively, the model would learn to
predict "low risk" for everything and be 90% accurate while being useless. Solution: high-risk rows
(y >= 0.5) receive a sample weight of 9x, telling the model "this row matters 9 times more than a
low-risk row." This is equivalent to `scale_pos_weight=9`.

**Important exclusion:**
The feature `has_price` is excluded from XGBoost training. In the GPPD data, rows without a price
have a CRI of 0 by construction (the CRI formula requires a price). This creates a false
correlation: `has_price=0 → CRI=0 → y=0 → model thinks no price = low risk`. This is a data
artifact, not a real signal. IsolationForest still uses it because it doesn't rely on labels.

---

#### Part B — IsolationForest (Unsupervised Anomaly Detection)

**What it is:**
IsolationForest detects outliers — contracts that are statistically unusual compared to the rest
of the data, regardless of any labels.

**How it works:**
It builds random decision trees and measures how quickly each contract can be isolated from all
others. A contract that is isolated quickly (requires few splits) is an anomaly. The intuition:
if a contract has an extreme value combination, it takes fewer questions to uniquely identify it.

**Why add this on top of XGBoost?**
XGBoost is supervised — it can only recognise patterns it has seen in the training data. A
completely novel fraud scheme that doesn't match historical patterns will fool it.

IsolationForest doesn't know anything about past fraud. It just asks: "Is this contract unusual
compared to all the others?" A fraudulent contract using a brand new method will still be
statistically anomalous, so IsolationForest will flag it even when XGBoost doesn't.

```
n_estimators:  200 trees
contamination: 0.05 (expects ~5% of contracts to be genuine anomalies)
```

---

#### The Blend

```
final_score = 0.70 × XGBoost_score + 0.30 × IsolationForest_score
```

70% weight to XGBoost because it is trained on real corruption labels and is more precise.
30% weight to IsolationForest because it catches novel patterns XGBoost would miss.

**Risk tier thresholds:**
```
final_score >= 0.50  →  HIGH    (requires immediate attention)
final_score >= 0.25  →  MEDIUM  (enhanced monitoring)
final_score <  0.25  →  LOW     (low priority)
```

---

#### Model Performance

Evaluated on a held-out test set of ~60,390 contracts:

| Metric | AI Model | Rules Engine baseline |
|---|---|---|
| ROC-AUC | **0.878** | ~0.72 |
| Precision | 49.3% | ~35% |
| Recall | 45.8% | ~60% |
| F1 Score | ~47% | ~44% |

**How to read this:**
- ROC-AUC 0.878 means: if you pick one random high-risk contract and one random low-risk contract,
  the model ranks the high-risk one higher 87.8% of the time. A random classifier scores 0.5.
- Precision 49.3%: of every 2 contracts the model flags as HIGH, about 1 is genuinely high-risk.
- Recall 45.8%: the model catches about 46% of all truly high-risk contracts.

The AI significantly outperforms the rules engine on ROC-AUC (0.878 vs ~0.72), meaning it is much
better at ranking contracts by true risk. The rules engine has slightly higher recall but much
lower precision — it flags too many false positives.

---

#### SHAP — Explaining the Score

SHAP (SHapley Additive exPlanations) decomposes each score into the contribution of each feature.

**Example:**
```
Contract score: 0.8826 (88%)
  Baseline (average score): ~0.30
  + 0.20  buyer_tender_count    → this buyer has very few tenders on record
  + 0.16  corr_singleb          → single-bid flag confirmed by GPPD data
  + 0.08  price_vs_cpv_median   → price is above the CPV category median
  + 0.05  single_bid            → only one bidder
  - 0.02  buyer_supplier_conc   → buyer-supplier concentration slightly below average
  = 0.8826
```

The bar chart in the dashboard shows exactly this. Red bars push risk up. Green bars push risk down.

**Why SHAP matters:**
Without it, the AI is a black box. An auditor cannot write a report saying "the AI said 88%."
With SHAP, the auditor can write: "The contract was awarded to a sole bidder, the price exceeds
the CPV category median, and this buyer appears in very few tender records — consistent with a
captured procurement relationship."

---

### Component 3 — IEP2: The AI Explanation Engine (`iep2_explainer.py`)

IEP2 stands for **Intelligence Engine Phase 2**. This is the second brain — a large language model
that converts the numerical SHAP output into a human-readable audit narrative.

**What it does:**
Takes the raw contract data + the IEP1 result (score, risk level, top SHAP factors) and sends
them to a language model (Groq / Grok / Claude). The LLM returns a structured JSON explanation.

**Output schema — always these exact fields:**
```json
{
  "summary":            "One sentence describing what is suspicious",
  "key_findings":       [
    { "finding": "The contract was awarded with only one bid",
      "evidence": "single_bid=1" },
    { "finding": "The buyer has a low tender count, indicating limited oversight",
      "evidence": "buyer_tender_count=1" }
  ],
  "recommended_action": "Immediate investigation",
  "confidence":         "HIGH",
  "data_limitations":   "More information about invited bidders would improve the assessment"
}
```

**Recommended actions (4 tiers):**
- `Immediate investigation` — strongest signal, multiple corroborating factors
- `Enhanced monitoring` — suspicious but not conclusive
- `Flag for review` — worth noting, low confidence
- `Low priority` — likely clean

**Why use an LLM for this?**
A rules engine can tell you "score = 78, flags = single_bid + repeat_winner."
An LLM can tell you "This contract is suspicious because it was awarded to a sole bidder who has
received 12 of the last 15 contracts from this buyer, and the price is 2.4x the median for
cleaning services — a pattern consistent with a captured supplier relationship."

The second version is what an auditor actually needs to open an investigation.

**LLM provider options (switchable in code):**
- **Groq** (default) — runs LLaMA models with very fast inference; used for production
- **xAI Grok** — via OpenAI-compatible API; alternative provider
- **Anthropic Claude** — highest quality reasoning; used for complex contracts

---

### Component 4 — The REST API (`orchestrator.py`)

A FastAPI server that exposes the entire pipeline as HTTP endpoints.

**Why FastAPI?**
FastAPI is async-native, meaning it can handle many simultaneous requests without blocking.
When an auditor triggers 10 AI explanations at once, they all run concurrently. FastAPI also
auto-generates an OpenAPI spec at `/docs`, so the API is self-documenting.

**Key endpoints:**

| Endpoint | What It Does |
|---|---|
| `GET /contracts` | Returns paginated, filtered list of pre-scored contracts from Phase 2 output |
| `POST /analyze` | Runs IEP1 + IEP2 on a single contract looked up by ID |
| `POST /analyze/batch` | Scores up to 50 contracts at once (rate-limited to 10 req/min) |
| `POST /upload` | Accepts a CSV file, runs IEP1 scoring on all rows, returns ranked results |
| `POST /explain-direct` | Runs IEP2 on a contract dict without ID lookup (for uploaded CSVs) |
| `GET /stats` | Today's analysis totals + risk distribution |
| `GET /health` | Model version, dataset sizes, API key status |

**Auto-detection logic:**
The upload endpoint automatically detects whether the CSV is OCDS or GPPD format by checking
for GPPD-specific column names (`corr_singleb`, `cri`, `lot_bidscount`, `tender_finalprice`).
This means the auditor just drops in a file — no format selection needed.

**Direct inference path:**
When scoring uploaded CSVs, the system bypasses the full training pipeline and calls the
feature engineering and model inference steps directly. This means:
- No verbose training output printed to the terminal
- No target label (y) computed — pure inference mode
- SHAP runs only on the top 200 highest-risk rows (enough for the dashboard, fast enough to complete)

---

### Component 5 — The Frontend Dashboard (`frontend/`)

Built with **Next.js** (React framework) + **TypeScript** + **Tailwind CSS**.

**Why Next.js?**
Next.js handles server-side rendering automatically, meaning the initial page load is fast even
on slow networks. It also provides file-based routing (`/upload`, `/contract/[id]`, `/about`)
without any configuration.

**Why TypeScript?**
TypeScript catches type errors at compile time. When the backend returns a JSON response, the
frontend has typed interfaces that guarantee the shape of the data matches what the components
expect. This prevented several bugs during development (e.g. `shap_value` vs `shap` key mismatch).

**Why Tailwind CSS?**
Utility-first CSS lets us write styles directly in JSX without creating separate CSS files.
This keeps the component files self-contained and makes the UI easy to modify.

---

#### Dashboard Pages

**`/` — Dashboard**
Shows the main contracts table loaded from `GET /contracts`. Features:
- Paginated table of pre-scored Phase 2 contracts (OCDS + GPPD, up to 500 rows per page)
- Filter by risk level, source dataset, minimum score, search by name
- Click any row → navigates to `/contract/[id]`

**`/contract/[id]` — Contract Detail**
Runs `POST /analyze` on demand. Shows:
- Full contract metadata (buyer, supplier, value, CPV, flags)
- IEP1 score with risk badge
- SHAP bar chart (top 5 features)
- "Generate AI Explanation" button → calls IEP2 → shows structured narrative

**`/upload` — Batch Upload**
The most powerful page. An auditor can upload any GPPD/OCDS-compatible CSV:
- Drag-and-drop zone with client-side column validation (no unnecessary network requests)
- Progress bar during processing
- Summary banner: total contracts, HIGH/MEDIUM/LOW counts + percentages, processing time
- Distribution bar (red/amber/green proportional to counts)
- Paginated results table with level filter (All / HIGH / MEDIUM / LOW)
- Each row expands to show: Contract ID, Source, AI Score + SHAP chart + AI Explanation
- Export CSV button
- Max file size: 200 MB — covers the largest country GPPD files (~140 MB for Austria)

**`/about` — About**
Static page documenting model performance, data sources, risk level definitions, and known
limitations (e.g. GPPD `tender_maincpv` field contains boolean artifacts, not real CPV codes).

---

## Why These Technology Choices?

### XGBoost over a neural network
Procurement data is tabular — rows and columns, not images or text. On tabular data, gradient
boosted trees consistently outperform neural networks. XGBoost is also fully interpretable via
SHAP, handles missing values natively, and trains in minutes rather than hours.

### IsolationForest alongside XGBoost
Supervised models can only detect fraud patterns they have seen before. Adding an unsupervised
anomaly detector means novel or previously unseen fraud schemes will still produce a high score
because they are statistically unusual, even if they don't match any labelled pattern.

### Blending at 70/30
This ratio was chosen because XGBoost (trained on CRI labels) is more reliable when the contract
resembles the training distribution. The 30% IsolationForest contribution provides a safety net
for out-of-distribution cases without diluting the precision of the supervised signal.

### CRI as training label
The Corruption Risk Index is computed by the Government Transparency Institute using a validated
academic methodology. It is the best available proxy for real corruption in procurement data.
Using it avoids circular reasoning (we would have if we had trained on our own Phase 2 flags).

### Groq as the LLM provider
Groq's inference hardware (LPU chips) produces LLaMA responses in ~1-2 seconds rather than the
10-30 seconds typical of other providers. For a dashboard that needs to generate explanations
on demand, latency matters more than marginal quality improvements.

### FastAPI over Flask/Django
FastAPI's native async support means the server can handle IEP1 (CPU-bound, runs in a thread
pool) and IEP2 (network I/O to Groq API) concurrently without blocking the event loop. Django
would require a separate async worker configuration to achieve the same.

---

## End-to-End Flow: What Happens When an Auditor Uploads a CSV?

```
1. Auditor drops a file into the upload zone
   └── Client validates columns before sending (no server round-trip if invalid)

2. File POSTed to POST /upload (FastAPI, max 200 MB, timeout 300s)

3. Backend reads CSV with pandas
   └── Detects GPPD vs OCDS format from column names
   └── Validates that at least one identity or value column is present

4. Feature engineering (direct inference path — no build_feature_matrix)
   └── _normalize()         → unify column names, parse types
   └── _build_X()           → compute the 22 features
   └── _impute()            → fill missing values by CPV group
   └── _enrich_aggregates() → attach buyer/supplier historical stats from aggregates.pkl

5. XGBoost scores all rows (model.predict)
6. IsolationForest scores all rows (model.score_samples)
7. Blend: 70% XGBoost + 30% IsolationForest → final_score per row

8. SHAP explanation (top 200 rows by score, 30s timeout)
   └── TreeExplainer on XGBoost model
   └── Returns top 5 features per contract with their contribution values

9. JSON response with all scored contracts sorted by score descending

10. Frontend renders:
    └── Summary banner (counts, percentages, processing time)
    └── Distribution bar (visual proportion of HIGH/MEDIUM/LOW)
    └── Paginated table (50 rows per page, filterable by level)

11. Auditor clicks a row → expands to show SHAP chart
12. Auditor clicks "Generate AI Explanation"
    └── POST /explain-direct → contract dict + IEP1 result sent to Groq
    └── LLM returns structured JSON (summary, key_findings, recommended_action, confidence)
    └── Rendered as the AI Audit Explanation panel
```

---

## Known Limitations

| Limitation | Detail |
|---|---|
| GPPD CPV codes | `tender_maincpv` in GPPD stores a boolean (t/f) not a real CPV code. CPV-based price comparison collapses to 2 groups for GPPD rows. |
| Buyer/supplier aggregates | `supplier_win_count` and `buyer_tender_count` default to 0 for entities not in the training data. A new buyer uploading their own CSV will get 0 for these features. |
| Precision ~49% | About half of HIGH-flagged contracts are false positives. SHAP and IEP2 help auditors filter these before opening an investigation. |
| SHAP limited to top 200 | SHAP on 200K rows would take minutes. Only the 200 highest-risk contracts get SHAP explanations automatically. Others can be explained by clicking through to `/contract/[id]`. |
| No real-time data | The system scores what is uploaded. It does not connect to live procurement APIs. |

---

## File Structure Summary

```
procurement-watchdog/
├── src/
│   └── phase3/
│       ├── features.py          Feature engineering pipeline (22 features)
│       ├── iep1_risk_model.py   XGBoost + IsolationForest training and inference
│       ├── iep2_explainer.py    LLM explanation engine (Groq / Grok / Claude)
│       └── orchestrator.py      FastAPI server — all endpoints, startup, CORS
├── frontend/
│   ├── app/
│   │   ├── page.tsx             Dashboard (main contracts table)
│   │   ├── contract/[id]/       Contract detail page
│   │   ├── upload/              Batch upload page
│   │   └── about/               About / model info
│   ├── components/
│   │   ├── ContractTable.tsx    Main sortable/filterable table
│   │   ├── ShapFactors.tsx      SHAP bar chart component
│   │   ├── RiskBadge.tsx        HIGH / MEDIUM / LOW coloured badge
│   │   ├── Sidebar.tsx          Navigation sidebar
│   │   └── UploadZone.tsx       Drag-and-drop upload with validation
│   └── lib/
│       ├── api.ts               All fetch calls to the FastAPI backend
│       └── types.ts             TypeScript interfaces for all API responses
├── models/
│   ├── risk_model.pkl           Trained XGBoost model bundle
│   ├── anomaly_detector.pkl     Trained IsolationForest
│   ├── aggregates.pkl           Buyer/supplier historical statistics
│   └── feature_columns.json    Feature schema (column order for inference)
├── output/
│   ├── flagged_contracts_ocds.csv   Phase 2 scored Belgian contracts
│   └── flagged_contracts_gppd.csv   Phase 2 scored multi-country contracts
├── data/
│   └── gppd/                    Raw GPPD country files (AM, AT, BE, DE, FR, ...)
├── .env                         GROQ_API_KEY and other secrets (never commit)
├── .env.example                 Template for required environment variables
├── requirements.txt             Python dependencies
├── docker-compose.yml           Run backend + frontend together with one command
├── Dockerfile.backend           Python/FastAPI container
└── frontend/Dockerfile          Node.js/Next.js container
```
