import {
  Shield,
  Brain,
  BarChart3,
  Database,
  AlertTriangle,
  CheckCircle,
  ArrowRight,
} from "lucide-react";

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
      <h2 className="text-base font-semibold text-slate-900">{title}</h2>
      {children}
    </section>
  );
}

function Stat({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub?: string;
}) {
  return (
    <div className="text-center p-4 bg-slate-50 rounded-lg border border-slate-100">
      <p className="text-2xl font-bold text-slate-900 tabular-nums">{value}</p>
      <p className="text-xs font-medium text-slate-600 mt-0.5">{label}</p>
      {sub && <p className="text-xs text-slate-400 mt-0.5">{sub}</p>}
    </div>
  );
}

export default function AboutPage() {
  return (
    <div className="space-y-6 max-w-3xl">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-slate-900">About</h1>
        <p className="text-sm text-slate-500 mt-0.5">
          How the Procurement Watchdog detects corruption risk in public contracts
        </p>
      </div>

      {/* What it does */}
      <Section title="What This Tool Does">
        <p className="text-sm text-slate-700 leading-relaxed">
          Procurement Watchdog is an AI-powered audit assistant that scores
          Belgian public procurement contracts for corruption risk. It combines
          a rules-based detection engine (Phase 2) with a trained XGBoost model
          and IsolationForest anomaly detector (Phase 3) to rank contracts by
          risk and provide narrative explanations for auditors.
        </p>
        <p className="text-sm text-slate-700 leading-relaxed">
          The system processes two data sources:{" "}
          <strong>OCDS</strong> (Belgium Digiwhist, star-schema format) and{" "}
          <strong>GPPD</strong> (GTI Global Public Procurement Dataset, flat
          format). Combined, this covers over 300,000 procurement records.
        </p>
      </Section>

      {/* Model performance */}
      <Section title="Model Performance">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
          <Stat label="ROC-AUC" value="0.878" sub="vs 0.719 rules baseline" />
          <Stat label="Test rows" value="60,390" sub="held-out set" />
          <Stat label="Precision" value="49.3%" sub="at 0.5 threshold" />
          <Stat label="Recall" value="45.8%" sub="at 0.5 threshold" />
        </div>
        <p className="text-xs text-slate-500">
          The AI model raises ROC-AUC by +15.9 percentage points over the
          rules-engine baseline. It is trained on pseudo-labels: CRI
          (Composite Risk Index) for GPPD rows, and normalised rules-engine
          score for OCDS rows.
        </p>
      </Section>

      {/* Pipeline */}
      <Section title="Detection Pipeline">
        <div className="space-y-3">
          {[
            {
              phase: "Phase 2",
              icon: AlertTriangle,
              color: "text-amber-600 bg-amber-50 border-amber-200",
              title: "Rules Engine — 5 Red Flags",
              points: [
                "Single bid (35 pts) — only one supplier competed",
                "Repeat winner (25 pts) — same supplier wins >10 times",
                "Abnormal price (20 pts) — award >3× CPV category median",
                "Price mismatch (20 pts) — award >2× lowest submitted bid",
                "Missing documents — award notice absent (watchlist only)",
              ],
            },
            {
              phase: "Phase 3",
              icon: Brain,
              color: "text-violet-600 bg-violet-50 border-violet-200",
              title: "AI Scoring — IEP1 + IEP2",
              points: [
                "XGBoost regressor on 22 engineered features (0–1 score)",
                "IsolationForest anomaly detector blended 70/30",
                "SHAP values explain top contributing factors per contract",
                "Groq LLM (llama-3.3-70b) generates plain-English audit narratives",
              ],
            },
          ].map(({ phase, icon: Icon, color, title, points }) => (
            <div
              key={phase}
              className={`border rounded-lg p-4 ${color.split(" ").slice(1).join(" ")}`}
            >
              <div className="flex items-center gap-2 mb-2">
                <Icon className={`w-4 h-4 ${color.split(" ")[0]}`} />
                <span className="text-xs font-bold uppercase tracking-wider text-slate-500">
                  {phase}
                </span>
                <span className="text-sm font-semibold text-slate-800">
                  {title}
                </span>
              </div>
              <ul className="space-y-1">
                {points.map((p) => (
                  <li key={p} className="flex items-start gap-1.5 text-xs text-slate-600">
                    <ArrowRight className="w-3 h-3 mt-0.5 text-slate-400 flex-shrink-0" />
                    {p}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </Section>

      {/* Data sources */}
      <Section title="Data Sources">
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <Database className="w-4 h-4 text-blue-500" />
              <span className="text-sm font-semibold text-slate-800">
                OCDS — Belgium Digiwhist
              </span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Star-schema format with 11 linked CSV files. One row per tender.
              Covers Belgian federal and regional public contracts.
            </p>
            <div className="flex flex-wrap gap-1 mt-2">
              {["tender_id", "award_value_amount", "tenderer_count", "supplier_names", "has_award_notice"].map((c) => (
                <code key={c} className="text-xs bg-blue-50 border border-blue-100 text-blue-700 px-1.5 py-0.5 rounded font-mono">
                  {c}
                </code>
              ))}
            </div>
          </div>
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <Database className="w-4 h-4 text-violet-500" />
              <span className="text-sm font-semibold text-slate-800">
                GPPD — GTI Global Procurement
              </span>
            </div>
            <p className="text-xs text-slate-600 leading-relaxed">
              Flat denormalised format. One row per bid/lot. Includes
              pre-computed corruption indicators (CRI, corr_singleb).
              188,842 rows → 108,624 unique tenders after deduplication.
            </p>
            <div className="flex flex-wrap gap-1 mt-2">
              {["tender_id", "tender_finalprice", "lot_bidscount", "corr_singleb", "cri"].map((c) => (
                <code key={c} className="text-xs bg-violet-50 border border-violet-100 text-violet-700 px-1.5 py-0.5 rounded font-mono">
                  {c}
                </code>
              ))}
            </div>
          </div>
        </div>
      </Section>

      {/* Risk levels */}
      <Section title="Risk Level Definitions">
        <div className="space-y-2">
          {[
            {
              level: "HIGH",
              rules: "Rules score ≥ 50",
              ai: "AI score ≥ 0.50",
              color: "bg-red-50 border-red-200",
              badge: "bg-red-100 text-red-700",
              meaning: "Two or more flags fired. Immediate review recommended.",
            },
            {
              level: "MEDIUM",
              rules: "Rules score 25–49",
              ai: "AI score 0.25–0.49",
              color: "bg-amber-50 border-amber-200",
              badge: "bg-amber-100 text-amber-700",
              meaning: "One significant flag or two minor signals. Enhanced monitoring.",
            },
            {
              level: "LOW",
              rules: "Rules score < 25",
              ai: "AI score < 0.25",
              color: "bg-emerald-50 border-emerald-200",
              badge: "bg-emerald-100 text-emerald-700",
              meaning: "No significant flags. Standard audit cycle.",
            },
          ].map(({ level, rules, ai, color, badge, meaning }) => (
            <div
              key={level}
              className={`flex items-start gap-3 border rounded-lg px-4 py-3 ${color}`}
            >
              <span className={`text-xs font-bold px-2 py-0.5 rounded mt-0.5 ${badge}`}>
                {level}
              </span>
              <div className="text-xs text-slate-600 space-y-0.5">
                <p className="font-medium text-slate-800">{meaning}</p>
                <p>
                  <span className="text-slate-500">Phase 2:</span> {rules}
                  {"  "}
                  <span className="text-slate-500 ml-3">Phase 3:</span> {ai}
                </p>
              </div>
            </div>
          ))}
        </div>
      </Section>

      {/* Limitations */}
      <Section title="Known Limitations">
        <ul className="space-y-2">
          {[
            "Precision 49.3% at the 0.5 threshold — roughly half of HIGH-flagged contracts may be false positives. Human review is essential.",
            "Buyer/supplier aggregate features (win rates, concentration) use training-set lookup tables; unseen entities default to zero, reducing score accuracy for new parties.",
            "GPPD CPV codes are stored as boolean artifacts in the raw data (True/False → 't'/'f') and are cleaned to null. CPV-based features use OCDS codes only.",
            "The system is trained on Belgian data; precision/recall will differ if applied to other jurisdictions.",
          ].map((text) => (
            <li key={text} className="flex items-start gap-2 text-xs text-slate-600">
              <CheckCircle className="w-3.5 h-3.5 text-slate-400 mt-0.5 flex-shrink-0" />
              {text}
            </li>
          ))}
        </ul>
      </Section>

      {/* Footer note */}
      <div className="flex items-center gap-2 text-xs text-slate-400 pb-2">
        <Shield className="w-3.5 h-3.5" />
        <span>
          Procurement Watchdog · Phase 3 AI Engine ·{" "}
          <BarChart3 className="w-3 h-3 inline" /> 301,949 contracts ·
          XGBoost + IsolationForest + Groq LLM
        </span>
      </div>
    </div>
  );
}
