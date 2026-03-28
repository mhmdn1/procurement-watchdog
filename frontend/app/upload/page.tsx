"use client";

import { useState, useCallback, useMemo } from "react";
import { UploadZone } from "@/components/UploadZone";
import { RiskBadge } from "@/components/RiskBadge";
import { ShapFactors } from "@/components/ShapFactors";
import { formatCurrency } from "@/lib/utils";
import { explainDirect } from "@/lib/api";
import type { DirectExplanation } from "@/lib/api";
import type { UploadResponse, UploadResult, RiskLevel } from "@/lib/types";
import {
  AlertTriangle,
  Activity,
  TrendingDown,
  Download,
  FileDown,
  Clock,
  Database,
  ChevronDown,
  ChevronUp,
  ChevronLeft,
  ChevronRight,
  Filter,
  Sparkles,
  Loader2,
} from "lucide-react";

const PAGE_SIZE = 50;

// ── Sample CSV template ────────────────────────────────────────────────────────

const SAMPLE_ROWS = [
  ["SAMPLE-001", "City of Brussels",    "ACME Cleaning Services",  "125000",   "1", "90910000"],
  ["SAMPLE-002", "Province of Liège",   "Euro Tech SPRL",          "890000",   "1", "72000000"],
  ["SAMPLE-003", "Federal Police",      "BuildCo NV",              "2400000",  "3", "45000000"],
  ["SAMPLE-004", "Flemish Government",  "DataSystems SA",          "450000",   "2", "48000000"],
  ["SAMPLE-005", "City of Ghent",       "UniServ BVBA",            "78000",    "1", "80000000"],
];
const SAMPLE_HEADER = "tender_id,buyer_name,supplier_name,award_value,num_bidders,cpv_code";
const SAMPLE_CSV    = [SAMPLE_HEADER, ...SAMPLE_ROWS.map((r) => r.join(","))].join("\n");

function downloadSample() {
  const blob = new Blob([SAMPLE_CSV], { type: "text/csv" });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement("a");
  a.href     = url;
  a.download = "procurement_template.csv";
  a.click();
  URL.revokeObjectURL(url);
}

// ── CSV export of results ──────────────────────────────────────────────────────

function downloadResults(contracts: UploadResult[]) {
  const header = "contract_id,buyer_name,supplier_name,award_value,cpv_code,ai_score,ai_level,flags,source";
  const rows   = contracts.map((c) => [
    `"${c.contract_id}"`,
    `"${c.buyer_name ?? ""}"`,
    `"${c.supplier_name ?? ""}"`,
    c.award_value ?? "",
    `"${c.cpv_code ?? ""}"`,
    c.ai_score.toFixed(4),
    c.ai_level,
    `"${c.flags_triggered.join("; ")}"`,
    c.source,
  ].join(","));
  const csv  = [header, ...rows].join("\n");
  const blob = new Blob([csv], { type: "text/csv" });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement("a");
  a.href     = url;
  a.download = "upload_results.csv";
  a.click();
  URL.revokeObjectURL(url);
}

// ── Score bar (0–1 AI score) ───────────────────────────────────────────────────

function ScoreBar({ score }: { score: number }) {
  const pct   = Math.round(score * 100);
  const color = pct >= 50 ? "bg-red-500" : pct >= 25 ? "bg-amber-400" : "bg-emerald-400";
  return (
    <div className="flex items-center gap-2 min-w-[100px]">
      <div className="flex-1 h-1.5 rounded-full bg-slate-100 overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs tabular-nums font-mono text-slate-600 w-8 text-right">
        {pct}%
      </span>
    </div>
  );
}

// ── Summary banner ─────────────────────────────────────────────────────────────

function SummaryBanner({ res }: { res: UploadResponse }) {
  const avg     = res.contracts.length
    ? res.contracts.reduce((s, c) => s + c.ai_score, 0) / res.contracts.length
    : 0;
  const highPct = res.total ? Math.round(res.high_count   / res.total * 100) : 0;
  const medPct  = res.total ? Math.round(res.medium_count / res.total * 100) : 0;
  const lowPct  = res.total ? Math.round(res.low_count    / res.total * 100) : 0;

  return (
    <div className="bg-white border border-slate-200 rounded-xl px-5 py-4 shadow-sm flex-1">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-sm mb-3">
        <span className="font-semibold text-slate-800">
          {res.total.toLocaleString()} contracts analysed
        </span>
        <span className="flex items-center gap-1.5 text-xs text-slate-500">
          <Database className="w-3.5 h-3.5" />
          {res.detected_source} format
        </span>
        <span className="flex items-center gap-1.5 text-xs text-slate-500">
          <Clock className="w-3.5 h-3.5" />
          {(res.processing_time_ms / 1000).toFixed(1)}s
        </span>
        <span className="ml-auto text-xs text-slate-400">
          avg score <span className="font-mono text-slate-600">{Math.round(avg * 100)}%</span>
        </span>
      </div>

      {/* Distribution bar */}
      <div className="flex rounded-full overflow-hidden h-2 mb-2">
        <div className="bg-red-500"   style={{ width: `${highPct}%` }} title={`HIGH ${highPct}%`} />
        <div className="bg-amber-400" style={{ width: `${medPct}%`  }} title={`MEDIUM ${medPct}%`} />
        <div className="bg-emerald-400" style={{ width: `${lowPct}%` }} title={`LOW ${lowPct}%`} />
      </div>

      <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs">
        <span className="flex items-center gap-1.5 text-red-700">
          <AlertTriangle className="w-3 h-3" />
          <span className="font-mono font-semibold">{res.high_count.toLocaleString()}</span>
          <span className="text-slate-500">HIGH ({highPct}%)</span>
        </span>
        <span className="flex items-center gap-1.5 text-amber-600">
          <Activity className="w-3 h-3" />
          <span className="font-mono font-semibold">{res.medium_count.toLocaleString()}</span>
          <span className="text-slate-500">MEDIUM ({medPct}%)</span>
        </span>
        <span className="flex items-center gap-1.5 text-emerald-600">
          <TrendingDown className="w-3 h-3" />
          <span className="font-mono font-semibold">{res.low_count.toLocaleString()}</span>
          <span className="text-slate-500">LOW ({lowPct}%)</span>
        </span>
      </div>
    </div>
  );
}

// ── Flag pill ─────────────────────────────────────────────────────────────────

const FLAG_COLORS: Record<string, string> = {
  single_bid:     "bg-red-100 text-red-700 border-red-200",
  repeat_winner:  "bg-orange-100 text-orange-700 border-orange-200",
  abnormal_price: "bg-yellow-100 text-yellow-700 border-yellow-200",
  price_mismatch: "bg-purple-100 text-purple-700 border-purple-200",
  missing_docs:   "bg-slate-100 text-slate-600 border-slate-200",
};

function FlagPill({ flag }: { flag: string }) {
  const cls = FLAG_COLORS[flag] ?? "bg-slate-100 text-slate-600 border-slate-200";
  return (
    <span className={`inline-flex items-center border rounded px-1.5 py-0.5 text-xs font-medium whitespace-nowrap ${cls}`}>
      {flag.replace(/_/g, " ")}
    </span>
  );
}

// ── Expandable row ────────────────────────────────────────────────────────────

const CONFIDENCE_COLOR: Record<string, string> = {
  HIGH:   "text-red-600 bg-red-50 border-red-200",
  MEDIUM: "text-amber-600 bg-amber-50 border-amber-200",
  LOW:    "text-slate-600 bg-slate-50 border-slate-200",
};

const ACTION_COLOR: Record<string, string> = {
  "Immediate investigation": "text-red-700 font-semibold",
  "Enhanced monitoring":     "text-amber-700 font-semibold",
  "Flag for review":         "text-blue-700",
  "Low priority":            "text-slate-500",
};

function ExplanationPanel({ c }: { c: UploadResult }) {
  const [state, setState] = useState<"idle" | "loading" | "done" | "error">("idle");
  const [expl,  setExpl]  = useState<DirectExplanation | null>(null);
  const [errMsg, setErr]  = useState<string>("");

  const run = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setState("loading");
    try {
      const contractData: Record<string, unknown> = {
        contract_id:   c.contract_id,
        buyer_name:    c.buyer_name,
        supplier_name: c.supplier_name,
        award_value:   c.award_value,
        cpv_code:      c.cpv_code,
        source:        c.source,
      };
      const iep1: Record<string, unknown> = {
        risk_score:  c.ai_score,
        risk_level:  c.ai_level,
        top_factors: c.top_factors,
      };
      const result = await explainDirect(contractData, iep1);
      if (result.error) {
        setErr(result.error);
        setState("error");
      } else {
        setExpl(result);
        setState("done");
      }
    } catch (err) {
      setErr(err instanceof Error ? err.message : "Request failed");
      setState("error");
    }
  };

  if (state === "idle") {
    return (
      <button
        onClick={run}
        className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-blue-700 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 transition-colors"
      >
        <Sparkles className="w-3.5 h-3.5" />
        Generate AI Explanation
      </button>
    );
  }

  if (state === "loading") {
    return (
      <div className="flex items-center gap-2 text-xs text-slate-500">
        <Loader2 className="w-3.5 h-3.5 animate-spin" />
        Generating explanation…
      </div>
    );
  }

  if (state === "error") {
    return (
      <div className="space-y-2">
        <p className="text-xs text-red-600">{errMsg}</p>
        <button
          onClick={run}
          className="text-xs text-slate-500 hover:text-slate-700 underline"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!expl) return null;

  return (
    <div className="space-y-3 text-xs">
      {/* Summary */}
      <p className="text-slate-800 font-medium leading-relaxed">{expl.summary}</p>

      {/* Key findings */}
      {expl.key_findings?.length > 0 && (
        <div className="space-y-2">
          <p className="text-slate-500 uppercase tracking-wide font-semibold text-[10px]">Key Findings</p>
          {expl.key_findings.map((f, i) => (
            <div key={i} className="bg-white rounded-lg border border-slate-100 px-3 py-2 space-y-0.5">
              <p className="font-medium text-slate-700">{f.finding}</p>
              <p className="text-slate-500">{f.evidence}</p>
            </div>
          ))}
        </div>
      )}

      {/* Action + confidence row */}
      <div className="flex flex-wrap items-center gap-3 pt-1">
        <div>
          <span className="text-slate-400 text-[10px] uppercase tracking-wide">Recommended action  </span>
          <span className={ACTION_COLOR[expl.recommended_action] ?? "text-slate-700"}>
            {expl.recommended_action}
          </span>
        </div>
        {expl.confidence && (
          <span className={`border rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${CONFIDENCE_COLOR[expl.confidence] ?? "text-slate-600 bg-slate-50 border-slate-200"}`}>
            {expl.confidence} confidence
          </span>
        )}
      </div>

      {/* Data limitations */}
      {expl.data_limitations && (
        <p className="text-slate-400 italic">{expl.data_limitations}</p>
      )}
    </div>
  );
}

function ContractRow({ c, rank }: { c: UploadResult; rank: number }) {
  const [open, setOpen] = useState(false);

  return (
    <>
      <tr
        className="hover:bg-slate-50/70 transition-colors cursor-pointer group"
        onClick={() => setOpen((o) => !o)}
      >
        {/* Rank */}
        <td className="px-3 py-2.5 text-xs tabular-nums text-slate-400 w-10">
          {rank}
        </td>
        <td className="px-3 py-2.5">
          <RiskBadge level={c.ai_level as RiskLevel} />
        </td>
        <td
          className="px-3 py-2.5 max-w-[200px] truncate text-xs text-slate-800"
          title={c.buyer_name ?? ""}
        >
          {c.buyer_name ?? <span className="text-slate-300">—</span>}
        </td>
        <td
          className="px-3 py-2.5 max-w-[180px] truncate text-xs text-slate-600"
          title={c.supplier_name ?? ""}
        >
          {c.supplier_name ?? <span className="text-slate-300">—</span>}
        </td>
        <td className="px-3 py-2.5 text-xs tabular-nums text-slate-700 whitespace-nowrap">
          {formatCurrency(c.award_value)}
        </td>
        <td className="px-3 py-2.5 text-xs font-mono text-slate-500">
          {c.cpv_code ?? <span className="text-slate-300">—</span>}
        </td>
        <td className="px-3 py-2.5">
          <div className="flex flex-wrap gap-1 max-w-[220px]">
            {c.flags_triggered.length === 0 ? (
              <span className="text-slate-300 text-xs">—</span>
            ) : (
              c.flags_triggered.slice(0, 3).map((f) => <FlagPill key={f} flag={f} />)
            )}
            {c.flags_triggered.length > 3 && (
              <span className="text-xs text-slate-400">+{c.flags_triggered.length - 3}</span>
            )}
          </div>
        </td>
        {/* Score: bar + numeric value */}
        <td className="px-3 py-2.5">
          <div className="space-y-0.5">
            <ScoreBar score={c.ai_score} />
            <p className="text-[10px] tabular-nums text-slate-400 text-right pr-0.5">
              {c.ai_score.toFixed(4)}
            </p>
          </div>
        </td>
        <td className="px-3 py-2.5 text-right">
          {open
            ? <ChevronUp className="w-3.5 h-3.5 text-slate-400 ml-auto" />
            : <ChevronDown className="w-3.5 h-3.5 text-slate-300 group-hover:text-slate-400 ml-auto transition-colors" />
          }
        </td>
      </tr>

      {/* Expandable panel */}
      {open && (
        <tr className="bg-slate-50/80">
          <td colSpan={9} className="px-6 py-4 border-t border-slate-100">
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

              {/* Column 1 — contract details */}
              <div>
                <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
                  Contract Details
                </p>
                <dl className="space-y-1 text-xs">
                  <div className="flex gap-2">
                    <dt className="text-slate-400 w-20 shrink-0">ID</dt>
                    <dd className="font-mono text-slate-700 break-all">{c.contract_id}</dd>
                  </div>
                  <div className="flex gap-2">
                    <dt className="text-slate-400 w-20 shrink-0">Source</dt>
                    <dd className="text-slate-600">{c.source}</dd>
                  </div>
                  <div className="flex gap-2">
                    <dt className="text-slate-400 w-20 shrink-0">AI Score</dt>
                    <dd className="font-mono font-semibold text-slate-700">
                      {c.ai_score.toFixed(4)}{" "}
                      <span className="text-slate-400 font-normal">({Math.round(c.ai_score * 100)}%)</span>
                    </dd>
                  </div>
                </dl>
              </div>

              {/* Column 2 — SHAP */}
              <div>
                <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
                  Risk Factors (SHAP)
                </p>
                {c.top_factors.length > 0 ? (
                  <ShapFactors factors={c.top_factors} />
                ) : (
                  <p className="text-xs text-slate-400 italic">
                    SHAP available for top 200 highest-risk contracts only.
                  </p>
                )}
              </div>

              {/* Column 3 — AI explanation */}
              <div>
                <p className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-3">
                  AI Audit Explanation
                </p>
                <ExplanationPanel c={c} />
              </div>

            </div>
          </td>
        </tr>
      )}
    </>
  );
}

// ── Results table with pagination + level filter ──────────────────────────────

function ResultsTable({ contracts }: { contracts: UploadResult[] }) {
  const [page, setPage]         = useState(1);
  const [levelFilter, setLevel] = useState<"ALL" | "HIGH" | "MEDIUM" | "LOW">("ALL");

  const filtered = useMemo(
    () => levelFilter === "ALL" ? contracts : contracts.filter((c) => c.ai_level === levelFilter),
    [contracts, levelFilter],
  );

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage   = Math.min(page, totalPages);
  const pageSlice  = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);
  const globalOffset = (safePage - 1) * PAGE_SIZE;

  // Reset to page 1 when filter changes
  const handleLevel = (lvl: typeof levelFilter) => {
    setLevel(lvl);
    setPage(1);
  };

  const LEVEL_BTNS: { label: string; value: typeof levelFilter; cls: string }[] = [
    { label: "All",    value: "ALL",    cls: "text-slate-600 hover:bg-slate-100" },
    { label: "HIGH",   value: "HIGH",   cls: "text-red-600   hover:bg-red-50" },
    { label: "MEDIUM", value: "MEDIUM", cls: "text-amber-600 hover:bg-amber-50" },
    { label: "LOW",    value: "LOW",    cls: "text-emerald-600 hover:bg-emerald-50" },
  ];

  return (
    <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">

      {/* ── Toolbar ── */}
      <div className="flex items-center justify-between gap-3 px-4 py-2.5 border-b border-slate-100 bg-slate-50/60">
        <div className="flex items-center gap-1.5">
          <Filter className="w-3.5 h-3.5 text-slate-400" />
          {LEVEL_BTNS.map(({ label, value, cls }) => (
            <button
              key={value}
              onClick={() => handleLevel(value)}
              className={`px-2.5 py-1 rounded text-xs font-medium transition-colors ${cls} ${
                levelFilter === value ? "ring-1 ring-inset ring-current bg-white" : ""
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        <span className="text-xs text-slate-400">
          {filtered.length.toLocaleString()} contract{filtered.length !== 1 ? "s" : ""}
          {levelFilter !== "ALL" && (
            <span className="ml-1 text-slate-300">
              (of {contracts.length.toLocaleString()} total)
            </span>
          )}
        </span>
      </div>

      {/* ── Table ── */}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-100">
              {["#", "Risk", "Buyer", "Supplier", "Value", "CPV", "Flags", "AI Score", ""].map(
                (h) => (
                  <th
                    key={h}
                    className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide whitespace-nowrap"
                  >
                    {h}
                  </th>
                )
              )}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-50">
            {pageSlice.map((c, i) => (
              <ContractRow
                key={`${c.contract_id}-${c.source}-${globalOffset + i}`}
                c={c}
                rank={globalOffset + i + 1}
              />
            ))}
          </tbody>
        </table>
      </div>

      {/* ── Pagination ── */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between gap-3 px-4 py-3 border-t border-slate-100 bg-slate-50/40">
          <span className="text-xs text-slate-400">
            Page {safePage} of {totalPages.toLocaleString()} &nbsp;·&nbsp;
            rows {((safePage - 1) * PAGE_SIZE + 1).toLocaleString()}–{Math.min(safePage * PAGE_SIZE, filtered.length).toLocaleString()}
          </span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setPage(1)}
              disabled={safePage === 1}
              className="px-2 py-1 text-xs rounded border border-slate-200 disabled:opacity-30 hover:bg-slate-100 transition-colors"
            >
              «
            </button>
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={safePage === 1}
              className="p-1 rounded border border-slate-200 disabled:opacity-30 hover:bg-slate-100 transition-colors"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>

            {/* Page number pills — show up to 5 around current page */}
            {Array.from({ length: Math.min(5, totalPages) }, (_, k) => {
              const start = Math.max(1, Math.min(safePage - 2, totalPages - 4));
              return start + k;
            }).map((n) => (
              <button
                key={n}
                onClick={() => setPage(n)}
                className={`px-2.5 py-1 text-xs rounded border transition-colors ${
                  n === safePage
                    ? "bg-blue-600 text-white border-blue-600"
                    : "border-slate-200 hover:bg-slate-100 text-slate-600"
                }`}
              >
                {n}
              </button>
            ))}

            <button
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={safePage === totalPages}
              className="p-1 rounded border border-slate-200 disabled:opacity-30 hover:bg-slate-100 transition-colors"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setPage(totalPages)}
              disabled={safePage === totalPages}
              className="px-2 py-1 text-xs rounded border border-slate-200 disabled:opacity-30 hover:bg-slate-100 transition-colors"
            >
              »
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function UploadPage() {
  const [uploadRes, setUploadRes] = useState<UploadResponse | null>(null);

  const handleResults = useCallback((res: UploadResponse) => {
    setUploadRes(res);
  }, []);

  return (
    <div className="space-y-6">
      {/* ── Header ── */}
      <div className="flex items-start justify-between gap-4 flex-wrap">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Batch Contract Analysis</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Upload a CSV of procurement contracts. The IEP1 AI engine scores every row
            and returns a risk-ranked report.
          </p>
        </div>

        {/* Sample template download */}
        <button
          onClick={downloadSample}
          className="flex items-center gap-1.5 text-xs text-slate-600 bg-white border border-slate-200 px-3 py-1.5 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap"
        >
          <FileDown className="w-3.5 h-3.5" />
          Download sample CSV
        </button>
      </div>

      {/* ── Column guide ── */}
      <div className="bg-slate-50 border border-slate-200 rounded-xl px-5 py-4 text-xs text-slate-600 space-y-2">
        <p className="font-semibold text-slate-700">Accepted column formats</p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <div>
            <p className="font-medium text-slate-500 mb-1">OCDS / report format</p>
            <div className="flex flex-wrap gap-1">
              {["tender_id","buyer_name","supplier_name","award_value","num_bidders","cpv_code"].map((c) => (
                <code key={c} className="bg-white border border-slate-200 rounded px-1.5 py-0.5 font-mono">
                  {c}
                </code>
              ))}
            </div>
          </div>
          <div>
            <p className="font-medium text-slate-500 mb-1">GPPD format (auto-detected)</p>
            <div className="flex flex-wrap gap-1">
              {["tender_id","buyer_name","bidder_name","tender_finalprice","lot_bidscount","corr_singleb","cri"].map((c) => (
                <code key={c} className="bg-white border border-slate-200 rounded px-1.5 py-0.5 font-mono">
                  {c}
                </code>
              ))}
            </div>
          </div>
        </div>
        <p className="text-slate-400 pt-1">
          Missing columns are imputed automatically. Any extra columns are ignored.
        </p>
      </div>

      {/* ── Upload zone ── */}
      <UploadZone onResults={handleResults} />

      {/* ── Results ── */}
      {uploadRes && (
        <div className="space-y-4">
          <div className="flex items-start gap-3 flex-wrap">
            <SummaryBanner res={uploadRes} />
            <button
              onClick={() => downloadResults(uploadRes.contracts)}
              className="flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 px-3 py-2 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shadow-sm self-start"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV
            </button>
          </div>

          <ResultsTable contracts={uploadRes.contracts} />
        </div>
      )}
    </div>
  );
}
