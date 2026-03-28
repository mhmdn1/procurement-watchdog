"use client";

import type { AuditReport } from "@/lib/types";
import { RiskBadge } from "./RiskBadge";
import { ShapFactors } from "./ShapFactors";
import { formatCurrency } from "@/lib/utils";
import {
  AlertTriangle,
  Building2,
  User,
  DollarSign,
  Tag,
  Clock,
  Database,
  CheckCircle,
  XCircle,
} from "lucide-react";

interface Props {
  report: AuditReport;
}

function InfoRow({
  icon: Icon,
  label,
  value,
}: {
  icon: React.ElementType;
  label: string;
  value: React.ReactNode;
}) {
  return (
    <div className="flex items-start gap-2.5">
      <Icon className="w-4 h-4 text-gray-400 mt-0.5 flex-shrink-0" />
      <div className="min-w-0">
        <p className="text-xs text-gray-500">{label}</p>
        <p className="text-sm font-medium text-gray-900 break-words">
          {value ?? "—"}
        </p>
      </div>
    </div>
  );
}

export function AuditReport({ report }: Props) {
  const { explanation } = report;
  const scorePct = (report.risk_score * 100).toFixed(1);

  return (
    <div className="space-y-5">
      {/* ── Header card ── */}
      <div className="bg-white rounded-xl border border-gray-200 p-6">
        <div className="flex items-start justify-between gap-4 flex-wrap">
          <div>
            <p className="text-xs text-gray-400 font-mono">
              Contract #{report.contract_id}
            </p>
            <div className="flex items-baseline gap-3 mt-2">
              <span className="text-5xl font-bold text-gray-900 tabular-nums">
                {scorePct}%
              </span>
              <div>
                <RiskBadge level={report.risk_level} size="lg" />
                <p className="text-xs text-gray-400 mt-1">AI Risk Score</p>
              </div>
            </div>
          </div>

          {report.risk_level === "HIGH" && (
            <div className="flex items-center gap-1.5 bg-red-50 text-red-700 rounded-lg px-3 py-2 text-sm font-medium border border-red-100">
              <AlertTriangle className="w-4 h-4 flex-shrink-0" />
              Requires Investigation
            </div>
          )}
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mt-6 pt-5 border-t border-gray-100">
          <InfoRow icon={Building2} label="Buyer" value={report.buyer_name} />
          <InfoRow icon={User} label="Supplier" value={report.supplier_name} />
          <InfoRow
            icon={DollarSign}
            label="Award Value"
            value={formatCurrency(report.award_value)}
          />
          <InfoRow icon={Tag} label="CPV Code" value={report.cpv_code} />
        </div>

        <div className="flex items-center gap-4 mt-4 text-xs text-gray-400">
          <span className="flex items-center gap-1">
            <Clock className="w-3 h-3" />
            {report.processing_time_ms.toFixed(0)} ms
          </span>
          <span className="flex items-center gap-1">
            <Database className="w-3 h-3" />
            {report.data_source}
          </span>
          <span>Model: {report.model_version}</span>
        </div>
      </div>

      {/* ── Two-column: SHAP + Flags ── */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-5">
        <div className="lg:col-span-3 bg-white rounded-xl border border-gray-200 p-6">
          <h3 className="text-sm font-semibold text-gray-900 mb-4">
            Risk Factor Analysis (SHAP)
          </h3>
          <ShapFactors factors={report.top_factors} />
        </div>

        <div className="lg:col-span-2 bg-white rounded-xl border border-gray-200 p-6 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-gray-900 mb-3">
              Rules Engine Flags
            </h3>
            {report.flags_triggered.length === 0 ? (
              <div className="flex items-center gap-2 text-sm text-emerald-600">
                <CheckCircle className="w-4 h-4" />
                No rules triggered
              </div>
            ) : (
              <ul className="space-y-2">
                {report.flags_triggered.map((flag) => (
                  <li
                    key={flag}
                    className="flex items-center gap-2 text-sm text-red-700"
                  >
                    <XCircle className="w-4 h-4 text-red-400 flex-shrink-0" />
                    {flag.replace(/_/g, " ")}
                  </li>
                ))}
              </ul>
            )}
          </div>

          {report.anomaly_score != null && (
            <div className="pt-4 border-t border-gray-100">
              <p className="text-xs text-gray-500 mb-1.5">
                Isolation Forest Anomaly Score
              </p>
              <div className="flex items-center gap-2">
                <div className="flex-1 bg-gray-100 rounded-full h-2">
                  <div
                    className="h-2 rounded-full bg-orange-400 transition-all"
                    style={{
                      width: `${Math.min(100, report.anomaly_score * 100)}%`,
                    }}
                  />
                </div>
                <span className="text-sm font-mono text-gray-700 w-12 text-right">
                  {report.anomaly_score.toFixed(3)}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* ── LLM Explanation ── */}
      {explanation ? (
        <div className="bg-white rounded-xl border border-gray-200 p-6">
          <h3 className="text-sm font-semibold text-gray-900 mb-3">
            AI Narrative Explanation
          </h3>

          <p className="text-sm text-gray-700 leading-relaxed">
            {explanation.summary}
          </p>

          {explanation.key_findings?.length > 0 && (
            <div className="mt-4">
              <p className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-2">
                Key Findings
              </p>
              <ul className="space-y-2">
                {explanation.key_findings.map((f, i) => (
                  <li key={i} className="bg-gray-50 rounded-lg p-3 border border-gray-100">
                    <p className="text-sm font-medium text-gray-800">
                      {f.finding}
                    </p>
                    <p className="text-xs text-gray-500 mt-0.5">{f.evidence}</p>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mt-5 pt-4 border-t border-gray-100">
            <div>
              <p className="text-xs text-gray-400 uppercase tracking-wide font-medium">
                Recommended Action
              </p>
              <p className="text-sm text-gray-800 mt-1">
                {explanation.recommended_action}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400 uppercase tracking-wide font-medium">
                Confidence
              </p>
              <p className="text-sm text-gray-800 mt-1">
                {explanation.confidence}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-400 uppercase tracking-wide font-medium">
                Data Limitations
              </p>
              <p className="text-sm text-gray-600 mt-1">
                {explanation.data_limitations}
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="bg-gray-50 rounded-xl border border-dashed border-gray-200 p-6 text-center">
          <p className="text-sm text-gray-400">
            No AI explanation generated yet. Click{" "}
            <span className="font-medium text-gray-600">
              Generate AI Explanation
            </span>{" "}
            above to fetch a narrative from Groq.
          </p>
        </div>
      )}
    </div>
  );
}
