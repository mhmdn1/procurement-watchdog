"use client";

import { useState, useEffect } from "react";
import { useParams, useSearchParams } from "next/navigation";
import Link from "next/link";
import { analyzeContract } from "@/lib/api";
import { AuditReport } from "@/components/AuditReport";
import type { AuditReport as AuditReportType } from "@/lib/types";
import { ArrowLeft, Sparkles, RefreshCw } from "lucide-react";

export default function ContractDetailPage() {
  const { id } = useParams<{ id: string }>();
  const searchParams = useSearchParams();
  const contractId = decodeURIComponent(id);
  const source = (searchParams.get("source") ?? "auto") as "ocds" | "gppd" | "auto";

  const [report, setReport] = useState<AuditReportType | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);

  // Fetch report (no explanation on first load to keep latency low)
  const fetchReport = async (withExplain: boolean) => {
    if (withExplain) {
      setExplainLoading(true);
    } else {
      setLoading(true);
    }
    setError(null);

    try {
      const data = await analyzeContract(contractId, withExplain, source);
      setReport(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load contract");
    } finally {
      setLoading(false);
      setExplainLoading(false);
    }
  };

  useEffect(() => {
    fetchReport(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [contractId]);

  return (
    <div className="space-y-6">
      {/* ── Breadcrumb + actions ── */}
      <div className="flex items-center justify-between gap-4 flex-wrap">
        <nav className="flex items-center gap-2 text-sm text-gray-500">
          <Link
            href="/"
            className="hover:text-gray-800 flex items-center gap-1 transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
            Dashboard
          </Link>
          <span className="text-gray-300">/</span>
          <span className="font-mono text-gray-800 text-xs bg-gray-100 px-2 py-0.5 rounded">
            {contractId}
          </span>
        </nav>

        <div className="flex items-center gap-2">
          {/* Refresh score */}
          <button
            onClick={() => fetchReport(false)}
            disabled={loading || explainLoading}
            className="flex items-center gap-1.5 text-xs text-gray-500 bg-white border border-gray-200 px-3 py-1.5 rounded-lg hover:bg-gray-50 disabled:opacity-40 transition-colors"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${loading && !explainLoading ? "animate-spin" : ""}`}
            />
            Refresh Score
          </button>

          {/* Generate explanation (calls Groq) */}
          {report && !report.explanation && (
            <button
              onClick={() => fetchReport(true)}
              disabled={loading || explainLoading}
              className="flex items-center gap-1.5 text-xs bg-violet-600 text-white px-3 py-1.5 rounded-lg hover:bg-violet-700 disabled:opacity-50 transition-colors font-medium"
            >
              <Sparkles
                className={`w-3.5 h-3.5 ${explainLoading ? "animate-spin" : ""}`}
              />
              {explainLoading ? "Generating…" : "Generate AI Explanation"}
            </button>
          )}
        </div>
      </div>

      {/* ── Content ── */}
      {loading && !explainLoading ? (
        /* Skeleton */
        <div className="space-y-5">
          {[192, 280, 160].map((h, i) => (
            <div
              key={i}
              className="bg-white rounded-xl border border-gray-200 p-6 animate-pulse"
              style={{ height: h }}
            >
              <div className="h-5 bg-gray-100 rounded w-1/4 mb-4" />
              <div className="h-4 bg-gray-100 rounded w-3/4 mb-2" />
              <div className="h-4 bg-gray-100 rounded w-1/2" />
            </div>
          ))}
        </div>
      ) : error ? (
        <div className="bg-red-50 border border-red-200 rounded-xl p-6">
          <p className="text-sm font-semibold text-red-800">
            Could not load contract
          </p>
          <p className="text-sm text-red-600 mt-1">{error}</p>
          <p className="text-xs text-red-400 mt-3">
            Make sure the FastAPI backend is running and contract #{contractId}{" "}
            exists in the loaded datasets.
          </p>
        </div>
      ) : report ? (
        <AuditReport report={report} />
      ) : null}
    </div>
  );
}
