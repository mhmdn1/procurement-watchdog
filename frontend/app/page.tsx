"use client";

import { useState, useEffect } from "react";
import { getStats } from "@/lib/api";
import { ContractTable } from "@/components/ContractTable";
import type { StatsResponse } from "@/lib/types";
import {
  AlertTriangle,
  Activity,
  TrendingDown,
  Database,
  RefreshCw,
} from "lucide-react";

// ── Stat card ─────────────────────────────────────────────────────────────────

interface StatCardProps {
  label: string;
  value: string | number;
  sub?: string;
  icon: React.ElementType;
  accent: "slate" | "red" | "amber" | "emerald";
  loading?: boolean;
}

const ACCENT = {
  slate:   { icon: "bg-slate-100 text-slate-600",  val: "text-slate-900", border: "border-slate-200" },
  red:     { icon: "bg-red-50 text-red-600",        val: "text-red-700",   border: "border-red-100"   },
  amber:   { icon: "bg-amber-50 text-amber-600",    val: "text-amber-700", border: "border-amber-100" },
  emerald: { icon: "bg-emerald-50 text-emerald-600",val: "text-emerald-700",border:"border-emerald-100"},
};

function StatCard({ label, value, sub, icon: Icon, accent, loading }: StatCardProps) {
  const c = ACCENT[accent];
  return (
    <div className={`bg-white rounded-xl border ${c.border} p-5 flex items-start gap-4`}>
      <div className={`w-10 h-10 rounded-lg flex items-center justify-center flex-shrink-0 ${c.icon}`}>
        <Icon className="w-5 h-5" />
      </div>
      <div className="min-w-0">
        {loading ? (
          <div className="h-7 w-20 bg-slate-100 rounded animate-pulse mb-1" />
        ) : (
          <p className={`text-2xl font-bold tabular-nums ${c.val}`}>
            {typeof value === "number" ? value.toLocaleString() : value}
          </p>
        )}
        <p className="text-xs font-medium text-slate-600 mt-0.5">{label}</p>
        {sub && <p className="text-xs text-slate-400 mt-0.5">{sub}</p>}
      </div>
    </div>
  );
}

// ── Page ──────────────────────────────────────────────────────────────────────

export default function DashboardPage() {
  const [stats, setStats]         = useState<StatsResponse | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [statsError, setStatsError]     = useState<string | null>(null);

  const fetchStats = async () => {
    setStatsLoading(true);
    setStatsError(null);
    try {
      setStats(await getStats());
    } catch (e) {
      setStatsError(e instanceof Error ? e.message : "Failed to load stats");
    } finally {
      setStatsLoading(false);
    }
  };

  useEffect(() => { fetchStats(); }, []);

  const dist   = stats?.dataset_distribution;
  const total  = stats?.dataset_total ?? 0;

  return (
    <div className="space-y-7">
      {/* ── Header ── */}
      <div className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Risk Dashboard</h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Phase 2 flagged contracts · sorted by rules-engine risk score
          </p>
        </div>
        <button
          onClick={fetchStats}
          disabled={statsLoading}
          className="flex items-center gap-1.5 text-xs text-slate-500 bg-white border border-slate-200 px-3 py-1.5 rounded-lg hover:bg-slate-50 disabled:opacity-40 transition-colors"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${statsLoading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {/* ── Stats cards ── */}
      {statsError ? (
        <div className="bg-red-50 border border-red-200 rounded-xl px-4 py-3 text-sm text-red-700">
          <span className="font-medium">Backend unreachable:</span> {statsError}
          <br />
          <span className="text-xs text-red-500">
            Start the server: <code className="font-mono">uvicorn src.phase3.orchestrator:app --port 8000</code>
          </span>
        </div>
      ) : (
        <div className="grid grid-cols-2 xl:grid-cols-4 gap-4">
          <StatCard
            icon={Database}
            accent="slate"
            label="Total Flagged"
            value={statsLoading ? "…" : total}
            sub="Phase 2 rules engine"
            loading={statsLoading}
          />
          <StatCard
            icon={AlertTriangle}
            accent="red"
            label="HIGH Risk"
            value={statsLoading ? "…" : (dist?.HIGH ?? 0)}
            sub={dist ? `${((dist.HIGH / total) * 100).toFixed(1)}% of flagged` : undefined}
            loading={statsLoading}
          />
          <StatCard
            icon={Activity}
            accent="amber"
            label="MEDIUM Risk"
            value={statsLoading ? "…" : (dist?.MEDIUM ?? 0)}
            sub={dist ? `${((dist.MEDIUM / total) * 100).toFixed(1)}% of flagged` : undefined}
            loading={statsLoading}
          />
          <StatCard
            icon={TrendingDown}
            accent="emerald"
            label="LOW Risk"
            value={statsLoading ? "…" : (dist?.LOW ?? 0)}
            sub={dist ? `${((dist.LOW / total) * 100).toFixed(1)}% of flagged` : undefined}
            loading={statsLoading}
          />
        </div>
      )}

      {/* ── Main flagged-contracts table ── */}
      <ContractTable />
    </div>
  );
}
