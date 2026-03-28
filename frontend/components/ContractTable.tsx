"use client";

import { useState, useEffect, useCallback, useRef } from "react";
import Link from "next/link";
import { getFlaggedContracts } from "@/lib/api";
import { RiskBadge } from "./RiskBadge";
import { formatCurrency } from "@/lib/utils";
import type { FlaggedContract, RiskLevel } from "@/lib/types";
import {
  Search,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
  ChevronsUpDown,
} from "lucide-react";

// ── Flag pill ──────────────────────────────────────────────────────────────────

const FLAG_COLORS: Record<string, string> = {
  single_bid:       "bg-red-100 text-red-700 border-red-200",
  repeat_winner:    "bg-orange-100 text-orange-700 border-orange-200",
  abnormal_price:   "bg-yellow-100 text-yellow-700 border-yellow-200",
  price_mismatch:   "bg-purple-100 text-purple-700 border-purple-200",
  missing_docs:     "bg-slate-100 text-slate-600 border-slate-200",
};

function FlagPill({ flag }: { flag: string }) {
  const cls = FLAG_COLORS[flag] ?? "bg-slate-100 text-slate-600 border-slate-200";
  return (
    <span
      className={`inline-flex items-center border rounded px-1.5 py-0.5 text-xs font-medium whitespace-nowrap ${cls}`}
    >
      {flag.replace(/_/g, " ")}
    </span>
  );
}

// ── Score bar ──────────────────────────────────────────────────────────────────

function ScoreBar({ score }: { score: number }) {
  // score is 0–100 (Phase 2 rules engine)
  const pct   = Math.min(100, Math.round(score));
  const color = pct >= 60 ? "bg-red-500" : pct >= 35 ? "bg-amber-400" : "bg-emerald-400";
  return (
    <div className="flex items-center gap-2 min-w-[100px]">
      <div className="flex-1 h-1.5 rounded-full bg-slate-100 overflow-hidden">
        <div className={`h-full rounded-full ${color} transition-all`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs tabular-nums font-mono text-slate-600 w-8 text-right">
        {pct}
      </span>
    </div>
  );
}

// ── Source pill ────────────────────────────────────────────────────────────────

function SourcePill({ source }: { source: string }) {
  const isOCDS = source === "OCDS";
  return (
    <span
      className={`text-xs font-medium px-1.5 py-0.5 rounded border ${
        isOCDS
          ? "bg-blue-50 text-blue-700 border-blue-200"
          : "bg-violet-50 text-violet-700 border-violet-200"
      }`}
    >
      {source}
    </span>
  );
}

// ── Sort icon ──────────────────────────────────────────────────────────────────

type SortKey = "risk_score" | "award_value" | "buyer_name" | "supplier_name";
type SortDir = "asc" | "desc";

function SortIcon({ col, sortKey, sortDir }: { col: SortKey; sortKey: SortKey; sortDir: SortDir }) {
  if (col !== sortKey) return <ChevronsUpDown className="w-3 h-3 text-slate-300 ml-1" />;
  return sortDir === "asc"
    ? <ChevronUp   className="w-3 h-3 text-slate-500 ml-1" />
    : <ChevronDown className="w-3 h-3 text-slate-500 ml-1" />;
}

// ── Level toggle buttons ───────────────────────────────────────────────────────

const LEVELS = ["ALL", "HIGH", "MEDIUM", "LOW"] as const;

const LEVEL_STYLE: Record<string, { active: string; inactive: string }> = {
  ALL:    { active: "bg-slate-800 text-white",      inactive: "text-slate-600 hover:bg-slate-100" },
  HIGH:   { active: "bg-red-600 text-white",        inactive: "text-slate-600 hover:bg-red-50"    },
  MEDIUM: { active: "bg-amber-500 text-white",      inactive: "text-slate-600 hover:bg-amber-50"  },
  LOW:    { active: "bg-emerald-600 text-white",    inactive: "text-slate-600 hover:bg-emerald-50"},
};

// ── Source toggle ──────────────────────────────────────────────────────────────

const SOURCES = [
  { value: "all",  label: "All" },
  { value: "ocds", label: "OCDS" },
  { value: "gppd", label: "GPPD" },
] as const;

const PAGE_SIZE = 50;

// ── Component ─────────────────────────────────────────────────────────────────

export function ContractTable() {
  const [contracts, setContracts]   = useState<FlaggedContract[]>([]);
  const [total, setTotal]           = useState(0);
  const [pages, setPages]           = useState(1);
  const [loading, setLoading]       = useState(true);
  const [error, setError]           = useState<string | null>(null);

  // Filters
  const [level, setLevel]           = useState<string>("ALL");
  const [source, setSource]         = useState<"all" | "ocds" | "gppd">("all");
  const [search, setSearch]         = useState("");
  const [minScore, setMinScore]     = useState(0);
  const [page, setPage]             = useState(1);

  // Client-side sort (applied after fetch)
  const [sortKey, setSortKey]       = useState<SortKey>("risk_score");
  const [sortDir, setSortDir]       = useState<SortDir>("desc");

  const searchTimeout = useRef<ReturnType<typeof setTimeout>>();

  const fetch = useCallback(
    async (params: {
      level: string; source: "all" | "ocds" | "gppd";
      search: string; minScore: number; page: number;
    }) => {
      setLoading(true);
      setError(null);
      try {
        const res = await getFlaggedContracts({
          page:       params.page,
          limit:      PAGE_SIZE,
          source:     params.source,
          risk_level: params.level !== "ALL" ? params.level : undefined,
          min_score:  params.minScore,
          search:     params.search,
        });
        setContracts(res.contracts);
        setTotal(res.total);
        setPages(res.pages);
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to load contracts");
      } finally {
        setLoading(false);
      }
    },
    []
  );

  // Initial load
  useEffect(() => {
    fetch({ level, source, search, minScore, page });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Re-fetch on filter / page changes (search debounced)
  const triggerFetch = (overrides: Partial<{
    level: string; source: "all" | "ocds" | "gppd";
    search: string; minScore: number; page: number;
  }>) => {
    const next = { level, source, search, minScore, page: 1, ...overrides };
    setLevel(next.level);
    setSource(next.source);
    setSearch(next.search);
    setMinScore(next.minScore);
    setPage(next.page);
    fetch(next);
  };

  const handleSearch = (val: string) => {
    setSearch(val);
    clearTimeout(searchTimeout.current);
    searchTimeout.current = setTimeout(() => {
      triggerFetch({ search: val });
    }, 350);
  };

  const handleSort = (col: SortKey) => {
    const dir: SortDir = col === sortKey && sortDir === "desc" ? "asc" : "desc";
    setSortKey(col);
    setSortDir(dir);
  };

  // Client-side sort of current page
  const sorted = [...contracts].sort((a, b) => {
    const av = a[sortKey] ?? "";
    const bv = b[sortKey] ?? "";
    const cmp = av < bv ? -1 : av > bv ? 1 : 0;
    return sortDir === "asc" ? cmp : -cmp;
  });

  function ThCell({ col, label, className = "" }: { col: SortKey; label: string; className?: string }) {
    return (
      <th
        className={`px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide cursor-pointer select-none hover:bg-slate-50 whitespace-nowrap ${className}`}
        onClick={() => handleSort(col)}
      >
        <span className="flex items-center">
          {label}
          <SortIcon col={col} sortKey={sortKey} sortDir={sortDir} />
        </span>
      </th>
    );
  }

  return (
    <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">
      {/* ── Filter bar ──────────────────────────────────────────────────────── */}
      <div className="px-4 py-3 border-b border-slate-100 space-y-2.5">
        {/* Row 1: search + level toggle + source toggle */}
        <div className="flex items-center gap-3 flex-wrap">
          {/* Search */}
          <div className="flex items-center gap-2 flex-1 min-w-[220px] bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5">
            <Search className="w-3.5 h-3.5 text-slate-400 flex-shrink-0" />
            <input
              type="text"
              placeholder="Search buyer or supplier…"
              value={search}
              onChange={(e) => handleSearch(e.target.value)}
              className="text-sm bg-transparent border-none outline-none flex-1 text-slate-700 placeholder:text-slate-400"
            />
          </div>

          {/* Risk level */}
          <div className="flex items-center rounded-lg border border-slate-200 overflow-hidden divide-x divide-slate-200 text-xs font-medium">
            {LEVELS.map((l) => {
              const s = LEVEL_STYLE[l];
              return (
                <button
                  key={l}
                  onClick={() => triggerFetch({ level: l })}
                  className={`px-3 py-1.5 transition-colors ${
                    level === l ? s.active : s.inactive
                  }`}
                >
                  {l}
                </button>
              );
            })}
          </div>

          {/* Source */}
          <div className="flex items-center rounded-lg border border-slate-200 overflow-hidden divide-x divide-slate-200 text-xs font-medium">
            {SOURCES.map(({ value: v, label: l }) => (
              <button
                key={v}
                onClick={() => triggerFetch({ source: v })}
                className={`px-3 py-1.5 transition-colors ${
                  source === v
                    ? "bg-slate-800 text-white"
                    : "text-slate-600 hover:bg-slate-50"
                }`}
              >
                {l}
              </button>
            ))}
          </div>

          <span className="text-xs text-slate-400 ml-auto whitespace-nowrap">
            {loading ? "Loading…" : `${total.toLocaleString()} contracts`}
          </span>
        </div>

        {/* Row 2: min score slider */}
        <div className="flex items-center gap-3">
          <SlidersHorizontal className="w-3.5 h-3.5 text-slate-400 flex-shrink-0" />
          <label className="text-xs text-slate-500 whitespace-nowrap">
            Min score
          </label>
          <input
            type="range"
            min={0}
            max={100}
            step={5}
            value={minScore}
            onChange={(e) => setMinScore(Number(e.target.value))}
            onMouseUp={() => triggerFetch({ minScore })}
            onTouchEnd={() => triggerFetch({ minScore })}
            className="flex-1 max-w-[240px] accent-slate-700 h-1"
          />
          <span className="text-xs font-mono text-slate-600 w-8">{minScore}</span>
        </div>
      </div>

      {/* ── Table ───────────────────────────────────────────────────────────── */}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50 border-b border-slate-100">
              <th className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide w-20">
                Risk
              </th>
              <ThCell col="buyer_name"    label="Buyer"    />
              <ThCell col="supplier_name" label="Supplier" />
              <ThCell col="award_value"   label="Value"    className="w-28" />
              <th className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide">
                CPV
              </th>
              <th className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide">
                Flags
              </th>
              <ThCell col="risk_score" label="Score" className="w-36" />
              <th className="px-3 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide w-16">
                Src
              </th>
              <th className="px-3 py-3 w-20" />
            </tr>
          </thead>

          <tbody className="divide-y divide-slate-50">
            {loading ? (
              Array.from({ length: 12 }).map((_, i) => (
                <tr key={i}>
                  {Array.from({ length: 9 }).map((_, j) => (
                    <td key={j} className="px-3 py-3">
                      <div
                        className="h-4 bg-slate-100 rounded animate-pulse"
                        style={{ width: `${50 + ((i * 3 + j * 7) % 40)}%` }}
                      />
                    </td>
                  ))}
                </tr>
              ))
            ) : error ? (
              <tr>
                <td colSpan={9} className="px-4 py-10 text-center">
                  <p className="text-sm text-red-600 font-medium">{error}</p>
                  <p className="text-xs text-slate-400 mt-1">
                    Make sure the FastAPI backend is running on port 8000.
                  </p>
                </td>
              </tr>
            ) : sorted.length === 0 ? (
              <tr>
                <td colSpan={9} className="px-4 py-14 text-center text-slate-400 text-sm">
                  No contracts match your filters.
                </td>
              </tr>
            ) : (
              sorted.map((c) => (
                <tr
                  key={`${c.contract_id}-${c.source}`}
                  className="hover:bg-slate-50/70 transition-colors group"
                >
                  {/* Risk badge */}
                  <td className="px-3 py-2.5">
                    <RiskBadge level={c.risk_level as RiskLevel} />
                  </td>

                  {/* Buyer */}
                  <td
                    className="px-3 py-2.5 max-w-[200px] truncate text-slate-800 text-xs"
                    title={c.buyer_name ?? ""}
                  >
                    {c.buyer_name ?? <span className="text-slate-300">—</span>}
                  </td>

                  {/* Supplier */}
                  <td
                    className="px-3 py-2.5 max-w-[180px] truncate text-slate-600 text-xs"
                    title={c.supplier_name ?? ""}
                  >
                    {c.supplier_name ?? <span className="text-slate-300">—</span>}
                  </td>

                  {/* Value */}
                  <td className="px-3 py-2.5 text-slate-700 text-xs tabular-nums whitespace-nowrap">
                    {formatCurrency(c.award_value)}
                  </td>

                  {/* CPV */}
                  <td className="px-3 py-2.5 text-xs font-mono text-slate-500">
                    {c.cpv_code
                      ? String(c.cpv_code).replace(/\.0$/, "")
                      : <span className="text-slate-300">—</span>}
                  </td>

                  {/* Flags */}
                  <td className="px-3 py-2.5">
                    <div className="flex flex-wrap gap-1 max-w-[240px]">
                      {c.flags_triggered.length === 0 ? (
                        <span className="text-slate-300 text-xs">—</span>
                      ) : (
                        c.flags_triggered.slice(0, 3).map((f) => (
                          <FlagPill key={f} flag={f} />
                        ))
                      )}
                      {c.flags_triggered.length > 3 && (
                        <span className="text-xs text-slate-400">
                          +{c.flags_triggered.length - 3}
                        </span>
                      )}
                    </div>
                  </td>

                  {/* Score bar */}
                  <td className="px-3 py-2.5">
                    <ScoreBar score={c.risk_score} />
                  </td>

                  {/* Source */}
                  <td className="px-3 py-2.5">
                    <SourcePill source={c.source} />
                  </td>

                  {/* Analyze button */}
                  <td className="px-3 py-2.5">
                    <Link
                      href={`/contract/${encodeURIComponent(c.contract_id)}?source=${c.source.toLowerCase()}`}
                      className="inline-flex items-center gap-1 text-xs text-blue-600 hover:text-blue-800 opacity-50 group-hover:opacity-100 transition-opacity font-medium whitespace-nowrap"
                    >
                      Analyze
                      <ExternalLink className="w-3 h-3" />
                    </Link>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* ── Pagination ──────────────────────────────────────────────────────── */}
      {!loading && total > PAGE_SIZE && (
        <div className="flex items-center justify-between px-4 py-3 border-t border-slate-100 bg-slate-50/50">
          <p className="text-xs text-slate-500">
            Page {page} of {pages} &mdash;{" "}
            {((page - 1) * PAGE_SIZE + 1).toLocaleString()}–
            {Math.min(page * PAGE_SIZE, total).toLocaleString()} of{" "}
            {total.toLocaleString()}
          </p>
          <div className="flex items-center gap-1">
            <button
              disabled={page <= 1}
              onClick={() => triggerFetch({ page: page - 1 })}
              className="p-1.5 rounded-lg border border-slate-200 text-slate-500 hover:bg-white disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
            >
              <ChevronLeft className="w-3.5 h-3.5" />
            </button>

            {/* Page numbers (show up to 5 around current) */}
            {Array.from({ length: Math.min(5, pages) }, (_, i) => {
              const start = Math.max(1, Math.min(page - 2, pages - 4));
              const p = start + i;
              return (
                <button
                  key={p}
                  onClick={() => triggerFetch({ page: p })}
                  className={`min-w-[28px] h-7 text-xs rounded-lg border transition-colors ${
                    p === page
                      ? "bg-slate-800 text-white border-slate-800"
                      : "border-slate-200 text-slate-600 hover:bg-white"
                  }`}
                >
                  {p}
                </button>
              );
            })}

            <button
              disabled={page >= pages}
              onClick={() => triggerFetch({ page: page + 1 })}
              className="p-1.5 rounded-lg border border-slate-200 text-slate-500 hover:bg-white disabled:opacity-30 disabled:cursor-not-allowed transition-colors"
            >
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
