import type {
  AuditReport,
  FlaggedContractsResponse,
  HealthResponse,
  StatsResponse,
} from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// ─── FastAPI: single contract analysis ───────────────────────────────────────

export async function analyzeContract(
  contractId: string,
  explain = false,
  source: "ocds" | "gppd" | "auto" = "auto"
): Promise<AuditReport> {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ contract_id: contractId, source, include_explanation: explain }),
    cache: "no-store",
  });
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { detail?: string };
    throw new Error(err.detail ?? `API error ${res.status}`);
  }
  return res.json() as Promise<AuditReport>;
}

// ─── FastAPI: batch analysis ──────────────────────────────────────────────────

export async function analyzeBatch(
  contractIds: string[],
  explain = false
): Promise<AuditReport[]> {
  const res = await fetch(`${API_BASE}/analyze/batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ contract_ids: contractIds, include_explanation: explain }),
    cache: "no-store",
  });
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { detail?: string };
    throw new Error(err.detail ?? `API error ${res.status}`);
  }
  return res.json() as Promise<AuditReport[]>;
}

// ─── FastAPI: Phase 2 flagged contracts (dashboard table) ────────────────────

export interface ContractQueryParams {
  page?: number;
  limit?: number;
  source?: "ocds" | "gppd" | "all";
  risk_level?: string;
  min_score?: number;
  search?: string;
}

export async function getFlaggedContracts(
  params: ContractQueryParams = {}
): Promise<FlaggedContractsResponse> {
  const {
    page = 1,
    limit = 50,
    source = "all",
    risk_level,
    min_score = 0,
    search = "",
  } = params;

  const q = new URLSearchParams({
    page: String(page),
    limit: String(limit),
    source,
    min_score: String(min_score),
    search,
  });
  if (risk_level && risk_level !== "ALL") q.set("risk_level", risk_level);

  const res = await fetch(`${API_BASE}/contracts?${q}`, { cache: "no-store" });
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { detail?: string };
    throw new Error(
      err.detail ??
      `Could not load contracts (HTTP ${res.status}). Is the backend running on port 8000?`
    );
  }
  return res.json() as Promise<FlaggedContractsResponse>;
}

// ─── FastAPI: direct explanation (uploaded contracts) ────────────────────────

export interface DirectExplanation {
  summary:            string;
  key_findings:       { finding: string; evidence: string }[];
  recommended_action: string;
  confidence:         string;
  data_limitations:   string;
  error?:             string;
}

export async function explainDirect(
  contract:    Record<string, unknown>,
  iep1Result:  Record<string, unknown>,
): Promise<DirectExplanation> {
  const res = await fetch(`${API_BASE}/explain-direct`, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ contract, iep1_result: iep1Result }),
    cache:   "no-store",
  });
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { detail?: string };
    throw new Error(err.detail ?? `API error ${res.status}`);
  }
  const data = (await res.json()) as { explanation: DirectExplanation };
  return data.explanation;
}

// ─── FastAPI: health + stats ──────────────────────────────────────────────────

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json() as Promise<HealthResponse>;
}

export async function getStats(): Promise<StatsResponse> {
  const res = await fetch(`${API_BASE}/stats`, { cache: "no-store" });
  if (!res.ok) {
    const err = (await res.json().catch(() => ({}))) as { detail?: string };
    throw new Error(
      err.detail ??
      `Backend unreachable (HTTP ${res.status}). Start the server: uvicorn src.phase3.orchestrator:app --port 8000`
    );
  }
  return res.json() as Promise<StatsResponse>;
}
