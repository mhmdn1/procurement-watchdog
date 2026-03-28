// ─── Core domain types ────────────────────────────────────────────────────────

export type RiskLevel = "HIGH" | "MEDIUM" | "LOW";

export interface ShapFactor {
  feature: string;
  value: number | string;
  shap_value: number;
  direction: "increases_risk" | "decreases_risk";
}

export interface KeyFinding {
  finding: string;
  evidence: string;
}

export interface Explanation {
  summary: string;
  key_findings: KeyFinding[];
  recommended_action: string;
  confidence: string;
  data_limitations: string;
}

// ─── FastAPI /analyze response ────────────────────────────────────────────────

export interface AuditReport {
  contract_id: string;
  buyer_name: string | null;
  supplier_name: string | null;
  award_value: number | null;
  cpv_code: string | null;
  risk_score: number;
  risk_level: RiskLevel;
  top_factors: ShapFactor[];
  explanation: Explanation | null;
  anomaly_score: number | null;
  flags_triggered: string[];
  processing_time_ms: number;
  model_version: string;
  data_source: string;
}

// ─── FastAPI /contracts response (Phase 2 flagged contracts) ─────────────────

export interface FlaggedContract {
  contract_id: string;
  buyer_name: string | null;
  supplier_name: string | null;
  award_value: number | null;
  cpv_code: string | null;
  risk_score: number;        // Phase 2 rules-engine score 0–100
  risk_level: RiskLevel;
  flags_triggered: string[];
  source: "OCDS" | "GPPD" | string;
}

export interface FlaggedContractsResponse {
  contracts: FlaggedContract[];
  total: number;
  page: number;
  pages: number;
}

// ─── FastAPI /stats response ──────────────────────────────────────────────────

export interface StatsResponse {
  date: string;
  total_analyzed: number;
  risk_distribution: { HIGH: number; MEDIUM: number; LOW: number };
  top_5_today: {
    contract_id: string;
    risk_score: number;
    risk_level: string;
    buyer_name: string | null;
  }[];
  // Phase 2 dataset-level counts (always populated from loaded CSVs)
  dataset_total: number;
  dataset_distribution: { HIGH: number; MEDIUM: number; LOW: number };
}

export interface HealthResponse {
  status: string;
  model_version: string;
  model_loaded: boolean;
  ocds_rows: number;
  gppd_rows: number;
  groq_key_set: boolean;
  last_loaded: string;
}

// ─── POST /upload response ────────────────────────────────────────────────────

export interface UploadResult {
  contract_id: string;
  buyer_name: string | null;
  supplier_name: string | null;
  award_value: number | null;
  cpv_code: string | null;
  ai_score: number;           // 0–1 IEP1 blended score
  ai_level: RiskLevel;
  flags_triggered: string[];
  top_factors: ShapFactor[];
  source: string;
}

export interface UploadResponse {
  contracts: UploadResult[];
  total: number;
  high_count: number;
  medium_count: number;
  low_count: number;
  detected_source: string;
  processing_time_ms: number;
}

// ─── Evaluation CSV row (served by Next.js /api/contracts route) ──────────────

export interface ContractRow {
  id: string;
  buyer_name: string | null;
  supplier_name: string | null;
  award_value: number | null;
  cpv_code: string | null;
  source: string;
  ai_score: number;
  ai_level: RiskLevel;
  rules_score: number;
  rules_level: string;
  category: string;
  y_true: number;
}

export interface ContractsResponse {
  contracts: ContractRow[];
  total: number;
  page: number;
  pages: number;
}
