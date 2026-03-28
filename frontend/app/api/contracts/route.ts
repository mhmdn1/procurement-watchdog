import { NextRequest, NextResponse } from "next/server";
import fs from "fs";
import path from "path";
import Papa from "papaparse";
import type { ContractRow, ContractsResponse, RiskLevel } from "@/lib/types";

// Default: one directory up from the Next.js project root → output/
const CSV_PATH =
  process.env.EVALUATION_CSV_PATH ??
  path.join(process.cwd(), "..", "output", "phase3_evaluation.csv");

// 60-second in-memory cache to avoid repeated disk reads
let _cache: ContractRow[] | null = null;
let _cacheTime = 0;

function loadContracts(): ContractRow[] {
  const now = Date.now();
  if (_cache !== null && now - _cacheTime < 60_000) return _cache;

  if (!fs.existsSync(CSV_PATH)) {
    console.warn(`[contracts] CSV not found at: ${CSV_PATH}`);
    _cache = [];
    _cacheTime = now;
    return _cache;
  }

  const raw = fs.readFileSync(CSV_PATH, "utf-8");
  const { data } = Papa.parse<Record<string, string>>(raw, {
    header: true,
    skipEmptyLines: true,
  });

  const rows: ContractRow[] = data
    .map((row: Record<string, string>): ContractRow => ({
      id: row["tender_id"] ?? row["id"] ?? "",
      buyer_name: row["buyer_name"] || null,
      supplier_name: row["supplier_name"] || null,
      award_value: row["award_value_amount"]
        ? parseFloat(row["award_value_amount"])
        : null,
      cpv_code: row["cpv_code"] || null,
      source: row["source"] ?? "",
      ai_score: parseFloat(row["ai_score"] ?? "0"),
      ai_level: (row["ai_level"] ?? "LOW") as RiskLevel,
      rules_score: parseFloat(row["rules_score"] ?? "0"),
      rules_level: row["rules_level"] ?? "LOW",
      category: row["category"] ?? "Agreement",
      y_true: parseFloat(row["y_true"] ?? "0"),
    }))
    .filter((c: ContractRow) => c.id !== "")
    .sort((a: ContractRow, b: ContractRow) => b.ai_score - a.ai_score);

  _cache = rows;
  _cacheTime = now;
  return _cache;
}

export async function GET(req: NextRequest) {
  try {
    const { searchParams } = req.nextUrl;
    const page = Math.max(1, parseInt(searchParams.get("page") ?? "1"));
    const limit = Math.min(200, parseInt(searchParams.get("limit") ?? "50"));
    const level = searchParams.get("level");
    const search = (searchParams.get("search") ?? "").toLowerCase().trim();

    let contracts = loadContracts();

    if (level && level !== "ALL") {
      contracts = contracts.filter((c) => c.ai_level === level);
    }

    if (search) {
      contracts = contracts.filter(
        (c) =>
          c.id.toLowerCase().includes(search) ||
          (c.buyer_name ?? "").toLowerCase().includes(search) ||
          (c.supplier_name ?? "").toLowerCase().includes(search)
      );
    }

    const total = contracts.length;
    const pages = Math.max(1, Math.ceil(total / limit));
    const start = (page - 1) * limit;
    const sliced = contracts.slice(start, start + limit);

    return NextResponse.json<ContractsResponse>({
      contracts: sliced,
      total,
      page,
      pages,
    });
  } catch (err) {
    console.error("[contracts] Error:", err);
    return NextResponse.json(
      { error: "Failed to load contracts" },
      { status: 500 }
    );
  }
}
