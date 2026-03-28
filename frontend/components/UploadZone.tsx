"use client";

import { useState, useCallback, useRef } from "react";
import {
  Upload,
  FileText,
  X,
  AlertCircle,
  CheckCircle2,
} from "lucide-react";
import type { UploadResponse } from "@/lib/types";

// ── Column validation ──────────────────────────────────────────────────────────

const IDENTITY_COLS = new Set([
  "buyer_name", "supplier_name", "tender_id", "id", "bidder_name",
]);
const VALUE_COLS = new Set([
  "award_value", "tender_finalprice", "value_amount", "award_value_amount",
]);

function validateColumns(csvText: string): string | null {
  const header = csvText.split(/\r?\n/)[0] ?? "";
  const cols = new Set(
    header.split(",").map((c) => c.trim().toLowerCase().replace(/['"]/g, ""))
  );
  if (
    !Array.from(IDENTITY_COLS).some((c) => cols.has(c)) &&
    !Array.from(VALUE_COLS).some((c) => cols.has(c))
  ) {
    return (
      "No recognisable procurement columns found. " +
      "The CSV must contain at least one of: " +
      "buyer_name, supplier_name, tender_id, award_value, tender_finalprice."
    );
  }
  return null;
}

function fmtSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1_048_576) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1_048_576).toFixed(1)} MB`;
}

function countRows(csvText: string): number {
  return Math.max(0, csvText.split(/\r?\n/).filter(Boolean).length - 1);
}

// ── Component ─────────────────────────────────────────────────────────────────

type Status = "idle" | "dragging" | "loading" | "success" | "error";

interface Props {
  onResults: (res: UploadResponse) => void;
}

export function UploadZone({ onResults }: Props) {
  const [status, setStatus]     = useState<Status>("idle");
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileMeta, setFileMeta] = useState<string | null>(null);
  const [error, setError]       = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const tickRef  = useRef<ReturnType<typeof setInterval>>();

  const processFile = useCallback(
    async (file: File) => {
      setFileName(file.name);
      setStatus("loading");
      setError(null);
      setProgress(5);

      // Size check (50 MB)
      if (file.size > 200 * 1_048_576) {
        setStatus("error");
        setError("File exceeds 200 MB limit.");
        return;
      }

      // Read text for client-side validation
      let text: string;
      try {
        text = await file.text();
      } catch {
        setStatus("error");
        setError("Could not read file.");
        return;
      }

      const colErr = validateColumns(text);
      if (colErr) {
        setStatus("error");
        setError(colErr);
        return;
      }

      const rows = countRows(text);
      setFileMeta(`${fmtSize(file.size)} · ${rows.toLocaleString()} row${rows !== 1 ? "s" : ""}`);
      setProgress(15);

      // Animate progress while backend processes
      tickRef.current = setInterval(() => {
        setProgress((p) => Math.min(p + 2, 88));
      }, 500);

      try {
        const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
        const form = new FormData();
        form.append("file", file);

        const res = await fetch(`${apiBase}/upload`, {
          method: "POST",
          body: form,
        });

        clearInterval(tickRef.current);
        setProgress(96);

        if (!res.ok) {
          const err = (await res.json().catch(() => ({}))) as { detail?: string };
          throw new Error(err.detail ?? `Server error ${res.status}`);
        }

        const result = (await res.json()) as UploadResponse;
        setProgress(100);
        setStatus("success");
        onResults(result);
      } catch (err) {
        clearInterval(tickRef.current);
        setStatus("error");
        setError(err instanceof Error ? err.message : "Upload failed");
      }
    },
    [onResults]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setStatus("idle");
      const file = e.dataTransfer.files[0];
      if (!file) return;
      if (!file.name.toLowerCase().endsWith(".csv")) {
        setStatus("error");
        setError("Please upload a .csv file.");
        return;
      }
      processFile(file);
    },
    [processFile]
  );

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) processFile(file);
  };

  const reset = (e: React.MouseEvent) => {
    e.stopPropagation();
    clearInterval(tickRef.current);
    setStatus("idle");
    setFileName(null);
    setFileMeta(null);
    setError(null);
    setProgress(0);
    if (inputRef.current) inputRef.current.value = "";
  };

  // ── Render ──────────────────────────────────────────────────────────────────

  const isActive = status !== "loading";

  return (
    <div className="space-y-3">
      <div
        onDragOver={(e) => { e.preventDefault(); if (isActive) setStatus("dragging"); }}
        onDragLeave={() => { if (status === "dragging") setStatus("idle"); }}
        onDrop={handleDrop}
        onClick={() => isActive && inputRef.current?.click()}
        className={[
          "relative border-2 border-dashed rounded-xl p-12 text-center transition-all duration-200",
          status === "loading"
            ? "cursor-wait border-blue-200 bg-blue-50/60"
            : status === "dragging"
            ? "cursor-copy border-blue-400 bg-blue-50 scale-[1.01]"
            : status === "success"
            ? "cursor-pointer border-emerald-200 bg-emerald-50"
            : status === "error"
            ? "cursor-pointer border-red-200 bg-red-50/40"
            : "cursor-pointer border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50",
        ].join(" ")}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".csv"
          className="hidden"
          onChange={handleChange}
        />

        {/* Loading state */}
        {status === "loading" && (
          <div className="space-y-5">
            <div className="w-14 h-14 mx-auto bg-blue-100 rounded-full flex items-center justify-center">
              <Upload className="w-7 h-7 text-blue-500 animate-bounce" />
            </div>
            <div>
              <p className="text-sm font-semibold text-slate-800">
                Processing{" "}
                <span className="font-mono text-blue-700">{fileName}</span>
              </p>
              {fileMeta && (
                <p className="text-xs text-slate-500 mt-0.5">{fileMeta}</p>
              )}
            </div>
            {/* Progress bar */}
            <div className="w-64 mx-auto space-y-1.5">
              <div className="h-2 bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full rounded-full bg-blue-500 transition-all duration-500 ease-out"
                  style={{ width: `${progress}%` }}
                />
              </div>
              <p className="text-xs text-slate-400 tabular-nums">{progress}%</p>
            </div>
            <p className="text-xs text-slate-400">
              Running IEP1 AI scoring — this may take 15–60 seconds for large files
            </p>
          </div>
        )}

        {/* Success state */}
        {status === "success" && (
          <div className="space-y-2">
            <CheckCircle2 className="w-12 h-12 mx-auto text-emerald-500" />
            <p className="text-sm font-semibold text-slate-800">
              <span className="font-mono">{fileName}</span> processed
            </p>
            {fileMeta && (
              <p className="text-xs text-slate-500">{fileMeta}</p>
            )}
            <button
              onClick={reset}
              className="text-xs text-slate-400 hover:text-slate-600 flex items-center gap-1 mx-auto mt-2 transition-colors"
            >
              <X className="w-3 h-3" />
              Upload another file
            </button>
          </div>
        )}

        {/* Idle / dragging / error state */}
        {(status === "idle" || status === "dragging" || status === "error") && (
          <div className="space-y-3">
            <div
              className={`w-14 h-14 mx-auto rounded-full flex items-center justify-center transition-colors ${
                status === "dragging" ? "bg-blue-100" : "bg-slate-100"
              }`}
            >
              <FileText
                className={`w-7 h-7 transition-colors ${
                  status === "dragging" ? "text-blue-500" : "text-slate-400"
                }`}
              />
            </div>
            <div>
              <p className="text-sm font-semibold text-slate-700">
                {status === "dragging"
                  ? "Drop your CSV file here"
                  : "Drag & drop or click to upload"}
              </p>
              <p className="text-xs text-slate-400 mt-1">
                .csv only · max 200 MB · any size
              </p>
            </div>
            <div className="flex flex-wrap justify-center gap-1.5 text-xs text-slate-400">
              {[
                "buyer_name",
                "supplier_name",
                "award_value",
                "num_bidders",
                "cpv_code",
              ].map((col) => (
                <code
                  key={col}
                  className="bg-slate-100 border border-slate-200 rounded px-1.5 py-0.5 font-mono"
                >
                  {col}
                </code>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Error banner */}
      {error && (
        <div className="flex items-start gap-2.5 bg-red-50 text-red-700 rounded-lg px-4 py-3 text-sm border border-red-100">
          <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
