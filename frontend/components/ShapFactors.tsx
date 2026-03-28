"use client";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Cell,
  Tooltip,
} from "recharts";
import type { ShapFactor } from "@/lib/types";

interface Props {
  factors: ShapFactor[];
}

function fmtName(n: string) {
  return n.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function fmtVal(v: number | string): string {
  if (typeof v === "number") {
    return Math.abs(v) > 100 ? v.toLocaleString() : v.toFixed(3);
  }
  return String(v);
}

interface ChartPoint {
  name: string;
  value: number;
  raw: string;
  direction: string;
}

function CustomTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: { payload: ChartPoint; value: number }[];
}) {
  if (!active || !payload?.length) return null;
  const d = payload[0];
  return (
    <div className="bg-white border border-gray-200 rounded-lg p-2.5 shadow-md text-xs max-w-[220px]">
      <p className="font-semibold text-gray-800 mb-1">{d.payload.name}</p>
      <p className="text-gray-600">
        SHAP:{" "}
        <span
          className={
            d.value >= 0 ? "text-red-600 font-mono" : "text-emerald-600 font-mono"
          }
        >
          {d.value >= 0 ? "+" : ""}
          {d.value.toFixed(5)}
        </span>
      </p>
      <p className="text-gray-500 mt-0.5">Feature value: {d.payload.raw}</p>
    </div>
  );
}

export function ShapFactors({ factors }: Props) {
  if (!factors?.length) {
    return (
      <p className="text-sm text-gray-400 italic">No SHAP factors available.</p>
    );
  }

  const data: ChartPoint[] = [...factors]
    .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    .slice(0, 10)
    .map((f) => ({
      name: fmtName(f.feature),
      value: f.shap_value,
      raw: fmtVal(f.value),
      direction: f.direction,
    }));

  const barH = 38;
  const chartH = data.length * barH + 48;

  return (
    <div>
      <ResponsiveContainer width="100%" height={chartH}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ left: 4, right: 24, top: 4, bottom: 4 }}
        >
          <CartesianGrid strokeDasharray="3 3" horizontal={false} stroke="#f0f0f0" />
          <XAxis
            type="number"
            tickFormatter={(v: number) => v.toFixed(2)}
            domain={["auto", "auto"]}
            tick={{ fontSize: 11, fill: "#6b7280" }}
            axisLine={false}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey="name"
            width={190}
            tick={{ fontSize: 12, fill: "#374151" }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine x={0} stroke="#d1d5db" strokeWidth={1.5} />
          <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={22}>
            {data.map((entry, i) => (
              <Cell
                key={i}
                fill={entry.direction === "increases_risk" ? "#ef4444" : "#22c55e"}
                opacity={0.85}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="flex items-center gap-4 mt-2 text-xs text-gray-500">
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-3 h-3 rounded-sm bg-red-500 opacity-85" />
          Increases risk
        </span>
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-3 h-3 rounded-sm bg-emerald-500 opacity-85" />
          Decreases risk
        </span>
      </div>
    </div>
  );
}
