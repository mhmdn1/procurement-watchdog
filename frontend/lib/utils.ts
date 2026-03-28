import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatCurrency(value: number | null | undefined): string {
  if (value == null) return "—";
  if (value >= 1_000_000)
    return `€${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 1_000)
    return `€${(value / 1_000).toFixed(0)}K`;
  return `€${value.toLocaleString()}`;
}

export function riskColor(level: string): string {
  switch (level) {
    case "HIGH":
      return "text-red-700 bg-red-50 border-red-200";
    case "MEDIUM":
      return "text-amber-700 bg-amber-50 border-amber-200";
    default:
      return "text-emerald-700 bg-emerald-50 border-emerald-200";
  }
}
