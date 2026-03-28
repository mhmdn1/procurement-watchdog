import type { RiskLevel } from "@/lib/types";

const styles: Record<RiskLevel, string> = {
  HIGH: "bg-red-100 text-red-800 border-red-200",
  MEDIUM: "bg-amber-100 text-amber-800 border-amber-200",
  LOW: "bg-emerald-100 text-emerald-800 border-emerald-200",
};

const sizes = {
  sm: "px-2 py-0.5 text-xs",
  md: "px-2.5 py-1 text-sm",
  lg: "px-3 py-1.5 text-sm font-bold",
};

interface Props {
  level: RiskLevel | string;
  size?: "sm" | "md" | "lg";
}

export function RiskBadge({ level, size = "sm" }: Props) {
  const lvl = (level ?? "LOW").toUpperCase() as RiskLevel;
  const style = styles[lvl] ?? styles.LOW;
  return (
    <span
      className={`inline-flex items-center rounded-full border font-semibold tracking-wide ${style} ${sizes[size]}`}
    >
      {lvl}
    </span>
  );
}
