"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Shield, BarChart3, Upload, Activity, Info } from "lucide-react";

const NAV = [
  { href: "/",       label: "Dashboard",   icon: BarChart3 },
  { href: "/upload", label: "Batch Upload", icon: Upload   },
  { href: "/about",  label: "About",        icon: Info     },
];

export function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="w-56 bg-slate-900 flex-shrink-0 flex flex-col fixed inset-y-0 left-0 z-40">
      {/* ── Logo ── */}
      <div className="flex items-center gap-2.5 px-5 py-5 border-b border-slate-700/60">
        <div className="w-7 h-7 bg-red-600 rounded-lg flex items-center justify-center flex-shrink-0">
          <Shield className="w-4 h-4 text-white" />
        </div>
        <div className="leading-tight">
          <p className="text-white font-semibold text-sm">Procurement</p>
          <p className="text-slate-400 text-xs">Watchdog</p>
        </div>
      </div>

      {/* ── Nav ── */}
      <nav className="flex-1 px-2 py-4 space-y-0.5">
        <p className="text-slate-500 text-xs font-semibold uppercase tracking-widest px-3 mb-2">
          Navigation
        </p>
        {NAV.map(({ href, label, icon: Icon }) => {
          const active =
            href === "/" ? pathname === "/" : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              className={[
                "flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition-colors",
                active
                  ? "bg-slate-700 text-white font-medium"
                  : "text-slate-400 hover:text-slate-200 hover:bg-slate-800",
              ].join(" ")}
            >
              <Icon className="w-4 h-4 flex-shrink-0" />
              {label}
            </Link>
          );
        })}
      </nav>

      {/* ── Model info ── */}
      <div className="px-4 py-4 border-t border-slate-700/60 space-y-2">
        <div className="flex items-center gap-1.5">
          <Activity className="w-3 h-3 text-emerald-400" />
          <span className="text-xs text-emerald-400 font-medium">Online</span>
        </div>
        <div className="space-y-0.5">
          <p className="text-xs text-slate-500">Phase 3 · XGBoost</p>
          <p className="text-xs text-slate-600 font-mono">ROC-AUC 0.8775</p>
        </div>
        <div className="bg-slate-800 rounded px-2 py-1">
          <p className="text-xs text-slate-400">Belgian OCDS + GPPD</p>
          <p className="text-xs text-slate-600">301,949 contracts</p>
        </div>
      </div>
    </aside>
  );
}
