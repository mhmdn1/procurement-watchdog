import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import { Sidebar } from "@/components/Sidebar";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Procurement Watchdog",
  description: "AI-powered procurement risk detection — Phase 3",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className={`${inter.className} bg-slate-50`}>
        <div className="flex min-h-screen">
          {/* Fixed dark sidebar */}
          <Sidebar />

          {/* Scrollable main area */}
          <div className="flex-1 ml-56 flex flex-col min-h-screen">
            <main className="flex-1 p-8">{children}</main>

            <footer className="border-t border-slate-200 bg-white px-8 py-3 flex items-center justify-between text-xs text-slate-400">
              <span>Procurement Watchdog · Phase 3 AI Engine</span>
              <span>
                60,390 test rows · Precision 49.3% · Recall 45.8%
              </span>
            </footer>
          </div>
        </div>
      </body>
    </html>
  );
}
