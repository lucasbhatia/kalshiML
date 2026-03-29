"use client";

import MarketScanner from "@/components/tables/MarketScanner";
import { Search } from "lucide-react";

export default function ScannerPage() {
  return (
    <div className="space-y-6 max-w-[1600px]">
      {/* Header */}
      <div className="flex items-center gap-3">
        <div className="p-2 bg-accent/10 rounded-lg">
          <Search className="text-accent" size={20} />
        </div>
        <div>
          <h1 className="text-xl font-bold text-white">Market Scanner</h1>
          <p className="text-sm text-gray-400">
            Find markets with model edge. Filter by category and minimum edge threshold.
          </p>
        </div>
      </div>

      {/* Scanner Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-4">
        <div className="card">
          <p className="text-xs text-gray-400 uppercase tracking-wider mb-1">
            Total Markets
          </p>
          <p className="text-2xl font-bold font-mono text-white">247</p>
        </div>
        <div className="card">
          <p className="text-xs text-gray-400 uppercase tracking-wider mb-1">
            With Model Edge
          </p>
          <p className="text-2xl font-bold font-mono text-profit">38</p>
        </div>
        <div className="card">
          <p className="text-xs text-gray-400 uppercase tracking-wider mb-1">
            Avg Edge
          </p>
          <p className="text-2xl font-bold font-mono text-accent">+8.4%</p>
        </div>
        <div className="card">
          <p className="text-xs text-gray-400 uppercase tracking-wider mb-1">
            Last Scan
          </p>
          <p className="text-2xl font-bold font-mono text-gray-300">2m ago</p>
        </div>
      </div>

      {/* Scanner Table */}
      <div className="card">
        <MarketScanner />
      </div>
    </div>
  );
}
