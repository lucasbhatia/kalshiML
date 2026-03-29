"use client";

import { useState, useMemo } from "react";
import { cn, formatProbability, formatPercent } from "@/lib/utils";

interface MarketSnapshot {
  ticker: string;
  title: string;
  category: string;
  yes_bid: number;
  volume: number;
  model_prob?: number;
  edge?: number;
}

interface MarketScannerProps {
  markets?: MarketSnapshot[];
}

const placeholderMarkets: MarketSnapshot[] = [
  {
    ticker: "KXNBA-LAKERS-WIN",
    title: "Will the Lakers win tonight?",
    category: "Sports",
    yes_bid: 0.42,
    volume: 15230,
    model_prob: 0.58,
    edge: 0.16,
  },
  {
    ticker: "KXECON-CPI-ABOVE-3",
    title: "CPI above 3.0% for March?",
    category: "Economics",
    yes_bid: 0.35,
    volume: 82100,
    model_prob: 0.28,
    edge: -0.07,
  },
  {
    ticker: "KXPOL-SENATE-CONFIRM",
    title: "Senate confirms nominee by Friday?",
    category: "Politics",
    yes_bid: 0.68,
    volume: 45600,
    model_prob: 0.75,
    edge: 0.07,
  },
  {
    ticker: "KXWEATHER-NYC-SNOW",
    title: "NYC snowfall above 6 inches?",
    category: "Weather",
    yes_bid: 0.22,
    volume: 12340,
    model_prob: 0.35,
    edge: 0.13,
  },
  {
    ticker: "KXCRYPTO-BTC-80K",
    title: "Bitcoin above $80K by month end?",
    category: "Crypto",
    yes_bid: 0.55,
    volume: 156000,
    model_prob: 0.48,
    edge: -0.07,
  },
  {
    ticker: "KXNBA-CELTICS-SPREAD",
    title: "Celtics win by 10+ points?",
    category: "Sports",
    yes_bid: 0.31,
    volume: 9870,
    model_prob: 0.44,
    edge: 0.13,
  },
  {
    ticker: "KXECON-FED-RATE-CUT",
    title: "Fed cuts rates in April?",
    category: "Economics",
    yes_bid: 0.15,
    volume: 203000,
    model_prob: 0.12,
    edge: -0.03,
  },
  {
    ticker: "KXPOL-EXEC-ORDER",
    title: "Executive order on AI this week?",
    category: "Politics",
    yes_bid: 0.08,
    volume: 34500,
    model_prob: 0.18,
    edge: 0.1,
  },
];

const categories = [
  "All",
  "Sports",
  "Economics",
  "Politics",
  "Weather",
  "Crypto",
];

export default function MarketScanner({
  markets = placeholderMarkets,
}: MarketScannerProps) {
  const [category, setCategory] = useState("All");
  const [minEdge, setMinEdge] = useState(0);
  const [sortBy, setSortBy] = useState<"edge" | "volume">("edge");

  const filtered = useMemo(() => {
    let result = markets;
    if (category !== "All") {
      result = result.filter((m) => m.category === category);
    }
    if (minEdge > 0) {
      result = result.filter(
        (m) => m.edge !== undefined && Math.abs(m.edge) >= minEdge / 100
      );
    }
    result = [...result].sort((a, b) => {
      if (sortBy === "edge") {
        return Math.abs(b.edge ?? 0) - Math.abs(a.edge ?? 0);
      }
      return b.volume - a.volume;
    });
    return result;
  }, [markets, category, minEdge, sortBy]);

  return (
    <div className="space-y-4">
      {/* Filters */}
      <div className="flex flex-wrap items-center gap-4">
        <div className="flex items-center gap-2">
          <label className="text-xs text-gray-400 uppercase tracking-wider">
            Category
          </label>
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="bg-surface-card border border-surface-border rounded-lg px-3 py-1.5 text-sm text-white focus:outline-none focus:border-accent"
          >
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs text-gray-400 uppercase tracking-wider">
            Min Edge
          </label>
          <input
            type="range"
            min={0}
            max={30}
            value={minEdge}
            onChange={(e) => setMinEdge(Number(e.target.value))}
            className="w-24 accent-accent"
          />
          <span className="text-xs text-gray-400 font-mono w-8">
            {minEdge}%
          </span>
        </div>

        <div className="flex items-center gap-2">
          <label className="text-xs text-gray-400 uppercase tracking-wider">
            Sort
          </label>
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as "edge" | "volume")}
            className="bg-surface-card border border-surface-border rounded-lg px-3 py-1.5 text-sm text-white focus:outline-none focus:border-accent"
          >
            <option value="edge">Edge</option>
            <option value="volume">Volume</option>
          </select>
        </div>

        <span className="text-xs text-gray-500 ml-auto">
          {filtered.length} markets
        </span>
      </div>

      {/* Table */}
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead>
            <tr className="border-b border-surface-border">
              <th className="table-header">Ticker</th>
              <th className="table-header">Title</th>
              <th className="table-header">Category</th>
              <th className="table-header text-right">Yes Bid</th>
              <th className="table-header text-right">Volume</th>
              <th className="table-header text-right">Model Prob</th>
              <th className="table-header text-right">Edge</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((market, i) => {
              const edgeVal = market.edge ?? 0;
              return (
                <tr
                  key={`${market.ticker}-${i}`}
                  className="border-b border-surface-border/50 hover:bg-surface-hover transition-colors"
                >
                  <td className="table-cell font-semibold text-accent">
                    {market.ticker}
                  </td>
                  <td className="table-cell text-gray-300 max-w-[300px] truncate">
                    {market.title}
                  </td>
                  <td className="table-cell">
                    <span className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium bg-surface-hover text-gray-300">
                      {market.category}
                    </span>
                  </td>
                  <td className="table-cell-right">
                    {formatProbability(market.yes_bid)}
                  </td>
                  <td className="table-cell-right text-gray-400">
                    {market.volume.toLocaleString()}
                  </td>
                  <td className="table-cell-right">
                    {market.model_prob
                      ? formatProbability(market.model_prob)
                      : "---"}
                  </td>
                  <td
                    className={cn(
                      "table-cell-right font-bold",
                      edgeVal > 0.05
                        ? "text-profit"
                        : edgeVal < -0.05
                        ? "text-loss"
                        : "text-gray-400"
                    )}
                  >
                    {market.edge !== undefined
                      ? formatPercent(market.edge)
                      : "---"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
