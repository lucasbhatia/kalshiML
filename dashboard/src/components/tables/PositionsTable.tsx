"use client";

import { cn, formatCurrency, formatProbability, pnlColor } from "@/lib/utils";

interface Position {
  ticker: string;
  side: "yes" | "no";
  entry_price: number;
  current_price?: number;
  contracts: number;
  pnl?: number;
  expiration?: string;
}

interface PositionsTableProps {
  positions?: Position[];
}

const placeholderPositions: Position[] = [
  {
    ticker: "KXNBA-LAKERS-WIN",
    side: "no",
    entry_price: 0.45,
    current_price: 0.38,
    contracts: 11,
    pnl: 0.77,
    expiration: "2h 15m",
  },
  {
    ticker: "KXECON-CPI-ABOVE-3",
    side: "yes",
    entry_price: 0.62,
    current_price: 0.68,
    contracts: 8,
    pnl: 0.48,
    expiration: "1d 4h",
  },
  {
    ticker: "KXPOL-SENATE-VOTE",
    side: "yes",
    entry_price: 0.35,
    current_price: 0.31,
    contracts: 15,
    pnl: -0.6,
    expiration: "3d 12h",
  },
  {
    ticker: "KXWEATHER-NYC-TEMP",
    side: "no",
    entry_price: 0.72,
    current_price: 0.75,
    contracts: 6,
    pnl: -0.18,
    expiration: "6h 30m",
  },
];

export default function PositionsTable({
  positions = placeholderPositions,
}: PositionsTableProps) {
  if (positions.length === 0) {
    return (
      <div className="text-center py-8 text-gray-500 text-sm">
        No active positions
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full">
        <thead>
          <tr className="border-b border-surface-border">
            <th className="table-header">Ticker</th>
            <th className="table-header">Side</th>
            <th className="table-header text-right">Entry</th>
            <th className="table-header text-right">Current</th>
            <th className="table-header text-right">Qty</th>
            <th className="table-header text-right">P&L</th>
            <th className="table-header text-right">Expires</th>
          </tr>
        </thead>
        <tbody>
          {positions.map((pos, i) => (
            <tr
              key={`${pos.ticker}-${i}`}
              className="border-b border-surface-border/50 hover:bg-surface-hover transition-colors"
            >
              <td className="table-cell font-semibold text-white">
                {pos.ticker}
              </td>
              <td className="table-cell">
                <span
                  className={cn(
                    "inline-flex items-center px-2 py-0.5 rounded text-xs font-bold uppercase",
                    pos.side === "yes"
                      ? "bg-profit/15 text-profit"
                      : "bg-loss/15 text-loss"
                  )}
                >
                  {pos.side}
                </span>
              </td>
              <td className="table-cell-right">
                {formatProbability(pos.entry_price)}
              </td>
              <td className="table-cell-right">
                {pos.current_price
                  ? formatProbability(pos.current_price)
                  : "---"}
              </td>
              <td className="table-cell-right">{pos.contracts}</td>
              <td
                className={cn(
                  "table-cell-right font-semibold",
                  pnlColor(pos.pnl ?? 0)
                )}
              >
                {pos.pnl !== undefined ? formatCurrency(pos.pnl) : "---"}
              </td>
              <td className="table-cell-right text-gray-400">
                {pos.expiration ?? "---"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
