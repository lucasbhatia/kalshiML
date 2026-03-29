"use client";

import { cn, formatCurrency, formatProbability, pnlColor } from "@/lib/utils";

interface Trade {
  ticker: string;
  pnl: number;
  settlement_result: "yes" | "no";
  side: "yes" | "no";
  entry_price: number;
  model_prob?: number;
  market_price?: number;
  settled_at?: string;
  contracts?: number;
}

interface TradesTableProps {
  trades?: Trade[];
  limit?: number;
}

const placeholderTrades: Trade[] = [
  {
    ticker: "KXNBA-CELTICS-WIN",
    pnl: 0.98,
    settlement_result: "no",
    side: "no",
    entry_price: 0.55,
    model_prob: 0.42,
    market_price: 0.55,
    settled_at: "2h ago",
    contracts: 10,
  },
  {
    ticker: "KXECON-JOBS-ABOVE-200K",
    pnl: -0.45,
    settlement_result: "yes",
    side: "no",
    entry_price: 0.7,
    model_prob: 0.35,
    market_price: 0.3,
    settled_at: "5h ago",
    contracts: 5,
  },
  {
    ticker: "KXWEATHER-LA-RAIN",
    pnl: 1.2,
    settlement_result: "yes",
    side: "yes",
    entry_price: 0.4,
    model_prob: 0.65,
    market_price: 0.4,
    settled_at: "8h ago",
    contracts: 8,
  },
  {
    ticker: "KXPOL-HOUSE-VOTE-PASS",
    pnl: 0.55,
    settlement_result: "yes",
    side: "yes",
    entry_price: 0.52,
    model_prob: 0.72,
    market_price: 0.52,
    settled_at: "12h ago",
    contracts: 7,
  },
  {
    ticker: "KXCRYPTO-BTC-ABOVE-70K",
    pnl: -0.88,
    settlement_result: "no",
    side: "yes",
    entry_price: 0.62,
    model_prob: 0.58,
    market_price: 0.62,
    settled_at: "1d ago",
    contracts: 12,
  },
];

export default function TradesTable({
  trades = placeholderTrades,
  limit,
}: TradesTableProps) {
  const displayed = limit ? trades.slice(0, limit) : trades;

  if (displayed.length === 0) {
    return (
      <div className="text-center py-8 text-gray-500 text-sm">
        No settled trades
      </div>
    );
  }

  return (
    <div className="overflow-x-auto">
      <table className="w-full">
        <thead>
          <tr className="border-b border-surface-border">
            <th className="table-header">Ticker</th>
            <th className="table-header">Outcome</th>
            <th className="table-header">Side</th>
            <th className="table-header text-right">Entry</th>
            <th className="table-header text-right">Model</th>
            <th className="table-header text-right">P&L</th>
            <th className="table-header text-right">Time</th>
          </tr>
        </thead>
        <tbody>
          {displayed.map((trade, i) => {
            const won = trade.pnl > 0;
            return (
              <tr
                key={`${trade.ticker}-${i}`}
                className="border-b border-surface-border/50 hover:bg-surface-hover transition-colors"
              >
                <td className="table-cell font-semibold text-white">
                  {trade.ticker}
                </td>
                <td className="table-cell">
                  <span className={won ? "badge-win" : "badge-loss"}>
                    {won ? "WIN" : "LOSS"}
                  </span>
                </td>
                <td className="table-cell">
                  <span
                    className={cn(
                      "text-xs font-bold uppercase",
                      trade.side === "yes" ? "text-profit" : "text-loss"
                    )}
                  >
                    {trade.side}
                  </span>
                </td>
                <td className="table-cell-right">
                  {formatProbability(trade.entry_price)}
                </td>
                <td className="table-cell-right text-gray-400">
                  {trade.model_prob
                    ? formatProbability(trade.model_prob)
                    : "---"}
                </td>
                <td
                  className={cn(
                    "table-cell-right font-semibold",
                    pnlColor(trade.pnl)
                  )}
                >
                  {formatCurrency(trade.pnl)}
                </td>
                <td className="table-cell-right text-gray-500 text-xs">
                  {trade.settled_at ?? "---"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
