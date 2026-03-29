"use client";

import { useEffect, useState } from "react";
import EquityCurve from "@/components/charts/EquityCurve";
import CalibrationPlot from "@/components/charts/CalibrationPlot";
import ModelComparison from "@/components/charts/ModelComparison";
import TradesTable from "@/components/tables/TradesTable";
import { BarChart3, Target, Brain, TrendingUp } from "lucide-react";
import { cn, pnlColor } from "@/lib/utils";
import {
  api,
  type LiveSummary,
  type CalibrationBin,
  type ModelPerformanceEntry,
  type BacktestEnhancedResult,
} from "@/lib/api-client";

export default function AnalyticsPage() {
  const [summary, setSummary] = useState<LiveSummary | null>(null);
  const [calibration, setCalibration] = useState<CalibrationBin[]>([]);
  const [modelPerf, setModelPerf] = useState<ModelPerformanceEntry[]>([]);
  const [backtest, setBacktest] = useState<BacktestEnhancedResult | null>(null);
  const [calSource, setCalSource] = useState("ensemble");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      try {
        const [summ, cal, perf, bt] = await Promise.allSettled([
          api.getLiveSummary(),
          api.getCalibration(calSource, 30),
          api.getModelPerformance(30),
          api.getEnhancedBacktest(),
        ]);
        if (summ.status === "fulfilled") setSummary(summ.value);
        if (cal.status === "fulfilled") setCalibration(cal.value.calibration);
        if (perf.status === "fulfilled") setModelPerf(perf.value.performance);
        if (bt.status === "fulfilled" && !("error" in bt.value)) setBacktest(bt.value as BacktestEnhancedResult);
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : "Failed to load data");
      } finally {
        setLoading(false);
      }
    }
    load();
  }, [calSource]);

  // Compute metrics from summary
  const metrics = summary
    ? [
        { label: "Win Rate", value: `${(summary.win_rate * 100).toFixed(1)}%`, good: summary.win_rate > 0.55 },
        { label: "Total P&L", value: `$${summary.total_pnl.toFixed(2)}`, good: summary.total_pnl > 0 },
        { label: "Total Fees", value: `$${summary.total_fees.toFixed(2)}`, good: null },
        { label: "Total Trades", value: `${summary.total_trades}`, good: null },
        { label: "Settled", value: `${summary.settled_trades}`, good: null },
        { label: "Pending", value: `${summary.pending_trades}`, good: null },
        {
          label: "Brier Score",
          value: summary.prediction_stats.brier_score?.toFixed(4) ?? "N/A",
          good: summary.prediction_stats.brier_score ? summary.prediction_stats.brier_score < 0.22 : null,
        },
        {
          label: "Pred. Accuracy",
          value: summary.prediction_stats.accuracy
            ? `${(summary.prediction_stats.accuracy * 100).toFixed(1)}%`
            : "N/A",
          good: summary.prediction_stats.accuracy ? summary.prediction_stats.accuracy > 0.55 : null,
        },
        { label: "Predictions", value: `${summary.prediction_stats.total}`, good: null },
        { label: "Pred. Settled", value: `${summary.prediction_stats.settled}`, good: null },
        { label: "Bankroll", value: `$${summary.bankroll.toFixed(2)}`, good: summary.bankroll > 100 },
      ]
    : [];

  const dailyPnl = summary?.daily_pnl ?? [];
  const categoryPerf = summary?.by_category ?? [];

  return (
    <div className="space-y-6 max-w-[1600px]">
      {/* Header */}
      <div className="flex items-center gap-3">
        <div className="p-2 bg-accent/10 rounded-lg">
          <BarChart3 className="text-accent" size={20} />
        </div>
        <div>
          <h1 className="text-xl font-bold text-white">
            Performance Analytics
          </h1>
          <p className="text-sm text-gray-400">
            {loading ? "Loading..." : error ? error : "Live metrics from prediction tracking"}
          </p>
        </div>
      </div>

      {/* P&L Chart */}
      <div className="card">
        <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
          Cumulative P&L
        </h2>
        <EquityCurve />
      </div>

      {/* Daily P&L Bars */}
      {dailyPnl.length > 0 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Daily P&L
          </h2>
          <div className="flex items-end gap-2 h-32">
            {dailyPnl.slice(0, 14).reverse().map((day) => {
              const maxVal = Math.max(...dailyPnl.map((d) => Math.abs(d.pnl)), 0.01);
              const height = (Math.abs(day.pnl) / maxVal) * 100;
              const isPositive = day.pnl >= 0;
              return (
                <div key={day.date} className="flex-1 flex flex-col items-center gap-1">
                  <span
                    className={cn(
                      "text-xs font-mono font-semibold",
                      pnlColor(day.pnl)
                    )}
                  >
                    {day.pnl > 0 ? "+" : ""}${day.pnl.toFixed(2)}
                  </span>
                  <div className="w-full flex items-end justify-center h-20">
                    <div
                      className={cn(
                        "w-full max-w-[40px] rounded-t",
                        isPositive ? "bg-profit/60" : "bg-loss/60"
                      )}
                      style={{ height: `${Math.max(height, 2)}%` }}
                    />
                  </div>
                  <span className="text-xs text-gray-500">
                    {day.date.slice(5)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Metrics Grid + Category Performance */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Performance Metrics */}
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Key Metrics
          </h2>
          {metrics.length > 0 ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
              {metrics.map((metric) => (
                <div key={metric.label} className="p-3 bg-surface-bg rounded-lg">
                  <p className="text-xs text-gray-500 mb-1">{metric.label}</p>
                  <p
                    className={cn(
                      "text-lg font-bold font-mono",
                      metric.good === true
                        ? "text-profit"
                        : metric.good === false
                        ? "text-loss"
                        : "text-white"
                    )}
                  >
                    {metric.value}
                  </p>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">
              {loading ? "Loading metrics..." : "No trading data yet"}
            </div>
          )}
        </div>

        {/* Category Performance */}
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Performance by Category
          </h2>
          {categoryPerf.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-surface-border">
                    <th className="table-header">Category</th>
                    <th className="table-header text-right">Trades</th>
                    <th className="table-header text-right">Win Rate</th>
                    <th className="table-header text-right">P&L</th>
                  </tr>
                </thead>
                <tbody>
                  {categoryPerf.map((cat) => {
                    const winRate = cat.trades > 0 ? cat.wins / cat.trades : 0;
                    return (
                      <tr key={cat.category} className="border-b border-surface-border/50">
                        <td className="table-cell font-medium text-white">
                          {cat.category || "unknown"}
                        </td>
                        <td className="table-cell-right text-gray-400">{cat.trades}</td>
                        <td className="table-cell-right">
                          <span
                            className={cn(
                              "font-semibold",
                              winRate >= 0.55 ? "text-profit" : "text-gray-400"
                            )}
                          >
                            {(winRate * 100).toFixed(1)}%
                          </span>
                        </td>
                        <td className={cn("table-cell-right font-semibold", pnlColor(cat.pnl))}>
                          {cat.pnl > 0 ? "+" : ""}${cat.pnl.toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">
              {loading ? "Loading..." : "No category data yet"}
            </div>
          )}
        </div>
      </div>

      {/* Model Performance + Calibration */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Model Comparison */}
        <div className="card">
          <div className="flex items-center gap-2 mb-4">
            <Brain size={16} className="text-accent" />
            <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
              Model Performance
            </h2>
          </div>
          <ModelComparison data={modelPerf} />
        </div>

        {/* Calibration Plot */}
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Target size={16} className="text-accent" />
              <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
                Calibration Plot
              </h2>
            </div>
            <select
              value={calSource}
              onChange={(e) => setCalSource(e.target.value)}
              className="text-xs bg-surface-bg border border-surface-border rounded px-2 py-1 text-gray-300"
            >
              <option value="ensemble">Ensemble</option>
              <option value="baseline">Baseline</option>
              <option value="weather">Weather</option>
              <option value="sports">Sports</option>
              <option value="ml">ML</option>
              <option value="ai">AI</option>
            </select>
          </div>
          <CalibrationPlot data={calibration} />
        </div>
      </div>

      {/* Backtest Results */}
      {backtest && backtest.aggregate && (
        <div className="card">
          <div className="flex items-center gap-2 mb-4">
            <TrendingUp size={16} className="text-accent" />
            <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
              Walk-Forward Backtest Results
            </h2>
          </div>

          {/* Aggregate stats */}
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 mb-6">
            {[
              { label: "Total Return", value: `${backtest.aggregate.total_return_pct.toFixed(1)}%`, good: backtest.aggregate.total_return_pct > 0 },
              { label: "Sharpe", value: backtest.aggregate.sharpe_ratio.toFixed(2), good: backtest.aggregate.sharpe_ratio > 1 },
              { label: "Sortino", value: backtest.aggregate.sortino_ratio.toFixed(2), good: backtest.aggregate.sortino_ratio > 1.5 },
              { label: "Max DD", value: `${(backtest.aggregate.max_drawdown_pct * 100).toFixed(1)}%`, good: backtest.aggregate.max_drawdown_pct < 0.1 },
              { label: "Profit Factor", value: backtest.aggregate.profit_factor === Infinity ? "Inf" : backtest.aggregate.profit_factor.toFixed(2), good: backtest.aggregate.profit_factor > 1.5 },
              { label: "Brier", value: backtest.aggregate.brier_score.toFixed(4), good: backtest.aggregate.brier_score < 0.22 },
            ].map((m) => (
              <div key={m.label} className="p-3 bg-surface-bg rounded-lg">
                <p className="text-xs text-gray-500 mb-1">{m.label}</p>
                <p className={cn("text-lg font-bold font-mono", m.good ? "text-profit" : m.good === false ? "text-loss" : "text-white")}>
                  {m.value}
                </p>
              </div>
            ))}
          </div>

          {/* Per-window table */}
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-surface-border">
                  <th className="table-header">Window</th>
                  <th className="table-header text-right">Trades</th>
                  <th className="table-header text-right">Win%</th>
                  <th className="table-header text-right">P&L</th>
                  <th className="table-header text-right">Sharpe</th>
                  <th className="table-header text-right">Max DD</th>
                  <th className="table-header text-right">Brier</th>
                </tr>
              </thead>
              <tbody>
                {backtest.windows.map((w, i) => (
                  <tr key={i} className="border-b border-surface-border/50">
                    <td className="table-cell text-gray-300 font-mono text-xs">{w.test_start?.slice(0, 10)}</td>
                    <td className="table-cell-right text-gray-400">{w.total_trades}</td>
                    <td className="table-cell-right">
                      <span className={w.win_rate >= 0.55 ? "text-profit" : "text-gray-400"}>
                        {(w.win_rate * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className={cn("table-cell-right font-mono", pnlColor(w.net_pnl))}>
                      ${w.net_pnl.toFixed(2)}
                    </td>
                    <td className="table-cell-right text-gray-400">{w.sharpe_ratio.toFixed(2)}</td>
                    <td className="table-cell-right text-gray-400">{(w.max_drawdown_pct * 100).toFixed(1)}%</td>
                    <td className="table-cell-right text-gray-400">
                      {w.brier_score?.toFixed(4) ?? "N/A"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* By-category breakdown */}
          {Object.keys(backtest.by_category).length > 0 && (
            <div className="mt-6">
              <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">
                Backtest by Category
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-surface-border">
                      <th className="table-header">Category</th>
                      <th className="table-header text-right">Trades</th>
                      <th className="table-header text-right">Win%</th>
                      <th className="table-header text-right">P&L</th>
                      <th className="table-header text-right">Avg Edge</th>
                      <th className="table-header text-right">Brier</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(backtest.by_category)
                      .sort(([, a], [, b]) => b.total_pnl - a.total_pnl)
                      .map(([cat, data]) => (
                        <tr key={cat} className="border-b border-surface-border/50">
                          <td className="table-cell font-medium text-white">{cat}</td>
                          <td className="table-cell-right text-gray-400">{data.total_trades}</td>
                          <td className="table-cell-right">
                            <span className={data.win_rate >= 0.55 ? "text-profit" : "text-gray-400"}>
                              {(data.win_rate * 100).toFixed(1)}%
                            </span>
                          </td>
                          <td className={cn("table-cell-right font-mono", pnlColor(data.total_pnl))}>
                            ${data.total_pnl.toFixed(2)}
                          </td>
                          <td className="table-cell-right text-gray-400">
                            {(data.avg_edge * 100).toFixed(1)}%
                          </td>
                          <td className="table-cell-right text-gray-400">
                            {data.brier_score?.toFixed(4) ?? "N/A"}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* All Trades */}
      <div className="card">
        <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
          Trade History
        </h2>
        <TradesTable />
      </div>
    </div>
  );
}
