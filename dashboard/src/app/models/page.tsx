"use client";

import { useEffect, useState } from "react";
import CalibrationPlot from "@/components/charts/CalibrationPlot";
import ModelComparison from "@/components/charts/ModelComparison";
import { Brain, Target, Activity, Clock } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  api,
  type PredictionStats,
  type CalibrationBin,
  type ModelPerformanceEntry,
  type Prediction,
} from "@/lib/api-client";

export default function ModelsPage() {
  const [stats, setStats] = useState<PredictionStats | null>(null);
  const [modelPerf, setModelPerf] = useState<ModelPerformanceEntry[]>([]);
  const [calibration, setCalibration] = useState<CalibrationBin[]>([]);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [calSource, setCalSource] = useState("ensemble");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function load() {
      try {
        const [s, p, c, preds] = await Promise.allSettled([
          api.getPredictionStats(),
          api.getModelPerformance(30),
          api.getCalibration(calSource, 30),
          api.getRecentPredictions(25),
        ]);
        if (s.status === "fulfilled") setStats(s.value);
        if (p.status === "fulfilled") setModelPerf(p.value.performance);
        if (c.status === "fulfilled") setCalibration(c.value.calibration);
        if (preds.status === "fulfilled") setPredictions(preds.value.predictions);
      } catch {
        // Silently handle
      } finally {
        setLoading(false);
      }
    }
    load();
  }, [calSource]);

  return (
    <div className="space-y-6 max-w-[1600px]">
      {/* Header */}
      <div className="flex items-center gap-3">
        <div className="p-2 bg-accent/10 rounded-lg">
          <Brain className="text-accent" size={20} />
        </div>
        <div>
          <h1 className="text-xl font-bold text-white">Model Performance</h1>
          <p className="text-sm text-gray-400">
            Prediction accuracy tracking and calibration analysis
          </p>
        </div>
      </div>

      {/* Stats cards */}
      {stats && (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
          {[
            { label: "Total Predictions", value: stats.total_predictions, icon: Activity },
            { label: "Settled", value: stats.settled, icon: Target },
            { label: "Pending", value: stats.pending, icon: Clock },
            { label: "Traded", value: stats.traded, icon: Brain },
            {
              label: "Brier Score",
              value: stats.overall_brier?.toFixed(4) ?? "N/A",
              good: stats.overall_brier ? stats.overall_brier < 0.22 : null,
            },
            {
              label: "7d Accuracy",
              value: stats.recent_7d.accuracy
                ? `${(stats.recent_7d.accuracy * 100).toFixed(1)}%`
                : "N/A",
              good: stats.recent_7d.accuracy ? stats.recent_7d.accuracy > 0.55 : null,
            },
          ].map((card) => (
            <div key={card.label} className="card">
              <p className="text-xs text-gray-500 mb-1">{card.label}</p>
              <p
                className={cn(
                  "text-2xl font-bold font-mono",
                  "good" in card && card.good === true
                    ? "text-profit"
                    : "good" in card && card.good === false
                    ? "text-loss"
                    : "text-white"
                )}
              >
                {card.value}
              </p>
            </div>
          ))}
        </div>
      )}

      {/* Model Comparison + Calibration */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Signal Source Comparison
          </h2>
          <ModelComparison data={modelPerf} />
        </div>

        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
              Calibration
            </h2>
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

      {/* Per-category model breakdown */}
      {modelPerf.length > 0 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Performance by Signal + Category
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-surface-border">
                  <th className="table-header">Signal</th>
                  <th className="table-header">Category</th>
                  <th className="table-header text-right">Settled</th>
                  <th className="table-header text-right">Brier</th>
                  <th className="table-header text-right">Log Loss</th>
                  <th className="table-header text-right">Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {modelPerf
                  .filter((p) => p.total_settled > 0)
                  .sort((a, b) => a.avg_brier - b.avg_brier)
                  .map((p, i) => (
                    <tr key={i} className="border-b border-surface-border/50">
                      <td className="table-cell font-medium text-white capitalize">
                        {p.signal_source}
                      </td>
                      <td className="table-cell text-gray-400">{p.category}</td>
                      <td className="table-cell-right text-gray-400">{p.total_settled}</td>
                      <td className={cn(
                        "table-cell-right font-mono",
                        p.avg_brier < 0.15 ? "text-profit" :
                        p.avg_brier < 0.22 ? "text-yellow-400" : "text-gray-400"
                      )}>
                        {p.avg_brier.toFixed(4)}
                      </td>
                      <td className="table-cell-right text-gray-400 font-mono">
                        {p.avg_log_loss.toFixed(4)}
                      </td>
                      <td className={cn(
                        "table-cell-right font-mono",
                        p.avg_accuracy >= 0.6 ? "text-profit" : "text-gray-400"
                      )}>
                        {(p.avg_accuracy * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Recent Predictions */}
      <div className="card">
        <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
          Recent Predictions
        </h2>
        {predictions.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-surface-border">
                  <th className="table-header">Ticker</th>
                  <th className="table-header">Category</th>
                  <th className="table-header text-right">Model P</th>
                  <th className="table-header text-right">Edge</th>
                  <th className="table-header">Confidence</th>
                  <th className="table-header">Traded</th>
                  <th className="table-header">Result</th>
                  <th className="table-header text-right">Brier</th>
                </tr>
              </thead>
              <tbody>
                {predictions.map((p, i) => (
                  <tr key={i} className="border-b border-surface-border/50">
                    <td className="table-cell font-mono text-xs text-gray-300 max-w-[200px] truncate">
                      {p.ticker}
                    </td>
                    <td className="table-cell text-gray-400 text-xs">{p.category}</td>
                    <td className="table-cell-right font-mono">
                      {(p.model_prob * 100).toFixed(1)}%
                    </td>
                    <td className={cn("table-cell-right font-mono", p.net_edge > 0.05 ? "text-profit" : "text-gray-400")}>
                      {(p.net_edge * 100).toFixed(1)}%
                    </td>
                    <td className="table-cell">
                      <span className={cn(
                        "text-xs px-1.5 py-0.5 rounded",
                        p.confidence === "high" ? "bg-profit/20 text-profit" :
                        p.confidence === "medium" ? "bg-yellow-500/20 text-yellow-400" :
                        "bg-gray-700 text-gray-400"
                      )}>
                        {p.confidence}
                      </span>
                    </td>
                    <td className="table-cell">
                      {p.trade_placed ? (
                        <span className="text-xs text-accent">Yes</span>
                      ) : (
                        <span className="text-xs text-gray-600">No</span>
                      )}
                    </td>
                    <td className="table-cell">
                      {p.settlement_result ? (
                        <span className={cn(
                          "text-xs font-mono",
                          p.outcome === 1 ? "text-profit" : "text-loss"
                        )}>
                          {p.settlement_result.toUpperCase()}
                        </span>
                      ) : (
                        <span className="text-xs text-gray-600">Pending</span>
                      )}
                    </td>
                    <td className="table-cell-right font-mono text-xs text-gray-400">
                      {p.brier_contribution?.toFixed(4) ?? "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-center text-gray-500 text-sm py-8">
            {loading ? "Loading predictions..." : "No predictions logged yet. Start the trading daemon."}
          </div>
        )}
      </div>
    </div>
  );
}
