"use client";

import { useEffect, useState } from "react";
import KillSwitch from "@/components/trading/KillSwitch";
import RiskGauges from "@/components/risk/RiskGauges";
import { cn, formatCurrency, pnlColor } from "@/lib/utils";
import {
  ShieldAlert,
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Activity,
  Layers,
} from "lucide-react";
import {
  api,
  type DriftReport,
  type HoldoutReport,
  type ExecutionStats,
} from "@/lib/api-client";

export default function RiskPage() {
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [holdout, setHoldout] = useState<HoldoutReport | null>(null);
  const [execStats, setExecStats] = useState<ExecutionStats | null>(null);
  const [clusters, setClusters] = useState<Record<string, { tickers: string[]; exposure: number; positions: number }> | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function load() {
      const [d, h, e, c] = await Promise.allSettled([
        api.getDriftReport(),
        api.getHoldoutReport(),
        api.getExecutionStats(),
        api.getClusterSummary(),
      ]);
      if (d.status === "fulfilled") setDrift(d.value);
      if (h.status === "fulfilled") setHoldout(h.value);
      if (e.status === "fulfilled") setExecStats(e.value);
      if (c.status === "fulfilled") setClusters(c.value);
      setLoading(false);
    }
    load();
  }, []);

  return (
    <div className="space-y-6 max-w-[1600px]">
      {/* Header */}
      <div className="flex items-center gap-3">
        <div className="p-2 bg-accent/10 rounded-lg">
          <ShieldAlert className="text-accent" size={20} />
        </div>
        <div>
          <h1 className="text-xl font-bold text-white">Risk Management</h1>
          <p className="text-sm text-gray-400">
            Exposure, drift detection, hold-out validation, execution quality
          </p>
        </div>
      </div>

      {/* Kill Switch */}
      <KillSwitch />

      {/* Risk Gauges + Hold-out */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Limit Utilization
          </h2>
          <RiskGauges />
        </div>

        {/* Hold-out Validation */}
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Hold-out Validation
          </h2>
          {holdout && holdout.checks ? (
            <div>
              <div className={cn(
                "p-4 rounded-lg mb-4 border",
                holdout.go_live
                  ? "bg-profit/5 border-profit/20"
                  : "bg-loss/5 border-loss/20"
              )}>
                <div className="flex items-center gap-2 mb-2">
                  {holdout.go_live ? (
                    <CheckCircle2 size={18} className="text-profit" />
                  ) : (
                    <XCircle size={18} className="text-loss" />
                  )}
                  <span className={cn("font-bold", holdout.go_live ? "text-profit" : "text-loss")}>
                    {holdout.go_live ? "PASS" : "FAIL"} — {holdout.checks_passed} checks
                  </span>
                </div>
                <p className="text-xs text-gray-400">{holdout.recommendation}</p>
              </div>
              <div className="space-y-2">
                {Object.entries(holdout.checks).map(([name, passed]) => (
                  <div key={name} className="flex items-center justify-between text-sm">
                    <span className="text-gray-400">{name.replace(/_/g, " ")}</span>
                    {passed ? (
                      <CheckCircle2 size={14} className="text-profit" />
                    ) : (
                      <XCircle size={14} className="text-loss" />
                    )}
                  </div>
                ))}
              </div>
              {holdout.brier_score !== undefined && (
                <div className="mt-4 grid grid-cols-3 gap-3">
                  <div className="p-2 bg-surface-bg rounded text-center">
                    <p className="text-xs text-gray-500">Brier</p>
                    <p className="font-mono font-bold text-white">{holdout.brier_score?.toFixed(4)}</p>
                  </div>
                  <div className="p-2 bg-surface-bg rounded text-center">
                    <p className="text-xs text-gray-500">Accuracy</p>
                    <p className="font-mono font-bold text-white">{holdout.accuracy ? `${(holdout.accuracy * 100).toFixed(1)}%` : "N/A"}</p>
                  </div>
                  <div className="p-2 bg-surface-bg rounded text-center">
                    <p className="text-xs text-gray-500">Predictions</p>
                    <p className="font-mono font-bold text-white">{holdout.total_predictions}</p>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">
              {loading ? "Loading..." : "No hold-out report. Run validation to generate."}
            </div>
          )}
        </div>
      </div>

      {/* Drift Detection + Cluster Exposure */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Drift Detection */}
        <div className="card">
          <div className="flex items-center gap-2 mb-4">
            <Activity size={16} className="text-accent" />
            <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
              Feature Drift Detection
            </h2>
          </div>
          {drift && drift.features ? (
            <div>
              <div className={cn(
                "p-3 rounded-lg mb-4 border",
                drift.status === "stable"
                  ? "bg-profit/5 border-profit/20"
                  : "bg-warning/5 border-warning/20"
              )}>
                <span className={cn(
                  "text-sm font-semibold",
                  drift.status === "stable" ? "text-profit" : "text-warning"
                )}>
                  {drift.status === "stable" ? "All Features Stable" : `Drift Detected: ${drift.drifted_features?.join(", ")}`}
                </span>
              </div>
              <div className="space-y-2">
                {Object.entries(drift.features).map(([feature, data]) => (
                  <div key={feature} className="flex items-center justify-between text-sm p-2 bg-surface-bg rounded">
                    <span className="text-gray-300 font-mono text-xs">{feature}</span>
                    <div className="flex items-center gap-3">
                      {data.psi !== undefined && (
                        <span className={cn(
                          "text-xs font-mono",
                          data.psi < 0.10 ? "text-profit" : data.psi < 0.25 ? "text-warning" : "text-loss"
                        )}>
                          PSI: {data.psi.toFixed(3)}
                        </span>
                      )}
                      <span className={cn(
                        "text-xs",
                        data.status === "stable" ? "text-profit" : data.status === "drift_detected" ? "text-loss" : "text-gray-500"
                      )}>
                        {data.status === "stable" ? "OK" : data.status === "drift_detected" ? "DRIFT" : "N/A"}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">
              {loading ? "Loading..." : "No drift data yet"}
            </div>
          )}
        </div>

        {/* Cluster Exposure */}
        <div className="card">
          <div className="flex items-center gap-2 mb-4">
            <Layers size={16} className="text-accent" />
            <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
              Correlated Position Clusters
            </h2>
          </div>
          {clusters && Object.keys(clusters).length > 0 ? (
            <div className="space-y-3">
              {Object.entries(clusters)
                .sort(([, a], [, b]) => b.exposure - a.exposure)
                .map(([cluster, data]) => (
                  <div key={cluster} className="p-3 bg-surface-bg rounded-lg">
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-sm font-mono text-gray-300">{cluster}</span>
                      <div className="flex items-center gap-3 text-xs">
                        <span className="text-gray-400">{data.positions} pos</span>
                        <span className={cn(
                          "font-mono font-semibold",
                          data.exposure > 15 ? "text-warning" : "text-white"
                        )}>
                          ${data.exposure.toFixed(2)}
                        </span>
                      </div>
                    </div>
                    <div className="text-xs text-gray-500 truncate">
                      {data.tickers.join(", ")}
                    </div>
                  </div>
                ))}
            </div>
          ) : (
            <div className="text-center text-gray-500 text-sm py-8">
              {loading ? "Loading..." : "No open positions"}
            </div>
          )}
        </div>
      </div>

      {/* Execution Quality */}
      {execStats && execStats.total_orders > 0 && (
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Execution Quality
          </h2>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-4">
            <div className="p-3 bg-surface-bg rounded-lg">
              <p className="text-xs text-gray-500">Total Orders</p>
              <p className="text-lg font-bold font-mono text-white">{execStats.total_orders}</p>
            </div>
            <div className="p-3 bg-surface-bg rounded-lg">
              <p className="text-xs text-gray-500">Fill Rate</p>
              <p className={cn("text-lg font-bold font-mono", execStats.overall_fill_rate > 0.7 ? "text-profit" : "text-warning")}>
                {(execStats.overall_fill_rate * 100).toFixed(1)}%
              </p>
            </div>
          </div>
          {Object.keys(execStats.by_strategy).length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-surface-border">
                    <th className="table-header">Strategy</th>
                    <th className="table-header text-right">Orders</th>
                    <th className="table-header text-right">Fill Rate</th>
                    <th className="table-header text-right">Avg Slippage</th>
                    <th className="table-header text-right">Avg Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(execStats.by_strategy).map(([strategy, data]) => (
                    <tr key={strategy} className="border-b border-surface-border/50">
                      <td className="table-cell font-medium text-white capitalize">{strategy}</td>
                      <td className="table-cell-right text-gray-400">{data.total}</td>
                      <td className="table-cell-right">
                        <span className={data.fill_rate > 0.7 ? "text-profit" : "text-warning"}>
                          {(data.fill_rate * 100).toFixed(1)}%
                        </span>
                      </td>
                      <td className="table-cell-right text-gray-400 font-mono">
                        {data.avg_slippage != null ? `$${data.avg_slippage.toFixed(4)}` : "N/A"}
                      </td>
                      <td className="table-cell-right text-gray-400 font-mono">
                        {data.avg_fill_latency_ms != null ? `${data.avg_fill_latency_ms.toFixed(0)}ms` : "N/A"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
