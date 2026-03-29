"use client";

import { cn, pnlColor } from "@/lib/utils";

interface ModelEntry {
  signal_source: string;
  category: string;
  total_settled: number;
  avg_brier: number;
  avg_log_loss: number;
  avg_accuracy: number;
}

interface ModelComparisonProps {
  data: ModelEntry[];
}

function brierColor(brier: number): string {
  if (brier < 0.15) return "text-profit";
  if (brier < 0.22) return "text-yellow-400";
  if (brier < 0.25) return "text-orange-400";
  return "text-loss";
}

function brierBar(brier: number): number {
  // 0.0 = perfect (full bar), 0.25 = baseline (empty bar)
  return Math.max(0, (1 - brier / 0.30) * 100);
}

export default function ModelComparison({ data }: ModelComparisonProps) {
  if (!data || data.length === 0) {
    return (
      <div className="text-center text-gray-500 text-sm py-8">
        No model performance data yet. Predictions need to settle first.
      </div>
    );
  }

  // Filter to category='all' entries and sort by Brier score
  const topLevel = data
    .filter((d) => d.category === "all")
    .sort((a, b) => a.avg_brier - b.avg_brier);

  return (
    <div className="space-y-3">
      {topLevel.map((entry) => (
        <div key={entry.signal_source} className="p-3 bg-surface-bg rounded-lg">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-white capitalize">
                {entry.signal_source}
              </span>
              <span className="text-xs text-gray-500">
                n={entry.total_settled}
              </span>
            </div>
            <div className="flex items-center gap-4 text-xs font-mono">
              <span className={brierColor(entry.avg_brier)}>
                Brier: {entry.avg_brier.toFixed(4)}
              </span>
              <span className={cn(
                entry.avg_accuracy >= 0.55 ? "text-profit" : "text-gray-400"
              )}>
                Acc: {(entry.avg_accuracy * 100).toFixed(1)}%
              </span>
            </div>
          </div>
          {/* Brier score bar */}
          <div className="w-full h-1.5 bg-surface-border rounded-full overflow-hidden">
            <div
              className={cn(
                "h-full rounded-full transition-all",
                entry.avg_brier < 0.15 ? "bg-profit" :
                entry.avg_brier < 0.22 ? "bg-yellow-400" :
                entry.avg_brier < 0.25 ? "bg-orange-400" : "bg-loss"
              )}
              style={{ width: `${brierBar(entry.avg_brier)}%` }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
