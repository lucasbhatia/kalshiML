"use client";

import { cn } from "@/lib/utils";

interface GaugeData {
  label: string;
  current: number;
  limit: number;
  unit?: string;
  invertColor?: boolean; // true = higher is worse (losses, drawdown)
}

interface RiskGaugesProps {
  gauges?: GaugeData[];
}

const placeholderGauges: GaugeData[] = [
  { label: "Daily Loss", current: 2.1, limit: 5.0, unit: "$", invertColor: true },
  { label: "Weekly Loss", current: 4.5, limit: 15.0, unit: "$", invertColor: true },
  { label: "Max Drawdown", current: 3.2, limit: 10.0, unit: "%", invertColor: true },
  { label: "Capital Deployed", current: 35.0, limit: 50.0, unit: "$", invertColor: false },
];

function getBarColor(ratio: number, inverted: boolean): string {
  if (!inverted) {
    return "bg-accent";
  }
  if (ratio < 0.5) return "bg-profit";
  if (ratio < 0.75) return "bg-warning";
  return "bg-loss";
}

function getTextColor(ratio: number, inverted: boolean): string {
  if (!inverted) {
    return "text-accent";
  }
  if (ratio < 0.5) return "text-profit";
  if (ratio < 0.75) return "text-warning";
  return "text-loss";
}

export default function RiskGauges({
  gauges = placeholderGauges,
}: RiskGaugesProps) {
  return (
    <div className="space-y-5">
      {gauges.map((gauge) => {
        const ratio = Math.min(gauge.current / gauge.limit, 1);
        const pct = ratio * 100;
        const barColor = getBarColor(ratio, gauge.invertColor ?? true);
        const textColor = getTextColor(ratio, gauge.invertColor ?? true);

        return (
          <div key={gauge.label} className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-sm text-gray-300 font-medium">
                {gauge.label}
              </span>
              <span className={cn("text-sm font-mono font-semibold", textColor)}>
                {gauge.unit === "$" ? "$" : ""}
                {gauge.current.toFixed(1)}
                {gauge.unit === "%" ? "%" : ""}
                <span className="text-gray-500">
                  {" / "}
                  {gauge.unit === "$" ? "$" : ""}
                  {gauge.limit.toFixed(1)}
                  {gauge.unit === "%" ? "%" : ""}
                </span>
              </span>
            </div>
            <div className="h-2.5 bg-surface-bg rounded-full overflow-hidden">
              <div
                className={cn("h-full rounded-full transition-all duration-500", barColor)}
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="flex justify-end">
              <span className="text-xs text-gray-500 font-mono">
                {pct.toFixed(0)}% utilized
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
