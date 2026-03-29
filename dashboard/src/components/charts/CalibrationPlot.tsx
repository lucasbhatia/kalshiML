"use client";

import { cn } from "@/lib/utils";

interface CalibrationBin {
  bin_center: number;
  predicted_mean: number;
  actual_mean: number;
  count: number;
}

interface CalibrationPlotProps {
  data: CalibrationBin[];
  title?: string;
}

export default function CalibrationPlot({
  data,
  title = "Calibration Plot",
}: CalibrationPlotProps) {
  if (!data || data.length === 0) {
    return (
      <div className="h-64 flex items-center justify-center text-gray-500 text-sm border border-dashed border-surface-border rounded-lg">
        No calibration data available yet
      </div>
    );
  }

  // SVG dimensions
  const w = 400;
  const h = 400;
  const pad = 50;
  const plotW = w - 2 * pad;
  const plotH = h - 2 * pad;

  const toX = (v: number) => pad + v * plotW;
  const toY = (v: number) => pad + (1 - v) * plotH;

  // Perfect calibration line
  const perfectLine = `M ${toX(0)} ${toY(0)} L ${toX(1)} ${toY(1)}`;

  // Actual calibration line
  const sorted = [...data].sort((a, b) => a.predicted_mean - b.predicted_mean);
  const calibLine = sorted
    .map((d, i) => `${i === 0 ? "M" : "L"} ${toX(d.predicted_mean)} ${toY(d.actual_mean)}`)
    .join(" ");

  // Max count for circle sizing
  const maxCount = Math.max(...data.map((d) => d.count), 1);

  return (
    <div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-[500px] mx-auto">
        {/* Background */}
        <rect x={pad} y={pad} width={plotW} height={plotH} fill="#0a0f1e" rx={4} />

        {/* Grid lines */}
        {[0.2, 0.4, 0.6, 0.8].map((v) => (
          <g key={v}>
            <line
              x1={toX(v)} y1={toY(0)} x2={toX(v)} y2={toY(1)}
              stroke="#16213e" strokeWidth={0.5}
            />
            <line
              x1={toX(0)} y1={toY(v)} x2={toX(1)} y2={toY(v)}
              stroke="#16213e" strokeWidth={0.5}
            />
          </g>
        ))}

        {/* Perfect calibration (diagonal) */}
        <path d={perfectLine} stroke="#3b82f6" strokeWidth={1.5} strokeDasharray="6 4" fill="none" opacity={0.5} />

        {/* Actual calibration line */}
        <path d={calibLine} stroke="#10b981" strokeWidth={2} fill="none" />

        {/* Data points */}
        {sorted.map((d, i) => {
          const r = 4 + (d.count / maxCount) * 8;
          return (
            <g key={i}>
              <circle
                cx={toX(d.predicted_mean)}
                cy={toY(d.actual_mean)}
                r={r}
                fill="#10b981"
                fillOpacity={0.6}
                stroke="#10b981"
                strokeWidth={1.5}
              />
              <title>
                Predicted: {(d.predicted_mean * 100).toFixed(1)}% | Actual: {(d.actual_mean * 100).toFixed(1)}% | n={d.count}
              </title>
            </g>
          );
        })}

        {/* Axes labels */}
        {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((v) => (
          <g key={`label-${v}`}>
            <text x={toX(v)} y={h - 10} textAnchor="middle" fill="#6b7280" fontSize={11}>
              {(v * 100).toFixed(0)}%
            </text>
            <text x={10} y={toY(v) + 4} textAnchor="middle" fill="#6b7280" fontSize={11}>
              {(v * 100).toFixed(0)}%
            </text>
          </g>
        ))}

        {/* Axis titles */}
        <text x={w / 2} y={h - 0} textAnchor="middle" fill="#9ca3af" fontSize={12}>
          Predicted Probability
        </text>
        <text
          x={12} y={h / 2}
          textAnchor="middle" fill="#9ca3af" fontSize={12}
          transform={`rotate(-90, 12, ${h / 2})`}
        >
          Actual Frequency
        </text>
      </svg>

      {/* Legend */}
      <div className="flex items-center justify-center gap-6 mt-2 text-xs text-gray-400">
        <div className="flex items-center gap-1.5">
          <div className="w-6 h-0.5 bg-blue-500 opacity-50" style={{ borderTop: "1.5px dashed #3b82f6" }} />
          <span>Perfect</span>
        </div>
        <div className="flex items-center gap-1.5">
          <div className="w-6 h-0.5 bg-emerald-500" />
          <span>Model</span>
        </div>
        <span className="text-gray-600">Circle size = sample count</span>
      </div>
    </div>
  );
}
