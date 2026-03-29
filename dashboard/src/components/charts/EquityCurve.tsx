"use client";

import { useEffect, useRef } from "react";

interface EquityPoint {
  time: string;
  value: number;
}

interface EquityCurveProps {
  data?: EquityPoint[];
}

// Placeholder data for development
const placeholderData: EquityPoint[] = [
  { time: "2026-03-01", value: 95.0 },
  { time: "2026-03-03", value: 96.5 },
  { time: "2026-03-05", value: 94.2 },
  { time: "2026-03-07", value: 97.8 },
  { time: "2026-03-09", value: 99.1 },
  { time: "2026-03-11", value: 98.0 },
  { time: "2026-03-13", value: 100.5 },
  { time: "2026-03-15", value: 101.2 },
  { time: "2026-03-17", value: 99.8 },
  { time: "2026-03-19", value: 103.4 },
  { time: "2026-03-21", value: 102.1 },
  { time: "2026-03-23", value: 105.7 },
  { time: "2026-03-25", value: 104.3 },
  { time: "2026-03-27", value: 107.2 },
  { time: "2026-03-29", value: 108.5 },
];

function EquityCurveInner({ data = placeholderData }: EquityCurveProps) {
  const chartContainerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<ReturnType<typeof import("lightweight-charts").createChart> | null>(null);

  useEffect(() => {
    if (!chartContainerRef.current) return;

    let isMounted = true;

    import("lightweight-charts").then(({ createChart, ColorType }) => {
      if (!isMounted || !chartContainerRef.current) return;

      // Clear previous chart
      if (chartRef.current) {
        chartRef.current.remove();
      }

      const chart = createChart(chartContainerRef.current, {
        layout: {
          background: { type: ColorType.Solid, color: "transparent" },
          textColor: "#6b7280",
          fontFamily: "JetBrains Mono, monospace",
          fontSize: 11,
        },
        grid: {
          vertLines: { color: "#16213e" },
          horzLines: { color: "#16213e" },
        },
        width: chartContainerRef.current.clientWidth,
        height: 300,
        rightPriceScale: {
          borderColor: "#16213e",
          scaleMargins: { top: 0.1, bottom: 0.1 },
        },
        timeScale: {
          borderColor: "#16213e",
          timeVisible: false,
        },
        crosshair: {
          vertLine: { color: "#3b82f6", width: 1, style: 2 },
          horzLine: { color: "#3b82f6", width: 1, style: 2 },
        },
      });

      chartRef.current = chart;

      const areaSeries = chart.addAreaSeries({
        lineColor: "#3b82f6",
        topColor: "rgba(59, 130, 246, 0.3)",
        bottomColor: "rgba(59, 130, 246, 0.02)",
        lineWidth: 2,
        priceFormat: { type: "price", precision: 2, minMove: 0.01 },
      });

      areaSeries.setData(data);
      chart.timeScale().fitContent();

      const handleResize = () => {
        if (chartContainerRef.current && chartRef.current) {
          chartRef.current.applyOptions({
            width: chartContainerRef.current.clientWidth,
          });
        }
      };

      window.addEventListener("resize", handleResize);

      return () => {
        window.removeEventListener("resize", handleResize);
      };
    });

    return () => {
      isMounted = false;
      if (chartRef.current) {
        chartRef.current.remove();
        chartRef.current = null;
      }
    };
  }, [data]);

  return <div ref={chartContainerRef} className="w-full" />;
}

// Dynamic import wrapper to prevent SSR
import dynamic from "next/dynamic";

const EquityCurve = dynamic(() => Promise.resolve(EquityCurveInner), {
  ssr: false,
  loading: () => (
    <div className="w-full h-[300px] flex items-center justify-center text-gray-500 text-sm">
      Loading chart...
    </div>
  ),
});

export default EquityCurve;
