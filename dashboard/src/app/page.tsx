"use client";

import MetricCard from "@/components/layout/MetricCard";
import EquityCurve from "@/components/charts/EquityCurve";
import PositionsTable from "@/components/tables/PositionsTable";
import TradesTable from "@/components/tables/TradesTable";
import KillSwitch from "@/components/trading/KillSwitch";
import RiskGauges from "@/components/risk/RiskGauges";
import {
  Wallet,
  TrendingUp,
  Target,
  BarChart3,
  Crosshair,
} from "lucide-react";

export default function OverviewPage() {
  return (
    <div className="space-y-6 max-w-[1600px]">
      {/* Hero Metrics */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <MetricCard
          title="Bankroll"
          value="$108.50"
          change="+$8.50 all-time"
          changeValue={8.5}
          icon={Wallet}
          iconColor="text-accent"
        />
        <MetricCard
          title="P&L (Today)"
          value="+$3.22"
          change="+3.1% daily"
          changeValue={3.22}
          icon={TrendingUp}
          iconColor="text-profit"
        />
        <MetricCard
          title="Win Rate"
          value="62.5%"
          change="30/48 trades"
          changeValue={1}
          icon={Target}
          iconColor="text-warning"
        />
        <MetricCard
          title="Active Positions"
          value="4"
          change="$35.20 deployed"
          changeValue={0}
          icon={BarChart3}
          iconColor="text-accent"
        />
        <MetricCard
          title="Brier Score"
          value="0.189"
          change="Good calibration"
          changeValue={1}
          icon={Crosshair}
          iconColor="text-profit"
        />
      </div>

      {/* Equity Curve */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
            Equity Curve
          </h2>
          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-500">Last 30 days</span>
          </div>
        </div>
        <EquityCurve />
      </div>

      {/* Two column layout: Positions + Risk */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {/* Active Positions */}
        <div className="xl:col-span-2 card">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
              Active Positions
            </h2>
            <span className="text-xs text-gray-500">4 open</span>
          </div>
          <PositionsTable />
        </div>

        {/* Risk Status */}
        <div className="card">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider mb-4">
            Risk Limits
          </h2>
          <RiskGauges />
        </div>
      </div>

      {/* Recent Trades */}
      <div className="card">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-sm font-semibold text-gray-300 uppercase tracking-wider">
            Recent Trades
          </h2>
          <span className="text-xs text-gray-500">Last 5 settled</span>
        </div>
        <TradesTable limit={5} />
      </div>

      {/* Kill Switch */}
      <KillSwitch />
    </div>
  );
}
