const API_BASE = "http://localhost:8000";

export interface BalanceResponse {
  bankroll: number;
}

export interface Position {
  ticker: string;
  entry_price: number;
  side: "yes" | "no";
  contracts: number;
  current_price?: number;
  pnl?: number;
  expiration?: string;
}

export interface PositionsResponse {
  positions: Position[];
}

export interface Trade {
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

export interface TradesResponse {
  trades: Trade[];
}

export interface MarketSnapshot {
  ticker: string;
  title: string;
  category: string;
  yes_bid: number;
  yes_ask: number;
  volume: number;
  model_prob?: number;
  edge?: number;
  close_time?: string;
}

export interface MarketsResponse {
  snapshots: MarketSnapshot[];
}

export interface AnalyticsSummary {
  bankroll: number;
  total_pnl: number;
  win_rate: number;
  total_trades: number;
  sharpe_ratio?: number;
  max_drawdown?: number;
  brier_score?: number;
  active_positions?: number;
  daily_pnl?: number;
  weekly_pnl?: number;
}

export interface EquityPoint {
  time: string;
  value: number;
}

export interface EquityCurveResponse {
  points: EquityPoint[];
}

export interface PerformanceResponse {
  daily: { date: string; pnl: number; cumulative: number }[];
  by_category: { category: string; pnl: number; trades: number; win_rate: number }[];
}

export interface KillSwitchResponse {
  active: boolean;
  reason?: string;
  activated_at?: string;
}

export interface HealthResponse {
  status: string;
  uptime?: number;
}

// --- Prediction tracking types ---

export interface PredictionStats {
  total_predictions: number;
  settled: number;
  pending: number;
  traded: number;
  overall_brier: number | null;
  recent_7d: {
    count: number;
    brier: number | null;
    accuracy: number | null;
  };
}

export interface Prediction {
  ticker: string;
  prediction_ts: string;
  model_prob: number;
  best_side: string;
  best_edge: number;
  net_edge: number;
  confidence: string;
  should_trade: number;
  category: string;
  signals_json: string;
  trade_placed: number;
  settlement_result: string | null;
  outcome: number | null;
  brier_contribution: number | null;
  pnl: number | null;
}

export interface CalibrationBin {
  bin_center: number;
  predicted_mean: number;
  actual_mean: number;
  count: number;
}

export interface CalibrationResponse {
  calibration: CalibrationBin[];
  signal_source: string;
  days: number;
}

export interface ModelPerformanceEntry {
  signal_source: string;
  category: string;
  total_settled: number;
  avg_brier: number;
  avg_log_loss: number;
  avg_accuracy: number;
}

export interface PerformanceTimeseriesPoint {
  date: string;
  brier_score: number;
  accuracy: number;
  log_loss: number;
  num_settled: number;
}

export interface LiveSummary {
  bankroll: number;
  total_pnl: number;
  total_fees: number;
  total_trades: number;
  settled_trades: number;
  pending_trades: number;
  win_rate: number;
  prediction_stats: {
    total: number;
    settled: number;
    brier_score: number | null;
    accuracy: number | null;
  };
  daily_pnl: { date: string; pnl: number; trades: number }[];
  by_category: { category: string; trades: number; wins: number; pnl: number }[];
}

export interface BacktestEnhancedResult {
  windows: {
    test_start: string;
    test_end: string;
    total_trades: number;
    win_rate: number;
    net_pnl: number;
    sharpe_ratio: number;
    sortino_ratio: number;
    max_drawdown_pct: number;
    brier_score: number | null;
    calibration: CalibrationBin[];
  }[];
  by_category: Record<string, {
    total_trades: number;
    win_rate: number;
    total_pnl: number;
    brier_score: number | null;
    avg_edge: number;
    signals_used: Record<string, number>;
  }>;
  aggregate: {
    total_trades: number;
    win_rate: number;
    total_pnl: number;
    total_return_pct: number;
    sharpe_ratio: number;
    sortino_ratio: number;
    max_drawdown_pct: number;
    brier_score: number;
    profit_factor: number;
    final_bankroll: number;
    calibration: CalibrationBin[];
  };
}

// --- Drift, holdout, attribution, execution types ---

export interface DriftReport {
  status: string;
  checked_at?: string;
  features?: Record<string, {
    status: string;
    ks_statistic?: number;
    ks_significant?: boolean;
    psi?: number;
    ref_mean?: number;
    recent_mean?: number;
    mean_shift?: number;
  }>;
  drifted_features?: string[];
  recommendation?: string;
}

export interface HoldoutReport {
  holdout_days: number;
  total_predictions: number;
  brier_score?: number;
  accuracy?: number;
  avg_calibration_error?: number;
  positive_edge_fraction?: number;
  traded_win_rate?: number;
  traded_pnl?: number;
  checks?: Record<string, boolean>;
  checks_passed?: string;
  go_live: boolean;
  recommendation: string;
  by_category?: Record<string, { count: number; brier: number; accuracy: number; pnl: number }>;
  by_confidence?: Record<string, { count: number; brier: number; accuracy: number }>;
}

export interface AttributionReport {
  total_trades: number;
  total_pnl: number;
  total_brier: number;
  signals: Record<string, {
    trades_with: number;
    pnl_with: number;
    marginal_pnl: number;
    win_rate: number;
    signal_own_brier: number | null;
    brier_improvement: number | null;
  }>;
  ranking: string[];
}

export interface ExecutionStats {
  total_orders: number;
  total_fills: number;
  overall_fill_rate: number;
  by_strategy: Record<string, {
    total: number;
    fills: number;
    fill_rate: number;
    avg_slippage: number | null;
    avg_order_latency_ms: number | null;
    avg_fill_latency_ms: number | null;
  }>;
}

async function apiFetch<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...options?.headers,
    },
  });

  if (!res.ok) {
    throw new Error(`API error: ${res.status} ${res.statusText}`);
  }

  return res.json();
}

export const api = {
  getHealth: () => apiFetch<HealthResponse>("/api/health"),
  getBalance: () => apiFetch<BalanceResponse>("/api/balance"),
  getPositions: () => apiFetch<PositionsResponse>("/api/positions"),
  getTrades: () => apiFetch<TradesResponse>("/api/trades"),
  getMarkets: () => apiFetch<MarketsResponse>("/api/markets/snapshots"),
  getAnalyticsSummary: () => apiFetch<AnalyticsSummary>("/api/analytics/summary"),
  getEquityCurve: () => apiFetch<EquityCurveResponse>("/api/analytics/equity-curve"),
  getPerformance: () => apiFetch<PerformanceResponse>("/api/analytics/performance"),
  getKillSwitch: () => apiFetch<KillSwitchResponse>("/api/kill-switch"),
  activateKillSwitch: (reason?: string) =>
    apiFetch<KillSwitchResponse>("/api/kill-switch", {
      method: "POST",
      body: JSON.stringify({ active: true, reason: reason || "Manual activation" }),
    }),
  deactivateKillSwitch: () =>
    apiFetch<KillSwitchResponse>("/api/kill-switch", {
      method: "POST",
      body: JSON.stringify({ active: false }),
    }),

  // Prediction tracking
  getPredictionStats: () => apiFetch<PredictionStats>("/api/predictions/stats"),
  getRecentPredictions: (limit = 50) =>
    apiFetch<{ predictions: Prediction[] }>(`/api/predictions/recent?limit=${limit}`),
  getCalibration: (source = "ensemble", days = 30) =>
    apiFetch<CalibrationResponse>(`/api/predictions/calibration?signal_source=${source}&days=${days}`),
  getModelPerformance: (days = 30, source?: string) =>
    apiFetch<{ performance: ModelPerformanceEntry[] }>(
      `/api/predictions/performance?days=${days}${source ? `&signal_source=${source}` : ""}`
    ),
  getPerformanceTimeseries: (source = "ensemble", days = 30) =>
    apiFetch<{ timeseries: PerformanceTimeseriesPoint[] }>(
      `/api/predictions/performance-timeseries?signal_source=${source}&days=${days}`
    ),
  getLiveSummary: () => apiFetch<LiveSummary>("/api/analytics/summary-live"),
  getEnhancedBacktest: () => apiFetch<BacktestEnhancedResult>("/api/analytics/backtest-enhanced"),

  // Drift detection
  checkDrift: () => apiFetch<DriftReport>("/api/drift/check"),
  getDriftReport: () => apiFetch<DriftReport>("/api/drift/latest"),

  // Hold-out validation
  evaluateHoldout: (days = 14) => apiFetch<HoldoutReport>(`/api/holdout/evaluate?days=${days}`),
  getHoldoutReport: () => apiFetch<HoldoutReport>("/api/holdout/latest"),

  // PnL attribution
  getAttribution: (days = 30) => apiFetch<AttributionReport>(`/api/attribution/signals?days=${days}`),
  getCategoryAttribution: (days = 30) =>
    apiFetch<Record<string, Record<string, { trades: number; total_pnl: number; avg_pnl: number; win_rate: number }>>>(
      `/api/attribution/categories?days=${days}`
    ),

  // Execution quality
  getExecutionStats: (days = 30) => apiFetch<ExecutionStats>(`/api/execution/stats?days=${days}`),

  // Risk clusters
  getClusterSummary: () =>
    apiFetch<Record<string, { tickers: string[]; exposure: number; positions: number }>>("/api/risk/clusters"),
};
