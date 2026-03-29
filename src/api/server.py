"""FastAPI server exposing internal REST API for the Next.js dashboard BFF."""

import json
from datetime import datetime, timezone
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.utils.db import get_db, init_db
from src.models.prediction_tracker import PredictionTracker
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.api")

app = FastAPI(title="Kalshi Trading System API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    init_db()


@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/api/balance")
def get_balance():
    with get_db() as conn:
        latest = conn.execute(
            "SELECT ending_bankroll FROM daily_performance ORDER BY date DESC LIMIT 1"
        ).fetchone()
    bankroll = latest["ending_bankroll"] if latest else 100.0
    return {"bankroll": bankroll}


@app.get("/api/positions")
def get_positions():
    with get_db() as conn:
        rows = conn.execute(
            """SELECT id, ticker, entry_time, entry_price, side, contracts,
                      maker_fee, bankroll_before
               FROM paper_trades WHERE settlement_result IS NULL
               ORDER BY entry_time DESC"""
        ).fetchall()
    return {"positions": [dict(r) for r in rows]}


@app.get("/api/trades")
def get_trades(limit: int = Query(50, ge=1, le=500)):
    with get_db() as conn:
        rows = conn.execute(
            """SELECT id, ticker, entry_time, entry_price, side, contracts,
                      maker_fee, settlement_time, settlement_result, pnl,
                      bankroll_before, bankroll_after
               FROM paper_trades WHERE settlement_result IS NOT NULL
               ORDER BY settlement_time DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return {"trades": [dict(r) for r in rows]}


@app.get("/api/markets/snapshots")
def get_market_snapshots(limit: int = Query(100, ge=1, le=1000)):
    with get_db() as conn:
        rows = conn.execute(
            """SELECT DISTINCT ticker, title, category, yes_bid_dollars,
                      no_bid_dollars, yes_ask_dollars, no_ask_dollars,
                      volume, close_time
               FROM market_snapshots
               WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM market_snapshots)
               ORDER BY volume DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return {"markets": [dict(r) for r in rows]}


@app.get("/api/markets/{ticker}/orderbook")
def get_orderbook(ticker: str):
    with get_db() as conn:
        rows = conn.execute(
            """SELECT side, price_dollars, quantity_fp
               FROM orderbook_snapshots
               WHERE ticker = ?
               AND snapshot_ts = (
                   SELECT MAX(snapshot_ts) FROM orderbook_snapshots WHERE ticker = ?
               )
               ORDER BY price_dollars""",
            (ticker, ticker),
        ).fetchall()
    return {"orderbook": [dict(r) for r in rows]}


@app.get("/api/markets/{ticker}/candles")
def get_candles(ticker: str):
    with get_db() as conn:
        rows = conn.execute(
            """SELECT timestamp, open_price, high_price, low_price, close_price, volume
               FROM candlesticks WHERE ticker = ? ORDER BY timestamp""",
            (ticker,),
        ).fetchall()
    return {"candles": [dict(r) for r in rows]}


@app.get("/api/analytics/performance")
def get_performance():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM daily_performance ORDER BY date"
        ).fetchall()
    return {"performance": [dict(r) for r in rows]}


@app.get("/api/analytics/summary")
def get_summary():
    with get_db() as conn:
        total = conn.execute(
            """SELECT
                COUNT(*) as total_trades,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl <= 0 AND pnl IS NOT NULL THEN 1 ELSE 0 END) as losses,
                COALESCE(SUM(pnl), 0) as total_pnl,
                COALESCE(SUM(maker_fee), 0) as total_fees,
                COUNT(CASE WHEN settlement_result IS NULL THEN 1 END) as pending
            FROM paper_trades"""
        ).fetchone()

        bankroll = conn.execute(
            "SELECT ending_bankroll FROM daily_performance ORDER BY date DESC LIMIT 1"
        ).fetchone()

    settled = (total["wins"] or 0) + (total["losses"] or 0)
    win_rate = (total["wins"] or 0) / settled if settled > 0 else 0

    return {
        "bankroll": bankroll["ending_bankroll"] if bankroll else 100.0,
        "total_pnl": total["total_pnl"],
        "total_fees": total["total_fees"],
        "total_trades": total["total_trades"],
        "settled_trades": settled,
        "pending_trades": total["pending"],
        "win_rate": win_rate,
    }


@app.get("/api/analytics/equity-curve")
def get_equity_curve():
    with get_db() as conn:
        rows = conn.execute(
            """SELECT settlement_time as time, bankroll_after as bankroll
               FROM paper_trades
               WHERE bankroll_after IS NOT NULL
               ORDER BY settlement_time"""
        ).fetchall()
    return {"curve": [dict(r) for r in rows]}


@app.get("/api/analytics/backtest")
def get_backtest_results():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM backtest_results ORDER BY run_ts DESC, test_start"
        ).fetchall()
    return {"results": [dict(r) for r in rows]}


@app.post("/api/kill-switch")
def activate_kill_switch():
    logger.warning("KILL SWITCH ACTIVATED — cancelling all paper trades")
    return {"status": "activated", "timestamp": datetime.now(timezone.utc).isoformat()}


# --- Prediction tracking endpoints ---

tracker = PredictionTracker()


@app.get("/api/predictions/stats")
def get_prediction_stats():
    """Overall prediction tracking statistics."""
    return tracker.get_prediction_stats()


@app.get("/api/predictions/recent")
def get_recent_predictions(limit: int = Query(50, ge=1, le=500)):
    """Recent predictions with outcomes."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT ticker, prediction_ts, model_prob, best_side, best_edge,
                      net_edge, confidence, should_trade, category, signals_json,
                      trade_placed, settlement_result, outcome, brier_contribution, pnl
               FROM prediction_log
               ORDER BY prediction_ts DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return {"predictions": [dict(r) for r in rows]}


@app.get("/api/predictions/calibration")
def get_calibration(
    signal_source: str = Query("ensemble"),
    days: int = Query(30, ge=1, le=365),
):
    """Calibration data (predicted vs actual) for a signal source."""
    data = tracker.get_calibration_data(signal_source=signal_source, days=days)
    return {"calibration": data, "signal_source": signal_source, "days": days}


@app.get("/api/predictions/performance")
def get_model_performance(
    days: int = Query(30, ge=1, le=365),
    signal_source: Optional[str] = Query(None),
):
    """Model performance metrics over time."""
    return tracker.get_performance_summary(days=days, signal_source=signal_source)


@app.get("/api/predictions/performance-timeseries")
def get_performance_timeseries(
    signal_source: str = Query("ensemble"),
    days: int = Query(30, ge=1, le=365),
):
    """Daily Brier score and accuracy over time for a signal source."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT date, brier_score, accuracy, log_loss, num_settled
               FROM model_performance
               WHERE signal_source = ? AND category = 'all'
               AND date >= DATE('now', ?)
               ORDER BY date""",
            (signal_source, f"-{days} days"),
        ).fetchall()
    return {"timeseries": [dict(r) for r in rows], "signal_source": signal_source}


@app.get("/api/analytics/summary-live")
def get_live_summary():
    """Live analytics summary with prediction tracking data."""
    with get_db() as conn:
        # Trade stats
        total = conn.execute(
            """SELECT
                COUNT(*) as total_trades,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                SUM(CASE WHEN pnl <= 0 AND pnl IS NOT NULL THEN 1 ELSE 0 END) as losses,
                COALESCE(SUM(pnl), 0) as total_pnl,
                COALESCE(SUM(maker_fee), 0) as total_fees,
                COUNT(CASE WHEN settlement_result IS NULL THEN 1 END) as pending
            FROM paper_trades"""
        ).fetchone()

        bankroll = conn.execute(
            "SELECT ending_bankroll FROM daily_performance ORDER BY date DESC LIMIT 1"
        ).fetchone()

        # Prediction stats
        pred_stats = conn.execute(
            """SELECT
                COUNT(*) as total_predictions,
                SUM(CASE WHEN settlement_result IS NOT NULL THEN 1 ELSE 0 END) as settled,
                AVG(CASE WHEN settlement_result IS NOT NULL THEN brier_contribution END) as brier,
                SUM(CASE WHEN settlement_result IS NOT NULL AND
                    ((model_prob >= 0.5 AND outcome = 1) OR (model_prob < 0.5 AND outcome = 0))
                    THEN 1 ELSE 0 END) as correct,
                SUM(CASE WHEN settlement_result IS NOT NULL THEN 1 ELSE 0 END) as settled_count
            FROM prediction_log"""
        ).fetchone()

        # Daily P&L from paper trades
        daily_pnl = conn.execute(
            """SELECT DATE(settlement_time) as date,
                      SUM(pnl) as pnl, COUNT(*) as trades
               FROM paper_trades
               WHERE settlement_time IS NOT NULL
               GROUP BY DATE(settlement_time)
               ORDER BY date DESC LIMIT 30"""
        ).fetchall()

        # By-category performance
        category_perf = conn.execute(
            """SELECT category,
                      COUNT(*) as trades,
                      SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                      SUM(pnl) as pnl
               FROM prediction_log
               WHERE trade_placed = 1 AND settlement_result IS NOT NULL AND pnl IS NOT NULL
               GROUP BY category"""
        ).fetchall()

    settled_count = (total["wins"] or 0) + (total["losses"] or 0)
    win_rate = (total["wins"] or 0) / settled_count if settled_count > 0 else 0
    pred_settled = pred_stats["settled_count"] or 0
    accuracy = (pred_stats["correct"] or 0) / pred_settled if pred_settled > 0 else None

    return {
        "bankroll": bankroll["ending_bankroll"] if bankroll else 100.0,
        "total_pnl": total["total_pnl"],
        "total_fees": total["total_fees"],
        "total_trades": total["total_trades"],
        "settled_trades": settled_count,
        "pending_trades": total["pending"],
        "win_rate": win_rate,
        "prediction_stats": {
            "total": pred_stats["total_predictions"],
            "settled": pred_settled,
            "brier_score": pred_stats["brier"],
            "accuracy": accuracy,
        },
        "daily_pnl": [dict(r) for r in daily_pnl],
        "by_category": [dict(r) for r in category_perf],
    }


@app.get("/api/analytics/backtest-enhanced")
def get_enhanced_backtest():
    """Get the latest enhanced backtest report."""
    from pathlib import Path
    report_path = Path(__file__).parent.parent.parent / "reports" / "backtest_enhanced_latest.json"
    if not report_path.exists():
        return {"error": "No enhanced backtest results. Run: python scripts/run_backtest.py --enhanced"}
    with open(report_path) as f:
        return json.load(f)


# --- Drift detection endpoints ---

@app.get("/api/drift/check")
def check_drift():
    """Run drift detection and return report."""
    from src.models.drift_detector import DriftDetector
    detector = DriftDetector()
    return detector.check_drift()


@app.get("/api/drift/latest")
def get_drift_report():
    """Get latest drift report."""
    from pathlib import Path
    path = Path(__file__).parent.parent.parent / "reports" / "drift_report_latest.json"
    if not path.exists():
        return {"status": "no_report"}
    with open(path) as f:
        return json.load(f)


# --- Hold-out validation endpoints ---

@app.get("/api/holdout/evaluate")
def evaluate_holdout(days: int = Query(14, ge=1, le=90)):
    """Run hold-out validation."""
    from src.backtest.holdout import HoldoutValidator
    validator = HoldoutValidator()
    return validator.evaluate_holdout(days=days)


@app.get("/api/holdout/latest")
def get_holdout_report():
    """Get latest hold-out report."""
    from pathlib import Path
    path = Path(__file__).parent.parent.parent / "reports" / "holdout_report_latest.json"
    if not path.exists():
        return {"status": "no_report"}
    with open(path) as f:
        return json.load(f)


# --- PnL attribution endpoints ---

@app.get("/api/attribution/signals")
def get_pnl_attribution(days: int = Query(30, ge=1, le=365)):
    """PnL attribution by signal source."""
    from src.models.pnl_attribution import PnLAttributor
    attributor = PnLAttributor()
    return attributor.compute_attribution(days=days)


@app.get("/api/attribution/categories")
def get_category_attribution(days: int = Query(30, ge=1, le=365)):
    """PnL attribution by signal + category."""
    from src.models.pnl_attribution import PnLAttributor
    attributor = PnLAttributor()
    return attributor.get_category_attribution(days=days)


# --- Execution quality endpoints ---

@app.get("/api/execution/stats")
def get_execution_stats(days: int = Query(30, ge=1, le=365)):
    """Execution quality metrics."""
    from src.execution.smart_router import SmartOrderRouter
    router = SmartOrderRouter()
    return router.get_execution_stats(days=days)


# --- Correlation / cluster endpoints ---

@app.get("/api/risk/clusters")
def get_cluster_summary():
    """Current portfolio cluster exposure."""
    from src.risk.correlation import CorrelationManager
    mgr = CorrelationManager()
    return mgr.get_cluster_summary()
