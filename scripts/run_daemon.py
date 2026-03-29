#!/usr/bin/env python3
"""24/7 data collection + trading daemon.

Runs two loops:
1. Data collection: every 5 min, snapshot all target markets + orderbooks
2. Trading: every 5 min (offset by 2.5 min), score opportunities + trade

Also periodically:
- Settle resolved paper trades (every 15 min)
- Refresh sports ratings (every 2 hours)
- Backfill newly settled markets (every hour)

Usage:
    python scripts/run_daemon.py              # Paper trading (default)
    python scripts/run_daemon.py --live       # REAL MONEY (careful!)
"""

import sys
import argparse
import signal
import time
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger

from src.utils.db import init_db, get_db
from src.utils.kalshi_client import KalshiClient
from src.data.market_scanner import MarketScanner
from src.data.historical import HistoricalBackfill
from src.models.ensemble import EnsembleScorer
from src.execution.order_manager import OrderManager
from src.execution.staleness import check_staleness, check_correlation
from src.risk.position_sizer import calculate_position_size
from src.models.prediction_tracker import PredictionTracker
from src.models.drift_detector import DriftDetector
from src.models.auto_retrain import AutoRetrainer
from src.risk.correlation import CorrelationManager
from src.utils.fee_calculator import maker_fee
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.daemon")


class TradingDaemon:
    """Continuous data collection + autonomous trading daemon."""

    def __init__(self, use_live: bool = False):
        self.client = KalshiClient()
        if not use_live:
            self.client.base_url = self.client.config["api"]["base_url"]  # Public data always from live
        self.use_live = use_live

        self.scanner = MarketScanner(self.client)
        self.scorer = EnsembleScorer()
        self.tracker = PredictionTracker()
        self.drift_detector = DriftDetector()
        self.correlation_mgr = CorrelationManager(
            max_cluster_pct=0.15, max_cluster_positions=3,
        )
        self.risk = self.client.config["risk"]
        self.strategy = self.client.config["strategy"]

        self.cycle_count = 0
        self.total_trades = 0
        self._running = True

    def initialize(self):
        """Set up models and database."""
        init_db()

        logger.info("Fitting baseline model...")
        self.scorer.fit_baseline()

        logger.info("Loading sports models...")
        self.scorer.load_sports()

        logger.info("Initialization complete")

    def collect_data(self):
        """Collect market snapshots for all target series."""
        try:
            start = time.monotonic()
            markets = self.scanner.scan_all_targets()
            elapsed = time.monotonic() - start
            logger.info(f"Data collection: {len(markets)} markets in {elapsed:.1f}s")
        except Exception as e:
            logger.error(f"Data collection failed: {e}")

    def run_trading_cycle(self):
        """Score opportunities and place paper trades."""
        self.cycle_count += 1
        try:
            start = time.monotonic()

            # Get latest market data
            with get_db() as conn:
                latest_ts = conn.execute(
                    "SELECT MAX(snapshot_ts) as ts FROM market_features"
                ).fetchone()
                if not latest_ts or not latest_ts["ts"]:
                    logger.warning("No market data yet. Run collect_data first.")
                    return

                markets = conn.execute(
                    """SELECT * FROM market_features
                       WHERE snapshot_ts = ?
                       AND volume >= 50""",
                    (latest_ts["ts"],),
                ).fetchall()

            markets = [dict(m) for m in markets]
            if not markets:
                return

            # Score
            scored = self.scorer.score_all(markets)
            tradeable = [s for s in scored if s["should_trade"]]

            # Log all predictions
            for s in scored:
                self.tracker.log_prediction(s, trade_placed=False)

            # Place trades (top 5 per cycle)
            trades_placed = 0
            for opp in tradeable[:5]:
                if self._place_paper_trade(opp):
                    trades_placed += 1

            elapsed = time.monotonic() - start
            if tradeable:
                logger.info(
                    f"Trading cycle #{self.cycle_count}: "
                    f"{len(scored)} scored, {len(tradeable)} tradeable, "
                    f"{trades_placed} placed in {elapsed:.1f}s"
                )

        except Exception as e:
            logger.error(f"Trading cycle failed: {e}")

    def settle_trades(self):
        """Check for settled markets and update paper trade P&L."""
        try:
            with get_db() as conn:
                pending = conn.execute(
                    """SELECT pt.id, pt.ticker, pt.entry_price, pt.side,
                              pt.contracts, pt.maker_fee
                       FROM paper_trades pt
                       WHERE pt.settlement_result IS NULL"""
                ).fetchall()

            if not pending:
                return

            settled_count = 0
            for trade in pending:
                ticker = trade["ticker"]
                try:
                    market_data = self.client.get_market(ticker)
                    market = market_data.get("market", {})
                    status = market.get("status")
                    result = market.get("result")

                    if status not in ("settled", "finalized") or not result:
                        continue

                    side = trade["side"]
                    contracts = int(trade["contracts"])
                    entry_price = trade["entry_price"]

                    from src.utils.fee_calculator import net_pnl_if_win, net_pnl_if_lose

                    if side == "yes":
                        pnl = net_pnl_if_win(contracts, entry_price, True) if result == "yes" else net_pnl_if_lose(contracts, entry_price, True)
                    else:
                        pnl = net_pnl_if_win(contracts, entry_price, True) if result == "no" else net_pnl_if_lose(contracts, entry_price, True)

                    with get_db() as conn:
                        conn.execute(
                            """UPDATE paper_trades SET
                                settlement_time = ?, settlement_result = ?,
                                pnl = ?, bankroll_after = ?
                            WHERE id = ?""",
                            (datetime.now(timezone.utc).isoformat(), result,
                             pnl, self.risk["initial_bankroll"] + pnl, trade["id"]),
                        )
                    settled_count += 1
                    outcome = "WIN" if pnl > 0 else "LOSS"
                    logger.info(f"Settled #{trade['id']}: {outcome} P&L=${pnl:+.2f} ({ticker})")

                except Exception as e:
                    pass  # Market may not be settled yet

            if settled_count:
                logger.info(f"Settled {settled_count} trades")

            # Reconcile prediction log and compute daily performance
            self.tracker.reconcile_settlements()
            self.tracker.compute_daily_performance()

        except Exception as e:
            logger.error(f"Settlement check failed: {e}")

    def refresh_sports(self):
        """Reload sports team ratings."""
        logger.info("Refreshing sports ratings...")
        self.scorer.load_sports()

    def backfill_settled(self):
        """Pull recently settled markets for training data."""
        try:
            backfill = HistoricalBackfill(self.client)
            count = backfill.backfill_settled_markets(max_pages=10)
            if count > 0:
                logger.info(f"Backfilled {count} settled markets")
        except Exception as e:
            logger.error(f"Backfill failed: {e}")

    def _place_paper_trade(self, opportunity: dict) -> bool:
        """Place a paper trade for an opportunity."""
        ticker = opportunity["ticker"]
        side = opportunity["best_side"]
        trade_price = opportunity["trade_price"]
        edge = opportunity["net_edge"]

        if side == "none" or trade_price <= 0:
            return False

        # Position sizing
        bankroll = self.risk["initial_bankroll"]
        model_prob = opportunity["model_prob"] if side == "yes" else 1.0 - opportunity["model_prob"]

        sizing = calculate_position_size(
            model_prob=model_prob, market_price=trade_price,
            bankroll=bankroll, config=self.risk,
        )
        if sizing["contracts"] == 0:
            return False

        fee = maker_fee(sizing["contracts"], trade_price)
        now = datetime.now(timezone.utc).isoformat()

        with get_db() as conn:
            conn.execute(
                """INSERT INTO paper_trades (
                    ticker, entry_time, entry_price, side, contracts,
                    maker_fee, bankroll_before
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (ticker, now, trade_price, side, sizing["contracts"],
                 fee, bankroll),
            )

        self.total_trades += 1

        # Log trade in prediction tracker
        self.tracker.log_prediction(
            opportunity, trade_placed=True,
            trade_side=side, trade_price=trade_price,
            trade_contracts=sizing["contracts"],
        )

        signals = ', '.join(opportunity.get("signals", {}).keys())
        logger.info(
            f"TRADE: {side.upper()} {sizing['contracts']}x {ticker} "
            f"@ ${trade_price:.2f} edge={edge:+.3f} [{signals}]"
        )
        return True

    def print_status(self):
        """Print daemon status."""
        with get_db() as conn:
            snap_count = conn.execute("SELECT COUNT(DISTINCT snapshot_ts) as c FROM market_features").fetchone()["c"]
            pending = conn.execute("SELECT COUNT(*) as c FROM paper_trades WHERE settlement_result IS NULL").fetchone()["c"]
            settled = conn.execute(
                "SELECT COUNT(*) as c, COALESCE(SUM(pnl), 0) as pnl FROM paper_trades WHERE pnl IS NOT NULL"
            ).fetchone()

        logger.info(
            f"STATUS: {self.cycle_count} cycles, {snap_count} snapshots, "
            f"{pending} open, {settled['c']} settled, P&L=${settled['pnl']:+.2f}"
        )


def main():
    parser = argparse.ArgumentParser(description="Trading daemon")
    parser.add_argument("--live", action="store_true", help="Use real money")
    args = parser.parse_args()

    daemon = TradingDaemon(use_live=args.live)
    daemon.initialize()

    scheduler = BlockingScheduler()

    # Data collection: every 5 minutes
    scheduler.add_job(daemon.collect_data, IntervalTrigger(minutes=5),
                      id="collect", max_instances=1, next_run_time=datetime.now())

    # Trading: every 5 minutes (offset by 30s to use fresh data)
    scheduler.add_job(daemon.run_trading_cycle, IntervalTrigger(minutes=5),
                      id="trade", max_instances=1,
                      next_run_time=datetime.now() + __import__("datetime").timedelta(seconds=30))

    # Settle trades: every 15 minutes
    scheduler.add_job(daemon.settle_trades, IntervalTrigger(minutes=15),
                      id="settle", max_instances=1)

    # Refresh sports ratings: every 2 hours
    scheduler.add_job(daemon.refresh_sports, IntervalTrigger(hours=2),
                      id="refresh_sports", max_instances=1)

    # Backfill settled markets: every hour
    scheduler.add_job(daemon.backfill_settled, IntervalTrigger(hours=1),
                      id="backfill", max_instances=1)

    # Status report: every 30 minutes
    scheduler.add_job(daemon.print_status, IntervalTrigger(minutes=30),
                      id="status", max_instances=1)

    # Drift detection: every 6 hours
    def check_drift():
        try:
            report = daemon.drift_detector.check_drift()
            if report.get("status") == "drift_detected":
                logger.warning(f"DRIFT DETECTED: {report.get('drifted_features', [])}")
        except Exception as e:
            logger.error(f"Drift check failed: {e}")

    scheduler.add_job(check_drift, IntervalTrigger(hours=6),
                      id="drift_check", max_instances=1)

    # Model retraining: weekly
    def retrain():
        try:
            retrainer = AutoRetrainer()
            report = retrainer.retrain_and_compare()
            if report.get("deploy"):
                logger.info("New model deployed — reloading ensemble")
                daemon.scorer.load_ml_models()
        except Exception as e:
            logger.error(f"Retrain failed: {e}")

    scheduler.add_job(retrain, IntervalTrigger(weeks=1),
                      id="retrain", max_instances=1)

    logger.info("Daemon started. Press Ctrl+C to stop.")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Daemon stopped")
        daemon.print_status()


if __name__ == "__main__":
    main()
