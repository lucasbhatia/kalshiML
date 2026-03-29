#!/usr/bin/env python3
"""Autonomous trading loop — the main brain.

Cycle (every 5 minutes):
1. Scan target markets → compute features
2. Score with ensemble model → rank opportunities
3. Weather model: fetch NWS forecasts, compute P(temp > threshold)
4. Risk checks → filter to tradeable opportunities
5. Submit orders to demo API as maker
6. Monitor existing orders → cancel stale ones
7. Log everything

Usage:
    python scripts/run_autonomous.py              # Run once
    python scripts/run_autonomous.py --loop        # Run continuously every 5 min
    python scripts/run_autonomous.py --loop --live  # USE REAL MONEY (careful!)
"""

import sys
import argparse
import time
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.db import init_db, get_db
from src.utils.kalshi_client import KalshiClient
from src.data.market_scanner import MarketScanner
from src.models.ensemble import EnsembleScorer
from src.execution.order_manager import OrderManager
from src.execution.smart_router import SmartOrderRouter
from src.execution.staleness import check_staleness, check_correlation
from src.risk.position_sizer import calculate_position_size
from src.risk.correlation import CorrelationManager
from src.models.prediction_tracker import PredictionTracker
from src.utils.fee_calculator import maker_fee
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.autonomous")


class AutonomousTrader:
    """The main trading brain — scans, scores, and trades."""

    def __init__(self, use_demo: bool = True):
        self.client = KalshiClient()
        if use_demo:
            self.client.base_url = self.client.config["api"]["demo_url"]
            logger.info("Using DEMO API")
        else:
            self.client.base_url = self.client.config["api"]["base_url"]
            logger.warning("⚠ Using LIVE API with REAL MONEY")

        self.scanner = MarketScanner(self.client)
        self.scorer = EnsembleScorer()
        self.order_mgr = OrderManager(self.client)
        self.router = SmartOrderRouter()
        self.tracker = PredictionTracker()
        self.correlation_mgr = CorrelationManager(
            max_cluster_pct=0.10, max_cluster_positions=3,
        )

        # Risk config
        self.risk = self.client.config["risk"]
        self.strategy = self.client.config["strategy"]

        # State
        self.cycle_count = 0
        self.total_orders = 0
        self.use_demo = use_demo

    def initialize(self):
        """Set up models and verify connectivity."""
        init_db()

        # Fit baseline model
        logger.info("Fitting baseline model...")
        self.scorer.fit_baseline()
        if self.scorer._baseline_fitted:
            logger.info(f"Baseline model: {self.scorer.baseline.summary()['num_buckets']} buckets")

        else:
            logger.warning("Baseline model not fitted — no historical data.")

        # Load sports models (NBA, MLB, NHL)
        logger.info("Loading sports models...")
        self.scorer.load_sports()

        # Verify API connectivity
        if not self.use_demo:
            try:
                balance = self.order_mgr.get_balance()
                logger.info(f"Account balance: ${balance:.2f}")
            except Exception as e:
                logger.error(f"Cannot connect to Kalshi API: {e}")
                logger.error("Check your API credentials in config/.env")

    def run_cycle(self) -> dict:
        """Run one complete trading cycle."""
        self.cycle_count += 1
        cycle_start = time.monotonic()
        now = datetime.now(timezone.utc)
        logger.info(f"=== Cycle #{self.cycle_count} at {now.strftime('%H:%M:%S UTC')} ===")

        stats = {
            "cycle": self.cycle_count,
            "timestamp": now.isoformat(),
            "markets_scanned": 0,
            "opportunities_found": 0,
            "orders_submitted": 0,
            "orders_filled": 0,
            "orders_cancelled": 0,
        }

        try:
            # Step 1: Scan markets
            logger.info("Step 1: Scanning target markets...")
            markets = self.scanner.scan_all_targets()
            stats["markets_scanned"] = len(markets)
            logger.info(f"  Found {len(markets)} active target markets")

            # Step 2: Score with ensemble model
            logger.info("Step 2: Scoring opportunities...")
            scored = self.scorer.score_all(markets)
            tradeable = [s for s in scored if s["should_trade"]]
            stats["opportunities_found"] = len(tradeable)
            logger.info(f"  {len(scored)} scored, {len(tradeable)} tradeable")

            # Log all predictions (scored markets)
            for s in scored:
                self.tracker.log_prediction(s, trade_placed=False)

            # Log top opportunities
            for opp in tradeable[:10]:
                logger.info(
                    f"  {opp['best_side'].upper():>3} {opp['ticker'][:35]:35s} "
                    f"edge={opp['net_edge']:+.3f} conf={opp['confidence']:6s} "
                    f"vol={opp['volume']:>8,.0f} "
                    f"{'[WEATHER]' if opp['category'] == 'weather' else ''}"
                )

            # Step 3: Submit orders for top opportunities
            logger.info("Step 3: Evaluating trades...")
            for opp in tradeable[:5]:  # Max 5 new orders per cycle
                self._evaluate_and_trade(opp)
                stats["orders_submitted"] += 1

            # Step 4.5: Reconcile settled predictions
            self.tracker.reconcile_settlements()

            # Step 5: Monitor existing orders
            logger.info("Step 4: Monitoring orders...")
            monitor = self.order_mgr.monitor_orders(max_age_minutes=30)
            stats["orders_filled"] = monitor["filled"]
            stats["orders_cancelled"] = monitor["cancelled"]

            elapsed = time.monotonic() - cycle_start
            logger.info(
                f"Cycle #{self.cycle_count} complete in {elapsed:.1f}s: "
                f"{stats['markets_scanned']} scanned, {stats['opportunities_found']} opps, "
                f"{stats['orders_submitted']} submitted"
            )

            # Store cycle stats
            self._log_cycle(stats)

        except Exception as e:
            logger.error(f"Cycle #{self.cycle_count} failed: {e}", exc_info=True)

        return stats

    def _evaluate_and_trade(self, opportunity: dict):
        """Evaluate a single opportunity and submit order if it passes all checks."""
        ticker = opportunity["ticker"]
        side = opportunity["best_side"]
        trade_price = opportunity["trade_price"]
        model_prob = opportunity["model_prob"]
        net_edge = opportunity["net_edge"]
        category = opportunity["category"]

        if side == "none" or trade_price <= 0:
            return

        # Staleness check
        staleness = check_staleness(ticker, side, trade_price)
        if staleness["is_stale"]:
            logger.debug(f"  Skipping {ticker}: {staleness['reason']}")
            return

        # Correlation-aware cluster check
        balance = self.order_mgr.get_balance() if not self.use_demo else self.risk["initial_bankroll"]
        sizing_prob = model_prob if side == "yes" else 1.0 - model_prob

        sizing = calculate_position_size(
            model_prob=sizing_prob,
            market_price=trade_price,
            bankroll=balance,
            config=self.risk,
        )

        if sizing["contracts"] == 0:
            return

        corr_check = self.correlation_mgr.check_position(
            ticker, category, sizing["bet_dollars"], balance,
        )
        if not corr_check["approved"]:
            logger.debug(f"  Skipping {ticker}: {corr_check['reason']}")
            return

        # Smart order routing — decide maker vs taker
        route = self.router.route_order(
            ticker=ticker, side=side, model_prob=model_prob,
            market_price=trade_price, edge=net_edge,
            contracts=sizing["contracts"],
            hours_to_close=opportunity.get("hours_to_close", 24),
        )

        if route["strategy"] == "skip":
            logger.debug(f"  Router skipped {ticker}: {route['reason']}")
            return

        price_cents = route["price_cents"]

        # Submit order (paper trade if demo, real if live)
        if self.use_demo:
            self._paper_trade(
                ticker=ticker,
                side=side,
                price=trade_price,
                contracts=sizing["contracts"],
                model_prob=model_prob,
                edge=net_edge,
            )
        else:
            self.order_mgr.submit_order(
                ticker=ticker,
                side=side,
                price_cents=price_cents,
                contracts=sizing["contracts"],
                model_prob=model_prob,
                edge=net_edge,
            )

        # Log the trade in prediction tracker
        self.tracker.log_prediction(
            opportunity,
            trade_placed=True,
            trade_side=side,
            trade_price=trade_price,
            trade_contracts=sizing["contracts"],
        )

        self.total_orders += 1

    def _paper_trade(
        self, ticker: str, side: str, price: float,
        contracts: int, model_prob: float, edge: float,
    ):
        """Record a paper trade (when using demo or no API connection)."""
        fee = maker_fee(contracts, price)
        now = datetime.now(timezone.utc).isoformat()

        with get_db() as conn:
            conn.execute(
                """INSERT INTO paper_trades (
                    ticker, entry_time, entry_price, side, contracts,
                    maker_fee, bankroll_before
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (ticker, now, price, side, contracts, fee, self.risk["initial_bankroll"]),
            )

        logger.info(
            f"  PAPER TRADE: {side.upper()} {contracts}x {ticker} @ ${price:.2f} "
            f"(edge={edge:+.3f}, fee=${fee:.4f})"
        )

    def _log_cycle(self, stats: dict):
        """Log cycle statistics to database."""
        with get_db() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trading_cycles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME NOT NULL,
                    cycle_number INTEGER,
                    markets_scanned INTEGER,
                    opportunities_found INTEGER,
                    orders_submitted INTEGER,
                    orders_filled INTEGER,
                    orders_cancelled INTEGER
                )
            """)
            conn.execute(
                """INSERT INTO trading_cycles
                   (timestamp, cycle_number, markets_scanned,
                    opportunities_found, orders_submitted,
                    orders_filled, orders_cancelled)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    stats["timestamp"], stats["cycle"], stats["markets_scanned"],
                    stats["opportunities_found"], stats["orders_submitted"],
                    stats["orders_filled"], stats["orders_cancelled"],
                ),
            )

    def print_status(self):
        """Print current trading status."""
        print("\n" + "=" * 60)
        print("AUTONOMOUS TRADER STATUS")
        print("=" * 60)
        print(f"Mode:       {'DEMO' if self.use_demo else '⚠ LIVE'}")
        print(f"Cycles:     {self.cycle_count}")
        print(f"Orders:     {self.total_orders}")
        print(f"Baseline:   {'Fitted' if self.scorer._baseline_fitted else 'Not fitted'}")

        with get_db() as conn:
            pending = conn.execute(
                "SELECT COUNT(*) as c FROM paper_trades WHERE settlement_result IS NULL"
            ).fetchone()["c"]
            settled = conn.execute(
                """SELECT COUNT(*) as c, COALESCE(SUM(pnl), 0) as pnl
                   FROM paper_trades WHERE pnl IS NOT NULL"""
            ).fetchone()

            print(f"Open:       {pending} positions")
            print(f"Settled:    {settled['c']} trades, P&L: ${settled['pnl']:+.2f}")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Autonomous Kalshi trading engine")
    parser.add_argument("--loop", action="store_true", help="Run continuously")
    parser.add_argument("--interval", type=int, default=300, help="Cycle interval in seconds (default: 300)")
    parser.add_argument("--live", action="store_true", help="Use real money (DANGEROUS)")
    args = parser.parse_args()

    trader = AutonomousTrader(use_demo=not args.live)
    trader.initialize()

    if args.loop:
        logger.info(f"Starting autonomous loop (every {args.interval}s)")
        try:
            while True:
                trader.run_cycle()
                trader.print_status()
                logger.info(f"Sleeping {args.interval}s until next cycle...")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            trader.print_status()
    else:
        trader.run_cycle()
        trader.print_status()


if __name__ == "__main__":
    main()
