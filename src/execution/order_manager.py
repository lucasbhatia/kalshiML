"""Demo/live execution engine — submits real orders to Kalshi API.

Handles the full order lifecycle:
1. Pre-trade checks (edge, risk limits, orderbook depth)
2. Limit order submission as maker
3. Order monitoring (fill detection, staleness)
4. Position tracking
5. Settlement reconciliation
"""

import time
from datetime import datetime, timezone, timedelta
from typing import Optional

import yaml
from pathlib import Path

from src.utils.kalshi_client import KalshiClient
from src.utils.db import get_db
from src.utils.fee_calculator import maker_fee, expected_value
from src.risk.position_sizer import calculate_position_size
from src.execution.orderbook_sim import simulate_fill
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.execution")


class OrderManager:
    """Manages order submission, monitoring, and position tracking."""

    def __init__(self, client: Optional[KalshiClient] = None, config_path: Optional[str] = None):
        if config_path is None:
            config_path = str(Path(__file__).parent.parent.parent / "config" / "settings.yaml")
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.client = client or KalshiClient()
        self.risk = self.config["risk"]
        self.strategy = self.config["strategy"]

        # Track active orders
        self.active_orders: dict[str, dict] = {}

    def get_balance(self) -> float:
        """Get current account balance."""
        try:
            result = self.client.get_balance()
            return float(result.get("balance", 0)) / 100.0  # cents to dollars
        except Exception as e:
            logger.error(f"Failed to get balance: {e}")
            return 0.0

    def get_positions(self) -> list[dict]:
        """Get all open positions."""
        try:
            return self.client.paginate(self.client.get_positions)
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return []

    def get_open_orders(self) -> list[dict]:
        """Get all open orders."""
        try:
            return self.client.paginate(self.client.get_orders)
        except Exception as e:
            logger.error(f"Failed to get orders: {e}")
            return []

    def submit_order(
        self,
        ticker: str,
        side: str,
        price_cents: int,
        contracts: int,
        model_prob: float,
        edge: float,
    ) -> Optional[dict]:
        """Submit a limit order as maker.

        Args:
            ticker: market ticker
            side: "yes" or "no"
            price_cents: limit price in cents (1-99)
            contracts: number of contracts
            model_prob: our model's predicted probability
            edge: estimated edge in dollars

        Returns order result dict or None if rejected.
        """
        price_dollars = price_cents / 100.0

        # Pre-trade risk checks
        if not self._pre_trade_checks(ticker, side, price_dollars, contracts, edge):
            return None

        # Submit the order
        try:
            if side == "yes":
                result = self.client.create_order(
                    ticker=ticker,
                    side="yes",
                    action="buy",
                    order_type="limit",
                    yes_price=price_cents,
                    count=contracts,
                )
            else:
                result = self.client.create_order(
                    ticker=ticker,
                    side="no",
                    action="buy",
                    order_type="limit",
                    no_price=price_cents,
                    count=contracts,
                )

            order = result.get("order", {})
            order_id = order.get("order_id")

            if order_id:
                # Track the order
                self.active_orders[order_id] = {
                    "ticker": ticker,
                    "side": side,
                    "price_cents": price_cents,
                    "contracts": contracts,
                    "model_prob": model_prob,
                    "edge": edge,
                    "submitted_at": datetime.now(timezone.utc).isoformat(),
                    "status": "open",
                }

                # Log to database
                self._log_order(order_id, ticker, side, price_dollars, contracts, model_prob, edge)

                logger.info(
                    f"Order submitted: {side.upper()} {contracts}x {ticker} @ {price_cents}c "
                    f"(model={model_prob:.3f}, edge={edge:.3f})"
                )
                return order

            logger.warning(f"Order submission returned no order_id: {result}")
            return None

        except Exception as e:
            logger.error(f"Order submission failed for {ticker}: {e}")
            return None

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a specific order."""
        try:
            self.client.cancel_order(order_id)
            if order_id in self.active_orders:
                self.active_orders[order_id]["status"] = "cancelled"
            logger.info(f"Cancelled order {order_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def cancel_all(self) -> bool:
        """Emergency kill switch — cancel ALL open orders."""
        logger.warning("KILL SWITCH: Cancelling all open orders")
        try:
            self.client.cancel_all_orders()
            for oid in self.active_orders:
                self.active_orders[oid]["status"] = "cancelled"
            logger.warning("All orders cancelled")
            return True
        except Exception as e:
            logger.error(f"Kill switch failed: {e}")
            return False

    def monitor_orders(self, max_age_minutes: int = 30) -> dict:
        """Check status of active orders. Cancel stale ones."""
        now = datetime.now(timezone.utc)
        filled = 0
        cancelled = 0
        still_open = 0

        open_orders = self.get_open_orders()
        open_ids = {o.get("order_id") for o in open_orders}

        for order_id, info in list(self.active_orders.items()):
            if info["status"] != "open":
                continue

            if order_id not in open_ids:
                # Order is no longer open — check if filled
                info["status"] = "filled"
                filled += 1
                logger.info(f"Order {order_id} filled: {info['side']} {info['contracts']}x {info['ticker']}")
                continue

            # Check if order is too old
            submitted = datetime.fromisoformat(info["submitted_at"])
            age = (now - submitted).total_seconds() / 60

            if age > max_age_minutes:
                # Check if edge still exists before cancelling
                # For now, just cancel stale orders
                self.cancel_order(order_id)
                cancelled += 1
            else:
                still_open += 1

        return {"filled": filled, "cancelled": cancelled, "still_open": still_open}

    def _pre_trade_checks(
        self, ticker: str, side: str, price: float, contracts: int, edge: float
    ) -> bool:
        """Run pre-trade risk checks. Returns True if trade is approved."""

        # 1. Minimum edge check
        if edge < self.strategy["min_net_edge"]:
            logger.debug(f"Rejected {ticker}: edge {edge:.3f} < min {self.strategy['min_net_edge']}")
            return False

        # 2. Position size check
        balance = self.get_balance()
        if balance <= 0:
            logger.warning("Cannot trade: zero balance")
            return False

        cost = contracts * price
        max_position = balance * self.risk["max_position_pct"]
        if cost > max_position:
            logger.debug(f"Rejected {ticker}: cost ${cost:.2f} > max ${max_position:.2f}")
            return False

        # 3. Total deployed capital check
        positions = self.get_positions()
        total_deployed = sum(
            float(p.get("market_exposure", 0)) / 100.0
            for p in positions
        )
        max_deployed = balance * self.risk["max_deployed_pct"]
        if total_deployed + cost > max_deployed:
            logger.debug(f"Rejected {ticker}: deployed ${total_deployed + cost:.2f} > max ${max_deployed:.2f}")
            return False

        # 4. Don't double up on the same market
        for info in self.active_orders.values():
            if info["ticker"] == ticker and info["status"] == "open":
                logger.debug(f"Rejected {ticker}: already have open order")
                return False

        return True

    def _log_order(
        self, order_id: str, ticker: str, side: str,
        price: float, contracts: int, model_prob: float, edge: float,
    ):
        """Log order to database for tracking."""
        with get_db() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS order_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    side TEXT NOT NULL,
                    price REAL NOT NULL,
                    contracts INTEGER NOT NULL,
                    model_prob REAL,
                    edge REAL,
                    submitted_at DATETIME NOT NULL,
                    status TEXT DEFAULT 'open',
                    filled_at DATETIME,
                    cancelled_at DATETIME,
                    fill_price REAL,
                    pnl REAL
                )
            """)
            conn.execute(
                """INSERT INTO order_log
                   (order_id, ticker, side, price, contracts, model_prob, edge, submitted_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (order_id, ticker, side, price, contracts, model_prob, edge,
                 datetime.now(timezone.utc).isoformat()),
            )
