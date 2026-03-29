"""Smart order routing — decides maker vs taker, handles partial fills, tracks execution quality.

Decision logic:
- High edge (>10%): cross the spread (taker) for guaranteed fill
- Medium edge (5-10%): post as maker, monitor for fill
- Low edge (<5%): maker only, cancel if not filled quickly

Tracks:
- Fill rate per strategy
- Slippage (expected vs actual price)
- Latency (signal time -> order time -> fill time)
- Execution quality score
"""

import time
from datetime import datetime, timezone, timedelta
from typing import Optional

from src.utils.db import get_db
from src.utils.fee_calculator import maker_fee, taker_fee
from src.utils.logger import get_logger

logger = get_logger("kalshi.router")


# Edge thresholds for routing decisions
TAKER_EDGE_THRESHOLD = 0.10   # Cross spread if edge > 10%
MAKER_EDGE_THRESHOLD = 0.03   # Only post as maker below 10%
URGENT_HOURS_THRESHOLD = 4    # Use taker if < 4 hours to close


class SmartOrderRouter:
    """Decides execution strategy based on edge magnitude, urgency, and book depth."""

    def __init__(self):
        self._pending_orders: dict[str, dict] = {}

    def route_order(
        self,
        ticker: str,
        side: str,
        model_prob: float,
        market_price: float,
        edge: float,
        contracts: int,
        hours_to_close: float,
        orderbook_levels: Optional[list[dict]] = None,
    ) -> dict:
        """Decide how to execute an order.

        Returns:
            {
                strategy: "maker" | "taker" | "skip",
                price_cents: int,
                contracts: int,
                reason: str,
                expected_fee: float,
                expected_slippage: float,
            }
        """
        signal_ts = time.monotonic()

        if contracts <= 0 or edge <= 0:
            return {"strategy": "skip", "reason": "no edge or zero contracts"}

        # Compute fees for both strategies
        maker_cost = maker_fee(contracts, market_price)
        taker_cost = taker_fee(contracts, market_price)
        fee_diff = taker_cost - maker_cost

        # Estimate slippage from orderbook
        slippage = 0.0
        if orderbook_levels:
            slippage = self._estimate_slippage(orderbook_levels, contracts)

        # Decision logic
        if edge > TAKER_EDGE_THRESHOLD or hours_to_close < URGENT_HOURS_THRESHOLD:
            # High edge or urgent: cross the spread for guaranteed fill
            # Only if the extra fee doesn't eat the edge
            net_edge_taker = edge - (taker_cost / contracts) - slippage
            net_edge_maker = edge - (maker_cost / contracts)

            if net_edge_taker > MAKER_EDGE_THRESHOLD:
                price_cents = self._taker_price(side, market_price)
                return {
                    "strategy": "taker",
                    "price_cents": price_cents,
                    "contracts": contracts,
                    "reason": f"high edge ({edge:.3f}) or urgent ({hours_to_close:.1f}h)",
                    "expected_fee": taker_cost,
                    "expected_slippage": slippage,
                    "signal_ts": signal_ts,
                }

        # Medium/low edge: post as maker
        price_cents = int(round(market_price * 100))
        net_edge_maker = edge - (maker_cost / contracts)

        if net_edge_maker < MAKER_EDGE_THRESHOLD:
            return {"strategy": "skip", "reason": f"net edge too low after fees ({net_edge_maker:.3f})"}

        return {
            "strategy": "maker",
            "price_cents": price_cents,
            "contracts": contracts,
            "reason": f"maker at {price_cents}c, net edge {net_edge_maker:.3f}",
            "expected_fee": maker_cost,
            "expected_slippage": 0.0,
            "signal_ts": signal_ts,
        }

    def log_execution(
        self,
        ticker: str,
        strategy: str,
        side: str,
        intended_price: float,
        fill_price: Optional[float],
        contracts: int,
        signal_ts: float,
        order_ts: Optional[float] = None,
        fill_ts: Optional[float] = None,
        filled: bool = False,
        partial_fill: int = 0,
    ):
        """Log execution quality metrics to database."""
        now = datetime.now(timezone.utc).isoformat()
        order_latency_ms = (order_ts - signal_ts) * 1000 if order_ts else None
        fill_latency_ms = (fill_ts - signal_ts) * 1000 if fill_ts else None
        slippage = (fill_price - intended_price) if fill_price else None

        with get_db() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS execution_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME NOT NULL,
                    ticker TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    side TEXT NOT NULL,
                    intended_price REAL,
                    fill_price REAL,
                    contracts_intended INTEGER,
                    contracts_filled INTEGER,
                    filled INTEGER,
                    slippage REAL,
                    order_latency_ms REAL,
                    fill_latency_ms REAL,
                    signal_to_fill_ms REAL
                )
            """)
            conn.execute(
                """INSERT INTO execution_log
                   (timestamp, ticker, strategy, side, intended_price, fill_price,
                    contracts_intended, contracts_filled, filled, slippage,
                    order_latency_ms, fill_latency_ms, signal_to_fill_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (now, ticker, strategy, side, intended_price, fill_price,
                 contracts, partial_fill if partial_fill else (contracts if filled else 0),
                 1 if filled else 0, slippage, order_latency_ms,
                 fill_latency_ms, fill_latency_ms),
            )

    def get_execution_stats(self, days: int = 30) -> dict:
        """Get execution quality statistics."""
        with get_db() as conn:
            # Check if table exists
            tables = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='execution_log'"
            ).fetchone()
            if not tables:
                return {"total_orders": 0}

            stats = conn.execute(
                """SELECT
                    strategy,
                    COUNT(*) as total,
                    SUM(filled) as fills,
                    AVG(slippage) as avg_slippage,
                    AVG(order_latency_ms) as avg_order_latency,
                    AVG(signal_to_fill_ms) as avg_fill_latency
                FROM execution_log
                WHERE timestamp >= DATETIME('now', ?)
                GROUP BY strategy""",
                (f"-{days} days",),
            ).fetchall()

        result = {"by_strategy": {}}
        total_orders = 0
        total_fills = 0
        for row in stats:
            s = row["strategy"]
            total = row["total"]
            fills = row["fills"] or 0
            total_orders += total
            total_fills += fills
            result["by_strategy"][s] = {
                "total": total,
                "fills": fills,
                "fill_rate": fills / total if total > 0 else 0,
                "avg_slippage": row["avg_slippage"],
                "avg_order_latency_ms": row["avg_order_latency"],
                "avg_fill_latency_ms": row["avg_fill_latency"],
            }

        result["total_orders"] = total_orders
        result["total_fills"] = total_fills
        result["overall_fill_rate"] = total_fills / total_orders if total_orders > 0 else 0
        return result

    @staticmethod
    def _estimate_slippage(orderbook_levels: list[dict], contracts: int) -> float:
        """Estimate slippage from walking the orderbook."""
        if not orderbook_levels:
            return 0.02  # Default 2 cents if no book data

        best_price = orderbook_levels[0].get("price_dollars", 0)
        filled = 0
        total_cost = 0.0

        for level in orderbook_levels:
            if filled >= contracts:
                break
            price = level.get("price_dollars", 0)
            qty = int(level.get("quantity_fp", 0))
            take = min(qty, contracts - filled)
            filled += take
            total_cost += take * price

        if filled == 0:
            return 0.02

        vwap = total_cost / filled
        return max(0, vwap - best_price)

    @staticmethod
    def _taker_price(side: str, market_price: float) -> int:
        """Compute aggressive taker price (cross the spread)."""
        if side == "yes":
            # Buy YES: pay 1 cent above the bid to lift the ask
            return min(99, int(round(market_price * 100)) + 1)
        else:
            return min(99, int(round(market_price * 100)) + 1)
