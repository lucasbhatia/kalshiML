"""Phase 0.1 — Market data collector.

Runs every 15 minutes, pulls all active markets and orderbook depth
for qualifying markets, stores in SQLite.
"""

import time
from datetime import datetime, timezone
from typing import Optional

from src.utils.db import get_db
from src.utils.kalshi_client import KalshiClient
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.collector")


class MarketCollector:
    def __init__(self, client: Optional[KalshiClient] = None):
        self.client = client or KalshiClient()

    def collect_market_snapshots(self) -> int:
        """Pull all open markets and store snapshots. Returns count of markets stored."""
        snapshot_ts = datetime.now(timezone.utc).isoformat()
        markets = self.client.paginate(self.client.get_markets, status="open")
        logger.info(f"Fetched {len(markets)} open markets")

        count = 0
        with get_db() as conn:
            for m in markets:
                conn.execute(
                    """INSERT INTO market_snapshots (
                        ticker, snapshot_ts, title, series_ticker, event_ticker,
                        category, status, yes_bid_dollars, no_bid_dollars,
                        yes_ask_dollars, no_ask_dollars, yes_bid_size_fp,
                        yes_ask_size_fp, volume, open_interest, close_time,
                        created_time, settlement_time
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        m.get("ticker"),
                        snapshot_ts,
                        m.get("title"),
                        m.get("series_ticker"),
                        m.get("event_ticker"),
                        m.get("category"),
                        m.get("status"),
                        _to_float(m.get("yes_bid_dollars")),
                        _to_float(m.get("no_bid_dollars")),
                        _to_float(m.get("yes_ask_dollars")),
                        _to_float(m.get("no_ask_dollars")),
                        _to_float(m.get("yes_bid_size_fp")),
                        _to_float(m.get("yes_ask_size_fp")),
                        _to_float(m.get("volume_fp")),
                        _to_float(m.get("open_interest_fp")),
                        m.get("close_time"),
                        m.get("created_time"),
                        m.get("expected_expiration_time"),
                    ),
                )
                count += 1

        logger.info(f"Stored {count} market snapshots at {snapshot_ts}")
        return count

    def collect_orderbooks(self, min_volume: int = 100, price_range: tuple = (0.70, 0.92)) -> int:
        """Pull orderbook depth for markets matching filter criteria."""
        snapshot_ts = datetime.now(timezone.utc).isoformat()
        count = 0

        # Get qualifying markets from the latest snapshot
        with get_db() as conn:
            rows = conn.execute(
                """SELECT DISTINCT ticker, yes_bid_dollars, volume
                   FROM market_snapshots
                   WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM market_snapshots)
                   AND volume >= ?
                   AND yes_bid_dollars BETWEEN ? AND ?""",
                (min_volume, price_range[0], price_range[1]),
            ).fetchall()

        logger.info(f"Found {len(rows)} qualifying markets for orderbook collection")

        with get_db() as conn:
            for row in rows:
                ticker = row["ticker"]
                try:
                    ob = self.client.get_orderbook(ticker)
                    orderbook = ob.get("orderbook", {})

                    # Store YES side
                    for level in orderbook.get("yes", []):
                        conn.execute(
                            """INSERT INTO orderbook_snapshots
                               (ticker, snapshot_ts, side, price_dollars, quantity_fp)
                               VALUES (?, ?, ?, ?, ?)""",
                            (
                                ticker,
                                snapshot_ts,
                                "yes",
                                _to_float(level.get("price")),
                                level.get("quantity"),
                            ),
                        )

                    # Store NO side
                    for level in orderbook.get("no", []):
                        conn.execute(
                            """INSERT INTO orderbook_snapshots
                               (ticker, snapshot_ts, side, price_dollars, quantity_fp)
                               VALUES (?, ?, ?, ?, ?)""",
                            (
                                ticker,
                                snapshot_ts,
                                "no",
                                _to_float(level.get("price")),
                                level.get("quantity"),
                            ),
                        )

                    count += 1
                except Exception as e:
                    logger.warning(f"Failed to fetch orderbook for {ticker}: {e}")

        logger.info(f"Stored orderbooks for {count} markets at {snapshot_ts}")
        return count

    def run_collection_cycle(self):
        """Run a full collection cycle: snapshots + orderbooks."""
        logger.info("Starting collection cycle")
        start = time.monotonic()

        snap_count = self.collect_market_snapshots()
        ob_count = self.collect_orderbooks()

        elapsed = time.monotonic() - start
        logger.info(
            f"Collection cycle complete: {snap_count} snapshots, "
            f"{ob_count} orderbooks in {elapsed:.1f}s"
        )
        return {"snapshots": snap_count, "orderbooks": ob_count, "elapsed_seconds": elapsed}


def _to_float(val) -> Optional[float]:
    """Safely convert API value to float."""
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


if __name__ == "__main__":
    from src.utils.db import init_db

    init_db()
    collector = MarketCollector()
    collector.run_collection_cycle()
