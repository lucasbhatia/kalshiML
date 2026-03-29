"""Phase 0.2 — Historical data backfill.

Pulls all settled historical markets, candlesticks, and trades.
Handles cursor-based pagination. Designed to be run once (idempotent).
"""

import time
from datetime import datetime, timezone
from typing import Optional

from src.utils.db import get_db
from src.utils.kalshi_client import KalshiClient
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.historical")


class HistoricalBackfill:
    def __init__(self, client: Optional[KalshiClient] = None):
        self.client = client or KalshiClient()

    def backfill_markets(self) -> int:
        """Pull all historical settled markets. Returns count of new markets stored."""
        logger.info("Starting historical markets backfill")
        count = 0
        cursor = None

        with get_db() as conn:
            while True:
                result = self.client.get_historical_markets(cursor=cursor, limit=200)
                markets = result.get("markets", [])
                if not markets:
                    break

                for m in markets:
                    ticker = m.get("ticker")
                    if not ticker:
                        continue

                    # Upsert — skip if already exists
                    existing = conn.execute(
                        "SELECT 1 FROM historical_markets WHERE ticker = ?", (ticker,)
                    ).fetchone()
                    if existing:
                        continue

                    conn.execute(
                        """INSERT INTO historical_markets (
                            ticker, title, series_ticker, event_ticker,
                            category, result, yes_price_at_close, volume,
                            close_time, settlement_time, created_time
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            ticker,
                            m.get("title"),
                            m.get("series_ticker"),
                            m.get("event_ticker"),
                            m.get("category"),
                            m.get("result"),
                            _to_float(m.get("last_price_dollars")),
                            _to_float(m.get("volume_fp")),
                            m.get("close_time"),
                            m.get("settlement_ts") or m.get("settlement_time"),
                            m.get("created_time"),
                        ),
                    )
                    count += 1

                cursor = result.get("cursor")
                if not cursor:
                    break
                if count % 1000 == 0:
                    logger.info(f"Historical markets progress: {count} new markets stored")

        logger.info(f"Historical markets backfill complete: {count} new markets")
        return count

    def backfill_trades(self, max_pages: Optional[int] = None) -> int:
        """Pull historical trades. Can be run incrementally."""
        logger.info("Starting historical trades backfill")
        count = 0
        page = 0
        cursor = None

        with get_db() as conn:
            while True:
                if max_pages and page >= max_pages:
                    break

                result = self.client.get_historical_trades(cursor=cursor, limit=200)
                trades = result.get("trades", [])
                if not trades:
                    break

                for t in trades:
                    ticker = t.get("ticker")
                    trade_id = t.get("trade_id")
                    if not ticker or not trade_id:
                        continue

                    try:
                        conn.execute(
                            """INSERT OR IGNORE INTO historical_trades (
                                ticker, trade_id, timestamp, price, count, taker_side
                            ) VALUES (?, ?, ?, ?, ?, ?)""",
                            (
                                ticker,
                                trade_id,
                                t.get("created_time"),
                                _to_float(t.get("yes_price_dollars") or t.get("yes_price")),
                                t.get("count"),
                                t.get("taker_side"),
                            ),
                        )
                        count += 1
                    except Exception:
                        pass  # Skip duplicates silently

                cursor = result.get("cursor")
                if not cursor:
                    break
                page += 1
                if count % 5000 == 0:
                    logger.info(f"Historical trades progress: {count} trades stored")

        logger.info(f"Historical trades backfill complete: {count} new trades")
        return count

    def backfill_candlesticks(self, batch_size: int = 50) -> int:
        """Pull candlestick data for historical markets that don't have any yet."""
        logger.info("Starting candlestick backfill")
        count = 0

        with get_db() as conn:
            # Get tickers that need candlestick data
            tickers = conn.execute(
                """SELECT h.ticker, h.series_ticker
                   FROM historical_markets h
                   LEFT JOIN candlesticks c ON h.ticker = c.ticker
                   WHERE c.ticker IS NULL AND h.series_ticker IS NOT NULL
                   LIMIT ?""",
                (batch_size,),
            ).fetchall()

        logger.info(f"Found {len(tickers)} markets needing candlestick data")

        for row in tickers:
            ticker = row["ticker"]
            series_ticker = row["series_ticker"]
            if not series_ticker:
                continue

            try:
                candles = self._fetch_all_candles(ticker, series_ticker)
                if candles:
                    with get_db() as conn:
                        for c in candles:
                            conn.execute(
                                """INSERT OR IGNORE INTO candlesticks
                                   (ticker, timestamp, open_price, high_price,
                                    low_price, close_price, volume)
                                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                                (
                                    ticker,
                                    c.get("end_period_ts"),
                                    _to_float(c.get("open")),
                                    _to_float(c.get("high")),
                                    _to_float(c.get("low")),
                                    _to_float(c.get("close")),
                                    _to_float(c.get("volume")),
                                ),
                            )
                    count += len(candles)
            except Exception as e:
                logger.warning(f"Failed to fetch candles for {ticker}: {e}")

            if count % 1000 == 0 and count > 0:
                logger.info(f"Candlestick progress: {count} candles stored")

        logger.info(f"Candlestick backfill complete: {count} new candles")
        return count

    def _fetch_all_candles(self, ticker: str, series_ticker: str) -> list:
        """Fetch all candlesticks for a market with pagination."""
        all_candles = []
        cursor = None

        while True:
            result = self.client.get_historical_candlesticks(
                ticker=ticker,
                series_ticker=series_ticker,
                period_interval=60,
                cursor=cursor,
                limit=1000,
            )
            candles = result.get("candlesticks", [])
            if not candles:
                break
            all_candles.extend(candles)
            cursor = result.get("cursor")
            if not cursor:
                break

        return all_candles

    def backfill_settled_markets(self, max_pages: Optional[int] = 500) -> int:
        """Pull recently settled markets from live API (post-cutoff).
        These are not available in the historical endpoint.
        """
        logger.info("Starting settled markets backfill (live API)")
        count = 0
        cursor = None
        page = 0

        while max_pages is None or page < max_pages:
            result = self.client.get_markets(status="settled", cursor=cursor, limit=200)
            markets = result.get("markets", [])
            if not markets:
                break

            with get_db() as conn:
                for m in markets:
                    ticker = m.get("ticker")
                    if not ticker:
                        continue
                    existing = conn.execute(
                        "SELECT 1 FROM historical_markets WHERE ticker = ?", (ticker,)
                    ).fetchone()
                    if existing:
                        continue

                    conn.execute(
                        """INSERT INTO historical_markets (
                            ticker, title, series_ticker, event_ticker,
                            category, result, yes_price_at_close, volume,
                            close_time, settlement_time, created_time
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            ticker,
                            m.get("title"),
                            m.get("series_ticker"),
                            m.get("event_ticker"),
                            m.get("category"),
                            m.get("result"),
                            _to_float(m.get("last_price_dollars")),
                            _to_float(m.get("volume_fp")),
                            m.get("close_time"),
                            m.get("settlement_ts"),
                            m.get("created_time"),
                        ),
                    )
                    count += 1

            cursor = result.get("cursor")
            if not cursor:
                break
            page += 1
            if count % 5000 == 0 and count > 0:
                logger.info(f"Settled markets progress: {count} new markets stored")

        logger.info(f"Settled markets backfill complete: {count} new markets")
        return count

    def run_full_backfill(self, max_trade_pages: Optional[int] = None):
        """Run the complete backfill pipeline."""
        logger.info("Starting full historical backfill")
        start = time.monotonic()

        market_count = self.backfill_markets()
        settled_count = self.backfill_settled_markets()
        trade_count = self.backfill_trades(max_pages=max_trade_pages)
        candle_count = self.backfill_candlesticks()

        elapsed = time.monotonic() - start
        logger.info(
            f"Full backfill complete: {market_count} hist + {settled_count} settled markets, "
            f"{trade_count} trades, {candle_count} candles in {elapsed:.1f}s"
        )
        return {
            "historical_markets": market_count,
            "settled_markets": settled_count,
            "trades": trade_count,
            "candles": candle_count,
            "elapsed_seconds": elapsed,
        }


def _to_float(val) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


if __name__ == "__main__":
    from src.utils.db import init_db

    init_db()
    backfill = HistoricalBackfill()
    backfill.run_full_backfill()
