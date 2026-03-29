"""Smart market scanner — targets tradeable single markets, skips parlays.

Focuses on high-volume series with genuine external signal opportunities:
- Sports: NBA, NHL, MLB (game outcomes, spreads, totals)
- Weather: KXHIGH series (daily temperature markets, NWS data edge)
- Economics: CPI, GDP, unemployment (data release edge)
- Crypto: BTC, ETH (price range markets)

Enriches each market with features for scoring.
"""

import time
from datetime import datetime, timezone, timedelta
from typing import Optional

from src.utils.db import get_db
from src.utils.kalshi_client import KalshiClient
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.scanner")

# High-value series to track — these have volume + potential external signal
TARGET_SERIES = {
    # Weather (NWS forecast edge)
    "weather": [
        "KXHIGHNY", "KXHIGHCHI", "KXHIGHLA", "KXHIGHHOU", "KXHIGHDAL",
        "KXHIGHDEN", "KXHIGHPHX", "KXHIGHATL", "KXHIGHSF", "KXHIGHAMI",
        "KXHIGHBOS", "KXHIGHSEA", "KXHIGHDC",
    ],
    # Sports (statistical model edge)
    "sports_games": [
        "KXNBAGAME", "KXNHLGAME", "KXMLBGAME",
    ],
    "sports_props": [
        "KXNBASPREAD", "KXNBATOTAL", "KXMLBTOTAL",
    ],
    # Economics (data release edge)
    "economics": [
        "KXCPI", "KXGDP", "KXUNEMPLOYMENT", "KXNONFARM", "KXFEDRATE",
        "KXSP500", "KXSP500D",
    ],
    # Crypto (on-chain + price model edge)
    "crypto": [
        "KXBTC", "KXBTCD", "KXETH", "KXETHD",
    ],
}


class MarketScanner:
    """Scans Kalshi for tradeable markets and enriches with features."""

    def __init__(self, client: Optional[KalshiClient] = None):
        self.client = client or KalshiClient()

    def scan_all_targets(self) -> list[dict]:
        """Pull all target series markets and enrich with features."""
        all_markets = []
        snapshot_ts = datetime.now(timezone.utc).isoformat()

        for category, series_list in TARGET_SERIES.items():
            for series in series_list:
                try:
                    markets = self._pull_series(series, category)
                    all_markets.extend(markets)
                except Exception as e:
                    logger.warning(f"Failed to pull {series}: {e}")

        logger.info(f"Scanned {len(all_markets)} target markets")

        # Store snapshots
        self._store_snapshots(all_markets, snapshot_ts)

        # Enrich with features
        enriched = [self._compute_features(m) for m in all_markets]

        # Store enriched data
        self._store_enriched(enriched, snapshot_ts)

        return enriched

    def _pull_series(self, series_ticker: str, category: str) -> list[dict]:
        """Pull all open markets for a series."""
        result = self.client.get_markets(
            status="open", series_ticker=series_ticker, limit=200
        )
        markets = result.get("markets", [])

        # Enrich each market with category and series info
        enriched = []
        for m in markets:
            m["_category"] = category
            m["_series"] = series_ticker

            yes_bid = _f(m.get("yes_bid_dollars"))
            volume = _f(m.get("volume_fp"))

            # Only include markets with some activity
            if yes_bid is not None and yes_bid > 0 and volume and volume > 0:
                enriched.append(m)

        return enriched

    def _compute_features(self, market: dict) -> dict:
        """Compute trading features for a single market."""
        now = datetime.now(timezone.utc)

        yes_bid = _f(market.get("yes_bid_dollars")) or 0
        yes_ask = _f(market.get("yes_ask_dollars")) or 0
        no_bid = _f(market.get("no_bid_dollars")) or 0
        no_ask = _f(market.get("no_ask_dollars")) or 0
        volume = _f(market.get("volume_fp")) or 0
        open_interest = _f(market.get("open_interest_fp")) or 0
        yes_bid_size = _f(market.get("yes_bid_size_fp")) or 0
        yes_ask_size = _f(market.get("yes_ask_size_fp")) or 0

        # Time to close
        close_time_str = market.get("close_time") or market.get("expected_expiration_time")
        hours_to_close = 999
        if close_time_str:
            try:
                close_time = datetime.fromisoformat(close_time_str.replace("Z", "+00:00"))
                hours_to_close = max(0, (close_time - now).total_seconds() / 3600)
            except Exception:
                pass

        # Spread
        spread = yes_ask - yes_bid if yes_ask > yes_bid else 0

        # Midpoint price
        mid_price = (yes_bid + yes_ask) / 2 if yes_ask > 0 else yes_bid

        # Orderbook imbalance: positive = more buying pressure
        total_size = yes_bid_size + yes_ask_size
        ob_imbalance = (yes_bid_size - yes_ask_size) / total_size if total_size > 0 else 0

        # Volume-to-OI ratio (turnover)
        vol_oi_ratio = volume / open_interest if open_interest > 0 else 0

        # Price extracted from title for weather markets
        strike = self._extract_strike(market.get("title", ""))

        return {
            "ticker": market.get("ticker"),
            "title": market.get("title"),
            "event_ticker": market.get("event_ticker"),
            "category": market["_category"],
            "series": market["_series"],
            "yes_bid": yes_bid,
            "yes_ask": yes_ask,
            "no_bid": no_bid,
            "no_ask": no_ask,
            "mid_price": mid_price,
            "spread": spread,
            "volume": volume,
            "open_interest": open_interest,
            "yes_bid_size": yes_bid_size,
            "yes_ask_size": yes_ask_size,
            "ob_imbalance": ob_imbalance,
            "vol_oi_ratio": vol_oi_ratio,
            "hours_to_close": hours_to_close,
            "close_time": close_time_str,
            "strike": strike,
        }

    def _extract_strike(self, title: str) -> Optional[float]:
        """Extract numeric strike from market title.
        E.g., 'Will the high temp in NYC be >69°' -> 69.0
        """
        import re
        # Match patterns like >69°, >69.5°, above 69, more than 3.5%
        patterns = [
            r"[>≥](\d+\.?\d*)°",
            r"above (\d+\.?\d*)°",
            r"more than (\d+\.?\d*)%",
            r"over (\d+\.?\d*)",
            r"above \$?(\d+[\d,]*\.?\d*)",
            r"below \$?(\d+[\d,]*\.?\d*)",
        ]
        for pat in patterns:
            match = re.search(pat, title, re.IGNORECASE)
            if match:
                try:
                    return float(match.group(1).replace(",", ""))
                except ValueError:
                    pass
        return None

    def _store_snapshots(self, markets: list[dict], snapshot_ts: str):
        """Store raw market data in snapshots table."""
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
                        m.get("ticker"), snapshot_ts, m.get("title"),
                        m["_series"], m.get("event_ticker"),
                        m["_category"], m.get("status"),
                        _f(m.get("yes_bid_dollars")), _f(m.get("no_bid_dollars")),
                        _f(m.get("yes_ask_dollars")), _f(m.get("no_ask_dollars")),
                        _f(m.get("yes_bid_size_fp")), _f(m.get("yes_ask_size_fp")),
                        _f(m.get("volume_fp")), _f(m.get("open_interest_fp")),
                        m.get("close_time"), m.get("created_time"),
                        m.get("expected_expiration_time"),
                    ),
                )

    def _store_enriched(self, markets: list[dict], snapshot_ts: str):
        """Store enriched market features in a dedicated table."""
        with get_db() as conn:
            # Create the table if it doesn't exist
            conn.execute("""
                CREATE TABLE IF NOT EXISTS market_features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    snapshot_ts DATETIME NOT NULL,
                    category TEXT,
                    series TEXT,
                    yes_bid REAL,
                    yes_ask REAL,
                    mid_price REAL,
                    spread REAL,
                    volume REAL,
                    open_interest REAL,
                    ob_imbalance REAL,
                    vol_oi_ratio REAL,
                    hours_to_close REAL,
                    strike REAL
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_mf_ticker_ts ON market_features(ticker, snapshot_ts)"
            )

            for m in markets:
                conn.execute(
                    """INSERT INTO market_features (
                        ticker, snapshot_ts, category, series,
                        yes_bid, yes_ask, mid_price, spread,
                        volume, open_interest, ob_imbalance,
                        vol_oi_ratio, hours_to_close, strike
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        m["ticker"], snapshot_ts, m["category"], m["series"],
                        m["yes_bid"], m["yes_ask"], m["mid_price"], m["spread"],
                        m["volume"], m["open_interest"], m["ob_imbalance"],
                        m["vol_oi_ratio"], m["hours_to_close"], m["strike"],
                    ),
                )

    def get_opportunities(self, min_volume: float = 50) -> list[dict]:
        """Get the latest enriched market data, sorted by opportunity score."""
        with get_db() as conn:
            rows = conn.execute(
                """SELECT * FROM market_features
                   WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM market_features)
                   AND volume >= ?
                   ORDER BY volume DESC""",
                (min_volume,),
            ).fetchall()
        return [dict(r) for r in rows]


def _f(val) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
