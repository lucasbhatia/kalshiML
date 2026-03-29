"""Correlation-aware position limits.

Detects correlated positions and enforces cluster-level exposure limits:
- Same city weather markets on the same day
- Same game sports props (spread + total + winner)
- Same event economics markets (CPI + related)

Clusters positions by shared risk factors and limits total exposure per cluster.
"""

import re
from datetime import datetime
from typing import Optional
from collections import defaultdict

from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.correlation")


# Cluster extraction patterns
WEATHER_PATTERN = re.compile(r"(KXHIGH\w+)-(\d{2}[A-Z]{3}\d{1,2})")
SPORTS_GAME_PATTERN = re.compile(r"(KX(?:NBA|MLB|NHL)(?:GAME|SPREAD|TOTAL))-(.+?)(?:-|$)")
ECON_PATTERN = re.compile(r"(KX(?:CPI|GDP|UNEMPLOYMENT|SP500|FED))")


def extract_cluster(ticker: str, category: str = "") -> str:
    """Extract the risk cluster for a ticker.

    Markets in the same cluster share an underlying risk factor.
    E.g., all KXHIGHNY-25MAR29-* markets cluster together (same city, same day).
    All NBA game + spread + total for the same matchup cluster together.
    """
    # Weather: cluster by city + date
    m = WEATHER_PATTERN.match(ticker)
    if m:
        return f"wx_{m.group(1)}_{m.group(2)}"

    # Sports: cluster by sport + event
    m = SPORTS_GAME_PATTERN.match(ticker)
    if m:
        return f"sp_{m.group(2)}"

    # Economics: cluster by indicator
    m = ECON_PATTERN.match(ticker)
    if m:
        return f"econ_{m.group(1)}"

    # Default: each ticker is its own cluster (independent)
    return f"ind_{ticker[:12]}"


class CorrelationManager:
    """Enforces cluster-level exposure limits."""

    def __init__(self, max_cluster_pct: float = 0.15, max_cluster_positions: int = 3):
        """
        Args:
            max_cluster_pct: maximum fraction of bankroll in any single cluster
            max_cluster_positions: maximum number of positions in a cluster
        """
        self.max_cluster_pct = max_cluster_pct
        self.max_cluster_positions = max_cluster_positions

    def check_position(
        self,
        ticker: str,
        category: str,
        bet_dollars: float,
        bankroll: float,
        db_path: Optional[str] = None,
    ) -> dict:
        """Check if a new position would violate cluster limits.

        Returns:
            {
                approved: bool,
                cluster: str,
                cluster_positions: int,
                cluster_exposure: float,
                cluster_limit: float,
                reason: str,
            }
        """
        cluster = extract_cluster(ticker, category)

        # Get existing open positions in the same cluster
        with get_db(db_path) as conn:
            positions = conn.execute(
                """SELECT ticker, entry_price, contracts
                   FROM paper_trades
                   WHERE settlement_result IS NULL"""
            ).fetchall()

        cluster_positions = 0
        cluster_exposure = 0.0
        cluster_tickers = []

        for pos in positions:
            pos_cluster = extract_cluster(pos["ticker"])
            if pos_cluster == cluster:
                cluster_positions += 1
                cluster_exposure += pos["entry_price"] * pos["contracts"]
                cluster_tickers.append(pos["ticker"])

        cluster_limit = bankroll * self.max_cluster_pct
        new_exposure = cluster_exposure + bet_dollars

        # Check position count
        if cluster_positions >= self.max_cluster_positions:
            return {
                "approved": False,
                "cluster": cluster,
                "cluster_positions": cluster_positions,
                "cluster_exposure": cluster_exposure,
                "cluster_limit": cluster_limit,
                "existing_tickers": cluster_tickers,
                "reason": f"Max {self.max_cluster_positions} positions in cluster '{cluster}' "
                          f"(have {cluster_positions})",
            }

        # Check exposure
        if new_exposure > cluster_limit:
            return {
                "approved": False,
                "cluster": cluster,
                "cluster_positions": cluster_positions,
                "cluster_exposure": cluster_exposure,
                "cluster_limit": cluster_limit,
                "existing_tickers": cluster_tickers,
                "reason": f"Cluster exposure ${new_exposure:.2f} > limit ${cluster_limit:.2f}",
            }

        return {
            "approved": True,
            "cluster": cluster,
            "cluster_positions": cluster_positions,
            "cluster_exposure": cluster_exposure,
            "cluster_limit": cluster_limit,
            "existing_tickers": cluster_tickers,
            "reason": "",
        }

    def get_cluster_summary(self, db_path: Optional[str] = None) -> dict:
        """Get current portfolio cluster exposure summary."""
        with get_db(db_path) as conn:
            positions = conn.execute(
                """SELECT ticker, entry_price, contracts, side, category
                   FROM paper_trades WHERE settlement_result IS NULL"""
            ).fetchall()

        clusters: dict[str, dict] = defaultdict(lambda: {
            "tickers": [], "exposure": 0.0, "positions": 0,
        })

        for pos in positions:
            cluster = extract_cluster(pos["ticker"], pos.get("category", ""))
            clusters[cluster]["tickers"].append(pos["ticker"])
            clusters[cluster]["exposure"] += pos["entry_price"] * pos["contracts"]
            clusters[cluster]["positions"] += 1

        return dict(clusters)
