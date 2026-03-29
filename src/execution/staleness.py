"""Stale signal detection and line movement checks.

Before submitting any order, verify the edge hasn't evaporated:
1. Has the price moved toward our signal in the last 60 seconds?
2. Is there enough orderbook depth?
3. Would our order walk the book?
4. Are we already exposed to correlated markets?
"""

from datetime import datetime, timezone, timedelta
from typing import Optional

from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.staleness")


def check_staleness(
    ticker: str,
    side: str,
    target_price: float,
    max_move_cents: float = 0.03,
    db_path: Optional[str] = None,
) -> dict:
    """Check if a signal is stale (price has moved toward it recently).

    Returns dict with:
        is_stale: bool
        price_move: float (how much price moved in our direction)
        reason: str (if stale)
    """
    with get_db(db_path) as conn:
        # Get the two most recent snapshots for this ticker
        rows = conn.execute(
            """SELECT yes_bid_dollars, no_bid_dollars, snapshot_ts
               FROM market_snapshots
               WHERE ticker = ?
               ORDER BY snapshot_ts DESC LIMIT 2""",
            (ticker,),
        ).fetchall()

    if len(rows) < 2:
        return {"is_stale": False, "price_move": 0, "reason": ""}

    current = rows[0]
    previous = rows[1]

    if side == "yes":
        current_price = current["yes_bid_dollars"] or 0
        previous_price = previous["yes_bid_dollars"] or 0
        move = current_price - previous_price
    else:
        current_price = current["no_bid_dollars"] or 0
        previous_price = previous["no_bid_dollars"] or 0
        move = current_price - previous_price

    # If price moved toward our signal by more than threshold, it's stale
    if move > max_move_cents:
        return {
            "is_stale": True,
            "price_move": move,
            "reason": f"Price moved {move:.3f} toward signal since last snapshot",
        }

    return {"is_stale": False, "price_move": move, "reason": ""}


def check_correlation(
    ticker: str,
    category: str,
    max_correlated: int = 3,
    db_path: Optional[str] = None,
) -> dict:
    """Check if we already have too many positions in correlated markets.

    Weather markets for the same region/system are correlated.
    Sports markets for the same game are correlated.
    """
    with get_db(db_path) as conn:
        # Count open paper trades in the same category
        count = conn.execute(
            """SELECT COUNT(*) as c FROM paper_trades
               WHERE settlement_result IS NULL
               AND ticker LIKE ?""",
            (ticker[:8] + "%",),  # Same series prefix
        ).fetchone()["c"]

    is_correlated = count >= max_correlated
    return {
        "is_correlated": is_correlated,
        "existing_positions": count,
        "reason": f"Already have {count} open positions in same series" if is_correlated else "",
    }
