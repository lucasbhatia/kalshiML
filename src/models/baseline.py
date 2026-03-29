"""Phase 0 — Favorite-longshot bias baseline strategy.

No ML. Uses historical base rates for contracts in price ranges
as the model probability. The strategy exploits the favorite-longshot
bias: people overbid favorites (YES at high prices), creating +EV
on the NO side. We also look for YES opportunities where the base
rate exceeds the market price.
"""

from typing import Optional

from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.baseline")


class FavoriteLongshotModel:
    """Model that uses historical base rates by price bucket as P_model."""

    def __init__(self, bucket_width: float = 0.05):
        self.bucket_width = bucket_width
        self.base_rates: dict[str, float] = {}
        self._fitted = False

    def fit(self, db_path: Optional[str] = None):
        """Compute historical base rates from settled markets grouped by price bucket."""
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT yes_price_at_close, result
                   FROM historical_markets
                   WHERE result IN ('yes', 'no')
                   AND yes_price_at_close IS NOT NULL"""
            ).fetchall()

        if not rows:
            logger.warning("No historical data to fit. Run backfill first.")
            return

        # Group by price bucket and compute win rates
        buckets: dict[str, list] = {}
        for row in rows:
            price = row["yes_price_at_close"]
            bucket = self._price_to_bucket(price)
            if bucket not in buckets:
                buckets[bucket] = []
            buckets[bucket].append(1 if row["result"] == "yes" else 0)

        for bucket, outcomes in buckets.items():
            n = len(outcomes)
            if n >= 10:  # Minimum sample size
                self.base_rates[bucket] = sum(outcomes) / n

        self._fitted = True
        logger.info(
            f"Fitted baseline model on {len(rows)} markets, "
            f"{len(self.base_rates)} price buckets with sufficient data"
        )

        # Log the base rates for inspection
        for bucket in sorted(self.base_rates.keys()):
            rate = self.base_rates[bucket]
            logger.info(f"  Bucket {bucket}: base rate = {rate:.3f}")

    def predict(self, market_price: float) -> Optional[float]:
        """Return the model probability (historical base rate) for a given market price."""
        if not self._fitted:
            logger.warning("Model not fitted. Call fit() first.")
            return None

        bucket = self._price_to_bucket(market_price)
        if bucket in self.base_rates:
            return self.base_rates[bucket]

        # Fallback: interpolate from nearest buckets
        return self._interpolate(market_price)

    def get_edge(self, market_price: float) -> Optional[float]:
        """Return the estimated edge (P_model - P_market)."""
        model_prob = self.predict(market_price)
        if model_prob is None:
            return None
        return model_prob - market_price

    def _price_to_bucket(self, price: float) -> str:
        """Convert a price to its bucket label (e.g., '0.70-0.75')."""
        lower = round((price // self.bucket_width) * self.bucket_width, 2)
        upper = round(lower + self.bucket_width, 2)
        return f"{lower:.2f}-{upper:.2f}"

    def _interpolate(self, price: float) -> Optional[float]:
        """Linear interpolation from nearest known buckets."""
        if not self.base_rates:
            return None

        # Find closest bucket centers
        bucket_centers = []
        for bucket_key, rate in self.base_rates.items():
            low, high = bucket_key.split("-")
            center = (float(low) + float(high)) / 2
            bucket_centers.append((center, rate))

        bucket_centers.sort(key=lambda x: abs(x[0] - price))

        if len(bucket_centers) >= 2:
            c1, r1 = bucket_centers[0]
            c2, r2 = bucket_centers[1]
            if c1 != c2:
                weight = (price - c1) / (c2 - c1)
                return r1 + weight * (r2 - r1)

        # Fall back to nearest bucket
        return bucket_centers[0][1] if bucket_centers else None

    def summary(self) -> dict:
        """Return model summary stats."""
        return {
            "fitted": self._fitted,
            "num_buckets": len(self.base_rates),
            "base_rates": dict(self.base_rates),
        }
