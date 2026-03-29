"""Feature engineering pipeline for ML models.

Extracts structured features from market data, weather forecasts, sports
ratings, orderbook snapshots, and (optionally) AI/LLM-generated signals.

All features are returned as flat dicts ready for pandas / sklearn.
"""

import math
import re
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.features")


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_market_features(market: dict) -> dict:
    """Extract base market features from an enriched market dict.

    These are available for every market regardless of category.
    """
    yes_bid = market.get("yes_bid", 0) or 0
    no_bid = market.get("no_bid", 0) or 0
    yes_ask = market.get("yes_ask", 0) or 0
    no_ask = market.get("no_ask", 0) or 0
    volume = market.get("volume", 0) or 0
    oi = market.get("open_interest", 0) or 0
    hours = market.get("hours_to_close", 0) or 0

    mid = (yes_bid + yes_ask) / 2 if (yes_bid + yes_ask) > 0 else 0
    spread = market.get("spread", yes_ask - yes_bid if yes_ask > yes_bid else 0)

    return {
        # Price features
        "yes_bid": yes_bid,
        "no_bid": no_bid,
        "yes_ask": yes_ask,
        "no_ask": no_ask,
        "mid_price": mid,
        "spread": spread,
        "spread_pct": spread / mid if mid > 0 else 0,

        # Volume / liquidity
        "volume": volume,
        "open_interest": oi,
        "vol_oi_ratio": volume / oi if oi > 0 else 0,
        "log_volume": math.log1p(volume),

        # Orderbook imbalance
        "ob_imbalance": market.get("ob_imbalance", 0) or 0,

        # Time features
        "hours_to_close": hours,
        "log_hours_to_close": math.log1p(hours),
        "days_to_close": hours / 24.0,
        "is_same_day": 1 if hours < 24 else 0,
        "is_last_hour": 1 if hours < 1 else 0,

        # Price-derived
        "price_from_50": abs(mid - 0.50),
        "is_favorite": 1 if yes_bid > 0.60 else 0,
        "is_longshot": 1 if yes_bid < 0.30 else 0,
    }


def extract_weather_features(market: dict, weather_data: Optional[dict] = None) -> dict:
    """Extract weather-specific features.

    Args:
        market: enriched market dict
        weather_data: output from WeatherPredictor.compute_probability()
    """
    features = {"has_weather_signal": 0}

    if weather_data is None:
        return features

    features.update({
        "has_weather_signal": 1,
        "wx_forecast_high": weather_data.get("forecast_high", 0),
        "wx_threshold": weather_data.get("threshold", 0),
        "wx_z_score": weather_data.get("z_score", 0),
        "wx_std_dev": weather_data.get("std_dev", 0),
        "wx_hours_ahead": weather_data.get("hours_ahead", 0),
        "wx_model_prob": weather_data.get("probability", 0),
        "wx_forecast_minus_strike": (
            weather_data.get("forecast_high", 0) - weather_data.get("threshold", 0)
        ),
    })

    # Season encoding
    season = weather_data.get("season", "")
    for s in ("winter", "spring", "summer", "fall"):
        features[f"wx_season_{s}"] = 1 if season == s else 0

    return features


def extract_sports_features(market: dict, sports_data: Optional[dict] = None) -> dict:
    """Extract sports-specific features."""
    features = {"has_sports_signal": 0}

    if sports_data is None:
        return features

    features.update({
        "has_sports_signal": 1,
        "sp_model_prob": sports_data.get("model_prob", 0),
        "sp_home_rating": sports_data.get("home_rating", 0),
        "sp_away_rating": sports_data.get("away_rating", 0),
        "sp_rating_diff": sports_data.get("rating_diff", 0),
    })

    # Sport type encoding
    source = sports_data.get("model_source", "")
    for sport in ("nba", "mlb", "nhl"):
        features[f"sp_is_{sport}"] = 1 if sport in source.lower() else 0

    return features


def extract_historical_features(
    ticker: str,
    db_path: Optional[str] = None,
    lookback_hours: int = 48,
) -> dict:
    """Extract features from recent price history for a ticker."""
    features = {
        "hist_price_mean": 0,
        "hist_price_std": 0,
        "hist_price_trend": 0,
        "hist_volume_mean": 0,
        "hist_num_snapshots": 0,
    }

    try:
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT yes_bid_dollars, volume, snapshot_ts
                   FROM market_snapshots
                   WHERE ticker = ?
                   AND snapshot_ts >= datetime('now', ?)
                   ORDER BY snapshot_ts ASC""",
                (ticker, f"-{lookback_hours} hours"),
            ).fetchall()

        if len(rows) < 2:
            return features

        prices = [r["yes_bid_dollars"] for r in rows if r["yes_bid_dollars"]]
        volumes = [r["volume"] for r in rows if r["volume"]]

        if prices:
            arr = np.array(prices)
            features["hist_price_mean"] = float(np.mean(arr))
            features["hist_price_std"] = float(np.std(arr))
            # Trend: slope of linear fit normalized by mean
            if len(arr) >= 3:
                x = np.arange(len(arr), dtype=float)
                slope = np.polyfit(x, arr, 1)[0]
                features["hist_price_trend"] = float(slope)

        if volumes:
            features["hist_volume_mean"] = float(np.mean(volumes))

        features["hist_num_snapshots"] = len(rows)

    except Exception as e:
        logger.debug(f"Historical feature extraction failed for {ticker}: {e}")

    return features


def extract_microstructure_features(
    ticker: str,
    db_path: Optional[str] = None,
) -> dict:
    """Extract orderbook microstructure features.

    Uses recent orderbook snapshots and trades to compute:
    - Bid/ask depth ratio (buying vs selling pressure)
    - Recent trade flow direction (net buyer vs seller initiated)
    - Spread dynamics (widening = uncertainty, narrowing = consensus)
    - Depth at best levels
    """
    features = {
        "micro_bid_depth": 0,
        "micro_ask_depth": 0,
        "micro_depth_ratio": 0.5,  # 0.5 = balanced
        "micro_trade_flow": 0,     # positive = net buying
        "micro_spread_change": 0,
        "micro_best_bid_size": 0,
        "micro_best_ask_size": 0,
        "has_micro_signal": 0,
    }

    try:
        with get_db(db_path) as conn:
            # Get latest orderbook snapshot
            ob_rows = conn.execute(
                """SELECT side, price_dollars, quantity_fp
                   FROM orderbook_snapshots
                   WHERE ticker = ?
                   AND snapshot_ts = (
                       SELECT MAX(snapshot_ts) FROM orderbook_snapshots WHERE ticker = ?
                   )""",
                (ticker, ticker),
            ).fetchall()

            if ob_rows:
                bid_depth = sum(r["quantity_fp"] or 0 for r in ob_rows if r["side"] == "yes")
                ask_depth = sum(r["quantity_fp"] or 0 for r in ob_rows if r["side"] == "no")
                total_depth = bid_depth + ask_depth

                features["micro_bid_depth"] = bid_depth
                features["micro_ask_depth"] = ask_depth
                features["micro_depth_ratio"] = (
                    bid_depth / total_depth if total_depth > 0 else 0.5
                )

                # Best bid/ask sizes
                bid_levels = [r for r in ob_rows if r["side"] == "yes"]
                ask_levels = [r for r in ob_rows if r["side"] == "no"]
                if bid_levels:
                    features["micro_best_bid_size"] = max(r["quantity_fp"] or 0 for r in bid_levels)
                if ask_levels:
                    features["micro_best_ask_size"] = max(r["quantity_fp"] or 0 for r in ask_levels)

                features["has_micro_signal"] = 1

            # Recent trade flow (last hour)
            trades = conn.execute(
                """SELECT taker_side, count
                   FROM historical_trades
                   WHERE ticker = ?
                   AND timestamp >= DATETIME('now', '-1 hour')""",
                (ticker,),
            ).fetchall()

            if trades:
                buy_volume = sum(
                    (r["count"] or 1) for r in trades if r["taker_side"] == "yes"
                )
                sell_volume = sum(
                    (r["count"] or 1) for r in trades if r["taker_side"] == "no"
                )
                total_flow = buy_volume + sell_volume
                if total_flow > 0:
                    features["micro_trade_flow"] = (buy_volume - sell_volume) / total_flow

            # Spread change (compare last two snapshots)
            spread_rows = conn.execute(
                """SELECT yes_bid_dollars, yes_ask_dollars, snapshot_ts
                   FROM market_snapshots
                   WHERE ticker = ?
                   ORDER BY snapshot_ts DESC LIMIT 2""",
                (ticker,),
            ).fetchall()

            if len(spread_rows) >= 2:
                curr_spread = (spread_rows[0]["yes_ask_dollars"] or 0) - (spread_rows[0]["yes_bid_dollars"] or 0)
                prev_spread = (spread_rows[1]["yes_ask_dollars"] or 0) - (spread_rows[1]["yes_bid_dollars"] or 0)
                features["micro_spread_change"] = curr_spread - prev_spread

    except Exception as e:
        logger.debug(f"Microstructure feature extraction failed for {ticker}: {e}")

    return features


def extract_ai_signal_features(ai_signals: Optional[dict] = None) -> dict:
    """Extract features from AI/LLM-generated signals.

    This is the integration point for Claude API or other LLM analysis.
    The ai_signals dict can contain any of:
        - sentiment: float [-1, 1] from news/social analysis
        - confidence: float [0, 1] model's self-assessed confidence
        - probability: float [0, 1] LLM's probability estimate
        - reasoning_score: float [0, 1] quality of reasoning chain
        - news_volume: int number of relevant news items found
        - event_novelty: float [0, 1] how unusual/unprecedented the event is

    All features default to 0 (neutral) when no AI signal is available,
    so ML models trained without AI data still work when AI is added later.
    """
    features = {"has_ai_signal": 0}

    if ai_signals is None:
        return features

    features.update({
        "has_ai_signal": 1,
        "ai_sentiment": ai_signals.get("sentiment", 0),
        "ai_confidence": ai_signals.get("confidence", 0),
        "ai_probability": ai_signals.get("probability", 0),
        "ai_reasoning_score": ai_signals.get("reasoning_score", 0),
        "ai_news_volume": ai_signals.get("news_volume", 0),
        "ai_event_novelty": ai_signals.get("event_novelty", 0),
    })

    return features


# ---------------------------------------------------------------------------
# Combined feature vector
# ---------------------------------------------------------------------------

def build_feature_vector(
    market: dict,
    weather_data: Optional[dict] = None,
    sports_data: Optional[dict] = None,
    ai_signals: Optional[dict] = None,
    db_path: Optional[str] = None,
    include_historical: bool = True,
) -> dict:
    """Build a complete feature vector for a single market.

    Merges all feature sources into one flat dict.
    """
    features = {}

    # Category one-hot
    category = market.get("category", "unknown")
    for cat in ("weather", "sports_games", "sports_props", "economics", "crypto"):
        features[f"cat_{cat}"] = 1 if category == cat else 0

    # Core market features
    features.update(extract_market_features(market))

    # Domain-specific
    features.update(extract_weather_features(market, weather_data))
    features.update(extract_sports_features(market, sports_data))

    # Historical price action
    if include_historical:
        features.update(
            extract_historical_features(market.get("ticker", ""), db_path)
        )

    # Microstructure features (orderbook + trade flow)
    if include_historical:
        features.update(
            extract_microstructure_features(market.get("ticker", ""), db_path)
        )

    # AI signals (defaults to zeros if not provided)
    features.update(extract_ai_signal_features(ai_signals))

    return features


def get_feature_names() -> list[str]:
    """Return the ordered list of all feature names.

    Useful for ensuring consistent column ordering in DataFrames.
    """
    # Build a dummy feature vector to get all keys
    dummy_market = {
        "yes_bid": 0, "no_bid": 0, "yes_ask": 0, "no_ask": 0,
        "volume": 0, "open_interest": 0, "hours_to_close": 0,
        "spread": 0, "ob_imbalance": 0, "category": "weather",
        "ticker": "DUMMY",
    }
    features = build_feature_vector(
        dummy_market,
        weather_data={"forecast_high": 0, "threshold": 0, "z_score": 0,
                       "std_dev": 0, "hours_ahead": 0, "probability": 0,
                       "season": "summer"},
        sports_data={"model_prob": 0, "home_rating": 0, "away_rating": 0,
                      "rating_diff": 0, "model_source": "nba"},
        ai_signals={"sentiment": 0, "confidence": 0, "probability": 0,
                     "reasoning_score": 0, "news_volume": 0, "event_novelty": 0},
        include_historical=False,
    )
    # Add historical features manually (they won't appear from dummy)
    hist_keys = [
        "hist_price_mean", "hist_price_std", "hist_price_trend",
        "hist_volume_mean", "hist_num_snapshots",
    ]
    for k in hist_keys:
        if k not in features:
            features[k] = 0

    return sorted(features.keys())


# ---------------------------------------------------------------------------
# Training data builder
# ---------------------------------------------------------------------------

def build_training_dataset(
    db_path: Optional[str] = None,
    min_volume: float = 50,
) -> tuple[list[dict], list[int]]:
    """Build feature matrix + labels from historical settled markets.

    Returns:
        (features_list, labels) where each entry in features_list is a
        feature dict and labels[i] is 1 if market resolved YES, 0 for NO.
    """
    with get_db(db_path) as conn:
        rows = conn.execute(
            """SELECT ticker, title, series_ticker, event_ticker, category,
                      result, yes_price_at_close, volume, close_time
               FROM historical_markets
               WHERE result IN ('yes', 'no')
               AND yes_price_at_close IS NOT NULL
               AND yes_price_at_close > 0.01
               AND yes_price_at_close < 0.99
               AND volume >= ?""",
            (min_volume,),
        ).fetchall()

    if not rows:
        logger.warning("No historical data for training dataset")
        return [], []

    features_list = []
    labels = []

    for row in rows:
        price = row["yes_price_at_close"]
        category = _infer_category(row["series_ticker"] or "", row["category"] or "")

        # Build a synthetic market dict from historical data
        market = {
            "ticker": row["ticker"],
            "title": row["title"],
            "series": row["series_ticker"] or "",
            "category": category,
            "yes_bid": price,
            "no_bid": 1.0 - price,
            "yes_ask": price + 0.01,
            "no_ask": (1.0 - price) + 0.01,
            "volume": row["volume"] or 0,
            "open_interest": 0,
            "hours_to_close": 0,
            "spread": 0.01,
            "ob_imbalance": 0,
        }

        features = build_feature_vector(
            market, include_historical=False,
        )
        features_list.append(features)
        labels.append(1 if row["result"] == "yes" else 0)

    logger.info(f"Built training dataset: {len(features_list)} samples, "
                f"{sum(labels)} YES / {len(labels) - sum(labels)} NO")
    return features_list, labels


def _infer_category(series_ticker: str, category_hint: str) -> str:
    """Infer market category from series ticker."""
    s = series_ticker.upper()
    if "HIGH" in s or "LOW" in s or "TEMP" in s:
        return "weather"
    if "NBA" in s or "MLB" in s or "NHL" in s or "NFL" in s:
        if "SPREAD" in s or "TOTAL" in s:
            return "sports_props"
        return "sports_games"
    if any(k in s for k in ("CPI", "GDP", "UNEMPLOYMENT", "NONFARM", "FED")):
        return "economics"
    if any(k in s for k in ("BTC", "ETH", "CRYPTO")):
        return "crypto"
    if "SP500" in s:
        return "economics"
    return category_hint or "other"
