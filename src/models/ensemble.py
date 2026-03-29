"""Ensemble signal generator — combines domain models + ML models + AI signals.

Phase 0: Baseline price-bucket model only.
Phase 1: + Weather (NWS) + Sports (NBA/MLB/NHL) domain models.
Phase 2: + ML models (Ridge, XGBoost, LightGBM, Stacking) auto-selected per category.
Phase 3: + AI/LLM signals (sentiment, news analysis, probability estimates).

The ensemble combines:
  - Domain models (weather forecasts, sports ratings) → weighted by reliability
  - ML models (best per category from ModelSelector) → weighted by evaluation score
  - AI signals (optional) → weighted by confidence
"""

from typing import Optional

from src.models.baseline import FavoriteLongshotModel
from src.models.features import build_feature_vector
from src.data.weather import WeatherPredictor
from src.data.sports import SportsPredictor
from src.utils.fee_calculator import maker_fee, expected_value
from src.utils.logger import get_logger

logger = get_logger("kalshi.ensemble")


class EnsembleScorer:
    """Combines signals from domain models, ML models, and AI into a trading decision."""

    def __init__(self):
        # Domain models (Phase 0-1)
        self.baseline = FavoriteLongshotModel(bucket_width=0.05)
        self.weather = WeatherPredictor()
        self.sports = SportsPredictor()
        self._baseline_fitted = False
        self._sports_loaded = False

        # ML models (Phase 2) — loaded lazily
        self._ml_selector = None
        self._ml_ready = False

        # Dynamic ML weight from evaluation (default to 0.5 if unknown)
        self._ml_weight_override: Optional[float] = None
        self._ml_brier: Optional[float] = None

        # AI signal generator (Phase 3)
        self._ai_generator = None
        self._ai_ready = False

    def fit_baseline(self, db_path: Optional[str] = None):
        """Fit the baseline model on historical data."""
        self.baseline.fit(db_path)
        self._baseline_fitted = self.baseline._fitted

    def load_sports(self):
        """Load sports team ratings from public APIs."""
        try:
            results = self.sports.load_all()
            self._sports_loaded = any(results.values())
            logger.info(f"Sports models loaded: {results}")
        except Exception as e:
            logger.warning(f"Failed to load sports models: {e}")

    def load_ml_models(self):
        """Load pre-trained ML models from ModelSelector."""
        try:
            from src.models.model_selector import ModelSelector
            self._ml_selector = ModelSelector()
            self._ml_ready = self._ml_selector.load()
            if self._ml_ready:
                logger.info(f"ML models loaded: {self._ml_selector.summary()}")
                self._load_ml_weight()
            else:
                logger.info("No pre-trained ML models found. Run train_models.py first.")
        except Exception as e:
            logger.warning(f"Failed to load ML models: {e}")
            self._ml_ready = False

    def load_ai_signals(self, model: Optional[str] = None):
        """Initialize the AI signal generator."""
        try:
            from src.data.ai_signals import AISignalGenerator
            self._ai_generator = AISignalGenerator(
                model=model or "claude-sonnet-4-20250514",
            )
            self._ai_ready = self._ai_generator.is_available
            if self._ai_ready:
                logger.info("AI signal generator loaded")
            else:
                logger.info("AI signals unavailable (no ANTHROPIC_API_KEY)")
        except Exception as e:
            logger.warning(f"Failed to load AI signal generator: {e}")
            self._ai_ready = False

    def _load_ml_weight(self):
        """Compute ML model weight from saved evaluation scores.

        Uses inverse Brier score to set weight:
          - Brier < 0.15 (excellent) -> weight 0.8
          - Brier ~ 0.20 (good) -> weight 0.6
          - Brier ~ 0.25 (baseline) -> weight 0.3
          - Brier > 0.30 (poor) -> weight 0.1
        """
        import json
        from pathlib import Path
        report_path = Path(__file__).parent.parent.parent / "reports" / "model_report_overall_latest.json"
        if not report_path.exists():
            return

        try:
            with open(report_path) as f:
                report = json.load(f)
            best_brier = None
            for r in report.get("rankings", []):
                if r["model"] == report.get("recommendation", {}).get("recommended_model"):
                    best_brier = r.get("brier_mean")
                    break

            if best_brier is not None:
                self._ml_brier = best_brier
                # Map Brier score to weight: lower Brier = higher weight
                # Linear interpolation: Brier 0.10 -> 0.85, Brier 0.30 -> 0.15
                weight = max(0.10, min(0.85, 1.0 - 2.5 * best_brier))
                self._ml_weight_override = weight
                logger.info(
                    f"Dynamic ML weight: {weight:.2f} (Brier={best_brier:.4f})"
                )
        except Exception as e:
            logger.debug(f"Could not load ML weight from report: {e}")

    def get_ml_weight(self, n_other_signals: int) -> float:
        """Get the ML model weight, considering evaluation score and signal count.

        If we have an evaluation-based weight, scale it based on how many
        other signals are available (more signals = ML is supplementary).
        """
        if self._ml_weight_override is not None:
            base = self._ml_weight_override
        else:
            base = 0.5  # default if no evaluation data

        # Scale down if many other signals, up if ML is primary
        if n_other_signals >= 2:
            return base * 0.7  # supplementary
        elif n_other_signals == 0:
            return min(base * 1.3, 0.90)  # primary
        return base

    def score_market(
        self,
        market: dict,
        ai_signals: Optional[dict] = None,
    ) -> Optional[dict]:
        """Score a single market using all available models.

        Args:
            market: enriched market dict from MarketScanner
            ai_signals: optional AI/LLM-generated signal dict with keys:
                - sentiment: float [-1, 1]
                - confidence: float [0, 1]
                - probability: float [0, 1]
                - reasoning_score: float [0, 1]
                - news_volume: int
                - event_novelty: float [0, 1]

        Returns dict with:
            model_prob, yes_edge, no_edge, best_side, best_edge,
            signals, confidence, should_trade
        """
        category = market.get("category", "")
        yes_bid = market.get("yes_bid", 0)
        no_bid = market.get("no_bid", 0)

        signals = {}
        probs = []
        weights = []

        # --- Domain models (Phase 0-1) ---

        # 1. Baseline model (always available)
        if self._baseline_fitted and yes_bid > 0:
            baseline_prob = self.baseline.predict(yes_bid)
            if baseline_prob is not None:
                signals["baseline"] = {
                    "prob": baseline_prob,
                    "weight": 0.3,
                }
                probs.append(baseline_prob)
                weights.append(0.3)

        # 2. Weather model (for weather markets)
        weather_data = None
        if category == "weather":
            weather_data = self._score_weather(market)
            if weather_data:
                signals["weather"] = {
                    "prob": weather_data["probability"],
                    "weight": 0.7,
                    "forecast_high": weather_data["forecast_high"],
                    "threshold": weather_data["threshold"],
                    "z_score": weather_data["z_score"],
                }
                probs.append(weather_data["probability"])
                weights.append(0.7)

        # 3. Sports model (for game winner markets)
        sports_data = None
        if category == "sports_games" and self._sports_loaded:
            sports_data = self._score_sports(market)
            if sports_data:
                signals["sports"] = {
                    "prob": sports_data["model_prob"],
                    "weight": 0.7,
                    "source": sports_data.get("model_source"),
                }
                probs.append(sports_data["model_prob"])
                weights.append(0.7)

        # --- ML models (Phase 2) ---

        if self._ml_ready and self._ml_selector:
            features = build_feature_vector(
                market,
                weather_data=weather_data,
                sports_data=sports_data,
                ai_signals=ai_signals,
                include_historical=False,
            )
            ml_result = self._ml_selector.predict(market, features)
            if ml_result:
                # Dynamic weight from evaluation scores
                ml_weight = self.get_ml_weight(len(signals))
                signals["ml"] = {
                    "prob": ml_result["probability"],
                    "weight": ml_weight,
                    "model_name": ml_result["model_name"],
                    "category_model": ml_result["category_model"],
                }
                probs.append(ml_result["probability"])
                weights.append(ml_weight)

        # --- AI/LLM signals (Phase 3) ---

        # Auto-generate AI signals if generator is available and none provided
        if ai_signals is None and self._ai_ready and self._ai_generator:
            ai_signals = self._ai_generator.analyze_market(market)

        if ai_signals and ai_signals.get("probability"):
            ai_prob = ai_signals["probability"]
            ai_conf = ai_signals.get("confidence", 0.5)
            # Weight AI signal by its self-assessed confidence
            ai_weight = 0.3 + (0.5 * ai_conf)  # Range: 0.3 to 0.8
            signals["ai"] = {
                "prob": ai_prob,
                "weight": ai_weight,
                "confidence": ai_conf,
                "sentiment": ai_signals.get("sentiment", 0),
            }
            probs.append(ai_prob)
            weights.append(ai_weight)

        # --- Combine ---

        if not probs:
            return None

        # Weighted average of all signals
        total_weight = sum(weights)
        model_prob = sum(p * w for p, w in zip(probs, weights)) / total_weight

        # Compute edges
        yes_edge = model_prob - yes_bid if yes_bid > 0 else 0
        no_edge = (1.0 - model_prob) - no_bid if no_bid > 0 else 0

        # Determine best side
        if yes_edge > no_edge and yes_edge > 0:
            best_side = "yes"
            best_edge = yes_edge
            trade_price = yes_bid
        elif no_edge > 0:
            best_side = "no"
            best_edge = no_edge
            trade_price = no_bid
        else:
            best_side = "none"
            best_edge = 0
            trade_price = 0

        # Confidence assessment — more signal sources = higher confidence
        confidence = self._assess_confidence(signals, best_edge)

        # Net edge after fees
        if trade_price > 0 and best_edge > 0:
            fee_per_contract = maker_fee(1, trade_price)
            net_edge = best_edge - fee_per_contract
        else:
            net_edge = 0

        # Require higher edge for baseline-only signals (less reliable)
        has_strong_signal = any(
            k in signals for k in ("weather", "sports", "ml", "ai")
        )
        min_edge = 0.03 if has_strong_signal else 0.08
        should_trade = (
            net_edge >= min_edge
            and confidence in ("high", "medium")
            and market.get("volume", 0) >= 50
            and market.get("hours_to_close", 0) >= 2
            and market.get("spread", 1) < 0.15
        )

        return {
            "ticker": market.get("ticker"),
            "title": market.get("title"),
            "category": category,
            "model_prob": model_prob,
            "yes_bid": yes_bid,
            "no_bid": no_bid,
            "yes_edge": yes_edge,
            "no_edge": no_edge,
            "best_side": best_side,
            "best_edge": best_edge,
            "net_edge": net_edge,
            "trade_price": trade_price,
            "confidence": confidence,
            "should_trade": should_trade,
            "signals": signals,
            "volume": market.get("volume", 0),
            "hours_to_close": market.get("hours_to_close", 0),
        }

    def _assess_confidence(self, signals: dict, best_edge: float) -> str:
        """Assess confidence based on signal count and agreement."""
        n_signals = len(signals)
        signal_names = set(signals.keys())

        # Check if signals agree on direction (all > 0.5 or all < 0.5)
        probs = [s["prob"] for s in signals.values()]
        all_agree = all(p > 0.5 for p in probs) or all(p < 0.5 for p in probs)

        if n_signals >= 3 and all_agree and best_edge > 0.06:
            return "high"
        if n_signals >= 2 and best_edge > 0.10:
            return "high"
        if "ml" in signal_names and best_edge > 0.06:
            return "high" if n_signals >= 2 else "medium"
        if "sports" in signal_names and best_edge > 0.06:
            return "medium"
        if "weather" in signal_names and best_edge > 0.08:
            return "medium"
        if "ai" in signal_names and best_edge > 0.06:
            return "medium"
        if best_edge > 0.15:
            return "medium"
        return "low"

    def _score_weather(self, market: dict) -> Optional[dict]:
        """Score a weather market using NWS forecast data."""
        from src.data.weather import SERIES_TO_CITY

        series = market.get("series", "")
        city_code = SERIES_TO_CITY.get(series)
        if not city_code:
            return None

        strike = market.get("strike")
        if strike is None:
            return None

        # Parse target date from ticker
        import re
        ticker = market.get("ticker", "")
        match = re.search(r"-(\d{2})([A-Z]{3})(\d{1,2})-", ticker)
        if not match:
            return None

        year = 2000 + int(match.group(1))
        months = {
            "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
            "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
        }
        month = months.get(match.group(2))
        day = int(match.group(3))
        if not month:
            return None

        target_date = f"{year}-{month:02d}-{day:02d}"
        return self.weather.compute_probability(city_code, target_date, strike)

    def _score_sports(self, market: dict) -> Optional[dict]:
        """Score a sports game market using team ratings."""
        series = market.get("series", "")

        if series == "KXNBAGAME":
            scored = self.sports.nba.score_kalshi_markets([market])
        elif series == "KXMLBGAME":
            scored = self.sports.mlb.score_kalshi_markets([market])
        elif series == "KXNHLGAME":
            scored = self.sports.nhl.score_kalshi_markets([market])
        else:
            return None

        if scored:
            return scored[0]
        return None

    def score_all(
        self,
        markets: list[dict],
        ai_signals_map: Optional[dict[str, dict]] = None,
    ) -> list[dict]:
        """Score all markets and return sorted by edge.

        Args:
            markets: list of enriched market dicts
            ai_signals_map: optional {ticker: ai_signals_dict} for AI data
        """
        scored = []
        for m in markets:
            ticker = m.get("ticker", "")
            ai_sig = (ai_signals_map or {}).get(ticker)
            result = self.score_market(m, ai_signals=ai_sig)
            if result and result["best_edge"] > 0:
                scored.append(result)

        scored.sort(key=lambda x: x["net_edge"], reverse=True)
        return scored
