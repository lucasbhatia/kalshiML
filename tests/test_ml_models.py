"""Tests for ML models, feature engineering, model evaluator, and model selector."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.models.features import (
    extract_market_features,
    extract_weather_features,
    extract_sports_features,
    extract_ai_signal_features,
    build_feature_vector,
    get_feature_names,
)
from src.models.ml_models import (
    LogisticPredictor,
    RidgePredictor,
    XGBoostPredictor,
    LightGBMPredictor,
    RandomForestPredictor,
    StackingEnsemblePredictor,
    get_model,
    get_all_models,
    ALL_MODELS,
)
from src.models.model_evaluator import (
    evaluate_model,
    compare_models,
    _compute_metrics,
    _expected_calibration_error,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_data(n=200, seed=42):
    """Create synthetic training data for tests."""
    rng = np.random.RandomState(seed)

    # Features that correlate with outcome
    price = rng.uniform(0.3, 0.9, n)
    volume = rng.exponential(500, n)
    spread = rng.uniform(0.01, 0.10, n)

    # True probability depends on price (favorite-longshot bias)
    true_prob = price * 0.85 + rng.normal(0, 0.05, n)
    true_prob = np.clip(true_prob, 0.05, 0.95)
    y = (rng.random(n) < true_prob).astype(int)

    X = pd.DataFrame({
        "yes_bid": price,
        "no_bid": 1 - price,
        "spread": spread,
        "volume": volume,
        "log_volume": np.log1p(volume),
        "hours_to_close": rng.uniform(2, 200, n),
        "mid_price": price + spread / 2,
        "ob_imbalance": rng.uniform(-0.5, 0.5, n),
        "cat_weather": rng.binomial(1, 0.4, n),
        "cat_sports_games": rng.binomial(1, 0.3, n),
        "has_weather_signal": 0,
        "has_sports_signal": 0,
        "has_ai_signal": 0,
    })
    return X, y


SAMPLE_MARKET = {
    "ticker": "KXHIGHNY-26MAR30-T69",
    "title": "High temp > 69F in NYC on Mar 30",
    "category": "weather",
    "series": "KXHIGHNY",
    "yes_bid": 0.75,
    "no_bid": 0.22,
    "yes_ask": 0.78,
    "no_ask": 0.25,
    "volume": 500,
    "open_interest": 200,
    "hours_to_close": 48,
    "spread": 0.03,
    "ob_imbalance": 0.15,
    "strike": 69.0,
}


# ---------------------------------------------------------------------------
# Feature extraction tests
# ---------------------------------------------------------------------------

class TestMarketFeatures:
    def test_basic_extraction(self):
        features = extract_market_features(SAMPLE_MARKET)
        assert features["yes_bid"] == 0.75
        assert features["spread"] == 0.03
        assert features["volume"] == 500
        assert features["hours_to_close"] == 48
        assert features["is_favorite"] == 1
        assert features["is_longshot"] == 0

    def test_derived_features(self):
        features = extract_market_features(SAMPLE_MARKET)
        assert features["log_volume"] > 0
        assert features["days_to_close"] == 2.0
        assert features["is_same_day"] == 0
        assert features["vol_oi_ratio"] == 2.5

    def test_zero_price_handling(self):
        market = {**SAMPLE_MARKET, "yes_bid": 0, "yes_ask": 0, "no_bid": 0}
        features = extract_market_features(market)
        assert features["mid_price"] == 0
        assert features["spread_pct"] == 0


class TestWeatherFeatures:
    def test_with_data(self):
        weather = {
            "probability": 0.82,
            "forecast_high": 72.0,
            "threshold": 69.0,
            "z_score": -0.75,
            "std_dev": 4.0,
            "hours_ahead": 24,
            "season": "spring",
        }
        features = extract_weather_features(SAMPLE_MARKET, weather)
        assert features["has_weather_signal"] == 1
        assert features["wx_model_prob"] == 0.82
        assert features["wx_forecast_minus_strike"] == 3.0
        assert features["wx_season_spring"] == 1
        assert features["wx_season_winter"] == 0

    def test_without_data(self):
        features = extract_weather_features(SAMPLE_MARKET, None)
        assert features["has_weather_signal"] == 0


class TestSportsFeatures:
    def test_with_data(self):
        sports = {
            "model_prob": 0.65,
            "home_rating": 5.2,
            "away_rating": -1.3,
            "rating_diff": 6.5,
            "model_source": "nba_net_rating",
        }
        features = extract_sports_features(SAMPLE_MARKET, sports)
        assert features["has_sports_signal"] == 1
        assert features["sp_model_prob"] == 0.65
        assert features["sp_is_nba"] == 1

    def test_without_data(self):
        features = extract_sports_features(SAMPLE_MARKET, None)
        assert features["has_sports_signal"] == 0


class TestAIFeatures:
    def test_with_signals(self):
        ai = {
            "sentiment": 0.7,
            "confidence": 0.85,
            "probability": 0.78,
            "reasoning_score": 0.9,
            "news_volume": 5,
            "event_novelty": 0.3,
        }
        features = extract_ai_signal_features(ai)
        assert features["has_ai_signal"] == 1
        assert features["ai_probability"] == 0.78
        assert features["ai_sentiment"] == 0.7

    def test_without_signals(self):
        features = extract_ai_signal_features(None)
        assert features["has_ai_signal"] == 0
        assert features["ai_probability"] == 0

    def test_partial_signals(self):
        ai = {"probability": 0.6}
        features = extract_ai_signal_features(ai)
        assert features["has_ai_signal"] == 1
        assert features["ai_probability"] == 0.6
        assert features["ai_sentiment"] == 0  # default


class TestBuildFeatureVector:
    def test_all_sources(self):
        weather = {"probability": 0.8, "forecast_high": 70, "threshold": 69,
                    "z_score": -0.5, "std_dev": 3, "hours_ahead": 24, "season": "spring"}
        ai = {"probability": 0.75, "confidence": 0.8}
        features = build_feature_vector(
            SAMPLE_MARKET, weather_data=weather, ai_signals=ai,
            include_historical=False,
        )
        assert features["cat_weather"] == 1
        assert features["has_weather_signal"] == 1
        assert features["has_ai_signal"] == 1
        assert features["yes_bid"] == 0.75

    def test_feature_names_consistent(self):
        names = get_feature_names()
        assert len(names) > 20
        assert "yes_bid" in names
        assert "has_ai_signal" in names


# ---------------------------------------------------------------------------
# ML model tests
# ---------------------------------------------------------------------------

class TestLogisticPredictor:
    def test_fit_predict(self):
        X, y = _make_synthetic_data()
        model = LogisticPredictor()
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert len(probs) == len(y)
        assert all(0 <= p <= 1 for p in probs)

    def test_predict_single(self):
        X, y = _make_synthetic_data()
        model = LogisticPredictor()
        model.fit(X, y)
        features = dict(X.iloc[0])
        prob = model.predict_single(features)
        assert 0 <= prob <= 1


class TestRidgePredictor:
    def test_fit_predict(self):
        X, y = _make_synthetic_data()
        model = RidgePredictor()
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert len(probs) == len(y)
        assert all(0 <= p <= 1 for p in probs)


class TestXGBoostPredictor:
    def test_fit_predict(self):
        X, y = _make_synthetic_data()
        model = XGBoostPredictor(n_estimators=20, max_depth=3)
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert len(probs) == len(y)
        assert all(0 <= p <= 1 for p in probs)

    def test_feature_importance(self):
        X, y = _make_synthetic_data()
        model = XGBoostPredictor(n_estimators=20, max_depth=3)
        model.fit(X, y)
        imp = model.feature_importance()
        assert len(imp) > 0
        assert all(v >= 0 for v in imp.values())


class TestLightGBMPredictor:
    def test_fit_predict(self):
        X, y = _make_synthetic_data()
        model = LightGBMPredictor(n_estimators=20, max_depth=3)
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert len(probs) == len(y)
        assert all(0 <= p <= 1 for p in probs)


class TestRandomForestPredictor:
    def test_fit_predict(self):
        X, y = _make_synthetic_data()
        model = RandomForestPredictor(n_estimators=20, max_depth=4)
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert len(probs) == len(y)
        assert all(0 <= p <= 1 for p in probs)


class TestStackingEnsemble:
    def test_fit_predict(self):
        X, y = _make_synthetic_data(n=200)
        model = StackingEnsemblePredictor()
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert len(probs) == len(y)
        assert all(0 <= p <= 1 for p in probs)


class TestModelFactory:
    def test_get_model(self):
        for name in ALL_MODELS:
            model = get_model(name)
            assert model.get_name() == name

    def test_unknown_model(self):
        with pytest.raises(ValueError):
            get_model("nonexistent_model")


class TestModelPersistence:
    def test_save_load(self, tmp_path):
        X, y = _make_synthetic_data()
        model = LogisticPredictor()
        model.fit(X, y)

        path = str(tmp_path / "test_model.pkl")
        model.save(path)

        loaded = LogisticPredictor()
        assert loaded.load(path)
        assert loaded._fitted

        # Predictions should match
        orig_probs = model.predict_proba(X)
        loaded_probs = loaded.predict_proba(X)
        np.testing.assert_array_almost_equal(orig_probs, loaded_probs)


# ---------------------------------------------------------------------------
# Model evaluator tests
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_perfect_predictions(self):
        y_true = np.array([1, 0, 1, 0, 1])
        y_pred = np.array([0.99, 0.01, 0.99, 0.01, 0.99])
        metrics = _compute_metrics(y_true, y_pred)
        assert metrics["brier_score"] < 0.01
        assert metrics["auc"] > 0.99
        assert metrics["accuracy"] == 1.0

    def test_random_predictions(self):
        rng = np.random.RandomState(42)
        y_true = rng.binomial(1, 0.5, 100)
        y_pred = rng.uniform(0.3, 0.7, 100)
        metrics = _compute_metrics(y_true, y_pred)
        assert 0.15 < metrics["brier_score"] < 0.35
        assert 0.3 < metrics["auc"] < 0.7


class TestECE:
    def test_perfect_calibration(self):
        # If predicted = actual, ECE should be 0
        predicted = [0.1] * 10 + [0.9] * 10
        actual = [0] * 9 + [1] * 1 + [1] * 9 + [0] * 1
        ece = _expected_calibration_error(predicted, actual)
        assert ece < 0.15  # Not exactly 0 due to binning


class TestEvaluateModel:
    def test_evaluate_logistic(self):
        X, y = _make_synthetic_data(n=200)
        model = LogisticPredictor()
        result = evaluate_model(model, X, y, n_folds=3)
        assert "brier_score_mean" in result
        assert "log_loss_mean" in result
        assert "auc_mean" in result
        assert result["brier_score_mean"] < 0.30  # Should be decent


class TestCompareModels:
    def test_compare_two_models(self):
        X, y = _make_synthetic_data(n=200)
        result = compare_models(
            X, y, model_names=["logistic", "random_forest"], n_folds=3,
        )
        assert "rankings" in result
        assert "pairwise_tests" in result
        assert result["best_model"] in ("logistic", "random_forest")
        assert len(result["rankings"]) == 2


# ---------------------------------------------------------------------------
# Integration: ensemble with ML
# ---------------------------------------------------------------------------

class TestEnsembleMLIntegration:
    def test_score_market_without_ml(self):
        """Ensemble should work even without ML models loaded."""
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        # Don't load ML models — should still work with baseline
        scorer.baseline.base_rates = {"0.70-0.75": 0.68, "0.75-0.80": 0.74}
        scorer.baseline._fitted = True
        scorer._baseline_fitted = True

        result = scorer.score_market(SAMPLE_MARKET)
        assert result is not None
        assert "model_prob" in result
        assert "signals" in result
        assert "baseline" in result["signals"]

    def test_score_market_with_ai_signals(self):
        """Ensemble should incorporate AI signals when provided."""
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        scorer.baseline.base_rates = {"0.70-0.75": 0.68, "0.75-0.80": 0.74}
        scorer.baseline._fitted = True
        scorer._baseline_fitted = True

        ai = {"probability": 0.85, "confidence": 0.9, "sentiment": 0.5}
        result = scorer.score_market(SAMPLE_MARKET, ai_signals=ai)
        assert result is not None
        assert "ai" in result["signals"]
        assert result["signals"]["ai"]["prob"] == 0.85
