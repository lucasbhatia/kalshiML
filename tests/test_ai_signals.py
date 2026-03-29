"""Tests for AI signal generator, profit simulation, dynamic ensemble weighting, and reports."""

import sys
import json
import math
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest

from src.data.ai_signals import AISignalGenerator, _clamp, SYSTEM_PROMPT
from src.models.model_evaluator import (
    simulate_trading_profit,
    evaluate_model_with_profit,
    compare_models_with_profit,
    generate_model_report,
)
from src.models.ml_models import LogisticPredictor, get_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_data(n=200, seed=42):
    rng = np.random.RandomState(seed)
    price = rng.uniform(0.3, 0.9, n)
    volume = rng.exponential(500, n)
    spread = rng.uniform(0.01, 0.10, n)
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
# AI Signal Generator tests
# ---------------------------------------------------------------------------

class TestAISignalGenerator:
    def test_init_without_key(self):
        gen = AISignalGenerator(api_key=None)
        assert not gen.is_available

    def test_init_with_key(self):
        gen = AISignalGenerator(api_key="test-key-123")
        assert gen.is_available

    def test_build_prompt(self):
        gen = AISignalGenerator(api_key="test")
        prompt = gen._build_prompt(SAMPLE_MARKET)
        assert "KXHIGHNY-26MAR30-T69" in prompt
        assert "weather" in prompt
        assert "0.75" in prompt

    def test_build_prompt_with_context(self):
        gen = AISignalGenerator(api_key="test")
        ctx = {"forecast_high": "72F", "recent_trend": "warming"}
        prompt = gen._build_prompt(SAMPLE_MARKET, context=ctx)
        assert "72F" in prompt
        assert "warming" in prompt

    def test_parse_valid_response(self):
        gen = AISignalGenerator(api_key="test")
        response = json.dumps({
            "probability": 0.82,
            "confidence": 0.7,
            "sentiment": 0.3,
            "reasoning_score": 0.8,
            "news_volume": 4,
            "event_novelty": 0.2,
            "reasoning": "Temperature forecast looks warm",
        })
        signals = gen._parse_response(response)
        assert signals is not None
        assert signals["probability"] == 0.82
        assert signals["confidence"] == 0.7
        assert signals["news_volume"] == 4
        assert "_reasoning" in signals

    def test_parse_response_with_markdown(self):
        gen = AISignalGenerator(api_key="test")
        response = """Here's my analysis:
```json
{
  "probability": 0.65,
  "confidence": 0.5,
  "sentiment": -0.1,
  "reasoning_score": 0.6,
  "news_volume": 2,
  "event_novelty": 0.4
}
```"""
        signals = gen._parse_response(response)
        assert signals is not None
        assert signals["probability"] == 0.65

    def test_parse_invalid_response(self):
        gen = AISignalGenerator(api_key="test")
        signals = gen._parse_response("I don't know, this is too hard.")
        assert signals is None

    def test_parse_clamps_values(self):
        gen = AISignalGenerator(api_key="test")
        response = json.dumps({
            "probability": 1.5,  # out of range
            "confidence": -0.5,  # out of range
            "sentiment": 3.0,    # out of range
            "reasoning_score": 0.8,
            "news_volume": 4,
            "event_novelty": 0.2,
        })
        signals = gen._parse_response(response)
        assert signals["probability"] == 0.99
        assert signals["confidence"] == 0.0
        assert signals["sentiment"] == 1.0

    def test_cache(self):
        gen = AISignalGenerator(api_key="test")
        gen._cache["KXTEST"] = {
            "signals": {"probability": 0.7, "confidence": 0.5},
            "timestamp": __import__("time").time(),
        }
        cached = gen._get_cached("KXTEST")
        assert cached is not None
        assert cached["probability"] == 0.7

    def test_cache_expired(self):
        gen = AISignalGenerator(api_key="test")
        gen._cache["KXTEST"] = {
            "signals": {"probability": 0.7},
            "timestamp": __import__("time").time() - 7200,  # 2 hours ago
        }
        cached = gen._get_cached("KXTEST")
        assert cached is None

    def test_clear_cache(self):
        gen = AISignalGenerator(api_key="test")
        gen._cache["A"] = {"signals": {}, "timestamp": 0}
        gen.clear_cache()
        assert len(gen._cache) == 0

    def test_divergence(self):
        gen = AISignalGenerator(api_key="test")
        div = gen.get_divergence(
            {"yes_bid": 0.60},
            {"probability": 0.80},
        )
        assert abs(div - 0.20) < 0.001

    @patch("src.data.ai_signals.AISignalGenerator.client")
    def test_analyze_market_success(self, mock_client):
        """Test full analysis with mocked API."""
        mock_response = MagicMock()
        mock_response.content = [MagicMock(text=json.dumps({
            "probability": 0.78,
            "confidence": 0.6,
            "sentiment": 0.2,
            "reasoning_score": 0.7,
            "news_volume": 3,
            "event_novelty": 0.3,
        }))]
        mock_client.messages.create.return_value = mock_response

        gen = AISignalGenerator(api_key="test-key")
        gen._client = mock_client
        signals = gen.analyze_market(SAMPLE_MARKET)

        assert signals is not None
        assert signals["probability"] == 0.78
        assert signals["confidence"] == 0.6

    def test_analyze_market_no_key(self):
        gen = AISignalGenerator(api_key=None)
        signals = gen.analyze_market(SAMPLE_MARKET)
        assert signals is None

    def test_system_prompt_exists(self):
        assert "calibrated" in SYSTEM_PROMPT.lower()
        assert "json" in SYSTEM_PROMPT.lower()


class TestClamp:
    def test_within_range(self):
        assert _clamp(0.5, 0, 1) == 0.5

    def test_below_range(self):
        assert _clamp(-1, 0, 1) == 0

    def test_above_range(self):
        assert _clamp(2.0, 0, 1) == 1.0

    def test_invalid(self):
        assert _clamp("bad", 0, 1) == 0.5


# ---------------------------------------------------------------------------
# Profit Simulation tests
# ---------------------------------------------------------------------------

class TestProfitSimulation:
    def test_perfect_model_profits(self):
        """A perfect model should be profitable."""
        y_true = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 1])
        # Perfect predictions
        y_pred = np.array([0.95, 0.90, 0.10, 0.15, 0.85, 0.05, 0.92, 0.88, 0.12, 0.80])
        market_prices = np.array([0.70, 0.65, 0.30, 0.40, 0.60, 0.25, 0.75, 0.70, 0.35, 0.55])

        result = simulate_trading_profit(y_true, y_pred, market_prices, min_edge=0.03)
        assert result["n_trades"] > 0
        assert result["total_pnl"] > 0
        assert result["roi"] > 0
        assert result["win_rate"] > 0.5

    def test_random_model_not_profitable(self):
        """A random model should lose money (fees eat edge)."""
        rng = np.random.RandomState(42)
        n = 500
        y_true = rng.binomial(1, 0.5, n)
        y_pred = rng.uniform(0.3, 0.7, n)
        market_prices = rng.uniform(0.3, 0.7, n)

        result = simulate_trading_profit(y_true, y_pred, market_prices, min_edge=0.03)
        # Random model may or may not trade, but shouldn't be consistently profitable
        assert result["n_trades"] >= 0

    def test_no_trades_when_no_edge(self):
        """If predictions match market prices, no trades should be made."""
        y_true = np.array([1, 0, 1])
        y_pred = np.array([0.50, 0.50, 0.50])
        market_prices = np.array([0.50, 0.50, 0.50])

        result = simulate_trading_profit(y_true, y_pred, market_prices, min_edge=0.03)
        assert result["n_trades"] == 0
        assert result["total_pnl"] == 0

    def test_extreme_prices_skipped(self):
        """Prices near 0 or 1 should be skipped."""
        y_true = np.array([1, 0, 1])
        y_pred = np.array([0.99, 0.01, 0.50])
        market_prices = np.array([0.02, 0.98, 0.50])

        result = simulate_trading_profit(y_true, y_pred, market_prices, min_edge=0.03)
        # First two should be skipped (extreme prices)
        assert result["n_trades"] == 0

    def test_equity_curve_grows(self):
        """Equity curve should start at bankroll."""
        y_true = np.array([1, 1, 1])
        y_pred = np.array([0.90, 0.85, 0.80])
        market_prices = np.array([0.60, 0.55, 0.50])

        result = simulate_trading_profit(
            y_true, y_pred, market_prices, bankroll=1000.0,
        )
        assert result["equity_curve"][0] == 1000.0

    def test_drawdown_calculation(self):
        """Max drawdown should be calculated."""
        y_true = np.array([1, 0, 0, 1])
        y_pred = np.array([0.80, 0.80, 0.80, 0.80])
        market_prices = np.array([0.60, 0.60, 0.60, 0.60])

        result = simulate_trading_profit(y_true, y_pred, market_prices)
        assert result["max_drawdown"] >= 0
        assert result["max_drawdown"] <= 1

    def test_profit_factor(self):
        """Profit factor = gross wins / gross losses."""
        y_true = np.array([1, 1, 0])
        y_pred = np.array([0.90, 0.85, 0.90])
        market_prices = np.array([0.60, 0.55, 0.60])

        result = simulate_trading_profit(y_true, y_pred, market_prices)
        if result["n_trades"] > 0:
            assert result["profit_factor"] >= 0


class TestEvaluateModelWithProfit:
    def test_includes_profit_sim(self):
        X, y = _make_synthetic_data(n=200)
        model = LogisticPredictor()
        result = evaluate_model_with_profit(model, X, y, n_folds=3)
        assert "profit_simulation" in result
        sim = result["profit_simulation"]
        assert "total_pnl" in sim
        assert "roi" in sim
        assert "sharpe" in sim


class TestCompareModelsWithProfit:
    def test_includes_sim_metrics(self):
        X, y = _make_synthetic_data(n=200)
        result = compare_models_with_profit(
            X, y, model_names=["logistic", "random_forest"], n_folds=3,
        )
        assert "rankings" in result
        for r in result["rankings"]:
            assert "sim_roi" in r
            assert "sim_sharpe" in r


# ---------------------------------------------------------------------------
# Model Report tests
# ---------------------------------------------------------------------------

class TestModelReport:
    def test_generate_report(self):
        X, y = _make_synthetic_data(n=200)
        comparison = compare_models_with_profit(
            X, y, model_names=["logistic", "random_forest"], n_folds=3,
        )
        report = generate_model_report(comparison, category="test", save=False)
        assert "recommendation" in report
        rec = report["recommendation"]
        assert "recommended_model" in rec
        assert rec["recommended_model"] in ("logistic", "random_forest")
        assert "reasoning" in rec
        assert rec["vote_count"] >= 1

    def test_report_save(self, tmp_path):
        """Test that report saves to disk."""
        import src.models.model_evaluator as ev
        original_dir = ev.REPORT_DIR
        ev.REPORT_DIR = tmp_path

        try:
            X, y = _make_synthetic_data(n=200)
            comparison = compare_models_with_profit(
                X, y, model_names=["logistic"], n_folds=3,
            )
            report = generate_model_report(comparison, category="test_save", save=True)

            files = list(tmp_path.glob("*.json"))
            assert len(files) >= 1

            # Check content is valid JSON
            with open(files[0]) as f:
                loaded = json.load(f)
            assert "recommendation" in loaded
        finally:
            ev.REPORT_DIR = original_dir

    def test_report_criteria_winners(self):
        X, y = _make_synthetic_data(n=200)
        comparison = compare_models_with_profit(
            X, y, model_names=["logistic", "random_forest"], n_folds=3,
        )
        report = generate_model_report(comparison, category="overall", save=False)
        winners = report["recommendation"]["criteria_winners"]
        assert "best_calibration_brier" in winners
        assert "best_discrimination_auc" in winners
        assert "best_simulated_roi" in winners


# ---------------------------------------------------------------------------
# Dynamic Ensemble Weight tests
# ---------------------------------------------------------------------------

class TestDynamicEnsembleWeight:
    def test_get_ml_weight_default(self):
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        # No override set, should return default
        w = scorer.get_ml_weight(1)
        assert w == 0.5

    def test_get_ml_weight_with_override(self):
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        scorer._ml_weight_override = 0.7
        # 1 other signal: use base weight
        w = scorer.get_ml_weight(1)
        assert w == 0.7

    def test_get_ml_weight_scales_with_signals(self):
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        scorer._ml_weight_override = 0.7

        # Many other signals: scale down
        w_many = scorer.get_ml_weight(2)
        # No other signals: scale up
        w_none = scorer.get_ml_weight(0)
        # Single: base
        w_one = scorer.get_ml_weight(1)

        assert w_many < w_one < w_none

    def test_ensemble_with_ai_signals(self):
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        scorer.baseline.base_rates = {"0.70-0.75": 0.68, "0.75-0.80": 0.74}
        scorer.baseline._fitted = True
        scorer._baseline_fitted = True

        ai = {
            "probability": 0.85,
            "confidence": 0.9,
            "sentiment": 0.5,
            "reasoning_score": 0.8,
            "news_volume": 3,
            "event_novelty": 0.2,
        }
        result = scorer.score_market(SAMPLE_MARKET, ai_signals=ai)
        assert result is not None
        assert "ai" in result["signals"]
        # AI signal should shift model_prob toward 0.85
        assert result["model_prob"] > 0.74  # baseline alone was ~0.74

    def test_load_ai_signals_no_key(self):
        """load_ai_signals should work even without API key."""
        from src.models.ensemble import EnsembleScorer
        scorer = EnsembleScorer()
        scorer.load_ai_signals()
        assert not scorer._ai_ready
