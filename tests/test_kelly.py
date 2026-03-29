"""Tests for Kelly criterion position sizing."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.risk.position_sizer import kelly_fraction, calculate_position_size


class TestKellyFraction:
    def test_positive_edge(self):
        # Model says 85%, market at 80%
        kf = kelly_fraction(0.85, 0.80)
        # edge = 0.05, kelly = 0.05 / 0.20 = 0.25
        assert abs(kf - 0.25) < 0.001

    def test_no_edge(self):
        kf = kelly_fraction(0.80, 0.80)
        assert kf == 0.0

    def test_negative_edge(self):
        kf = kelly_fraction(0.75, 0.80)
        assert kf == 0.0

    def test_high_edge(self):
        kf = kelly_fraction(0.95, 0.80)
        # edge = 0.15, kelly = 0.15 / 0.20 = 0.75
        assert abs(kf - 0.75) < 0.001

    def test_extreme_price(self):
        assert kelly_fraction(0.95, 0.0) == 0.0
        assert kelly_fraction(0.95, 1.0) == 0.0


class TestPositionSizing:
    def setup_method(self):
        self.config = {
            "fractional_kelly": 0.25,
            "max_position_pct": 0.05,
            "min_bet_dollars": 1.0,
        }

    def test_basic_sizing(self):
        result = calculate_position_size(
            model_prob=0.85,
            market_price=0.80,
            bankroll=100.0,
            config=self.config,
        )
        assert result["contracts"] > 0
        assert abs(result["edge"] - 0.05) < 0.001
        assert result["bet_dollars"] <= 100.0 * 0.05  # Max 5%

    def test_minimum_bet(self):
        result = calculate_position_size(
            model_prob=0.81,
            market_price=0.80,
            bankroll=100.0,
            config=self.config,
        )
        # Very small edge, but should still get at least 1 contract
        assert result["contracts"] >= 1

    def test_no_edge_no_trade(self):
        result = calculate_position_size(
            model_prob=0.80,
            market_price=0.80,
            bankroll=100.0,
            config=self.config,
        )
        assert result["contracts"] == 0

    def test_max_position_cap(self):
        result = calculate_position_size(
            model_prob=0.99,
            market_price=0.80,
            bankroll=100.0,
            config=self.config,
        )
        # Max bet is 5% of $100 = $5, at $0.80/contract = max 6 contracts
        assert result["bet_dollars"] <= 5.0

    def test_fractional_kelly_reduces(self):
        full = calculate_position_size(
            model_prob=0.90,
            market_price=0.80,
            bankroll=1000.0,
            config={**self.config, "fractional_kelly": 1.0, "max_position_pct": 1.0},
        )
        quarter = calculate_position_size(
            model_prob=0.90,
            market_price=0.80,
            bankroll=1000.0,
            config=self.config,
        )
        assert quarter["contracts"] <= full["contracts"]
