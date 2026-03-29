"""Tests for risk management logic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest.metrics import brier_score, sharpe_ratio, max_drawdown, win_rate, calibration_bins


class TestBrierScore:
    def test_perfect_predictions(self):
        probs = [1.0, 0.0, 1.0, 0.0]
        outcomes = [1, 0, 1, 0]
        assert brier_score(probs, outcomes) == 0.0

    def test_worst_predictions(self):
        probs = [0.0, 1.0, 0.0, 1.0]
        outcomes = [1, 0, 1, 0]
        assert brier_score(probs, outcomes) == 1.0

    def test_coin_flip(self):
        probs = [0.5, 0.5, 0.5, 0.5]
        outcomes = [1, 0, 1, 0]
        assert brier_score(probs, outcomes) == 0.25

    def test_empty(self):
        assert brier_score([], []) == float("inf")


class TestSharpeRatio:
    def test_zero_returns(self):
        returns = [0.0] * 30
        assert sharpe_ratio(returns) <= 0  # Zero or negative (zero std → 0.0)

    def test_positive_returns(self):
        returns = [0.01] * 30  # 1% daily
        assert sharpe_ratio(returns) > 0

    def test_insufficient_data(self):
        assert sharpe_ratio([0.01]) == 0.0


class TestMaxDrawdown:
    def test_no_drawdown(self):
        curve = [100, 101, 102, 103]
        assert max_drawdown(curve) == 0.0

    def test_single_drawdown(self):
        curve = [100, 90, 95, 100]
        assert abs(max_drawdown(curve) - 0.10) < 0.001

    def test_multiple_drawdowns(self):
        curve = [100, 90, 95, 80, 100]
        assert abs(max_drawdown(curve) - 0.20) < 0.001

    def test_monotonic_decline(self):
        curve = [100, 80, 60, 40]
        assert abs(max_drawdown(curve) - 0.60) < 0.001


class TestWinRate:
    def test_all_wins(self):
        assert win_rate([1.0, 0.5, 2.0]) == 1.0

    def test_all_losses(self):
        assert win_rate([-1.0, -0.5]) == 0.0

    def test_mixed(self):
        assert win_rate([1.0, -1.0, 0.5, -0.5]) == 0.5

    def test_empty(self):
        assert win_rate([]) == 0.0


class TestCalibrationBins:
    def test_perfect_calibration(self):
        probs = [0.1, 0.2, 0.8, 0.9]
        outcomes = [0, 0, 1, 1]
        bins = calibration_bins(probs, outcomes, n_bins=5)
        assert len(bins) > 0

    def test_empty(self):
        assert calibration_bins([], []) == []
