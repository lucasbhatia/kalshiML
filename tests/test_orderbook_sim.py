"""Tests for orderbook walk simulation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.execution.orderbook_sim import simulate_fill, check_orderbook_depth, estimate_slippage


class TestSimulateFill:
    def test_single_level_full_fill(self):
        levels = [{"price_dollars": 0.80, "quantity_fp": 10}]
        result = simulate_fill(levels, 5)
        assert result["filled_contracts"] == 5
        assert result["vwap_price"] == 0.80
        assert result["fully_filled"] is True

    def test_multi_level_walk(self):
        levels = [
            {"price_dollars": 0.80, "quantity_fp": 3},
            {"price_dollars": 0.81, "quantity_fp": 5},
            {"price_dollars": 0.82, "quantity_fp": 10},
        ]
        result = simulate_fill(levels, 7)
        assert result["filled_contracts"] == 7
        # VWAP: (3*0.80 + 4*0.81) / 7
        expected_vwap = (3 * 0.80 + 4 * 0.81) / 7
        assert abs(result["vwap_price"] - expected_vwap) < 0.001
        assert result["levels_consumed"] == 2
        assert result["fully_filled"] is True

    def test_partial_fill(self):
        levels = [{"price_dollars": 0.80, "quantity_fp": 3}]
        result = simulate_fill(levels, 10)
        assert result["filled_contracts"] == 3
        assert result["fully_filled"] is False

    def test_empty_orderbook(self):
        result = simulate_fill([], 5)
        assert result is None

    def test_zero_contracts(self):
        levels = [{"price_dollars": 0.80, "quantity_fp": 10}]
        result = simulate_fill(levels, 0)
        assert result is None


class TestCheckDepth:
    def test_sufficient_depth(self):
        levels = [
            {"price_dollars": 0.80, "quantity_fp": 20},
        ]
        assert check_orderbook_depth(levels, 0.80, 10) is True

    def test_insufficient_depth(self):
        levels = [
            {"price_dollars": 0.80, "quantity_fp": 5},
        ]
        assert check_orderbook_depth(levels, 0.80, 10) is False


class TestSlippage:
    def test_no_slippage_single_level(self):
        levels = [{"price_dollars": 0.80, "quantity_fp": 100}]
        slippage = estimate_slippage(levels, 5)
        assert slippage == 0.0

    def test_positive_slippage_multi_level(self):
        levels = [
            {"price_dollars": 0.80, "quantity_fp": 2},
            {"price_dollars": 0.82, "quantity_fp": 10},
        ]
        slippage = estimate_slippage(levels, 5)
        assert slippage > 0
