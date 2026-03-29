"""Tests for fee calculation edge cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.fee_calculator import (
    taker_fee,
    maker_fee,
    net_pnl_if_win,
    net_pnl_if_lose,
    expected_value,
)


class TestTakerFee:
    def test_peak_fee_at_50_cents(self):
        # Fee peaks at 50c: ceil(0.07 * 1 * 0.50 * 0.50 * 100) / 100
        fee = taker_fee(1, 0.50)
        assert fee == 0.02  # ceil(1.75) = 2 cents

    def test_fee_approaches_zero_at_extremes(self):
        fee_low = taker_fee(1, 0.01)
        fee_high = taker_fee(1, 0.99)
        assert fee_low <= 0.01
        assert fee_high <= 0.01

    def test_fee_scales_with_contracts(self):
        fee_1 = taker_fee(1, 0.50)
        fee_10 = taker_fee(10, 0.50)
        assert fee_10 > fee_1

    def test_zero_contracts(self):
        assert taker_fee(0, 0.50) == 0.0

    def test_invalid_price(self):
        assert taker_fee(1, 0.0) == 0.0
        assert taker_fee(1, 1.0) == 0.0
        assert taker_fee(1, -0.1) == 0.0

    def test_typical_favorite(self):
        # 80c contract, 5 contracts
        fee = taker_fee(5, 0.80)
        # ceil(0.07 * 5 * 0.80 * 0.20 * 100) / 100 = ceil(5.6) / 100 = 0.06
        assert fee == 0.06


class TestMakerFee:
    def test_75_percent_cheaper(self):
        # Maker is ~75% cheaper than taker
        t_fee = taker_fee(10, 0.50)
        m_fee = maker_fee(10, 0.50)
        assert m_fee < t_fee
        # Ratio should be roughly 0.25
        ratio = m_fee / t_fee
        assert 0.2 <= ratio <= 0.35

    def test_peak_fee(self):
        fee = maker_fee(1, 0.50)
        # ceil(0.0175 * 1 * 0.50 * 0.50 * 100) / 100 = ceil(0.4375) = 1 cent
        assert fee == 0.01

    def test_typical_trade(self):
        fee = maker_fee(5, 0.80)
        # ceil(0.0175 * 5 * 0.80 * 0.20 * 100) / 100 = ceil(1.4) = 0.02
        assert fee == 0.02


class TestPnL:
    def test_win_positive(self):
        # Buy 5 contracts at 80c, settles YES
        pnl = net_pnl_if_win(5, 0.80, is_maker=True)
        # Gross: 5 * (1.0 - 0.80) = 1.00
        # Fee: maker_fee(5, 0.80) = 0.02
        # Net: 0.98
        assert abs(pnl - 0.98) < 0.001

    def test_lose_negative(self):
        # Buy 5 contracts at 80c, settles NO
        pnl = net_pnl_if_lose(5, 0.80, is_maker=True)
        # Cost: 5 * 0.80 = 4.00
        # Fee: 0.02
        # Net: -(4.00 + 0.02) = -4.02
        assert pnl == -4.02

    def test_ev_positive_for_underpriced(self):
        # Model says 85% chance YES, market at 80c — should be +EV
        ev = expected_value(5, 0.80, 0.85, is_maker=True)
        assert ev > 0

    def test_ev_negative_for_overpriced(self):
        # Model says 75% chance YES, market at 80c — should be -EV
        ev = expected_value(5, 0.80, 0.75, is_maker=True)
        assert ev < 0
