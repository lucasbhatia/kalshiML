"""Exact Kalshi fee computation.

Fee formulas:
  Taker: ceil(0.07 * contracts * price * (1 - price))    (price in dollars)
  Maker: ceil(0.0175 * contracts * price * (1 - price))

Fees are in cents, then converted to dollars. No fees on settlement.
"""

import math


def taker_fee(contracts: int, price_dollars: float) -> float:
    """Calculate taker fee in dollars."""
    if contracts <= 0 or price_dollars <= 0 or price_dollars >= 1.0:
        return 0.0
    fee_cents = math.ceil(0.07 * contracts * price_dollars * (1.0 - price_dollars) * 100)
    return fee_cents / 100.0


def maker_fee(contracts: int, price_dollars: float) -> float:
    """Calculate maker fee in dollars."""
    if contracts <= 0 or price_dollars <= 0 or price_dollars >= 1.0:
        return 0.0
    fee_cents = math.ceil(0.0175 * contracts * price_dollars * (1.0 - price_dollars) * 100)
    return fee_cents / 100.0


def net_pnl_if_win(contracts: int, entry_price: float, is_maker: bool = True) -> float:
    """Net P&L if the contract settles YES (we bought YES)."""
    gross = contracts * (1.0 - entry_price)
    fee = maker_fee(contracts, entry_price) if is_maker else taker_fee(contracts, entry_price)
    return gross - fee


def net_pnl_if_lose(contracts: int, entry_price: float, is_maker: bool = True) -> float:
    """Net P&L if the contract settles NO (we bought YES)."""
    cost = contracts * entry_price
    fee = maker_fee(contracts, entry_price) if is_maker else taker_fee(contracts, entry_price)
    return -(cost + fee)


def expected_value(
    contracts: int,
    entry_price: float,
    model_prob: float,
    is_maker: bool = True,
) -> float:
    """Expected value of a trade given model probability."""
    win_pnl = net_pnl_if_win(contracts, entry_price, is_maker)
    lose_pnl = net_pnl_if_lose(contracts, entry_price, is_maker)
    return model_prob * win_pnl + (1.0 - model_prob) * lose_pnl


def net_edge(model_prob: float, market_price: float, is_maker: bool = True) -> float:
    """Net edge per contract after fees (in dollars)."""
    ev = expected_value(1, market_price, model_prob, is_maker)
    cost = market_price
    return ev / cost if cost > 0 else 0.0
