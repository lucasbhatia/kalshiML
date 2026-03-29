"""Performance metrics: Sharpe ratio, max drawdown, Brier score, etc."""

import math
from typing import Optional

import numpy as np


def brier_score(predicted_probs: list[float], outcomes: list[int]) -> float:
    """Brier score: mean squared error between predicted probability and binary outcome.
    Lower is better. Perfect = 0, uninformative = 0.25.
    """
    if not predicted_probs or len(predicted_probs) != len(outcomes):
        return float("inf")
    n = len(predicted_probs)
    return sum((p - o) ** 2 for p, o in zip(predicted_probs, outcomes)) / n


def sharpe_ratio(returns: list[float], risk_free_rate: float = 0.0375) -> float:
    """Annualized Sharpe ratio from a series of daily returns.
    Risk-free rate default: 3.75% APY (Kalshi idle balance rate).
    """
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns)
    daily_rf = (1 + risk_free_rate) ** (1 / 365) - 1
    excess = arr - daily_rf
    mean_excess = np.mean(excess)
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(mean_excess / std * math.sqrt(365))


def sortino_ratio(returns: list[float], risk_free_rate: float = 0.0375) -> float:
    """Annualized Sortino ratio (only penalizes downside volatility)."""
    if len(returns) < 2:
        return 0.0
    arr = np.array(returns)
    daily_rf = (1 + risk_free_rate) ** (1 / 365) - 1
    excess = arr - daily_rf
    mean_excess = np.mean(excess)
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf") if mean_excess > 0 else 0.0
    downside_std = np.std(downside, ddof=1)
    if downside_std == 0:
        return 0.0
    return float(mean_excess / downside_std * math.sqrt(365))


def max_drawdown(equity_curve: list[float]) -> float:
    """Maximum drawdown as a fraction (e.g., 0.25 = 25% drawdown)."""
    if len(equity_curve) < 2:
        return 0.0
    peak = equity_curve[0]
    max_dd = 0.0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak if peak > 0 else 0.0
        max_dd = max(max_dd, dd)
    return max_dd


def win_rate(pnls: list[float]) -> float:
    """Fraction of trades with positive P&L."""
    if not pnls:
        return 0.0
    wins = sum(1 for p in pnls if p > 0)
    return wins / len(pnls)


def avg_return_per_trade(pnls: list[float], costs: list[float]) -> float:
    """Average return per trade as fraction of cost."""
    if not pnls or not costs or len(pnls) != len(costs):
        return 0.0
    returns = [p / c for p, c in zip(pnls, costs) if c > 0]
    return sum(returns) / len(returns) if returns else 0.0


def calibration_bins(
    predicted_probs: list[float],
    outcomes: list[int],
    n_bins: int = 10,
) -> list[dict]:
    """Compute calibration bins for a calibration plot.
    Returns list of {bin_center, predicted_mean, actual_mean, count}.
    """
    if not predicted_probs:
        return []

    bins = [[] for _ in range(n_bins)]
    outcome_bins = [[] for _ in range(n_bins)]

    for p, o in zip(predicted_probs, outcomes):
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append(p)
        outcome_bins[idx].append(o)

    result = []
    for i in range(n_bins):
        if bins[i]:
            result.append({
                "bin_center": (i + 0.5) / n_bins,
                "predicted_mean": sum(bins[i]) / len(bins[i]),
                "actual_mean": sum(outcome_bins[i]) / len(outcome_bins[i]),
                "count": len(bins[i]),
            })
    return result
