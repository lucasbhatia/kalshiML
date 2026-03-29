"""Edge calculator — converts model probability to actionable trading edge.

The key insight: the market price IS a probability estimate from other participants.
Our edge is not "will this happen?" but "do we know something the market doesn't?"

This module:
1. Computes raw edge (model_prob - market_price)
2. Adjusts for market efficiency (high-volume markets are harder to beat)
3. Considers confidence-weighted edge (how sure are we?)
4. Computes expected closing price movement (where will price be later?)
5. Returns whether the edge is actionable after fees + slippage
"""

import math
from typing import Optional

from src.utils.fee_calculator import maker_fee, taker_fee
from src.utils.logger import get_logger

logger = get_logger("kalshi.edge")


def compute_edge(
    model_prob: float,
    market_price: float,
    side: str,
    volume: float = 0,
    hours_to_close: float = 24,
    confidence: str = "medium",
    n_signals: int = 1,
) -> dict:
    """Compute comprehensive edge analysis for a trade.

    Args:
        model_prob: our ensemble probability for YES
        market_price: current bid we'd trade at
        side: "yes" or "no"
        volume: 24h volume (higher = more efficient market)
        hours_to_close: time until settlement
        confidence: "high", "medium", "low"
        n_signals: number of independent signals in the ensemble

    Returns:
        {
            raw_edge: float,
            adjusted_edge: float,
            maker_edge: float,
            taker_edge: float,
            efficiency_discount: float,
            confidence_multiplier: float,
            expected_price_move: float,
            is_actionable: bool,
            recommended_strategy: str,
            reason: str,
        }
    """
    # Raw edge
    if side == "yes":
        raw_edge = model_prob - market_price
    else:
        raw_edge = (1.0 - model_prob) - market_price

    if raw_edge <= 0:
        return {
            "raw_edge": raw_edge,
            "adjusted_edge": 0,
            "maker_edge": 0,
            "taker_edge": 0,
            "efficiency_discount": 0,
            "confidence_multiplier": 0,
            "expected_price_move": 0,
            "is_actionable": False,
            "recommended_strategy": "skip",
            "reason": "negative raw edge",
        }

    # Market efficiency discount
    # High volume = efficient market = harder to beat
    # Discount: 0% for <100 volume, up to 30% for >10K volume
    efficiency_discount = min(0.30, math.log1p(volume) / math.log1p(10000) * 0.30)

    # Confidence multiplier
    # Multiple agreeing signals increase our confidence
    conf_map = {"high": 1.0, "medium": 0.75, "low": 0.50}
    conf_mult = conf_map.get(confidence, 0.5)

    # Signal diversity bonus (more independent signals = more robust)
    signal_bonus = min(0.15, (n_signals - 1) * 0.05)

    # Adjusted edge
    adjusted_edge = raw_edge * (1.0 - efficiency_discount) * (conf_mult + signal_bonus)

    # Edge after fees (maker vs taker)
    maker_cost = maker_fee(1, market_price)
    taker_cost = taker_fee(1, market_price)
    maker_edge = adjusted_edge - maker_cost
    taker_edge = adjusted_edge - taker_cost

    # Expected price movement
    # If we think fair value is model_prob, price should converge there
    # Rate depends on time to close — faster convergence near expiry
    convergence_rate = min(1.0, 24.0 / max(hours_to_close, 1))
    if side == "yes":
        expected_move = (model_prob - market_price) * convergence_rate
    else:
        fair_no_price = 1.0 - model_prob
        expected_move = (fair_no_price - market_price) * convergence_rate

    # Actionability decision
    min_edge = 0.02 if confidence == "high" and n_signals >= 3 else 0.03
    is_actionable = maker_edge > min_edge

    # Recommended strategy
    if not is_actionable:
        strategy = "skip"
        reason = f"adjusted edge {maker_edge:.4f} below threshold"
    elif taker_edge > 0.05 and hours_to_close < 6:
        strategy = "taker"
        reason = f"high edge {taker_edge:.4f} + urgent ({hours_to_close:.1f}h)"
    else:
        strategy = "maker"
        reason = f"maker edge {maker_edge:.4f}"

    return {
        "raw_edge": raw_edge,
        "adjusted_edge": adjusted_edge,
        "maker_edge": maker_edge,
        "taker_edge": taker_edge,
        "efficiency_discount": efficiency_discount,
        "confidence_multiplier": conf_mult + signal_bonus,
        "expected_price_move": expected_move,
        "is_actionable": is_actionable,
        "recommended_strategy": strategy,
        "reason": reason,
    }
