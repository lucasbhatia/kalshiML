"""Orderbook walk / VWAP simulation.

Simulates fill price by walking through orderbook depth.
Used by both paper trader and live execution to estimate realistic fills.
"""

from typing import Optional


def simulate_fill(
    orderbook_levels: list[dict],
    desired_contracts: int,
    side: str = "yes",
) -> Optional[dict]:
    """Simulate filling an order by walking the orderbook.

    Args:
        orderbook_levels: list of {"price_dollars": float, "quantity_fp": float}
                         sorted by best price first (lowest ask for buying)
        desired_contracts: number of contracts to fill
        side: "yes" or "no"

    Returns dict with:
        filled_contracts: int
        vwap_price: float (volume-weighted average price)
        total_cost: float
        levels_consumed: int
        fully_filled: bool
    """
    if not orderbook_levels or desired_contracts <= 0:
        return None

    filled = 0
    total_cost = 0.0
    levels_consumed = 0

    for level in orderbook_levels:
        if filled >= desired_contracts:
            break

        price = level["price_dollars"]
        available = int(level["quantity_fp"])

        take = min(available, desired_contracts - filled)
        filled += take
        total_cost += take * price
        levels_consumed += 1

    if filled == 0:
        return None

    return {
        "filled_contracts": filled,
        "vwap_price": total_cost / filled,
        "total_cost": total_cost,
        "levels_consumed": levels_consumed,
        "fully_filled": filled >= desired_contracts,
    }


def check_orderbook_depth(
    orderbook_levels: list[dict],
    target_price: float,
    min_quantity: int,
) -> bool:
    """Check if there's enough depth at or better than target_price."""
    total_qty = 0
    for level in orderbook_levels:
        if level["price_dollars"] <= target_price:
            total_qty += int(level["quantity_fp"])
    return total_qty >= min_quantity


def estimate_slippage(
    orderbook_levels: list[dict],
    desired_contracts: int,
) -> Optional[float]:
    """Estimate slippage as difference between best price and VWAP."""
    if not orderbook_levels:
        return None

    result = simulate_fill(orderbook_levels, desired_contracts)
    if result is None:
        return None

    best_price = orderbook_levels[0]["price_dollars"]
    return result["vwap_price"] - best_price
