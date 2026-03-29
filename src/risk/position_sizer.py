"""Kelly criterion position sizing with fractional Kelly.

Edge = P_model - P_market
Kelly fraction = Edge / (1 - P_market)
Bet size = Kelly_fraction * bankroll * fractional_kelly_multiplier

Constraints:
  - Min bet: $1 (1 contract)
  - Max bet: 5% of bankroll
  - Fractional Kelly: 0.25 (quarter Kelly)
"""

import math
from typing import Optional

import yaml
from pathlib import Path

from src.utils.fee_calculator import maker_fee


def load_risk_config() -> dict:
    config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)["risk"]


def kelly_fraction(model_prob: float, market_price: float) -> float:
    """Raw Kelly fraction for a binary bet at market_price with model_prob."""
    if market_price <= 0 or market_price >= 1.0:
        return 0.0
    edge = model_prob - market_price
    if edge <= 0:
        return 0.0
    return edge / (1.0 - market_price)


def calculate_position_size(
    model_prob: float,
    market_price: float,
    bankroll: float,
    config: Optional[dict] = None,
) -> dict:
    """Calculate the number of contracts to buy.

    Returns dict with:
      contracts: int (number of contracts)
      bet_dollars: float (total cost)
      kelly_frac: float (raw kelly)
      adjusted_kelly: float (fractional kelly)
      edge: float
      maker_fee_dollars: float
    """
    if config is None:
        config = load_risk_config()

    frac_kelly = config["fractional_kelly"]
    max_pos_pct = config["max_position_pct"]
    min_bet = config.get("min_bet_dollars", 1.0)

    edge = model_prob - market_price
    if edge <= 0:
        return {"contracts": 0, "bet_dollars": 0, "kelly_frac": 0, "adjusted_kelly": 0,
                "edge": edge, "maker_fee_dollars": 0}

    raw_kelly = kelly_fraction(model_prob, market_price)
    adjusted = raw_kelly * frac_kelly

    # Max bet is min of Kelly-sized and max position %
    max_bet = bankroll * max_pos_pct
    kelly_bet = bankroll * adjusted
    bet_dollars = min(kelly_bet, max_bet)

    # Convert to contracts (each contract costs market_price dollars)
    contracts = max(0, math.floor(bet_dollars / market_price))

    # Hard cap: never risk more than max_position in total loss
    # For cheap contracts, limit count so max loss stays bounded
    max_contracts = max(1, math.floor(max_bet / market_price))
    contracts = min(contracts, max_contracts)

    # Additional hard cap for micro-priced contracts (< 10c)
    # At 1c, 500 contracts = $5 cost but $5 max loss is our entire position limit
    # Cap at 25 contracts for very cheap markets to limit exposure
    if market_price < 0.10:
        contracts = min(contracts, 25)
    elif market_price < 0.25:
        contracts = min(contracts, 15)

    # Enforce minimum
    if contracts * market_price < min_bet:
        contracts = max(1, math.ceil(min_bet / market_price))

    # Recheck max bet after rounding
    if contracts * market_price > max_bet:
        contracts = max(1, math.floor(max_bet / market_price))

    actual_bet = contracts * market_price
    fee = maker_fee(contracts, market_price)

    return {
        "contracts": contracts,
        "bet_dollars": actual_bet,
        "kelly_frac": raw_kelly,
        "adjusted_kelly": adjusted,
        "edge": edge,
        "maker_fee_dollars": fee,
    }
