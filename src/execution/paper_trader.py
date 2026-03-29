"""Phase 0.3 — Paper trading engine.

Applies the 'buy favorites as maker' strategy mechanically:
- Filter: YES price 70-92 cents, volume > 100, close 1-14 days
- Simulate maker limit orders at current yes_bid
- Track entry, simulated fill, settlement, P&L
"""

from datetime import datetime, timezone, timedelta
from typing import Optional

import yaml
from pathlib import Path

from src.models.baseline import FavoriteLongshotModel
from src.risk.position_sizer import calculate_position_size
from src.utils.db import get_db
from src.utils.fee_calculator import maker_fee, net_pnl_if_win, net_pnl_if_lose
from src.utils.logger import setup_logger

logger = setup_logger("kalshi.paper_trader")


class PaperTrader:
    def __init__(self, bankroll: Optional[float] = None, config_path: Optional[str] = None):
        if config_path is None:
            config_path = str(Path(__file__).parent.parent.parent / "config" / "settings.yaml")
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.bankroll = bankroll or self.config["risk"]["initial_bankroll"]
        self.peak_bankroll = self.bankroll
        self.model = FavoriteLongshotModel()

        self.strategy = self.config["strategy"]
        self.risk = self.config["risk"]

    def fit_model(self, db_path: Optional[str] = None):
        """Fit the baseline model on historical data."""
        self.model.fit(db_path)

    def scan_opportunities(self, db_path: Optional[str] = None) -> list[dict]:
        """Scan latest market snapshots for trading opportunities."""
        if not self.model._fitted:
            logger.warning("Model not fitted. Call fit_model() first.")
            return []

        now = datetime.now(timezone.utc)
        min_close = now + timedelta(hours=self.strategy["min_time_to_close_hours"])
        max_close = now + timedelta(days=self.strategy["max_time_to_close_days"])

        with get_db(db_path) as conn:
            # Get all markets with sufficient volume and reasonable close times
            rows = conn.execute(
                """SELECT DISTINCT ticker, title, category, yes_bid_dollars,
                          yes_ask_dollars, no_bid_dollars, no_ask_dollars,
                          volume, close_time, series_ticker
                   FROM market_snapshots
                   WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM market_snapshots)
                   AND volume >= ?
                   AND close_time > ?
                   AND close_time < ?""",
                (
                    self.strategy["min_volume"],
                    min_close.isoformat(),
                    max_close.isoformat(),
                ),
            ).fetchall()

        opportunities = []
        for row in rows:
            yes_price = row["yes_bid_dollars"]
            no_price = row["no_bid_dollars"]

            if yes_price and yes_price > 0:
                opp = self._evaluate_yes_side(row, yes_price)
                if opp:
                    opportunities.append(opp)

            if no_price and no_price > 0:
                opp = self._evaluate_no_side(row, yes_price or 0, no_price)
                if opp:
                    opportunities.append(opp)

        opportunities.sort(key=lambda x: x["net_edge"], reverse=True)
        logger.info(f"Found {len(opportunities)} trading opportunities")
        return opportunities

    def _evaluate_yes_side(self, row, market_price: float) -> Optional[dict]:
        """Evaluate buying YES at market_price."""
        if market_price < self.strategy["min_yes_price"] or market_price > self.strategy["max_yes_price"]:
            return None

        model_prob = self.model.predict(market_price)
        if model_prob is None:
            return None

        edge = model_prob - market_price
        if edge <= 0:
            return None

        sizing = calculate_position_size(
            model_prob=model_prob,
            market_price=market_price,
            bankroll=self.bankroll,
            config=self.risk,
        )
        if sizing["contracts"] == 0:
            return None

        fee = sizing["maker_fee_dollars"]
        net_edge_val = edge - (fee / sizing["contracts"]) if sizing["contracts"] > 0 else 0
        if net_edge_val < self.strategy["min_net_edge"]:
            return None

        return {
            "ticker": row["ticker"],
            "title": row["title"],
            "category": row["category"],
            "market_price": market_price,
            "model_prob": model_prob,
            "edge": edge,
            "net_edge": net_edge_val,
            "side": "yes",
            "contracts": sizing["contracts"],
            "bet_dollars": sizing["bet_dollars"],
            "maker_fee": fee,
            "kelly_frac": sizing["kelly_frac"],
            "close_time": row["close_time"],
        }

    def _evaluate_no_side(self, row, yes_price: float, no_price: float) -> Optional[dict]:
        """Evaluate buying NO when favorites are overpriced.
        If model says YES resolves less often than the YES price implies,
        then NO is underpriced.
        """
        if yes_price < self.strategy["min_yes_price"] or yes_price > self.strategy["max_yes_price"]:
            return None

        model_yes_prob = self.model.predict(yes_price)
        if model_yes_prob is None:
            return None

        # Model probability of NO outcome
        model_no_prob = 1.0 - model_yes_prob
        # NO is underpriced if model_no_prob > no_price
        edge = model_no_prob - no_price
        if edge <= 0:
            return None

        sizing = calculate_position_size(
            model_prob=model_no_prob,
            market_price=no_price,
            bankroll=self.bankroll,
            config=self.risk,
        )
        if sizing["contracts"] == 0:
            return None

        fee = sizing["maker_fee_dollars"]
        net_edge_val = edge - (fee / sizing["contracts"]) if sizing["contracts"] > 0 else 0
        if net_edge_val < self.strategy["min_net_edge"]:
            return None

        return {
            "ticker": row["ticker"],
            "title": row["title"],
            "category": row["category"],
            "market_price": no_price,
            "model_prob": model_no_prob,
            "edge": edge,
            "net_edge": net_edge_val,
            "side": "no",
            "contracts": sizing["contracts"],
            "bet_dollars": sizing["bet_dollars"],
            "maker_fee": fee,
            "kelly_frac": sizing["kelly_frac"],
            "close_time": row["close_time"],
        }

    def place_paper_trade(self, opportunity: dict, db_path: Optional[str] = None) -> Optional[int]:
        """Record a paper trade for a given opportunity."""
        # Check portfolio limits
        deployed = self._get_deployed_capital(db_path)
        max_deployed = self.bankroll * self.risk["max_deployed_pct"]
        if deployed + opportunity["bet_dollars"] > max_deployed:
            logger.info(
                f"Skipping {opportunity['ticker']}: deployed capital "
                f"({deployed:.2f} + {opportunity['bet_dollars']:.2f}) "
                f"exceeds limit ({max_deployed:.2f})"
            )
            return None

        # Check daily loss limit
        if self._check_daily_loss_limit(db_path):
            logger.warning("Daily loss limit hit. No new trades.")
            return None

        now = datetime.now(timezone.utc).isoformat()

        with get_db(db_path) as conn:
            cursor = conn.execute(
                """INSERT INTO paper_trades (
                    ticker, entry_time, entry_price, side, contracts,
                    maker_fee, bankroll_before
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    opportunity["ticker"],
                    now,
                    opportunity["market_price"],
                    opportunity.get("side", "yes"),
                    opportunity["contracts"],
                    opportunity["maker_fee"],
                    self.bankroll,
                ),
            )
            trade_id = cursor.lastrowid

        side = opportunity.get("side", "yes").upper()
        logger.info(
            f"Paper trade #{trade_id}: BUY {opportunity['contracts']} {side} "
            f"{opportunity['ticker']} @ {opportunity['market_price']:.2f} "
            f"(edge: {opportunity['edge']:.3f}, fee: {opportunity['maker_fee']:.4f})"
        )
        return trade_id

    def settle_trades(self, db_path: Optional[str] = None) -> int:
        """Check for markets that have settled and update paper trades."""
        settled_count = 0

        with get_db(db_path) as conn:
            # Get unsettled paper trades
            pending = conn.execute(
                """SELECT pt.id, pt.ticker, pt.entry_price, pt.side, pt.contracts, pt.maker_fee
                   FROM paper_trades pt
                   WHERE pt.settlement_result IS NULL"""
            ).fetchall()

            for trade in pending:
                # Check if market has settled in historical data
                settled = conn.execute(
                    """SELECT result FROM historical_markets WHERE ticker = ?""",
                    (trade["ticker"],),
                ).fetchone()

                if not settled:
                    # Also check market_snapshots for settled status
                    snap = conn.execute(
                        """SELECT status FROM market_snapshots
                           WHERE ticker = ? ORDER BY snapshot_ts DESC LIMIT 1""",
                        (trade["ticker"],),
                    ).fetchone()
                    if snap and snap["status"] == "settled":
                        # We need the result — try to get it
                        continue
                    continue

                result = settled["result"]
                contracts = trade["contracts"]
                entry_price = trade["entry_price"]
                trade_side = trade["side"]  # "yes" or "no"
                fee = trade["maker_fee"]

                # Determine P&L based on which side we bought
                if trade_side == "yes":
                    if result == "yes":
                        pnl = net_pnl_if_win(int(contracts), entry_price, is_maker=True)
                    elif result == "no":
                        pnl = net_pnl_if_lose(int(contracts), entry_price, is_maker=True)
                    else:
                        continue
                elif trade_side == "no":
                    if result == "no":
                        # We bought NO and it resolved NO — we win
                        pnl = net_pnl_if_win(int(contracts), entry_price, is_maker=True)
                    elif result == "yes":
                        # We bought NO and it resolved YES — we lose
                        pnl = net_pnl_if_lose(int(contracts), entry_price, is_maker=True)
                    else:
                        continue
                else:
                    continue  # Skip scalar results

                self.bankroll += pnl
                if self.bankroll > self.peak_bankroll:
                    self.peak_bankroll = self.bankroll

                now = datetime.now(timezone.utc).isoformat()
                conn.execute(
                    """UPDATE paper_trades SET
                        settlement_time = ?,
                        settlement_result = ?,
                        pnl = ?,
                        bankroll_after = ?
                    WHERE id = ?""",
                    (now, result, pnl, self.bankroll, trade["id"]),
                )

                settled_count += 1
                outcome = "WIN" if pnl > 0 else "LOSS"
                logger.info(
                    f"Trade #{trade['id']} settled: {outcome} "
                    f"P&L={pnl:+.2f}, bankroll={self.bankroll:.2f}"
                )

        return settled_count

    def run_cycle(self, db_path: Optional[str] = None):
        """Run one paper trading cycle: settle existing, scan new, place trades."""
        logger.info(f"Paper trading cycle. Bankroll: ${self.bankroll:.2f}")

        # Settle any completed trades
        settled = self.settle_trades(db_path)
        if settled:
            logger.info(f"Settled {settled} trades")

        # Scan for new opportunities
        opportunities = self.scan_opportunities(db_path)

        # Place trades for top opportunities
        trades_placed = 0
        for opp in opportunities:
            trade_id = self.place_paper_trade(opp, db_path)
            if trade_id:
                trades_placed += 1

        logger.info(f"Cycle complete: {settled} settled, {trades_placed} new trades placed")
        self._log_daily_performance(db_path)

        return {"settled": settled, "new_trades": trades_placed, "bankroll": self.bankroll}

    def _get_deployed_capital(self, db_path: Optional[str] = None) -> float:
        """Calculate total capital currently deployed in unsettled trades."""
        with get_db(db_path) as conn:
            result = conn.execute(
                """SELECT COALESCE(SUM(entry_price * contracts), 0) as deployed
                   FROM paper_trades WHERE settlement_result IS NULL"""
            ).fetchone()
        return result["deployed"]

    def _check_daily_loss_limit(self, db_path: Optional[str] = None) -> bool:
        """Check if daily loss limit has been hit."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with get_db(db_path) as conn:
            result = conn.execute(
                """SELECT COALESCE(SUM(pnl), 0) as daily_pnl
                   FROM paper_trades
                   WHERE settlement_time LIKE ?
                   AND pnl IS NOT NULL""",
                (f"{today}%",),
            ).fetchone()

        daily_pnl = result["daily_pnl"]
        limit = self.bankroll * self.risk["max_daily_loss_pct"]
        return daily_pnl < -limit

    def _log_daily_performance(self, db_path: Optional[str] = None):
        """Log daily performance metrics."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        with get_db(db_path) as conn:
            stats = conn.execute(
                """SELECT
                    COUNT(*) as trades_settled,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN pnl <= 0 THEN 1 ELSE 0 END) as losses,
                    COALESCE(SUM(pnl), 0) as gross_pnl,
                    COALESCE(SUM(maker_fee), 0) as fees_paid
                FROM paper_trades
                WHERE settlement_time LIKE ?
                AND pnl IS NOT NULL""",
                (f"{today}%",),
            ).fetchone()

            trades_placed = conn.execute(
                """SELECT COUNT(*) as cnt FROM paper_trades
                   WHERE entry_time LIKE ?""",
                (f"{today}%",),
            ).fetchone()["cnt"]

            drawdown = 0.0
            if self.peak_bankroll > 0:
                drawdown = (self.peak_bankroll - self.bankroll) / self.peak_bankroll

            conn.execute(
                """INSERT OR REPLACE INTO daily_performance (
                    date, starting_bankroll, ending_bankroll, trades_placed,
                    trades_settled, wins, losses, gross_pnl, fees_paid,
                    net_pnl, max_drawdown_pct
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    today,
                    self.bankroll - (stats["gross_pnl"] or 0),
                    self.bankroll,
                    trades_placed,
                    stats["trades_settled"],
                    stats["wins"] or 0,
                    stats["losses"] or 0,
                    stats["gross_pnl"],
                    stats["fees_paid"],
                    (stats["gross_pnl"] or 0) - (stats["fees_paid"] or 0),
                    drawdown,
                ),
            )

    def get_performance_summary(self, db_path: Optional[str] = None) -> dict:
        """Get overall performance summary."""
        with get_db(db_path) as conn:
            total = conn.execute(
                """SELECT
                    COUNT(*) as total_trades,
                    SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN pnl <= 0 AND pnl IS NOT NULL THEN 1 ELSE 0 END) as losses,
                    COALESCE(SUM(pnl), 0) as total_pnl,
                    COALESCE(SUM(maker_fee), 0) as total_fees,
                    COUNT(CASE WHEN settlement_result IS NULL THEN 1 END) as pending
                FROM paper_trades"""
            ).fetchone()

        win_rate = 0.0
        settled = (total["wins"] or 0) + (total["losses"] or 0)
        if settled > 0:
            win_rate = (total["wins"] or 0) / settled

        drawdown = 0.0
        if self.peak_bankroll > 0:
            drawdown = (self.peak_bankroll - self.bankroll) / self.peak_bankroll

        return {
            "bankroll": self.bankroll,
            "peak_bankroll": self.peak_bankroll,
            "total_pnl": total["total_pnl"],
            "total_fees": total["total_fees"],
            "total_trades": total["total_trades"],
            "settled_trades": settled,
            "pending_trades": total["pending"],
            "wins": total["wins"] or 0,
            "losses": total["losses"] or 0,
            "win_rate": win_rate,
            "max_drawdown_pct": drawdown,
        }
