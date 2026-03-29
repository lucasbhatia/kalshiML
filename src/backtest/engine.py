"""Phase 0.4 — Walk-forward backtesting engine.

Runs the favorite-longshot bias strategy against historical data.
Walk-forward validation: train on months 1-N, test on N+1, slide forward.
"""

import json
from datetime import datetime, timezone, timedelta
from dateutil.relativedelta import relativedelta
from typing import Optional

from src.backtest.metrics import (
    brier_score,
    sharpe_ratio,
    max_drawdown,
    win_rate,
    avg_return_per_trade,
    calibration_bins,
)
from src.models.baseline import FavoriteLongshotModel
from src.risk.position_sizer import calculate_position_size
from src.utils.db import get_db
from src.utils.fee_calculator import maker_fee, net_pnl_if_win, net_pnl_if_lose
from src.utils.logger import setup_logger

import yaml
from pathlib import Path

logger = setup_logger("kalshi.backtest")


class BacktestEngine:
    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = str(Path(__file__).parent.parent.parent / "config" / "settings.yaml")
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.strategy = self.config["strategy"]
        self.risk = self.config["risk"]
        self.initial_bankroll = self.risk["initial_bankroll"]

    def get_date_range(self, db_path: Optional[str] = None) -> tuple:
        """Get the min and max settlement dates from historical data."""
        with get_db(db_path) as conn:
            result = conn.execute(
                """SELECT MIN(close_time) as min_date, MAX(close_time) as max_date
                   FROM historical_markets
                   WHERE result IN ('yes', 'no')
                   AND yes_price_at_close IS NOT NULL"""
            ).fetchone()
        return result["min_date"], result["max_date"]

    def run_walk_forward(
        self,
        train_months: int = 6,
        test_months: int = 1,
        db_path: Optional[str] = None,
    ) -> list[dict]:
        """Run walk-forward validation across the full historical dataset."""
        min_date, max_date = self.get_date_range(db_path)
        if not min_date or not max_date:
            logger.error("No historical data found. Run backfill first.")
            return []

        # Parse dates
        start = datetime.fromisoformat(min_date.replace("Z", "+00:00"))
        end = datetime.fromisoformat(max_date.replace("Z", "+00:00"))

        logger.info(f"Historical data range: {start.date()} to {end.date()}")

        results = []
        train_start = start

        while True:
            train_end = train_start + relativedelta(months=train_months)
            test_start = train_end
            test_end = test_start + relativedelta(months=test_months)

            if test_end > end:
                break

            logger.info(
                f"Walk-forward window: train {train_start.date()}-{train_end.date()}, "
                f"test {test_start.date()}-{test_end.date()}"
            )

            result = self._run_single_window(
                train_start=train_start.isoformat(),
                train_end=train_end.isoformat(),
                test_start=test_start.isoformat(),
                test_end=test_end.isoformat(),
                db_path=db_path,
            )
            results.append(result)

            # Slide forward by test_months
            train_start = train_start + relativedelta(months=test_months)

        logger.info(f"Walk-forward complete: {len(results)} windows")
        self._save_results(results, db_path)
        return results

    def _run_single_window(
        self,
        train_start: str,
        train_end: str,
        test_start: str,
        test_end: str,
        db_path: Optional[str] = None,
    ) -> dict:
        """Run backtest on a single train/test window."""
        # Train: fit model on training period
        model = FavoriteLongshotModel()
        self._fit_model_on_period(model, train_start, train_end, db_path)

        if not model._fitted:
            return self._empty_result(train_start, train_end, test_start, test_end)

        # Test: simulate trading on test period
        test_markets = self._get_test_markets(test_start, test_end, db_path)
        logger.info(f"Test period has {len(test_markets)} qualifying markets")

        bankroll = self.initial_bankroll
        peak_bankroll = bankroll
        equity_curve = [bankroll]
        daily_returns = []

        trades = []
        predicted_probs = []
        outcomes = []

        prev_bankroll = bankroll

        for market in test_markets:
            yes_price = market["yes_price_at_close"]
            if yes_price is None:
                continue

            volume = market["volume"] or 0
            if volume < self.strategy["min_volume"]:
                continue

            # Skip markets outside our price range
            if yes_price < self.strategy["min_yes_price"] or yes_price > self.strategy["max_yes_price"]:
                continue

            model_yes_prob = model.predict(yes_price)
            if model_yes_prob is None:
                continue

            result = market["result"]

            # Evaluate both YES and NO sides
            best_trade = None

            # YES side: buy YES if model says it's underpriced
            yes_edge = model_yes_prob - yes_price
            if yes_edge > 0:
                sizing = calculate_position_size(
                    model_prob=model_yes_prob, market_price=yes_price,
                    bankroll=bankroll, config=self.risk,
                )
                if sizing["contracts"] > 0:
                    fee = sizing["maker_fee_dollars"]
                    net_e = yes_edge - (fee / sizing["contracts"])
                    if net_e >= self.strategy["min_net_edge"]:
                        best_trade = ("yes", yes_price, model_yes_prob, yes_edge, sizing, fee)

            # NO side: buy NO if favorites are overpriced
            no_price = 1.0 - yes_price
            model_no_prob = 1.0 - model_yes_prob
            no_edge = model_no_prob - no_price
            if no_edge > 0:
                sizing = calculate_position_size(
                    model_prob=model_no_prob, market_price=no_price,
                    bankroll=bankroll, config=self.risk,
                )
                if sizing["contracts"] > 0:
                    fee = sizing["maker_fee_dollars"]
                    net_e = no_edge - (fee / sizing["contracts"])
                    if net_e >= self.strategy["min_net_edge"]:
                        # Pick NO side if it has higher edge than YES
                        if best_trade is None or net_e > (best_trade[3] - best_trade[5] / best_trade[4]["contracts"]):
                            best_trade = ("no", no_price, model_no_prob, no_edge, sizing, fee)

            if best_trade is None:
                continue

            side, trade_price, model_prob, edge, sizing, fee = best_trade
            contracts = sizing["contracts"]

            # Check portfolio limits
            deployed = sum(t["cost"] for t in trades if t["pnl"] is None)
            max_deployed = bankroll * self.risk["max_deployed_pct"]
            if deployed + sizing["bet_dollars"] > max_deployed:
                continue

            # Simulate the trade
            if side == "yes":
                outcome = 1 if result == "yes" else 0
                pnl = net_pnl_if_win(contracts, trade_price, is_maker=True) if result == "yes" else net_pnl_if_lose(contracts, trade_price, is_maker=True)
            else:  # side == "no"
                outcome = 1 if result == "no" else 0
                pnl = net_pnl_if_win(contracts, trade_price, is_maker=True) if result == "no" else net_pnl_if_lose(contracts, trade_price, is_maker=True)

            bankroll += pnl
            if bankroll > peak_bankroll:
                peak_bankroll = bankroll

            trades.append({
                "ticker": market["ticker"],
                "side": side,
                "price": trade_price,
                "model_prob": model_prob,
                "contracts": contracts,
                "cost": sizing["bet_dollars"],
                "fee": fee,
                "result": result,
                "pnl": pnl,
            })

            predicted_probs.append(model_prob)
            outcomes.append(outcome)
            equity_curve.append(bankroll)

            # Track daily returns (approximate: per-trade return)
            if prev_bankroll > 0:
                daily_returns.append(pnl / prev_bankroll)
            prev_bankroll = bankroll

            # Check kill switches
            dd = (peak_bankroll - bankroll) / peak_bankroll if peak_bankroll > 0 else 0
            if dd > self.risk["max_drawdown_pct"]:
                logger.warning(f"Max drawdown exceeded ({dd:.1%}). Stopping window.")
                break

        # Compute metrics
        pnls = [t["pnl"] for t in trades if t["pnl"] is not None]
        costs = [t["cost"] for t in trades]
        total_fees = sum(t["fee"] for t in trades)

        result = {
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "total_trades": len(trades),
            "win_rate": win_rate(pnls),
            "gross_pnl": sum(pnls),
            "net_pnl": sum(pnls),  # fees already included in pnl calculation
            "total_fees": total_fees,
            "sharpe_ratio": sharpe_ratio(daily_returns) if daily_returns else 0.0,
            "max_drawdown_pct": max_drawdown(equity_curve),
            "avg_edge": (
                sum(t["model_prob"] - t["price"] for t in trades) / len(trades)
                if trades else 0.0
            ),
            "avg_return_per_trade": avg_return_per_trade(pnls, costs),
            "brier_score": brier_score(predicted_probs, outcomes) if predicted_probs else None,
            "final_bankroll": bankroll,
            "calibration": calibration_bins(predicted_probs, outcomes),
            "trades_per_day": (
                len(trades) / max(1, _days_between(test_start, test_end))
            ),
        }

        logger.info(
            f"Window result: {result['total_trades']} trades, "
            f"win rate={result['win_rate']:.1%}, "
            f"net P&L=${result['net_pnl']:+.2f}, "
            f"Sharpe={result['sharpe_ratio']:.2f}, "
            f"max DD={result['max_drawdown_pct']:.1%}"
        )

        return result

    def _fit_model_on_period(
        self, model: FavoriteLongshotModel, start: str, end: str, db_path: Optional[str] = None
    ):
        """Fit the baseline model on historical data within a date range."""
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT yes_price_at_close, result
                   FROM historical_markets
                   WHERE result IN ('yes', 'no')
                   AND yes_price_at_close IS NOT NULL
                   AND close_time >= ? AND close_time < ?""",
                (start, end),
            ).fetchall()

        if len(rows) < 50:
            logger.warning(f"Only {len(rows)} markets in training period. Skipping.")
            return

        # Manually build base rates from this subset
        buckets: dict[str, list] = {}
        for row in rows:
            price = row["yes_price_at_close"]
            bucket = model._price_to_bucket(price)
            if bucket not in buckets:
                buckets[bucket] = []
            buckets[bucket].append(1 if row["result"] == "yes" else 0)

        for bucket, out in buckets.items():
            if len(out) >= 10:
                model.base_rates[bucket] = sum(out) / len(out)

        model._fitted = bool(model.base_rates)
        logger.info(f"Trained on {len(rows)} markets, {len(model.base_rates)} buckets")

    def _get_test_markets(
        self, start: str, end: str, db_path: Optional[str] = None
    ) -> list[dict]:
        """Get settled markets in the test period."""
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT ticker, title, category, result,
                          yes_price_at_close, volume, close_time
                   FROM historical_markets
                   WHERE result IN ('yes', 'no')
                   AND close_time >= ? AND close_time < ?
                   ORDER BY close_time""",
                (start, end),
            ).fetchall()
        return [dict(r) for r in rows]

    def _empty_result(self, train_start, train_end, test_start, test_end) -> dict:
        return {
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "total_trades": 0,
            "win_rate": 0.0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "total_fees": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_edge": 0.0,
            "avg_return_per_trade": 0.0,
            "brier_score": None,
            "final_bankroll": self.initial_bankroll,
            "calibration": [],
            "trades_per_day": 0.0,
        }

    def _save_results(self, results: list[dict], db_path: Optional[str] = None):
        """Save backtest results to database."""
        now = datetime.now(timezone.utc).isoformat()
        with get_db(db_path) as conn:
            for r in results:
                conn.execute(
                    """INSERT INTO backtest_results (
                        run_ts, train_start, train_end, test_start, test_end,
                        total_trades, win_rate, gross_pnl, net_pnl,
                        sharpe_ratio, max_drawdown_pct, avg_edge, brier_score,
                        params_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        now,
                        r["train_start"],
                        r["train_end"],
                        r["test_start"],
                        r["test_end"],
                        r["total_trades"],
                        r["win_rate"],
                        r["gross_pnl"],
                        r["net_pnl"],
                        r["sharpe_ratio"],
                        r["max_drawdown_pct"],
                        r["avg_edge"],
                        r["brier_score"],
                        json.dumps({
                            "strategy": self.strategy,
                            "risk": self.risk,
                            "calibration": r.get("calibration", []),
                        }),
                    ),
                )

    def print_summary(self, results: list[dict]):
        """Print a formatted summary of walk-forward results."""
        if not results:
            print("No results to display.")
            return

        print("\n" + "=" * 80)
        print("WALK-FORWARD BACKTEST SUMMARY")
        print("=" * 80)
        print(f"{'Window':<25} {'Trades':>7} {'Win%':>7} {'Net P&L':>10} "
              f"{'Sharpe':>8} {'MaxDD':>8} {'Brier':>8}")
        print("-" * 80)

        total_trades = 0
        total_pnl = 0.0
        all_win_rates = []
        all_sharpes = []
        all_drawdowns = []
        all_briers = []

        for r in results:
            window = f"{r['test_start'][:10]}"
            brier_str = f"{r['brier_score']:.4f}" if r['brier_score'] else "N/A"
            print(
                f"{window:<25} {r['total_trades']:>7} {r['win_rate']:>6.1%} "
                f"${r['net_pnl']:>+9.2f} {r['sharpe_ratio']:>8.2f} "
                f"{r['max_drawdown_pct']:>7.1%} {brier_str:>8}"
            )
            total_trades += r["total_trades"]
            total_pnl += r["net_pnl"]
            if r["total_trades"] > 0:
                all_win_rates.append(r["win_rate"])
                all_sharpes.append(r["sharpe_ratio"])
                all_drawdowns.append(r["max_drawdown_pct"])
                if r["brier_score"] is not None:
                    all_briers.append(r["brier_score"])

        print("-" * 80)
        avg_wr = sum(all_win_rates) / len(all_win_rates) if all_win_rates else 0
        avg_sharpe = sum(all_sharpes) / len(all_sharpes) if all_sharpes else 0
        max_dd = max(all_drawdowns) if all_drawdowns else 0
        avg_brier = sum(all_briers) / len(all_briers) if all_briers else 0

        print(f"{'TOTAL':<25} {total_trades:>7} {avg_wr:>6.1%} "
              f"${total_pnl:>+9.2f} {avg_sharpe:>8.2f} "
              f"{max_dd:>7.1%} {avg_brier:>8.4f}")
        print(f"\nStarting bankroll: ${self.initial_bankroll:.2f}")
        final = self.initial_bankroll + total_pnl
        print(f"Final bankroll:    ${final:.2f}")
        print(f"Total return:      {total_pnl / self.initial_bankroll:+.1%}")
        print(f"Avg trades/window: {total_trades / len(results):.1f}")
        print("=" * 80)


def _days_between(start: str, end: str) -> int:
    try:
        s = datetime.fromisoformat(start.replace("Z", "+00:00"))
        e = datetime.fromisoformat(end.replace("Z", "+00:00"))
        return max(1, (e - s).days)
    except Exception:
        return 30
