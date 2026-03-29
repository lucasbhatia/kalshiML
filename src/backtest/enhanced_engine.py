"""Enhanced walk-forward backtesting engine.

Extends the base engine to:
- Use the full ensemble (baseline + weather + sports + ML) instead of just baseline
- Track per-category performance (weather, sports, economics, etc.)
- Store individual trade-level predictions for calibration analysis
- Support multiple strategy configurations for parameter sweeps
"""

import json
from datetime import datetime, timezone
from dateutil.relativedelta import relativedelta
from typing import Optional

from src.backtest.metrics import (
    brier_score,
    sharpe_ratio,
    sortino_ratio,
    max_drawdown,
    win_rate,
    avg_return_per_trade,
    calibration_bins,
)
from src.models.baseline import FavoriteLongshotModel
from src.models.ensemble import EnsembleScorer
from src.risk.position_sizer import calculate_position_size
from src.utils.db import get_db
from src.utils.fee_calculator import maker_fee, net_pnl_if_win, net_pnl_if_lose
from src.utils.logger import setup_logger

import yaml
from pathlib import Path

logger = setup_logger("kalshi.backtest.enhanced")


def _to_db_date(dt) -> str:
    """Convert datetime to DB-comparable string (YYYY-MM-DDT... without timezone suffix).
    SQLite string comparison breaks when mixing Z and +00:00.
    """
    if isinstance(dt, str):
        return dt.replace("Z", "").replace("+00:00", "")
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def volume_dependent_slippage(volume: float, contracts: int, base_slippage: float = 0.01) -> float:
    """Compute realistic slippage based on market liquidity.

    Low volume markets have higher slippage. Larger orders have more impact.

    Args:
        volume: market's 24h volume
        contracts: number of contracts we're trading
        base_slippage: minimum slippage in dollars (default 1 cent)

    Returns: slippage in dollars per contract
    """
    if volume <= 0:
        return base_slippage * 3  # Illiquid market penalty

    # Impact: our order size relative to market volume
    impact_ratio = contracts / max(volume, 1)

    # Base slippage + impact component
    # Low volume (<100): 2-3 cents, High volume (>5000): ~1 cent
    liquidity_factor = max(0.5, min(3.0, 200.0 / max(volume, 1)))
    impact_cost = impact_ratio * 0.10  # 10 cents per 100% of volume

    return base_slippage * liquidity_factor + impact_cost


class EnhancedBacktestEngine:
    """Walk-forward backtesting with full ensemble and per-category tracking."""

    def __init__(self, config_path: Optional[str] = None):
        if config_path is None:
            config_path = str(Path(__file__).parent.parent.parent / "config" / "settings.yaml")
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.strategy = self.config["strategy"]
        self.risk = self.config["risk"]
        self.initial_bankroll = self.risk["initial_bankroll"]

    def get_date_range(self, db_path: Optional[str] = None) -> tuple:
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
        use_ensemble: bool = True,
        slippage_cents: float = 1.0,
        volume_slippage: bool = True,
        db_path: Optional[str] = None,
    ) -> dict:
        """Run walk-forward validation with full ensemble and per-category tracking.

        Returns a comprehensive result dict with per-window, per-category, and
        aggregate metrics.
        """
        min_date, max_date = self.get_date_range(db_path)
        if not min_date or not max_date:
            logger.error("No historical data found.")
            return {"windows": [], "by_category": {}, "aggregate": {}}

        start = datetime.fromisoformat(min_date.replace("Z", "+00:00"))
        end = datetime.fromisoformat(max_date.replace("Z", "+00:00"))
        logger.info(f"Data range: {start.date()} to {end.date()}")

        windows = []
        all_trades = []
        train_start = start

        while True:
            train_end = train_start + relativedelta(months=train_months)
            test_start = train_end
            test_end = test_start + relativedelta(months=test_months)

            if test_end > end:
                break

            logger.info(
                f"Window: train {train_start.date()}-{train_end.date()}, "
                f"test {test_start.date()}-{test_end.date()}"
            )

            result = self._run_window(
                _to_db_date(train_start), _to_db_date(train_end),
                _to_db_date(test_start), _to_db_date(test_end),
                use_ensemble=use_ensemble,
                slippage_cents=slippage_cents,
                volume_slippage=volume_slippage,
                db_path=db_path,
            )
            windows.append(result)
            all_trades.extend(result.get("trades", []))

            train_start += relativedelta(months=test_months)

        # Compute per-category aggregates
        by_category = self._aggregate_by_category(all_trades)

        # Compute overall aggregates
        aggregate = self._compute_aggregate(windows, all_trades)

        result = {
            "windows": [{k: v for k, v in w.items() if k != "trades"} for w in windows],
            "by_category": by_category,
            "aggregate": aggregate,
            "all_trades": all_trades,
            "config": {
                "train_months": train_months,
                "test_months": test_months,
                "use_ensemble": use_ensemble,
                "slippage_cents": slippage_cents,
                "volume_slippage": volume_slippage,
                "strategy": self.strategy,
                "risk": self.risk,
            },
        }

        self._save_enhanced_results(result, db_path)
        return result

    def _run_window(
        self,
        train_start: str, train_end: str,
        test_start: str, test_end: str,
        use_ensemble: bool = True,
        slippage_cents: float = 1.0,
        volume_slippage: bool = True,
        db_path: Optional[str] = None,
    ) -> dict:
        """Run a single train/test window."""
        # Build scorer
        scorer = EnsembleScorer()

        # Always fit baseline on training period
        model = FavoriteLongshotModel()
        self._fit_baseline(model, train_start, train_end, db_path)
        if model._fitted:
            scorer.baseline = model
            scorer._baseline_fitted = True

        if not scorer._baseline_fitted:
            return self._empty_window(train_start, train_end, test_start, test_end)

        # Load ML models if available and requested
        if use_ensemble:
            try:
                scorer.load_ml_models()
            except Exception:
                pass

        # Get test markets
        test_markets = self._get_test_markets(test_start, test_end, db_path)
        logger.info(f"  Test: {len(test_markets)} markets")

        bankroll = self.initial_bankroll
        peak = bankroll
        equity = [bankroll]
        daily_returns = []
        trades = []
        prev_bankroll = bankroll

        for market in test_markets:
            yes_price = market["yes_price_at_close"]
            if yes_price is None:
                continue

            volume = market.get("volume") or 0
            # Use relaxed thresholds for backtest (live config is too narrow for historical data)
            bt_min_vol = min(self.strategy.get("min_volume", 50), 50)
            if volume < bt_min_vol:
                continue

            # Accept wider price range in backtest — baseline model works across all prices
            if yes_price < 0.05 or yes_price > 0.98:
                continue

            # Build enriched market dict for ensemble
            enriched = {
                "ticker": market["ticker"],
                "title": market.get("title", ""),
                "category": market.get("category", "unknown"),
                "series": market.get("series_ticker", ""),
                "yes_bid": yes_price,
                "no_bid": 1.0 - yes_price,
                "volume": volume,
                "hours_to_close": 24,  # historical, assume adequate
                "spread": 0.02,  # assume tight for historical
            }

            # Score with ensemble
            score = scorer.score_market(enriched)
            if not score:
                continue

            best_side = score["best_side"]
            best_edge = score["best_edge"]
            net_edge = score["net_edge"]
            model_prob = score["model_prob"]

            if best_side == "none" or net_edge < self.strategy["min_net_edge"]:
                continue

            trade_price = score["trade_price"]

            # Apply slippage — realistic execution cost
            if volume_slippage:
                slip = volume_dependent_slippage(volume, 1, slippage_cents / 100.0)
            else:
                slip = slippage_cents / 100.0
            trade_price = min(0.99, trade_price + slip)  # Slippage always works against us
            # Recheck edge after slippage
            if best_side == "yes":
                net_edge = model_prob - trade_price - (maker_fee(1, trade_price))
            else:
                net_edge = (1.0 - model_prob) - trade_price - (maker_fee(1, trade_price))
            if net_edge < self.strategy["min_net_edge"]:
                continue

            # Position sizing
            sizing_prob = model_prob if best_side == "yes" else 1.0 - model_prob
            sizing = calculate_position_size(
                model_prob=sizing_prob, market_price=trade_price,
                bankroll=bankroll, config=self.risk,
            )
            if sizing["contracts"] == 0:
                continue

            # Check deployment limits
            deployed = sum(t["cost"] for t in trades if t.get("pnl") is None)
            if deployed + sizing["bet_dollars"] > bankroll * self.risk["max_deployed_pct"]:
                continue

            contracts = sizing["contracts"]
            result = market["result"]

            # Determine outcome
            if best_side == "yes":
                won = result == "yes"
                outcome = 1 if result == "yes" else 0
            else:
                won = result == "no"
                outcome = 1 if result == "no" else 0

            pnl = (
                net_pnl_if_win(contracts, trade_price, is_maker=True) if won
                else net_pnl_if_lose(contracts, trade_price, is_maker=True)
            )

            bankroll += pnl
            if bankroll > peak:
                peak = bankroll
            equity.append(bankroll)

            if prev_bankroll > 0:
                daily_returns.append(pnl / prev_bankroll)
            prev_bankroll = bankroll

            trade_record = {
                "ticker": market["ticker"],
                "category": market.get("category", "unknown"),
                "side": best_side,
                "price": trade_price,
                "model_prob": model_prob,
                "contracts": contracts,
                "cost": sizing["bet_dollars"],
                "fee": sizing["maker_fee_dollars"],
                "edge": best_edge,
                "net_edge": net_edge,
                "confidence": score.get("confidence"),
                "signals": list(score.get("signals", {}).keys()),
                "result": result,
                "won": won,
                "pnl": pnl,
                "outcome": outcome,
                "sizing_prob": sizing_prob,
            }
            trades.append(trade_record)

            # Drawdown check
            dd = (peak - bankroll) / peak if peak > 0 else 0
            if dd > self.risk["max_drawdown_pct"]:
                logger.warning(f"  Max drawdown exceeded ({dd:.1%})")
                break

        pnls = [t["pnl"] for t in trades]
        costs = [t["cost"] for t in trades]
        pred_probs = [t["sizing_prob"] for t in trades]
        outcomes = [t["outcome"] for t in trades]

        return {
            "train_start": train_start,
            "train_end": train_end,
            "test_start": test_start,
            "test_end": test_end,
            "total_trades": len(trades),
            "win_rate": win_rate(pnls),
            "gross_pnl": sum(pnls),
            "net_pnl": sum(pnls),
            "sharpe_ratio": sharpe_ratio(daily_returns) if daily_returns else 0.0,
            "sortino_ratio": sortino_ratio(daily_returns) if daily_returns else 0.0,
            "max_drawdown_pct": max_drawdown(equity),
            "avg_edge": sum(t["edge"] for t in trades) / len(trades) if trades else 0.0,
            "avg_return_per_trade": avg_return_per_trade(pnls, costs),
            "brier_score": brier_score(pred_probs, outcomes) if pred_probs else None,
            "calibration": calibration_bins(pred_probs, outcomes),
            "final_bankroll": bankroll,
            "trades": trades,
        }

    def _aggregate_by_category(self, trades: list[dict]) -> dict:
        """Compute per-category performance metrics."""
        categories: dict[str, list[dict]] = {}
        for t in trades:
            cat = t.get("category", "unknown")
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(t)

        result = {}
        for cat, cat_trades in categories.items():
            pnls = [t["pnl"] for t in cat_trades]
            pred_probs = [t["sizing_prob"] for t in cat_trades]
            outcomes = [t["outcome"] for t in cat_trades]
            costs = [t["cost"] for t in cat_trades]

            result[cat] = {
                "total_trades": len(cat_trades),
                "win_rate": win_rate(pnls),
                "total_pnl": sum(pnls),
                "avg_pnl": sum(pnls) / len(pnls) if pnls else 0,
                "avg_edge": sum(t["edge"] for t in cat_trades) / len(cat_trades),
                "brier_score": brier_score(pred_probs, outcomes) if pred_probs else None,
                "calibration": calibration_bins(pred_probs, outcomes),
                "avg_return_per_trade": avg_return_per_trade(pnls, costs),
                "signals_used": self._signal_frequency(cat_trades),
            }
        return result

    def _compute_aggregate(self, windows: list[dict], trades: list[dict]) -> dict:
        """Compute aggregate metrics across all windows."""
        if not trades:
            return {}

        pnls = [t["pnl"] for t in trades]
        costs = [t["cost"] for t in trades]
        pred_probs = [t["sizing_prob"] for t in trades]
        outcomes = [t["outcome"] for t in trades]
        returns = [p / c for p, c in zip(pnls, costs) if c > 0]

        # Build equity curve from trades
        equity = [self.initial_bankroll]
        bankroll = self.initial_bankroll
        for t in trades:
            bankroll += t["pnl"]
            equity.append(bankroll)

        return {
            "total_windows": len(windows),
            "total_trades": len(trades),
            "win_rate": win_rate(pnls),
            "total_pnl": sum(pnls),
            "total_return_pct": sum(pnls) / self.initial_bankroll * 100,
            "sharpe_ratio": sharpe_ratio(returns) if returns else 0.0,
            "sortino_ratio": sortino_ratio(returns) if returns else 0.0,
            "max_drawdown_pct": max_drawdown(equity),
            "avg_edge": sum(t["edge"] for t in trades) / len(trades),
            "brier_score": brier_score(pred_probs, outcomes),
            "calibration": calibration_bins(pred_probs, outcomes),
            "avg_return_per_trade": avg_return_per_trade(pnls, costs),
            "final_bankroll": equity[-1],
            "profit_factor": (
                sum(p for p in pnls if p > 0) / abs(sum(p for p in pnls if p < 0))
                if any(p < 0 for p in pnls) else float("inf")
            ),
            "signals_used": self._signal_frequency(trades),
        }

    @staticmethod
    def _signal_frequency(trades: list[dict]) -> dict[str, int]:
        freq: dict[str, int] = {}
        for t in trades:
            for s in t.get("signals", []):
                freq[s] = freq.get(s, 0) + 1
        return freq

    def _fit_baseline(self, model, start, end, db_path=None):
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
            return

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

    def _get_test_markets(self, start, end, db_path=None):
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT ticker, title, series_ticker, category, result,
                          yes_price_at_close, volume, close_time
                   FROM historical_markets
                   WHERE result IN ('yes', 'no')
                   AND close_time >= ? AND close_time < ?
                   ORDER BY close_time""",
                (start, end),
            ).fetchall()
        return [dict(r) for r in rows]

    def _empty_window(self, ts, te, xs, xe):
        return {
            "train_start": ts, "train_end": te,
            "test_start": xs, "test_end": xe,
            "total_trades": 0, "win_rate": 0.0,
            "gross_pnl": 0.0, "net_pnl": 0.0,
            "sharpe_ratio": 0.0, "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0, "avg_edge": 0.0,
            "avg_return_per_trade": 0.0, "brier_score": None,
            "calibration": [], "final_bankroll": self.initial_bankroll,
            "trades": [],
        }

    def _save_enhanced_results(self, result: dict, db_path=None):
        """Save to backtest_results and a detailed JSON report."""
        now = datetime.now(timezone.utc).isoformat()

        # Save per-window to DB
        with get_db(db_path) as conn:
            for w in result["windows"]:
                conn.execute(
                    """INSERT INTO backtest_results (
                        run_ts, train_start, train_end, test_start, test_end,
                        total_trades, win_rate, gross_pnl, net_pnl,
                        sharpe_ratio, max_drawdown_pct, avg_edge, brier_score,
                        params_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        now, w["train_start"], w["train_end"],
                        w["test_start"], w["test_end"],
                        w["total_trades"], w["win_rate"],
                        w["gross_pnl"], w["net_pnl"],
                        w["sharpe_ratio"], w["max_drawdown_pct"],
                        w["avg_edge"], w["brier_score"],
                        json.dumps({
                            "strategy": self.strategy,
                            "risk": self.risk,
                            "calibration": w.get("calibration", []),
                            "sortino_ratio": w.get("sortino_ratio"),
                        }),
                    ),
                )

        # Save detailed JSON report
        reports_dir = Path(__file__).parent.parent.parent / "reports"
        reports_dir.mkdir(exist_ok=True)

        # Strip full trades from report file (too large), keep aggregate data
        report = {
            "run_ts": now,
            "windows": result["windows"],
            "by_category": result["by_category"],
            "aggregate": result["aggregate"],
            "config": result["config"],
        }

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = reports_dir / f"backtest_enhanced_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        # Update latest symlink
        latest = reports_dir / "backtest_enhanced_latest.json"
        if latest.exists():
            latest.unlink()
        latest.symlink_to(report_path.name)

        logger.info(f"Report saved: {report_path}")

    def print_summary(self, result: dict):
        """Print formatted summary."""
        windows = result.get("windows", [])
        agg = result.get("aggregate", {})
        by_cat = result.get("by_category", {})

        if not windows:
            print("No results.")
            return

        print("\n" + "=" * 90)
        print("ENHANCED WALK-FORWARD BACKTEST")
        print("=" * 90)
        print(f"{'Window':<15} {'Trades':>7} {'Win%':>7} {'Net P&L':>10} "
              f"{'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} {'Brier':>8}")
        print("-" * 90)

        for w in windows:
            brier_str = f"{w['brier_score']:.4f}" if w.get("brier_score") else "N/A"
            print(
                f"{w['test_start'][:10]:<15} {w['total_trades']:>7} {w['win_rate']:>6.1%} "
                f"${w['net_pnl']:>+9.2f} {w['sharpe_ratio']:>8.2f} "
                f"{w.get('sortino_ratio', 0):>8.2f} "
                f"{w['max_drawdown_pct']:>7.1%} {brier_str:>8}"
            )

        print("-" * 90)
        if agg:
            print(f"{'TOTAL':<15} {agg['total_trades']:>7} {agg['win_rate']:>6.1%} "
                  f"${agg['total_pnl']:>+9.2f} {agg['sharpe_ratio']:>8.2f} "
                  f"{agg['sortino_ratio']:>8.2f} "
                  f"{agg['max_drawdown_pct']:>7.1%} {agg['brier_score']:>8.4f}")

            print(f"\nStarting: ${self.initial_bankroll:.2f}  "
                  f"Final: ${agg['final_bankroll']:.2f}  "
                  f"Return: {agg['total_return_pct']:+.1f}%  "
                  f"Profit Factor: {agg['profit_factor']:.2f}")

        if by_cat:
            print(f"\n{'Category':<15} {'Trades':>7} {'Win%':>7} {'P&L':>10} {'Brier':>8} {'Signals'}")
            print("-" * 90)
            for cat, data in sorted(by_cat.items(), key=lambda x: x[1]["total_pnl"], reverse=True):
                brier_str = f"{data['brier_score']:.4f}" if data.get("brier_score") else "N/A"
                signals = ", ".join(f"{k}:{v}" for k, v in data.get("signals_used", {}).items())
                print(
                    f"{cat:<15} {data['total_trades']:>7} {data['win_rate']:>6.1%} "
                    f"${data['total_pnl']:>+9.2f} {brier_str:>8} {signals}"
                )

        print("=" * 90)
