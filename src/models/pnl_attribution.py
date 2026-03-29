"""PnL attribution — decomposes ensemble profit into per-signal contributions.

Uses marginal contribution: for each signal, computes "what would PnL have been
without this signal?" The difference is that signal's contribution.

This tells you which signals are actually making money vs. which are noise.
"""

import json
from datetime import datetime, timezone
from typing import Optional
from collections import defaultdict

from src.backtest.metrics import brier_score
from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.attribution")


class PnLAttributor:
    """Decomposes PnL into per-signal contributions."""

    def compute_attribution(self, days: int = 30, db_path: Optional[str] = None) -> dict:
        """Compute PnL attribution for settled traded predictions.

        For each signal source, computes:
        - How many trades used this signal
        - PnL of trades that used this signal vs trades that didn't
        - Marginal accuracy contribution (Brier improvement)
        - Average signal agreement with outcome

        Returns per-signal attribution breakdown.
        """
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT model_prob, signals_json, outcome, pnl,
                          settlement_result, best_side, category
                   FROM prediction_log
                   WHERE settlement_result IS NOT NULL
                   AND trade_placed = 1
                   AND prediction_ts >= DATETIME('now', ?)""",
                (f"-{days} days",),
            ).fetchall()

        if not rows:
            return {"total_trades": 0, "signals": {}}

        rows = [dict(r) for r in rows]

        # Parse signals for each trade
        for r in rows:
            r["_signals"] = json.loads(r["signals_json"]) if r["signals_json"] else {}

        # Identify all signal sources used
        all_sources = set()
        for r in rows:
            all_sources.update(r["_signals"].keys())

        # For each signal, partition trades into with/without
        attribution = {}
        total_pnl = sum(r["pnl"] or 0 for r in rows)
        total_probs = [r["model_prob"] for r in rows]
        total_outcomes = [r["outcome"] for r in rows]
        total_brier = brier_score(total_probs, total_outcomes)

        for source in all_sources:
            with_signal = [r for r in rows if source in r["_signals"]]
            without_signal = [r for r in rows if source not in r["_signals"]]

            with_pnl = sum(r["pnl"] or 0 for r in with_signal)
            without_pnl = sum(r["pnl"] or 0 for r in without_signal)

            # Brier scores for trades with vs without this signal
            with_probs = [r["model_prob"] for r in with_signal]
            with_outcomes = [r["outcome"] for r in with_signal]
            with_brier = brier_score(with_probs, with_outcomes) if with_probs else None

            without_probs = [r["model_prob"] for r in without_signal]
            without_outcomes = [r["outcome"] for r in without_signal]
            without_brier = brier_score(without_probs, without_outcomes) if without_probs else None

            # Per-signal accuracy: does the signal's own prob predict well?
            signal_probs = []
            signal_outcomes = []
            for r in with_signal:
                sig = r["_signals"].get(source, {})
                if "prob" in sig and r["outcome"] is not None:
                    signal_probs.append(sig["prob"])
                    signal_outcomes.append(r["outcome"])
            signal_brier = brier_score(signal_probs, signal_outcomes) if signal_probs else None

            # Win rate for trades using this signal
            with_pnls = [r["pnl"] for r in with_signal if r["pnl"] is not None]
            signal_win_rate = (
                sum(1 for p in with_pnls if p > 0) / len(with_pnls)
                if with_pnls else 0
            )

            # Marginal contribution: how much does adding this signal improve Brier?
            brier_improvement = None
            if without_brier is not None and with_brier is not None:
                brier_improvement = without_brier - with_brier  # Positive = signal helps

            attribution[source] = {
                "trades_with": len(with_signal),
                "trades_without": len(without_signal),
                "pnl_with": with_pnl,
                "pnl_without": without_pnl,
                "avg_pnl_with": with_pnl / len(with_signal) if with_signal else 0,
                "avg_pnl_without": without_pnl / len(without_signal) if without_signal else 0,
                "marginal_pnl": (
                    (with_pnl / len(with_signal) if with_signal else 0) -
                    (without_pnl / len(without_signal) if without_signal else 0)
                ),
                "win_rate": signal_win_rate,
                "ensemble_brier_with": with_brier,
                "ensemble_brier_without": without_brier,
                "signal_own_brier": signal_brier,
                "brier_improvement": brier_improvement,
            }

        # Sort by marginal PnL contribution
        ranked = sorted(
            attribution.items(),
            key=lambda x: x[1]["marginal_pnl"],
            reverse=True,
        )

        return {
            "days": days,
            "total_trades": len(rows),
            "total_pnl": total_pnl,
            "total_brier": total_brier,
            "signals": dict(ranked),
            "ranking": [s for s, _ in ranked],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def get_category_attribution(self, days: int = 30, db_path: Optional[str] = None) -> dict:
        """Attribution broken down by market category."""
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT category, signals_json, pnl, outcome
                   FROM prediction_log
                   WHERE settlement_result IS NOT NULL
                   AND trade_placed = 1
                   AND pnl IS NOT NULL
                   AND prediction_ts >= DATETIME('now', ?)""",
                (f"-{days} days",),
            ).fetchall()

        by_category: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

        for r in rows:
            cat = r["category"] or "unknown"
            signals = json.loads(r["signals_json"]) if r["signals_json"] else {}
            for source in signals:
                by_category[cat][source].append(r["pnl"])

        result = {}
        for cat, signals in by_category.items():
            result[cat] = {}
            for source, pnls in signals.items():
                result[cat][source] = {
                    "trades": len(pnls),
                    "total_pnl": sum(pnls),
                    "avg_pnl": sum(pnls) / len(pnls) if pnls else 0,
                    "win_rate": sum(1 for p in pnls if p > 0) / len(pnls) if pnls else 0,
                }

        return result
