"""Prediction tracking — logs every ensemble prediction and reconciles with outcomes.

Tracks:
- Every prediction the ensemble makes (model_prob, signals, edge)
- Whether a trade was placed
- Settlement outcome when the market resolves
- Per-signal-source accuracy over time
"""

import json
import math
from datetime import datetime, timezone, timedelta
from typing import Optional

from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.tracker")


class PredictionTracker:
    """Logs predictions and computes model performance metrics."""

    def log_prediction(
        self,
        score: dict,
        trade_placed: bool = False,
        trade_side: Optional[str] = None,
        trade_price: Optional[float] = None,
        trade_contracts: Optional[int] = None,
    ):
        """Log a single ensemble prediction to the database."""
        now = datetime.now(timezone.utc).isoformat()
        signals_json = json.dumps(score.get("signals", {}))

        with get_db() as conn:
            conn.execute(
                """INSERT INTO prediction_log (
                    ticker, prediction_ts, model_prob, yes_bid, no_bid,
                    best_side, best_edge, net_edge, confidence, should_trade,
                    category, signals_json, trade_placed, trade_side,
                    trade_price, trade_contracts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    score.get("ticker"),
                    now,
                    score.get("model_prob"),
                    score.get("yes_bid"),
                    score.get("no_bid"),
                    score.get("best_side"),
                    score.get("best_edge"),
                    score.get("net_edge"),
                    score.get("confidence"),
                    1 if score.get("should_trade") else 0,
                    score.get("category"),
                    signals_json,
                    1 if trade_placed else 0,
                    trade_side,
                    trade_price,
                    trade_contracts,
                ),
            )

    def reconcile_settlements(self):
        """Check for settled markets and update prediction_log with outcomes.

        Matches prediction_log entries (where settlement_result IS NULL)
        against historical_markets and paper_trades that have settled.
        """
        settled_count = 0
        with get_db() as conn:
            # Get unreconciled predictions
            pending = conn.execute(
                """SELECT DISTINCT p.ticker
                   FROM prediction_log p
                   WHERE p.settlement_result IS NULL"""
            ).fetchall()

            if not pending:
                return 0

            tickers = [r["ticker"] for r in pending]

            # Check historical_markets for settlements
            for ticker in tickers:
                settled = conn.execute(
                    """SELECT result, settlement_time
                       FROM historical_markets
                       WHERE ticker = ? AND result IN ('yes', 'no')""",
                    (ticker,),
                ).fetchone()

                if not settled:
                    # Also check paper_trades for settlement
                    settled = conn.execute(
                        """SELECT settlement_result as result, settlement_time
                           FROM paper_trades
                           WHERE ticker = ? AND settlement_result IS NOT NULL
                           LIMIT 1""",
                        (ticker,),
                    ).fetchone()

                if settled:
                    result = settled["result"]
                    settle_time = settled["settlement_time"]

                    # Update all predictions for this ticker
                    rows = conn.execute(
                        """SELECT id, model_prob, best_side, trade_placed,
                                  trade_price, trade_contracts
                           FROM prediction_log
                           WHERE ticker = ? AND settlement_result IS NULL""",
                        (ticker,),
                    ).fetchall()

                    for row in rows:
                        outcome = 1 if result == "yes" else 0
                        brier = (row["model_prob"] - outcome) ** 2

                        # Compute P&L if trade was placed
                        pnl = None
                        if row["trade_placed"] and row["trade_price"] and row["trade_contracts"]:
                            side = row["best_side"]
                            price = row["trade_price"]
                            contracts = row["trade_contracts"]
                            if side == "yes":
                                won = result == "yes"
                            else:
                                won = result == "no"
                            if won:
                                pnl = (1.0 - price) * contracts
                            else:
                                pnl = -price * contracts

                        conn.execute(
                            """UPDATE prediction_log
                               SET settlement_result = ?, settlement_time = ?,
                                   outcome = ?, brier_contribution = ?, pnl = ?
                               WHERE id = ?""",
                            (result, settle_time, outcome, brier, pnl, row["id"]),
                        )
                        settled_count += 1

        logger.info(f"Reconciled {settled_count} predictions")
        return settled_count

    def compute_daily_performance(self, date: Optional[str] = None):
        """Aggregate prediction accuracy by signal source for a given date.

        Computes Brier score, accuracy, and calibration per signal source.
        """
        if date is None:
            date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

        with get_db() as conn:
            # Get all settled predictions for this date
            rows = conn.execute(
                """SELECT model_prob, outcome, confidence, category, signals_json
                   FROM prediction_log
                   WHERE settlement_result IS NOT NULL
                   AND DATE(prediction_ts) = ?""",
                (date,),
            ).fetchall()

            if not rows:
                logger.info(f"No settled predictions for {date}")
                return

            # Aggregate by signal source
            source_data: dict[str, dict[str, list]] = {}

            for row in rows:
                signals = json.loads(row["signals_json"]) if row["signals_json"] else {}
                outcome = row["outcome"]
                category = row["category"] or "unknown"

                # Track ensemble-level performance
                for group_key in ["ensemble", f"ensemble_{category}"]:
                    if group_key not in source_data:
                        source_data[group_key] = {"probs": [], "outcomes": [], "edges": [], "confs": []}
                    source_data[group_key]["probs"].append(row["model_prob"])
                    source_data[group_key]["outcomes"].append(outcome)

                # Track per-signal-source performance
                for source_name, signal in signals.items():
                    prob = signal.get("prob")
                    if prob is None:
                        continue

                    for group_key in [source_name, f"{source_name}_{category}"]:
                        if group_key not in source_data:
                            source_data[group_key] = {"probs": [], "outcomes": [], "edges": [], "confs": []}
                        source_data[group_key]["probs"].append(prob)
                        source_data[group_key]["outcomes"].append(outcome)

            # Compute metrics and store
            for group_key, data in source_data.items():
                probs = data["probs"]
                outcomes = data["outcomes"]
                n = len(probs)
                if n == 0:
                    continue

                # Parse source and category from group_key
                parts = group_key.split("_", 1)
                source = parts[0]
                cat = parts[1] if len(parts) > 1 else "all"

                brier = sum((p - o) ** 2 for p, o in zip(probs, outcomes)) / n
                accuracy = sum(
                    1 for p, o in zip(probs, outcomes)
                    if (p >= 0.5 and o == 1) or (p < 0.5 and o == 0)
                ) / n

                # Log loss (clipped to avoid log(0))
                eps = 1e-7
                ll = -sum(
                    o * math.log(max(p, eps)) + (1 - o) * math.log(max(1 - p, eps))
                    for p, o in zip(probs, outcomes)
                ) / n

                # Calibration bins
                calibration = self._calibration_bins(probs, outcomes)

                conn.execute(
                    """INSERT OR REPLACE INTO model_performance
                       (date, signal_source, category, num_predictions, num_settled,
                        brier_score, log_loss, accuracy, avg_edge, avg_confidence,
                        calibration_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        date, source, cat, n, n,
                        brier, ll, accuracy, 0.0, 0.0,
                        json.dumps(calibration),
                    ),
                )

            logger.info(f"Computed daily performance for {date}: {len(source_data)} groups")

    def get_performance_summary(
        self, days: int = 30, signal_source: Optional[str] = None
    ) -> dict:
        """Get aggregated performance metrics over recent days."""
        with get_db() as conn:
            query = """
                SELECT signal_source, category,
                       SUM(num_settled) as total_settled,
                       AVG(brier_score) as avg_brier,
                       AVG(log_loss) as avg_log_loss,
                       AVG(accuracy) as avg_accuracy
                FROM model_performance
                WHERE date >= DATE('now', ?)
            """
            params: list = [f"-{days} days"]
            if signal_source:
                query += " AND signal_source = ?"
                params.append(signal_source)
            query += " GROUP BY signal_source, category ORDER BY avg_brier"

            rows = conn.execute(query, params).fetchall()

        return {"performance": [dict(r) for r in rows]}

    def get_calibration_data(
        self, signal_source: str = "ensemble", days: int = 30
    ) -> list[dict]:
        """Get calibration data (predicted vs actual) for a signal source."""
        with get_db() as conn:
            if signal_source == "ensemble":
                rows = conn.execute(
                    """SELECT model_prob as prob, outcome
                       FROM prediction_log
                       WHERE settlement_result IS NOT NULL
                       AND prediction_ts >= DATETIME('now', ?)""",
                    (f"-{days} days",),
                ).fetchall()
            else:
                # Need to extract per-signal prob from signals_json
                rows = conn.execute(
                    """SELECT signals_json, outcome
                       FROM prediction_log
                       WHERE settlement_result IS NOT NULL
                       AND prediction_ts >= DATETIME('now', ?)""",
                    (f"-{days} days",),
                ).fetchall()
                extracted = []
                for r in rows:
                    signals = json.loads(r["signals_json"]) if r["signals_json"] else {}
                    if signal_source in signals:
                        extracted.append({
                            "prob": signals[signal_source]["prob"],
                            "outcome": r["outcome"],
                        })
                rows = extracted

        if not rows:
            return []

        probs = [r["prob"] if isinstance(r, dict) else r["prob"] for r in rows]
        outcomes = [r["outcome"] if isinstance(r, dict) else r["outcome"] for r in rows]
        return self._calibration_bins(probs, outcomes)

    def get_prediction_stats(self) -> dict:
        """Get overall prediction tracking statistics."""
        with get_db() as conn:
            total = conn.execute(
                "SELECT COUNT(*) as c FROM prediction_log"
            ).fetchone()["c"]
            settled = conn.execute(
                "SELECT COUNT(*) as c FROM prediction_log WHERE settlement_result IS NOT NULL"
            ).fetchone()["c"]
            traded = conn.execute(
                "SELECT COUNT(*) as c FROM prediction_log WHERE trade_placed = 1"
            ).fetchone()["c"]
            pending = total - settled

            # Overall Brier score
            brier_row = conn.execute(
                """SELECT AVG(brier_contribution) as brier
                   FROM prediction_log WHERE settlement_result IS NOT NULL"""
            ).fetchone()

            # Recent accuracy (last 7 days)
            recent = conn.execute(
                """SELECT COUNT(*) as n,
                          AVG(brier_contribution) as brier,
                          SUM(CASE WHEN (model_prob >= 0.5 AND outcome = 1)
                                     OR (model_prob < 0.5 AND outcome = 0)
                                   THEN 1 ELSE 0 END) as correct
                   FROM prediction_log
                   WHERE settlement_result IS NOT NULL
                   AND prediction_ts >= DATETIME('now', '-7 days')"""
            ).fetchone()

        return {
            "total_predictions": total,
            "settled": settled,
            "pending": pending,
            "traded": traded,
            "overall_brier": brier_row["brier"] if brier_row else None,
            "recent_7d": {
                "count": recent["n"] or 0,
                "brier": recent["brier"],
                "accuracy": (recent["correct"] / recent["n"]) if recent["n"] else None,
            },
        }

    @staticmethod
    def _calibration_bins(
        probs: list[float], outcomes: list[int], n_bins: int = 10
    ) -> list[dict]:
        bins: list[list[float]] = [[] for _ in range(n_bins)]
        outcome_bins: list[list[int]] = [[] for _ in range(n_bins)]

        for p, o in zip(probs, outcomes):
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
