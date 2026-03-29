"""Out-of-sample hold-out validation.

Freezes the current model and evaluates predictions against actual outcomes
over a specified period. Generates a go/no-go report for live trading.

Usage:
    validator = HoldoutValidator()
    report = validator.evaluate_holdout(days=14)
    if report["go_live"]:
        print("Model passes validation — safe to go live")
"""

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

from src.backtest.metrics import brier_score, calibration_bins, sharpe_ratio, win_rate
from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.holdout")

REPORTS_DIR = Path(__file__).parent.parent.parent / "reports"


class HoldoutValidator:
    """Evaluates model quality on unseen predictions."""

    # Thresholds for go/no-go decision
    MAX_BRIER = 0.23           # Must beat random baseline (0.25) with margin
    MIN_ACCURACY = 0.52        # Better than coin flip
    MIN_PREDICTIONS = 50       # Minimum sample size for significance
    MAX_CALIBRATION_ERROR = 0.10  # Average absolute calibration error
    MIN_POSITIVE_EDGE = 0.55   # Fraction of predictions with realized positive edge

    def evaluate_holdout(self, days: int = 14, db_path: Optional[str] = None) -> dict:
        """Evaluate settled predictions from the last N days.

        Returns a comprehensive report with go/no-go recommendation.
        """
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT ticker, model_prob, best_side, best_edge, net_edge,
                          confidence, category, signals_json,
                          settlement_result, outcome, brier_contribution, pnl,
                          trade_placed, prediction_ts
                   FROM prediction_log
                   WHERE settlement_result IS NOT NULL
                   AND prediction_ts >= DATETIME('now', ?)
                   ORDER BY prediction_ts""",
                (f"-{days} days",),
            ).fetchall()

        if not rows:
            return self._empty_report(days, "No settled predictions in holdout period")

        rows = [dict(r) for r in rows]
        n = len(rows)

        # Core metrics
        probs = [r["model_prob"] for r in rows]
        outcomes = [r["outcome"] for r in rows]
        brier = brier_score(probs, outcomes)
        accuracy = sum(
            1 for p, o in zip(probs, outcomes)
            if (p >= 0.5 and o == 1) or (p < 0.5 and o == 0)
        ) / n

        # Calibration
        cal_bins = calibration_bins(probs, outcomes)
        cal_errors = [abs(b["predicted_mean"] - b["actual_mean"]) for b in cal_bins]
        avg_cal_error = sum(cal_errors) / len(cal_errors) if cal_errors else 0

        # Edge analysis — did predicted edges materialize?
        positive_edge_count = sum(
            1 for r in rows
            if (r["best_side"] == "yes" and r["outcome"] == 1)
            or (r["best_side"] == "no" and r["outcome"] == 0)
        )
        positive_edge_frac = positive_edge_count / n

        # PnL for traded predictions
        traded = [r for r in rows if r["trade_placed"]]
        traded_pnls = [r["pnl"] for r in traded if r["pnl"] is not None]
        traded_win_rate = win_rate(traded_pnls) if traded_pnls else 0

        # Per-category breakdown
        by_category = {}
        for r in rows:
            cat = r["category"] or "unknown"
            if cat not in by_category:
                by_category[cat] = {"probs": [], "outcomes": [], "pnls": []}
            by_category[cat]["probs"].append(r["model_prob"])
            by_category[cat]["outcomes"].append(r["outcome"])
            if r["pnl"] is not None:
                by_category[cat]["pnls"].append(r["pnl"])

        category_metrics = {}
        for cat, data in by_category.items():
            cat_n = len(data["probs"])
            category_metrics[cat] = {
                "count": cat_n,
                "brier": brier_score(data["probs"], data["outcomes"]),
                "accuracy": sum(
                    1 for p, o in zip(data["probs"], data["outcomes"])
                    if (p >= 0.5 and o == 1) or (p < 0.5 and o == 0)
                ) / cat_n,
                "pnl": sum(data["pnls"]) if data["pnls"] else 0,
            }

        # Per-confidence level
        by_confidence = {}
        for conf in ("high", "medium", "low"):
            conf_rows = [r for r in rows if r["confidence"] == conf]
            if conf_rows:
                conf_probs = [r["model_prob"] for r in conf_rows]
                conf_outcomes = [r["outcome"] for r in conf_rows]
                by_confidence[conf] = {
                    "count": len(conf_rows),
                    "brier": brier_score(conf_probs, conf_outcomes),
                    "accuracy": sum(
                        1 for p, o in zip(conf_probs, conf_outcomes)
                        if (p >= 0.5 and o == 1) or (p < 0.5 and o == 0)
                    ) / len(conf_rows),
                }

        # Go/no-go checks
        checks = {
            "sufficient_samples": n >= self.MIN_PREDICTIONS,
            "brier_below_threshold": brier < self.MAX_BRIER,
            "accuracy_above_random": accuracy > self.MIN_ACCURACY,
            "calibration_acceptable": avg_cal_error < self.MAX_CALIBRATION_ERROR,
            "positive_edge_ratio": positive_edge_frac > self.MIN_POSITIVE_EDGE,
        }
        passed = sum(checks.values())
        total_checks = len(checks)
        go_live = all(checks.values())

        report = {
            "holdout_days": days,
            "total_predictions": n,
            "total_traded": len(traded),
            "brier_score": brier,
            "accuracy": accuracy,
            "avg_calibration_error": avg_cal_error,
            "positive_edge_fraction": positive_edge_frac,
            "traded_win_rate": traded_win_rate,
            "traded_pnl": sum(traded_pnls) if traded_pnls else 0,
            "calibration": cal_bins,
            "by_category": category_metrics,
            "by_confidence": by_confidence,
            "checks": checks,
            "checks_passed": f"{passed}/{total_checks}",
            "go_live": go_live,
            "recommendation": (
                "PASS — Model meets all validation criteria. Safe to go live."
                if go_live else
                f"FAIL — {total_checks - passed} check(s) failed. Do not go live."
            ),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        # Save report
        self._save_report(report)

        return report

    def _empty_report(self, days: int, reason: str) -> dict:
        return {
            "holdout_days": days,
            "total_predictions": 0,
            "go_live": False,
            "recommendation": f"FAIL — {reason}",
            "checks": {"sufficient_samples": False},
            "checks_passed": "0/5",
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _save_report(self, report: dict):
        REPORTS_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = REPORTS_DIR / f"holdout_report_{ts}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        latest = REPORTS_DIR / "holdout_report_latest.json"
        if latest.exists():
            latest.unlink()
        latest.symlink_to(path.name)

        status = "PASS" if report["go_live"] else "FAIL"
        logger.info(f"Hold-out report: {status} — {report['checks_passed']} checks passed")
        logger.info(f"  Brier={report['brier_score']:.4f}, Accuracy={report['accuracy']:.1%}, "
                     f"Calibration Error={report.get('avg_calibration_error', 0):.4f}")
