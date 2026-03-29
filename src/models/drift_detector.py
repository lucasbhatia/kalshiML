"""Feature drift detection — detects when market characteristics shift.

Monitors feature distributions over time and alerts when they diverge
significantly from the training distribution. Uses Kolmogorov-Smirnov
test and Population Stability Index (PSI).

A drifting model is a dangerous model — better to stop trading than
to trade on stale signals.
"""

import json
import math
from datetime import datetime, timezone, timedelta
from typing import Optional
from pathlib import Path

import numpy as np

from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.drift")

REPORTS_DIR = Path(__file__).parent.parent.parent / "reports"


def ks_test(sample1: list[float], sample2: list[float]) -> tuple[float, bool]:
    """Two-sample Kolmogorov-Smirnov test.

    Returns (ks_statistic, is_significant_at_005).
    """
    if len(sample1) < 10 or len(sample2) < 10:
        return 0.0, False

    n1 = len(sample1)
    n2 = len(sample2)

    # Sort both samples
    s1 = np.sort(sample1)
    s2 = np.sort(sample2)

    # Combine and compute CDFs
    combined = np.sort(np.concatenate([s1, s2]))
    cdf1 = np.searchsorted(s1, combined, side="right") / n1
    cdf2 = np.searchsorted(s2, combined, side="right") / n2

    ks_stat = float(np.max(np.abs(cdf1 - cdf2)))

    # Critical value at alpha=0.05
    c_alpha = 1.36  # for alpha=0.05
    critical = c_alpha * math.sqrt((n1 + n2) / (n1 * n2))

    return ks_stat, ks_stat > critical


def psi(expected: list[float], actual: list[float], n_bins: int = 10) -> float:
    """Population Stability Index.

    PSI < 0.10: no significant shift
    PSI 0.10-0.25: moderate shift — investigate
    PSI > 0.25: significant shift — model likely stale

    Returns PSI value.
    """
    if len(expected) < 10 or len(actual) < 10:
        return 0.0

    # Create bins from the expected distribution
    all_vals = np.concatenate([expected, actual])
    bins = np.linspace(np.min(all_vals), np.max(all_vals) + 1e-10, n_bins + 1)

    expected_counts = np.histogram(expected, bins=bins)[0]
    actual_counts = np.histogram(actual, bins=bins)[0]

    # Normalize to proportions (add small epsilon to avoid log(0))
    eps = 1e-6
    expected_pct = expected_counts / len(expected) + eps
    actual_pct = actual_counts / len(actual) + eps

    # PSI formula
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


class DriftDetector:
    """Monitors feature distributions for drift."""

    # Features to monitor
    MONITORED_FEATURES = [
        "yes_bid", "spread", "volume", "hours_to_close",
        "ob_imbalance", "model_prob", "net_edge",
    ]

    def __init__(self, reference_days: int = 30, comparison_days: int = 7):
        """
        Args:
            reference_days: baseline period for comparison
            comparison_days: recent period to check for drift
        """
        self.reference_days = reference_days
        self.comparison_days = comparison_days

    def check_drift(self, db_path: Optional[str] = None) -> dict:
        """Run drift detection on all monitored features.

        Compares feature distributions from the reference period vs recent period.
        """
        results = {}
        any_drift = False

        with get_db(db_path) as conn:
            # Check if prediction_log has data
            total = conn.execute("SELECT COUNT(*) as c FROM prediction_log").fetchone()["c"]
            if total < 50:
                return {"status": "insufficient_data", "total_predictions": total, "features": {}}

            for feature in self.MONITORED_FEATURES:
                # Get reference period values
                ref_rows = conn.execute(
                    f"""SELECT {feature} FROM prediction_log
                        WHERE prediction_ts >= DATETIME('now', ?)
                        AND prediction_ts < DATETIME('now', ?)
                        AND {feature} IS NOT NULL""",
                    (f"-{self.reference_days} days", f"-{self.comparison_days} days"),
                ).fetchall()

                # Get recent period values
                recent_rows = conn.execute(
                    f"""SELECT {feature} FROM prediction_log
                        WHERE prediction_ts >= DATETIME('now', ?)
                        AND {feature} IS NOT NULL""",
                    (f"-{self.comparison_days} days",),
                ).fetchall()

                ref_vals = [r[feature] for r in ref_rows if r[feature] is not None]
                recent_vals = [r[feature] for r in recent_rows if r[feature] is not None]

                if len(ref_vals) < 10 or len(recent_vals) < 10:
                    results[feature] = {
                        "status": "insufficient_data",
                        "ref_count": len(ref_vals),
                        "recent_count": len(recent_vals),
                    }
                    continue

                # KS test
                ks_stat, ks_significant = ks_test(ref_vals, recent_vals)

                # PSI
                psi_val = psi(ref_vals, recent_vals)

                # Summary stats
                ref_mean = float(np.mean(ref_vals))
                recent_mean = float(np.mean(recent_vals))
                mean_shift = recent_mean - ref_mean

                drifted = ks_significant or psi_val > 0.25
                if drifted:
                    any_drift = True

                results[feature] = {
                    "status": "drift_detected" if drifted else "stable",
                    "ks_statistic": ks_stat,
                    "ks_significant": ks_significant,
                    "psi": psi_val,
                    "ref_mean": ref_mean,
                    "recent_mean": recent_mean,
                    "mean_shift": mean_shift,
                    "ref_count": len(ref_vals),
                    "recent_count": len(recent_vals),
                }

        report = {
            "status": "drift_detected" if any_drift else "stable",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "reference_period_days": self.reference_days,
            "comparison_period_days": self.comparison_days,
            "features": results,
            "drifted_features": [
                f for f, r in results.items()
                if isinstance(r, dict) and r.get("status") == "drift_detected"
            ],
            "recommendation": (
                "WARNING: Feature drift detected. Consider retraining the model."
                if any_drift else
                "All features stable. Model is current."
            ),
        }

        self._save_report(report)
        return report

    def _save_report(self, report: dict):
        REPORTS_DIR.mkdir(exist_ok=True)
        path = REPORTS_DIR / "drift_report_latest.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
