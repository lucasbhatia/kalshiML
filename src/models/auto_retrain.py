"""Automated model retraining with champion/challenger pattern.

Weekly job:
1. Train new models on latest data (challenger)
2. Evaluate challenger vs current model (champion) on holdout
3. Deploy challenger only if it improves key metrics
4. Log comparison results for audit trail

This prevents model staleness while protecting against regression.
"""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.models.model_selector import ModelSelector
from src.models.features import build_training_dataset
from src.backtest.metrics import brier_score, calibration_bins
from src.utils.db import get_db
from src.utils.logger import get_logger

logger = get_logger("kalshi.retrain")

MODELS_DIR = Path(__file__).parent.parent.parent / "models"
REPORTS_DIR = Path(__file__).parent.parent.parent / "reports"


class AutoRetrainer:
    """Champion/challenger model retraining."""

    # Challenger must beat champion by at least this margin
    MIN_BRIER_IMPROVEMENT = 0.005
    MIN_TRAINING_SAMPLES = 200

    def retrain_and_compare(self, db_path: Optional[str] = None) -> dict:
        """Retrain models and compare against current champion.

        Returns comparison report with deploy/no-deploy recommendation.
        """
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "champion": {},
            "challenger": {},
            "deploy": False,
            "reason": "",
        }

        # Step 1: Load champion performance from latest holdout data
        champion_metrics = self._evaluate_champion(db_path)
        report["champion"] = champion_metrics

        if not champion_metrics.get("has_data"):
            logger.info("No champion evaluation data available. Training fresh model.")
            report["reason"] = "No existing model — training from scratch"
            report["deploy"] = True
            self._train_and_deploy(db_path)
            report["challenger"] = {"trained": True}
            self._save_report(report)
            return report

        # Step 2: Train challenger on latest data
        logger.info("Training challenger models...")
        challenger_selector = ModelSelector()
        features_list, labels = build_training_dataset(db_path)

        if len(features_list) < self.MIN_TRAINING_SAMPLES:
            report["reason"] = f"Insufficient training data ({len(features_list)} < {self.MIN_TRAINING_SAMPLES})"
            self._save_report(report)
            return report

        try:
            results = challenger_selector.train_and_select(
                features_list=features_list, labels=labels
            )
        except Exception as e:
            report["reason"] = f"Training failed: {e}"
            self._save_report(report)
            return report

        # Step 3: Evaluate challenger on recent settled predictions
        challenger_metrics = self._evaluate_on_recent(challenger_selector, db_path)
        report["challenger"] = challenger_metrics

        if not challenger_metrics.get("has_data"):
            report["reason"] = "Cannot evaluate challenger — no recent settled markets"
            self._save_report(report)
            return report

        # Step 4: Compare
        champion_brier = champion_metrics.get("brier_score", 1.0)
        challenger_brier = challenger_metrics.get("brier_score", 1.0)
        improvement = champion_brier - challenger_brier

        if improvement >= self.MIN_BRIER_IMPROVEMENT:
            report["deploy"] = True
            report["reason"] = (
                f"Challenger improves Brier by {improvement:.4f} "
                f"({champion_brier:.4f} -> {challenger_brier:.4f})"
            )
            logger.info(f"DEPLOY: {report['reason']}")
            self._deploy_challenger(challenger_selector)
        else:
            report["deploy"] = False
            report["reason"] = (
                f"Challenger does not improve sufficiently "
                f"(improvement={improvement:.4f}, need {self.MIN_BRIER_IMPROVEMENT})"
            )
            logger.info(f"KEEP CHAMPION: {report['reason']}")

        self._save_report(report)
        return report

    def _evaluate_champion(self, db_path: Optional[str] = None) -> dict:
        """Evaluate current champion model on recent predictions."""
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT model_prob, outcome
                   FROM prediction_log
                   WHERE settlement_result IS NOT NULL
                   AND prediction_ts >= DATETIME('now', '-14 days')"""
            ).fetchall()

        if len(rows) < 20:
            return {"has_data": False, "count": len(rows)}

        probs = [r["model_prob"] for r in rows]
        outcomes = [r["outcome"] for r in rows]

        return {
            "has_data": True,
            "count": len(rows),
            "brier_score": brier_score(probs, outcomes),
            "accuracy": sum(
                1 for p, o in zip(probs, outcomes)
                if (p >= 0.5 and o == 1) or (p < 0.5 and o == 0)
            ) / len(rows),
        }

    def _evaluate_on_recent(self, selector: ModelSelector, db_path: Optional[str] = None) -> dict:
        """Evaluate a challenger model on recent settled markets."""
        with get_db(db_path) as conn:
            rows = conn.execute(
                """SELECT ticker, title, series_ticker, category,
                          result, yes_price_at_close, volume
                   FROM historical_markets
                   WHERE result IN ('yes', 'no')
                   AND close_time >= DATETIME('now', '-14 days')
                   AND yes_price_at_close IS NOT NULL"""
            ).fetchall()

        if len(rows) < 20:
            return {"has_data": False, "count": len(rows)}

        probs = []
        outcomes = []
        for row in rows:
            market = {
                "ticker": row["ticker"],
                "title": row["title"],
                "category": row["category"] or "unknown",
                "yes_bid": row["yes_price_at_close"],
                "no_bid": 1.0 - row["yes_price_at_close"],
                "volume": row["volume"] or 0,
            }
            result = selector.predict(market)
            if result:
                probs.append(result["probability"])
                outcomes.append(1 if row["result"] == "yes" else 0)

        if len(probs) < 10:
            return {"has_data": False, "count": len(probs)}

        return {
            "has_data": True,
            "count": len(probs),
            "brier_score": brier_score(probs, outcomes),
            "accuracy": sum(
                1 for p, o in zip(probs, outcomes)
                if (p >= 0.5 and o == 1) or (p < 0.5 and o == 0)
            ) / len(probs),
        }

    def _train_and_deploy(self, db_path: Optional[str] = None):
        """Train fresh models and deploy them."""
        selector = ModelSelector()
        features_list, labels = build_training_dataset(db_path)
        if len(features_list) >= self.MIN_TRAINING_SAMPLES:
            selector.train_and_select(features_list=features_list, labels=labels)
            logger.info("Fresh models trained and deployed")

    def _deploy_challenger(self, selector: ModelSelector):
        """Save the challenger as the new champion."""
        # Backup current models
        backup_dir = MODELS_DIR / "backup"
        backup_dir.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        for f in MODELS_DIR.glob("*.pkl"):
            shutil.copy2(f, backup_dir / f"{f.stem}_{ts}{f.suffix}")

        state_file = MODELS_DIR / "selector_state.json"
        if state_file.exists():
            shutil.copy2(state_file, backup_dir / f"selector_state_{ts}.json")

        # Save new models
        selector.save()
        logger.info("Challenger deployed as new champion")

    def _save_report(self, report: dict):
        REPORTS_DIR.mkdir(exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = REPORTS_DIR / f"retrain_report_{ts}.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        latest = REPORTS_DIR / "retrain_report_latest.json"
        if latest.exists():
            latest.unlink()
        latest.symlink_to(path.name)
