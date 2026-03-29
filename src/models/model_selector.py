"""Model selector — trains all models, evaluates, persists the best per category.

This is the orchestrator that:
1. Builds the training dataset from historical data
2. Runs cross-validated evaluation on all ML models
3. Picks the best model per market category (or overall)
4. Trains the winner on full data and saves it
5. Provides a simple interface for the ensemble to get predictions
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.models.features import build_training_dataset, build_feature_vector
from src.models.ml_models import (
    BasePredictor, get_model, get_all_models, ALL_MODELS, MODEL_DIR,
)
from src.models.model_evaluator import (
    compare_models, compare_models_by_category, print_comparison_report,
)
from src.utils.logger import get_logger

logger = get_logger("kalshi.model_selector")

SELECTOR_STATE_PATH = MODEL_DIR / "selector_state.json"


class ModelSelector:
    """Trains, evaluates, and manages the best ML model per market category."""

    def __init__(self):
        self.best_models: dict[str, BasePredictor] = {}  # category -> model
        self.evaluation_results: dict = {}
        self._ready = False

    def train_and_select(
        self,
        db_path: Optional[str] = None,
        n_folds: int = 5,
        min_samples: int = 50,
        model_names: Optional[list[str]] = None,
    ) -> dict:
        """Full pipeline: build data, evaluate all models, select best, save.

        Returns the evaluation results dict.
        """
        # 1. Build training data
        logger.info("Building training dataset from historical markets...")
        features_list, labels = build_training_dataset(db_path)

        if len(features_list) < min_samples:
            logger.warning(
                f"Only {len(features_list)} samples (need {min_samples}). "
                "Skipping ML training."
            )
            return {"error": "insufficient_data", "n_samples": len(features_list)}

        X = pd.DataFrame(features_list).fillna(0)
        y = np.array(labels)

        # 2. Evaluate all models by category
        logger.info(f"Evaluating models on {len(X)} samples...")
        cat_results = compare_models_by_category(X, y, n_folds=n_folds)
        self.evaluation_results = cat_results

        # Print overall report
        if "overall" in cat_results["category_results"]:
            print_comparison_report(cat_results["category_results"]["overall"])

        # Print per-category reports
        for cat, result in cat_results["category_results"].items():
            if cat != "overall" and "best_model" in result:
                print(f"\n--- {cat.upper()} ---")
                print_comparison_report(result)

        # 3. Train best model per category on full data
        best_map = cat_results.get("best_per_category", {})

        for category, info in best_map.items():
            model_name = info["model"]
            logger.info(f"Training best model for {category}: {model_name}")

            if category == "overall":
                X_cat, y_cat = X, y
            else:
                col = f"cat_{category}"
                if col in X.columns:
                    mask = X[col] == 1
                    X_cat = X[mask].reset_index(drop=True)
                    y_cat = y[mask.values]
                else:
                    X_cat, y_cat = X, y

            if len(X_cat) < 10:
                logger.warning(f"Skipping {category}: only {len(X_cat)} samples")
                continue

            model = get_model(model_name)
            model.fit(X_cat, y_cat)
            model.save(str(MODEL_DIR / f"best_{category}.pkl"))
            self.best_models[category] = model

        # Always train an overall best model
        if "overall" in best_map:
            overall_name = best_map["overall"]["model"]
            if "overall" not in self.best_models:
                model = get_model(overall_name)
                model.fit(X, y)
                model.save(str(MODEL_DIR / f"best_overall.pkl"))
                self.best_models["overall"] = model

        # 4. Save selector state
        self._save_state(best_map)
        self._ready = True

        logger.info(f"Model selection complete. Best models: "
                    f"{', '.join(f'{k}={v['model']}' for k, v in best_map.items())}")

        return cat_results

    def load(self) -> bool:
        """Load previously trained best models from disk."""
        if not SELECTOR_STATE_PATH.exists():
            return False

        with open(SELECTOR_STATE_PATH) as f:
            state = json.load(f)

        loaded = 0
        for category, info in state.get("best_per_category", {}).items():
            model_name = info["model"]
            model = get_model(model_name)
            path = str(MODEL_DIR / f"best_{category}.pkl")
            if model.load(path):
                self.best_models[category] = model
                loaded += 1

        self._ready = loaded > 0
        logger.info(f"Loaded {loaded} best models from disk")
        return self._ready

    def predict(
        self,
        market: dict,
        features: Optional[dict] = None,
    ) -> Optional[dict]:
        """Get ML model prediction for a market.

        Args:
            market: enriched market dict with 'category' field
            features: pre-computed feature dict (if None, builds from market)

        Returns:
            {"model_name": str, "probability": float, "category_model": bool}
            or None if no model available.
        """
        if not self._ready:
            return None

        category = market.get("category", "")

        # Try category-specific model first, fall back to overall
        model = self.best_models.get(category)
        used_category_model = model is not None
        if model is None:
            model = self.best_models.get("overall")
        if model is None:
            return None

        if features is None:
            features = build_feature_vector(market, include_historical=False)

        try:
            prob = model.predict_single(features)
            return {
                "model_name": model.get_name(),
                "probability": prob,
                "category_model": used_category_model,
            }
        except Exception as e:
            logger.debug(f"ML prediction failed for {market.get('ticker')}: {e}")
            return None

    def get_feature_importance(self, category: str = "overall") -> dict:
        """Get feature importance from the best model for a category."""
        model = self.best_models.get(category)
        if model is None:
            return {}
        if hasattr(model, "feature_importance"):
            return model.feature_importance()
        return {}

    def _save_state(self, best_map: dict):
        """Save selector state to JSON."""
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        state = {
            "best_per_category": best_map,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "model_dir": str(MODEL_DIR),
        }
        with open(SELECTOR_STATE_PATH, "w") as f:
            json.dump(state, f, indent=2)

    @property
    def is_ready(self) -> bool:
        return self._ready

    def summary(self) -> dict:
        """Return a summary of loaded models."""
        return {
            "ready": self._ready,
            "models": {
                cat: model.get_name()
                for cat, model in self.best_models.items()
            },
        }
