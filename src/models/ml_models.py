"""ML models for Kalshi market prediction.

Implements Ridge Regression, XGBoost, LightGBM, and a Stacking Ensemble.
All models share a common interface: fit(X, y), predict_proba(X), get_name().

Probabilities are calibrated using Platt scaling (sigmoid) or isotonic
regression so that outputs are true probabilities, not just scores.
"""

import json
import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    StackingClassifier,
    RandomForestClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger("kalshi.ml_models")

MODEL_DIR = Path(__file__).parent.parent.parent / "models"


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BasePredictor:
    """Common interface for all ML predictors."""

    name: str = "base"

    def __init__(self):
        self.pipeline = None
        self._fitted = False
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "BasePredictor":
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(YES) for each row."""
        if not self._fitted:
            raise RuntimeError(f"{self.name} not fitted")
        Xp = self._prepare(X)
        proba = self.pipeline.predict_proba(Xp)
        # predict_proba returns [[P(0), P(1)], ...] — we want P(1)
        return proba[:, 1]

    def predict_single(self, features: dict) -> float:
        """Predict P(YES) for a single market's feature dict."""
        df = pd.DataFrame([features])
        df = df.reindex(columns=self.feature_names, fill_value=0)
        return float(self.predict_proba(df)[0])

    def get_name(self) -> str:
        return self.name

    def save(self, path: Optional[str] = None):
        """Persist model to disk."""
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        path = path or str(MODEL_DIR / f"{self.name}.pkl")
        with open(path, "wb") as f:
            pickle.dump({
                "pipeline": self.pipeline,
                "feature_names": self.feature_names,
                "fitted": self._fitted,
            }, f)
        logger.info(f"Saved {self.name} to {path}")

    def load(self, path: Optional[str] = None) -> bool:
        """Load model from disk."""
        path = path or str(MODEL_DIR / f"{self.name}.pkl")
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.pipeline = data["pipeline"]
        self.feature_names = data["feature_names"]
        self._fitted = data["fitted"]
        logger.info(f"Loaded {self.name} from {path}")
        return True

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure columns match training and fill missing with 0."""
        return X.reindex(columns=self.feature_names, fill_value=0)

    def _store_feature_names(self, X: pd.DataFrame):
        self.feature_names = list(X.columns)


# ---------------------------------------------------------------------------
# Logistic Regression (interpretable baseline)
# ---------------------------------------------------------------------------

class LogisticPredictor(BasePredictor):
    """L2-regularized logistic regression with scaling."""

    name = "logistic"

    def __init__(self, C: float = 1.0):
        super().__init__()
        self.C = C

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogisticPredictor":
        self._store_feature_names(X)
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=self.C,
                max_iter=1000,
                solver="lbfgs",
                class_weight="balanced",
            )),
        ])
        self.pipeline.fit(X, y)
        self._fitted = True
        logger.info(f"Fitted {self.name} on {len(X)} samples, {X.shape[1]} features")
        return self


# ---------------------------------------------------------------------------
# Ridge Classifier (calibrated)
# ---------------------------------------------------------------------------

class RidgePredictor(BasePredictor):
    """Ridge classifier with Platt scaling for probability calibration."""

    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RidgePredictor":
        self._store_feature_names(X)
        base_model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", RidgeClassifier(alpha=self.alpha, class_weight="balanced")),
        ])
        # RidgeClassifier doesn't have predict_proba — calibrate it
        self.pipeline = CalibratedClassifierCV(
            base_model, cv=min(5, max(2, sum(y >= 1))), method="sigmoid"
        )
        self.pipeline.fit(X, y)
        self._fitted = True
        logger.info(f"Fitted {self.name} (alpha={self.alpha}) on {len(X)} samples")
        return self


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

class XGBoostPredictor(BasePredictor):
    """XGBoost gradient boosted trees."""

    name = "xgboost"

    def __init__(self, n_estimators: int = 200, max_depth: int = 4,
                 learning_rate: float = 0.05):
        super().__init__()
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        }

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "XGBoostPredictor":
        try:
            from xgboost import XGBClassifier
        except ImportError:
            logger.error("xgboost not installed. pip install xgboost")
            raise

        self._store_feature_names(X)

        # Scale weight for imbalanced classes
        n_pos = sum(y == 1)
        n_neg = sum(y == 0)
        scale = n_neg / n_pos if n_pos > 0 else 1.0

        self.pipeline = Pipeline([
            ("model", XGBClassifier(
                **self.params,
                scale_pos_weight=scale,
                eval_metric="logloss",
                use_label_encoder=False,
                verbosity=0,
                random_state=42,
            )),
        ])
        self.pipeline.fit(X, y)
        self._fitted = True
        logger.info(f"Fitted {self.name} on {len(X)} samples")
        return self

    def feature_importance(self) -> dict[str, float]:
        """Return feature importance scores."""
        if not self._fitted:
            return {}
        model = self.pipeline.named_steps["model"]
        importances = model.feature_importances_
        return dict(sorted(
            zip(self.feature_names, importances),
            key=lambda x: x[1], reverse=True,
        ))


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

class LightGBMPredictor(BasePredictor):
    """LightGBM gradient boosted trees."""

    name = "lightgbm"

    def __init__(self, n_estimators: int = 200, max_depth: int = 4,
                 learning_rate: float = 0.05):
        super().__init__()
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        }

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightGBMPredictor":
        try:
            from lightgbm import LGBMClassifier
        except ImportError:
            logger.error("lightgbm not installed. pip install lightgbm")
            raise

        self._store_feature_names(X)

        self.pipeline = Pipeline([
            ("model", LGBMClassifier(
                **self.params,
                class_weight="balanced",
                verbose=-1,
                random_state=42,
            )),
        ])
        self.pipeline.fit(X, y)
        self._fitted = True
        logger.info(f"Fitted {self.name} on {len(X)} samples")
        return self

    def feature_importance(self) -> dict[str, float]:
        """Return feature importance scores."""
        if not self._fitted:
            return {}
        model = self.pipeline.named_steps["model"]
        importances = model.feature_importances_
        return dict(sorted(
            zip(self.feature_names, importances),
            key=lambda x: x[1], reverse=True,
        ))


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

class RandomForestPredictor(BasePredictor):
    """Random forest classifier."""

    name = "random_forest"

    def __init__(self, n_estimators: int = 200, max_depth: int = 6):
        super().__init__()
        self.n_estimators = n_estimators
        self.max_depth = max_depth

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RandomForestPredictor":
        self._store_feature_names(X)
        self.pipeline = Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ])
        self.pipeline.fit(X, y)
        self._fitted = True
        logger.info(f"Fitted {self.name} on {len(X)} samples")
        return self

    def feature_importance(self) -> dict[str, float]:
        if not self._fitted:
            return {}
        model = self.pipeline.named_steps["model"]
        importances = model.feature_importances_
        return dict(sorted(
            zip(self.feature_names, importances),
            key=lambda x: x[1], reverse=True,
        ))


# ---------------------------------------------------------------------------
# Stacking Ensemble
# ---------------------------------------------------------------------------

class StackingEnsemblePredictor(BasePredictor):
    """Stacking ensemble: XGBoost + LightGBM + RandomForest + Logistic meta-learner.

    Level-0: XGBoost, LightGBM, RandomForest each produce P(YES)
    Level-1: Logistic regression combines level-0 predictions into final P(YES)

    This automatically learns the optimal weighting of each model.
    """

    name = "stacking_ensemble"

    def __init__(self):
        super().__init__()

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "StackingEnsemblePredictor":
        try:
            from xgboost import XGBClassifier
            from lightgbm import LGBMClassifier
        except ImportError as e:
            logger.error(f"Missing dependency for stacking: {e}")
            raise

        self._store_feature_names(X)

        n_pos = sum(y == 1)
        n_neg = sum(y == 0)
        scale = n_neg / n_pos if n_pos > 0 else 1.0

        estimators = [
            ("xgb", XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.05,
                scale_pos_weight=scale, eval_metric="logloss",
                use_label_encoder=False, verbosity=0, random_state=42,
            )),
            ("lgbm", LGBMClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.05,
                class_weight="balanced", verbose=-1, random_state=42,
            )),
            ("rf", RandomForestClassifier(
                n_estimators=150, max_depth=6,
                class_weight="balanced", random_state=42, n_jobs=-1,
            )),
        ]

        cv_folds = min(5, max(2, min(n_pos, n_neg)))

        self.pipeline = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(
                C=1.0, max_iter=1000, solver="lbfgs",
            ),
            cv=cv_folds,
            stack_method="predict_proba",
            passthrough=False,
            n_jobs=-1,
        )
        self.pipeline.fit(X, y)
        self._fitted = True
        logger.info(f"Fitted {self.name} on {len(X)} samples")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{self.name} not fitted")
        Xp = self._prepare(X)
        proba = self.pipeline.predict_proba(Xp)
        return proba[:, 1]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

ALL_MODELS = {
    "logistic": LogisticPredictor,
    "ridge": RidgePredictor,
    "xgboost": XGBoostPredictor,
    "lightgbm": LightGBMPredictor,
    "random_forest": RandomForestPredictor,
    "stacking_ensemble": StackingEnsemblePredictor,
}


def get_model(name: str, **kwargs) -> BasePredictor:
    """Factory to create a model by name."""
    if name not in ALL_MODELS:
        raise ValueError(f"Unknown model: {name}. Available: {list(ALL_MODELS.keys())}")
    return ALL_MODELS[name](**kwargs)


def get_all_models(**kwargs) -> list[BasePredictor]:
    """Create one instance of every available model."""
    return [cls(**kwargs) if not kwargs else cls() for cls in ALL_MODELS.values()]
