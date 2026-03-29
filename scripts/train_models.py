#!/usr/bin/env python3
"""Train and evaluate all ML models, select best per category, save to disk.

Usage:
    python -m scripts.train_models                    # Train + evaluate all
    python -m scripts.train_models --evaluate-only    # Just evaluate, don't save
    python -m scripts.train_models --models xgboost lightgbm  # Only specific models
    python -m scripts.train_models --verbose           # Show feature importance

This script:
1. Loads historical settled markets from the database
2. Extracts features using the feature pipeline
3. Cross-validates all ML models (Ridge, XGBoost, LightGBM, RF, Stacking)
4. Runs paired statistical tests to find the significantly best model
5. Trains the winner per category on full data and saves it
6. Prints a comparison report with Brier scores, AUC, calibration, etc.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.model_selector import ModelSelector
from src.models.model_evaluator import (
    compare_models, compare_models_with_profit,
    print_comparison_report, generate_model_report,
)
from src.models.features import build_training_dataset
from src.models.ml_models import ALL_MODELS
from src.utils.logger import setup_logger

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate ML models")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Evaluate without saving models")
    parser.add_argument("--models", nargs="+", default=None,
                        help=f"Models to evaluate: {list(ALL_MODELS.keys())}")
    parser.add_argument("--folds", type=int, default=5,
                        help="Number of CV folds (default: 5)")
    parser.add_argument("--min-samples", type=int, default=50,
                        help="Minimum samples required (default: 50)")
    parser.add_argument("--verbose", action="store_true",
                        help="Show feature importance for tree models")
    parser.add_argument("--with-profit-sim", action="store_true",
                        help="Include simulated trading P&L in evaluation")
    parser.add_argument("--save-report", action="store_true",
                        help="Save detailed report to reports/ directory")
    parser.add_argument("--db-path", type=str, default=None,
                        help="Path to SQLite database")
    args = parser.parse_args()

    logger = setup_logger("kalshi.train", console=True)

    print("=" * 70)
    print("KALSHI ML MODEL TRAINING & EVALUATION")
    print("=" * 70)

    if args.evaluate_only:
        # Just run evaluation
        print("\nBuilding training dataset...")
        features_list, labels = build_training_dataset(args.db_path)

        if len(features_list) < args.min_samples:
            print(f"\nInsufficient data: {len(features_list)} samples "
                  f"(need {args.min_samples})")
            print("Run 'python -m scripts.backfill_historical' to collect more data.")
            return

        X = pd.DataFrame(features_list).fillna(0)
        y = np.array(labels)

        print(f"Dataset: {len(X)} samples, {X.shape[1]} features")
        print(f"Class balance: {sum(y==1)} YES / {sum(y==0)} NO "
              f"({sum(y==1)/len(y):.1%} YES)")

        model_names = args.models or list(ALL_MODELS.keys())

        if args.with_profit_sim:
            result = compare_models_with_profit(
                X, y, model_names=model_names, n_folds=args.folds,
            )
        else:
            result = compare_models(
                X, y, model_names=model_names, n_folds=args.folds,
            )
        print_comparison_report(result)

        if args.save_report:
            report = generate_model_report(result, category="overall")
            rec = report.get("recommendation", {})
            print(f"\nReport saved. Recommendation: {rec.get('recommended_model')}")
            print(rec.get("reasoning", ""))

    else:
        # Full train + select + save
        selector = ModelSelector()
        results = selector.train_and_select(
            db_path=args.db_path,
            n_folds=args.folds,
            min_samples=args.min_samples,
            model_names=args.models,
        )

        if "error" in results:
            print(f"\nTraining failed: {results['error']}")
            if results.get("n_samples", 0) < args.min_samples:
                print("Run 'python -m scripts.backfill_historical' to collect more data.")
            return

        # Generate reports for each category
        for cat, cat_result in results.get("category_results", {}).items():
            if "best_model" in cat_result:
                report = generate_model_report(cat_result, category=cat)
                rec = report.get("recommendation", {})
                print(f"\n[{cat.upper()}] Recommended: {rec.get('recommended_model')}")

        # Show feature importance if requested
        if args.verbose:
            print("\n" + "=" * 70)
            print("FEATURE IMPORTANCE")
            print("=" * 70)
            for category in selector.best_models:
                importance = selector.get_feature_importance(category)
                if importance:
                    print(f"\n--- {category.upper()} ({selector.best_models[category].get_name()}) ---")
                    for feat, score in list(importance.items())[:15]:
                        bar = "#" * int(score * 100)
                        print(f"  {feat:<30} {score:.4f} {bar}")

        print("\nModels saved to: models/")
        print("Reports saved to: reports/")
        print("Best models per category:")
        for cat, model in selector.best_models.items():
            print(f"  {cat}: {model.get_name()}")

    print("\nDone.")


if __name__ == "__main__":
    main()
