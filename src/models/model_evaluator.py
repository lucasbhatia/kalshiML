"""Statistical model evaluation and comparison.

Runs cross-validation on all models, computes metrics (Brier score, log loss,
AUC, calibration), performs paired statistical tests, ranks models, and
simulates trading profit to evaluate real-world edge.

This is the "which model is actually best?" module.
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    accuracy_score,
    f1_score,
)
from scipy import stats

from src.models.ml_models import BasePredictor, get_all_models, get_model, ALL_MODELS
from src.backtest.metrics import calibration_bins
from src.utils.fee_calculator import maker_fee, net_edge
from src.utils.logger import get_logger

logger = get_logger("kalshi.evaluator")

REPORT_DIR = Path(__file__).parent.parent.parent / "reports"


# ---------------------------------------------------------------------------
# Per-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: BasePredictor,
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = 5,
    use_time_series_cv: bool = False,
) -> dict:
    """Evaluate a single model with cross-validation.

    Returns a dict of aggregated metrics + per-fold details.
    """
    n_samples = len(y)
    n_pos = int(sum(y == 1))
    n_neg = n_samples - n_pos

    # Need at least n_folds samples per class
    if n_pos < n_folds or n_neg < n_folds:
        n_folds = max(2, min(n_pos, n_neg))

    if use_time_series_cv:
        cv = TimeSeriesSplit(n_splits=n_folds)
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_metrics = []
    all_preds = np.zeros(n_samples)
    all_indices = np.zeros(n_samples, dtype=bool)

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        try:
            # Create a fresh model instance for each fold
            fresh_model = get_model(model.get_name())
            fresh_model.fit(X_train, y_train)
            y_pred = fresh_model.predict_proba(X_test)
        except Exception as e:
            logger.warning(f"Fold {fold_idx} failed for {model.get_name()}: {e}")
            continue

        # Clip predictions to avoid log(0)
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)

        # Store out-of-fold predictions
        all_preds[test_idx] = y_pred
        all_indices[test_idx] = True

        fold_result = _compute_metrics(y_test, y_pred)
        fold_result["fold"] = fold_idx
        fold_result["n_train"] = len(y_train)
        fold_result["n_test"] = len(y_test)
        fold_metrics.append(fold_result)

    if not fold_metrics:
        return {"model": model.get_name(), "error": "All folds failed"}

    # Aggregate across folds
    metric_keys = ["brier_score", "log_loss", "auc", "accuracy", "f1"]
    aggregated = {"model": model.get_name(), "n_folds": len(fold_metrics)}

    for key in metric_keys:
        values = [f[key] for f in fold_metrics if key in f]
        if values:
            aggregated[f"{key}_mean"] = float(np.mean(values))
            aggregated[f"{key}_std"] = float(np.std(values))
            # 95% confidence interval
            se = float(np.std(values) / math.sqrt(len(values)))
            t_val = stats.t.ppf(0.975, df=len(values) - 1) if len(values) > 1 else 1.96
            aggregated[f"{key}_ci95_low"] = aggregated[f"{key}_mean"] - t_val * se
            aggregated[f"{key}_ci95_high"] = aggregated[f"{key}_mean"] + t_val * se

    # Out-of-fold calibration (using all OOF predictions)
    oof_mask = all_indices
    if oof_mask.sum() > 0:
        oof_preds = all_preds[oof_mask]
        oof_y = y[oof_mask]
        aggregated["oof_brier"] = float(brier_score_loss(oof_y, oof_preds))
        aggregated["calibration"] = calibration_bins(
            oof_preds.tolist(), oof_y.tolist(), n_bins=10,
        )
        # Expected calibration error (ECE)
        aggregated["ece"] = _expected_calibration_error(
            oof_preds.tolist(), oof_y.tolist(),
        )

    aggregated["fold_details"] = fold_metrics
    return aggregated


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute all metrics for a single fold."""
    metrics = {}
    metrics["brier_score"] = float(brier_score_loss(y_true, y_pred))
    metrics["log_loss"] = float(log_loss(y_true, y_pred))

    if len(np.unique(y_true)) > 1:
        metrics["auc"] = float(roc_auc_score(y_true, y_pred))
    else:
        metrics["auc"] = 0.5

    y_binary = (y_pred >= 0.5).astype(int)
    metrics["accuracy"] = float(accuracy_score(y_true, y_binary))
    metrics["f1"] = float(f1_score(y_true, y_binary, zero_division=0))

    return metrics


def _expected_calibration_error(
    predicted: list[float], actual: list[int], n_bins: int = 10,
) -> float:
    """Expected Calibration Error — weighted average of |predicted - actual| per bin."""
    bins = calibration_bins(predicted, actual, n_bins)
    total = sum(b["count"] for b in bins)
    if total == 0:
        return 0.0
    ece = sum(
        b["count"] * abs(b["predicted_mean"] - b["actual_mean"])
        for b in bins
    ) / total
    return float(ece)


# ---------------------------------------------------------------------------
# Head-to-head comparison
# ---------------------------------------------------------------------------

def compare_models(
    X: pd.DataFrame,
    y: np.ndarray,
    model_names: Optional[list[str]] = None,
    n_folds: int = 5,
) -> dict:
    """Evaluate all models and compare them statistically.

    Returns:
        {
            "rankings": [...],       # Models sorted by Brier score (best first)
            "results": {name: eval_dict, ...},
            "pairwise_tests": [...], # Paired t-tests between models
            "best_model": str,
            "best_brier": float,
        }
    """
    if model_names is None:
        model_names = list(ALL_MODELS.keys())

    results = {}
    fold_scores = {}  # model_name -> list of per-fold brier scores

    for name in model_names:
        logger.info(f"Evaluating {name}...")
        try:
            model = get_model(name)
            result = evaluate_model(model, X, y, n_folds=n_folds)
            results[name] = result

            # Collect per-fold Brier scores for paired tests
            if "fold_details" in result:
                fold_scores[name] = [
                    f["brier_score"] for f in result["fold_details"]
                    if "brier_score" in f
                ]
        except Exception as e:
            logger.error(f"Failed to evaluate {name}: {e}")
            results[name] = {"model": name, "error": str(e)}

    # Rank by Brier score (lower is better)
    rankings = []
    for name, result in results.items():
        if "error" not in result:
            rankings.append({
                "model": name,
                "brier_mean": result.get("brier_score_mean", float("inf")),
                "brier_std": result.get("brier_score_std", 0),
                "brier_ci95": (
                    result.get("brier_score_ci95_low", 0),
                    result.get("brier_score_ci95_high", 0),
                ),
                "log_loss_mean": result.get("log_loss_mean", float("inf")),
                "auc_mean": result.get("auc_mean", 0.5),
                "ece": result.get("ece", 1.0),
            })

    rankings.sort(key=lambda x: x["brier_mean"])

    # Pairwise paired t-tests on Brier scores
    pairwise = []
    model_list = [r["model"] for r in rankings]
    for i in range(len(model_list)):
        for j in range(i + 1, len(model_list)):
            a, b = model_list[i], model_list[j]
            if a in fold_scores and b in fold_scores:
                scores_a = fold_scores[a]
                scores_b = fold_scores[b]
                if len(scores_a) == len(scores_b) and len(scores_a) >= 2:
                    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
                    pairwise.append({
                        "model_a": a,
                        "model_b": b,
                        "t_statistic": float(t_stat),
                        "p_value": float(p_value),
                        "significant_at_05": p_value < 0.05,
                        "better_model": a if t_stat < 0 else b,
                        "mean_diff": float(np.mean(scores_a) - np.mean(scores_b)),
                    })

    best = rankings[0]["model"] if rankings else None

    return {
        "rankings": rankings,
        "results": results,
        "pairwise_tests": pairwise,
        "best_model": best,
        "best_brier": rankings[0]["brier_mean"] if rankings else None,
        "n_samples": len(y),
        "class_balance": {
            "yes": int(sum(y == 1)),
            "no": int(sum(y == 0)),
            "pct_yes": float(sum(y == 1) / len(y)) if len(y) > 0 else 0,
        },
    }


# ---------------------------------------------------------------------------
# Category-specific evaluation
# ---------------------------------------------------------------------------

def compare_models_by_category(
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = 5,
) -> dict:
    """Run model comparison separately for each market category.

    Uses the category one-hot columns (cat_weather, cat_sports_games, etc.)
    to split the dataset. Returns best model per category.
    """
    category_cols = [c for c in X.columns if c.startswith("cat_")]
    category_results = {}

    # Overall comparison
    logger.info("=== Overall comparison ===")
    category_results["overall"] = compare_models(X, y, n_folds=n_folds)

    # Per-category
    for col in category_cols:
        cat_name = col.replace("cat_", "")
        mask = X[col] == 1
        n_cat = mask.sum()

        if n_cat < 30:
            logger.info(f"Skipping {cat_name}: only {n_cat} samples")
            continue

        X_cat = X[mask].reset_index(drop=True)
        y_cat = y[mask.values]

        n_pos = sum(y_cat == 1)
        n_neg = sum(y_cat == 0)
        if n_pos < 5 or n_neg < 5:
            logger.info(f"Skipping {cat_name}: insufficient class balance "
                        f"({n_pos} YES / {n_neg} NO)")
            continue

        logger.info(f"=== {cat_name} ({n_cat} samples) ===")
        folds = min(n_folds, max(2, min(n_pos, n_neg)))
        category_results[cat_name] = compare_models(X_cat, y_cat, n_folds=folds)

    # Summary: best model per category
    best_per_category = {}
    for cat, result in category_results.items():
        if result.get("best_model"):
            best_per_category[cat] = {
                "model": result["best_model"],
                "brier": result["best_brier"],
            }

    return {
        "category_results": category_results,
        "best_per_category": best_per_category,
    }


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------

def simulate_trading_profit(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    market_prices: np.ndarray,
    min_edge: float = 0.03,
    bankroll: float = 100.0,
    kelly_fraction: float = 0.25,
) -> dict:
    """Simulate trading P&L using model predictions.

    For each sample, if the model predicts an edge above min_edge,
    size a position using fractional Kelly and compute P&L based on outcome.

    Args:
        y_true: actual outcomes (0 or 1)
        y_pred: model predicted probabilities
        market_prices: the yes_bid prices used as entry prices
        min_edge: minimum edge required to trade
        bankroll: starting capital
        kelly_fraction: fraction of full Kelly to use

    Returns:
        Dict with: total_pnl, roi, win_rate, n_trades, profit_factor,
        avg_win, avg_loss, max_drawdown, equity_curve, sharpe
    """
    equity = bankroll
    equity_curve = [equity]
    trade_pnls = []
    daily_returns = []

    for i in range(len(y_true)):
        price = market_prices[i]
        if price <= 0.05 or price >= 0.95:
            continue

        prob = y_pred[i]
        outcome = y_true[i]

        # Compute edge for YES side
        yes_edge = prob - price
        # Compute edge for NO side
        no_edge = (1.0 - prob) - (1.0 - price)

        # Pick the better side
        if yes_edge > no_edge and yes_edge > min_edge:
            side = "yes"
            edge = yes_edge
            trade_price = price
        elif no_edge > min_edge:
            side = "no"
            edge = no_edge
            trade_price = 1.0 - price
        else:
            continue

        # Kelly position sizing
        raw_kelly = edge / (1.0 - trade_price) if trade_price < 1.0 else 0
        adj_kelly = raw_kelly * kelly_fraction
        position_pct = max(0.01, min(adj_kelly, 0.05))  # 1-5% of bankroll
        bet_size = equity * position_pct

        # Compute P&L
        fee = maker_fee(1, trade_price) * (bet_size / trade_price)
        contracts = bet_size / trade_price

        if side == "yes":
            if outcome == 1:  # WIN
                pnl = contracts * (1.0 - trade_price) - fee
            else:  # LOSE
                pnl = -(contracts * trade_price + fee)
        else:  # NO side
            if outcome == 0:  # WIN
                pnl = contracts * (1.0 - trade_price) - fee
            else:  # LOSE
                pnl = -(contracts * trade_price + fee)

        trade_pnls.append(pnl)
        equity += pnl
        equity_curve.append(equity)

        if equity_curve[-2] > 0:
            daily_returns.append(pnl / equity_curve[-2])

    # Compute summary stats
    n_trades = len(trade_pnls)
    if n_trades == 0:
        return {
            "total_pnl": 0, "roi": 0, "win_rate": 0, "n_trades": 0,
            "profit_factor": 0, "avg_win": 0, "avg_loss": 0,
            "max_drawdown": 0, "sharpe": 0, "equity_curve": [bankroll],
        }

    wins = [p for p in trade_pnls if p > 0]
    losses = [p for p in trade_pnls if p <= 0]
    total_pnl = sum(trade_pnls)
    total_wins = sum(wins) if wins else 0
    total_losses = abs(sum(losses)) if losses else 0

    # Max drawdown
    peak = equity_curve[0]
    max_dd = 0
    for val in equity_curve:
        if val > peak:
            peak = val
        dd = (peak - val) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    # Sharpe
    if len(daily_returns) >= 2:
        ret_arr = np.array(daily_returns)
        sharpe = float(np.mean(ret_arr) / np.std(ret_arr, ddof=1) * math.sqrt(365))
    else:
        sharpe = 0.0

    return {
        "total_pnl": float(total_pnl),
        "roi": float(total_pnl / bankroll),
        "win_rate": len(wins) / n_trades if n_trades > 0 else 0,
        "n_trades": n_trades,
        "profit_factor": float(total_wins / total_losses) if total_losses > 0 else float("inf"),
        "avg_win": float(np.mean(wins)) if wins else 0,
        "avg_loss": float(np.mean(losses)) if losses else 0,
        "max_drawdown": float(max_dd),
        "sharpe": sharpe,
        "equity_curve": equity_curve,
    }


def evaluate_model_with_profit(
    model: BasePredictor,
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = 5,
) -> dict:
    """Evaluate a model with both statistical metrics AND simulated trading profit.

    Runs cross-validation, then uses out-of-fold predictions to simulate
    what would happen if this model were used for trading decisions.
    """
    # Get standard evaluation
    result = evaluate_model(model, X, y, n_folds=n_folds)

    if "error" in result:
        return result

    # Re-run CV to get OOF predictions + market prices for profit sim
    n_pos = int(sum(y == 1))
    n_neg = len(y) - n_pos
    actual_folds = min(n_folds, max(2, min(n_pos, n_neg)))
    cv = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=42)

    oof_preds = np.zeros(len(y))
    oof_mask = np.zeros(len(y), dtype=bool)

    for train_idx, test_idx in cv.split(X, y):
        try:
            fresh = get_model(model.get_name())
            fresh.fit(X.iloc[train_idx], y[train_idx])
            oof_preds[test_idx] = fresh.predict_proba(X.iloc[test_idx])
            oof_mask[test_idx] = True
        except Exception:
            continue

    if oof_mask.sum() == 0:
        return result

    # Use yes_bid as market prices for simulation
    market_prices = X["yes_bid"].values[oof_mask] if "yes_bid" in X.columns else \
        np.full(oof_mask.sum(), 0.5)

    profit_result = simulate_trading_profit(
        y[oof_mask], oof_preds[oof_mask], market_prices,
    )

    # Remove equity_curve from stored result (too large)
    profit_summary = {k: v for k, v in profit_result.items() if k != "equity_curve"}
    result["profit_simulation"] = profit_summary

    return result


# ---------------------------------------------------------------------------
# Head-to-head comparison (with profit simulation)
# ---------------------------------------------------------------------------

def compare_models_with_profit(
    X: pd.DataFrame,
    y: np.ndarray,
    model_names: Optional[list[str]] = None,
    n_folds: int = 5,
) -> dict:
    """Like compare_models but includes profit simulation for each model."""
    if model_names is None:
        model_names = list(ALL_MODELS.keys())

    results = {}
    fold_scores = {}

    for name in model_names:
        logger.info(f"Evaluating {name} (with profit sim)...")
        try:
            model = get_model(name)
            result = evaluate_model_with_profit(model, X, y, n_folds=n_folds)
            results[name] = result
            if "fold_details" in result:
                fold_scores[name] = [
                    f["brier_score"] for f in result["fold_details"]
                    if "brier_score" in f
                ]
        except Exception as e:
            logger.error(f"Failed to evaluate {name}: {e}")
            results[name] = {"model": name, "error": str(e)}

    # Rank by Brier score
    rankings = []
    for name, result in results.items():
        if "error" not in result:
            profit = result.get("profit_simulation", {})
            rankings.append({
                "model": name,
                "brier_mean": result.get("brier_score_mean", float("inf")),
                "brier_std": result.get("brier_score_std", 0),
                "brier_ci95": (
                    result.get("brier_score_ci95_low", 0),
                    result.get("brier_score_ci95_high", 0),
                ),
                "log_loss_mean": result.get("log_loss_mean", float("inf")),
                "auc_mean": result.get("auc_mean", 0.5),
                "ece": result.get("ece", 1.0),
                "sim_roi": profit.get("roi", 0),
                "sim_n_trades": profit.get("n_trades", 0),
                "sim_win_rate": profit.get("win_rate", 0),
                "sim_profit_factor": profit.get("profit_factor", 0),
                "sim_sharpe": profit.get("sharpe", 0),
                "sim_max_drawdown": profit.get("max_drawdown", 0),
            })

    rankings.sort(key=lambda x: x["brier_mean"])

    # Pairwise paired t-tests
    pairwise = []
    model_list = [r["model"] for r in rankings]
    for i in range(len(model_list)):
        for j in range(i + 1, len(model_list)):
            a, b = model_list[i], model_list[j]
            if a in fold_scores and b in fold_scores:
                scores_a = fold_scores[a]
                scores_b = fold_scores[b]
                if len(scores_a) == len(scores_b) and len(scores_a) >= 2:
                    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
                    pairwise.append({
                        "model_a": a,
                        "model_b": b,
                        "t_statistic": float(t_stat),
                        "p_value": float(p_value),
                        "significant_at_05": p_value < 0.05,
                        "better_model": a if t_stat < 0 else b,
                        "mean_diff": float(np.mean(scores_a) - np.mean(scores_b)),
                    })

    best = rankings[0]["model"] if rankings else None

    return {
        "rankings": rankings,
        "results": results,
        "pairwise_tests": pairwise,
        "best_model": best,
        "best_brier": rankings[0]["brier_mean"] if rankings else None,
        "n_samples": len(y),
        "class_balance": {
            "yes": int(sum(y == 1)),
            "no": int(sum(y == 0)),
            "pct_yes": float(sum(y == 1) / len(y)) if len(y) > 0 else 0,
        },
    }


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_model_report(
    comparison: dict,
    category: str = "overall",
    save: bool = True,
) -> dict:
    """Generate a comprehensive model report with recommendations.

    Analyzes statistical metrics and profit simulation to recommend
    the best model for each use case.
    """
    rankings = comparison.get("rankings", [])
    if not rankings:
        return {"error": "No rankings available"}

    # Find best by different criteria
    best_brier = min(rankings, key=lambda r: r["brier_mean"])
    best_auc = max(rankings, key=lambda r: r.get("auc_mean", 0))
    best_ece = min(rankings, key=lambda r: r.get("ece", 1))
    best_roi = max(rankings, key=lambda r: r.get("sim_roi", -999))
    best_sharpe = max(rankings, key=lambda r: r.get("sim_sharpe", -999))

    # Build recommendation
    votes = {}
    for model_name in [best_brier["model"], best_auc["model"],
                       best_ece["model"], best_roi["model"], best_sharpe["model"]]:
        votes[model_name] = votes.get(model_name, 0) + 1

    recommended = max(votes, key=votes.get)
    vote_count = votes[recommended]

    # Assess statistical significance
    sig_tests = comparison.get("pairwise_tests", [])
    recommended_sig = [
        t for t in sig_tests
        if t["better_model"] == recommended and t["significant_at_05"]
    ]

    recommendation = {
        "recommended_model": recommended,
        "category": category,
        "vote_count": vote_count,
        "total_votes": 5,
        "statistically_significant_wins": len(recommended_sig),
        "criteria_winners": {
            "best_calibration_brier": best_brier["model"],
            "best_discrimination_auc": best_auc["model"],
            "best_calibration_ece": best_ece["model"],
            "best_simulated_roi": best_roi["model"],
            "best_risk_adjusted_sharpe": best_sharpe["model"],
        },
        "reasoning": _build_recommendation_text(
            recommended, rankings, comparison, category,
        ),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "n_samples": comparison.get("n_samples", 0),
        "class_balance": comparison.get("class_balance", {}),
        "recommendation": recommendation,
        "rankings": rankings,
        "pairwise_tests": comparison.get("pairwise_tests", []),
    }

    if save:
        _save_report(report, category)

    return report


def _build_recommendation_text(
    model_name: str,
    rankings: list[dict],
    comparison: dict,
    category: str,
) -> str:
    """Build a plain-English recommendation."""
    model_rank = next(
        (r for r in rankings if r["model"] == model_name), None,
    )
    if not model_rank:
        return f"Recommend {model_name} for {category} markets."

    parts = [f"For {category} markets, **{model_name}** is recommended."]

    brier = model_rank.get("brier_mean", 0)
    auc = model_rank.get("auc_mean", 0)
    ece = model_rank.get("ece", 0)
    roi = model_rank.get("sim_roi", 0)
    sharpe = model_rank.get("sim_sharpe", 0)
    n_trades = model_rank.get("sim_n_trades", 0)

    parts.append(f"Brier score: {brier:.4f}, AUC: {auc:.4f}, ECE: {ece:.4f}.")

    if n_trades > 0:
        parts.append(
            f"In simulated trading ({n_trades} trades): "
            f"ROI={roi:.1%}, Sharpe={sharpe:.2f}."
        )

    if brier < 0.20:
        parts.append("Calibration is strong (Brier < 0.20).")
    elif brier < 0.25:
        parts.append("Calibration is decent but could improve.")
    else:
        parts.append("Calibration needs improvement — consider more training data.")

    if ece < 0.05:
        parts.append("Probability estimates are well-calibrated.")
    elif ece > 0.10:
        parts.append("Consider adding isotonic calibration to reduce ECE.")

    # Check if AI features would help
    parts.append(
        "AI signals are supported as additional features. Enable with "
        "ANTHROPIC_API_KEY to get sentiment/probability/novelty signals "
        "that feed into the feature vector."
    )

    return " ".join(parts)


def _save_report(report: dict, category: str):
    """Save report to disk as JSON."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = REPORT_DIR / f"model_report_{category}_{ts}.json"

    # Make JSON-serializable (remove inf, nan)
    clean = json.loads(json.dumps(report, default=str))
    with open(path, "w") as f:
        json.dump(clean, f, indent=2)
    logger.info(f"Saved model report to {path}")

    # Also save latest symlink
    latest_path = REPORT_DIR / f"model_report_{category}_latest.json"
    with open(latest_path, "w") as f:
        json.dump(clean, f, indent=2)


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def print_comparison_report(comparison: dict):
    """Print a human-readable comparison report."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON REPORT")
    print("=" * 70)

    print(f"\nDataset: {comparison['n_samples']} samples")
    bal = comparison["class_balance"]
    print(f"Class balance: {bal['yes']} YES / {bal['no']} NO "
          f"({bal['pct_yes']:.1%} YES)")

    # Statistical metrics
    print(f"\n{'Model':<25} {'Brier':>8} {'LogLoss':>8} {'AUC':>8} {'ECE':>8}")
    print("-" * 60)
    for r in comparison["rankings"]:
        print(f"{r['model']:<25} "
              f"{r['brier_mean']:>8.4f} "
              f"{r['log_loss_mean']:>8.4f} "
              f"{r['auc_mean']:>8.4f} "
              f"{r['ece']:>8.4f}")

    # Profit simulation (if available)
    has_profit = any(r.get("sim_n_trades", 0) > 0 for r in comparison["rankings"])
    if has_profit:
        print(f"\n{'Model':<25} {'ROI':>8} {'Trades':>7} {'WinRate':>8} "
              f"{'PF':>6} {'Sharpe':>7} {'MaxDD':>7}")
        print("-" * 75)
        for r in comparison["rankings"]:
            if r.get("sim_n_trades", 0) > 0:
                print(f"{r['model']:<25} "
                      f"{r.get('sim_roi', 0):>7.1%} "
                      f"{r.get('sim_n_trades', 0):>7} "
                      f"{r.get('sim_win_rate', 0):>7.1%} "
                      f"{r.get('sim_profit_factor', 0):>6.2f} "
                      f"{r.get('sim_sharpe', 0):>7.2f} "
                      f"{r.get('sim_max_drawdown', 0):>6.1%}")

    if comparison["pairwise_tests"]:
        print(f"\nPairwise Tests (Brier score, paired t-test):")
        print(f"{'A vs B':<40} {'t-stat':>8} {'p-value':>8} {'Sig?':>6}")
        print("-" * 65)
        for t in comparison["pairwise_tests"]:
            sig = "*" if t["significant_at_05"] else ""
            print(f"{t['model_a']} vs {t['model_b']:<25} "
                  f"{t['t_statistic']:>8.3f} "
                  f"{t['p_value']:>8.4f} "
                  f"{sig:>6}")

    print(f"\nBest model: {comparison['best_model']} "
          f"(Brier={comparison['best_brier']:.4f})")
    print("=" * 70)
