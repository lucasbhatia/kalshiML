"""Tests for prediction tracking and model performance computation."""

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone, timedelta

import pytest

# Patch db path before importing
import src.utils.db as db_module

@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    """Use a temporary database for all tests."""
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(db_module, "get_db_path", lambda: db_path)
    db_module.init_db(db_path)
    return db_path


class TestPredictionLogging:
    """Test that predictions are logged correctly."""

    def test_log_prediction_basic(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        score = {
            "ticker": "KXTEST-YES",
            "model_prob": 0.72,
            "yes_bid": 0.65,
            "no_bid": 0.35,
            "best_side": "yes",
            "best_edge": 0.07,
            "net_edge": 0.05,
            "confidence": "medium",
            "should_trade": True,
            "category": "weather",
            "signals": {"baseline": {"prob": 0.70, "weight": 0.3}},
        }

        tracker.log_prediction(score, trade_placed=False)

        with db_module.get_db(temp_db) as conn:
            row = conn.execute("SELECT * FROM prediction_log").fetchone()
            assert row is not None
            assert row["ticker"] == "KXTEST-YES"
            assert abs(row["model_prob"] - 0.72) < 1e-6
            assert row["category"] == "weather"
            assert row["trade_placed"] == 0

    def test_log_prediction_with_trade(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        score = {
            "ticker": "KXTEST-TRADE",
            "model_prob": 0.80,
            "yes_bid": 0.70,
            "no_bid": 0.30,
            "best_side": "yes",
            "best_edge": 0.10,
            "net_edge": 0.08,
            "confidence": "high",
            "should_trade": True,
            "category": "sports_games",
            "signals": {"baseline": {"prob": 0.75}, "sports": {"prob": 0.85}},
        }

        tracker.log_prediction(
            score, trade_placed=True,
            trade_side="yes", trade_price=0.70, trade_contracts=5,
        )

        with db_module.get_db(temp_db) as conn:
            row = conn.execute("SELECT * FROM prediction_log").fetchone()
            assert row["trade_placed"] == 1
            assert row["trade_side"] == "yes"
            assert abs(row["trade_price"] - 0.70) < 1e-6
            assert row["trade_contracts"] == 5

    def test_signals_stored_as_json(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        signals = {
            "baseline": {"prob": 0.70, "weight": 0.3},
            "weather": {"prob": 0.82, "weight": 0.7},
        }
        score = {
            "ticker": "KXTEST-SIG",
            "model_prob": 0.78,
            "yes_bid": 0.70,
            "no_bid": 0.30,
            "best_side": "yes",
            "best_edge": 0.08,
            "net_edge": 0.06,
            "confidence": "medium",
            "should_trade": True,
            "category": "weather",
            "signals": signals,
        }

        tracker.log_prediction(score)

        with db_module.get_db(temp_db) as conn:
            row = conn.execute("SELECT signals_json FROM prediction_log").fetchone()
            parsed = json.loads(row["signals_json"])
            assert "baseline" in parsed
            assert "weather" in parsed
            assert abs(parsed["weather"]["prob"] - 0.82) < 1e-6


class TestReconciliation:
    """Test settlement reconciliation."""

    def test_reconcile_from_historical(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()

        # Log a prediction
        score = {
            "ticker": "KXSETTLE-YES",
            "model_prob": 0.75,
            "yes_bid": 0.65,
            "no_bid": 0.35,
            "best_side": "yes",
            "best_edge": 0.10,
            "net_edge": 0.08,
            "confidence": "high",
            "should_trade": True,
            "category": "weather",
            "signals": {},
        }
        tracker.log_prediction(score)

        # Insert a settled market
        with db_module.get_db(temp_db) as conn:
            conn.execute(
                """INSERT INTO historical_markets
                   (ticker, result, settlement_time, yes_price_at_close)
                   VALUES (?, ?, ?, ?)""",
                ("KXSETTLE-YES", "yes", datetime.now(timezone.utc).isoformat(), 0.65),
            )

        # Reconcile
        count = tracker.reconcile_settlements()
        assert count == 1

        with db_module.get_db(temp_db) as conn:
            row = conn.execute("SELECT * FROM prediction_log WHERE ticker = 'KXSETTLE-YES'").fetchone()
            assert row["settlement_result"] == "yes"
            assert row["outcome"] == 1
            # Brier = (0.75 - 1)^2 = 0.0625
            assert abs(row["brier_contribution"] - 0.0625) < 1e-6

    def test_reconcile_no_outcome(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        score = {
            "ticker": "KXPENDING",
            "model_prob": 0.60,
            "yes_bid": 0.55,
            "no_bid": 0.45,
            "best_side": "yes",
            "best_edge": 0.05,
            "net_edge": 0.03,
            "confidence": "low",
            "should_trade": False,
            "category": "economics",
            "signals": {},
        }
        tracker.log_prediction(score)

        count = tracker.reconcile_settlements()
        assert count == 0

    def test_reconcile_brier_for_no_result(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        score = {
            "ticker": "KXNO-WIN",
            "model_prob": 0.30,  # model says 30% YES → 70% NO
            "yes_bid": 0.40,
            "no_bid": 0.60,
            "best_side": "no",
            "best_edge": 0.10,
            "net_edge": 0.08,
            "confidence": "medium",
            "should_trade": True,
            "category": "sports_games",
            "signals": {},
        }
        tracker.log_prediction(score)

        with db_module.get_db(temp_db) as conn:
            conn.execute(
                "INSERT INTO historical_markets (ticker, result, yes_price_at_close) VALUES (?, ?, ?)",
                ("KXNO-WIN", "no", 0.40),
            )

        tracker.reconcile_settlements()

        with db_module.get_db(temp_db) as conn:
            row = conn.execute("SELECT * FROM prediction_log WHERE ticker = 'KXNO-WIN'").fetchone()
            assert row["outcome"] == 0  # YES outcome = 0 (NO won)
            # Brier = (0.30 - 0)^2 = 0.09
            assert abs(row["brier_contribution"] - 0.09) < 1e-6


class TestDailyPerformance:
    """Test daily performance aggregation."""

    def test_compute_daily_metrics(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        now = datetime.now(timezone.utc).isoformat()

        # Insert settled predictions directly
        with db_module.get_db(temp_db) as conn:
            for i, (prob, outcome) in enumerate([
                (0.8, 1), (0.7, 1), (0.3, 0), (0.6, 0), (0.9, 1),
            ]):
                signals = json.dumps({"baseline": {"prob": prob}})
                conn.execute(
                    """INSERT INTO prediction_log
                       (ticker, prediction_ts, model_prob, category, signals_json,
                        settlement_result, outcome, brier_contribution)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (f"KXPERF-{i}", now, prob, "weather", signals,
                     "yes" if outcome else "no", outcome, (prob - outcome) ** 2),
                )

        tracker.compute_daily_performance(today)

        with db_module.get_db(temp_db) as conn:
            rows = conn.execute(
                "SELECT * FROM model_performance WHERE date = ? ORDER BY signal_source",
                (today,),
            ).fetchall()

        assert len(rows) > 0
        # Should have ensemble and baseline entries
        sources = {r["signal_source"] for r in rows}
        assert "ensemble" in sources
        assert "baseline" in sources


class TestPredictionStats:
    """Test prediction statistics queries."""

    def test_get_stats_empty(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        stats = tracker.get_prediction_stats()
        assert stats["total_predictions"] == 0
        assert stats["settled"] == 0

    def test_get_stats_with_data(self, temp_db):
        from src.models.prediction_tracker import PredictionTracker

        tracker = PredictionTracker()
        now = datetime.now(timezone.utc).isoformat()

        with db_module.get_db(temp_db) as conn:
            # 3 predictions: 2 settled, 1 pending
            conn.execute(
                """INSERT INTO prediction_log
                   (ticker, prediction_ts, model_prob, settlement_result, outcome,
                    brier_contribution, trade_placed, category)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                ("A", now, 0.8, "yes", 1, 0.04, 1, "weather"),
            )
            conn.execute(
                """INSERT INTO prediction_log
                   (ticker, prediction_ts, model_prob, settlement_result, outcome,
                    brier_contribution, trade_placed, category)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                ("B", now, 0.3, "no", 0, 0.09, 0, "sports"),
            )
            conn.execute(
                """INSERT INTO prediction_log
                   (ticker, prediction_ts, model_prob, trade_placed, category)
                   VALUES (?, ?, ?, ?, ?)""",
                ("C", now, 0.6, 1, "economics"),
            )

        stats = tracker.get_prediction_stats()
        assert stats["total_predictions"] == 3
        assert stats["settled"] == 2
        assert stats["pending"] == 1
        assert stats["traded"] == 2
        assert stats["overall_brier"] is not None
        assert abs(stats["overall_brier"] - 0.065) < 1e-6  # avg(0.04, 0.09)


class TestCalibrationBins:
    """Test calibration bin computation."""

    def test_perfect_calibration(self):
        from src.models.prediction_tracker import PredictionTracker

        bins = PredictionTracker._calibration_bins(
            [0.1, 0.9, 0.5, 0.5], [0, 1, 1, 0], n_bins=5,
        )
        assert len(bins) > 0
        for b in bins:
            assert "bin_center" in b
            assert "predicted_mean" in b
            assert "actual_mean" in b
            assert "count" in b

    def test_empty_data(self):
        from src.models.prediction_tracker import PredictionTracker

        bins = PredictionTracker._calibration_bins([], [])
        assert bins == []
