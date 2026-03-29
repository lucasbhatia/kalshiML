"""Tests for the enhanced backtest engine."""

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone, timedelta

import pytest

import src.utils.db as db_module


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    """Use a temporary database for all tests."""
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(db_module, "get_db_path", lambda: db_path)
    db_module.init_db(db_path)
    return db_path


def _insert_historical_markets(db_path: str, n: int = 500, start_year: int = 2024):
    """Insert synthetic historical markets for testing."""
    import random
    random.seed(42)

    with db_module.get_db(db_path) as conn:
        for i in range(n):
            month = (i // 40) % 12 + 1
            day = (i % 28) + 1
            price = round(random.uniform(0.10, 0.95), 2)
            # Outcome somewhat correlated with price (favorites win more)
            outcome = "yes" if random.random() < (price * 0.8 + 0.1) else "no"
            volume = random.randint(50, 5000)
            close_time = f"{start_year}-{month:02d}-{day:02d}T12:00:00+00:00"

            conn.execute(
                """INSERT OR IGNORE INTO historical_markets
                   (ticker, title, category, result, yes_price_at_close,
                    volume, close_time)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    f"KXTEST-{i:04d}",
                    f"Test Market {i}",
                    random.choice(["weather", "sports_games", "economics"]),
                    outcome,
                    price,
                    volume,
                    close_time,
                ),
            )


class TestEnhancedBacktestEngine:
    """Test the enhanced walk-forward backtest engine."""

    def test_get_date_range(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        _insert_historical_markets(temp_db, n=100)
        engine = EnhancedBacktestEngine()
        min_date, max_date = engine.get_date_range(temp_db)
        assert min_date is not None
        assert max_date is not None

    def test_run_walk_forward_basic(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        _insert_historical_markets(temp_db, n=500)
        engine = EnhancedBacktestEngine()

        result = engine.run_walk_forward(
            train_months=3, test_months=1,
            use_ensemble=False,  # baseline only for speed
            db_path=temp_db,
        )

        assert "windows" in result
        assert "by_category" in result
        assert "aggregate" in result
        assert len(result["windows"]) > 0

    def test_per_category_tracking(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        _insert_historical_markets(temp_db, n=500)
        engine = EnhancedBacktestEngine()

        result = engine.run_walk_forward(
            train_months=3, test_months=1,
            use_ensemble=False,
            db_path=temp_db,
        )

        by_cat = result["by_category"]
        # Should have at least one category
        if result["aggregate"].get("total_trades", 0) > 0:
            assert len(by_cat) > 0
            for cat, data in by_cat.items():
                assert "total_trades" in data
                assert "win_rate" in data
                assert "total_pnl" in data
                assert "brier_score" in data
                assert "calibration" in data

    def test_aggregate_metrics(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        _insert_historical_markets(temp_db, n=500)
        engine = EnhancedBacktestEngine()

        result = engine.run_walk_forward(
            train_months=3, test_months=1,
            use_ensemble=False,
            db_path=temp_db,
        )

        agg = result["aggregate"]
        if agg:
            assert "total_trades" in agg
            assert "win_rate" in agg
            assert "sharpe_ratio" in agg
            assert "sortino_ratio" in agg
            assert "max_drawdown_pct" in agg
            assert "brier_score" in agg
            assert "profit_factor" in agg
            assert "calibration" in agg

    def test_empty_database(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        engine = EnhancedBacktestEngine()
        result = engine.run_walk_forward(db_path=temp_db)
        assert result["windows"] == []
        assert result["by_category"] == {}

    def test_results_saved_to_db(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        _insert_historical_markets(temp_db, n=500)
        engine = EnhancedBacktestEngine()
        engine.run_walk_forward(
            train_months=3, test_months=1,
            use_ensemble=False,
            db_path=temp_db,
        )

        with db_module.get_db(temp_db) as conn:
            count = conn.execute("SELECT COUNT(*) as c FROM backtest_results").fetchone()["c"]
        assert count > 0

    def test_trade_records_have_signals(self, temp_db):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        _insert_historical_markets(temp_db, n=500)
        engine = EnhancedBacktestEngine()

        result = engine.run_walk_forward(
            train_months=3, test_months=1,
            use_ensemble=False,
            db_path=temp_db,
        )

        trades = result.get("all_trades", [])
        if trades:
            t = trades[0]
            assert "ticker" in t
            assert "category" in t
            assert "signals" in t
            assert "model_prob" in t
            assert "pnl" in t
            assert "won" in t
            assert "outcome" in t


class TestSignalFrequency:
    """Test signal usage frequency computation."""

    def test_frequency_count(self):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        trades = [
            {"signals": ["baseline", "weather"]},
            {"signals": ["baseline"]},
            {"signals": ["baseline", "sports"]},
        ]
        freq = EnhancedBacktestEngine._signal_frequency(trades)
        assert freq["baseline"] == 3
        assert freq["weather"] == 1
        assert freq["sports"] == 1

    def test_empty_trades(self):
        from src.backtest.enhanced_engine import EnhancedBacktestEngine

        freq = EnhancedBacktestEngine._signal_frequency([])
        assert freq == {}
