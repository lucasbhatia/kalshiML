"""Tests for all 10 advanced features:
1. Smart order router
2. Slippage model
3. Hold-out validation
4. Correlation-aware limits
5. Feature drift detection
6. Market microstructure signals
7. Edge calculator
8. Auto retraining
9. PnL attribution
10. Execution quality / latency
"""

import json
import math
from datetime import datetime, timezone, timedelta

import pytest
import numpy as np

import src.utils.db as db_module


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(db_module, "get_db_path", lambda: db_path)
    db_module.init_db(db_path)
    return db_path


# === 1. Smart Order Router ===

class TestSmartRouter:
    def test_high_edge_uses_taker(self):
        from src.execution.smart_router import SmartOrderRouter
        router = SmartOrderRouter()
        result = router.route_order(
            ticker="KXTEST", side="yes", model_prob=0.85,
            market_price=0.70, edge=0.15, contracts=5,
            hours_to_close=24,
        )
        assert result["strategy"] == "taker"

    def test_low_edge_uses_maker(self):
        from src.execution.smart_router import SmartOrderRouter
        router = SmartOrderRouter()
        result = router.route_order(
            ticker="KXTEST", side="yes", model_prob=0.78,
            market_price=0.72, edge=0.06, contracts=3,
            hours_to_close=48,
        )
        assert result["strategy"] == "maker"

    def test_no_edge_skips(self):
        from src.execution.smart_router import SmartOrderRouter
        router = SmartOrderRouter()
        result = router.route_order(
            ticker="KXTEST", side="yes", model_prob=0.70,
            market_price=0.72, edge=-0.02, contracts=3,
            hours_to_close=48,
        )
        assert result["strategy"] == "skip"

    def test_urgent_uses_taker(self):
        from src.execution.smart_router import SmartOrderRouter
        router = SmartOrderRouter()
        result = router.route_order(
            ticker="KXTEST", side="yes", model_prob=0.82,
            market_price=0.72, edge=0.10, contracts=3,
            hours_to_close=2,  # urgent
        )
        assert result["strategy"] == "taker"

    def test_execution_stats_empty(self, temp_db):
        from src.execution.smart_router import SmartOrderRouter
        router = SmartOrderRouter()
        stats = router.get_execution_stats()
        assert stats["total_orders"] == 0


# === 2. Slippage Model ===

class TestSlippage:
    def test_volume_dependent_slippage(self):
        from src.backtest.enhanced_engine import volume_dependent_slippage

        # Low volume = high slippage
        low_vol = volume_dependent_slippage(50, 1)
        high_vol = volume_dependent_slippage(5000, 1)
        assert low_vol > high_vol

    def test_impact_from_large_order(self):
        from src.backtest.enhanced_engine import volume_dependent_slippage

        small_order = volume_dependent_slippage(1000, 1)
        large_order = volume_dependent_slippage(1000, 100)
        assert large_order > small_order

    def test_zero_volume(self):
        from src.backtest.enhanced_engine import volume_dependent_slippage

        slip = volume_dependent_slippage(0, 1)
        assert slip > 0.02  # Should be penalized


# === 3. Hold-out Validation ===

class TestHoldout:
    def test_empty_holdout(self, temp_db):
        from src.backtest.holdout import HoldoutValidator
        validator = HoldoutValidator()
        report = validator.evaluate_holdout(days=14)
        assert report["go_live"] is False
        assert report["total_predictions"] == 0

    def test_holdout_with_good_data(self, temp_db):
        from src.backtest.holdout import HoldoutValidator

        now = datetime.now(timezone.utc).isoformat()
        with db_module.get_db(temp_db) as conn:
            for i in range(60):
                prob = 0.5 + (i % 10) * 0.05
                outcome = 1 if i % 2 == 0 else 0
                brier = (prob - outcome) ** 2
                conn.execute(
                    """INSERT INTO prediction_log
                       (ticker, prediction_ts, model_prob, best_side, best_edge,
                        net_edge, confidence, should_trade, category,
                        settlement_result, outcome, brier_contribution,
                        trade_placed, pnl)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (f"KX-{i}", now, prob, "yes", 0.05, 0.03, "medium", 1,
                     "weather", "yes" if outcome else "no", outcome, brier, 1, 0.1 if outcome else -0.1),
                )

        validator = HoldoutValidator()
        report = validator.evaluate_holdout(days=14)
        assert report["total_predictions"] == 60
        assert "checks" in report


# === 4. Correlation-Aware Limits ===

class TestCorrelation:
    def test_extract_weather_cluster(self):
        from src.risk.correlation import extract_cluster
        cluster = extract_cluster("KXHIGHNY-25MAR29-T68")
        assert cluster.startswith("wx_")
        assert "KXHIGHNY" in cluster

    def test_extract_sports_cluster(self):
        from src.risk.correlation import extract_cluster
        c1 = extract_cluster("KXNBAGAME-LAKERSVCELTICS")
        c2 = extract_cluster("KXNBASPREAD-LAKERSVCELTICS-5")
        # Same game should cluster together
        assert "LAKERSVCELTICS" in c1
        assert "LAKERSVCELTICS" in c2

    def test_independent_cluster(self):
        from src.risk.correlation import extract_cluster
        cluster = extract_cluster("SOMETHINGRANDOM")
        assert cluster.startswith("ind_")

    def test_correlation_check_approved(self, temp_db):
        from src.risk.correlation import CorrelationManager
        mgr = CorrelationManager(max_cluster_positions=3)
        result = mgr.check_position("KXHIGHNY-25MAR29-T68", "weather", 5.0, 100.0)
        assert result["approved"] is True

    def test_correlation_check_blocked(self, temp_db):
        from src.risk.correlation import CorrelationManager

        # Fill up cluster with paper trades
        now = datetime.now(timezone.utc).isoformat()
        with db_module.get_db(temp_db) as conn:
            for i in range(3):
                conn.execute(
                    """INSERT INTO paper_trades
                       (ticker, entry_time, entry_price, side, contracts, maker_fee)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (f"KXHIGHNY-25MAR29-T{68+i}", now, 0.70, "yes", 5, 0.01),
                )

        mgr = CorrelationManager(max_cluster_positions=3)
        result = mgr.check_position("KXHIGHNY-25MAR29-T75", "weather", 5.0, 100.0)
        assert result["approved"] is False


# === 5. Drift Detection ===

class TestDriftDetection:
    def test_ks_test_identical(self):
        from src.models.drift_detector import ks_test
        data = list(range(100))
        stat, sig = ks_test(data, data)
        assert stat == 0.0
        assert sig is False

    def test_ks_test_different(self):
        from src.models.drift_detector import ks_test
        np.random.seed(42)
        a = np.random.normal(0, 1, 200).tolist()
        b = np.random.normal(2, 1, 200).tolist()
        stat, sig = ks_test(a, b)
        assert sig is True

    def test_psi_identical(self):
        from src.models.drift_detector import psi
        data = np.random.normal(0, 1, 500).tolist()
        val = psi(data, data)
        assert val < 0.05  # Should be very low

    def test_psi_shifted(self):
        from src.models.drift_detector import psi
        np.random.seed(42)
        a = np.random.normal(0, 1, 500).tolist()
        b = np.random.normal(2, 1, 500).tolist()
        val = psi(a, b)
        assert val > 0.25  # Significant shift

    def test_check_drift_empty(self, temp_db):
        from src.models.drift_detector import DriftDetector
        detector = DriftDetector()
        report = detector.check_drift()
        assert report["status"] == "insufficient_data"


# === 6. Microstructure Features ===

class TestMicrostructure:
    def test_extract_empty(self, temp_db):
        from src.models.features import extract_microstructure_features
        features = extract_microstructure_features("NONEXISTENT")
        assert features["has_micro_signal"] == 0
        assert features["micro_depth_ratio"] == 0.5

    def test_extract_with_orderbook(self, temp_db):
        from src.models.features import extract_microstructure_features

        now = datetime.now(timezone.utc).isoformat()
        with db_module.get_db(temp_db) as conn:
            conn.execute(
                """INSERT INTO orderbook_snapshots
                   (ticker, snapshot_ts, side, price_dollars, quantity_fp)
                   VALUES (?, ?, ?, ?, ?)""",
                ("KXTEST", now, "yes", 0.70, 100),
            )
            conn.execute(
                """INSERT INTO orderbook_snapshots
                   (ticker, snapshot_ts, side, price_dollars, quantity_fp)
                   VALUES (?, ?, ?, ?, ?)""",
                ("KXTEST", now, "no", 0.30, 50),
            )

        features = extract_microstructure_features("KXTEST")
        assert features["has_micro_signal"] == 1
        assert features["micro_bid_depth"] == 100
        assert features["micro_ask_depth"] == 50
        # Ratio should favor bids
        assert features["micro_depth_ratio"] > 0.5


# === 7. Edge Calculator ===

class TestEdgeCalculator:
    def test_positive_edge(self):
        from src.models.edge_calculator import compute_edge
        result = compute_edge(
            model_prob=0.80, market_price=0.70, side="yes",
            volume=1000, confidence="high", n_signals=3,
        )
        assert result["raw_edge"] == pytest.approx(0.10)
        assert result["adjusted_edge"] > 0
        assert result["is_actionable"] is True

    def test_negative_edge(self):
        from src.models.edge_calculator import compute_edge
        result = compute_edge(
            model_prob=0.60, market_price=0.70, side="yes",
        )
        assert result["raw_edge"] < 0
        assert result["is_actionable"] is False

    def test_efficiency_discount(self):
        from src.models.edge_calculator import compute_edge
        low_vol = compute_edge(model_prob=0.80, market_price=0.70, side="yes", volume=50)
        high_vol = compute_edge(model_prob=0.80, market_price=0.70, side="yes", volume=10000)
        assert low_vol["adjusted_edge"] > high_vol["adjusted_edge"]

    def test_no_side(self):
        from src.models.edge_calculator import compute_edge
        result = compute_edge(
            model_prob=0.30, market_price=0.60, side="no",
        )
        assert result["raw_edge"] == pytest.approx(0.10)


# === 8. Auto Retraining ===

class TestAutoRetrain:
    def test_no_champion_data(self, temp_db):
        from src.models.auto_retrain import AutoRetrainer
        retrainer = AutoRetrainer()
        metrics = retrainer._evaluate_champion()
        assert metrics["has_data"] is False


# === 9. PnL Attribution ===

class TestPnLAttribution:
    def test_empty_attribution(self, temp_db):
        from src.models.pnl_attribution import PnLAttributor
        attr = PnLAttributor()
        result = attr.compute_attribution()
        assert result["total_trades"] == 0

    def test_attribution_with_data(self, temp_db):
        from src.models.pnl_attribution import PnLAttributor

        now = datetime.now(timezone.utc).isoformat()
        with db_module.get_db(temp_db) as conn:
            # Trade 1: baseline + weather, won
            conn.execute(
                """INSERT INTO prediction_log
                   (ticker, prediction_ts, model_prob, best_side, best_edge,
                    net_edge, confidence, category, signals_json,
                    settlement_result, outcome, trade_placed, pnl)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("A", now, 0.80, "yes", 0.10, 0.08, "high", "weather",
                 json.dumps({"baseline": {"prob": 0.75}, "weather": {"prob": 0.85}}),
                 "yes", 1, 1, 0.30),
            )
            # Trade 2: baseline only, lost
            conn.execute(
                """INSERT INTO prediction_log
                   (ticker, prediction_ts, model_prob, best_side, best_edge,
                    net_edge, confidence, category, signals_json,
                    settlement_result, outcome, trade_placed, pnl)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("B", now, 0.75, "yes", 0.05, 0.03, "medium", "sports",
                 json.dumps({"baseline": {"prob": 0.75}}),
                 "no", 0, 1, -0.70),
            )

        attr = PnLAttributor()
        result = attr.compute_attribution()
        assert result["total_trades"] == 2
        assert "baseline" in result["signals"]
        assert "weather" in result["signals"]
        # Weather was only in the winning trade
        assert result["signals"]["weather"]["pnl_with"] == 0.30


# === 10. Execution Logging ===

class TestExecutionLogging:
    def test_log_and_retrieve(self, temp_db):
        from src.execution.smart_router import SmartOrderRouter
        import time

        router = SmartOrderRouter()
        signal_ts = time.monotonic()

        router.log_execution(
            ticker="KXTEST", strategy="maker", side="yes",
            intended_price=0.70, fill_price=0.70,
            contracts=5, signal_ts=signal_ts,
            order_ts=signal_ts + 0.1, fill_ts=signal_ts + 5.0,
            filled=True,
        )

        stats = router.get_execution_stats()
        assert stats["total_orders"] == 1
        assert stats["total_fills"] == 1
        assert stats["by_strategy"]["maker"]["fill_rate"] == 1.0
