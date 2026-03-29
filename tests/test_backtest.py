"""Tests for backtest engine validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.baseline import FavoriteLongshotModel


class TestBaselineModel:
    def test_price_to_bucket(self):
        model = FavoriteLongshotModel(bucket_width=0.05)
        assert model._price_to_bucket(0.82) == "0.80-0.85"
        assert model._price_to_bucket(0.71) == "0.70-0.75"
        assert model._price_to_bucket(0.51) == "0.50-0.55"

    def test_predict_unfitted(self):
        model = FavoriteLongshotModel()
        assert model.predict(0.80) is None

    def test_predict_with_manual_rates(self):
        model = FavoriteLongshotModel(bucket_width=0.05)
        model.base_rates = {
            "0.70-0.75": 0.78,
            "0.75-0.80": 0.82,
            "0.80-0.85": 0.87,
            "0.85-0.90": 0.92,
        }
        model._fitted = True

        prob = model.predict(0.82)
        assert prob == 0.87  # Direct bucket match

    def test_edge_positive(self):
        model = FavoriteLongshotModel(bucket_width=0.05)
        model.base_rates = {"0.80-0.85": 0.87}
        model._fitted = True

        edge = model.get_edge(0.82)
        assert edge is not None
        assert edge > 0  # 0.87 - 0.82 = 0.05

    def test_edge_negative(self):
        model = FavoriteLongshotModel(bucket_width=0.05)
        model.base_rates = {"0.80-0.85": 0.81}
        model._fitted = True

        edge = model.get_edge(0.82)
        assert edge is not None
        assert edge < 0  # 0.81 - 0.82 = -0.01

    def test_summary(self):
        model = FavoriteLongshotModel()
        s = model.summary()
        assert s["fitted"] is False
        assert s["num_buckets"] == 0
