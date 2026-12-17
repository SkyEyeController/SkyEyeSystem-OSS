"""Check model inputs and deterministic recovery without a PyTorch dependency."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from skyeye import DataField, Query
from skyeye.learning.predictor import (
    PatchTSTSelfSupervisedConfig,
    PatchTSTSelfSupervisedPredictor,
    ResilientPredictor,
)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        with patch.object(PatchTSTSelfSupervisedPredictor, "_setup"):
            self.model = PatchTSTSelfSupervisedPredictor(PatchTSTSelfSupervisedConfig(project_root=""))
        self.queries = [Query.hash_prefix(prefix="ab"), Query.exact_match(field=DataField.TIME, value=1)]

    def test_workload_features_match_the_system_metadata(self):
        self.queries[0].metadata.update(used_gf_ads=True, latency_ms=2.0, proof_size_bytes=100)
        self.queries[1].metadata.update(used_gf_ads=False, latency_ms=4.0, proof_size_bytes=500)
        self.assertEqual(self.model._aggregate_window(self.queries), [0, 0.5, 0.5, 0, 0, 0.5, 3.0, 300])

    def test_unavailable_model_reports_frequency_fallback(self):
        with self.assertLogs(level="WARNING"):
            forecast = ResilientPredictor(self.model).forecast(self.queries, {"latest_epoch": 9})
        self.assertTrue(forecast.extra["fallback_used"])
        self.assertEqual(forecast.extra["mode"], "empirical-frequency")
        self.assertEqual(forecast.query_type_scores["exact"], 0.5)
        self.assertEqual(forecast.epoch_hint, 9)
