import unittest
from dataclasses import asdict, replace
from datetime import date
from math import cos, radians, sin

import numpy as np

from stream_clustering import run_h5
from stream_clustering.data import WCEPArticle, WCEPDataset
from stream_clustering.experiment import WCEP_CONFIG


class H5Tests(unittest.TestCase):
    def setUp(self):
        angles = [0, 0, 89, 45, 106, 114, 114, 53, 0, 53, 53, 53]
        articles = [WCEPArticle(row, str(row), date(2019, 1, 1 + (row >= 7))) for row in range(len(angles))]
        vectors = np.array([(cos(radians(angle)), sin(radians(angle))) for angle in angles])
        self.dataset = WCEPDataset(
            articles, dict(enumerate("AACBCCCBABBB")), frozenset(), list(range(len(articles))),
            vectors, "target-data", "target-embeddings",
        )
        self.calibration = [
            {
                "B": budget, "order": "original", "complete": True, "config": asdict(WCEP_CONFIG),
                "data_sha256": "source-data", "embeddings_sha256": "source-embeddings",
                "coefficients": {str(m): {"c": .03, "b": .15} for m in (1, 3, 10)},
            }
            for budget in (11, None)
        ]

    def test_series_pairs_delays_with_their_own_confidence_controls(self):
        report = run_h5(self.dataset, calibration_reports=self.calibration)
        cases = report["cases"]
        self.assertEqual(len(cases), 48)
        self.assertEqual(len(report["predictions"]), 18)
        self.assertEqual(cases["r075_high_conf1"]["exact_endpoint_alias"], "r075_high_m0")
        self.assertEqual(cases["r075_high_conf3"]["exact_endpoint_alias"], "r075_high_never")
        control = cases["r085_high_conf1"]
        self.assertNotIn("exact_endpoint_alias", control)
        self.assertEqual(control["quota_summary"]["target_fraction"], [1, 2])
        self.assertEqual(report["fractions"]["r085_high_conf1"]["source_case_id"], "r085_high_m1")
        self.assertIn("r085_high_m1_vs_confidence", report["pairs"])
        self.assertEqual(report["primary_status_counts"], {"uninformative": 18})

    def test_no_transfer_episodes_leaves_matched_controls_unavailable(self):
        dataset = replace(self.dataset, embeddings=np.ones_like(self.dataset.embeddings))
        report = run_h5(dataset, calibration_reports=self.calibration)
        self.assertEqual(len(report["fractions"]), 18)
        for case_id, target in report["fractions"].items():
            self.assertIsNone(target["accounting"]["fraction"])
            self.assertFalse(report["cases"][case_id]["available"])
            self.assertNotIn(case_id, report["pairs"])

    def test_requires_complete_calibration_from_the_same_source_for_both_budgets(self):
        low, high = self.calibration
        for reports in ([low], [low, {**high, "complete": False}], [low, {**high, "data_sha256": "other"}]):
            with self.assertRaises(ValueError):
                run_h5(self.dataset, calibration_reports=reports)
