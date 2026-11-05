import unittest
from datetime import date
from math import cos, radians, sin

import numpy as np

from stream_clustering.data import WCEPArticle, WCEPDataset
from stream_clustering.engine import EngineConfig
from stream_clustering.paired import run_paired_effects


class TestPairedEffects(unittest.TestCase):
    def test_reuses_baseline_suffix_after_memory_converges(self):
        days = [1] * 7 + [2] * 3 + [3] * 2
        angles = [0, 0, 89, 45, 106, 114, 114, 0, 0, 180, 180, 180]
        dataset = WCEPDataset(
            articles=[WCEPArticle(i, str(i), date(2020, 1, day)) for i, day in enumerate(days)],
            labels=dict(enumerate("AACBCCCAABBB")),
            flagged_duplicates=frozenset(),
            order=list(range(len(days))),
            embeddings=np.array([(cos(radians(a)), sin(radians(a))) for a in angles]),
        )

        report = run_paired_effects(dataset, budget=1, config=EngineConfig(), delays=(1,))
        (case,) = report["cases"]
        self.assertTrue(report["complete"])
        self.assertEqual((case["row_id"], case["category"]), (3, "error"))
        self.assertEqual((case["baseline_window"], case["actual_window"]), (1, 1))
        self.assertEqual(case["actual_window_reasons"], ["include_time"])
        self.assertEqual(case["changed_class_gains"], {})
        self.assertEqual(case["detection_changed_class_ids"], [])
        self.assertTrue(case["coalesced"])
        self.assertEqual(case["replayed_articles"], 3)
