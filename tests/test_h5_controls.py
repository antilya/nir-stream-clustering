import unittest
from datetime import date, timedelta
from fractions import Fraction

import numpy as np

from stream_clustering.engine import EngineConfig, StreamEngine
from stream_clustering.h5.controls import ConfidenceQuotaEngine, admission_fraction, quota_accounting


class H5ControlTests(unittest.TestCase):
    def test_mechanical_fraction_counts_all_live_transfer_episodes(self):
        transfers = [
            {"age_days_at_transfer": 6, "include_time": 4, "eligible": False},
            {"age_days_at_transfer": 1, "include_time": None, "eligible": True},
            {"age_days_at_transfer": 7, "include_time": None, "eligible": True},
        ]
        accounting = admission_fraction({"transfers": transfers}, memory_days=7)
        self.assertEqual(accounting["live_existing_episodes"], 2)
        self.assertEqual(accounting["fraction"], [1, 2])
        self.assertIsNone(admission_fraction({"transfers": []}, memory_days=7)["fraction"])

    def test_confidence_tie_uses_move_order_with_a_newborn_target(self):
        embeddings = [[1., 0.], [-1., 0.], [-.8, .6], [.8, .6]]
        engine = ConfidenceQuotaEngine(embeddings, fraction=Fraction(1, 2))
        engine.day = date(2019, 1, 1)
        engine.t = len(embeddings)
        engine._new_cluster()
        other = engine._new_cluster()
        for row, cluster in enumerate((0, other, other, other)):
            engine.arrivals[row] = row + 1
            engine.dates[row] = engine.day
            engine.assignments[row] = cluster
            engine.clusters[cluster].members.add(row)
            engine._admit(row, "arrival")
        engine._review_round([1, 2, 3], 1)
        engine.assert_invariants()

        newborn, admitted, held = engine.accepted_changes
        self.assertFalse(newborn["existing_target"])
        self.assertEqual(admitted["target"], newborn["target"])
        self.assertEqual(admitted["confidence"], held["confidence"])
        self.assertEqual(engine.round_diagnostics[0]["selected_move_indices"], [1])
        self.assertEqual(engine.clusters[newborn["target"]].memory, {1, 2})
        self.assertEqual(engine.pending[3].remaining, len(embeddings) + 1)

    def test_confidence_endpoints_match_native_immediate_and_never(self):
        vectors = np.random.default_rng(2804).normal(size=(96, 3))
        config = EngineConfig(review_threshold=1, assignment_threshold=.65, memory_days=3)
        for budget in (11, None):
            for fraction, delay in ((Fraction(0), len(vectors) + 1), (Fraction(1), 0)):
                with self.subTest(budget=budget, fraction=fraction):
                    native = StreamEngine(vectors, config, budget, delay)
                    quota = ConfidenceQuotaEngine(vectors, config, budget, fraction=fraction)
                    for row in range(len(vectors)):
                        day = date(2019, 1, 1) + timedelta(days=row // 8)
                        native.arrive(row, day)
                        quota.arrive(row, day)
                    native.finish()
                    quota.finish()
                    quota.assert_invariants()
                    self.assertTrue(native.accepted_changes)
                    self.assertEqual(quota.request_log, native.request_log)
                    self.assertEqual(quota.accepted_changes, native.accepted_changes)
                    self.assertEqual(quota.pending, native.pending)
                    self.assertEqual(
                        [c.memory for c in quota.clusters.values()],
                        [c.memory for c in native.clusters.values()],
                    )

    def test_cumulative_quota_matches_mechanical_admissions(self):
        fraction = Fraction(2, 5)
        vectors = np.random.default_rng(234).normal(size=(120, 4))
        transfers = {}

        def observe(event, engine):
            if event["type"] == "move" and event["existing_target"]:
                row = event["row_id"]
                transfers[row] = record = {
                    "age_days_at_transfer": (engine.day - engine.dates[row]).days,
                    "include_time": None,
                }
                episodes.append(record)
            elif event["type"] == "inclusion" and event["reason"] == "move":
                transfers[event["row_id"]]["include_time"] = event["t"]

        episodes = []
        config = EngineConfig(review_threshold=1, assignment_threshold=.65, memory_days=3)
        engine = ConfidenceQuotaEngine(vectors, config, 11, observe, fraction=fraction)
        for row in range(len(vectors)):
            engine.arrive(row, date(2019, 1, 1) + timedelta(days=row // 5))
        engine.finish()

        engine.assert_invariants()
        own = quota_accounting({"transfers": episodes}, fraction, memory_days=3)
        self.assertGreater(own["own_live_existing_transfers"], 0)
        self.assertTrue(own["less_than_one_transfer_fraction"])
        self.assertEqual(own["immediate_admissions"], int(fraction * own["own_live_existing_transfers"]))
        summary = engine.quota_summary()
        self.assertEqual(own, {key: summary[key] for key in own})
