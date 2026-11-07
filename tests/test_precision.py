import unittest
from datetime import date
from fractions import Fraction
from math import cos, radians, sin
from types import SimpleNamespace

import numpy as np

from stream_clustering.analysis import summarize_transfer_precision
from stream_clustering.data import WCEPArticle, WCEPDataset
from stream_clustering.engine import EngineConfig
from stream_clustering.evaluation import Evaluator
from stream_clustering.experiment import run_controlled_precision
from stream_clustering.precision import PrecisionEngine


class TransferPrecisionTests(unittest.TestCase):
    def test_only_eligible_transfers_enter_the_census(self):
        transfers = [
            {"class_id": "A", "eligible": True, "correct": True, "error": False},
            {"class_id": "A", "eligible": True, "correct": False, "error": True,
             "flagged_duplicates": True},
            {"class_id": "B", "eligible": True, "correct": True, "error": False},
            {"class_id": "B", "eligible": True, "correct": False, "error": False},
            {"class_id": "A", "eligible": False, "correct": False, "error": True},
        ]
        self.assertEqual(summarize_transfer_precision(transfers), {
            "transfers": 4, "correct": 2, "error": 1, "ambiguous": 1,
            "precision": 2 / 3,
        })
        self.assertEqual(summarize_transfer_precision(transfers, classes={"A"}), {
            "transfers": 2, "correct": 1, "error": 1, "ambiguous": 0,
            "precision": 0.5,
        })
        self.assertIsNone(summarize_transfer_precision(transfers, classes=set())["precision"])

    def test_precision_is_undefined_for_ambiguous_transfers_only(self):
        transfers = [{"class_id": "A", "eligible": True, "correct": False, "error": False}]
        self.assertEqual(summarize_transfer_precision(transfers), {
            "transfers": 1, "correct": 0, "error": 0, "ambiguous": 1,
            "precision": None,
        })


class ControlledPrecisionTests(unittest.TestCase):
    def make_engine(self, vectors, labels, *, precision=Fraction(1), phase=0, budget=None, delay=0):
        dataset = SimpleNamespace(labels=dict(enumerate(labels)), flagged_duplicates=set())
        evaluator = Evaluator(dataset)
        return PrecisionEngine(
            vectors, config=EngineConfig(assignment_threshold=0.95, budget_window=1),
            budget=budget, delay=delay, evaluator=evaluator, precision=precision, phase=phase,
        )

    def test_selected_quarter_points_average_all_four_phases(self):
        angles = [0, 0, 89, 45, 106, 114, 114, 53, 0, 53, 53, 53]
        order = list(range(len(angles)))
        dataset = WCEPDataset(
            articles=[WCEPArticle(i, str(i), date(2018, 1, 1 if i < 7 else 2)) for i in order],
            labels=dict(enumerate("AACBCCCBABBB")),
            flagged_duplicates=frozenset(),
            order=order,
            embeddings=np.array([(cos(radians(a)), sin(radians(a))) for a in angles]),
        )

        report = run_controlled_precision(dataset, budget=11, precisions=(Fraction(3, 4), Fraction(1, 4)))
        self.assertEqual([point["nominal_precision"] for point in report["points"]], [[1, 4], [3, 4]])
        for point, nonzero_phases in zip(report["points"], (3, 1)):
            phases = point["phases"]
            self.assertEqual([phase["phase"] for phase in phases], [0, 1, 2, 3])
            self.assertEqual(sum(phase["mean_gain"] != 0 for phase in phases), nonzero_phases)
            self.assertEqual(point["mean_gain"], nonzero_phases / 12)

        with self.assertRaisesRegex(ValueError, "precision points"):
            run_controlled_precision(dataset, budget=11, precisions=(Fraction(1, 3),))

    def test_missing_target_preserves_quota_and_budget(self):
        engine = self.make_engine(
            [(0, 0, 1), (0, 1, 0), (1, 0, 0)], "ABA",
            precision=Fraction(1, 2), phase=1, budget=1,
        )
        day = "2026-01-01"
        engine.arrive(0, day)
        source = engine._request_move(0, None, 1.0, 1)
        engine.arrive(1, day)
        target = engine.assignments[1]
        budget_times = tuple(engine._budget_times)

        self.assertIsNone(engine._request_move(0, target, 0.8, 1))
        self.assertEqual(engine.assignments[0], source)
        self.assertEqual(tuple(engine._budget_times), budget_times)
        self.assertEqual(len(engine.request_log), 1)
        (rejection,) = engine.rejections
        self.assertEqual((rejection["n"], rejection["desired_category"]), (0, "correct"))
        self.assertFalse(engine.admissions)

        engine.arrive(2, day)
        self.assertEqual(engine._request_move(0, target, 0.8, 1), engine.assignments[2])
        (admission,) = engine.admissions
        self.assertEqual((admission["n"], admission["category"]), (0, "correct"))
        self.assertTrue(engine.evaluator.transfers[-1]["correct"])
        self.assertIsNone(engine._request_move(0, target, 0.8, 1))
        self.assertFalse(engine.request_log[-1]["accepted"])
        self.assertEqual((len(engine.admissions), len(engine.rejections)), (1, 1))

    def test_existing_transfer_of_detected_class_still_delays_admission(self):
        engine = self.make_engine([(1, 0)] * 3 + [(0, 1)] * 3, "AAABBB", delay=2)
        day = "2026-01-01"
        for row in range(4):
            engine.arrive(row, day)
        target = engine.assignments[3]
        self.assertEqual(engine._request_move(0, target, 0.8, 1), target)
        self.assertEqual(engine.assignments[0], target)
        self.assertNotIn(0, engine.clusters[target].memory)
        self.assertEqual(engine.pending[0].remaining, 2)
        self.assertFalse(engine.admissions)
        self.assertFalse(engine.evaluator.transfers[-1]["eligible"])

        engine.arrive(4, day)
        self.assertEqual(engine.pending[0].remaining, 1)
        engine.arrive(5, day)
        self.assertIn(0, engine.clusters[target].memory)
        self.assertNotIn(0, engine.pending)

        newborn = engine._request_move(0, None, 1.0, 1)
        self.assertIn(0, engine.clusters[newborn].memory)
        self.assertEqual(engine.accepted_changes[-1]["effective_delay"], 0)
        engine.assert_invariants()
