import unittest

from stream_clustering import Article, EngineConfig, run_stream
from stream_clustering.demo import demo_articles
from stream_clustering.engine import StreamEngine


class TestClusterCenters(unittest.TestCase):
    def test_assignment_uses_the_center_after_admission(self):
        engine = StreamEngine(
            [(1, 0), (0.6, 0.8), (0.2, 0.98)],
            config=EngineConfig(assignment_threshold=0.55),
        )
        for row_id in range(3):
            engine.arrive(row_id, "2026-01-01")

        self.assertEqual(engine.assignments, {0: 0, 1: 0, 2: 0})

    def test_transfer_updates_source_and_destination_centers(self):
        engine = StreamEngine(
            [(1, 0), (0, 1), (1, 0), (1, 1)],
            config=EngineConfig(assignment_threshold=0.8),
        )
        engine.arrive(0, "2026-01-01")
        engine.arrive(1, "2026-01-01")
        engine._request_move(0, target=1, confidence=0.7, round_index=1)
        engine.arrive(2, "2026-01-01")
        engine.arrive(3, "2026-01-01")

        self.assertEqual(engine.assignments, {0: 1, 1: 1, 2: 2, 3: 1})

    def test_expired_memory_does_not_supply_a_center(self):
        engine = StreamEngine([(1, 0), (1, 0)], config=EngineConfig(memory_days=1))
        engine.arrive(0, "2026-01-01")
        engine.arrive(1, "2026-01-02")

        self.assertEqual(engine.assignments, {0: 0, 1: 1})

    def test_opposite_vectors_leave_no_center(self):
        engine = StreamEngine([(1, 0), (-1, 0), (-1, 0)])
        engine.arrive(0, "2026-01-01")
        engine.arrive(1, "2026-01-01")
        engine._request_move(0, target=1, confidence=0.0, round_index=1)
        engine.arrive(2, "2026-01-01")

        self.assertEqual(engine.assignments, {0: 1, 1: 1, 2: 2})

    def test_reactivated_center_keeps_its_cluster_id_priority(self):
        engine = StreamEngine([(1, 0), (0, 1), (0, 1), (-1, 0), (0, 1)])
        day = "2026-01-01"
        for row_id in range(4):
            engine.arrive(row_id, day)

        engine._request_move(0, target=2, confidence=0.0, round_index=1)
        engine._request_move(1, target=0, confidence=0.0, round_index=1)
        engine.arrive(4, day)

        self.assertEqual(engine.assignments[2], 1)
        self.assertEqual(engine.assignments[4], 0)


class TestStreamEvaluation(unittest.TestCase):
    def test_delay_changes_admission_and_detection_in_the_demo(self):
        articles = demo_articles()
        for delay, inclusion_time, detected, detection_delay in (
            (0, 7, False, 5),
            (1, 9, True, 4),
        ):
            with self.subTest(delay=delay):
                result = run_stream(articles, budget=1, delay=delay)
                (transfer,) = result["transfers"]
                self.assertTrue(transfer["eligible"] and transfer["error"])
                self.assertEqual((transfer["row_id"], transfer["start"]), (3, 7))
                self.assertEqual(transfer["include_time"], inclusion_time)
                class_b = next(row for row in result["classes"] if row["class_id"] == "B")
                self.assertEqual(
                    (class_b["detected"], class_b["delay"]), (detected, detection_delay)
                )

    def test_detection_requires_a_strict_majority_and_a_new_enough_cluster(self):
        # A ties 3:3. B has a majority in an older cluster.
        articles = [Article("2026-01-01", (1, 0), label) for label in "ABBBAA"]
        result = run_stream(articles, budget=1, delay=0)
        detection = {
            row["class_id"]: (row["detected"], row["delay"])
            for row in result["classes"]
        }

        self.assertEqual(detection, {"A": (False, 3), "B": (False, 3)})
