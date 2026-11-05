import unittest

from stream_clustering.exposure import exposure_window, summarize_exposure


def transfer(**overrides):
    return {
        "class_id": "A",
        "eligible": True,
        "correct": False,
        "error": True,
        "start": 5,
        "include_time": 5,
        "cancel_time": None,
        "discovery_time": None,
        "memory_expiry_time": None,
        "review_window_exit_time": 6,
        "virtual_delay_times": {"1": None},
        **overrides,
    }


class ExposureTests(unittest.TestCase):
    def test_window_ends_at_first_relevant_event_or_stream_end(self):
        examples = (
            (transfer(), 8),
            (transfer(cancel_time=5, discovery_time=8), 0),
            (transfer(discovery_time=7, memory_expiry_time=9), 2),
            (transfer(memory_expiry_time=8, virtual_delay_times={"1": 9}), 3),
            (transfer(virtual_delay_times={"1": 12}), 7),
        )
        for row, expected in examples:
            with self.subTest(row=row):
                self.assertEqual(exposure_window(row, delay=1, end_time=13), expected)

    def test_summary_retains_zero_windows_and_respects_class_cohort(self):
        result = {
            "end_time": 13,
            "virtual_delays": [1],
            "transfers": [
                transfer(),
                transfer(cancel_time=5),
                transfer(correct=True, error=False, virtual_delay_times={"1": 7}),
                transfer(error=False),
                transfer(eligible=False),
                transfer(class_id="B"),
            ],
        }
        self.assertEqual(summarize_exposure(result, delay=1, classes={"A"}), {
            "eligible": 4,
            "clear": 3,
            "correct": 1,
            "error": 2,
            "ambiguous": 1,
            "error_window_sum": 8,
            "correct_window_sum": 2,
            "S0": 4.0,
            "W0": 2.0,
            "p0": 1 / 3,
            "error_zero_windows": 1,
            "correct_zero_windows": 0,
        })
        empty = summarize_exposure(result, delay=1, classes=set())
        self.assertEqual(empty["eligible"], 0)
        self.assertTrue(all(empty[key] is None for key in ("S0", "W0", "p0")))
        with self.assertRaisesRegex(ValueError, "delay was not tracked"):
            summarize_exposure(result, delay=10)
