import unittest

from stream_clustering.h5.analysis import forecast_h5, pair_h5, summarize_h5


def class_row(class_id, first_day, delay, total_count=9):
    return {
        "class_id": class_id, "first_day": first_day,
        "delay": delay, "total_count": total_count,
    }


def transfer(class_id, stop, *, error=False, correct=False):
    return {
        "class_id": class_id, "eligible": True, "start": 2,
        "error": error, "correct": correct, "cancel_time": None,
        "discovery_time": None, "memory_expiry_time": None,
        "virtual_delay_times": {"1": stop},
    }


class H5AnalysisTests(unittest.TestCase):
    def test_forecast_uses_whole_cohort_and_retains_zero_windows(self):
        baseline = {
            "classes": [class_row(c, "2019-01-01", 3) for c in ("a", "b", "untouched")],
            "end_time": 10, "virtual_delays": [1],
            "transfers": [
                transfer("a", 2, error=True),
                transfer("a", 8, error=True),
                transfer("b", 6, correct=True),
                transfer("b", None),
                transfer("other", 9, error=True),
            ],
        }
        result = forecast_h5(baseline, {"c": -0.5, "b": 0.25}, delay=1)
        features = result["features"]
        self.assertEqual(features["K"], 3)
        self.assertEqual(features["excluded_outside_cohort"], 1)
        self.assertEqual(features["ambiguous"], 1)
        self.assertEqual(features["error_zero_windows"], 1)
        self.assertEqual(features["p0"], 1 / 3)
        self.assertEqual(result["forecast"], {"G": -4 / 3, "T": -4.0, "c": -0.5, "b": 0.25})

    def test_pairing_checks_cohort_metadata(self):
        dates = {"start_day": "2019-01-01", "end_day": "2019-01-15"}
        before = [class_row("a", "2019-01-01", 5)]
        for after in (
            [class_row("b", "2019-01-01", 5)],
            [class_row("a", "2019-01-01", 5, total_count=8)],
            [class_row("a", "2019-01-02", 5)],
            before * 2,
        ):
            with self.subTest(after=after), self.assertRaises(ValueError):
                pair_h5(before, after, **dates)

    def test_blocks_share_draws_and_keep_empty_draws_undefined(self):
        dates = {"start_day": "2019-01-01", "end_day": "2019-01-15"}
        before = [class_row("a", dates["start_day"], 5), class_row("b", dates["end_day"], 9)]
        after = [{**row, "delay": 3} for row in before]
        pairs = {
            "positive": pair_h5(before, list(reversed(after)), **dates),
            "negative": pair_h5(after, before, **dates),
            "sparse": pair_h5(before[1:], after[1:], **dates),
        }
        predictions = {case_id: {"forecast": {"G": 0.5}} for case_id in pairs}
        result = summarize_h5(pairs, predictions, **dates)
        primary = result["primary"]
        stats = result["bootstrap"]["primary"]["conditions"]
        self.assertEqual(pairs["positive"]["daily_gain"], [2] + [0] * 13 + [6])
        self.assertEqual(primary["positive"]["ci95"], [2, 6])
        self.assertEqual(primary["positive"]["status"], "sign_match")
        self.assertEqual(primary["negative"]["ci95"], [-6, -2])
        self.assertEqual(primary["negative"]["status"], "sign_mismatch")
        self.assertEqual(stats["positive"]["resampled_denominators"], stats["negative"]["resampled_denominators"])
        self.assertEqual(set(stats["positive"]["resampled_denominators"]), {1, 2})
        self.assertGreater(stats["sparse"]["undefined_replicates"], 0)
        self.assertIsNone(primary["sparse"]["ci95"])
        self.assertEqual(primary["sparse"]["status"], "uninformative")
        self.assertFalse(result["bootstrap"]["sensitivity"]["28"]["available"])

    def test_positive_interval_alone_does_not_trigger_h5(self):
        dates = {"start_day": "2019-01-01", "end_day": "2019-01-14"}
        before = [class_row("a", dates["start_day"], 4), class_row("b", dates["end_day"], 3)]
        after = [{**row, "delay": 3} for row in before]
        pairs = {"small": pair_h5(before, after, **dates)}
        result = summarize_h5(pairs, {"small": {"forecast": {"G": 0.5}}}, **dates)
        self.assertEqual(result["primary"]["small"]["ci95"], [0.5, 0.5])
        self.assertEqual(result["primary"]["small"]["status"], "uninformative")
