import unittest
from fractions import Fraction

from stream_clustering.threshold import compare_quota_boundaries, compare_wcep_thresholds, predict_threshold


class TestThreshold(unittest.TestCase):
    def test_signed_effects_and_conditional_balance(self):
        exposure = {"S0": 20, "W0": 10, "error_window_sum": 80, "correct_window_sum": 10}
        report = predict_threshold({"c": 0.002, "b": 0.004}, exposure, class_count=8)
        self.assertAlmostEqual(report["G"], 0.015)
        self.assertEqual(report["conditional_balance_p"], 0.5)

        inactive = predict_threshold({"c": 0, "b": 0}, exposure, class_count=8)
        self.assertEqual(inactive["G"], 0)
        self.assertEqual(inactive["balance_status"], "both_effects_zero")
        self.assertIsNone(inactive["conditional_balance_p"])

        signed = predict_threshold({"c": -0.002, "b": 0.004}, exposure, class_count=8)
        self.assertLess(signed["G"], 0)
        self.assertIsNone(signed["conditional_balance_p"])

    def test_source_endpoints_and_piecewise_thresholds_have_separate_errors(self):
        source = [(0, 3), (Fraction(1, 2), -1), (1, -2)]
        target = [(0, 2), (Fraction(1, 2), 1), (Fraction(3, 4), -1), (1, -2)]
        report = compare_quota_boundaries(source, target)
        self.assertEqual(report["source_endpoint_line"]["threshold"], 0.6)
        self.assertEqual(report["source_measured"]["threshold"], 0.375)
        self.assertEqual(report["target_measured"]["threshold"], 0.625)
        self.assertEqual(report["target_measured"]["crossings"][0]["exact_bracket"], [[1, 2], [3, 4]])
        self.assertTrue(report["model_in_target_bracket"])
        self.assertEqual(report["model_absolute_error"], 0.025)
        self.assertEqual(report["transfer_absolute_error"], 0.25)

    def test_ambiguous_or_unavailable_boundaries_keep_errors_undefined(self):
        source = [(0, 3), (1, -2)]
        for expected, target, count in (
            ("no_two_sided_boundary", [(0, 1), (1, 2)], 0),
            ("zero_gain_on_grid", [(0, 1), (0.5, 0), (1, -1)], 0),
            ("multiple_sign_boundaries", [(0, 1), (0.5, -1), (1, 1)], 2),
            ("undefined_gain", [(0, 1), (0.5, None), (1, -1)], 0),
        ):
            with self.subTest(status=expected):
                report = compare_quota_boundaries(source, target)
                measured = report["target_measured"]
                self.assertEqual(measured["status"], expected)
                self.assertEqual(len(measured["crossings"]), count)
                self.assertIsNone(measured["threshold"])
                self.assertIsNone(report["model_absolute_error"])
                self.assertIsNone(report["transfer_absolute_error"])

    def test_quota_without_eligible_transfers_cannot_support_a_boundary(self):
        source = {"B": 11, "order": "original", "config": {}, "data_sha256": "18", "embeddings_sha256": "18"}
        target = {**source, "data_sha256": "19", "embeddings_sha256": "19"}
        calibration = {**source, "complete": True, "coefficients": {"1": {"c": 0, "b": 0}}}
        exposure = {**target, "classes": 2, "exposure": {"1": {
            "S0": 10, "W0": 20, "error_window_sum": 10, "correct_window_sum": 20,
        }}}
        points = []
        for p, gain in ((Fraction(0), 1), (Fraction(1, 2), 1), (Fraction(1), -1)):
            arms = {arm: {"precision": {"precision": float(p)}} for arm in ("m0", "m1")}
            points.append({"nominal_precision": list(p.as_integer_ratio()), "mean_gain": gain,
                           "phases": [{"phase": phase, **arms} for phase in range(p.denominator)]})
        still_positive = {**points[1], "phases": [points[1]["phases"][0], {
            **points[1]["phases"][1], "m1": {"precision": {"precision": None}},
        }]}
        args = {"source_reports": [{**source, "delays": [0, 1], "points": points}],
                "target_reports": [{**target, "delays": [0, 1], "points": [points[0], still_positive, points[2]]}]}
        result = compare_wcep_thresholds(calibration, exposure, **args)["quota_boundaries"]
        self.assertEqual(result["target_points"][1]["mean_gain"], 1)
        self.assertFalse(result["target_points"][1]["precision_available"])
        self.assertEqual(result["target_measured"]["status"], "undefined_gain")
        self.assertIsNone(result["model_absolute_error"])
