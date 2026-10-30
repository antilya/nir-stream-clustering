import unittest
from datetime import date

import numpy as np

from stream_clustering.analysis import compare_h2_order, summarize_h2
from stream_clustering.data import WCEPArticle, WCEPDataset, order_rows


def h1(gains):
    return {
        "classes": len(gains),
        "mean_gain": sum(gains.values()) / len(gains),
        "class_gains": [{"class_id": label, "gain": gain} for label, gain in gains.items()],
    }


class TestH2(unittest.TestCase):
    def test_compare_only_classes_selected_at_both_budgets(self):
        low = h1({"B": -2, "A": 4, "L": 99})
        high = h1({"A": 1, "B": 4, "H": 98})
        report = compare_h2_order(low, high, seed=0)

        self.assertEqual(report["seed"], 0)
        self.assertEqual(report["order"], "seed0")
        self.assertEqual(report["common"]["classes"], 2)
        self.assertEqual(report["common"]["difference_low_minus_high"], -1.5)
        self.assertCountEqual(report["common"]["class_gains"], [
            {"class_id": "A", "gain_low": 4, "gain_high": 1, "difference": 3},
            {"class_id": "B", "gain_low": -2, "gain_high": 4, "difference": -6},
        ])

    def test_bootstrap_shares_class_weights_and_averages_orders(self):
        orders = [
            compare_h2_order(h1({"A": 8, "B": -4}), h1({"A": 0, "B": 0}), seed=None),
            compare_h2_order(h1({"A": -8, "B": 4}), h1({"A": 0, "B": 0}), seed=0),
            compare_h2_order(h1({"A": 12}), h1({"A": 0}), seed=1),
        ]
        summary = summarize_h2(orders)["common_difference"]

        self.assertEqual(summary["mean_of_order_means"], 4.0)
        self.assertEqual(summary["empty_orders"], 0)
        bootstrap = summary["class_bootstrap"]
        self.assertEqual(bootstrap["seed"], 20261107)
        self.assertEqual(bootstrap["resamples"], 20000)
        self.assertEqual(bootstrap["unique_classes"], 2)
        self.assertGreater(bootstrap["invalid_resamples"], 0)
        self.assertLess(bootstrap["invalid_resamples"], bootstrap["resamples"])
        self.assertIsNone(bootstrap["ci95"])
        self.assertEqual(bootstrap["conditional_ci95"], [4.0, 4.0])

    def test_empty_common_group_leaves_interval_undefined(self):
        orders = [
            compare_h2_order(h1({"A": 4}), h1({"A": 0}), seed=None),
            compare_h2_order(h1({"A": 4}), h1({"B": 0}), seed=0),
        ]
        self.assertEqual(summarize_h2(orders)["common_difference"], {
            "mean_of_order_means": None,
            "empty_orders": 1,
            "class_bootstrap": None,
        })

    def test_seeded_order_shuffles_within_days(self):
        dataset = WCEPDataset(
            [WCEPArticle(row, str(row), date(2018, 1, 2 - row % 2)) for row in range(8)],
            dict.fromkeys(range(8), "A"),
            frozenset(),
            [1, 3, 5, 7, 0, 2, 4, 6],
            np.ones((8, 1), dtype=np.float32),
        )
        self.assertEqual(order_rows(dataset, seed=0), [5, 1, 3, 7, 6, 4, 2, 0])
        self.assertEqual(order_rows(dataset, seed=1), [1, 3, 5, 7, 6, 0, 4, 2])
        self.assertEqual(order_rows(dataset), [1, 3, 5, 7, 0, 2, 4, 6])
