import hashlib
import json
import subprocess
import sys
import unittest
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stream_clustering.analysis import summarize_h1


class TestWCEPExperiment(unittest.TestCase):
    def test_run_and_pair_save_results(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "articles.json"
            embeddings = root / "embeddings.npy"
            angles = [0, 0, 89, 45, 106, 114, 114, 53, 0, 53, 53, 53]
            labels = "AACBCCCBABBB"
            source = {name: {} for name in ("id", "date", "title", "text", "story")}
            vectors = []
            for row, index in enumerate([*range(7, 12), *range(7)]):
                key = str(row)
                source["id"][key] = 100 + index
                source["date"][key] = "2018-01-01" if index < 7 else "2018-01-02"
                source["title"][key] = f"Article {index}"
                source["text"][key] = "Duplicate" if index in (2, 3) else f"Text {index}"
                source["story"][key] = labels[index]
                angle = radians(angles[index])
                vectors.append((cos(angle), sin(angle)))
            data.write_text(json.dumps(source), encoding="utf-8")
            np.save(embeddings, np.array(vectors, dtype=np.float32))
            checksums = {
                "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                "sha256": hashlib.sha256(embeddings.read_bytes()).hexdigest(),
            }
            embeddings.with_suffix(".json").write_text(json.dumps(checksums), encoding="utf-8")
            command = [sys.executable, "-B", "-m", "stream_clustering"]
            inputs = ["--data", str(data), "--embeddings", str(embeddings)]
            reports = {}
            for delay, inclusion, budget in ((0, 7, "1"), (1, 9, "1"), (1, 9, "unlimited")):
                with self.subTest(delay=delay, budget=budget):
                    output = root / "results" / f"b{budget}_m{delay}.json"
                    args = command + [
                        "run", *inputs,
                        "--budget", budget, "--delay", str(delay), "--output", str(output),
                    ]
                    completed = subprocess.run(args, capture_output=True, text=True)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    payload = json.loads(output.read_bytes())
                    reports[budget, delay] = payload
                    self.assertEqual(payload["B"], None if budget == "unlimited" else int(budget))
                    self.assertEqual(payload["m"], delay)
                    self.assertEqual(payload["data_sha256"], checksums["data_sha256"])
                    self.assertEqual(payload["embeddings_sha256"], checksums["sha256"])
                    result = payload["result"]
                    self.assertEqual(result["end_time"], 12)
                    self.assertEqual(result["quality"]["articles"], 12)
                    self.assertEqual({row["class_id"] for row in result["classes"]}, {"A", "B", "C"})
                    transfer = next(row for row in result["transfers"] if row["row_id"] == 8)
                    self.assertEqual((transfer["start"], transfer["include_time"]), (7, inclusion))
                    self.assertTrue(transfer["flagged_duplicates"])
                    moves = payload["accepted_changes"]
                    self.assertEqual(moves[transfer["move_index"]]["row_id"], transfer["row_id"])
                    requests = payload["requests"]
                    blocked = sum(not request["accepted"] for request in requests)
                    self.assertEqual(payload["budget_use"], {
                        "requests": len(requests), "accepted": len(moves),
                        "blocked": blocked, "binding": blocked > 0,
                    })
                    if budget == "unlimited":
                        self.assertEqual(blocked, 0)

            previous = output.read_bytes()
            retry = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(retry.returncode, 2)
            self.assertIn("output already exists", retry.stderr)
            self.assertEqual(output.read_bytes(), previous)

            output = root / "results" / "pair.json"
            args = command + ["pair", *inputs, "--budget", "1", "--output", str(output)]
            completed = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            pair = json.loads(output.read_bytes())
            self.assertEqual(pair["m0"], reports["1", 0])
            self.assertEqual(pair["m1"], reports["1", 1])
            self.assertEqual(pair["class_gains"], [
                {"class_id": "A", "delay_m0": 3, "delay_m1": 3, "gain": 0},
                {"class_id": "B", "delay_m0": 5, "delay_m1": 4, "gain": 1},
                {"class_id": "C", "delay_m0": 3, "delay_m1": 3, "gain": 0},
            ])
            self.assertEqual(pair["h1"], {
                "classes": 1,
                "class_share": 1 / 3,
                "article_share": 5 / 12,
                "mean_gain": 1.0,
                "improved": 1,
                "worsened": 0,
                "unchanged": 0,
                "class_gains": [pair["class_gains"][1]],
            })

            output = root / "results" / "exposure.json"
            completed = subprocess.run(command + [
                "exposure", "--baseline", str(output.with_name("b1_m0.json")), "--output", str(output),
            ], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            exposure = json.loads(output.read_bytes())
            self.assertEqual(exposure["B"], 1)
            self.assertEqual(exposure["classes"], 3)
            self.assertEqual(list(exposure["exposure"]), ["1", "3", "10"])
            self.assertGreater(exposure["exposure"]["1"]["error"], 0)

            baseline = reports["1", 0]["result"]
            transfer = next(row for row in baseline["transfers"] if row["row_id"] == 8)
            output = root / "results" / "paired-effects.json"
            completed = subprocess.run(command + [
                "paired-effects", *inputs, "--budget", "1", "--delay", "1",
                "--move-index", str(transfer["move_index"]), "--output", str(output),
            ], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            local = json.loads(output.read_bytes())
            self.assertEqual(local["branch_count"], 1)
            case, = local["cases"]
            self.assertEqual((case["move_index"], case["row_id"], case["m"]), (transfer["move_index"], 8, 1))
            self.assertEqual(case["own_gain"], 1)
            self.assertEqual(local["coefficients"]["1"]["c"], 1 / case["baseline_window"])
            self.assertIsNone(local["coefficients"]["1"]["b"])

            output = root / "results" / "h2.json"
            args = command + ["h2", *inputs, "--repeats", "1", "--output", str(output)]
            completed = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            h2 = json.loads(output.read_bytes())
            self.assertEqual(h2["budgets"], {"low": 11, "high": None})
            self.assertEqual(h2["delays"], [0, 1])
            self.assertEqual([(row["order"], row["seed"]) for row in h2["orders"]], [
                ("original", None), ("seed0", 0),
            ])
            self.assertEqual(h2["orders"][0]["common"]["class_gains"], [
                {"class_id": "B", "gain_low": 1, "gain_high": 1, "difference": 0},
            ])

            output = root / "results" / "precision.json"
            args = command + ["precision", *inputs, "--repeats", "1", "--output", str(output)]
            completed = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            precision = json.loads(output.read_bytes())
            original, shuffled = precision["orders"]
            self.assertEqual((original["seed"], shuffled["seed"]), (None, 0))
            self.assertEqual(original["common"]["class_ids"], ["B"])
            self.assertEqual(original["common"]["low"]["mean_gain"], 1.0)
            self.assertEqual(original["common"]["low"]["m0"]["correct"], 0)
            self.assertGreater(original["common"]["low"]["m0"]["error"], 0)

            output = root / "results" / "controlled.json"
            args = command + ["controlled-precision", *inputs, "--budget", "11", "--output", str(output)]
            completed = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            controlled = json.loads(output.read_bytes())
            low, midpoint, high = controlled["points"]
            self.assertEqual([point["nominal_precision"] for point in controlled["points"]], [[0, 1], [1, 2], [1, 1]])
            self.assertEqual([phase["phase"] for phase in midpoint["phases"]], [0, 1])
            self.assertEqual(midpoint["mean_gain"], sum(phase["mean_gain"] for phase in midpoint["phases"]) / 2)
            self.assertEqual(low["phases"][0]["m0"]["precision"]["correct"], 0)
            self.assertEqual(high["phases"][0]["m0"]["precision"]["error"], 0)

    def test_h1_selects_early_baseline_errors(self):
        labels = dict(enumerate("AAAABBBBCCCCDDDDEEEE"))
        order = list(reversed(labels))
        third = {"row_id": 1, "class_id": "A", "eligible": True, "error": True}
        excluded = [
            {"row_id": 4, "class_id": "B", "eligible": True, "error": True},
            {"row_id": 11, "class_id": "C", "eligible": False, "error": True},
            {"row_id": 15, "class_id": "D", "eligible": True, "error": False},
        ]
        first = {"row_id": 19, "class_id": "E", "eligible": True, "error": True}
        gains = [
            {"class_id": label, "delay_m0": before, "delay_m1": after, "gain": before - after}
            for label, before, after in [("A", 3, 4), ("B", 4, 4), ("C", 3, 3), ("D", 3, 3), ("E", 3, 3)]
        ]

        self.assertEqual(summarize_h1(labels, order, [third, third, *excluded, first], gains), {
            "classes": 2,
            "class_share": 2 / 5,
            "article_share": 8 / 20,
            "mean_gain": -0.5,
            "improved": 0,
            "worsened": 1,
            "unchanged": 1,
            "class_gains": [gains[0], gains[4]],
        })
        self.assertEqual(summarize_h1(labels, order, excluded, gains), {
            "classes": 0,
            "class_share": 0.0,
            "article_share": 0.0,
            "mean_gain": None,
            "improved": 0,
            "worsened": 0,
            "unchanged": 0,
            "class_gains": [],
        })
