import hashlib
import json
import subprocess
import sys
import unittest
from math import cos, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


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
