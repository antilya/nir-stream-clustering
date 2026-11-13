import hashlib
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from stream_clustering.__main__ import main
from stream_clustering.data import load_local_wcep, load_wcep


class TestWCEPLoader(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_path = Path(directory.name) / "articles.json"
        self.embeddings_path = self.data_path.with_name("embeddings.npy")
        source = {
            "id": {"2": 103, "1": 102, "0": 101},
            "date": {"0": "2018-01-02T21:00:00Z", "1": 1514764800000, "2": "2018-01-01"},
            "title": {"0": "One", "1": "Two", "2": "Three"},
            "text": {"0": "First", "1": "Second", "2": "First"},
            "story": {"0": 3, "1": 3, "2": 4},
        }
        self.data_path.write_text(json.dumps(source), encoding="utf-8")
        self.embeddings = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        np.save(self.embeddings_path, self.embeddings)
        self.embeddings_path.with_suffix(".json").write_text(json.dumps({
            "data_sha256": hashlib.sha256(self.data_path.read_bytes()).hexdigest(),
            "sha256": hashlib.sha256(self.embeddings_path.read_bytes()).hexdigest(),
        }), encoding="utf-8")

    def test_chronological_order_keeps_the_source_row_embeddings(self):
        dataset = load_wcep(self.data_path, self.embeddings_path)

        self.assertEqual(dataset.order, [1, 2, 0])
        self.assertEqual(dataset.flagged_duplicates, {0, 2})
        self.assertFalse(dataset.embeddings.flags.writeable)
        self.assertEqual([article.row_id for article in dataset.articles], [0, 1, 2])
        self.assertEqual([
            (dataset.articles[row].original_id, dataset.articles[row].day,
             dataset.labels[row], tuple(dataset.embeddings[row]))
            for row in dataset.order
        ], [
            ("102", date(2018, 1, 1), "3", (0, 1)),
            ("103", date(2018, 1, 1), "4", (1, 1)),
            ("101", date(2018, 1, 2), "3", (1, 0)),
        ])

    def test_embedding_rows_cannot_be_swapped(self):
        np.save(self.embeddings_path, self.embeddings[[1, 0, 2]])

        with self.assertRaisesRegex(ValueError, "embedding checksum mismatch"):
            load_wcep(self.data_path, self.embeddings_path)

    def test_named_dataset_checks_the_pinned_pair_independently_of_sidecars(self):
        data = self.data_path.rename(self.data_path.with_name("WCEP19_prepared.json"))
        embeddings = self.embeddings_path.rename(self.embeddings_path.with_name("WCEP19_embeddings.npy"))
        known_data = hashlib.sha256(data.read_bytes()).hexdigest()
        known_embeddings = hashlib.sha256(embeddings.read_bytes()).hexdigest()
        sidecar = embeddings.with_suffix(".json")
        sidecar.write_text("invalid metadata", encoding="utf-8")
        with (
            patch("stream_clustering.data._LOCAL_DATA", data.parent),
            patch.dict("stream_clustering.data._WCEP_LOCAL_INPUTS", {
                "WCEP19": (data.name, known_data, known_embeddings),
            }),
            patch.object(sys, "argv", ["stream_clustering", "load", "--dataset", "wcep19"]),
            redirect_stdout(StringIO()) as output,
        ):
            main()
            self.assertIn("Articles: 3, classes: 2, dimensions: 2", output.getvalue())

            np.save(embeddings, self.embeddings[[1, 0, 2]])
            sidecar.write_text(json.dumps({
                "data_sha256": known_data,
                "sha256": hashlib.sha256(embeddings.read_bytes()).hexdigest(),
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "embedding checksum mismatch"):
                load_local_wcep("WCEP19")

            data.write_bytes(data.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "data checksum mismatch"):
                load_local_wcep("WCEP19")

    def test_load_accepts_an_explicit_metadata_path(self):
        metadata = self.embeddings_path.with_suffix(".json").rename(
            self.data_path.with_name("checksums.json")
        )
        arguments = [
            "stream_clustering", "load", "--data", str(self.data_path),
            "--embeddings", str(self.embeddings_path), "--metadata", str(metadata),
        ]
        with patch.object(sys, "argv", arguments), redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("Articles: 3, classes: 2, dimensions: 2", output.getvalue())

    def test_load_rejects_incomplete_or_mixed_input_options(self):
        for flags, error in (
            (["--data", "articles.json"], "--data requires --embeddings"),
            (["--dataset", "WCEP18", "--data", "articles.json"], "not allowed with argument"),
            (["--dataset", "WCEP18", "--embeddings", "vectors.npy"], "--dataset cannot be used"),
            (["--dataset", "WCEP18", "--metadata", "checksums.json"], "--dataset cannot be used"),
        ):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", ["stream_clustering", "load", *flags]),
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit) as error_exit,
            ):
                main()
            self.assertEqual(error_exit.exception.code, 2)
            self.assertIn(error, stderr.getvalue())
