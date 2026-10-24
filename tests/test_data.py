import hashlib
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stream_clustering.data import load_wcep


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
