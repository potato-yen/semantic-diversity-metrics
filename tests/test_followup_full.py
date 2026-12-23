import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from diversity.followup.full import ordered_ids, verify_model


class OrderedIdsTests(unittest.TestCase):
    def test_sorts_by_word_count_then_character_count_then_id(self):
        rows = [
            {"id": "a", "text": "x y"},
            {"id": "b", "text": "longword"},
            {"id": "d", "text": "xx"},
            {"id": "c", "text": "yy"},
            {"id": "e", "text": "z"},
            {"id": "f", "text": "x\ty"},
        ]
        self.assertEqual(ordered_ids(rows), ["e", "c", "d", "b", "a", "f"])

    def test_rejects_invalid_rows(self):
        cases = {
            "empty input": [],
            "duplicate ID": [{"id": "a", "text": "x"}, {"id": "a", "text": "y"}],
            "blank ID": [{"id": " \t", "text": "x"}],
            "blank text": [{"id": "a", "text": " \t"}],
        }
        for name, rows in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                ordered_ids(rows)


class VerifyModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.ids = ["b", "a"]
        self.ids_path = self.directory / "row_ids.json"
        self.vectors_path = self.directory / "vectors.npy"
        self.run_path = self.directory / "run.json"
        self.ids_path.write_text(json.dumps(self.ids), encoding="utf-8")
        self.write_vectors(np.eye(2, dtype=np.float64))

    def write_vectors(self, vectors):
        np.save(self.vectors_path, vectors)
        manifest = {
            "vectors_sha256": hashlib.sha256(self.vectors_path.read_bytes()).hexdigest(),
            "ids_sha256": hashlib.sha256(self.ids_path.read_bytes()).hexdigest(),
        }
        self.run_path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_accepts_valid_model_and_norm_within_tolerance(self):
        verify_model(self.directory, self.ids, 2)
        self.write_vectors(np.diag([1.0 + 5e-11, 1.0]))
        verify_model(self.directory, self.ids, 2)

    def test_rejects_unexpected_id_order(self):
        with self.assertRaises(ValueError):
            verify_model(self.directory, self.ids[::-1], 2)

    def test_checks_both_hashes_against_file_bytes(self):
        for path in (self.ids_path, self.vectors_path):
            with self.subTest(file=path.name):
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\n")
                    with self.assertRaises(ValueError):
                        verify_model(self.directory, self.ids, 2)
                finally:
                    path.write_bytes(original)

    def test_rejects_invalid_vectors_with_matching_hashes(self):
        cases = {
            "one-dimensional array": np.array([1.0, 0.0]),
            "wrong row count": np.array([[1.0, 0.0]]),
            "wrong dimension": np.array([[1.0], [1.0]]),
            "wrong dtype": np.eye(2, dtype=np.float32),
            "NaN": np.diag([np.nan, 1.0]),
            "infinity": np.diag([np.inf, 1.0]),
            "norm outside tolerance": np.diag([1.0 + 2e-10, 1.0]),
        }
        for name, vectors in cases.items():
            with self.subTest(name=name):
                self.write_vectors(vectors)
                with self.assertRaises(ValueError):
                    verify_model(self.directory, self.ids, 2)


if __name__ == "__main__":
    unittest.main()
