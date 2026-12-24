"""File-level isolation of the Step 2 prediction program, with synthetic data only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from diversity.data import write_json, write_jsonl
from diversity.followup.encode import write_checksums
from diversity.followup.step2_predict import predict_representation, read_calibration


class CalibrationFileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        # Text i belongs to class i // 70. Its last 10 places are calibration texts.
        self.bases = [{"t": t, "samples": [{"id": f"text-{70 * y + i}", "y": y}
                                            for y in range(10) for i in range(60, 70)]}
                      for t in range(100)]
        write_jsonl(self.directory / "calibration.jsonl", self.bases)
        write_jsonl(self.directory / "validation.jsonl", [{"t": 0, "samples": []}])
        write_json(self.directory / "run.json", {})
        write_checksums(self.directory)

    def test_predicts_without_the_validation_file(self):
        rng = np.random.default_rng(900_123)
        matrix = rng.normal(size=(700, 5))
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        index = {f"text-{i}": i for i in range(700)}
        expected = predict_representation(read_calibration(self.directory), index, matrix, (10, 30, 50))

        (self.directory / "validation.jsonl").unlink()
        matrix[[i for i in range(700) if i % 70 < 60]] = np.nan
        actual = predict_representation(read_calibration(self.directory), index, matrix, (10, 30, 50))
        self.assertEqual(len(actual), 300)
        self.assertEqual(actual, expected)

    def test_validation_file_is_never_opened(self):
        opened, original = [], Path.open

        def record(path, *arguments, **options):
            opened.append(path.name)
            return original(path, *arguments, **options)

        with patch.object(Path, "open", record):
            read_calibration(self.directory)
        self.assertIn("calibration.jsonl", opened)
        self.assertNotIn("validation.jsonl", opened)

    def test_changed_calibration_file_is_rejected(self):
        self.bases[3]["samples"][0]["id"] = "text-0"
        write_jsonl(self.directory / "calibration.jsonl", self.bases)
        with self.assertRaises(ValueError):
            read_calibration(self.directory)


if __name__ == "__main__":
    unittest.main()
