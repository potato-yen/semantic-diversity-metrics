from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from diversity.analysis import summarize
from diversity.extension import conditions, make_600_ledgers, read_csv
from diversity.extension_models import benchmark_rows, check_block, normalize_batch


class ExtensionTests(unittest.TestCase):
    def test_all_600_conditions_and_pollution(self):
        rows = [{"id": f"{d}-{i}-{s}", "text": f"unique-{d}-{i}-{s}",
                 "domain": str(d), "intent": f"{d}-{i}"}
                for d in range(10) for i in range(15) for s in range(60)]
        ledger = list(make_600_ledgers(rows))
        self.assertEqual(len(ledger), 390)
        self.assertEqual({row["seed"] for row in ledger}, set(range(3000, 3390)))
        self.assertEqual(set(Counter((r["experiment"], r["level"]) for r in ledger).values()), {30})
        self.assertEqual([conditions(600)["A"][i][2] for i in (10, 30, 50, 100, 150)],
                         [60, 20, 12, 6, 4])
        for row in ledger:
            self.assertEqual(row["sample_size"], 600)
            self.assertEqual(len(row["samples"]), 600)
            if row["experiment"] == "C":
                replacements = row["replacements"]
                self.assertEqual(len(replacements), row["level"] * 6)
                self.assertEqual(row["unique_texts"], 600 - row["level"] * 6)
                self.assertEqual(len({r["source_id"] for r in replacements}), len(replacements))

    def test_summary_keeps_sizes_and_duplicate_baseline_ids_separate(self):
        rows = []
        for n, clean, polluted in ((300, 2.0, 1.0), (600, 1.0, 2.0)):
            for experiment in ("A", "B", "C"):
                for level, score in ((0, clean), (10, polluted)):
                    rows.append({"sample_size": n, "experiment": experiment,
                                 "subset_id": f"{experiment}-{level}-1", "baseline_id": f"{experiment}-0-1",
                                 "representation": "bge", "metric": "pairwise",
                                 "level": level, "score": score})
        with TemporaryDirectory() as directory:
            destination = Path(directory)
            summarize(rows, destination)
            pairs = read_csv(destination / "paired_differences.csv")
            self.assertEqual({r["sample_size"]: (r["direction"], float(r["delta"])) for r in pairs},
                             {"300": ("decreased", 1.0), "600": ("increased", -1.0)})
            cliffs = read_csv(destination / "cliffs_delta.csv")
            self.assertEqual({r["sample_size"]: float(r["cliffs_delta"]) for r in cliffs},
                             {"300": -1.0, "600": 1.0})

    def test_benchmark_selection_and_bad_model_outputs(self):
        rows = [{"id": str(i), "text": "x " * i} for i in range(1, 602)]
        measured = benchmark_rows(rows)
        self.assertEqual(len({row["id"] for row in measured}), 500)
        self.assertEqual([measured[0]["id"], measured[-1]["id"]], ["1", "601"])
        output = normalize_batch(np.array([[3, 4]], dtype=np.float16), rows[:1], 2)
        check_block(output, 1, 2)
        np.testing.assert_array_equal(output, [[0.6, 0.8]])
        for invalid in ([[0, 0]], [[np.inf, 1]], [[0, np.nan]]):
            with self.assertRaisesRegex(ValueError, "sample IDs"):
                normalize_batch(np.asarray(invalid), rows[:1], 2)
