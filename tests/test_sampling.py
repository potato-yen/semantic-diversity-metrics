from collections import Counter
import unittest

from diversity.sampling import formal_subsets, pilot_subsets, sampling_pool, validate_pair, validate_subset
from diversity.settings import FORMAL_SEED_START, PILOT_SEED_START


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [
            {"id": f"{d}-{i}-{s}", "text": f"sample {d}-{i}-{s}", "domain": str(d),
             "intent": f"{d}-{i}"}
            for d in range(10) for i in range(15) for s in range(30)
        ]
        cls.subsets = list(pilot_subsets(cls.rows))

    def test_population_and_condition_errors(self):
        with self.assertRaisesRegex(ValueError, "at least 30"):
            sampling_pool(self.rows[1:])
        with self.assertRaisesRegex(ValueError, "unique"):
            sampling_pool(self.rows + [self.rows[0]])
        meta, rows = self.subsets[0]
        with self.assertRaisesRegex(ValueError, "300 samples"):
            validate_subset(rows[1:], meta["condition"])
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate_subset([rows[0]] * 300, meta["condition"])

    def test_reproducible_distinct_seeds_and_integer_levels(self):
        self.assertEqual(self.subsets, list(pilot_subsets(self.rows)))
        seeds = {meta["seed"] for meta, _ in self.subsets}
        self.assertEqual(len(seeds), 39)
        self.assertEqual(min(seeds), PILOT_SEED_START)
        self.assertLess(max(seeds), FORMAL_SEED_START)
        conditions = Counter((meta["experiment"], meta["level"]) for meta, _ in self.subsets)
        self.assertEqual(len(conditions), 13)
        self.assertEqual(set(conditions.values()), {3})

    def test_formal_coverage_and_nonoverlapping_seeds(self):
        metadata = [meta for meta, _ in formal_subsets(self.rows)]
        conditions = Counter((meta["experiment"], meta["level"]) for meta in metadata)
        self.assertEqual(len(metadata), 390)
        self.assertEqual(len(conditions), 13)
        self.assertEqual(set(conditions.values()), {30})
        self.assertEqual({meta["seed"] for meta in metadata}, set(range(2000, 2390)))
        self.assertTrue({meta["seed"] for meta, _ in self.subsets}.isdisjoint(
            meta["seed"] for meta in metadata
        ))

    def test_distributions_duplicates_and_recorded_pairs(self):
        by_id = {meta["subset_id"]: rows for meta, rows in self.subsets}
        for meta, rows in self.subsets:
            with self.subTest(subset=meta["subset_id"]):
                domains, intents, per_intent = meta["condition"]
                self.assertEqual(len(rows), 300)
                self.assertEqual(len({row["domain"] for row in rows}), domains)
                self.assertEqual(len({row["intent"] for row in rows}), domains * intents)
                self.assertEqual(set(Counter(row["intent"] for row in rows).values()), {per_intent})
                unique = len({row["id"] for row in rows})
                if meta["experiment"] == "C":
                    base = by_id[meta["baseline_id"]]
                    self.assertEqual(unique, 300 - meta["level"] * 3)
                    self.assertEqual(len(meta["replacements"]), 300 - unique)
                    self.assertEqual(Counter(row["intent"] for row in rows),
                                     Counter(row["intent"] for row in base))
                    validate_pair(base, rows, meta["replacements"])
                else:
                    self.assertEqual(unique, 300)
                    self.assertIsNone(meta["baseline_id"])

    def test_pair_validation_rejects_invalid_provenance(self):
        by_id = {meta["subset_id"]: rows for meta, rows in self.subsets}
        meta, rows = next((meta, rows) for meta, rows in self.subsets if meta["subset_id"] == "C-10-1")
        base = by_id[meta["baseline_id"]]
        log = meta["replacements"]
        with self.assertRaisesRegex(ValueError, "does not reconstruct"):
            validate_pair(base, base, log)
        with self.assertRaisesRegex(ValueError, "repeated sources"):
            validate_pair(base, rows, log + [log[0]])
