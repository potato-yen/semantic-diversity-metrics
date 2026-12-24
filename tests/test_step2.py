"""Independent synthetic contract tests for Step 2."""

import math
import unittest
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from diversity.followup.full import verify_model
from diversity.followup.step2 import draw_wos, replacements, reversals, wos_pool
from diversity.followup.step2_predict import calibrate, predict_representation
from diversity.followup.wos_encode import encode_corpus


class ReplacementsTests(unittest.TestCase):
    def test_seeded_replay_and_class_counts(self):
        b, draws = 60, 13
        for j, m in enumerate((6, 18, 30)):
            with self.subTest(m=m):
                seed = 410000 + j
                rng = np.random.default_rng(seed)
                expected = np.zeros((draws, 10 * b), dtype=np.int8)
                for draw in range(draws):
                    for group in range(10):
                        keys = rng.random(b)
                        order = sorted(range(b), key=keys.__getitem__)
                        for rank, position in enumerate(order[:2 * m]):
                            expected[draw, group * b + position] = -1 if rank < m else 1

                actual = replacements(b, m, seed, draws)
                self.assertEqual(actual.dtype, np.dtype(np.int8))
                self.assertEqual(actual.shape, (draws, 10 * b))
                np.testing.assert_array_equal(actual, expected)
                classes = actual.reshape(draws, 10, b)
                np.testing.assert_array_equal(classes.sum(axis=2), 0)
                for sign in (-1, 1):
                    np.testing.assert_array_equal((classes == sign).sum(axis=2), m)

    def test_invalid_inputs(self):
        for args in ((0, 1, 7, 2), (60, -1, 7, 2), (60, 31, 7, 2),
                     (60, 6, -1, 2), (60, 6, 7, -1), (60, 6, 7, 1.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                replacements(*args)


class ReversalsTests(unittest.TestCase):
    def test_explicit_polluted_multisets(self):
        # Each class starts with 24 copies of the first direction and 36 of the second.
        vectors = np.tile(np.repeat(np.eye(2), (24, 36), axis=0), (10, 1))
        changes = np.zeros((4, 10, 60), dtype=np.int8)
        for draw, (remove, copy) in enumerate(((24, 0), (0, 6), (0, 24), (30, 6))):
            changes[draw, :, remove:remove + 6] = -1
            changes[draw, :, copy:copy + 6] = 1
        changes = changes.reshape(4, 600)
        pairs = np.triu_indices(600, k=1)

        def mean_pairwise(rows):
            return np.mean(1 - np.einsum("ij,ij->i", rows[pairs[0]], rows[pairs[1]]))

        clean = mean_pairwise(vectors)
        tolerance = 1e-10 + 1e-8 * abs(clean)
        drops = []
        for change in changes:
            polluted = np.array([row for row, delta in zip(vectors, change, strict=True)
                                 for _ in range(1 + int(delta))])
            drops.append(clean - mean_pairwise(polluted))
        expected = (sum(drop < -tolerance for drop in drops),
                    sum(abs(drop) <= tolerance for drop in drops),
                    sum(drop > tolerance for drop in drops))
        self.assertEqual(expected, (2, 1, 1))
        counts = reversals(1 - vectors @ vectors.T, changes)
        self.assertEqual(counts, expected)
        self.assertEqual(sum(counts), len(changes))

    def test_tolerance_is_inclusive_and_a_rise_must_exceed_it(self):
        # For two rows, both the clean score and the drop to two copies equal their distance.
        edge = math.nextafter(1e-10 / (1 - 1e-8), 0.0)
        self.assertEqual(edge, 1e-10 + 1e-8 * edge)
        for distance, expected in ((edge, (0, 1, 0)),
                                   (edge * (1 + 1e-7), (0, 0, 1))):
            with self.subTest(distance=distance):
                distances = np.array([[0.0, distance], [distance, 0.0]])
                self.assertEqual(reversals(distances, np.array([[-1, 1]], dtype=np.int8)),
                                 expected)

        # Removing row 0 and copying row 1 replaces the three distances (a, a, c)
        # with (0, c, c). These rounded constants put the rise exactly at tolerance.
        a, c = 8.250000990000118e-10, 1.950000234000028e-9
        clean = math.fsum((a, a, c)) / 3
        self.assertEqual(2 * c / 3 - clean, 1e-10 + 1e-8 * clean)
        distances = np.array([[0, a, a], [a, 0, c], [a, c, 0]])
        change = np.array([[-1, 1, 0]], dtype=np.int8)
        for factor, expected in ((1 - 1e-7, (0, 1, 0)), (1.0, (0, 1, 0)),
                                 (1 + 1e-7, (1, 0, 0))):
            with self.subTest(factor=factor):
                self.assertEqual(reversals(distances * factor, change), expected)


class WosSamplingTests(unittest.TestCase):
    def test_pool_filters_rows_before_applying_quota_and_keeps_y_distinct(self):
        rows = []

        def add(y, yl1=1, yl2=10, tokens=37, first_row=None):
            row = len(rows)
            record = dict(row=row, y=y, yl1=yl1, yl2=yl2, tokens=tokens,
                          first_row=row if first_row is None else first_row)
            rows.append(record)
            return record

        motors, radios = [], []
        for i in range(70):
            if i < 69:
                add(91, yl1=6, yl2=2)
            radios.append(add(27))
            motors.append(add(26, tokens=256 if i == 69 else 37))
        add(26, first_row=motors[0]["row"])
        add(26, yl1=2)
        add(27, yl2=11)
        add(27, tokens=257)
        add(91, yl1=6, yl2=2, first_row=radios[0]["row"])

        # In this Y, the modal labels come from rows that fail the token limit.
        for _ in range(70):
            add(40, yl1=3, yl2=8)
        for _ in range(71):
            add(40, yl1=4, yl2=9, tokens=257)
        self.assertEqual(wos_pool(rows), {1: {26: motors, 27: radios}})

    def test_exact_draw_order_contiguous_classes_and_disjoint_splits(self):
        pool = {}
        for domain in range(6, -1, -1):
            pool[domain] = {}
            for offset in (2, 1, 0):
                y = 3 * domain + offset
                pool[domain][y] = [dict(row=100 * y + i, y=y, yl1=domain, yl2=offset,
                                        tokens=42, first_row=100 * y + i)
                                   for i in range(73)]

        seed = 400039
        rng = Random(seed)
        expected_validation, expected_calibration = [], []
        for domain in rng.sample(sorted(pool), 5):
            for y in rng.sample(sorted(pool[domain]), 2):
                rows = pool[domain][y]
                positions = rng.sample(range(len(rows)), 70)
                expected_validation.extend(rows[i] for i in positions[:60])
                expected_calibration.extend(rows[i] for i in positions[60:])

        validation, calibration = draw_wos(pool, seed)
        self.assertEqual(validation, expected_validation)
        self.assertEqual(calibration, expected_calibration)
        self.assertEqual(draw_wos(pool, seed), (validation, calibration))
        ids = {row["row"] for row in validation + calibration}
        self.assertEqual((len(validation), len(calibration), len(ids)), (600, 100, 700))
        classes = []
        for group in range(10):
            records = validation[60 * group:60 * (group + 1)]
            records += calibration[10 * group:10 * (group + 1)]
            labels = {(row["yl1"], row["y"]) for row in records}
            self.assertEqual(len(labels), 1)
            classes.append(labels.pop())
        self.assertEqual(len(set(classes)), 10)
        self.assertEqual(sorted(Counter(domain for domain, _ in classes).values()), [2] * 5)


def calibration_vectors(first_count=9):
    return np.tile(np.repeat(np.eye(2), (first_count, 10 - first_count), axis=0), (10, 1))


class PredictionTests(unittest.TestCase):
    def test_calibration_includes_self_and_predicts_600(self):
        # Per class, nine of 45 pairs are orthogonal. Global distance sums are 10 and 90.
        expected_dw = 9 / 45
        s_excluding_self = (90 - 10) / (99 * math.sqrt(10))
        expected_s = (99 / 100) * s_excluding_self
        percents = [10, 30, 50]
        expected = [math.erfc(expected_dw * math.sqrt((percent / 100) / (2 * 600))
                              / (expected_s * math.sqrt(2))) / 2 for percent in percents]
        dw, s_plus, probabilities = calibrate(calibration_vectors(), percents)
        self.assertIsInstance(probabilities, list)
        np.testing.assert_allclose([dw, s_plus, *probabilities],
                                   [expected_dw, expected_s, *expected], rtol=0, atol=1e-14)

    def test_calibration_rejects_undefined_and_incomplete_classes(self):
        cases = {"zero spread": np.tile([1.0, 0.0], (100, 1)),
                 "incomplete class": calibration_vectors()[:-1],
                 "nine complete classes": calibration_vectors()[:-10]}
        for case, vectors in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                calibrate(vectors, [10, 30, 50])

    def test_prediction_isolates_bases_and_preserves_output_contract(self):
        matrix = np.empty((205, 2))
        matrix[:] = [0, 1]
        index = {f"id-{i}": i for i in range(len(matrix))}
        positions = {2: np.arange(198, -1, -2), 7: np.arange(1, 200, 2)}
        matrix[positions[2]] = calibration_vectors()
        matrix[positions[7]] = calibration_vectors(first_count=8)
        bases = [dict(t=t, samples=[{"id": f"id-{i}"} for i in positions[t]]) for t in (7, 2)]
        percents = [10, 30, 50]

        def bits(records):
            numbers = [[record[key] for key in ("d_w", "s_plus", "predicted")]
                       for record in records]
            return np.array(numbers, dtype=np.float64).view(np.uint64)

        original = predict_representation(bases, index, matrix, percents)
        self.assertIsInstance(original, list)
        self.assertEqual([(row["t"], row["percent"]) for row in original],
                         [(t, percent) for t in (2, 7) for percent in percents])
        cross_pairs = {2: 9, 7: 16}
        for row in original:
            self.assertEqual(set(row), {"t", "percent", "d_w", "s_plus", "predicted"})
            self.assertAlmostEqual(row["d_w"], cross_pairs[row["t"]] / 45, places=14)
        for base in bases:
            t = base["t"]
            group = [row for row in original if row["t"] == t]
            isolated = np.full_like(matrix, np.nan)
            isolated[positions[t]] = matrix[positions[t]]
            actual = predict_representation([base], index, isolated, percents)
            self.assertEqual(actual, group)
            np.testing.assert_array_equal(bits(actual), bits(group))

        changed = matrix.copy()
        changed[positions[2][0]] = [0, 1]
        actual = predict_representation(bases, index, changed, percents)
        np.testing.assert_array_equal(bits(actual[3:]), bits(original[3:]))
        self.assertTrue(all(before["predicted"] != after["predicted"]
                            for before, after in zip(original[:3], actual[:3], strict=True)))


class EncodeCorpusTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.ids = [f"id-{i:02}" for i in range(69, -1, -1)]
        self.texts = [f"synthetic text {i:02}" for i in range(69, -1, -1)]
        self.positions = {text: i for i, text in enumerate(self.texts)}
        self.identity = {"settings": {"dimension": 3}, "revision": "test-v1"}
        self.seen = []
        self.fail_at = None

    def embed(self, texts):
        positions = [self.positions[text] for text in texts]
        self.assertTrue(1 <= len(positions) <= 8)
        self.assertEqual(len({position // 32 for position in positions}), 1)
        if positions[0] == self.fail_at:
            raise RuntimeError("synthetic interruption")
        self.seen.extend(positions)
        return np.array([[position + 1, -2, 3] for position in positions], dtype=np.float32)

    def encode(self):
        return encode_corpus(self.ids, self.texts, self.directory, self.identity, self.embed)

    def interrupt_after_one_block(self):
        self.fail_at = 32
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            self.encode()
        self.assertEqual(self.seen, list(range(32)))
        self.seen.clear()
        self.fail_at = None

    def test_resume_and_verify_float64_rows_in_input_order(self):
        self.interrupt_after_one_block()
        values = self.encode()
        self.assertEqual(self.seen, list(range(32, 70)))
        self.assertEqual(values.dtype, np.dtype(np.float64))
        self.assertEqual(values.shape, (70, 3))
        expected = [[component / math.sqrt(i * i + 13) for component in (i, -2, 3)]
                    for i in range(1, 71)]
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(verify_model(self.directory, self.ids, 3), values)

    def test_changed_identity_rejects_resume(self):
        self.interrupt_after_one_block()
        self.identity = {**self.identity, "revision": "test-v2"}
        with self.assertRaises(ValueError):
            self.encode()
        self.assertEqual(self.seen, [])

    def test_corrupted_recorded_block_rejects_resume(self):
        self.interrupt_after_one_block()
        # Locate the completed NumPy block without depending on a cache filename.
        blocks = [path for path in self.directory.rglob("*.npy")
                  if np.load(path, allow_pickle=False).shape == (32, 3)]
        self.assertTrue(blocks, "Expected a saved NumPy block with 32 recorded rows")
        for block in blocks:
            values = np.load(block, allow_pickle=False)
            values[0] *= -1  # Change the bytes while preserving shape, dtype and norms.
            np.save(block, values, allow_pickle=False)
        with self.assertRaises(ValueError):
            self.encode()
        self.assertEqual(self.seen, [])


if __name__ == "__main__":
    unittest.main()
