"""Independent synthetic contract tests for Step 3 scale and 3B."""

import math
import unittest

import numpy as np

from diversity.followup.step3_scale import (
    calibrate,
    change_batches,
    count_reversals,
    nested,
    overlap,
    split,
    without_domain,
)


def normal_cdf(z):
    return math.erfc(-z / math.sqrt(2)) / 2


def replay_change_batches(classes, b, m, seed, draws, batch):
    rng = np.random.default_rng(seed)
    batches = []
    for _ in range(draws // batch):
        keys = rng.random((batch, classes, b))
        chunk = np.zeros((batch, classes * b), dtype=np.int8)
        for draw_index in range(batch):
            for group in range(classes):
                row_keys = keys[draw_index, group]
                order = sorted(range(b), key=row_keys.__getitem__)
                offset = group * b
                for removed in order[:m]:
                    chunk[draw_index, offset + removed] = -1
                for copied in order[m:2 * m]:
                    chunk[draw_index, offset + copied] = 1
        batches.append(chunk)
    return batches


def brute_force_vector_reversals(vectors, classes, m, seed, draws, batch):
    n = len(vectors)
    b = n // classes
    pair_rows, pair_cols = np.triu_indices(n, k=1)
    clean_dist = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
    clean = float(clean_dist[pair_rows, pair_cols].mean())
    tol = 1e-10 + 1e-8 * abs(clean)

    rng = np.random.default_rng(seed)
    rises = ties = falls = 0
    for _ in range(draws // batch):
        for draw in rng.random((batch, classes, b)):
            positions = list(range(n))
            for group, keys in enumerate(draw):
                order = sorted(range(b), key=keys.__getitem__)
                offset = group * b
                for removed, copied in zip(order[:m], order[m:2 * m], strict=True):
                    positions[offset + removed] = offset + copied
            dirty = vectors[positions]
            dirty_dist = 1.0 - np.clip(dirty @ dirty.T, -1.0, 1.0)
            polluted = float(dirty_dist[pair_rows, pair_cols].mean())
            drop = clean - polluted
            if abs(drop) <= tol:
                ties += 1
            elif drop < -tol:
                rises += 1
            else:
                falls += 1
    return rises, ties, falls


def replay_distance_change(distances, classes, m, seed):
    n = len(distances)
    b = n // classes
    pair_rows, pair_cols = np.triu_indices(n, k=1)
    clean = float(distances[pair_rows, pair_cols].mean())
    draw = np.random.default_rng(seed).random((1, classes, b))[0]
    positions = list(range(n))
    for group, keys in enumerate(draw):
        order = sorted(range(b), key=keys.__getitem__)
        offset = group * b
        for removed, copied in zip(order[:m], order[m:2 * m], strict=True):
            positions[offset + removed] = offset + copied
    pos = np.asarray(positions)
    polluted = float(distances[pos[pair_rows], pos[pair_cols]].mean())
    return clean, polluted - clean


class SplitTests(unittest.TestCase):
    def test_splits_each_class_preserving_order_and_sizes(self):
        cases = (
            ((4, 1, 3), 7, 5),
            ((9, 2, 7, 0, 5), 70, 60),
            ((6, 1), 100, 60),
        )
        for group_ids, per_class, validation in cases:
            with self.subTest(groups=len(group_ids), per_class=per_class):
                rows = [
                    f"g{group}-r{per_class - 1 - pos}"
                    for group in group_ids
                    for pos in range(per_class)
                ]
                val, cal = split(rows, per_class, validation)
                self.assertEqual(len(val), len(group_ids))
                self.assertEqual(len(cal), len(group_ids))
                expected_val = [
                    rows[i * per_class:i * per_class + validation]
                    for i in range(len(group_ids))
                ]
                expected_cal = [
                    rows[i * per_class + validation:(i + 1) * per_class]
                    for i in range(len(group_ids))
                ]
                self.assertEqual([list(block) for block in val], expected_val)
                self.assertEqual([list(block) for block in cal], expected_cal)
                self.assertTrue(all(len(block) == validation for block in val))
                self.assertTrue(all(len(block) == per_class - validation for block in cal))

    def test_rejects_unequal_nondivisible_and_invalid_sizes(self):
        cases = {
            "unequal trailing class": ([f"r{i}" for i in range(13)], 5, 3),
            "shorter than one class": ([f"r{i}" for i in range(3)], 5, 3),
            "one extra row": ([f"r{i}" for i in range(11)], 5, 3),
            "zero per_class": (["a", "b"], 0, 1),
            "negative per_class": (["a", "b"], -2, 1),
            "negative validation": ([f"r{i}" for i in range(10)], 5, -1),
            "validation exceeds per_class": ([f"r{i}" for i in range(10)], 5, 6),
        }
        for case, (rows, per_class, validation) in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                split(rows, per_class, validation)


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.domains = (4, 1, 3, 0, 2)
        self.total = 15
        self.classes = [
            f"d{domain}-c{(pos * 7 + 3) % self.total}"
            for domain in self.domains
            for pos in range(self.total)
        ]

    def test_takes_first_k_classes_per_domain_in_original_order(self):
        for k in (1, 2, 4, 8, 15):
            with self.subTest(k=k):
                expected = [
                    self.classes[d * self.total + i]
                    for d in range(len(self.domains))
                    for i in range(k)
                ]
                result = list(nested(self.classes, len(self.domains), self.total, k))
                self.assertEqual(result, expected)

        # k = total returns all classes unchanged.
        self.assertEqual(
            list(nested(self.classes, len(self.domains), self.total, self.total)),
            self.classes,
        )

    def test_nested_property_across_scales(self):
        scales = (2, 4, 8, 15)
        selected = {
            k: list(nested(self.classes, 5, 15, k))
            for k in scales
        }
        for small, large in zip(scales, scales[1:], strict=False):
            with self.subTest(small=small, large=large):
                for d in range(5):
                    small_slice = selected[small][d * small:(d + 1) * small]
                    large_slice = selected[large][d * large:(d + 1) * large]
                    self.assertEqual(large_slice[:small], small_slice)
                re_nested = list(nested(selected[large], 5, large, small))
                self.assertEqual(re_nested, selected[small])

    def test_rejects_invalid_k_and_wrong_length(self):
        cases = {
            "k zero": (self.classes, 5, 15, 0),
            "k negative": (self.classes, 5, 15, -1),
            "k exceeds total": (self.classes, 5, 15, 16),
            "too few classes": (self.classes[:-1], 5, 15, 2),
            "too many classes": (self.classes + ["extra"], 5, 15, 2),
            "empty classes": ([], 5, 15, 2),
            "zero domains": ([], 0, 15, 2),
            "zero total": ([], 5, 0, 1),
        }
        for case, args in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                nested(*args)


class ChangeBatchesTests(unittest.TestCase):
    def test_exact_replay_dtype_shape_and_batch_independence(self):
        configs = (
            (4, 6, 2, 610000, 12, (1, 2, 3, 4, 6, 12)),
            (15, 6, 3, 610005, 12, (1, 3, 6, 12)),
            (20, 10, 1, 630001, 8, (1, 2, 4, 8)),
        )
        for classes, b, m, seed, draws, batch_sizes in configs:
            expected_all = np.vstack(
                replay_change_batches(classes, b, m, seed, draws, batch=draws)
            )
            for batch in batch_sizes:
                with self.subTest(classes=classes, b=b, m=m, batch=batch):
                    expected_batches = replay_change_batches(
                        classes, b, m, seed, draws, batch
                    )
                    actual_batches = list(
                        change_batches(classes, b, m, seed, draws, batch)
                    )
                    self.assertEqual(len(actual_batches), draws // batch)
                    for actual, expected in zip(actual_batches, expected_batches, strict=True):
                        self.assertIsInstance(actual, np.ndarray)
                        self.assertEqual(actual.dtype, np.int8)
                        self.assertEqual(actual.shape, (batch, classes * b))
                        np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(np.vstack(actual_batches), expected_all)

    def test_rejects_nondividing_batch_and_invalid_parameters(self):
        cases = {
            "nondividing batch": (4, 6, 2, 610000, 12, 5),
            "batch exceeds draws": (4, 6, 2, 610000, 12, 24),
            "zero batch": (4, 6, 2, 610000, 12, 0),
            "negative batch": (4, 6, 2, 610000, 12, -2),
            "zero draws": (4, 6, 2, 610000, 0, 2),
            "negative draws": (4, 6, 2, 610000, -4, 2),
            "negative m": (4, 6, -1, 610000, 12, 4),
            "overlapping m even b": (4, 6, 4, 610000, 12, 4),
            "overlapping m odd b": (4, 5, 3, 610000, 12, 4),
            "zero classes": (0, 6, 2, 610000, 12, 4),
            "zero b": (4, 0, 1, 610000, 12, 4),
        }
        for case, args in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                list(change_batches(*args))


class CountReversalsTests(unittest.TestCase):
    def _skewed_vectors(self, n, seed):
        rng = np.random.default_rng(seed)
        angles = np.where(
            rng.random(n) < 0.78,
            rng.normal(0.0, 0.15, n),
            rng.normal(2.2, 0.35, n),
        )
        return np.column_stack((np.cos(angles), np.sin(angles)))

    def test_matches_bruteforce_vector_multiset_with_rises_and_falls(self):
        cases = (
            (4, 6, 2, 610000, 36, (1, 3, 9, 36)),
            (15, 4, 1, 630002, 24, (1, 4, 12, 24)),
        )
        for classes, b, m, seed, draws, batch_sizes in cases:
            vectors = self._skewed_vectors(classes * b, seed=400 + classes)
            distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
            np.fill_diagonal(distances, 0.0)
            expected = brute_force_vector_reversals(vectors, classes, m, seed, draws, batch=1)
            rises, ties, falls = expected
            self.assertEqual(rises + ties + falls, draws)
            self.assertGreater(rises, 0)
            self.assertGreater(falls, 0)
            for batch in batch_sizes:
                with self.subTest(classes=classes, batch=batch):
                    result = count_reversals(distances, classes, m, seed, draws, batch)
                    self.assertEqual(result, expected)
                    self.assertEqual(sum(result), draws)

    def test_tie_cases_and_tolerance_boundaries(self):
        classes, b, m, draws = 4, 6, 2, 12
        n = classes * b

        # Identical vectors everywhere -> zero distance, all ties.
        zeros = np.zeros((n, n))
        self.assertEqual(count_reversals(zeros, classes, m, 610000, draws, 4), (0, draws, 0))

        # Distinct classes with identical vectors within each class -> clean > 0, exact ties.
        angles = np.repeat(np.linspace(0.0, 2.0, classes), b)
        by_class = np.column_stack((np.cos(angles), np.sin(angles)))
        class_distances = 1.0 - np.clip(by_class @ by_class.T, -1.0, 1.0)
        np.fill_diagonal(class_distances, 0.0)
        self.assertEqual(
            count_reversals(class_distances, classes, m, 610000, draws, 4),
            (0, draws, 0),
        )

        # Find a seed that produces a positive gain on skewed vectors.
        vectors = self._skewed_vectors(n, seed=511)
        base_distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
        np.fill_diagonal(base_distances, 0.0)
        rise_seed = next(
            s for s in range(610000, 610200)
            if replay_distance_change(base_distances, classes, m, s)[1] > 1e-3
        )
        _, gain = replay_distance_change(base_distances, classes, m, rise_seed)

        # Absolute tolerance floor (1e-10) on rise side.
        tiny_rise = base_distances * (5e-11 / gain)
        clean, change = replay_distance_change(tiny_rise, classes, m, rise_seed)
        self.assertGreater(change, 1e-8 * abs(clean))
        self.assertLess(change, 1e-10)
        self.assertEqual(count_reversals(tiny_rise, classes, m, rise_seed, 1, 1), (0, 1, 0))

        # Absolute tolerance floor (1e-10) on fall side.
        equidistant = np.ones((n, n)) - np.eye(n)
        loss = classes * m / math.comb(n, 2)
        tiny_fall = equidistant * (5e-11 / loss)
        clean, change = replay_distance_change(tiny_fall, classes, m, rise_seed)
        self.assertGreater(-change, 1e-8 * abs(clean))
        self.assertLess(-change, 1e-10)
        self.assertEqual(count_reversals(tiny_fall, classes, m, rise_seed, 1, 1), (0, 1, 0))

        # Relative tolerance (1e-10 + 1e-8 * |clean|) on both rise and fall sides.
        boundary_cases = (
            (1e-9, (0, 1, 0)),
            (2e-8, (1, 0, 0)),
            (-1e-9, (0, 1, 0)),
            (-2e-8, (0, 0, 1)),
        )
        for target, expected in boundary_cases:
            with self.subTest(target=target):
                weight = (loss + target) / (loss + gain)
                mixed = weight * base_distances + (1.0 - weight) * equidistant
                clean, change = replay_distance_change(mixed, classes, m, rise_seed)
                tol = 1e-10 + 1e-8 * abs(clean)
                self.assertGreater(abs(change), 1e-10)
                if expected == (0, 1, 0):
                    self.assertLessEqual(abs(change), tol)
                elif expected == (1, 0, 0):
                    self.assertGreater(change, tol)
                else:
                    self.assertLess(change, -tol)
                self.assertEqual(count_reversals(mixed, classes, m, rise_seed, 1, 1), expected)

    def test_rejects_invalid_matrix_and_arguments(self):
        distances = np.ones((24, 24)) - np.eye(24)
        cases = {
            "not divisible by classes": (distances, 5, 1, 12, 4),
            "rectangular matrix": (distances[:, :23], 4, 1, 12, 4),
            "1d matrix": (np.zeros(24), 4, 1, 12, 4),
            "nan matrix": (np.full((24, 24), np.nan), 4, 1, 12, 4),
            "inf matrix": (np.full((24, 24), np.inf), 4, 1, 12, 4),
            "zero classes": (distances, 0, 1, 12, 4),
            "negative m": (distances, 4, -1, 12, 4),
            "overlapping m": (distances, 4, 4, 12, 4),
            "nondividing batch": (distances, 4, 1, 12, 5),
            "zero batch": (distances, 4, 1, 12, 0),
            "zero draws": (distances, 4, 1, 0, 4),
        }
        for case, (matrix, classes, m, draws, batch) in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                count_reversals(matrix, classes, m, 610000, draws, batch)


class CalibrateTests(unittest.TestCase):
    def test_hand_checked_1d_geometry_and_target_n(self):
        # 4 classes of 3 signed 1D unit vectors (N=12): 3 negatives, 9 positives.
        # Class 0: [-1, 1, 1], Class 1: [-1, -1, 1], Classes 2-3: [1, 1, 1].
        # d_w = (4/3 + 4/3 + 0 + 0) / 4 = 2/3.
        # a_i^+ = 18/12 = 3/2 for -1 and 6/12 = 1/2 for +1 (includes self: (N-1)/N = 11/12).
        # Within-class variances (ddof=1): 1/3, 1/3, 0, 0 -> s^+ = sqrt(1/6).
        vectors = np.array([
            [-1.0], [1.0], [1.0],
            [-1.0], [-1.0], [1.0],
            [1.0], [1.0], [1.0],
            [1.0], [1.0], [1.0],
        ])
        expected_dw = 2.0 / 3.0
        expected_s_plus = 1.0 / math.sqrt(6.0)
        percents = (50, 10, 30)

        previous_rates = None
        for n in (600, 1200, 2400, 4500):
            with self.subTest(n=n):
                dw, s_plus, rates = calibrate(vectors, 4, percents, n)
                expected_rates = [
                    normal_cdf(-expected_dw * math.sqrt(p / (200 * n)) / expected_s_plus)
                    for p in percents
                ]
                self.assertAlmostEqual(dw, expected_dw, places=14)
                self.assertAlmostEqual(s_plus, expected_s_plus, places=14)
                self.assertIsInstance(rates, list)
                np.testing.assert_allclose(rates, expected_rates, rtol=0, atol=1e-14)
                if previous_rates is not None:
                    self.assertTrue(all(curr > prev for curr, prev in zip(rates, previous_rates, strict=True)))
                previous_rates = rates

    def test_hand_checked_2d_orthogonal_geometry_with_15_classes(self):
        # 15 classes of 2 vectors (N=30): 3 classes have [e0, e1], 12 classes have [e0, e0].
        # d_w = (3 * 1 + 12 * 0) / 15 = 0.2.
        # a_i^+ = 3/30 = 0.1 for e0, 27/30 = 0.9 for e1.
        # Within-class variances (ddof=1): 0.32 for 3 classes, 0 for 12 -> s^+ = sqrt(0.064).
        e0, e1 = [1.0, 0.0], [0.0, 1.0]
        vectors = np.array(([e0, e1] * 3) + ([e0, e0] * 12), dtype=np.float64)
        expected_dw = 0.2
        expected_s_plus = math.sqrt(0.064)
        percents = (10, 30, 50)

        for n in (600, 1200, 4500):
            with self.subTest(n=n):
                dw, s_plus, rates = calibrate(vectors, 15, percents, n)
                expected_rates = [
                    normal_cdf(-expected_dw * math.sqrt(p / (200 * n)) / expected_s_plus)
                    for p in percents
                ]
                self.assertAlmostEqual(dw, expected_dw, places=14)
                self.assertAlmostEqual(s_plus, expected_s_plus, places=14)
                np.testing.assert_allclose(rates, expected_rates, rtol=0, atol=1e-14)

    def test_matches_independent_loop_for_20_classes(self):
        rng = np.random.default_rng(701)
        classes, b, n = 20, 4, 4500
        raw = rng.normal(size=(classes * b, 5))
        vectors = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        distances = 1.0 - np.clip(vectors @ vectors.T, -1.0, 1.0)
        np.fill_diagonal(distances, 0.0)

        total_rows = classes * b
        a_minus = distances.sum(axis=1) / (total_rows - 1)
        dw_classes = []
        var_minus_classes = []
        for g in range(classes):
            start, end = g * b, (g + 1) * b
            block = distances[start:end, start:end]
            dw_classes.append(block.sum() / (b * (b - 1)))
            group_a = a_minus[start:end]
            mean_a = group_a.mean()
            var_minus_classes.append(((group_a - mean_a) ** 2).sum() / (b - 1))

        expected_dw = sum(dw_classes) / classes
        expected_s_minus = math.sqrt(sum(var_minus_classes) / classes)
        expected_s_plus = (total_rows - 1) / total_rows * expected_s_minus
        percents = (10, 30, 50)
        expected_rates = [
            normal_cdf(-expected_dw * math.sqrt(p / (200 * n)) / expected_s_plus)
            for p in percents
        ]

        dw, s_plus, rates = calibrate(vectors, classes, percents, n)
        self.assertAlmostEqual(dw, expected_dw, places=14)
        self.assertAlmostEqual(s_plus, expected_s_plus, places=14)
        np.testing.assert_allclose(rates, expected_rates, rtol=0, atol=1e-14)

    def test_rejects_zero_spread_unequal_classes_and_invalid_inputs(self):
        valid = np.array([
            [-1.0], [1.0],
            [1.0], [1.0],
            [1.0], [1.0],
            [1.0], [1.0],
        ])
        # Zero spread with d_w == 0 (identical within each class).
        zero_within = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        # Zero spread with d_w > 0 (balanced signs so all row sums match).
        zero_spread_positive_dw = np.array([[-1.0], [1.0]] * 4)
        nan_vectors = valid.copy()
        nan_vectors[0, 0] = np.nan

        cases = {
            "zero spread zero dw": (zero_within, 2, (10, 30, 50), 600),
            "zero spread positive dw": (zero_spread_positive_dw, 4, (10, 30, 50), 600),
            "unequal classes": (valid[:-1], 4, (10, 30, 50), 600),
            "one row per class": (valid[:4], 4, (10, 30, 50), 600),
            "zero classes": (valid, 0, (10, 30, 50), 600),
            "zero target n": (valid, 4, (10, 30, 50), 0),
            "negative target n": (valid, 4, (10, 30, 50), -600),
            "nonfinite vectors": (nan_vectors, 4, (10, 30, 50), 600),
            "1d input": (valid[:, 0], 4, (10, 30, 50), 600),
        }
        for case, args in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                calibrate(*args)


class OverlapTests(unittest.TestCase):
    def test_explicit_pairs_mean_maximum_share_and_distinct(self):
        # Pairwise intersections: (0,1)=3, (0,2)=1, (0,3)=0, (1,2)=2, (1,3)=0, (2,3)=0.
        bases = [
            ["t0", "t1", "t2", "t3", "t4"],
            ["t2", "t3", "t4", "t5", "t6"],
            ["t4", "t5", "t7", "t8", "t9"],
            ["t10", "t11", "t12", "t13", "t14"],
        ]
        result = overlap(bases)
        self.assertEqual(set(result), {"mean", "maximum", "share", "distinct"})
        self.assertAlmostEqual(result["mean"], 6.0 / 6.0, places=14)
        self.assertEqual(result["maximum"], 3)
        self.assertAlmostEqual(result["share"], 1.0 / 5.0, places=14)
        self.assertEqual(result["distinct"], 15)

    def test_disjoint_identical_and_two_base_cases(self):
        disjoint = [
            ["a0", "a1", "a2", "a3"],
            ["b0", "b1", "b2", "b3"],
            ["c0", "c1", "c2", "c3"],
        ]
        res_disjoint = overlap(disjoint)
        self.assertAlmostEqual(res_disjoint["mean"], 0.0, places=14)
        self.assertEqual(res_disjoint["maximum"], 0)
        self.assertAlmostEqual(res_disjoint["share"], 0.0, places=14)
        self.assertEqual(res_disjoint["distinct"], 12)

        identical = [
            ["x0", "x1", "x2", "x3"],
            ["x3", "x1", "x0", "x2"],
            ["x2", "x0", "x3", "x1"],
        ]
        res_identical = overlap(identical)
        self.assertAlmostEqual(res_identical["mean"], 4.0, places=14)
        self.assertEqual(res_identical["maximum"], 4)
        self.assertAlmostEqual(res_identical["share"], 1.0, places=14)
        self.assertEqual(res_identical["distinct"], 4)

        two_bases = [
            ["u0", "u1", "u2", "u3"],
            ["u2", "u4", "u5", "u6"],
        ]
        res_two = overlap(two_bases)
        self.assertAlmostEqual(res_two["mean"], 1.0, places=14)
        self.assertEqual(res_two["maximum"], 1)
        self.assertAlmostEqual(res_two["share"], 0.25, places=14)
        self.assertEqual(res_two["distinct"], 7)

    def test_rejects_fewer_than_two_empty_or_unequal_length_bases(self):
        cases = {
            "no bases": [],
            "single base": [["a", "b", "c"]],
            "empty bases": [[], []],
            "unequal lengths two bases": [["a", "b"], ["a", "b", "c"]],
            "unequal lengths three bases": [["a", "b", "c"], ["a", "b", "d"], ["a", "b"]],
        }
        for case, bases in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                overlap(bases)


class WithoutDomainTests(unittest.TestCase):
    def test_excludes_every_matching_base_and_preserves_order(self):
        values = [3.5, -1.25, 7.0, 0.5, -4.0]
        domains = [
            {"banking", "travel"},
            {"work", "utility"},
            {"travel", "banking", "home"},
            {"small_talk", "auto"},
            {"banking", "meta"},
        ]
        self.assertEqual(list(without_domain(values, domains, "banking")), [-1.25, 0.5])
        self.assertEqual(list(without_domain(values, domains, "travel")), [-1.25, 0.5, -4.0])
        self.assertEqual(list(without_domain(values, domains, "absent")), values)

    def test_rejects_when_nothing_remains_or_lengths_mismatch(self):
        values = [1.0, 2.0, 3.0]
        all_have_travel = [{"travel", "a"}, {"travel", "b"}, {"travel", "c"}]
        cases = {
            "all excluded": (values, all_have_travel, "travel"),
            "empty inputs": ([], [], "travel"),
            "more values than domains": (values, all_have_travel[:2], "a"),
            "more domains than values": (values[:2], all_have_travel, "a"),
        }
        for case, args in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                without_domain(*args)


if __name__ == "__main__":
    unittest.main()
