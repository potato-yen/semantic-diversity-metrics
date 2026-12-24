"""Independent synthetic contract tests for Step 2 scoring."""

import unittest

import numpy as np

from diversity.followup.step2 import replacements
from diversity.followup.step2_score import (
    absolute_errors,
    error_quantiles,
    first_sources,
    primary,
    rate_difference,
)


def linear_percentiles(values, fractions):
    ordered = np.sort(values, axis=-1)
    ranks = (ordered.shape[-1] - 1) * np.asarray(fractions)
    lower = np.floor(ranks).astype(int)
    upper = np.ceil(ranks).astype(int)
    return ordered[..., lower] + (ranks - lower) * (ordered[..., upper] - ordered[..., lower])


def sample_bases(b, seed):
    return np.random.default_rng(seed).integers(0, b, size=(10_000, 1, b))[:, 0, :]


class AbsoluteErrorsTests(unittest.TestCase):
    def test_sign_independent_errors_and_fixed_broadcast_in_percentage_points(self):
        predicted = np.array([
            [[12, 35, 65], [19, 31, 58], [17, 55, 60], [29, 53, 73], [35, 54, 75]],
            [[23, 33, 53], [30, 43, 57], [27, 49, 65], [28, 51, 70], [34, 61, 71]],
        ]) / 100
        fixed = np.array([
            [15, 35, 55], [20, 40, 60], [25, 45, 65], [30, 50, 70], [35, 55, 75],
        ]) / 100
        actual = np.array([
            [[10, 40, 55], [21, 31, 62], [20, 50, 60], [30, 55, 66], [38, 51, 80]],
            [[25, 33, 52], [20, 48, 54], [28, 45, 71], [29, 46, 70], [30, 61, 76]],
        ]) / 100
        expected_formula = [
            [[2, 5, 10], [2, 0, 4], [3, 5, 0], [1, 2, 7], [3, 3, 5]],
            [[2, 0, 1], [10, 5, 3], [1, 4, 6], [1, 5, 0], [4, 0, 5]],
        ]
        expected_fixed = [
            [[5, 5, 0], [1, 9, 2], [5, 5, 5], [0, 5, 4], [3, 4, 5]],
            [[10, 2, 3], [0, 8, 6], [3, 0, 6], [1, 4, 0], [5, 6, 1]],
        ]
        formula_errors, fixed_errors = absolute_errors(predicted, fixed, actual)
        np.testing.assert_allclose(formula_errors, expected_formula, rtol=0, atol=1e-12)
        np.testing.assert_allclose(fixed_errors, expected_fixed, rtol=0, atol=1e-12)

    def test_rejects_wrong_shapes_and_nonfinite_values(self):
        predicted = np.zeros((2, 5, 3))
        fixed = np.zeros((5, 3))
        actual = np.zeros((2, 5, 3))
        cases = {
            "predicted axes": (predicted.transpose(0, 2, 1), fixed, actual),
            "fixed axes": (predicted, fixed.T, actual),
            "fixed has base axis": (predicted, fixed[None], actual),
            "mismatched bases": (predicted, fixed, actual[:1]),
            "predicted NaN": (np.full_like(predicted, np.nan), fixed, actual),
            "fixed infinity": (predicted, np.full_like(fixed, np.inf), actual),
            "actual infinity": (predicted, fixed, np.full_like(actual, -np.inf)),
        }
        for case, args in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                absolute_errors(*args)


class PrimaryTests(unittest.TestCase):
    def test_hand_calculated_means_and_excluding_qwen_flips_conclusion(self):
        delta = np.array([
            [[1, 2, 3], [2, 4, 6], [-3, -2, -1], [-10, -8, -6], [-16, -12, -8]],
            [[1, 2, 3], [3, 6, 9], [-1, 0, 1], [-8, -6, -4], [-18, -12, -6]],
        ])
        fixed = np.broadcast_to(np.arange(20, 35).reshape(5, 3), delta.shape).copy()
        rows = primary(fixed + delta, fixed, 480000)
        self.assertEqual([row["excluded"] for row in rows],
                         ["none", "tfidf", "minilm", "bge", "qwen"])
        self.assertEqual([row["cells"] for row in rows], [15, 12, 12, 12, 9])
        np.testing.assert_allclose([row["mean"] for row in rows],
                                   [-13 / 5, -15 / 4, -18 / 4, -12 / 4, 2],
                                   rtol=0, atol=1e-12)
        self.assertEqual([row["formula_better"] for row in rows],
                         [True, True, True, True, False])
        self.assertGreater(rows[-1]["low"], 0)

    def test_all_rows_use_the_same_seeded_base_resample(self):
        b, seed = 11, 480017
        delta = np.random.default_rng(379).uniform(-15, 15, size=(b, 5, 3))
        fixed = 20 + np.arange(delta.size).reshape(delta.shape) % 11
        samples = sample_bases(b, seed)
        kept = [
            (0, 1, 2, 3, 4), (1, 2, 3, 4), (0, 2, 3, 4), (0, 1, 3, 4), (0, 1, 2),
        ]
        rows = primary(fixed + delta, fixed, seed)
        for row, reps in zip(rows, kept, strict=True):
            with self.subTest(excluded=row["excluded"]):
                self.assertEqual(set(row), {"excluded", "cells", "mean", "low", "high",
                                            "formula_better"})
                base_means = delta[:, reps, :].sum(axis=(1, 2)) / (3 * len(reps))
                means = base_means[samples].sum(axis=1) / b
                low, high = linear_percentiles(means, (0.025, 0.975))
                np.testing.assert_allclose([row["mean"], row["low"], row["high"]],
                                           [sum(base_means) / b, low, high],
                                           rtol=0, atol=1e-12)
                self.assertEqual(row["formula_better"], high < 0)

    def test_negative_mean_needs_upper_endpoint_strictly_below_zero(self):
        fixed = np.full((2, 5, 3), 10.0)
        for high in (0.0, 1.0):
            with self.subTest(high=high):
                delta = np.broadcast_to(np.array([-3.0, high])[:, None, None], fixed.shape)
                for row in primary(fixed + delta, fixed, 480000):
                    self.assertEqual(row["mean"], (-3 + high) / 2)
                    self.assertEqual((row["low"], row["high"]), (-3.0, high))
                    self.assertEqual(row["formula_better"], False)

    def test_rejects_wrong_shapes_and_nonfinite_values(self):
        errors = np.zeros((2, 5, 3))
        cases = ((errors, errors[:1]), (errors[:, :, :2], errors[:, :, :2]),
                 (np.full_like(errors, np.nan), errors),
                 (errors, np.full_like(errors, np.inf)))
        for index, (formula, fixed) in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                primary(formula, fixed, 480000)


class ErrorQuantilesTests(unittest.TestCase):
    def test_pools_rates_and_bootstraps_whole_bases(self):
        errors = np.array([
            [0, 2, 9], [12, 18, 27], [41, 43, 54], [57, 64, 75], [83, 90, 100],
        ], dtype=float)
        seed = 480021
        names = ("q25", "median", "q75", "p90")
        fractions = (0.25, 0.5, 0.75, 0.9)
        result = error_quantiles(errors, seed)
        self.assertEqual(set(result), {name + suffix for name in names
                                       for suffix in ("", "_low", "_high")})
        np.testing.assert_allclose([result[name] for name in names],
                                   [15, 43, 69.5, 87.2], rtol=0, atol=1e-12)

        pooled = errors[sample_bases(len(errors), seed)].reshape(10_000, -1)
        quantiles = linear_percentiles(pooled, fractions)
        intervals = linear_percentiles(quantiles.T, (0.025, 0.975))

        # Resampling individual cells changes the median interval for these data.
        cell_samples = np.random.default_rng(seed).integers(
            0, errors.size, size=(10_000, errors.size))
        cell_medians = linear_percentiles(errors.ravel()[cell_samples], (0.5,))[:, 0]
        self.assertFalse(np.allclose(linear_percentiles(cell_medians, (0.025, 0.975)),
                                     intervals[1]))
        for name, (low, high) in zip(names, intervals, strict=True):
            with self.subTest(quantile=name):
                np.testing.assert_allclose([result[name + "_low"], result[name + "_high"]],
                                           [low, high], rtol=0, atol=1e-12)

    def test_rejects_wrong_shapes_and_nonfinite_values(self):
        for errors in (np.zeros((2, 5, 3)), np.zeros((2, 2)), np.full((2, 3), np.nan)):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                error_quantiles(errors, 480000)


class RateDifferenceTests(unittest.TestCase):
    def test_percent_order_values_and_intervals_with_fixed_baseline(self):
        actual_points = np.array([
            [3, 31, 58], [13, 33, 61], [21, 20, 74], [7, 49, 69], [16, 42, 88],
        ])
        fixed_points = np.array([15, 40, 55])
        b, seed = len(actual_points), 480039
        rows = rate_difference(actual_points / 100, fixed_points / 100, seed)
        self.assertIsInstance(rows, list)
        self.assertEqual([row["percent"] for row in rows], [10, 30, 50, "all"])
        np.testing.assert_allclose(
            [[row["wos"], row["fixed"], row["difference"]] for row in rows],
            [[12, 15, -3], [35, 40, -5], [70, 55, 15], [39, 110 / 3, 7 / 3]],
            rtol=0, atol=1e-12,
        )

        draws = actual_points[sample_bases(b, seed)]
        for column, row in enumerate(rows):
            with self.subTest(percent=row["percent"]):
                self.assertEqual(set(row), {"percent", "wos", "fixed", "difference",
                                            "low", "high"})
                if column == 3:
                    differences = (draws.sum(axis=(1, 2)) / b - sum(fixed_points)) / 3
                else:
                    differences = draws[:, :, column].sum(axis=1) / b - fixed_points[column]
                np.testing.assert_allclose([row["low"], row["high"]],
                                           linear_percentiles(differences, (0.025, 0.975)),
                                           rtol=0, atol=1e-12)

    def test_rejects_wrong_shapes_and_nonfinite_values(self):
        actual, fixed = np.zeros((2, 3)), np.zeros(3)
        cases = ((actual.T, fixed), (actual, fixed[None]), (actual, fixed[:2]),
                 (np.full_like(actual, np.nan), fixed), (actual, np.full_like(fixed, np.inf)))
        for index, args in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                rate_difference(*args, 480000)


class FirstSourcesTests(unittest.TestCase):
    def test_exact_replay_counts_and_cyclic_sources(self):
        for b, m, seed in ((60, 6, 410000), (60, 18, 410001), (60, 30, 410002),
                           (17, 7, 415217)):
            with self.subTest(b=b, m=m, seed=seed):
                actual = first_sources(b, m, seed)
                sizes = {"uniform": m, "3": 3, "1": 1}
                self.assertEqual(set(actual), set(sizes))
                identity = np.arange(10 * b)
                expected = {kind: identity.copy() for kind in sizes}
                removed = np.zeros(10 * b, dtype=bool)
                rng = np.random.default_rng(seed)
                for group in range(10):
                    keys = rng.random(b)
                    order = sorted(range(b), key=keys.__getitem__)
                    for target in order[:m]:
                        removed[group * b + target] = True
                    for kind, count in sizes.items():
                        for slot, target in enumerate(order[:m]):
                            source = order[m + slot % count]
                            expected[kind][group * b + target] = group * b + source

                for kind, count in sizes.items():
                    with self.subTest(kind=kind):
                        positions = actual[kind]
                        self.assertIsInstance(positions, np.ndarray)
                        self.assertTrue(np.issubdtype(positions.dtype, np.integer))
                        np.testing.assert_array_equal(positions, expected[kind])
                        np.testing.assert_array_equal(positions != identity, removed)
                        counts = np.bincount(positions.astype(np.intp, copy=False),
                                             minlength=10 * b).reshape(10, b)
                        np.testing.assert_array_equal(counts == 0, removed.reshape(10, b))
                        np.testing.assert_array_equal((counts == 0).sum(axis=1), m)
                        np.testing.assert_array_equal((counts > 1).sum(axis=1), count)
                        np.testing.assert_array_equal(np.maximum(counts - 1, 0).sum(axis=1), m)
                        if kind == "uniform":
                            changes = replacements(b, m, seed, 3)[0]
                            np.testing.assert_array_equal(counts.ravel(), 1 + changes)

    def test_rejects_invalid_sizes_and_seed(self):
        for args in ((0, 6, 7), (60, -1, 7), (60, 31, 7), (60, 6, -1),
                     (60.5, 6, 7), (60, 6.5, 7), (60, 6, 7.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                first_sources(*args)


if __name__ == "__main__":
    unittest.main()
