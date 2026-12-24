"""Independent synthetic contract tests for Step 3."""

import math
import unittest

import numpy as np

from diversity.followup.step3 import (
    calibrate,
    comparison,
    count_rises,
    first_texts,
    leave_one_out,
    scale,
)


PAIR_ROWS, PAIR_COLUMNS = np.triu_indices(100, k=1)


def normal_cdf(z):
    return math.erfc(-z / math.sqrt(2)) / 2


def replay_pair_changes(distances, m, seed, draws, batch):
    clean = distances[PAIR_ROWS, PAIR_COLUMNS].mean()
    rng = np.random.default_rng(seed)
    changes = []
    for _ in range(draws // batch):
        for draw in rng.random((batch, 10, 10)):
            texts = list(range(100))
            for group, keys in enumerate(draw):
                order = sorted(range(10), key=keys.__getitem__)
                offset = 10 * group
                for removed, copied in zip(order[:m], order[m:2 * m], strict=True):
                    texts[offset + removed] = offset + copied
            positions = np.asarray(texts)
            polluted = distances[positions[PAIR_ROWS], positions[PAIR_COLUMNS]].mean()
            changes.append(polluted - clean)
    return clean, changes


def linear_percentile(ordered, fraction):
    rank = (len(ordered) - 1) * fraction
    lower, upper = math.floor(rank), math.ceil(rank)
    return ordered[lower] + (rank - lower) * (ordered[upper] - ordered[lower])


class CountRisesTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(317)
        angles = np.where(rng.random(100) < 0.78,
                          rng.normal(0, 0.15, 100), rng.normal(2, 0.4, 100))
        vectors = np.column_stack((np.cos(angles), np.sin(angles)))
        self.distances = 1 - np.clip(vectors @ vectors.T, -1, 1)
        np.fill_diagonal(self.distances, 0)

    def test_matches_direct_multiset_scores_across_batch_sizes(self):
        draws = 48
        for j, m in enumerate((1, 3, 5)):
            seed = 510000 + j
            clean, changes = replay_pair_changes(self.distances, m, seed, draws, batch=8)
            expected = sum(change > 1e-10 + 1e-8 * abs(clean) for change in changes)
            self.assertGreater(expected, 0)
            self.assertLess(expected, draws)
            for batch in (1, 3, 8, 16, draws):
                with self.subTest(m=m, batch=batch):
                    self.assertEqual(count_rises(self.distances, m, seed, draws, batch),
                                     expected)

    def test_positive_changes_must_exceed_absolute_and_relative_tolerance(self):
        m, seed = 3, 510001
        _, (gain,) = replay_pair_changes(self.distances, m, seed, draws=1, batch=1)
        self.assertGreater(gain, 0)
        tiny = self.distances * (5e-11 / gain)
        clean, (change,) = replay_pair_changes(tiny, m, seed, draws=1, batch=1)
        self.assertGreater(change, 1e-8 * clean)
        self.assertLess(change, 1e-10)
        self.assertEqual(count_rises(tiny, m, seed, 1, 1), 0)

        # In an equidistant set, only the 10*m duplicate pairs lose distance.
        equidistant = np.ones((100, 100)) - np.eye(100)
        loss = 10 * m / math.comb(100, 2)
        for target, expected in ((1e-9, 0), (2e-8, 1)):
            with self.subTest(target=target):
                weight = (loss + target) / (loss + gain)
                distances = weight * self.distances + (1 - weight) * equidistant
                clean, (change,) = replay_pair_changes(distances, m, seed, draws=1, batch=1)
                self.assertGreater(change, 1e-10)
                self.assertEqual(change > 1e-10 + 1e-8 * clean, bool(expected))
                self.assertEqual(count_rises(distances, m, seed, 1, 1), expected)

    def test_rejects_invalid_m_batch_and_distance_matrix(self):
        cases = {
            "negative m": (self.distances, -1, 4),
            "overlapping groups": (self.distances, 6, 4),
            "fractional m": (self.distances, 1.5, 4),
            "nondividing batch": (self.distances, 1, 5),
            "too few texts": (self.distances[:99, :99], 1, 4),
            "rectangular matrix": (self.distances[:, :99], 1, 4),
            "nonfinite matrix": (np.full((100, 100), np.nan), 1, 4),
        }
        for case, (distances, m, batch) in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                count_rises(distances, m, 510000, 24, batch)


class ScaleTests(unittest.TestCase):
    def test_closed_form_values_for_scalar_and_array_counts(self):
        # With 9 draws, k=2 and k=7 give q=1/4 and q=3/4.
        lower = normal_cdf(-0.6744897501960817 / 2)
        self.assertAlmostEqual(scale(2, 9, 100, 400), lower, places=14)
        self.assertAlmostEqual(scale(4, 8, 100, 600), 0.5, places=14)
        expected = [[lower, 1 - lower], [1 - lower, lower]]
        np.testing.assert_allclose(scale(np.array([[2, 7], [7, 2]]), 9, 100, 400),
                                   expected, rtol=0, atol=1e-14)

    def test_identity_monotonicity_finite_endpoints_and_shrinkage(self):
        draws = 20
        counts = np.arange(draws + 1)
        smoothed = (counts + 0.5) / (draws + 1)
        np.testing.assert_allclose(scale(counts, draws, 600, 600), smoothed,
                                   rtol=0, atol=1e-14)
        scaled = np.asarray(scale(counts, draws, 100, 600))
        self.assertTrue(np.all(np.isfinite(scaled)))
        self.assertGreater(scaled[0], 0)
        self.assertLess(scaled[-1], 1)
        self.assertTrue(np.all(np.diff(scaled) > 0))
        off_center = counts != draws // 2
        self.assertTrue(np.all(np.abs(scaled[off_center] - 0.5)
                               < np.abs(smoothed[off_center] - 0.5)))
        self.assertAlmostEqual(scaled[draws // 2], 0.5, places=14)


class LeaveOneOutTests(unittest.TestCase):
    def test_excludes_only_own_base_at_each_representation_and_rate(self):
        actual = np.array([
            [[(13 * base * base + (rep + 1) * (rate + 2) * (base + 3)) / 300
              for rate in range(3)] for rep in range(5)]
            for base in range(4)
        ])
        expected = np.empty_like(actual)
        for base, rep, rate in np.ndindex(actual.shape):
            values = [actual[other, rep, rate] for other in range(len(actual))
                      if other != base]
            expected[base, rep, rate] = sum(values) / len(values)
        result = leave_one_out(actual)
        self.assertEqual(result.shape, actual.shape)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)

    def test_rejects_one_base(self):
        with self.assertRaises(ValueError):
            leave_one_out(np.full((1, 5, 3), 0.25))


class ComparisonTests(unittest.TestCase):
    def test_first_minus_second_with_equal_cells_and_bases(self):
        delta = np.array([
            [[2, 3, 4], [3, 4, 5], [-4, -3, -2], [-15, -12, -9], [-10, -9, -8]],
            [[1, 3, 5], [4, 6, 8], [-3, -1, 1], [-12, -8, -4], [-17, -13, -9]],
        ])
        fixed = np.arange(20, 50).reshape(delta.shape)
        rows = comparison(fixed + delta, fixed, 580000)
        self.assertEqual([row["excluded"] for row in rows],
                         ["none", "tfidf", "minilm", "bge", "qwen"])
        self.assertEqual([row["cells"] for row in rows], [15, 12, 12, 12, 9])
        # The five representation means across the two bases are 3, 5, -2, -10, -11.
        np.testing.assert_allclose([row["mean"] for row in rows],
                                   [-3, -18 / 4, -20 / 4, -13 / 4, 2],
                                   rtol=0, atol=1e-12)
        self.assertEqual([row["verdict"] for row in rows], ["better"] * 4 + ["worse"])

    def test_same_seeded_base_resamples_and_linear_percentiles_for_all_rows(self):
        bases, seed = 11, 780000
        first = np.random.default_rng(873).uniform(2, 22, (bases, 5, 3))
        second = np.random.default_rng(963).uniform(2, 22, first.shape)
        indices = np.random.default_rng(seed).integers(0, bases, size=(10_000, bases))
        kept = ((0, 1, 2, 3, 4), (1, 2, 3, 4), (0, 2, 3, 4), (0, 1, 3, 4), (0, 1, 2))
        rows = comparison(first, second, seed)
        for row, reps in zip(rows, kept, strict=True):
            with self.subTest(excluded=row["excluded"]):
                self.assertEqual(set(row), {"excluded", "cells", "mean", "low", "high",
                                            "verdict", "equivalent"})
                base_means = np.array([
                    math.fsum(first[base, rep, rate] - second[base, rep, rate]
                              for rep in reps for rate in range(3)) / (3 * len(reps))
                    for base in range(bases)
                ])
                ordered = sorted(base_means[indices].mean(axis=1))
                low = linear_percentile(ordered, 0.025)
                high = linear_percentile(ordered, 0.975)
                np.testing.assert_allclose([row["mean"], row["low"], row["high"]],
                                           [base_means.mean(), low, high],
                                           rtol=0, atol=1e-12)

    def test_verdict_and_equivalence_use_strict_interval_boundaries(self):
        second = np.full((2, 5, 3), 2.0)
        cases = (
            (-0.25, 0.0, "unclear", True),
            (0.0, 0.25, "unclear", True),
            (-0.25, 0.25, "unclear", True),
            (-0.25, -0.125, "better", True),
            (0.125, 0.25, "worse", True),
            (-0.5, -0.125, "better", False),
            (0.125, 0.5, "worse", False),
        )
        for low, high, verdict, equivalent in cases:
            with self.subTest(low=low, high=high):
                delta = np.array([low, high])[:, None, None]
                for row in comparison(second + delta, second, 580000):
                    self.assertEqual((row["low"], row["high"]), (low, high))
                    self.assertEqual(row["verdict"], verdict)
                    self.assertEqual(row["equivalent"], equivalent)


class FirstTextsTests(unittest.TestCase):
    def setUp(self):
        # Classes are supplied as blocks of ten. Entries have no specified schema.
        self.samples = [f"group-{group}-text-{position}"
                        for group in (8, 3, 6, 2, 7, 1, 9, 5, 0, 4)
                        for position in (5, 1, 9, 8, 2, 4, 3, 6, 0, 7)]

    def test_takes_each_prefix_in_input_order_for_every_c(self):
        for c in range(2, 11):
            with self.subTest(c=c):
                expected = [self.samples[start + offset] for start in range(0, 100, 10)
                            for offset in range(c)]
                self.assertEqual(list(first_texts(self.samples, c)), expected)

    def test_rejects_invalid_c_and_wrong_manifest_length(self):
        cases = ((self.samples, 1), (self.samples, 11), (self.samples, 2.5),
                 (self.samples[:-1], 2), (self.samples + ["extra"], 2))
        for samples, c in cases:
            with self.subTest(length=len(samples), c=c), self.assertRaises(ValueError):
                first_texts(samples, c)


class CalibrateTests(unittest.TestCase):
    def test_signed_unit_vectors_with_two_calibration_sizes(self):
        # Four classes have one negative vector, two have two, and four have none.
        # Cross-sign pairs have distance 2. There are eight negative rows for either c.
        percents = (50, 10, 30)
        cases = ((2, 0.8, 8 / 19 * math.sqrt(4 / 20)),
                 (5, 0.56, 68 / 49 * math.sqrt(28 / 200)))
        for c, expected_dw, expected_s_minus in cases:
            with self.subTest(c=c):
                vectors = np.array([[-1.0] if position < negatives else [1.0]
                                    for negatives in (1, 1, 1, 1, 2, 2, 0, 0, 0, 0)
                                    for position in range(c)])
                # Unbiased class variances pool the cross-sign counts over 10*c*(c-1).
                n_calibration = 10 * c
                expected_s_plus = expected_s_minus * (n_calibration - 1) / n_calibration
                expected_rates = [normal_cdf(-expected_dw * math.sqrt(percent / 120_000)
                                             / expected_s_plus) for percent in percents]
                dw, s_plus, rates = calibrate(vectors, c, percents)
                self.assertAlmostEqual(dw, expected_dw, places=14)
                self.assertAlmostEqual(s_plus, expected_s_plus, places=14)
                self.assertIsInstance(rates, list)
                np.testing.assert_allclose(rates, expected_rates, rtol=0, atol=1e-14)

    def test_rejects_zero_dispersion_and_wrong_row_count(self):
        wrong_size = np.array([[1.0], [-1.0]] * 4 + [[1.0]] * 13)
        zero_dispersion = np.array([[1.0], [-1.0]] * 10)
        for vectors in (zero_dispersion, wrong_size):
            with self.subTest(rows=len(vectors)), self.assertRaises(ValueError):
                calibrate(vectors, 2, (10, 30, 50))


if __name__ == "__main__":
    unittest.main()
