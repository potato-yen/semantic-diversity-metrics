"""Independent synthetic contract tests for diversity.followup.step1."""

import math
import unittest
from collections import Counter

import numpy as np

from diversity.followup.step1 import agreement, compare, interval, variants


class VariantsTests(unittest.TestCase):
    def test_e5_shared_permutations_and_cyclic_sources(self):
        for b, m, seed in ((30, 3, 17), (30, 9, 18), (60, 30, 19)):
            with self.subTest(b=b, m=m, seed=seed):
                actual = variants(b, m, seed)
                self.assertEqual(set(actual), {"uniform", "3", "1"})
                expected = {name: list(range(10 * b)) for name in actual}
                rng = np.random.default_rng(seed)
                for class_index in range(10):
                    offset = class_index * b
                    positions = rng.permutation(b).tolist()
                    targets = positions[:m]
                    for name, source_count in (("uniform", m), ("3", 3), ("1", 1)):
                        sources = positions[m:m + source_count]
                        for index, target in enumerate(targets):
                            expected[name][offset + target] = offset + sources[
                                index % source_count
                            ]

                for name, indices in actual.items():
                    self.assertIsInstance(indices, np.ndarray)
                    self.assertTrue(np.issubdtype(indices.dtype, np.integer))
                    np.testing.assert_array_equal(indices, expected[name])

    def test_p2_structure_at_b30_m3(self):
        b, m = 30, 3
        result = variants(b, m, 421)
        identities = set(range(10 * b))
        uniform_removed = identities - set(result["uniform"])
        uniform_targets = np.flatnonzero(result["uniform"] != np.arange(10 * b))
        np.testing.assert_array_equal(result["uniform"], result["3"])

        for name, indices in result.items():
            with self.subTest(variant=name):
                self.assertEqual(len(indices), 10 * b)
                self.assertEqual(set(indices), identities - uniform_removed)
                self.assertEqual(len(set(indices)), 10 * (b - m))
                changed = np.flatnonzero(indices != np.arange(10 * b))
                np.testing.assert_array_equal(changed, uniform_targets)
                self.assertEqual(Counter(indices // b), Counter({i: b for i in range(10)}))
                self.assertEqual(Counter(changed // b), Counter({i: m for i in range(10)}))

                for class_index in range(10):
                    start = class_index * b
                    frequencies = Counter(indices[start:start + b])
                    self.assertTrue(all(start <= source < start + b for source in frequencies))
                    excess = sorted(count - 1 for count in frequencies.values() if count > 1)
                    self.assertEqual(excess, [3] if name == "1" else [1, 1, 1])


class CompareTests(unittest.TestCase):
    def test_sign_and_clean_relative_tolerance(self):
        edge = 1e-10
        outside = math.nextafter(edge, math.inf)
        cases = (
            (2.0, 3.0, "up"),
            (2.0, 1.0, "down"),
            (2.0, 2.0, "tie"),
            (0.0, edge, "tie"),
            (0.0, -edge, "tie"),
            (0.0, outside, "up"),
            (0.0, -outside, "down"),
            (-10.0, -10.0 + 5e-8, "tie"),
            (-10.0, -10.0 - 2e-7, "down"),
        )
        for clean, dirty, expected_direction in cases:
            with self.subTest(clean=clean, dirty=dirty):
                drop, direction = compare(clean, dirty)
                self.assertEqual(drop, clean - dirty)
                self.assertEqual(direction, expected_direction)


class AgreementTests(unittest.TestCase):
    def test_non_degenerate_agreement(self):
        cases = (
            ([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 1, 1, 0, 0], 5 / 8, 1 / 4),
            ([1, 1, 1, 0, 0], [1, 1, 1, 0, 0], 1, 1),
            ([1, 1, 0, 0], [0, 0, 1, 1], 0, -1),
            ([1, 1, 1], [0, 0, 0], 0, 0),
            ([1, 1, 1], [0, 0, 1], 1 / 3, 0),
            ([1, 1, 1, 0], [0, 0, 1, 0], 1 / 2, 1 / 5),
        )
        for x, y, expected_o, expected_kappa in cases:
            with self.subTest(x=x, y=y):
                observed, kappa = agreement(np.array(x, dtype=bool), np.array(y, dtype=bool))
                self.assertAlmostEqual(observed, expected_o)
                self.assertAlmostEqual(kappa, expected_kappa)

    def test_constant_matching_indicators_have_undefined_kappa(self):
        for increase in (False, True):
            with self.subTest(increase=increase):
                observed, kappa = agreement(
                    np.full(4, increase, dtype=bool), np.full(4, increase, dtype=bool)
                )
                self.assertEqual(observed, 1.0)
                self.assertTrue(np.isnan(kappa))


class IntervalTests(unittest.TestCase):
    def test_stratified_percentiles_from_seeded_draws(self):
        values = np.array([[-7.1, 0.53, 3.0, 24.2], [90.43, 101.28, 105.5, 137.77]])
        n_resamples = 10_000
        strata, bases = values.shape
        seed = 213
        draws = np.random.default_rng(seed).integers(0, bases, size=(n_resamples, strata, bases))
        means = sorted(
            math.fsum(values[stratum, base] for stratum, row in enumerate(draw) for base in row)
            / (strata * bases)
            for draw in draws
        )

        def interpolated_quantile(probability):
            index = probability * (n_resamples - 1)
            left = math.floor(index)
            weight = index - left
            return means[left] + weight * (means[left + 1] - means[left])

        low, high = interval(values, seed)
        np.testing.assert_allclose(
            (low, high),
            (interpolated_quantile(0.025), interpolated_quantile(0.975)),
            rtol=0,
            atol=1e-12,
        )

    def test_one_base_per_stratum_gives_point_interval(self):
        low, high = interval(np.array([[-5.0], [31.0], [4.0]]), 83)
        self.assertAlmostEqual(low, 10.0)
        self.assertAlmostEqual(high, 10.0)


if __name__ == "__main__":
    unittest.main()
