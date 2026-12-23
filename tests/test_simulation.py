import math
import unittest
from itertools import combinations, permutations, product
from statistics import NormalDist

import numpy as np
import pandas as pd

from diversity.followup import simulation


def pairwise(distance, positions):
    return math.fsum(distance[i, j] for i, j in combinations(positions, 2)) / math.comb(
        len(positions), 2
    )


def reference_params(distance, b, include_self):
    n = len(distance)
    blocks = [range(start, start + b) for start in range(0, n, b)]
    within = np.mean([pairwise(distance, block) for block in blocks])
    a = [math.fsum(row) / (n if include_self else n - 1) for row in distance]
    # Sum of squared unordered differences equals b times the centered sum of squares.
    variances = [
        math.fsum((a[i] - a[j]) ** 2 for i, j in combinations(block, 2)) / (b * (b - 1))
        for block in blocks
    ]
    return within, math.sqrt(np.mean(variances))


class SimulationTests(unittest.TestCase):
    def setUp(self):
        angles = np.array([0., 0.2, 1., 1.3, 2., 2.7])
        rows = np.column_stack([np.cos(angles), np.sin(angles)])
        self.distance = 1 - rows @ rows.T
        np.fill_diagonal(self.distance, 0.)

    def test_e2_exhaustive_identity_expectation_and_linear_variance(self):
        distance = self.distance
        n, b, r = 6, 3, 1 / 3
        baseline = pairwise(distance, range(n))
        dw, sw_plus = reference_params(distance, b, include_self=True)
        a_plus = distance.sum(axis=1) / n
        drops, counts, linear = [], [], []
        for first, second in product(permutations(range(3), 2), permutations(range(3, 6), 2)):
            selected = list(range(n))
            for target, source in (first, second):
                selected[target] = source
            e = np.bincount(selected, minlength=n) - 1
            expected_drop = baseline - pairwise(distance, selected)
            actual_drop = simulation.drop(distance, e)
            self.assertAlmostEqual(actual_drop, expected_drop, places=12)
            drops.append(actual_drop)
            counts.append(e)
            linear.append(2 * (e @ a_plus) / (n - 1))
        self.assertEqual(len(drops), 36)
        self.assertAlmostEqual(np.mean(drops), 2 * r * dw / (n - 1), places=12)
        self.assertAlmostEqual(np.std(linear), 2 * math.sqrt(2 * r * n) * sw_plus / (n - 1),
                               places=12)
        counts = np.array(counts)
        np.testing.assert_allclose(counts.mean(axis=0), 0., atol=1e-12)
        np.testing.assert_allclose((counts ** 2).mean(axis=0), 2 * r, atol=1e-12)
        self.assertAlmostEqual(np.mean(counts[:, 0] * counts[:, 1]), -2 * r / (b - 1))
        self.assertAlmostEqual(np.mean(counts[:, 0] * counts[:, 3]), 0.)
        self.assertAlmostEqual(simulation.drop(distance, np.zeros(n)), 0.)

    def test_e3_e6_historical_and_formal_denominators(self):
        angles = np.linspace(0, 2.8, 100) ** 2
        calibration = 1 - np.cos(angles[:, None] - angles)
        dw, sw_minus = simulation.params(calibration, 10)
        ref_dw, ref_minus = reference_params(calibration, 10, include_self=False)
        _, ref_plus = reference_params(calibration, 10, include_self=True)
        self.assertAlmostEqual(dw, ref_dw, places=12)
        self.assertAlmostEqual(sw_minus, ref_minus, places=12)
        self.assertAlmostEqual(ref_plus, sw_minus * 99 / 100, places=12)
        for n, r in product((300, 600), (0.1, 0.3, 0.5)):
            with self.subTest(n=n, r=r):
                expected = NormalDist().cdf(-ref_dw * math.sqrt(r / (2 * n)) / ref_minus)
                self.assertAlmostEqual(simulation.predict(dw, sw_minus, n, r), expected,
                                       places=12)
        z = -ref_dw * math.sqrt(0.3 / (2 * 600))
        formal = simulation.predict(dw, sw_minus * 99 / 100, 600, 0.3)
        self.assertAlmostEqual(formal, NormalDist().cdf(z / ref_plus), places=12)
        self.assertNotAlmostEqual(formal,
                                  simulation.predict(dw, sw_minus * 599 / 600, 600, 0.3))
        self.assertAlmostEqual(simulation.predict(dw, sw_minus, 600, 0.), 0.5)
        with self.assertRaises(ValueError):
            simulation.predict(dw, 0., 600, 0.3)

    def test_e7_stratified_base_and_shared_simulation_columns(self):
        # Each row represents one base with two replacement draws.
        distances = (self.distance, self.distance[::-1, ::-1])
        changes = (np.array([1, 0, -1, 0, 1, -1]), np.array([-1, 1, 0, 1, 0, -1]))
        cells = []
        expected = []
        for distance in distances:
            baseline = pairwise(distance, range(6))
            tolerance = 1e-10 + 1e-8 * abs(baseline)
            cells.append([simulation.drop(distance, e) < -tolerance for e in changes])
            expected.append([
                baseline - pairwise(distance, np.repeat(np.arange(6), e + 1)) < -tolerance
                for e in changes
            ])
        np.testing.assert_array_equal(cells, expected)
        # Resample whole base rows within each synthetic stratum.
        rows = np.array([cells[0], cells[1], [True, False], [True, True]])
        draws = np.array(list(product((0, 1), (0, 1), (2, 3), (2, 3))))
        rates = rows[draws].mean(axis=(1, 2))
        np.testing.assert_allclose(np.percentile(rates, [2.5, 97.5]),
                                   [0.296875, 0.703125])
        # Fixed-base totals keep the shared draw index across all rows.
        np.testing.assert_array_equal(rows.sum(axis=0), [3, 1])

        # Feed the same exhaustive draws to the production stratified bootstrap.
        pairs = pd.DataFrame({
            "sample_size": np.repeat([300, 600], 4),
            "baseline_id": np.repeat([0, 1, 0, 1], 2),
            "pairwise": rows.ravel().astype(int),
            "vendi": (~rows).ravel().astype(int),
            "qinf": rows.ravel().astype(int),
        })
        indices = iter(part for draw in draws for part in (draw[:2], draw[2:] - 2))

        class Exhaustive:
            def integers(self, low, high, size):
                if (low, high, size) != (0, 2, 2):
                    raise AssertionError("Expected two whole bases per stratum")
                return next(indices)

        actual = simulation.bootstrap_rises(pairs, Exhaustive(), len(draws))
        np.testing.assert_allclose(actual["pairwise"], 100 * rates)
        np.testing.assert_allclose(actual["vendi"], 100 * (1 - rates))
        np.testing.assert_array_equal(actual["qinf"], actual["pairwise"])
