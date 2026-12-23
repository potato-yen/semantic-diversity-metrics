import math
import unittest
from collections import Counter
from itertools import combinations

import numpy as np

from diversity.followup import explore


def reference_distances(rows):
    distances = [
        [1 - math.fsum(a * b for a, b in zip(left, right)) for right in rows]
        for left in rows
    ]
    pairs = [distances[i][j] for i, j in combinations(range(len(rows)), 2)]
    nearest = [min(d for j, d in enumerate(row) if i != j)
               for i, row in enumerate(distances)]
    return np.mean(pairs), np.mean(nearest)


class ExploreTests(unittest.TestCase):
    def test_e1_scores_on_raw_and_centered_rows(self):
        rows = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        mean = np.array([0.5, 0.5])
        expected_centered = np.array([[1., -1.], [1., -1.], [-1., 1.], [-1., 1.]])
        expected_centered /= math.sqrt(2)
        centered = explore.center(rows, mean)
        np.testing.assert_allclose(centered, expected_centered, atol=1e-10)
        np.testing.assert_array_equal(rows, [[1, 0], [1, 0], [0, 1], [0, 1]])
        for actual, expected, rank in ((rows, rows, 2), (centered, expected_centered, 1)):
            with self.subTest(rank=rank):
                pairwise, nearest = reference_distances(expected)
                scores = explore.scores(actual)
                self.assertEqual(set(scores), {"pairwise", "nearest_neighbor", "vendi", "q2", "qinf"})
                for name, value in dict(pairwise=pairwise, nearest_neighbor=nearest,
                                        vendi=rank, q2=rank, qinf=rank).items():
                    self.assertAlmostEqual(scores[name], value, places=10)

    def test_e1_unequal_spectrum_distinguishes_vendi_orders(self):
        scores = explore.scores(np.array([[1., 0.], [0., 1.], [1., 0.]]))
        self.assertAlmostEqual(scores["vendi"], 3 / 2 ** (2 / 3))
        self.assertAlmostEqual(scores["q2"], 9 / 5)
        self.assertAlmostEqual(scores["qinf"], 3 / 2)
        self.assertAlmostEqual(scores["nearest_neighbor"], 1 / 3)

    def test_center_uses_supplied_mean_and_rejects_zero_row(self):
        rows = np.eye(2)
        np.testing.assert_allclose(explore.center(rows, np.array([0., 0.5])),
                                   [[2 / math.sqrt(5), -1 / math.sqrt(5)], [0., 1.]])
        with self.assertRaises(ValueError):
            explore.center(rows, np.array([1., 0.]))

    def test_e4_common_direction_rayleigh_ratio(self):
        rows = np.array([[1., 0.], [0., 1.], [-1., 0.]])
        largest_eigenvalue = 1 / explore.scores(rows)["qinf"]
        mean_norm_squared = float(np.dot(rows.mean(axis=0), rows.mean(axis=0)))
        self.assertAlmostEqual(mean_norm_squared / largest_eigenvalue, 1 / 6)
        aligned = np.array([[1., 0.], [1., 0.]])
        self.assertAlmostEqual(explore.scores(aligned)["qinf"], 1.)

    def test_e4_direction_agreement_and_kappa(self):
        # A minority outlier becomes more balanced, equally balanced, or fully duplicated.
        clean = np.eye(2)[[0, 0, 0, 1]]
        polluted = [np.eye(2)[ids] for ids in ([0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0])]
        baseline = explore.scores(clean)
        measured = [explore.scores(rows) for rows in polluted]
        flags = []
        for name in ("pairwise", "qinf"):
            tol = 1e-10 + 1e-8 * abs(baseline[name])
            flags.append([entry[name] - baseline[name] > tol for entry in measured])
        self.assertEqual(flags, [[True, False, False], [True, False, False]])
        observed = np.mean(np.equal(*flags))
        a, b = map(np.mean, flags)
        chance = a * b + (1 - a) * (1 - b)
        self.assertAlmostEqual((observed - chance) / (1 - chance), 1.)
        # Strictly ordered relative changes give the same ranks for both scores.
        ranks = [np.argsort([entry[name] / baseline[name] - 1 for entry in measured])
                 for name in ("pairwise", "qinf")]
        np.testing.assert_array_equal(ranks, [[2, 1, 0], [2, 1, 0]])

    def test_e5_p2_replacement_controls_and_concentration(self):
        b, m = 14, 4
        perm = np.random.default_rng(8).permutation(b)
        labels = np.repeat(np.arange(10), b)
        expected_targets = set(perm[:m])
        expected_unique = {
            group * b + index for group in range(10)
            for index in range(b) if index not in expected_targets
        }
        concentration = []
        pairwise_scores = []
        for k, max_copies in ((m, 2), (3, 3), (1, 5)):
            with self.subTest(k=k):
                expected = list(range(b))
                for offset, target in enumerate(perm[:m]):
                    expected[target] = perm[m + offset % k]
                local = np.asarray(explore.copies(perm, m, k))
                np.testing.assert_array_equal(local, expected)
                selected = np.concatenate([local + group * b for group in range(10)])
                self.assertEqual(len(selected), len(labels))
                self.assertEqual(set(selected), expected_unique)
                self.assertEqual(Counter(labels[selected]), Counter(labels))
                changed = selected != np.arange(len(labels))
                self.assertEqual(Counter(labels[changed]), {group: m for group in range(10)})
                concentration.append(max(Counter(selected).values()))
                pairwise_scores.append(explore.scores(np.eye(len(labels))[selected])["pairwise"])
        self.assertEqual(concentration, [2, 3, 5])
        self.assertGreater(pairwise_scores[0], pairwise_scores[1])
        self.assertGreater(pairwise_scores[1], pairwise_scores[2])
