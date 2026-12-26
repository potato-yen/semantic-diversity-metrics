"""Input contracts of the distance-matrix formulas (audit item AUD-005). Synthetic data only."""

import unittest

import numpy as np

from diversity.followup import q2, simulation


def unit_vectors(n=6, dimension=4, seed=0):
    X = np.random.default_rng(seed).normal(size=(n, dimension))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def cosine_distances(X):
    D = 1 - X @ X.T
    np.fill_diagonal(D, 0)
    return (D + D.T) / 2


class DistanceMatrixTests(unittest.TestCase):
    """simulation.params and simulation.drop accept any general distance matrix."""

    def setUp(self):
        self.D = cosine_distances(unit_vectors())
        self.e = np.array([-1, 1, 0, 1, -1, 0])

    def test_valid_inputs_keep_their_values(self):
        dw, sw = simulation.params(self.D, 3)
        within = [self.D[i:i + 3, i:i + 3].sum() / 6 for i in (0, 3)]
        self.assertAlmostEqual(dw, np.mean(within), places=14)
        polluted = np.repeat(np.arange(6), self.e + 1)
        expected = (self.D.sum() / 30) - self.D[np.ix_(polluted, polluted)].sum() / 30
        self.assertAlmostEqual(simulation.drop(self.D, self.e), expected, places=14)
        # Whole numbers stored as floats, as score_pairs builds them, are accepted.
        self.assertEqual(simulation.drop(self.D, self.e.astype(float)), simulation.drop(self.D, self.e))
        self.assertGreater(sw, 0)

    def test_general_distances_above_two_are_accepted(self):
        points = np.arange(6.0)[:, None] * 3
        euclidean = np.abs(points - points.T)
        self.assertGreater(euclidean.max(), 2)
        simulation.params(euclidean, 3)
        simulation.drop(euclidean, self.e)

    def test_malformed_matrices_are_rejected(self):
        cosine = 1 - self.D  # Similarity with a unit diagonal, passed by mistake.
        asymmetric = self.D.copy()
        asymmetric[0, 1] += 0.1
        negative = self.D.copy()
        negative[0, 1] = negative[1, 0] = -0.1
        nonfinite = self.D.copy()
        nonfinite[0, 1] = nonfinite[1, 0] = np.nan
        infinite = self.D.copy()
        infinite[2, 3] = infinite[3, 2] = np.inf
        for name, D in (("cosine similarity", cosine), ("asymmetric", asymmetric),
                        ("negative", negative), ("NaN", nonfinite), ("Inf", infinite),
                        ("not square", self.D[:, :5]), ("one dimension", self.D[0]),
                        ("three dimensions", self.D[None]), ("one text", np.zeros((1, 1)))):
            with self.subTest(name), self.assertRaises(ValueError):
                simulation.params(D, 3)
            with self.subTest(name), self.assertRaises(ValueError):
                simulation.drop(D, self.e[:len(D)] if D.ndim == 2 else self.e)

    def test_symmetry_tolerance_boundary(self):
        for gap, accepted in ((0.5e-10, True), (2e-10, False)):
            D = self.D.copy()
            D[0, 1] += gap
            with self.subTest(gap=gap):
                if accepted:
                    simulation.params(D, 3)
                else:
                    with self.assertRaises(ValueError):
                        simulation.params(D, 3)

    def test_range_tolerance_boundary(self):
        for gap, accepted in ((0.5e-10, True), (2e-10, False)):
            D = self.D.copy()
            D[0, 1] = D[1, 0] = -gap
            D2 = q2.squared_distances(unit_vectors())
            D2[0, 1] = D2[1, 0] = 1 + gap
            with self.subTest(gap=gap):
                if accepted:
                    simulation.params(D, 3)
                    q2.score(D2)
                else:
                    with self.assertRaises(ValueError):
                        simulation.params(D, 3)
                    with self.assertRaises(ValueError):
                        q2.score(D2)

    def test_impossible_changes_are_rejected(self):
        for name, e in (("fractional", [-3.5, 3.5, 0, 0, 0, 0]), ("below -1", [-2, 1, 1, 0, 0, 0]),
                        ("nonzero sum", [-1, 1, 1, 0, 0, 0]), ("too short", [-1, 1, 0, 0, 0]),
                        ("two rows", [self.e, self.e]), ("NaN", [np.nan, 0, 0, 0, 0, 0])):
            with self.subTest(name), self.assertRaises(ValueError):
                simulation.drop(self.D, np.array(e, dtype=float))


class SquaredDistanceTests(unittest.TestCase):
    """q2 needs D2 = 1 - cosine^2 of unit vectors, a narrower contract than params."""

    def setUp(self):
        self.X = unit_vectors(6)
        self.D2 = q2.squared_distances(self.X)
        self.changes = np.array([[-1, 1, 0, 1, -1, 0]])

    def test_valid_inputs_pass_every_check(self):
        repeated = q2.squared_distances(self.X[[0, 0, 1, 2, 3, 4]])  # Rank-deficient K^2.
        for D2 in (self.D2, repeated):
            q2.check_squared_kernel(D2)
            q2.drops(D2, self.changes)

    def test_entries_outside_zero_one_are_rejected(self):
        """The planted matrix of the audit: an imaginary cosine and a cosine above 1."""
        bad = self.D2.copy()
        bad[0, 1] = bad[1, 0] = 2.5
        bad[2, 3] = bad[3, 2] = -0.8
        self.assertLess(np.linalg.eigvalsh(1 - bad)[0], -0.1)
        for name, D2 in (("above 1 and below 0", bad), ("general distances", 2 * self.D2)):
            for function in (q2.score, q2.check_squared_kernel, lambda D: q2.drops(D, self.changes)):
                with self.subTest(name), self.assertRaises(ValueError):
                    function(D2)

    def test_positive_semidefiniteness_is_a_separate_check(self):
        """Entries in [0, 1] do not make K^2 positive semidefinite."""
        D2 = np.array([[0.0, 0, 0], [0, 0, 1], [0, 1, 0]])
        self.assertLess(np.linalg.eigvalsh(1 - D2)[0], 0)
        q2.score(D2)  # The cheap checks, run in the simulation loop, accept it.
        with self.assertRaises(ValueError):
            q2.check_squared_kernel(D2)


if __name__ == "__main__":
    unittest.main()
