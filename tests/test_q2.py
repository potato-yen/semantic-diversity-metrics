"""Synthetic tests for the q=2 reversal formula. No real text or vector is read."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from diversity.followup import course, q2
from diversity.followup.step2 import replacements

METHODS, RATES = ("tfidf", "minilm", "bge", "qwen", "qwen4b"), (10, 30, 50)


def clustered(b, dimension=40, noise=1.0, seed=0):
    """Return 10 contiguous classes of b unit vectors, with cosines of both signs."""
    rng = np.random.default_rng(seed)
    X = np.repeat(rng.normal(size=(10, dimension)), b, axis=0)
    X += noise * rng.normal(size=X.shape) * rng.gamma(2, 0.5, (len(X), 1))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def spectral_q2(X):
    """The definition: the inverse sum of squared normalized eigenvalues of K/n."""
    values = np.clip(np.linalg.eigvalsh(X @ X.T / len(X)), 0, None)
    values /= values.sum()
    return 1 / (values @ values)


def polluted(X, change):
    return np.array([row for row, delta in zip(X, change, strict=True) for _ in range(1 + int(delta))])


class IdentityTests(unittest.TestCase):
    def test_known_answers(self):
        for X, expected in ((np.tile([[1.0, 0.0]], (6, 1)), 1), (np.eye(6), 6),
                            (np.repeat(np.eye(3), 4, axis=0), 3),
                            (np.array([[1.0, 0.0], [-1.0, 0.0]]), 1),  # Opposite vectors count as one.
                            (np.array([[1.0, 0.0], [math.cos(0.7), math.sin(0.7)]]),
                             2 / (1 + math.cos(0.7) ** 2))):
            self.assertAlmostEqual(q2.score(q2.squared_distances(X)), expected, places=12)
            self.assertAlmostEqual(spectral_q2(X), expected, places=12)

    def test_distance_form_equals_the_spectral_definition(self):
        for dimension, noise in ((4, 0.5), (40, 1.0), (300, 2.5)):
            X = clustered(12, dimension, noise)
            K = X @ X.T
            self.assertGreater((K < 0).sum(), 0)
            D2 = q2.squared_distances(X)
            np.testing.assert_array_equal(np.diag(D2), 0)
            np.testing.assert_allclose(D2 + K ** 2, 1, atol=1e-12)
            self.assertAlmostEqual(q2.score(D2) / spectral_q2(X), 1, places=10)

    def test_drops_match_direct_spectral_scores_of_the_multisets(self):
        X = clustered(12)
        changes = np.vstack([replacements(12, m, 800_100 + m, 15) for m in (1, 4, 6)])
        found = q2.drops(q2.squared_distances(X), changes)
        expected = [spectral_q2(X) - spectral_q2(polluted(X, change)) for change in changes]
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-9)
        self.assertTrue((found < 0).any() and (found > 0).any())

    def test_q2_and_mean_squared_distance_move_together(self):
        X = clustered(12)
        D2, changes = q2.squared_distances(X), replacements(12, 4, 800_200, 3000)
        means = np.array([2 * e @ D2.sum(axis=1) + e @ D2 @ e for e in changes.astype(float)])
        found = q2.drops(D2, changes)
        np.testing.assert_array_equal(found < 0, means > 0)
        self.assertTrue((np.diff(found[np.argsort(means)]) <= 1e-12).all())

    def test_expected_change_and_linear_spread(self):
        """All ordered pairs in one class of 4 give the exact moments used in the derivation."""
        b, rng = 4, np.random.default_rng(5)
        a = rng.normal(size=b)
        pairs = [(i, j) for i in range(b) for j in range(b) if i != j]
        E = np.zeros((len(pairs), b))
        for row, (removed, copied) in enumerate(pairs):
            E[row, removed], E[row, copied] = -1, 1
        r = 1 / b
        np.testing.assert_allclose(E.T @ E / len(E), 2 * r * (np.eye(b) * b - 1) / (b - 1), atol=1e-15)
        self.assertAlmostEqual((E @ a).var(), 2 * r * b * a.var(ddof=1), places=12)


class ReversalTests(unittest.TestCase):
    def test_counts_use_the_tolerance_of_the_q2_score(self):
        X = clustered(12)
        D2, changes = q2.squared_distances(X), replacements(12, 4, 800_300, 200)
        clean = spectral_q2(X)
        differences = np.array([clean - spectral_q2(polluted(X, change)) for change in changes])
        self.assertGreater(np.abs(differences).min(), 1e-6)
        self.assertEqual(q2.reversals(D2, changes),
                         (int((differences < 0).sum()), 0, int((differences > 0).sum())))

        limit = 1e-10 + 1e-8 * q2.score(D2)
        for values, expected in (([-limit, limit, 0.0], (0, 3, 0)),
                                 ([-1.001 * limit, 1.001 * limit, 0.0], (1, 1, 1))):
            with patch.object(q2, "drops", return_value=np.array(values)):
                self.assertEqual(q2.reversals(D2, changes[:3]), expected)

    def test_identical_vectors_always_tie(self):
        X = np.tile([[1.0, 0.0]], (120, 1))
        self.assertEqual(q2.reversals(q2.squared_distances(X), replacements(12, 4, 1, 7)), (0, 7, 0))

    def test_invalid_inputs(self):
        D2, changes = q2.squared_distances(clustered(12)), replacements(12, 4, 1, 3)
        tilted = D2.copy()
        tilted[0, 1] += 1e-3
        for matrix, change in ((D2[:, :-1], changes), (D2 + np.eye(120), changes), (tilted, changes),
                               (np.full((120, 120), np.nan), changes), (D2, changes[0]),
                               (D2, changes[:, :-1]), (D2, changes.astype(float)),
                               (D2, changes - 1), (D2, np.abs(changes))):
            with self.assertRaises(ValueError):
                q2.reversals(matrix, change)
        with self.assertRaises(ValueError):
            q2.squared_distances(2 * np.eye(3))


class CalibrationTests(unittest.TestCase):
    def test_matches_a_direct_calculation(self):
        X = clustered(10, seed=3)
        D2 = [[0.0 if i == j else 1 - float(X[i] @ X[j]) ** 2 for j in range(100)] for i in range(100)]
        within, spreads = [], []
        for c in range(10):
            rows = range(10 * c, 10 * c + 10)
            within.append(sum(D2[i][j] for i in rows for j in rows) / 90)
            means = [sum(D2[i]) / 100 for i in rows]  # The text itself is included.
            center = sum(means) / 10
            spreads.append(sum((value - center) ** 2 for value in means) / 9)
        dw, s_plus = sum(within) / 10, math.sqrt(sum(spreads) / 10)
        found = q2.calibrate(X, RATES)
        self.assertAlmostEqual(found[0], dw, places=12)
        self.assertAlmostEqual(found[1], s_plus, places=12)
        for percent, probability in zip(RATES, found[2], strict=True):
            z = dw * math.sqrt(percent / 100 / 1200) / s_plus
            self.assertAlmostEqual(probability, math.erfc(z / math.sqrt(2)) / 2, places=12)

    def test_invalid_inputs(self):
        X = clustered(10)
        for vectors, percents in ((X[:-1], RATES), (X, (0,)), (X, (51,)), (X, (10.0,)),
                                  (np.tile([[1.0, 0.0]], (100, 1)), RATES)):
            with self.assertRaises(ValueError):
                q2.calibrate(vectors, percents)

    def test_only_calibration_rows_are_read(self):
        matrix = clustered(70, seed=4)
        index = {f"text-{i}": i for i in range(700)}
        bases = [{"t": t, "samples": [{"id": f"text-{70 * c + i}"} for c in range(10)
                                      for i in range(60, 70)]} for t in (1, 0)]
        expected = q2.predict_representation(bases, index, matrix, RATES)
        self.assertEqual([(row["t"], row["percent"]) for row in expected],
                         [(t, percent) for t in (0, 1) for percent in RATES])
        hidden = matrix.copy()
        hidden[[i for i in range(700) if i % 70 < 60]] = np.nan
        self.assertEqual(q2.predict_representation(bases, index, hidden, RATES), expected)
        hidden[60:70] = matrix[:10]
        self.assertNotEqual(q2.predict_representation(bases, index, hidden, RATES), expected)

    def test_formula_is_close_to_simulation_at_600(self):
        X = clustered(60, dimension=300, noise=0.8, seed=6)
        D2 = q2.squared_distances(X)
        dw, s_plus = q2.spread(D2, 10)
        for percent, predicted in zip(RATES, q2.formula(dw, s_plus, RATES, 600), strict=True):
            rises = q2.reversals(D2, replacements(60, 60 * percent // 100, 800_400 + percent, 10_000))[0]
            self.assertLess(abs(rises / 10_000 - predicted), 0.02)


class PipelineTests(unittest.TestCase):
    """Run the simulations and tables on two synthetic bases."""

    def setUp(self):
        self.matrices = {name: (clustered(140, 60, 0.6 + 0.3 * i, seed=20 + i),
                                {f"text-{k}": k for k in range(1400)}) for i, name in enumerate(METHODS)}
        # Base t uses texts 70t to 70t + 69 of every class, the last 10 for calibration.
        self.validation, self.calibration = (
            [{"t": t, "samples": [{"id": f"text-{140 * c + 70 * t + i}"} for c in range(10) for i in part]}
             for t in range(2)] for part in (range(60), range(60, 70)))

    def test_simulations_share_changes_and_check_eigenvalues(self):
        simulations, replay, parameters, gap = q2.simulate(self.validation, self.matrices, 820_000, 50)
        self.assertEqual([row["seed"] for row in replay], list(range(820_000, 820_006)))
        self.assertEqual(len(simulations), 30)
        self.assertEqual(len(parameters), 10)
        self.assertLess(gap, 1e-9)
        matrix, _ = self.matrices["bge"]
        X = matrix[[140 * c + 70 + i for c in range(10) for i in range(60)]]
        changes = replacements(60, 18, 820_004, 50)
        rises = sum(spectral_q2(polluted(X, change)) > spectral_q2(X) for change in changes)
        (row,) = [row for row in simulations if (row["t"], row["representation"], row["percent"])
                  == (1, "bge", 30)]
        self.assertEqual((row["increased"], row["draws"]), (rises, 50))

    def test_wrong_q2_value_stops_the_run(self):
        X = clustered(12)
        with self.assertRaises(ValueError):
            q2.check_direct(X, q2.squared_distances(X) * 0.999)

    def test_calibration_simulation_does_not_depend_on_batches(self):
        first = q2.simulate_calibration(self.calibration, self.matrices, 400, 400)
        self.assertEqual(first, q2.simulate_calibration(self.calibration, self.matrices, 400, 50))
        self.assertEqual({row["seed"] for row in first}, set(range(830_000, 830_006)))

    def test_tables_match_a_direct_calculation(self):
        simulations, _, parameters, _ = q2.simulate(self.validation, self.matrices, 820_000, 200)
        predictions = [{"representation": name, **row} for name, (matrix, index) in self.matrices.items()
                       for row in q2.predict_representation(self.calibration, index, matrix, RATES)]
        scaled = q2.simulate_calibration(self.calibration, self.matrices, 400, 400)
        fixed = [{"reversal_rate": 0.02 * (i + 1)} for i in range(15)]
        tables = q2.result_tables(simulations, parameters, predictions, scaled, fixed)

        rates = {(row["t"], row["representation"], row["percent"]): row["increased"] / 200
                 for row in simulations}
        constant = {(name, percent): 0.02 * (3 * i + j + 1) for i, name in enumerate(METHODS)
                    for j, percent in enumerate(RATES)}
        known = {(row["t"], row["representation"]): row["d_w"] / row["s_plus"] for row in parameters}
        gaps = {(row["t"], row["representation"], row["percent"]): 100 * (
            abs(row["predicted"] - rates[row["t"], row["representation"], row["percent"]])
            - abs(constant[row["representation"], row["percent"]]
                  - rates[row["t"], row["representation"], row["percent"]])) for row in predictions}
        for row, dropped in zip(tables["primary"], ((), ("tfidf",), ("minilm",), ("bge",), METHODS[3:]),
                                strict=True):
            kept = np.array([[value for (t, name, _), value in gaps.items()
                              if t == base and name not in dropped] for base in range(2)])
            self.assertEqual(row["cells"], kept.shape[1])
            self.assertAlmostEqual(row["mean"], kept.mean(), places=10)
            draws = np.random.default_rng(880_000).integers(0, 2, size=(10_000, 1, 2))[:, 0]
            low, high = np.percentile(kept.mean(axis=1)[draws].mean(axis=1), (2.5, 97.5))
            self.assertAlmostEqual(row["low"], low, places=10)
            self.assertAlmostEqual(row["high"], high, places=10)
            self.assertEqual(row["formula_better"], high < 0)
        self.assertEqual(len(tables["errors"]), 30)
        for row in tables["errors"]:
            key = row["t"], row["representation"], row["percent"]
            z = known[key[:2]] * math.sqrt(row["percent"] / 100 / 1200)
            self.assertAlmostEqual(row["known"], math.erfc(z / math.sqrt(2)) / 2, places=12)
            self.assertEqual(row["actual"], rates[key])
            self.assertAlmostEqual(row["fifty_error"], 100 * abs(0.5 - rates[key]), places=10)
        (row,) = [row for row in tables["by_representation"]
                  if (row["representation"], row["predictor"]) == ("minilm", "fixed")]
        signed = [100 * (constant[name, percent] - rate) for (_, name, percent), rate in rates.items()
                  if name == "minilm"]
        self.assertAlmostEqual(row["mean_signed"], np.mean(signed), places=10)
        self.assertAlmostEqual(row["mean_error"], np.mean(np.abs(signed)), places=10)

    def test_stored_tables_survive_a_round_trip(self):
        simulations, _, _, _ = q2.simulate(self.validation, self.matrices, 810_000, 40)
        with TemporaryDirectory() as directory:
            course.write_csv(Path(directory) / "simulations.csv", simulations)
            rows = q2.read_rows(Path(directory) / "simulations.csv")
        self.assertEqual(rows, simulations)
        q2.check_cover(rows, count=2)
        q2.check_counts(rows, draws=40)
        with self.assertRaises(ValueError):
            q2.check_cover(rows[:-1], count=2)
        rows[0]["increased"] += 1
        with self.assertRaises(ValueError):
            q2.check_counts(rows, draws=40)


class GateTests(unittest.TestCase):
    def test_scoring_needs_confirmation_and_a_pushed_commit(self):
        with patch.object(q2, "start") as start, self.assertRaises(ValueError):
            q2.score_validation(False)
        start.assert_not_called()
        record = {"stage_commits": {q2.PREDICTIONS.as_posix(): "abc"}}
        with (patch.object(q2, "start", return_value=record), patch.object(q2, "published", return_value=[]),
              patch.object(q2, "wos_matrices") as load, self.assertRaisesRegex(ValueError, "Push")):
            q2.score_validation(True)
        load.assert_not_called()

    def test_missing_caches_stop_the_run(self):
        with TemporaryDirectory() as directory, self.assertRaises(FileNotFoundError):
            q2.require_caches(Path(directory))

    def test_seed_ranges_do_not_overlap(self):
        spans = [q2.seeds(stage)["replacement"] for stage in q2.FILES] + [[q2.INTERVAL_SEED] * 2]
        used = [seed for low, high in spans for seed in range(low, high + 1)]
        self.assertEqual(len(used), len(set(used)))
        self.assertTrue(all(800_000 <= seed < 900_000 for seed in used))


if __name__ == "__main__":
    unittest.main()
