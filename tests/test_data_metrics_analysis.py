import unittest

import numpy as np
from scipy import sparse

from diversity.analysis import cliffs_delta, direction_proportions, paired_change, spearman_trend
from diversity.data import clean, normalize
from diversity.metrics import cosine_gram, diversity_scores, vendi_from_spectrum
from diversity.settings import EIGENVALUE_ATOL, EMBEDDING_DIM, PAIR_ATOL
from diversity.vectors import qualifying_samples


class DataTests(unittest.TestCase):
    def test_cleaning_decisions_and_provenance(self):
        rows = [
            {"id": str(i), "raw_text": text, "text": normalize(text),
             "intent": intent, "domain": "domain"}
            for i, (text, intent) in enumerate([
                (" Hi\t THERE", "a"), ("hi there ", "a"), ("Same", "a"), ("same", "b"),
                (" ", "b"), (None, "b"), ("Unique", "b"),
            ])
        ]
        kept, audit, counts = clean(rows)
        self.assertEqual([row["id"] for row in kept], ["0", "6"])
        self.assertEqual([row["decision"] for row in audit], [
            "kept", "same_intent_duplicate", "cross_intent_duplicate", "cross_intent_duplicate",
            "blank_text", "missing_text", "kept",
        ])
        self.assertEqual(audit[1]["kept_id"], "0")
        self.assertEqual(audit[0]["raw_text"], " Hi\t THERE")
        self.assertEqual(counts["cross_intent_duplicate_groups"], 1)

    def test_common_vector_population(self):
        rows = [{"id": str(i)} for i in range(4)]
        embeddings = np.zeros((4, EMBEDDING_DIM), dtype=np.float64)
        embeddings[:, 0] = [2, 1, 0, np.nan]
        eligible, excluded = qualifying_samples(rows, sparse.csr_matrix([[1], [0], [1], [1]]),
                                                 embeddings)
        self.assertEqual(eligible, [rows[0]])
        self.assertEqual([row["reasons"] for row in excluded],
                         [["zero_tfidf"], ["zero_minilm"], ["nonfinite_minilm"]])
        self.assertEqual(np.linalg.norm(embeddings[0]), 1)


class MetricTests(unittest.TestCase):
    def test_orthogonal_and_identical_vectors(self):
        for data in (np.eye(3), sparse.eye(3, format="csr")):
            with self.subTest(data=type(data)):
                scores = diversity_scores(data)
                self.assertEqual(scores["pairwise"], 1)
                self.assertEqual(scores["nearest_neighbor"], 1)
                self.assertAlmostEqual(scores["vendi"], 3)
        scores = diversity_scores(np.ones((3, 1)))
        self.assertEqual(scores["pairwise"], 0)
        self.assertEqual(scores["nearest_neighbor"], 0)
        self.assertAlmostEqual(scores["vendi"], 1)

    def test_partial_duplicates_and_self_exclusion(self):
        scores = diversity_scores(np.array([[1, 0], [1, 0], [0, 1]]))
        self.assertAlmostEqual(scores["pairwise"], 2 / 3)
        self.assertAlmostEqual(scores["nearest_neighbor"], 1 / 3)
        self.assertAlmostEqual(scores["vendi"], 3 / 2 ** (2 / 3))
        scores = diversity_scores(np.array([[1], [-1]]))
        self.assertEqual(scores["pairwise"], 2)
        self.assertEqual(scores["nearest_neighbor"], 2)
        self.assertAlmostEqual(scores["vendi"], 1)

    def test_gram_requirements_and_float64(self):
        vectors = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
        gram = cosine_gram(vectors)
        self.assertEqual(gram.dtype, np.float64)
        np.testing.assert_array_equal(gram, gram.T)
        np.testing.assert_array_equal(np.diag(gram), np.ones(3))
        self.assertGreaterEqual(np.linalg.eigvalsh(gram / 3).min(), -EIGENVALUE_ATOL)
        for bad in (np.zeros((2, 1)), np.ones((2, 2)), np.array([[np.nan], [1.0]])):
            with self.assertRaises(ValueError):
                cosine_gram(bad)
        scores = diversity_scores(np.full((2, 1), np.nextafter(1.0, np.inf)))
        self.assertEqual(scores["pairwise"], 0)
        self.assertEqual(scores["nearest_neighbor"], 0)

    def test_eigenvalue_boundaries(self):
        for negative in (0, -EIGENVALUE_ATOL / 2, -EIGENVALUE_ATOL):
            self.assertAlmostEqual(vendi_from_spectrum(np.array([negative, 0.6, 0.6])), 2)
        with self.assertRaisesRegex(ValueError, "positive semidefinite"):
            vendi_from_spectrum(np.array([np.nextafter(-EIGENVALUE_ATOL, -np.inf), 1.0]))


class AnalysisTests(unittest.TestCase):
    def test_spearman_monotonic_inverse_ties_and_constant(self):
        self.assertAlmostEqual(spearman_trend([1, 2, 3], [1, 2, 3])[0], 1)
        self.assertAlmostEqual(spearman_trend([1, 2, 3], [3, 2, 1])[0], -1)
        self.assertAlmostEqual(spearman_trend([1, 2, 3], [1, 1, 2])[0], np.sqrt(3) / 2)
        rho, reason = spearman_trend([1, 2, 3], [2, 2, 2])
        self.assertTrue(np.isnan(rho))
        self.assertEqual(reason, "constant_mean_scores")

    def test_cliffs_delta_orientation_and_ties(self):
        self.assertEqual(cliffs_delta([1, 2], [2, 3]), 0.75)
        self.assertEqual(cliffs_delta([2, 3], [1, 2]), -0.75)
        self.assertEqual(cliffs_delta([2], [2]), 0)
        with self.assertRaises(ValueError):
            cliffs_delta([], [2])

    def test_paired_tolerance_and_proportions(self):
        just_outside = np.nextafter(PAIR_ATOL, np.inf)
        self.assertEqual(paired_change(0, PAIR_ATOL), (-PAIR_ATOL, "tied"))
        self.assertEqual(paired_change(0, just_outside)[1], "increased")
        self.assertEqual(paired_change(0, -just_outside)[1], "decreased")
        self.assertEqual(paired_change(100, 100 + 0.9e-6)[1], "tied")
        self.assertEqual(paired_change(100, 100 + 1.1e-6)[1], "increased")
        self.assertEqual(paired_change(2.5, 1.5), (1, "decreased"))
        self.assertEqual(direction_proportions(["decreased", "decreased", "tied", "increased"]),
                         {"decreased": 0.5, "tied": 0.25, "increased": 0.25})
        with self.assertRaises(ValueError):
            paired_change(np.nan, 1)
