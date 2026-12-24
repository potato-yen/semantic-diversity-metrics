import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from diversity.followup import qwen_structure as qs
from diversity.metrics import diversity_scores


class QwenStructureTests(unittest.TestCase):
    def test_neighborhood_and_exclusion(self):
        vectors = np.array([[1., 0], [1., 0], [0., 1], [-1., 0]])
        result = qs.neighborhood(vectors, np.array(list("aabc")), np.array(list("xxxy")))
        self.assertEqual(result["same_intent"], .5)
        self.assertEqual(result["nearest_neighbor"], diversity_scores(vectors)["nearest_neighbor"])
        self.assertEqual(result["nearest_other_intent"], 1)
        self.assertEqual(result["same_domain_other_intent"], .75)
        with self.assertRaises(ValueError):
            qs.neighborhood(vectors, np.array(list("aaaa")), np.array(list("xxxx")))

    def test_exact_search_across_blocks_and_ties(self):
        rng = np.random.default_rng(10)
        values = rng.integers(0, 4, (270, 3)).astype(float)
        labels = rng.integers(0, 5, len(values))
        distance = cdist(values, values, "sqeuclidean")
        np.fill_diagonal(distance, np.inf)
        selected = np.argsort(distance, axis=1, kind="stable")[:, :15]
        expected = np.count_nonzero(labels[:, None] == labels[selected])
        self.assertEqual(qs.hits_at_15(values, labels), expected)

    def test_fp32_reordered_to_corpus(self):
        rows = [{"id": "a", "text": "two words"}, {"id": "b", "text": "one"}]
        with patch.object(qs.course, "load_fp32", return_value=(np.eye(2), {})) as load:
            vectors, _ = qs.load_vectors("qwen06b", "fp32", rows)
        load.assert_called_once_with("qwen06b", ["b", "a"])
        np.testing.assert_array_equal(vectors, np.eye(2)[::-1])

    def test_mps_rejects_mismatched_settings_or_shape(self):
        key = "qwen06b"
        manifest = {"settings": qs.mps_settings(key), "sha256": "test", "batch_size": 8}
        with patch.object(qs, "load_model_vectors", return_value=(np.zeros((2, 1024)), manifest)):
            with self.assertRaises(ValueError):
                qs.load_vectors(key, "mps", [{}])
            manifest["settings"]["revision"] = "unknown"
            with self.assertRaises(ValueError):
                qs.load_vectors(key, "mps", [{}, {}])

    def test_train_only_pca_and_whitening(self):
        rng = np.random.default_rng(100)
        train, test = rng.normal(size=(25, 5)), rng.normal(size=(18, 5)) + 100
        with patch.object(qs, "DIMS", (2, 4)):
            original, p2, w2, p4, w4 = list(qs.projections(train, test))
        np.testing.assert_array_equal(original[1], test)
        np.testing.assert_allclose(p2[1], p4[1][:, :2])
        np.testing.assert_allclose(w2[1], w4[1][:, :2])
        _, singular, vt = np.linalg.svd(train - train.mean(axis=0), full_matrices=False)
        expected = (test - train.mean(axis=0)) @ vt[:4].T
        np.testing.assert_allclose(abs(p4[1]), abs(expected))
        np.testing.assert_allclose(abs(w4[1]), abs(expected) * np.sqrt(24) / singular[:4])

    def test_d95_uses_first_grid_crossing_and_reports_unreached(self):
        meta = {name: {"test": 16} for name in ("mixed", *qs.HOLDOUTS)}
        scores = []
        for name in meta:
            for method, dim, hits in (("original", 20, 100), ("pca", 2, 95), ("pca", 8, 90),
                                      ("whitened", 2, 90), ("whitened", 8, 94)):
                scores.append(dict(split=name, method=method, dimensions=dim, hits=hits,
                                   p15=hits / 240, retained=hits / 100))
        with patch.object(qs, "DIMS", (2, 8)):
            table = qs.retention(scores, meta, 20)
            self.assertEqual([r["d95"] for r in table], [2, "unreached"] * 5)
            with self.assertRaises(ValueError):
                qs.retention(scores[:-1], meta, 20)
            scores[-1]["retained"] = 1
            with self.assertRaises(ValueError):
                qs.retention(scores, meta, 20)

    def test_invalid_b_scores_are_rejected_even_if_summaries_match(self):
        row = dict(sample_size=300, level=1, subset_id="B-1-1", repeat=1,
                   same_intent=.8, nearest_neighbor=.3, nearest_other_intent=.4,
                   same_domain_other_intent=1)
        ledger = [dict(row, experiment="B")]
        for field, value in (("same_intent", np.nan), ("same_intent", 1.1),
                             ("same_domain_other_intent", .9), ("nearest_neighbor", -.01),
                             ("nearest_other_intent", .2), ("nearest_other_intent", np.inf)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                qs.summarize_b([{**row, field: value}], ledger)

    def test_split_record_pins_order_and_counts(self):
        rows = [{"id": x} for x in "abc"]
        record = qs.split_record(rows, [0], [1, 2])
        swapped = qs.split_record(rows, [0], [2, 1])
        digest = qs.split_digest({"mixed": record})
        self.assertNotEqual(digest, qs.split_digest({"mixed": swapped}))
        self.assertNotEqual(digest, qs.split_digest({"mixed": dict(record, test=1)}))

    def test_published_mps_tables_and_metadata(self):
        for key in qs.MODELS_USED:
            directory = qs.course.OUTPUT.parent / "qwen-structure" / f"mps-{key}"
            with self.subTest(key=key):
                run = qs.read_json(directory / "run.json")
                self.assertEqual((run["flow"], run["key"]), ("mps", key))
                qs.verify(directory)
