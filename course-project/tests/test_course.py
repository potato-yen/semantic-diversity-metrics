"""Unit tests for the course project on small synthetic data."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from common import load_minilm, sample_std, validate_data  # noqa: E402
from experiments import label_agreement, tree_top_nodes, vote  # noqa: E402
from features import classification_features, fit_tfidf  # noqa: E402
from report import select_cases, summarize, top_error_pairs  # noqa: E402
from splits import make_split, split_a, split_b, validate_split  # noqa: E402

EXPECTED = {"rows": 900, "domains": 10, "intents": 150, "intents_per_domain": 15}


def corpus(per_intent=6):
    rows = []
    for d in range(10):
        for i in range(15):
            for r in range(per_intent):
                rows.append({"id": f"x:{d:02}{i:02}{r:02}", "text": f"word{d} term{i} row{r} d{d}i{i}r{r}",
                             "intent": f"d{d}_i{i:02}", "domain": f"dom{d}"})
    return pd.DataFrame(rows).sort_values("id").reset_index(drop=True)


class DataTests(unittest.TestCase):
    def test_valid_corpus_passes(self):
        self.assertEqual(validate_data(corpus(), None, EXPECTED)["rows"], 900)

    def test_integrity_problems_raise(self):
        cases = {
            "blank text": lambda f: f.assign(text=f["text"].where(f.index != 3, "  ")),
            "missing label": lambda f: f.assign(domain=f["domain"].where(f.index != 5, None)),
            "duplicate id": lambda f: f.assign(id=f["id"].where(f.index != 1, f.loc[0, "id"])),
            "duplicate text": lambda f: f.assign(text=f["text"].where(f.index != 1, f.loc[0, "text"])),
            "two domains": lambda f: f.assign(domain=f["domain"].where(f.index != 0, "dom9")),
        }
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_data(change(corpus()), None, EXPECTED)
        with self.assertRaises(ValueError):
            validate_data(corpus().iloc[:-1], None, EXPECTED)

    def test_minilm_alignment_by_id(self):
        ids = ["a", "b", "c"]
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "row_ids.json").write_text(json.dumps(["c", "a", "b"]))
            vectors = np.array([[3.0, 0], [1, 0], [2, 0]])
            np.save(Path(tmp, "vectors.npy"), vectors)
            aligned, report = load_minilm(ids, directory=tmp)
            self.assertTrue(report["available"])
            np.testing.assert_array_equal(aligned[:, 0], [1, 2, 3])
            self.assertFalse(report["l2_normalized"])
            aligned, report = load_minilm(["a", "b", "z"], directory=tmp)
            self.assertIsNone(aligned)
            self.assertFalse(report["available"])
            vectors[0, 0] = np.nan
            np.save(Path(tmp, "vectors.npy"), vectors)
            self.assertIsNone(load_minilm(ids, directory=tmp)[0])

    def test_missing_cache_is_reported(self):
        aligned, report = load_minilm(["a"], directory="/nonexistent/minilm")
        self.assertIsNone(aligned)
        self.assertIn("reason", report)


class SplitTests(unittest.TestCase):
    def test_split_a_keeps_every_intent_and_floor_two_thirds(self):
        frame = corpus(7)
        part = make_split(frame, "A", 101)
        summary = validate_split(frame, part, "A")
        self.assertEqual(summary["train_rows"], 150 * 4)
        self.assertEqual(summary["train_intents"], 150)
        self.assertEqual(summary["test_intents"], 150)

    def test_split_b_has_disjoint_intents(self):
        frame = corpus()
        part = make_split(frame, "B", 101)
        train = set(frame.loc[part == "train", "intent"])
        test = set(frame.loc[part == "test", "intent"])
        self.assertEqual((len(train), len(test), len(train & test)), (100, 50, 0))
        for domain, group in frame.groupby("domain"):
            self.assertEqual(group.loc[part[group.index] == "train", "intent"].nunique(), 10)

    def test_splits_are_reproducible_and_seed_dependent(self):
        frame = corpus()
        for split in (split_a, split_b):
            self.assertTrue(split(frame, 101).equals(split(frame, 101)))
            self.assertFalse(split(frame, 101).equals(split(frame, 102)))

    def test_invalid_splits_raise(self):
        frame = corpus()
        part = split_b(frame, 101)
        with self.assertRaises(ValueError):
            validate_split(frame, part, "A")
        leaked = part.copy()
        leaked[frame.index[frame["intent"] == frame.loc[part == "test", "intent"].iloc[0]][0]] = "train"
        with self.assertRaises(ValueError):
            validate_split(frame, leaked, "B")
        one_domain = part.copy()
        one_domain[frame["domain"] == "dom0"] = "train"
        with self.assertRaises(ValueError):
            validate_split(frame, one_domain, "B")


class FeatureTests(unittest.TestCase):
    def test_transformers_fit_on_training_texts_only(self):
        train = (["apple banana", "apple cherry", "banana cherry", "apple banana cherry"]
                 + [f"tok{i} tok{i + 1}" for i in range(130)])
        test = ["zebra zebra apple", "zebra yak"]
        features, vectorizer, info = classification_features(train, test)
        self.assertNotIn("zebra", vectorizer.vocabulary_)
        reference, _ = fit_tfidf(train)
        np.testing.assert_array_equal(vectorizer.idf_, reference.idf_)
        self.assertEqual(info["fit_rows"]["tfidf"], len(train))
        self.assertEqual(info["zero_tfidf_test"], 1)
        _, test_svd = features["tfidf_svd"]
        norms = np.linalg.norm(test_svd, axis=1)
        np.testing.assert_allclose(norms, [1.0, 0.0], atol=1e-12)

    def test_min_df_two_drops_singletons(self):
        vectorizer, _ = fit_tfidf(["alpha beta", "alpha gamma", "a delta"])
        self.assertEqual(sorted(vectorizer.vocabulary_), ["alpha"])


class ExperimentTests(unittest.TestCase):
    def test_vote_breaks_ties_by_first_class(self):
        classes = np.array(["a", "b", "c"])
        labels = np.array([["b", "a", "c", "a", "b"], ["c", "c", "b", "b", "a"]])
        np.testing.assert_array_equal(vote(labels, classes), ["a", "b"])

    def test_label_agreement_reference_values(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        self.assertAlmostEqual(label_agreement(labels, labels)["ari"], 1.0)
        self.assertAlmostEqual(label_agreement(np.array([5, 5, 7, 7, 9, 9]), labels)["nmi"], 1.0)

    def test_tree_top_nodes_reports_split_nodes(self):
        x = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]] * 5)
        y = np.array(["a", "b", "c", "d"] * 5)
        tree = DecisionTreeClassifier(random_state=0).fit(x, y)
        nodes = tree_top_nodes(tree, np.array(["f0", "f1"]))
        self.assertEqual([n["depth"] for n in nodes], [0, 1, 1])
        self.assertEqual(nodes[0]["samples"], 20)
        self.assertEqual(nodes[0]["left_samples"] + nodes[0]["right_samples"], 20)
        self.assertIn("=5", nodes[1]["left_top_domains"])


class ReportTests(unittest.TestCase):
    def test_sample_std_uses_ddof_one(self):
        self.assertAlmostEqual(sample_std([1, 2, 3, 4, 5]), np.std([1, 2, 3, 4, 5], ddof=1))
        table = summarize(pd.DataFrame({"g": ["x"] * 3, "m": [1.0, 2, 3]}), ["g"], ["m"])
        self.assertAlmostEqual(table.loc[0, "m_std"], 1.0)

    def test_top_error_pairs_ranking_and_ties(self):
        table = pd.DataFrame([[9, 3, 3], [3, 9, 1], [0, 5, 9]], index=list("abc"), columns=list("abc"))
        pairs = top_error_pairs(table, n=3)
        self.assertEqual([(p["true"], p["predicted"]) for p in pairs], [("c", "b"), ("a", "b"), ("a", "c")])

    def test_select_cases_uses_distinct_texts_in_seed_id_order(self):
        errors = pd.DataFrame({"seed": [102, 101, 101, 103], "id": ["t1", "t2", "t1", "t3"],
                               "text": ["one", "two", "one", "three"],
                               "true_domain": ["a", "a", "a", "a"], "predicted": ["b"] * 4})
        cases, notes = select_cases(errors, [{"true": "a", "predicted": "b"},
                                             {"true": "b", "predicted": "a"}])
        self.assertEqual([(c["seed"], c["id"]) for c in cases], [(101, "t1"), (101, "t2")])
        self.assertEqual(notes, ["pair 2 has only 0 distinct sentences"])


if __name__ == "__main__":
    unittest.main()
