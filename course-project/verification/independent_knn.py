"""Independent recomputation of TF-IDF + kNN domain classification.

Written from the specification in course-project/docs/design.md without
importing any code from course-project/scripts/. Uses the saved splits,
refits TF-IDF on each training set, runs kNN, and compares the results with
the main pipeline outputs.

Run from the repository root:
    uv run --frozen python course-project/verification/independent_knn.py
"""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "course-project"
OUT = PROJECT / "outputs"
HERE = PROJECT / "verification"

SPLITS = ["A", "B"]
SEEDS = [101, 102, 103, 104, 105]
TOL = 1e-12
TIE_TOL = 1e-12


def load_data():
    rows = [json.loads(line) for line in open(ROOT / "data/processed/clean.jsonl", encoding="utf-8")]
    data = pd.DataFrame(rows)[["id", "text", "intent", "domain"]]
    assert len(data) == 22491, len(data)
    assert data["id"].is_unique
    return data.set_index("id")


def check_split(name, split, data):
    """Return a dict of independent split checks (True = passed)."""
    train = split[split["part"] == "train"]
    test = split[split["part"] == "test"]
    domains = set(data["domain"])
    checks = {
        "covers_all_rows_once": len(split) == len(data) and split["id"].is_unique
        and set(split["id"]) == set(data.index),
        "labels_match_clean_jsonl": bool(
            (data.loc[split["id"], "intent"].values == split["intent"].values).all()
            and (data.loc[split["id"], "domain"].values == split["domain"].values).all()
        ),
        "parts_only_train_test": set(split["part"]) == {"train", "test"},
        "no_id_overlap": len(set(train["id"]) & set(test["id"])) == 0,
        "no_text_overlap": len(set(data.loc[train["id"], "text"]) & set(data.loc[test["id"], "text"])) == 0,
        "all_domains_in_train": set(train["domain"]) == domains,
        "all_domains_in_test": set(test["domain"]) == domains,
    }
    tr_int, te_int = set(train["intent"]), set(test["intent"])
    if name == "A":
        checks["every_intent_in_train_and_test"] = tr_int == te_int == set(data["intent"])
    else:
        checks["intents_disjoint"] = len(tr_int & te_int) == 0
        checks["train_intents_100"] = len(tr_int) == 100
        checks["test_intents_50"] = len(te_int) == 50
        per_domain = train.drop_duplicates("intent").groupby("domain")["intent"].count()
        checks["train_intents_10_per_domain"] = bool((per_domain == 10).all() and len(per_domain) == 10)
    return {k: bool(v) for k, v in checks.items()}, len(train), len(test)


def run_one(split, data, labels):
    train_ids = split.loc[split["part"] == "train", "id"].tolist()
    test_ids = split.loc[split["part"] == "test", "id"].tolist()
    vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 1), lowercase=True, stop_words=None, norm="l2",
        token_pattern=r"(?u)\b\w\w+\b", min_df=2, dtype=np.float64,
    )
    x_train = vec.fit_transform(data.loc[train_ids, "text"].tolist())
    x_test = vec.transform(data.loc[test_ids, "text"].tolist())
    y_train = data.loc[train_ids, "domain"].to_numpy()
    y_test = data.loc[test_ids, "domain"].to_numpy()

    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="uniform", algorithm="brute")
    knn.fit(x_train, y_train)
    pred = knn.predict(x_test)

    # Tie diagnostics: 5th and 6th neighbour equidistant (neighbour set not unique),
    # and vote ties among the 5 neighbours.
    dist, idx = knn.kneighbors(x_test, n_neighbors=6)
    boundary_ties = int(np.sum(np.abs(dist[:, 4] - dist[:, 5]) <= TIE_TOL))
    vote_ties = 0
    majority = []
    for row in idx[:, :5]:
        names, counts = np.unique(y_train[row], return_counts=True)  # names sorted
        if (counts == counts.max()).sum() > 1:
            vote_ties += 1
        majority.append(names[np.argmax(counts)])
    vote_vs_predict = int(np.sum(np.array(majority) != pred))

    result = {
        "train_rows": len(train_ids),
        "test_rows": len(test_ids),
        "vocabulary": len(vec.vocabulary_),
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, labels=labels, average="macro", zero_division=0)),
        "recall": dict(zip(labels, map(float, recall_score(
            y_test, pred, labels=labels, average=None, zero_division=0)))),
        "boundary_distance_ties": boundary_ties,
        "vote_ties": vote_ties,
        "majority_vs_predict_mismatches": vote_vs_predict,
    }
    cm = confusion_matrix(y_test, pred, labels=labels)
    return result, pd.Series(pred, index=test_ids), cm


def main():
    data = load_data()
    labels = sorted(data["domain"].unique())
    assert len(labels) == 10

    main_runs = pd.read_csv(OUT / "results/classification_runs.csv")
    main_runs = main_runs[(main_runs.feature == "tfidf") & (main_runs.classifier == "knn")]
    main_recall = pd.read_csv(OUT / "results/classification_recall.csv")
    main_recall = main_recall[(main_recall.feature == "tfidf") & (main_recall.classifier == "knn")]
    main_summary = pd.read_csv(OUT / "tables/classification_summary.csv")
    main_summary = main_summary[(main_summary.feature == "tfidf") & (main_summary.classifier == "knn")]

    report = {"runs": [], "summary": {}, "split_checks": {}, "confusion": {}}
    all_pass = True

    for name in SPLITS:
        cm_sum = np.zeros((10, 10), dtype=np.int64)
        accs, f1s = [], []
        for seed in SEEDS:
            split = pd.read_csv(OUT / f"splits/{name}_seed{seed}.csv.gz")
            checks, n_tr, n_te = check_split(name, split, data)
            report["split_checks"][f"{name}_seed{seed}"] = checks
            all_pass &= all(checks.values())

            res, pred, cm = run_one(split, data, labels)
            cm_sum += cm
            accs.append(res["accuracy"])
            f1s.append(res["macro_f1"])

            m = main_runs[(main_runs.split == name) & (main_runs.seed == seed)]
            assert len(m) == 1
            m = m.iloc[0]
            mr = main_recall[(main_recall.split == name) & (main_recall.seed == seed)].set_index("domain")["recall"]
            recall_diff = max(abs(res["recall"][d] - float(mr[d])) for d in labels)

            mp = pd.read_csv(OUT / f"results/predictions/{name}_seed{seed}.csv.gz").set_index("id")
            same_ids = set(mp.index) == set(pred.index) and len(mp) == len(pred)
            pred_mismatch = int((mp.loc[pred.index, "tfidf_knn"].values != pred.values).sum()) if same_ids else None

            res.update({
                "split": name, "seed": seed,
                "main_accuracy": float(m.accuracy), "main_macro_f1": float(m.macro_f1),
                "abs_diff_accuracy": abs(res["accuracy"] - float(m.accuracy)),
                "abs_diff_macro_f1": abs(res["macro_f1"] - float(m.macro_f1)),
                "max_abs_diff_recall": recall_diff,
                "rows_match_main": bool(n_tr == m.train_rows and n_te == m.test_rows),
                "prediction_ids_match": bool(same_ids),
                "prediction_mismatches": pred_mismatch,
            })
            ok = (res["abs_diff_accuracy"] <= TOL and res["abs_diff_macro_f1"] <= TOL
                  and recall_diff <= TOL and pred_mismatch == 0 and res["rows_match_main"])
            res["pass"] = bool(ok)
            all_pass &= ok
            report["runs"].append(res)
            print(f"{name} {seed}: acc={res['accuracy']:.6f} f1={res['macro_f1']:.6f} "
                  f"pred_mismatch={pred_mismatch} boundary_ties={res['boundary_distance_ties']} "
                  f"vote_ties={res['vote_ties']} pass={ok}")

        ms = main_summary[main_summary.split == name].iloc[0]
        summ = {
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs, ddof=1)),
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s, ddof=1)),
        }
        diffs = {k: abs(v - float(ms[k])) for k, v in summ.items()}
        summ["main"] = {k: float(ms[k]) for k in diffs}
        summ["abs_diff"] = diffs
        summ["pass"] = bool(max(diffs.values()) <= TOL)
        all_pass &= summ["pass"]
        report["summary"][name] = summ

        main_cm = pd.read_csv(OUT / f"tables/confusion_{name}_tfidf_knn_counts.csv", index_col=0)
        main_cm = main_cm.loc[labels, labels].to_numpy()
        cm_diff = int(np.abs(main_cm - cm_sum).sum())
        report["confusion"][name] = {
            "independent": cm_sum.tolist(), "abs_diff_total": cm_diff, "pass": cm_diff == 0,
        }
        all_pass &= cm_diff == 0
        print(f"{name} summary: {summ['pass']}  confusion diff={cm_diff}")

    report["environment"] = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
    }
    report["tolerance"] = TOL
    report["overall_pass"] = bool(all_pass)
    (HERE / "independent_knn_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("OVERALL PASS" if all_pass else "OVERALL FAIL")


if __name__ == "__main__":
    main()
