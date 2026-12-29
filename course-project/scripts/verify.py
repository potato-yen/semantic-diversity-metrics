"""Check saved formal outputs against the design (checks 1-9 of design section 9).

Usage (from the repository root):
    uv run --frozen python course-project/scripts/verify.py
Writes course-project/outputs/results/verification.json and exits non-zero on any failure.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from common import (CLEAN, DOMAINS_JSON, FEATURES, MINILM_DIR, OUTPUTS, SCORE_ATOL, SEEDS, SPLITS,
                    file_sha256, load_data, load_minilm, read_json, relative, validate_data,
                    write_json)
from experiments import run_classification, run_kmeans, scores, vocabulary_digest
from features import fit_svd, fit_tfidf
import report
from splits import make_split, validate_split


class Checks:
    def __init__(self):
        self.results = []

    def add(self, name, passed, detail=""):
        self.results.append({"check": name, "passed": bool(passed), "detail": str(detail)})
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}", flush=True)


def close(a, b):
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=SCORE_ATOL)


def load_split(out, split, seed):
    return pd.read_csv(out / "splits" / f"{split}_seed{seed}.csv.gz")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUTS)
    out = parser.parse_args().output
    checks = Checks()
    frame = load_data()
    domains = sorted(frame["domain"].unique())

    # 1. data integrity
    try:
        validate_data(frame)
        checks.add("1 data integrity", True, f"{len(frame)} rows")
    except ValueError as error:
        checks.add("1 data integrity", False, error)

    diagnostics = []
    full_svd_variance = read_json(out / "results" / "clustering_features.json")["svd_explained_variance"]

    # 2-4, 7. splits
    runs = pd.read_csv(out / "results" / "classification_runs.csv")
    summary = pd.read_csv(out / "tables" / "split_summary.csv")
    for split in SPLITS:
        for seed in SEEDS:
            saved = load_split(out, split, seed)
            name = f"{split} seed {seed}"
            aligned = saved["id"].equals(frame["id"]) and saved["intent"].equals(frame["intent"]) \
                and saved["domain"].equals(frame["domain"])
            part = pd.Series(saved["part"].to_numpy(), index=frame.index)
            try:
                info = validate_split(frame, part, split)
                ok = aligned
            except ValueError as error:
                info, ok = str(error), False
            checks.add(f"2-4 split rules {name}", ok, info)
            regenerated = make_split(frame, split, seed)
            checks.add(f"8 split regenerates {name}", regenerated.equals(part))
            predictions = pd.read_csv(out / "results" / "predictions" / f"{split}_seed{seed}.csv.gz")
            test_ids = saved.loc[saved["part"] == "test", "id"].reset_index(drop=True)
            rows = runs[(runs["split"] == split) & (runs["seed"] == seed)]
            same = (predictions["id"].equals(test_ids) and len(rows) == 3 * len(FEATURES)
                    and (rows["test_rows"] == len(test_ids)).all()
                    and (rows["train_rows"] == (saved["part"] == "train").sum()).all())
            checks.add(f"7 one shared split for every model {name}", same)
            # 6. leakage: TF-IDF fitted on training texts reproduces the recorded vocabulary/IDF
            train_texts = frame.loc[saved["part"] == "train", "text"].tolist()
            recorded = summary[(summary["split"] == split) & (summary["seed"] == seed)].iloc[0]
            train_digest = vocabulary_digest(fit_tfidf(train_texts)[0])
            all_digest = vocabulary_digest(fit_tfidf(frame["text"].tolist())[0])
            train_vectorizer, train_matrix = fit_tfidf(train_texts)
            train_svd = fit_svd(train_matrix)[0].explained_variance_ratio_.sum()
            # Diagnostic only: predictions for test rows whose TF-IDF vector is all zeros.
            zero = train_vectorizer.transform(
                frame.loc[saved["part"] == "test", "text"].tolist()).getnnz(axis=1) == 0
            zero_rows = predictions[np.asarray(zero)]
            diagnostics.append({"split": split, "seed": seed, "zero_tfidf_test_rows": int(zero.sum()),
                                "correct_tfidf_knn": int((zero_rows["tfidf_knn"] == zero_rows["true_domain"]).sum()),
                                "tfidf_knn_predictions": zero_rows["tfidf_knn"].value_counts().to_dict(),
                                "tfidf_svd_knn_predictions": zero_rows["tfidf_svd_knn"].value_counts().to_dict()})
            checks.add(f"6 TF-IDF/SVD fit on train only {name}",
                       train_digest == recorded["vocabulary_sha256"] != all_digest
                       and close(train_svd, recorded["svd_explained_variance"])
                       and not close(train_svd, full_svd_variance)
                       and recorded["tfidf_fit_rows"] == recorded["svd_fit_rows"] == len(train_texts),
                       f"train-only SVD variance {train_svd:.6f}")
            # scores recomputed from saved predictions
            ok = True
            for _, row in rows.iterrows():
                metrics, _, _ = scores(predictions["true_domain"], predictions[
                    "dummy" if row["classifier"] == "dummy" else f"{row['feature']}_{row['classifier']}"],
                    domains)
                ok &= close(metrics["accuracy"], row["accuracy"]) and close(metrics["macro_f1"], row["macro_f1"])
            checks.add(f"9 scores match saved predictions {name}", ok)

    # 5. MiniLM alignment, checked through a separate lookup
    minilm, minilm_report = load_minilm(frame["id"].tolist())
    if minilm is None:
        checks.add("5 MiniLM alignment", False, minilm_report.get("reason"))
    else:
        cached = np.load(MINILM_DIR / "vectors.npy")
        position = {i: n for n, i in enumerate(read_json(MINILM_DIR / "row_ids.json"))}
        rng = np.random.default_rng(0)
        sample = rng.choice(len(frame), 500, replace=False)
        ok = all(np.array_equal(minilm[i], cached[position[frame.loc[i, "id"]]]) for i in sample)
        checks.add("5 MiniLM alignment", ok and minilm.shape == (len(frame), 384),
                   f"500 random rows; norms {minilm_report['norm_min']:.12f}-{minilm_report['norm_max']:.12f}")

    # 8. rerun representative experiments
    clustering_runs = pd.read_csv(out / "results" / "clustering_runs.csv")
    assignments = pd.read_csv(out / "results" / "cluster_assignments.csv.gz")
    _, tfidf = fit_tfidf(frame["text"].tolist())
    matrices = {"tfidf": tfidf, "tfidf_svd": fit_svd(tfidf)[1], "minilm": minilm}
    reruns = [("tfidf", 10, 101), ("tfidf_svd", 150, 103)] + ([("minilm", 10, 105)] if minilm is not None else [])
    for feature, k, seed in reruns:
        labels, rows = run_kmeans(matrices[feature], k, seed, frame["domain"], frame["intent"])
        saved = clustering_runs[(clustering_runs["feature"] == feature) & (clustering_runs["k"] == k)
                                & (clustering_runs["seed"] == seed)].set_index("label")
        same = np.array_equal(labels, assignments[f"{feature}_k{k}_seed{seed}"].to_numpy()) and all(
            close(r["ari"], saved.loc[r["label"], "ari"]) and close(r["nmi"], saved.loc[r["label"], "nmi"])
            for r in rows)
        checks.add(f"8 K-means rerun {feature} k={k} seed={seed}", same)
    for split in SPLITS:
        seed = SEEDS[0]
        part = make_split(frame, split, seed)
        result = run_classification(frame, part, seed, domains, minilm)
        saved = pd.read_csv(out / "results" / "predictions" / f"{split}_seed{seed}.csv.gz")
        same = all((saved[c].to_numpy() == p).all() for c, p in result["predictions"].items())
        neighbors = pd.read_csv(out / "results" / "neighbors" / f"{split}_seed{seed}_tfidf_knn.csv.gz")
        distances, indices = result["neighbors"]["tfidf"]
        same &= np.array_equal(neighbors["train_id"].to_numpy(),
                               result["train"]["id"].to_numpy()[indices.ravel()])
        same &= close(neighbors["distance"], distances.ravel())
        checks.add(f"8 classification rerun split {split} seed {seed}", same,
                   f"knn vote mismatches {result['info']['knn_vote_mismatches']}")

    # 9. tables and figures agree with raw results
    tables, figures = out / "tables", out / "figures"
    checks.add("9 clustering summary", np.allclose(
        report.clustering_summary(clustering_runs).drop(columns=["feature", "label"]).to_numpy(float),
        pd.read_csv(tables / "clustering_summary.csv").drop(columns=["feature", "label"]).to_numpy(float),
        rtol=0, atol=SCORE_ATOL))
    class_summary = report.classification_summary(runs)
    saved_summary = pd.read_csv(tables / "classification_summary.csv")
    numeric = ["accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std"]
    checks.add("9 classification summary",
               close(class_summary[numeric], saved_summary[numeric])
               and class_summary[["split", "feature", "classifier"]].equals(
                   saved_summary[["split", "feature", "classifier"]]))
    plot = pd.read_csv(figures / "macro_f1_data.csv")
    merged = plot.merge(saved_summary, on=["split", "feature", "classifier"], suffixes=("", "_t"))
    checks.add("9 Macro-F1 figure data", len(merged) == len(plot) == 14
               and close(merged["macro_f1_mean"], merged["macro_f1_mean_t"])
               and close(merged["macro_f1_std"], merged["macro_f1_std_t"]))
    confusion = pd.read_csv(out / "results" / "confusion_counts.csv")
    for split in SPLITS:
        counts = report.summed_confusion(confusion, split, "tfidf", "knn", domains)
        direct = sum(pd.crosstab(p["true_domain"], p["tfidf_knn"]).reindex(
            index=domains, columns=domains, fill_value=0)
            for p in (pd.read_csv(out / "results" / "predictions" / f"{split}_seed{s}.csv.gz")
                      for s in SEEDS))
        saved_pct = pd.read_csv(tables / f"confusion_{split}_tfidf_knn_percent.csv", index_col=0)
        checks.add(f"9 confusion figure {split}", (counts.to_numpy() == direct.to_numpy()).all()
                   and np.allclose(report.row_percent(counts).to_numpy(), saved_pct.to_numpy(),
                                   rtol=0, atol=1e-9))
    contingency = report.contingency(assignments["tfidf_k10_seed101"].to_numpy(),
                                     frame["domain"].to_numpy(), domains)
    saved_cont = pd.read_csv(tables / "contingency_tfidf_k10_seed101.csv", index_col=0)
    checks.add("9 contingency heatmap table", (contingency.to_numpy() == saved_cont.to_numpy()).all())
    cases = pd.read_csv(out / "cases" / "knn_B_cases.csv")
    checks.add("9 kNN case neighbors vote for the recorded prediction",
               bool(cases["vote_matches_prediction"].all()), f"{cases['case'].nunique()} cases")

    failed = [r for r in checks.results if not r["passed"]]
    inputs = {relative(path): file_sha256(path) for path in
              (CLEAN, DOMAINS_JSON, MINILM_DIR / "vectors.npy", MINILM_DIR / "row_ids.json")
              if path.exists()}
    write_json(out / "results" / "verification.json",
               {"passed": not failed, "input_sha256": inputs, "total": len(checks.results), "failed": len(failed),
                "score_atol": SCORE_ATOL, "checks": checks.results,
                "zero_tfidf_test_diagnostics": diagnostics})
    print(f"{len(checks.results) - len(failed)}/{len(checks.results)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
