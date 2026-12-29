"""Run every course-project experiment and write all outputs.

Usage (from the repository root):
    uv run --frozen python course-project/scripts/run_all.py
A technical smoke run on a small subset, written elsewhere, for checking that the code runs:
    uv run --frozen python course-project/scripts/run_all.py --smoke --output /tmp/smoke
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import common
from common import (CLEAN, DUMMY, FEATURES, GZIP, K_VALUES, KMEANS, KNN, OUTPUTS, SEEDS, SPLITS,
                    SVD, TFIDF, TREE, count_tables, file_sha256, load_data, load_minilm,
                    software, validate_data, write_json)
from experiments import label_agreement, run_classification, run_kmeans, scores, tree_top_nodes
from features import fit_svd, fit_tfidf, zero_rows
import report
from splits import make_split, validate_split

SMOKE_SEEDS = (9001, 9002)
SMOKE_PER_INTENT = 12


def directories(root):
    paths = {name: root / name for name in ("splits", "results", "tables", "figures", "cases")}
    paths["predictions"] = paths["results"] / "predictions"
    paths["neighbors"] = paths["results"] / "neighbors"
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def prepare(frame, paths, smoke, corpus_ids):
    checks = validate_data(frame, expected={**common.EXPECTED, "rows": len(frame)} if smoke
                           else common.EXPECTED)
    domain_counts, intent_counts = count_tables(frame)
    domain_counts.to_csv(paths["tables"] / "domain_counts.csv", index=False)
    intent_counts.to_csv(paths["tables"] / "intent_counts.csv", index=False)
    minilm, minilm_report = load_minilm(frame["id"].tolist(), corpus_ids)
    reference = {"pair": "true intent labels as clusters vs. domain labels",
                 **label_agreement(frame["intent"], frame["domain"])}
    pd.DataFrame([reference]).to_csv(paths["results"] / "clustering_reference.csv", index=False)
    write_json(paths["results"] / "data_checks.json",
               {"data": checks, "minilm": minilm_report, "intent_domain_reference": reference,
                "sentences_per_intent": {"min": int(intent_counts["sentences"].min()),
                                         "max": int(intent_counts["sentences"].max())}})
    return minilm, minilm_report


def clustering(frame, minilm, paths, seeds):
    _, tfidf = fit_tfidf(frame["text"].tolist())
    svd, reduced = fit_svd(tfidf)
    matrices = {"tfidf": tfidf, "tfidf_svd": reduced}
    if minilm is not None:
        matrices["minilm"] = minilm
    info = {"tfidf_shape": list(tfidf.shape), "zero_tfidf_rows": zero_rows(tfidf),
            "svd_explained_variance": float(svd.explained_variance_ratio_.sum())}
    runs, assignments = [], {"id": frame["id"]}
    domains, intents = frame["domain"].to_numpy(), frame["intent"].to_numpy()
    for feature, matrix in matrices.items():
        for k in K_VALUES:
            for seed in seeds:
                started = perf_counter()
                labels, rows = run_kmeans(matrix, k, seed, domains, intents)
                seconds = perf_counter() - started
                runs += [{"feature": feature, **row, "seconds": seconds} for row in rows]
                assignments[f"{feature}_k{k}_seed{seed}"] = labels
                print(f"kmeans {feature} k={k} seed={seed}: {seconds:.1f}s", flush=True)
    runs = pd.DataFrame(runs)
    runs.to_csv(paths["results"] / "clustering_runs.csv", index=False)
    report.write_gzip_csv(pd.DataFrame(assignments), paths["results"] / "cluster_assignments.csv.gz")
    write_json(paths["results"] / "clustering_features.json", info)
    return runs, pd.DataFrame(assignments)


def classification(frame, minilm, paths, seeds, domains):
    runs, recall_rows, confusion_rows, split_rows, b_intents = [], [], [], [], []
    for split in SPLITS:
        for seed in seeds:
            started = perf_counter()
            part = make_split(frame, split, seed)
            report_split = validate_split(frame, part, split)
            report.write_gzip_csv(frame[["id", "intent", "domain"]].assign(part=part.to_numpy()),
                                  paths["splits"] / f"{split}_seed{seed}.csv.gz")
            result = run_classification(frame, part, seed, domains, minilm)
            test = result["test"]
            split_rows.append({"split": split, "seed": seed, **report_split,
                               **{k: v for k, v in result["info"].items()
                                  if k not in ("knn_vote_mismatches", "fit_rows")},
                               "tfidf_fit_rows": result["info"]["fit_rows"]["tfidf"],
                               "svd_fit_rows": result["info"]["fit_rows"]["svd"],
                               **{f"knn_vote_mismatches_{k}": v for k, v in
                                  result["info"]["knn_vote_mismatches"].items()}})
            if split == "B":
                train_intents = set(result["train"]["intent"])
                for domain, group in frame.groupby("domain"):
                    intents = sorted(group["intent"].unique())
                    b_intents.append({"seed": seed, "domain": domain,
                                      "train_intents": ";".join(i for i in intents if i in train_intents),
                                      "test_intents": ";".join(i for i in intents if i not in train_intents)})
            predictions = pd.DataFrame({"id": test["id"].to_numpy(),
                                        "true_domain": test["domain"].to_numpy(),
                                        **result["predictions"]})
            report.write_gzip_csv(predictions, paths["predictions"] / f"{split}_seed{seed}.csv.gz")
            distances, indices = result["neighbors"]["tfidf"]
            train_ids = result["train"]["id"].to_numpy()
            report.write_gzip_csv(pd.DataFrame({
                "test_id": np.repeat(test["id"].to_numpy(), indices.shape[1]),
                "rank": np.tile(np.arange(1, indices.shape[1] + 1), len(test)),
                "train_id": train_ids[indices.ravel()],
                "distance": distances.ravel()}),
                paths["neighbors"] / f"{split}_seed{seed}_tfidf_knn.csv.gz")
            if split == "A" and seed == seeds[0]:
                nodes = tree_top_nodes(result["models"]["tfidf_tree"],
                                       result["models"]["vectorizer"].get_feature_names_out())
                pd.DataFrame(nodes).to_csv(paths["cases"] / f"tree_tfidf_A_seed{seed}_top_nodes.csv",
                                           index=False)
            features = [f for f in FEATURES if f != "minilm" or minilm is not None]
            dummy_scores = scores(test["domain"], result["predictions"]["dummy"], domains)
            for feature in features:
                for classifier in ("dummy", "knn", "tree"):
                    if classifier == "dummy":
                        metrics, recall, matrix = dummy_scores
                        source = "shared dummy run (features not used)"
                    else:
                        metrics, recall, matrix = scores(
                            test["domain"], result["predictions"][f"{feature}_{classifier}"], domains)
                        source = f"{feature}_{classifier}"
                    key = {"split": split, "seed": seed, "feature": feature,
                           "classifier": classifier}
                    runs.append({**key, **metrics, "train_rows": len(result["train"]),
                                 "test_rows": len(test), "prediction_column": source})
                    recall_rows += [{**key, "domain": d, "recall": r} for d, r in recall.items()]
                    confusion_rows += [{**key, "true": t, "predicted": p, "count": int(matrix[i, j])}
                                       for i, t in enumerate(domains) for j, p in enumerate(domains)]
            print(f"split {split} seed {seed}: {perf_counter() - started:.1f}s", flush=True)
    outputs = {"classification_runs": pd.DataFrame(runs),
               "classification_recall": pd.DataFrame(recall_rows),
               "confusion_counts": pd.DataFrame(confusion_rows)}
    for name, table in outputs.items():
        table.to_csv(paths["results"] / f"{name}.csv", index=False)
    pd.DataFrame(split_rows).to_csv(paths["tables"] / "split_summary.csv", index=False)
    pd.DataFrame(b_intents).to_csv(paths["tables"] / "split_b_intents.csv", index=False)
    return outputs


def build_reports(frame, paths, seeds, domains):
    results, tables, figures, cases = (paths[n] for n in ("results", "tables", "figures", "cases"))
    clustering_runs = pd.read_csv(results / "clustering_runs.csv")
    summary = report.clustering_summary(clustering_runs)
    summary.to_csv(tables / "clustering_summary.csv", index=False)
    (tables / "clustering_summary.md").write_text(report.markdown(summary), encoding="utf-8")

    assignments = pd.read_csv(results / "cluster_assignments.csv.gz")
    if not assignments["id"].equals(frame["id"]):
        raise ValueError("Cluster assignments are not aligned with the corpus")
    column = f"tfidf_k10_seed{seeds[0]}"
    table = report.contingency(assignments[column].to_numpy(), frame["domain"].to_numpy(), domains)
    table.to_csv(tables / f"contingency_{column}.csv")
    report.plot_contingency(table, figures / f"contingency_{column}.png",
                            f"K-means clusters vs. domains (TF-IDF, k=10, seed {seeds[0]})")

    runs = pd.read_csv(results / "classification_runs.csv")
    class_summary = report.classification_summary(runs)
    class_summary.to_csv(tables / "classification_summary.csv", index=False)
    (tables / "classification_summary.md").write_text(report.markdown(class_summary), encoding="utf-8")
    recall = pd.read_csv(results / "classification_recall.csv")
    report.recall_summary(recall).to_csv(tables / "recall_summary.csv", index=False)

    plot_data = report.macro_f1_plot_data(class_summary)
    plot_data.to_csv(figures / "macro_f1_data.csv", index=False)
    report.plot_macro_f1(plot_data, figures / "macro_f1.png", len(seeds))

    confusion = pd.read_csv(results / "confusion_counts.csv")
    percents = {}
    for split in SPLITS:
        counts = report.summed_confusion(confusion, split, "tfidf", "knn", domains, seeds)
        percents[split] = report.row_percent(counts)
        counts.to_csv(tables / f"confusion_{split}_tfidf_knn_counts.csv")
        percents[split].to_csv(tables / f"confusion_{split}_tfidf_knn_percent.csv")
        report.plot_confusion(percents[split], figures / f"confusion_{split}_tfidf_knn.png",
                              f"{report.SPLIT_NAMES[split]} - TF-IDF + kNN, "
                              f"row-normalized sum over {len(seeds)} seeds")
    knn_cases(frame, paths, seeds, domains)


def knn_cases(frame, paths, seeds, domains):
    """Case 2: top-5 confused domain pairs for TF-IDF + kNN on split B, with real neighbors."""
    by_id = frame.set_index("id")
    counts = pd.read_csv(paths["tables"] / "confusion_B_tfidf_knn_counts.csv", index_col=0)
    pairs = report.top_error_pairs(counts)
    pd.DataFrame([{"rank": i, **pair} for i, pair in enumerate(pairs, 1)]).to_csv(
        paths["cases"] / "knn_B_top_error_pairs.csv", index=False)
    errors = []
    for seed in seeds:
        predictions = pd.read_csv(paths["predictions"] / f"B_seed{seed}.csv.gz")
        wrong = predictions[predictions["tfidf_knn"] != predictions["true_domain"]]
        errors.append(pd.DataFrame({"seed": seed, "id": wrong["id"],
                                    "text": by_id.loc[wrong["id"], "text"].to_numpy(),
                                    "true_intent": by_id.loc[wrong["id"], "intent"].to_numpy(),
                                    "true_domain": wrong["true_domain"],
                                    "predicted": wrong["tfidf_knn"]}))
    selected, notes = report.select_cases(pd.concat(errors, ignore_index=True), pairs)
    rows = []
    for case_number, case in enumerate(selected, 1):
        neighbors = pd.read_csv(paths["neighbors"] / f"B_seed{case['seed']}_tfidf_knn.csv.gz")
        split = pd.read_csv(paths["splits"] / f"B_seed{case['seed']}.csv.gz").set_index("id")
        mine = neighbors[neighbors["test_id"] == case["id"]].sort_values("rank")
        if len(mine) != 5 or (split.loc[mine["train_id"], "part"] != "train").any():
            raise ValueError(f"Neighbors for {case['id']} are not five training rows")
        votes = by_id.loc[mine["train_id"], "domain"].value_counts()
        top = votes[votes == votes.max()].index.min()
        for _, neighbor in mine.iterrows():
            rows.append({"case": case_number, "pair_rank": case["pair_rank"], "seed": case["seed"],
                         "test_id": case["id"], "test_text": case["text"],
                         "true_intent": case["true_intent"], "true_domain": case["true_domain"],
                         "predicted_domain": case["predicted"],
                         "vote_matches_prediction": bool(top == case["predicted"]),
                         "neighbor_rank": int(neighbor["rank"]), "neighbor_id": neighbor["train_id"],
                         "neighbor_text": by_id.loc[neighbor["train_id"], "text"],
                         "neighbor_intent": by_id.loc[neighbor["train_id"], "intent"],
                         "neighbor_domain": by_id.loc[neighbor["train_id"], "domain"],
                         "cosine_distance": float(neighbor["distance"])})
    pd.DataFrame(rows).to_csv(paths["cases"] / "knn_B_cases.csv", index=False)
    write_json(paths["cases"] / "knn_B_case_notes.json",
               {"rule": "top 5 off-diagonal pairs by summed errors, ties by (true, predicted) name; "
                        "first two distinct texts by (seed, test id)",
                "shortfalls": notes})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="tiny technical run on a subset")
    parser.add_argument("--output", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    if args.smoke and args.output.resolve() == OUTPUTS.resolve():
        parser.error("--smoke must write outside the formal output directory")

    started = datetime.now(timezone.utc)
    frame = load_data()
    seeds = SEEDS
    corpus_ids = frame["id"].tolist()
    if args.smoke:
        seeds = SMOKE_SEEDS
        frame = (frame.groupby("intent", group_keys=False).head(SMOKE_PER_INTENT)
                 .sort_values("id").reset_index(drop=True))
    paths = directories(args.output)
    domains = sorted(frame["domain"].unique())
    clock = perf_counter()
    minilm, minilm_report = prepare(frame, paths, args.smoke, corpus_ids)
    timings = {"prepare": perf_counter() - clock}
    clock = perf_counter()
    clustering(frame, minilm, paths, seeds)
    timings["clustering"] = perf_counter() - clock
    clock = perf_counter()
    classification(frame, minilm, paths, seeds, domains)
    timings["classification"] = perf_counter() - clock
    clock = perf_counter()
    build_reports(frame, paths, seeds, domains)
    timings["reports"] = perf_counter() - clock
    write_json(paths["results"] / "run.json", {
        "started_utc": started.isoformat(), "smoke": args.smoke, "seeds": list(seeds),
        "data": {"path": str(CLEAN.relative_to(common.ROOT)), "sha256": file_sha256(CLEAN),
                 "rows_used": len(frame)},
        "minilm": minilm_report, "domains": domains,
        "settings": {"tfidf": {**TFIDF, "ngram_range": list(TFIDF["ngram_range"]),
                               "dtype": "float64"},
                     "svd": SVD, "kmeans": KMEANS, "k_values": list(K_VALUES), "knn": KNN,
                     "tree": TREE, "dummy": DUMMY, "split_a_train": "floor(2n/3) per intent",
                     "split_b_train": "10 of 15 intents per domain",
                     "std": "sample standard deviation, ddof=1", "gzip": GZIP},
        "software": software(), "seconds": timings})
    print(f"done in {sum(timings.values()):.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
