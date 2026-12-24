"""Exploratory Qwen neighborhoods on frozen B and separate train-only PCA splits."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA

from ..data import read_json, write_json, write_jsonl
from ..extension import read_csv, verify_ledgers
from ..extension_models import VECTOR_CACHE, load_model_vectors, run_model
from ..metrics import cosine_gram
from ..vectors import CACHE, digest, software
from . import course
from .encode import CORPUS_SHA256, MODELS, load_corpus, write_checksums
from .full import ordered_ids

MODELS_USED = ("qwen06b", "qwen4b")
# Counts and ordered ID hashes of both halves of every split on the pinned corpus.
SPLITS_SHA256 = "11c4b1f0766adfc31eb83a058ffb64c73ce4298209de3bcd9b671812c94a3479"
DIMS = (2, 8, 16, 32, 64, 128)
HOLDOUTS = {
    "holdout1": ("auto_and_commute", "banking", "credit_cards"),
    "holdout2": ("home", "kitchen_and_dining", "meta"),
    "holdout3": ("small_talk", "travel", "utility"),
    "holdout4": ("work", "auto_and_commute", "home"),
}
FILES = {"run.json", "b_scores.csv", "b_summary.csv", "precision.csv", "retention.csv"}


def encode_mps(key, rows):
    path = CACHE / "eligible.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(path, rows)
    if digest(path) != CORPUS_SHA256:
        raise ValueError(f"Unexpected eligible corpus in {path}")
    logs = Path("data/qwen-logs")
    logs.mkdir(exist_ok=True)
    attempt = run_model(key, "mps", logs)
    if attempt["reason"]:
        raise RuntimeError(attempt["reason"])


def mps_settings(key):
    return {**MODELS[key], "device": "mps", "inference_dtype": "float16",
            "pooling": "last attended token", "attention": "sdpa",
            "instruction": "", "prompt": "", "prefix": "",
            "normalization": "float64 L2 after inference", "eligible_sha256": CORPUS_SHA256}


def load_vectors(key, flow, rows):
    """Return Float64 unit vectors in clean corpus order for either cache layout."""
    if flow == "fp32":
        ids = ordered_ids(rows)
        vectors, metadata = course.load_fp32(key, ids)
        index = {sample_id: i for i, sample_id in enumerate(ids)}
        return vectors[course.positions(rows, index)], metadata
    vectors, manifest = load_model_vectors(VECTOR_CACHE / f"{key}-mps")
    settings = manifest["settings"]
    if (any(settings.get(k) != v for k, v in mps_settings(key).items())
            or vectors.shape != (len(rows), MODELS[key]["dimension"])):
        raise ValueError(f"Unexpected MPS cache for {key}")
    return vectors, {"vectors_sha256": manifest["sha256"], "settings": settings,
                     "batch_size": manifest["batch_size"]}


def neighborhood(vectors, intents, domains):
    """Resolve exact ties by the first position in the frozen sample ledger."""
    distance = 1 - np.clip(cosine_gram(vectors), -1, 1)
    np.fill_diagonal(distance, np.inf)
    nearest = distance.argmin(axis=1)
    same = intents == intents[nearest]
    mean = distance.min(axis=1).mean()
    distance[intents[:, None] == intents] = np.inf
    other = distance.argmin(axis=1)
    different = distance.min(axis=1)
    if not np.isfinite(different).all():
        raise ValueError("At least two intents are required")
    return {"same_intent": same.mean(), "nearest_neighbor": mean,
            "nearest_other_intent": different.mean(),
            "same_domain_other_intent": (domains == domains[other]).mean()}


def score_b(ledger, rows, vectors):
    index = {row["id"]: i for i, row in enumerate(rows)}
    intents = np.array([r["intent"] for r in rows])
    domains = np.array([r["domain"] for r in rows])
    scores = []
    for item in ledger:
        if item["experiment"] == "B":
            ids = course.positions(item["samples"], index)
            scores.append({**{k: item[k] for k in ("sample_size", "subset_id", "level", "repeat")},
                           **neighborhood(vectors[ids], intents[ids], domains[ids])})
    return scores


def summarize_b(scores, ledger):
    fields = ("sample_size", "subset_id", "level", "repeat")
    expected = [{k: item[k] for k in fields} for item in ledger if item["experiment"] == "B"]
    course.check_table("B subsets", [{k: s[k] for k in fields} for s in scores], expected, fields)
    groups = defaultdict(list)
    for row in scores:
        n, level = int(row["sample_size"]), int(row["level"])
        same, other = float(row["same_intent"]), float(row["same_domain_other_intent"])
        if (not 0 <= same <= 1 or not 0 <= other <= 1
                or not 0 <= float(row["nearest_neighbor"]) <= float(row["nearest_other_intent"]) <= 2
                or (level == 1 and other != 1) or (level == 10 and other != 0)
                or any(not course.close(n * p, round(n * p)) for p in (same, other))):
            raise ValueError(f"Invalid B scores for {n}, {row['subset_id']}")
        groups[n, level].append(row)
    summary = []
    for (size, level), group in sorted(groups.items()):
        item = {"sample_size": size, "level": level, "repeats": len(group),
                "chance_same_intent": (size // 10 - 1) / (size - 1),
                "chance_same_domain_other_intent": (10 // level - 1) / 9}
        for field in ("same_intent", "nearest_neighbor", "nearest_other_intent",
                      "same_domain_other_intent"):
            values = np.array([float(r[field]) for r in group])
            item[field + "_mean"] = values.mean()
            item[field + "_std"] = values.std(ddof=1)
        summary.append(item)
    return summary


def splits(rows):
    """Choose 45 rows per intent or hold out all rows in three domains."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["intent"]].append(i)
    if len(groups) != 150 or min(map(len, groups.values())) < 46:
        raise ValueError("Expected 150 intents with enough rows for train and test")
    keys = [sha256(f"100000|{r['id']}".encode()).digest() for r in rows]
    selected = {i for group in groups.values() for i in sorted(group, key=keys.__getitem__)[:45]}
    for name, domains in {"mixed": (), **HOLDOUTS}.items():
        if domains:
            selected = {i for i, row in enumerate(rows) if row["domain"] in domains}
        test = sorted(selected, key=keys.__getitem__)
        train = sorted(set(range(len(rows))) - selected)
        if (len({rows[i]["intent"] for i in test}) != (45 if domains else 150)
                or {rows[i]["text"] for i in test} & {rows[i]["text"] for i in train}):
            raise ValueError(f"Unexpected intent coverage or text overlap in {name}")
        yield name, train, test


def hits_at_15(values, labels):
    """Exact squared Euclidean search. Count ties up to slot 15 in test row order."""
    if len(values) < 16:
        raise ValueError("Need at least 16 rows")
    norms = np.einsum("ij,ij->i", values, values)
    hits = 0
    for start in range(0, len(values), 256):
        block = values[start:start + 256]
        indices = np.arange(start, start + len(block))
        dist = norms[indices, None] + norms - 2 * (block @ values.T)
        dist[np.arange(len(block)), indices] = np.inf
        cuts = np.partition(dist, 14, axis=1)[:, 14]
        for i, row, cut in zip(indices, dist, cuts, strict=True):
            closer = np.flatnonzero(row < cut)
            tied = np.flatnonzero(row == cut)[:15 - len(closer)]
            hits += np.count_nonzero(labels[closer] == labels[i])
            hits += np.count_nonzero(labels[tied] == labels[i])
    return hits


def projections(train, test):
    yield "original", test
    pca = PCA(n_components=max(DIMS), svd_solver="full").fit(train)
    if not (pca.explained_variance_ > 0).all():
        raise ValueError("Whitening requires positive training variance")
    projected = pca.transform(test)
    whitened = projected / np.sqrt(pca.explained_variance_)
    for d in DIMS:
        yield "pca", projected[:, :d]
        yield "whitened", whitened[:, :d]


def split_record(rows, train, test):
    record = {"train": len(train), "test": len(test)}
    for kind, indices in (("train", train), ("test", test)):
        ids = "".join(rows[i]["id"] + "\n" for i in indices)
        record[kind + "_sha256"] = sha256(ids.encode()).hexdigest()
    return record


def split_digest(metadata):
    return sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def score_splits(rows, vectors):
    scores, metadata = [], {}
    for name, train, test in splits(rows):
        print(f"{name}: train={len(train)} test={len(test)}", flush=True)
        metadata[name] = split_record(rows, train, test)
        labels = np.array([rows[i]["intent"] for i in test])
        for method, values in projections(vectors[train], vectors[test]):
            hits = hits_at_15(values, labels)
            if method == "original":
                baseline = hits
            scores.append({"split": name, "method": method, "dimensions": values.shape[1],
                           "hits": hits, "p15": hits / (15 * len(test)), "retained": hits / baseline})
    return scores, metadata


def retention(scores, metadata, dimension):
    indexed = course.by_key(scores, ("split", "method", "dimensions"))
    if set(metadata) != {"mixed", *HOLDOUTS} or len(indexed) != 5 * (1 + 2 * len(DIMS)):
        raise ValueError("Incomplete projection grid")
    table = []
    for name, split in metadata.items():
        total = 15 * split["test"]
        baseline = int(indexed[name, "original", str(dimension)]["hits"])
        if not 0 < baseline <= total:
            raise ValueError("Invalid original hit count")
        for method in ("original", "pca", "whitened"):
            d95 = None
            for d in ((dimension,) if method == "original" else DIMS):
                row = indexed[name, method, str(d)]
                hits = int(row["hits"])
                if (not 0 <= hits <= total or not course.close(float(row["p15"]), hits / total)
                        or not course.close(float(row["retained"]), hits / baseline)):
                    raise ValueError(f"Invalid precision or retention in {name}, {method}, {d}")
                if d95 is None and 100 * hits >= 95 * baseline:
                    d95 = d
            if method != "original":
                table.append({"split": name, "method": method, "original_p15": baseline / total,
                              "d95": d95 if d95 is not None else "unreached"})
    return table


def verify(directory):
    course.check_directory(directory, FILES)
    run = read_json(directory / "run.json")
    key = run["key"]
    if (key not in MODELS_USED or run["model"] != MODELS[key]
            or run["corpus_sha256"] != CORPUS_SHA256 or run["frozen"] != course.frozen_inputs()):
        raise ValueError("Unexpected model or corpus")
    if (run["holdouts"] != {k: list(v) for k, v in HOLDOUTS.items()}
            or split_digest(run["splits"]) != SPLITS_SHA256):
        raise ValueError("Unexpected split counts or ID order")
    if run["flow"] == "mps":
        settings = run["cache"]["settings"]
        if any(settings.get(k) != v for k, v in mps_settings(key).items()):
            raise ValueError("Unexpected MPS settings")
    elif run["flow"] == "fp32":
        official = course.official_run(key)
        if any(run["cache"][k] != official[k] for k in ("vectors_sha256", "ids_sha256")):
            raise ValueError("Unexpected FP32 vectors")
    else:
        raise ValueError("Unknown flow")
    scores = read_csv(directory / "b_scores.csv")
    summary = summarize_b(scores, course.load_frozen())
    course.check_table("B summary", read_csv(directory / "b_summary.csv"), summary,
                       ("sample_size", "level"))
    if run["flow"] == "fp32":
        rep = "qwen" if key == "qwen06b" else key
        expected = [{"sample_size": r["sample_size"], "subset_id": r["subset_id"],
                     "nearest_neighbor": r["score"]}
                    for r in read_csv(course.OUTPUT / "scores.csv") if r["experiment"] == "B"
                    and r["metric"] == "nearest_neighbor" and r["representation"] == rep]
        actual = [{k: row[k] for k in expected[0]} for row in scores]
        course.check_table("FP32 nearest neighbors", actual, expected, ("sample_size", "subset_id"))
    precision = read_csv(directory / "precision.csv")
    table = retention(precision, run["splits"], MODELS[key]["dimension"])
    course.check_table("retention", read_csv(directory / "retention.csv"), table, ("split", "method"))
    print(f"Verified {key} ({run['flow']}), {len(scores)} B subsets and {len(precision)} P@15 scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", choices=MODELS_USED)
    parser.add_argument("--flow", choices=("fp32", "mps"))
    parser.add_argument("--encode-mps", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    if args.verify:
        if args.model or args.flow or args.encode_mps:
            parser.error("--verify only takes an output directory")
        verify(directory)
        return
    if not args.model or not args.flow or (args.encode_mps and args.flow != "mps"):
        parser.error("choose --model and --flow, using --encode-mps only for MPS")
    if directory.exists():
        parser.error("choose a new output directory")
    rows = load_corpus()
    if args.encode_mps:
        encode_mps(args.model, rows)
    ledger = course.load_frozen()
    verify_ledgers(ledger, rows)
    started = perf_counter()
    vectors, cache = load_vectors(args.model, args.flow, rows)
    scores = score_b(ledger, rows, vectors)
    precision, metadata = score_splits(rows, vectors)
    table = retention(precision, metadata, vectors.shape[1])
    directory.mkdir(parents=True)
    course.write_csv(directory / "b_scores.csv", scores)
    course.write_csv(directory / "b_summary.csv", summarize_b(scores, ledger))
    course.write_csv(directory / "precision.csv", precision)
    course.write_csv(directory / "retention.csv", table)
    write_json(directory / "run.json", {
        "key": args.model, "model": MODELS[args.model], "flow": args.flow, "cache": cache,
        "corpus_sha256": CORPUS_SHA256, "frozen": course.frozen_inputs(), "splits": metadata,
        "holdouts": HOLDOUTS, "order": "ascending SHA256(100000|id) on test, corpus order on train",
        "software": software(), "scoring_seconds": perf_counter() - started,
    })
    write_checksums(directory)
    verify(directory)


if __name__ == "__main__":
    main()
