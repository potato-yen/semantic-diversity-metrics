"""Rescore the frozen 780 subsets with the full FP32 vectors and compare with the frozen results."""

import argparse
from collections import Counter, defaultdict
from csv import DictWriter
from datetime import datetime, timezone
import os
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..analysis import summarize
from ..data import read_json, read_jsonl, write_json
from ..extension import METRICS, SCORE_FIELDS, read_csv, validate_tables, verify_ledgers
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..metrics import diversity_scores
from ..sampling import validate_pair
from ..settings import EIGENVALUE_ATOL, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import TFIDF, digest, software
from .encode import (CORPUS_SHA256, MODELS, git, input_sha256, load_corpus, require_clean_checkout,
                     write_checksums)
from .full import ordered_ids, verify_model

FROZEN = Path("outputs/extension-4b")
# Digest of the checksum list published in v1-fp16. It pins every frozen file.
FROZEN_SUMS_SHA256 = "c12f0c2ff02e4fc10293547a4b2d867f79283a4a2a240383067b01fcd85444b0"
OUTPUT = Path("outputs/followup/course")
FULL_RUN = Path("outputs/followup/full/run.json")
FP32 = Path("data/followup/clinc150-fp32")
# Representation names follow the frozen tables, where "qwen" is Qwen3-Embedding-0.6B.
CACHE_KEYS = {"minilm": "minilm", "bge": "bge", "qwen": "qwen06b", "qwen4b": "qwen4b"}
SUBSETS = 780
SEED_NOTE = ("No random numbers are used. The frozen subsets keep their recorded seeds, "
             "2000-2389 for n=300 and 3000-3389 for n=600.")

GROUP = ("sample_size", "experiment", "representation", "metric")
PAIR_GROUP = ("sample_size", "representation", "metric")
SCORE_KEYS = ("sample_size", "subset_id", "representation", "metric")
TABLE_KEYS = {
    "summary": (*GROUP, "level"),
    "spearman": GROUP,
    "cliffs_delta": (*GROUP, "lower_level", "higher_level"),
    "paired_differences": SCORE_KEYS,
    "paired_summary": (*PAIR_GROUP, "level"),
}
COMPARED_VALUES = {
    "summary": ("mean", "std"),
    "spearman": ("spearman_rho",),
    "cliffs_delta": ("cliffs_delta",),
    "paired_summary": ("mean_delta", "std_delta", "decreased", "tied", "increased"),
}
TREND_TABLES = ("spearman", "cliffs_delta")
TABLES = (*TABLE_KEYS, *(f"{name}_comparison" for name in COMPARED_VALUES),
          "score_changes", "direction_comparison", "direction_summary")
FILES = {"scores.csv", "run.json", *(f"{name}.csv" for name in TABLES)}


def positions(samples, index):
    """Return each sample's row number, keeping order and repeated copies."""
    try:
        return [index[sample["id"]] for sample in samples]
    except KeyError as error:
        raise ValueError(f"Missing sample ID or index entry: {error}") from error


def close(value, reference):
    return bool(np.isclose(value, reference, atol=PAIR_ATOL, rtol=PAIR_RTOL, equal_nan=True))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def by_key(rows, keys):
    result = {tuple(str(row[key]) for key in keys): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated rows for {', '.join(keys)}")
    return result


def matched(first, second, keys):
    """Pair up the rows of two tables, which must cover the same keys."""
    first, second = by_key(first, keys), by_key(second, keys)
    if first.keys() != second.keys():
        raise ValueError(f"Tables cover different rows for {', '.join(keys)}")
    return [(row, second[key]) for key, row in first.items()]


def check_table(name, actual, expected, keys):
    """Compare text exactly and numbers within the shared tolerance."""
    for row, reference in matched(actual, expected, keys):
        if row.keys() != reference.keys():
            raise ValueError(f"{name} has different columns")
        for column, value in row.items():
            if str(value) == str(reference[column]):
                continue
            try:
                equal = close(float(value), float(reference[column]))
            except ValueError:
                equal = False
            if not equal:
                raise ValueError(f"{name}: {column} is {value}, expected {reference[column]} "
                                 f"for {[row[key] for key in keys]}")


def check_directory(directory, expected=None):
    """Verify SHA256SUMS and, when given, the exact set of files it covers."""
    listed = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        listed[name] = checksum
        if digest(directory / name) != checksum:
            raise ValueError(f"Checksum mismatch: {directory / name}")
    if expected is not None and set(listed) != set(expected):
        raise ValueError(f"Unexpected entries in {directory / 'SHA256SUMS'}")
    return listed


def load_frozen():
    """Verify the frozen package and return its sample ledger."""
    if digest(FROZEN / "SHA256SUMS") != FROZEN_SUMS_SHA256:
        raise ValueError(f"{FROZEN / 'SHA256SUMS'} differs from the published v1-fp16 list")
    check_directory(FROZEN)
    ledgers = read_jsonl(FROZEN / "samples.jsonl")
    by_id = {(item["sample_size"], item["subset_id"]): item for item in ledgers}
    if len(ledgers) != SUBSETS or len(by_id) != SUBSETS:
        raise ValueError(f"Expected {SUBSETS} unique subsets")
    for item in ledgers:
        if item["experiment"] == "C":
            # Replays every position, removed ID, and source ID from the clean baseline.
            base = by_id[item["sample_size"], item["baseline_id"]]
            validate_pair(base["samples"], item["samples"], item["replacements"])
    return ledgers


def frozen_inputs():
    return {(FROZEN / name).as_posix(): digest(FROZEN / name)
            for name in ("SHA256SUMS", "samples.jsonl", "scores.csv", "run.json")}


def official_run(key):
    """Return the committed encoding record for one model."""
    try:
        record = read_json(FULL_RUN)["runs"][key]
    except (OSError, KeyError) as error:
        raise ValueError(f"No committed encoding record for {key} in {FULL_RUN}") from error
    changed = [name for name, value in MODELS[key].items() if record["settings"].get(name) != value]
    if changed or record["input_sha256"]["clean_corpus_jsonl"] != CORPUS_SHA256:
        raise ValueError(f"The committed {key} record used different settings or text: {changed}")
    return record


def load_fp32(key, ids):
    """Load one FP32 cache after matching it to the committed encoding record."""
    official = official_run(key)
    directory = FP32 / key
    try:
        local = read_json(directory / "run.json")
    except OSError as error:
        raise ValueError(f"Cannot read the {key} cache in {directory}") from error
    for name in ("settings", "environment", "source_commit", "rows", "input_sha256",
                 "ids_sha256", "vectors_sha256"):
        if name not in official or local.get(name) != official[name]:
            raise ValueError(f"{directory / 'run.json'} differs from {FULL_RUN} in {name}")
    return verify_model(directory, ids, MODELS[key]["dimension"]), {
        "ids_sha256": official["ids_sha256"], "vectors_sha256": official["vectors_sha256"]}


def fit_tfidf(rows):
    return TfidfVectorizer(**TFIDF, dtype=np.float64).fit_transform([row["text"] for row in rows])


def score_subsets(ledgers, representation, index, matrix):
    scores = []
    for item in ledgers:
        metadata = {**{key: item[key] for key in SCORE_FIELDS[:6]},
                    "baseline_id": item["baseline_id"] or ""}
        values = diversity_scores(matrix[positions(item["samples"], index)])
        scores.extend({**metadata, "representation": representation, "metric": metric,
                       "score": values[metric]} for metric in METRICS)
    return scores


def check_scores(scores, ledgers, representations):
    """Check coverage, metadata, and range, and return rows with numeric types."""
    items = {(str(item["sample_size"]), item["subset_id"]): item for item in ledgers}
    expected = {(*key, representation, metric) for key in items
                for representation in representations for metric in METRICS}
    if by_key(scores, SCORE_KEYS).keys() != expected:
        raise ValueError("Incomplete or unexpected score coverage")
    typed = []
    for row in scores:
        item = items[str(row["sample_size"]), row["subset_id"]]
        if any(str(row[key] or "") != str(item[key] or "") for key in ("experiment", "baseline_id")) or (
                int(row["level"]), int(row["repeat"])) != (item["level"], item["repeat"]):
            raise ValueError(f"Score metadata differs from the ledger: {row}")
        value = float(row["score"])
        low, high = ((1 - GRAM_ATOL, item["n"] + GRAM_ATOL) if row["metric"] == "vendi" else (0, 2))
        if not low <= value <= high:
            raise ValueError(f"Nonfinite or out-of-range score: {row}")
        typed.append({**row, "sample_size": item["sample_size"], "level": item["level"],
                      "repeat": item["repeat"], "baseline_id": item["baseline_id"] or "",
                      "score": value})
    return typed


def sign(value):
    if np.isnan(value):
        return "undefined"
    return "zero" if abs(value) <= PAIR_ATOL else "positive" if value > 0 else "negative"


def compare_table(name, frozen, current):
    """List frozen and FP32 statistics side by side. Changes are FP32 minus frozen."""
    result = []
    for new, old in matched(current, frozen, TABLE_KEYS[name]):
        row = {key: new[key] for key in TABLE_KEYS[name]}
        for column in COMPARED_VALUES[name]:
            before, after = float(old[column]), float(new[column])
            row.update({f"{column}_frozen": before, f"{column}_fp32": after,
                        f"{column}_change": after - before})
            if name in TREND_TABLES:
                row.update(sign_frozen=sign(before), sign_fp32=sign(after),
                           same_sign=sign(before) == sign(after))
        result.append(row)
    return result


def compare_scores(frozen, current):
    groups = defaultdict(list)
    for new, old in matched(current, frozen, SCORE_KEYS):
        groups[tuple(new[key] for key in PAIR_GROUP)].append((float(old["score"]), float(new["score"])))
    result = []
    for key, values in groups.items():
        before, after = np.array(values).T
        change = after - before
        result.append({**dict(zip(PAIR_GROUP, key)), "count": len(values),
                       "within_tolerance": sum(close(b, a) for a, b in values),
                       "mean_change": float(change.mean()),
                       "mean_absolute_change": float(np.abs(change).mean()),
                       "max_absolute_change": float(np.abs(change).max())})
    return result


def compare_directions(frozen, current):
    pairs, groups = [], defaultdict(list)
    for new, old in matched(current, frozen, SCORE_KEYS):
        pair = {key: new[key] for key in ("sample_size", "subset_id", "level", "repeat",
                                          "baseline_id", "representation", "metric")}
        pair.update(delta_frozen=float(old["delta"]), delta_fp32=float(new["delta"]),
                    direction_frozen=old["direction"], direction_fp32=new["direction"],
                    same_direction=old["direction"] == new["direction"])
        pairs.append(pair)
        for level in (new["level"], "all"):
            groups[(*(new[key] for key in PAIR_GROUP), level)].append(pair)
    summary = []
    for key, group in groups.items():
        row = {**dict(zip((*PAIR_GROUP, "level"), key)), "count": len(group),
               "same_direction": sum(pair["same_direction"] for pair in group)}
        row["agreement"] = row["same_direction"] / len(group)
        for flow in ("frozen", "fp32"):
            counts = Counter(pair[f"direction_{flow}"] for pair in group)
            row.update({f"{direction}_{flow}": counts[direction]
                        for direction in ("decreased", "tied", "increased")})
        summary.append(row)
    return pairs, summary


def build_tables(scores, directory):
    """Derive every statistics and comparison table from the per-subset scores."""
    summarize(scores, directory)
    validate_tables(directory, METHODS)
    for name in COMPARED_VALUES:
        write_csv(directory / f"{name}_comparison.csv",
                  compare_table(name, read_csv(FROZEN / f"{name}.csv"),
                                read_csv(directory / f"{name}.csv")))
    write_csv(directory / "score_changes.csv", compare_scores(read_csv(FROZEN / "scores.csv"), scores))
    pairs, summary = compare_directions(read_csv(FROZEN / "paired_differences.csv"),
                                        read_csv(directory / "paired_differences.csv"))
    write_csv(directory / "direction_comparison.csv", pairs)
    write_csv(directory / "direction_summary.csv", summary)


def table_keys(name):
    if name == "score_changes":
        return PAIR_GROUP
    if name == "direction_comparison":
        return SCORE_KEYS
    if name == "direction_summary":
        return TABLE_KEYS["paired_summary"]
    return TABLE_KEYS[name.removesuffix("_comparison")]


def only_tfidf(rows):
    return [row for row in rows if row["representation"] == "tfidf"]


def check_tfidf(scores, reference):
    """TF-IDF does not depend on the encoder, so its scores must match the reference."""
    check_table("TF-IDF scores", only_tfidf(scores), only_tfidf(read_csv(reference / "scores.csv")),
                SCORE_KEYS)


def start_run(module):
    commit = require_clean_checkout()
    for name in ("course", module):
        git("ls-files", "--error-unmatch", f"diversity/followup/{name}.py")
    return {"started_utc": datetime.now(timezone.utc).isoformat(), "git_commit": commit,
            "command": shlex.join(["python", "-m", f"diversity.followup.{module}", *sys.argv[1:]]),
            "seed": None, "seed_note": SEED_NOTE,
            "environment": {**software(), "logical_cpus": os.cpu_count()}}


def run():
    record = start_run("course")
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists and will not be overwritten")
    started = perf_counter()
    ledgers = load_frozen()
    rows = load_corpus()
    sizes = verify_ledgers(ledgers, rows)
    ids = ordered_ids(rows)
    for key in CACHE_KEYS.values():
        official_run(key)  # Fail before the long computation if a record is missing.
    seconds = {"load_and_validate": perf_counter() - started}

    scores, vectors = [], {}
    for representation in METHODS:
        before = perf_counter()
        if representation == "tfidf":
            matrix, order = fit_tfidf(rows), [row["id"] for row in rows]
        else:
            key = CACHE_KEYS[representation]
            matrix, vectors[key] = load_fp32(key, ids)
            order = ids
        index = {sample_id: i for i, sample_id in enumerate(order)}
        scores.extend(score_subsets(ledgers, representation, index, matrix))
        del matrix
        if representation == "tfidf":
            check_tfidf(scores, FROZEN)
        seconds[representation] = perf_counter() - before
        print(f"{representation}: {len(ledgers)} subsets, {seconds[representation]:.1f} s", flush=True)

    before = perf_counter()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".course-", dir=OUTPUT.parent) as directory:
        staging = Path(directory)
        write_csv(staging / "scores.csv", scores)
        build_tables(check_scores(read_csv(staging / "scores.csv"), ledgers, METHODS), staging)
        load_frozen()  # The frozen package must be unchanged after the run.
        seconds.update(write_and_summarize=perf_counter() - before, total=perf_counter() - started)
        write_json(staging / "run.json", {
            "stage": "frozen 780 subsets rescored with FP32 vectors", **record,
            "input_sha256": {**input_sha256(), **frozen_inputs(), FULL_RUN.as_posix(): digest(FULL_RUN)},
            "vectors": vectors,
            "settings": {"representations": list(METHODS), "cache_keys": CACHE_KEYS,
                         "metrics": list(METRICS), "tfidf": TFIDF, "gram_atol": GRAM_ATOL,
                         "eigenvalue_atol": EIGENVALUE_ATOL, "pair_atol": PAIR_ATOL,
                         "pair_rtol": PAIR_RTOL},
            "subsets_by_size": sizes, "scores": len(scores),
            "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(OUTPUT)
    report(OUTPUT)
    print(f"Saved {len(scores)} scores to {OUTPUT}")


def report(directory):
    print("Pairs with the same direction in the frozen and FP32 results")
    for row in read_csv(directory / "direction_summary.csv"):
        if row["level"] == "all":
            print(f"  n={row['sample_size']} {row['representation']:<7} {row['metric']:<16} "
                  f"{row['same_direction']}/{row['count']}, increased "
                  f"{row['increased_frozen']} -> {row['increased_fp32']}")


def check_inputs(record):
    """Check that a result was built from the inputs committed in this checkout."""
    expected = {**frozen_inputs(), FULL_RUN.as_posix(): digest(FULL_RUN)}
    changed = [name for name, value in expected.items() if record["input_sha256"].get(name) != value]
    if changed or record["input_sha256"]["clean_corpus_jsonl"] != CORPUS_SHA256:
        raise ValueError(f"The result was built from different inputs: {changed}")


def verify():
    """Rebuild every table from the committed scores. No vectors are read and no result is written."""
    ledgers = load_frozen()
    check_directory(OUTPUT, FILES)
    record = read_json(OUTPUT / "run.json")
    check_inputs(record)
    for key in CACHE_KEYS.values():
        official = official_run(key)
        if record["vectors"][key] != {name: official[name] for name in ("ids_sha256", "vectors_sha256")}:
            raise ValueError(f"The {key} vectors differ from the committed encoding record")
    scores = check_scores(read_csv(OUTPUT / "scores.csv"), ledgers, METHODS)
    check_tfidf(scores, FROZEN)
    with TemporaryDirectory() as directory:
        rebuilt = Path(directory)
        build_tables(scores, rebuilt)
        for name in TABLES:
            check_table(name, read_csv(rebuilt / f"{name}.csv"), read_csv(OUTPUT / f"{name}.csv"),
                        table_keys(name))
    report(OUTPUT)
    print(f"Verified {len(scores)} scores and {len(TABLES)} tables from {len(ledgers)} subsets")


def verify_tfidf():
    """Recompute the TF-IDF scores and statistics from the raw CLINC150 files."""
    ledgers = load_frozen()
    rows = load_corpus()
    verify_ledgers(ledgers, rows)
    index = {row["id"]: i for i, row in enumerate(rows)}
    scores = check_scores(score_subsets(ledgers, "tfidf", index, fit_tfidf(rows)), ledgers, ("tfidf",))
    references = [FROZEN]
    if OUTPUT.exists():
        check_directory(OUTPUT, FILES)
        references.append(OUTPUT)
    with TemporaryDirectory() as directory:
        rebuilt = Path(directory)
        summarize(scores, rebuilt)
        for reference in references:
            check_tfidf(scores, reference)
            for name, keys in TABLE_KEYS.items():
                check_table(name, read_csv(rebuilt / f"{name}.csv"),
                            only_tfidf(read_csv(reference / f"{name}.csv")), keys)
            print(f"TF-IDF: {len(scores)} scores and {len(TABLE_KEYS)} tables match {reference}")
    if OUTPUT not in references:
        print(f"{OUTPUT} does not exist yet, so only the frozen results were compared")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true",
                       help="rebuild the statistics from the committed scores without vectors")
    modes.add_argument("--tfidf-only", action="store_true",
                       help="recompute TF-IDF from the raw data and compare without saving")
    arguments = parser.parse_args()
    if arguments.verify:
        verify()
    elif arguments.tfidf_only:
        verify_tfidf()
    else:
        run()


if __name__ == "__main__":
    main()
