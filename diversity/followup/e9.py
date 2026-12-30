"""E9: score prefixes of the Qwen vectors on the frozen C subsets in both encoding flows."""

import argparse
from collections import Counter, defaultdict
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..analysis import paired_change
from ..data import read_json, write_json
from ..extension import read_csv
from ..extension_models import VECTOR_CACHE, load_model_vectors, peak_rss
from ..settings import GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import digest
from . import core
from .encode import CORPUS_SHA256, MODELS, input_sha256, load_corpus, write_checksums
from .full import ordered_ids

OUTPUT = Path("outputs/followup/E9")
FLOWS = {"frozen": core.FROZEN, "fp32": core.OUTPUT}
# The committed E9 record lists the core results under their directory name before the rename.
LEGACY_SUMS = "outputs/followup/course/SHA256SUMS"
# Representation names follow the frozen tables, where "qwen" is Qwen3-Embedding-0.6B.
DIMENSIONS = {"qwen": (128, 256, 512, 1024), "qwen4b": (128, 256, 512, 1024, 2048, 2560)}
FROZEN_CACHES = {"qwen": "qwen06b-mps", "qwen4b": "qwen4b-cuda"}
DIRECTIONS = ("decreased", "tied", "increased")
METHOD = ("flow", "representation", "dimension")
SUBSET = ("sample_size", "subset_id")
TABLE_KEYS = {
    "paired_differences": (*METHOD, *SUBSET),
    "summary": METHOD,
    "summary_by_condition": (*METHOD, "sample_size", "level"),
    "flow_comparison": ("representation", "dimension"),
}
FILES = {"scores.csv", "run.json", *(f"{name}.csv" for name in TABLE_KEYS)}
PAIRS = 180


def prefix(vectors, d):
    """Return the first d dimensions as new Float64 rows of unit length."""
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or not len(vectors):
        raise ValueError(f"Expected a non-empty two-dimensional array, got shape {vectors.shape}")
    if isinstance(d, bool) or not isinstance(d, Integral) or not 0 < d <= vectors.shape[1]:
        raise ValueError(f"Expected 1 to {vectors.shape[1]} dimensions, got {d!r}")
    if not np.isfinite(vectors).all():
        raise ValueError("Vectors contain non-finite values")
    values = vectors[:, :d].astype(np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError(f"The first {d} dimensions contain zero or non-finite rows")
    return values / norms


def pairwise(vectors):
    """Return the mean cosine distance over i < j, using the squared norm of the row sum.

    The sum of all entries of the Gram matrix equals that squared norm, so this matches
    the pairwise score in diversity.metrics without building the matrix.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) < 2:
        raise ValueError("Expected at least two vectors in a two-dimensional array")
    squared = np.einsum("ij,ij->i", vectors, vectors)
    if not np.allclose(squared, 1, rtol=0, atol=GRAM_ATOL):
        raise ValueError("Expected finite rows of unit length")
    total = vectors.sum(axis=0)
    n = len(vectors)
    distance = 1 - (total @ total - squared.sum()) / (n * (n - 1))
    return float(np.clip(distance, 0, 2))  # Rounding can leave a distance just outside its range.


def load_frozen_vectors(representation):
    matrix, manifest = load_model_vectors(VECTOR_CACHE / FROZEN_CACHES[representation])
    published = read_json(core.FROZEN / "run.json")["representations"][representation]
    settings, expected = manifest["settings"], MODELS[core.CACHE_KEYS[representation]]
    if (manifest["sha256"] != published["sha256"] or settings["eligible_sha256"] != CORPUS_SHA256
            or any(settings[name] != expected[name] for name in ("model", "revision", "dimension"))):
        raise ValueError(f"The frozen {representation} cache differs from the published run")
    return matrix, manifest["sha256"]


def score_subsets(ledgers, flow, representation, index, matrix):
    scores = []
    for item in ledgers:
        vectors = matrix[core.positions(item["samples"], index)]
        for dimension in DIMENSIONS[representation]:
            scores.append({"flow": flow, "representation": representation, "dimension": dimension,
                           **{key: item[key] for key in (*SUBSET, "level", "repeat", "baseline_id")},
                           "score": pairwise(prefix(vectors, dimension))})
    return scores


def check_scores(scores, ledgers):
    """Check coverage, metadata, and range, and return rows with numeric types."""
    items = {(str(item["sample_size"]), item["subset_id"]): item for item in ledgers}
    expected = {(flow, representation, str(dimension), *key) for flow in FLOWS
                for representation, dimensions in DIMENSIONS.items()
                for dimension in dimensions for key in items}
    if core.by_key(scores, (*METHOD, *SUBSET)).keys() != expected:
        raise ValueError("Incomplete or unexpected score coverage")
    typed = []
    for row in scores:
        item = items[str(row["sample_size"]), row["subset_id"]]
        if (int(row["level"]), int(row["repeat"]), row["baseline_id"]) != (
                item["level"], item["repeat"], item["baseline_id"]):
            raise ValueError(f"Score metadata differs from the ledger: {row}")
        value = float(row["score"])
        if not 0 <= value <= 2:
            raise ValueError(f"Nonfinite or out-of-range score: {row}")
        typed.append({**row, "dimension": int(row["dimension"]), "sample_size": item["sample_size"],
                      "level": item["level"], "repeat": item["repeat"], "score": value})
    return typed


def pair_scores(scores):
    by_id = {tuple(row[key] for key in (*METHOD, *SUBSET)): row["score"] for row in scores}
    pairs = []
    for row in scores:
        if row["level"] == 0:
            continue
        clean = by_id[(*(row[key] for key in METHOD), row["sample_size"], row["baseline_id"])]
        delta, direction = paired_change(clean, row["score"])
        pairs.append({**row, "baseline_score": clean, "delta": delta, "direction": direction})
    return pairs


def summarize_pairs(pairs, keys):
    groups = defaultdict(list)
    for pair in pairs:
        groups[tuple(pair[key] for key in keys)].append(pair)
    result = []
    for key, group in groups.items():
        counts = Counter(pair["direction"] for pair in group)
        deltas = [pair["delta"] for pair in group]
        result.append({**dict(zip(keys, key)), "count": len(group),
                       **{direction: counts[direction] for direction in DIRECTIONS},
                       "increased_rate": counts["increased"] / len(group),
                       "mean_delta": float(np.mean(deltas)),
                       "std_delta": float(np.std(deltas, ddof=1))})
    return result


def compare_flows(pairs):
    """Compare the two flows pair by pair at each dimension."""
    keys = ("representation", "dimension", *SUBSET)
    frozen, fp32 = ([pair for pair in pairs if pair["flow"] == flow] for flow in FLOWS)
    groups = defaultdict(list)
    for old, new in core.matched(frozen, fp32, keys):
        groups[old["representation"], old["dimension"]].append((old, new))
    result = []
    for (representation, dimension), group in groups.items():
        up = [(old["direction"] == "increased", new["direction"] == "increased") for old, new in group]
        same = sum(old["direction"] == new["direction"] for old, new in group)
        before, after = (sum(values) for values in zip(*up))
        result.append({
            "representation": representation, "dimension": dimension, "count": len(group),
            "same_direction": same, "agreement": same / len(group),
            "increased_frozen": before, "increased_fp32": after,
            "only_frozen_increased": up.count((True, False)),
            "only_fp32_increased": up.count((False, True)),
            "increased_rate_frozen": before / len(group), "increased_rate_fp32": after / len(group),
            "increased_rate_change": (after - before) / len(group),
            "mean_delta_change": float(np.mean([new["delta"] - old["delta"] for old, new in group]))})
    return result


def build_tables(scores):
    pairs = pair_scores(scores)
    tables = {"paired_differences": pairs,
              **{name: summarize_pairs(pairs, TABLE_KEYS[name])
                 for name in ("summary", "summary_by_condition")},
              "flow_comparison": compare_flows(pairs)}
    if any(row["count"] != PAIRS for row in (*tables["summary"], *tables["flow_comparison"])):
        raise ValueError(f"Every dimension must have {PAIRS} pairs")
    return tables


def check_full_dimension(scores, pairs):
    """The full dimension must reproduce each flow's stored pairwise scores and directions."""
    checked = 0
    for flow, directory in FLOWS.items():
        for name, rows, columns in (("scores", scores, ("score",)),
                                    ("paired_differences", pairs, ("score", "delta", "direction"))):
            keys = ("representation", *SUBSET)
            subset_ids = {row["subset_id"] for row in rows}
            full = [{key: row[key] for key in (*keys, *columns)} for row in rows
                    if row["flow"] == flow and row["dimension"] == DIMENSIONS[row["representation"]][-1]]
            stored = [{key: row[key] for key in (*keys, *columns)}
                      for row in read_csv(directory / f"{name}.csv")
                      if row["metric"] == "pairwise" and row["representation"] in DIMENSIONS
                      and row["subset_id"] in subset_ids]
            core.check_table(f"{flow} full-dimension {name}", full, stored, keys)
            checked += len(full)
    return checked


def pollution_ledgers():
    ledgers = [item for item in core.load_frozen() if item["experiment"] == "C"]
    if sum(item["level"] != 0 for item in ledgers) != PAIRS:
        raise ValueError(f"Expected {PAIRS} polluted subsets")
    return ledgers


def run():
    record = core.start_run("e9")
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists and will not be overwritten")
    started = perf_counter()
    ledgers = pollution_ledgers()
    core.check_directory(core.OUTPUT, core.FILES)
    core.check_inputs(read_json(core.OUTPUT / "run.json"))
    rows = load_corpus()
    ids = ordered_ids(rows)
    # The frozen caches follow the clean corpus order. The FP32 caches follow ordered_ids.
    indices = {flow: {sample_id: i for i, sample_id in enumerate(order)}
               for flow, order in (("frozen", [row["id"] for row in rows]), ("fp32", ids))}
    seconds = {"load_and_validate": perf_counter() - started}

    scores, vectors = [], {flow: {} for flow in FLOWS}
    for flow in FLOWS:
        for representation in DIMENSIONS:
            before = perf_counter()
            if flow == "frozen":
                matrix, vectors[flow][representation] = load_frozen_vectors(representation)
            else:
                matrix, hashes = core.load_fp32(core.CACHE_KEYS[representation], ids)
                vectors[flow][representation] = hashes["vectors_sha256"]
            scores.extend(score_subsets(ledgers, flow, representation, indices[flow], matrix))
            del matrix
            seconds[f"{flow}_{representation}"] = perf_counter() - before
            print(f"{flow} {representation}: {len(ledgers)} subsets, "
                  f"{seconds[f'{flow}_{representation}']:.1f} s", flush=True)

    with TemporaryDirectory(prefix=".E9-", dir=OUTPUT.parent) as directory:
        staging = Path(directory)
        core.write_csv(staging / "scores.csv", scores)
        scores = check_scores(read_csv(staging / "scores.csv"), ledgers)
        tables = build_tables(scores)
        checked = check_full_dimension(scores, tables["paired_differences"])
        for name, table in tables.items():
            core.write_csv(staging / f"{name}.csv", table)
        core.load_frozen()  # The frozen package must be unchanged after the run.
        seconds["total"] = perf_counter() - started
        sums = core.OUTPUT / "SHA256SUMS"
        write_json(staging / "run.json", {
            "stage": "E9 Qwen dimension prefixes on the frozen C subsets", **record,
            "input_sha256": {**input_sha256(), **core.frozen_inputs(),
                             core.FULL_RUN.as_posix(): digest(core.FULL_RUN),
                             sums.as_posix(): digest(sums)},
            "vectors_sha256": vectors,
            "settings": {"dimensions": DIMENSIONS, "normalization": "float64 L2 after truncation",
                         "metric": "pairwise, from the squared norm of the row sum",
                         "gram_atol": GRAM_ATOL, "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL},
            "subsets": len(ledgers), "pairs_per_dimension": PAIRS, "scores": len(scores),
            "full_dimension_rows_checked": checked,
            "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(OUTPUT)
    report(tables["flow_comparison"])
    print(f"Saved {len(scores)} scores to {OUTPUT}")


def report(rows):
    print(f"Pairs whose mean pairwise distance increased, out of {PAIRS}")
    for row in rows:
        print(f"  {row['representation']:<7} {row['dimension']:>4} dimensions: "
              f"frozen {row['increased_frozen']}, FP32 {row['increased_fp32']}, "
              f"same direction {row['same_direction']}")


def verify():
    """Rebuild every table from the committed scores. No vectors are read and no result is written."""
    ledgers = pollution_ledgers()
    core.check_directory(core.OUTPUT, core.FILES)
    core.check_directory(OUTPUT, FILES)
    record = read_json(OUTPUT / "run.json")
    core.check_inputs(record)
    sums = core.OUTPUT / "SHA256SUMS"
    recorded = record["input_sha256"]
    if recorded.get(sums.as_posix(), recorded.get(LEGACY_SUMS)) != digest(sums):
        raise ValueError(f"E9 was built from a different version of {core.OUTPUT}")
    published = read_json(core.FROZEN / "run.json")["representations"]
    for representation in DIMENSIONS:
        official = core.official_run(core.CACHE_KEYS[representation])
        if (record["vectors_sha256"]["frozen"][representation] != published[representation]["sha256"]
                or record["vectors_sha256"]["fp32"][representation] != official["vectors_sha256"]):
            raise ValueError(f"The {representation} vectors differ from the committed records")
    scores = check_scores(read_csv(OUTPUT / "scores.csv"), ledgers)
    tables = build_tables(scores)
    checked = check_full_dimension(scores, tables["paired_differences"])
    for name, table in tables.items():
        core.check_table(name, table, read_csv(OUTPUT / f"{name}.csv"), TABLE_KEYS[name])
    report(tables["flow_comparison"])
    print(f"Verified {len(scores)} scores and {len(tables)} tables, "
          f"{checked} full-dimension rows match both flows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="rebuild the statistics from the committed scores without vectors")
    if parser.parse_args().verify:
        verify()
    else:
        run()


if __name__ == "__main__":
    main()
