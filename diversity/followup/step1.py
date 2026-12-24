"""Step 1: new CLINC150 bases, exact duplicates at three rates and three source counts.

sample  draws the bases and copy positions and saves them for review and commit.
score   requires the committed, unchanged samples, scores them with TF-IDF and the four FP32
        caches, raw and centered, and derives the P1, P2 and E4 tables.
verify  replays the sampling from the raw CLINC150 files and rebuilds every pair and table
        from the stored scores. No vector cache is read.
"""

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from ..analysis import paired_change
from ..data import read_json, read_jsonl, write_json, write_jsonl
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..sampling import draw, sampling_pool, validate_subset
from ..settings import EIGENVALUE_ATOL, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import TFIDF, digest
from . import course
from .encode import CORPUS_SHA256, git, input_sha256, load_corpus, write_checksums
from .explore import KINDS, METRICS, center, copies, corpus_mean, dense, measure
from .full import ordered_ids

ROOT = Path("outputs/followup/step1")
SAMPLES = ROOT / "samples"
RESULTS = ROOT / "results"
MODULE = "diversity/followup/step1.py"
TESTS = "tests/test_step1.py"

SIZES = (300, 600)
BASES = 100  # Per sample size.
CLASSES = 10  # Ten domains, one intent each.
RATES = (10, 30, 50)  # Percent of each class replaced, rate index j = 0, 1, 2.
VARIANTS = ("uniform", "3", "1")  # Copy sources per class: m (one copy each), 3, or 1.
CONCENTRATED = VARIANTS[1:]

SAMPLE_SEED = 200_000  # + t
VARIANT_SEED = 210_000  # + 3t + j
INTERVAL_SEED = 280_000  # + size index; the pooled uniform interval uses + 2.
DRAWS = 10_000
POOLED_SEED = INTERVAL_SEED + len(SIZES)

SEED_NOTE = (
    "Bases t = 0..199: t = 100 * size index + base_id, n=300 first. "
    "sampling.draw(pool, (10, 1, n/10), 200000 + t) on the clean corpus in its cleaning order. "
    "For rate index j, default_rng(210000 + 3t + j) calls permutation(b) once per class in "
    "drawn order; the first m positions are replaced by the next m, 3 or 1 positions in rotation. "
    "Intervals resample bases with default_rng(280000 + size index).integers(0, 100, "
    "(10000, 1, 100)), shared by every row of that size, and default_rng(280002).integers("
    "0, 100, (10000, 2, 100)) for the uniform P1 pooled over sizes and rates.")
SEEDS = {"sampling": [SAMPLE_SEED, SAMPLE_SEED + len(SIZES) * BASES - 1],
         "replacement": [VARIANT_SEED, VARIANT_SEED + len(RATES) * len(SIZES) * BASES - 1],
         "interval": [INTERVAL_SEED, POOLED_SEED]}

SAMPLE_FILES = {"run.json", "bases.jsonl", "variants.jsonl"}
TABLE_KEYS = {
    "p1": ("sample_size", "rate", "variant", "representation", "kind", "metric"),
    "p1_pooled": ("variant", "representation", "kind", "metric"),
    "p2": ("sample_size", "rate", "variant", "representation", "kind", "metric"),
    "e4": ("sample_size", "rate", "variant", "representation", "kind"),
}
RESULT_FILES = {"run.json", "scores.csv", *(f"{name}.csv" for name in TABLE_KEYS)}
SCORE_KEYS = ("representation", "kind", "t", "rate", "variant")
EXTRA = ("lambda_max", "mean_norm2")
TEXT = {"representation", "kind", "variant"}
WHOLE = {"t", "sample_size", "base_id", "rate"}


# Pure functions with independent tests

def variants(b, m, seed):
    """Return the global zero-based source index of every position for each variant.

    default_rng(seed) draws one permutation of b positions per class, in class order.
    The first m positions of each permutation are replaced, and the next m, 3 or 1
    positions are copied in rotation.
    """
    for name, value in (("b", b), ("m", m), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    if b < 2 or m < 3 or 2 * m > b or seed < 0:
        raise ValueError(f"Cannot replace {m} of {b} sentences per class from m, 3 and 1 sources")
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(b) for _ in range(CLASSES)]
    return {name: np.concatenate([c * b + copies(perm, m, k) for c, perm in enumerate(permutations)])
            for name, k in zip(VARIANTS, (m, 3, 1), strict=True)}


def compare(clean, dirty):
    """Return the drop (clean minus dirty) and up, tie or down under the shared tolerance."""
    drop, direction = paired_change(clean, dirty)
    return drop, {"increased": "up", "tied": "tie", "decreased": "down"}[direction]


def agreement(x, y):
    """Return the share of pairs where both indicators agree and Cohen's kappa."""
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or x.shape != y.shape or not len(x) or x.dtype != bool or y.dtype != bool:
        raise ValueError("Expected two non-empty boolean arrays of the same length")
    a, b = x.mean(), y.mean()
    observed = float((x == y).mean())
    chance = float(a * b + (1 - a) * (1 - b))
    return observed, np.nan if chance == 1 else (observed - chance) / (1 - chance)


@lru_cache(maxsize=None)
def _draws(seed, strata, bases):
    chosen = np.random.default_rng(seed).integers(0, bases, size=(DRAWS, strata, bases))
    chosen.flags.writeable = False
    return chosen


def interval(values, seed):
    """Resample bases within each stratum and return the 2.5 and 97.5 percentiles of the mean.

    values has one row per stratum and one column per base. default_rng(seed).integers(0,
    bases, (10000, strata, bases)) picks the bases.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a non-empty finite strata x bases matrix")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    strata, bases = values.shape
    chosen = _draws(int(seed), strata, bases)
    means = sum(values[s][chosen[:, s, :]].sum(axis=1) for s in range(strata)) / values.size
    low, high = np.percentile(means, (2.5, 97.5))
    return float(low), float(high)


# Sampling records

def plan():
    """Yield (t, sample_size, size index, base_id) for every base."""
    for size_index, n in enumerate(SIZES):
        for base_id in range(BASES):
            yield size_index * BASES + base_id, n, size_index, base_id


def replaced(b, rate):
    if b * rate % 100:
        raise ValueError(f"{rate}% of {b} is not a whole number")
    return b * rate // 100


def build_records(rows):
    """Draw every base and its copy positions from the clean corpus."""
    bases, records = [], []
    for t, n, _, base_id in plan():
        b = n // CLASSES
        condition = (CLASSES, 1, b)
        subset = draw(sampling_pool(rows, b), condition, SAMPLE_SEED + t)
        validate_subset(subset, condition)
        bases.append({"t": t, "sample_size": n, "base_id": base_id, "seed": SAMPLE_SEED + t,
                      "condition": list(condition),
                      "samples": [{key: row[key] for key in ("id", "intent", "domain")}
                                  for row in subset]})
        for j, rate in enumerate(RATES):
            m, seed = replaced(b, rate), VARIANT_SEED + 3 * t + j
            rng = np.random.default_rng(seed)
            permutations = [rng.permutation(b).tolist() for _ in range(CLASSES)]
            sources = {name: value.tolist() for name, value in variants(b, m, seed).items()}
            records.append({"t": t, "sample_size": n, "base_id": base_id, "rate": rate,
                            "rate_index": j, "seed": seed, "replaced_per_intent": m,
                            "permutations": permutations, "sources": sources,
                            "identical_to_uniform": [name for name in CONCENTRATED
                                                     if sources[name] == sources["uniform"]]})
    return bases, records


def check_records(bases, records, rows):
    """Check coverage, labels, class balance and the matching of the three variants."""
    corpus = {row["id"]: row for row in rows}
    expected = list(plan())
    if [(item["t"], item["sample_size"], item["base_id"]) for item in bases] != [
            (t, n, base_id) for t, n, _, base_id in expected]:
        raise ValueError("Bases do not cover t = 0..199 in order")
    if [(item["t"], item["rate"]) for item in records] != [
            (t, rate) for t, *_ in expected for rate in RATES]:
        raise ValueError("Variants do not cover every base and rate in order")
    by_t = {item["t"]: item for item in bases}
    for item in bases:
        n, b = item["sample_size"], item["sample_size"] // CLASSES
        try:
            subset = [corpus[sample["id"]] for sample in item["samples"]]
        except KeyError as error:
            raise ValueError(f"Base {item['t']} has an ID outside the clean corpus: {error}") from error
        if any(any(saved[key] != row[key] for key in ("intent", "domain"))
               for saved, row in zip(item["samples"], subset, strict=True)):
            raise ValueError(f"Base {item['t']} labels differ from the clean corpus")
        validate_subset(subset, (CLASSES, 1, b))
        classes = [tuple(row["intent"] for row in subset[start:start + b]) for start in range(0, n, b)]
        if any(len(set(group)) != 1 for group in classes):
            raise ValueError(f"Base {item['t']} classes are not contiguous")
    for record in records:
        n = by_t[record["t"]]["sample_size"]
        b = n // CLASSES
        m = replaced(b, record["rate"])
        if record["replaced_per_intent"] != m or (record["sample_size"], record["base_id"]) != (
                n, by_t[record["t"]]["base_id"]):
            raise ValueError(f"Variant metadata differs for t={record['t']}, rate={record['rate']}")
        sources = {name: np.asarray(record["sources"][name]) for name in VARIANTS}
        if list(record["sources"]) != list(VARIANTS):
            raise ValueError("Unexpected variant keys")
        targets = {name: set(np.flatnonzero(source != np.arange(n)).tolist())
                   for name, source in sources.items()}
        kept = {name: tuple(sorted(set(source.tolist()))) for name, source in sources.items()}
        if len(set(map(frozenset, targets.values()))) != 1 or len(set(kept.values())) != 1:
            raise ValueError("Variants must share replaced positions and distinct sentences")
        for name, k in zip(VARIANTS, (m, 3, 1), strict=True):
            source = sources[name]
            if (len(source) != n or np.any(source // b != np.arange(n) // b)
                    or set(source[list(targets[name])].tolist()) & targets[name]):
                raise ValueError(f"Variant {name} copies across classes or from replaced positions")
            for start in range(0, n, b):
                block = source[start:start + b]
                counts = Counter(block[block != np.arange(start, start + b)].tolist())
                if (sum(counts.values()) != m or len(counts) != k
                        or max(counts.values()) - min(counts.values()) > 1):
                    raise ValueError(f"Variant {name} has unbalanced copies in t={record['t']}")
        if record["identical_to_uniform"] != [name for name in CONCENTRATED
                                              if np.array_equal(sources[name], sources["uniform"])]:
            raise ValueError("identical_to_uniform is inconsistent with the sources")


def read_json_text(value):
    """Return value as it reads back from JSON, so tuples become lists."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def replay(rows):
    """Return freshly drawn records in the stored JSON form."""
    bases, records = build_records(rows)
    check_records(bases, records, rows)
    return read_json_text(bases), read_json_text(records)


def data_inputs():
    hashes = input_sha256()
    return {key: value for key, value in hashes.items() if key != "uv.lock"}


def check_tracked():
    git("ls-files", "--error-unmatch", MODULE, TESTS)


def sample():
    record = course.start_run("step1")
    check_tracked()
    if SAMPLES.exists():
        raise FileExistsError(f"{SAMPLES} already exists and will not be overwritten")
    started = perf_counter()
    rows = load_corpus()  # Checks the corpus checksum.
    bases, records = replay(rows)
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".samples-", dir=SAMPLES.parent) as directory:
        staging = Path(directory)
        write_jsonl(staging / "bases.jsonl", bases)
        write_jsonl(staging / "variants.jsonl", records)
        if (read_jsonl(staging / "bases.jsonl"), read_jsonl(staging / "variants.jsonl")) != (
                bases, records):
            raise ValueError("The saved samples do not read back unchanged")
        write_json(staging / "run.json", {
            "stage": "Step 1 sampling: CLINC150 bases and copy positions", **record,
            "seed": SEEDS, "seed_note": SEED_NOTE,
            "input_sha256": input_sha256(), "settings": sample_settings(),
            "bases": len(bases), "variant_records": len(records),
            "seconds": perf_counter() - started, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(SAMPLES)
    print(f"Saved {len(bases)} bases and {len(records)} variant records to {SAMPLES}. "
          "Commit them before scoring.")


def sample_settings():
    return {"sizes": list(SIZES), "bases_per_size": BASES, "classes": CLASSES,
            "conditions": {str(n): [CLASSES, 1, n // CLASSES] for n in SIZES},
            "rates_percent": list(RATES), "variants": {"uniform": "m", "3": 3, "1": 1},
            "population": "clean CLINC150 corpus in cleaning order"}


def read_samples(rows):
    """Check the stored samples against their checksums, inputs and a fresh replay."""
    course.check_directory(SAMPLES, SAMPLE_FILES)
    stored = read_json(SAMPLES / "run.json")
    changed = [key for key, value in data_inputs().items() if stored["input_sha256"].get(key) != value]
    if changed or stored["input_sha256"]["clean_corpus_jsonl"] != CORPUS_SHA256:
        raise ValueError(f"{SAMPLES} was drawn from different inputs: {changed}")
    if stored["settings"] != sample_settings() or stored["seed"] != SEEDS:
        raise ValueError(f"{SAMPLES} was drawn with different settings or seeds")
    bases, records = read_jsonl(SAMPLES / "bases.jsonl"), read_jsonl(SAMPLES / "variants.jsonl")
    check_records(bases, records, rows)
    if (bases, records) != replay(rows):
        raise ValueError(f"{SAMPLES} differs from a replay of the sampling rules")
    return bases, records


def require_committed_samples():
    """The samples must be committed, unchanged, and reachable from HEAD."""
    listed = set(git("ls-files", "--", SAMPLES.as_posix()).splitlines())
    expected = {(SAMPLES / name).as_posix() for name in (*SAMPLE_FILES, "SHA256SUMS")}
    if listed != expected:
        raise ValueError(f"Commit exactly {sorted(expected)} before scoring")
    if git("status", "--porcelain", "--untracked-files=all", "--", SAMPLES.as_posix()):
        raise ValueError(f"{SAMPLES} has uncommitted or untracked changes")
    commit = git("log", "-1", "--format=%H", "--", SAMPLES.as_posix())
    try:
        git("merge-base", "--is-ancestor", read_json(SAMPLES / "run.json")["git_commit"], "HEAD")
    except CalledProcessError as error:
        raise ValueError(f"The commit that drew {SAMPLES} is not an ancestor of HEAD") from error
    return commit


def samples_inputs():
    return {(SAMPLES / name).as_posix(): digest(SAMPLES / name)
            for name in ("SHA256SUMS", *sorted(SAMPLE_FILES))}


# Scoring

def score_keys(bases):
    """Return the ordered (key, sample_size, base_id) of every score row of one representation."""
    keys = []
    for item in bases:
        for kind in KINDS:
            keys.append(((item["t"], kind, 0, "clean"), item))
            keys.extend(((item["t"], kind, rate, name), item) for rate in RATES for name in VARIANTS)
    return keys


def expected_rows(bases, representations):
    return [{"representation": representation, "kind": kind, "t": t,
             "sample_size": item["sample_size"], "base_id": item["base_id"],
             "rate": rate, "variant": name}
            for representation in representations
            for (t, kind, rate, name), item in score_keys(bases)]


def score_representation(representation, matrix, index, bases, records):
    by_base = {(record["t"], record["rate"]): record for record in records}
    mean = corpus_mean(matrix)
    result = []
    for item in bases:
        X = dense(matrix, course.positions(item["samples"], index))
        for kind, vectors in zip(KINDS, (X, center(X, mean)), strict=True):
            result.append(measure(vectors))
            for rate in RATES:
                sources = by_base[item["t"], rate]["sources"]
                result.extend(measure(vectors[sources[name]]) for name in VARIANTS)
    keys = expected_rows(bases, (representation,))
    return [{**key, **values} for key, values in zip(keys, result, strict=True)]


def read_scores(path):
    return [{key: value if key in TEXT else int(value) if key in WHOLE else float(value)
             for key, value in row.items()} for row in read_csv(path)]


def check_scores(scores, bases, records, representations=METHODS):
    """Check coverage and order, ranges, and the identities between the stored values."""
    expected = expected_rows(bases, representations)
    if not scores or [{key: row[key] for key in expected[0]} for row in scores] != expected:
        raise ValueError("Scores do not cover every base, rate and variant in order")
    for row in scores:
        n = row["sample_size"]
        values = [row[name] for name in (*METRICS, *EXTRA)]
        if not (np.isfinite(values).all()
                and all(0 <= row[name] <= 2 for name in ("pairwise", "nearest_neighbor"))
                and all(1 - GRAM_ATOL <= row[name] <= n + GRAM_ATOL for name in ("vendi", "q2", "qinf"))
                and course.close(row["qinf"] * row["lambda_max"], 1)
                and course.close(row["pairwise"], (1 - row["mean_norm2"]) * n / (n - 1))
                and row["mean_norm2"] <= row["lambda_max"] + EIGENVALUE_ATOL):
            raise ValueError(f"Inconsistent or out-of-range scores: {row}")
    identical = {(record["t"], record["rate"], name) for record in records
                 for name in record["identical_to_uniform"]}
    table = {tuple(row[key] for key in SCORE_KEYS): row for row in scores}
    for representation in representations:
        for kind in KINDS:
            for t, rate, name in identical:
                first, second = (table[representation, kind, t, rate, variant]
                                 for variant in ("uniform", name))
                if any(first[metric] != second[metric] for metric in (*METRICS, *EXTRA)):
                    raise ValueError(f"Identical variants scored differently: {first}, {second}")
    return len(identical)


def load_matrix(representation, rows, ids):
    """Return (matrix, row index, vector hashes). TF-IDF stays sparse."""
    if representation == "tfidf":
        return course.fit_tfidf(rows), {row["id"]: i for i, row in enumerate(rows)}, None
    key = course.CACHE_KEYS[representation]
    matrix, hashes = course.load_fp32(key, ids)  # Checks IDs, order, hashes and unit rows.
    return matrix, {sample_id: i for i, sample_id in enumerate(ids)}, hashes


def score():
    record = course.start_run("step1")
    check_tracked()
    samples_commit = require_committed_samples()
    if RESULTS.exists():
        raise FileExistsError(f"{RESULTS} already exists and will not be overwritten")
    started = perf_counter()
    rows = load_corpus()
    bases, records = read_samples(rows)
    ids = ordered_ids(rows)
    for key in course.CACHE_KEYS.values():
        course.official_run(key)  # Fail before the long computation if a record is missing.
    seconds = {"load_and_validate": perf_counter() - started}

    scores, vectors = [], {}
    for representation in METHODS:
        before = perf_counter()
        matrix, index, hashes = load_matrix(representation, rows, ids)
        if hashes is not None:
            vectors[course.CACHE_KEYS[representation]] = hashes
        scores.extend(score_representation(representation, matrix, index, bases, records))
        del matrix
        seconds[representation] = perf_counter() - before
        print(f"{representation}: {len(bases)} bases, {seconds[representation]:.1f} s", flush=True)

    before = perf_counter()
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".results-", dir=RESULTS.parent) as directory:
        staging = Path(directory)
        course.write_csv(staging / "scores.csv", scores)
        stored = read_scores(staging / "scores.csv")  # Build the tables from what is published.
        identical = check_scores(stored, bases, records)
        tables = build_tables(stored, records)
        for name, table in tables.items():
            course.write_csv(staging / f"{name}.csv", table)
        read_samples(rows)  # The samples must be unchanged after the run.
        if require_committed_samples() != samples_commit:
            raise ValueError(f"{SAMPLES} changed during the run")
        seconds.update(check_and_summarize=perf_counter() - before, total=perf_counter() - started)
        write_json(staging / "run.json", {
            "stage": "Step 1 scores of the committed CLINC150 samples with FP32 vectors", **record,
            "seed": SEEDS, "seed_note": SEED_NOTE, "samples_commit": samples_commit,
            "input_sha256": {**input_sha256(), **samples_inputs(),
                             course.FULL_RUN.as_posix(): digest(course.FULL_RUN)},
            "vectors": vectors, "settings": score_settings(),
            "score_rows": len(scores), "identical_variant_pairs": identical,
            "table_rows": {name: len(table) for name, table in tables.items()},
            "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(RESULTS)
    report(tables)
    print(f"Saved {len(scores)} score rows and {len(tables)} tables to {RESULTS}")


def score_settings():
    return {"representations": list(METHODS), "cache_keys": course.CACHE_KEYS,
            "kinds": list(KINDS), "metrics": list(METRICS), "extra": list(EXTRA),
            "tfidf": TFIDF, "centering": "subtract the full-corpus mean of unit rows, then L2",
            "gram_atol": GRAM_ATOL, "eigenvalue_atol": EIGENVALUE_ATOL,
            "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL,
            "interval": {"draws": DRAWS, "percentiles": [2.5, 97.5], "method": "linear"}}


# Tables

def score_table(scores):
    return {tuple(row[key] for key in SCORE_KEYS): row for row in scores}


def by_base(values, n):
    """Order one value per base by base_id."""
    if sorted(values) != list(range(BASES)):
        raise ValueError(f"Expected one value for each of the {BASES} bases of n={n}")
    return np.array([values[base_id] for base_id in range(BASES)], dtype=np.float64)


def mean_with_interval(name, values, seed):
    """Return the mean and its interval, or NaN with a reason when a value is undefined."""
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        return {name: np.nan, f"{name}_low": np.nan, f"{name}_high": np.nan,
                f"{name}_reason": "undefined_for_some_pairs"}
    low, high = interval(values, seed)
    return {name: float(values.mean()), f"{name}_low": low, f"{name}_high": high,
            f"{name}_reason": ""}


def relative(clean, dirty):
    return dirty / clean - 1 if clean != 0 else np.nan


def p1_pairs(table, representation, kind, metric, n, size_index, rate, name):
    """Return per-base up indicators, drops and relative changes for one cell."""
    up, drop, change, counts = {}, {}, {}, Counter()
    t0 = size_index * BASES
    for base_id in range(BASES):
        clean = table[representation, kind, t0 + base_id, 0, "clean"][metric]
        dirty = table[representation, kind, t0 + base_id, rate, name][metric]
        delta, direction = compare(clean, dirty)
        counts[direction] += 1
        up[base_id], drop[base_id] = float(direction == "up"), delta
        change[base_id] = relative(clean, dirty)
    return by_base(up, n), by_base(drop, n), by_base(change, n), counts


def build_tables(scores, records):
    table = score_table(scores)
    identical = {(record["sample_size"], record["rate"], name)
                 for record in records for name in record["identical_to_uniform"]}
    p1, pooled, p2, e4 = [], [], [], []
    for representation in METHODS:
        for kind in KINDS:
            for metric in METRICS:
                uniform = {"up": [], "drop": [], "change": [], "counts": Counter()}
                for size_index, n in enumerate(SIZES):
                    per_rate = {"up": [], "drop": [], "change": []}
                    for rate in RATES:
                        cells = {}
                        for name in VARIANTS:
                            up, drop, change, counts = cells[name] = p1_pairs(
                                table, representation, kind, metric, n, size_index, rate, name)
                            seed = INTERVAL_SEED + size_index
                            p1.append({"sample_size": n, "rate": rate, "variant": name,
                                       "representation": representation, "kind": kind,
                                       "metric": metric, "count": BASES,
                                       "decreased": counts["down"], "tied": counts["tie"],
                                       "increased": counts["up"],
                                       **mean_with_interval("increased_rate", up[None], seed),
                                       **mean_with_interval("mean_drop", drop[None], seed),
                                       **mean_with_interval("mean_relative_change", change[None], seed),
                                       "identical_to_uniform": (n, rate, name) in identical})
                        for part, values in zip(("up", "drop", "change"), cells["uniform"][:3]):
                            per_rate[part].append(values)
                        uniform["counts"] += cells["uniform"][3]
                        for name in CONCENTRATED:
                            p2.append(concentration_row(table, representation, kind, metric, n,
                                                        size_index, rate, name,
                                                        (n, rate, name) in identical))
                    for part, values in per_rate.items():
                        uniform[part].append(np.mean(values, axis=0))  # Base average over rates.
                counts = uniform["counts"]
                pooled.append({"variant": "uniform", "representation": representation, "kind": kind,
                               "metric": metric, "count": sum(counts.values()),
                               "decreased": counts["down"], "tied": counts["tie"],
                               "increased": counts["up"],
                               **mean_with_interval("increased_rate", np.array(uniform["up"]),
                                                    POOLED_SEED),
                               **mean_with_interval("mean_drop", np.array(uniform["drop"]), POOLED_SEED),
                               **mean_with_interval("mean_relative_change",
                                                    np.array(uniform["change"]), POOLED_SEED)})
            for size_index, n in enumerate(SIZES):
                for rate in RATES:
                    for name in VARIANTS:
                        e4.append(e4_row(table, representation, kind, n, size_index, rate, name))
    return {"p1": p1, "p1_pooled": pooled, "p2": p2, "e4": e4}


def concentration_row(table, representation, kind, metric, n, size_index, rate, name, same):
    """Compare concentrated copies with the uniform version of the same base and rate."""
    higher, difference, counts, zero = {}, {}, Counter(), 0
    t0 = size_index * BASES
    for base_id in range(BASES):
        even = table[representation, kind, t0 + base_id, rate, "uniform"][metric]
        concentrated = table[representation, kind, t0 + base_id, rate, name][metric]
        delta, direction = compare(even, concentrated)  # The uniform score sets the tolerance.
        counts[direction] += 1
        zero += concentrated == even
        higher[base_id], difference[base_id] = float(direction == "up"), -delta
    row = {"sample_size": n, "rate": rate, "variant": name, "representation": representation,
           "kind": kind, "metric": metric, "zero_difference_pairs": zero}
    if same:
        if zero != BASES:
            raise ValueError(f"Identical variants differ for n={n}, rate={rate}, {name}")
        # Same sources as the uniform version, so there is no concentration difference to test.
        return {**row, "compared": False, "reason": "identical_to_uniform", "count": 0,
                "higher": 0, "tied": 0, "lower": 0,
                **{f"{column}{suffix}": np.nan for column in ("higher_rate", "mean_difference")
                   for suffix in ("", "_low", "_high")}}
    seed = INTERVAL_SEED + size_index
    low, high = interval(by_base(higher, n)[None], seed)
    mean_low, mean_high = interval(by_base(difference, n)[None], seed)
    return {**row, "compared": True, "reason": "", "count": BASES, "higher": counts["up"],
            "tied": counts["tie"], "lower": counts["down"],
            "higher_rate": counts["up"] / BASES, "higher_rate_low": low, "higher_rate_high": high,
            "mean_difference": float(by_base(difference, n).mean()),
            "mean_difference_low": mean_low, "mean_difference_high": mean_high}


def e4_row(table, representation, kind, n, size_index, rate, name):
    """Agreement of the pairwise and q=inf up indicators. A tie counts as not increased."""
    t0 = size_index * BASES
    up = {metric: [] for metric in ("pairwise", "qinf")}
    change = {metric: [] for metric in ("pairwise", "qinf")}
    ratio_clean, ratio_dirty = [], []
    for base_id in range(BASES):
        clean = table[representation, kind, t0 + base_id, 0, "clean"]
        dirty = table[representation, kind, t0 + base_id, rate, name]
        for metric in up:
            up[metric].append(compare(clean[metric], dirty[metric])[1] == "up")
            change[metric].append(relative(clean[metric], dirty[metric]))
        ratio_clean.append(clean["mean_norm2"] / clean["lambda_max"])
        ratio_dirty.append(dirty["mean_norm2"] / dirty["lambda_max"])
    x, y = np.array(up["pairwise"]), np.array(up["qinf"])
    observed, kappa = agreement(x, y)
    low, high = interval((x == y).astype(np.float64)[None], INTERVAL_SEED + size_index)
    a, b = x.mean(), y.mean()
    first, second = np.array(change["pairwise"]), np.array(change["qinf"])
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        rho, reason = np.nan, "undefined_relative_change"
    elif len(set(first)) == 1 or len(set(second)) == 1:
        rho, reason = np.nan, "constant_changes"
    else:
        rho, reason = float(spearmanr(first, second).statistic), ""
    return {"sample_size": n, "rate": rate, "variant": name, "representation": representation,
            "kind": kind, "count": BASES, "increased_pairwise": int(x.sum()),
            "increased_qinf": int(y.sum()), "increased_both": int((x & y).sum()),
            "agreement": observed, "agreement_low": low, "agreement_high": high,
            "chance": float(a * b + (1 - a) * (1 - b)), "kappa": kappa,
            "kappa_reason": "chance_agreement_is_one" if np.isnan(kappa) else "",
            "spearman_rho": rho, "spearman_reason": reason,
            "ratio_median_clean": float(np.median(ratio_clean)),
            "ratio_median_dirty": float(np.median(ratio_dirty))}


# Verification and the command line

def check_results_inputs(record):
    expected = {**data_inputs(), **samples_inputs(), course.FULL_RUN.as_posix(): digest(course.FULL_RUN)}
    changed = [key for key, value in expected.items() if record["input_sha256"].get(key) != value]
    if changed or record["input_sha256"]["clean_corpus_jsonl"] != CORPUS_SHA256:
        raise ValueError(f"{RESULTS} was built from different inputs: {changed}")
    if record["settings"] != read_json_text(score_settings()) or record["seed"] != SEEDS:
        raise ValueError(f"{RESULTS} was built with different settings or seeds")
    for key in course.CACHE_KEYS.values():
        official = course.official_run(key)
        if record["vectors"].get(key) != {name: official[name]
                                          for name in ("ids_sha256", "vectors_sha256")}:
            raise ValueError(f"The {key} vectors differ from the committed encoding record")


def verify():
    """Replay the sampling and rebuild every pair and table. No vectors are read."""
    rows = load_corpus()
    bases, records = read_samples(rows)
    print(f"Samples: {len(bases)} bases and {len(records)} variant records match a fresh replay")
    if not RESULTS.exists():
        print(f"{RESULTS} does not exist yet, so only the samples were verified")
        return
    course.check_directory(RESULTS, RESULT_FILES)
    record = read_json(RESULTS / "run.json")
    check_results_inputs(record)
    scores = read_scores(RESULTS / "scores.csv")
    identical = check_scores(scores, bases, records)
    if identical != record["identical_variant_pairs"] or len(scores) != record["score_rows"]:
        raise ValueError("Recorded counts differ from the stored scores")
    tables = build_tables(scores, records)
    for name, table in tables.items():
        course.check_table(name, table, read_csv(RESULTS / f"{name}.csv"), TABLE_KEYS[name])
    report(tables)
    print(f"Verified {len(scores)} score rows and {len(tables)} tables in {RESULTS}")


def report(tables):
    print("Uniform copies pooled over sizes and rates, share of pairs where the score rose")
    for row in tables["p1_pooled"]:
        if row["metric"] in ("pairwise", "qinf"):
            print(f"  {row['kind']:<8} {row['representation']:<7} {row['metric']:<9} "
                  f"{row['increased']}/{row['count']} "
                  f"[{row['increased_rate_low']:.3f}, {row['increased_rate_high']:.3f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("command", nargs="?", choices=("sample", "score", "verify"))
    modes.add_argument("--verify", action="store_true",
                       help="same as the verify command, matching the other follow-up modules")
    arguments = parser.parse_args()
    command = "verify" if arguments.verify else arguments.command
    {"sample": sample, "score": score, "verify": verify}[command]()


if __name__ == "__main__":
    main()
