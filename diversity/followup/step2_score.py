"""Score the WOS validation texts and compare the committed predictions with the fixed baseline.

score    needs --confirmed and committed predictions that are already on a remote. It simulates
         10,000 replacements per WOS base and rate, runs the primary comparison, and describes
         concentration and score agreement on the WOS and CLINC150 bases.
verify   replays the replacement hashes and rebuilds every table from the stored counts,
         predictions, baseline, and descriptive scores. No vector or text is read.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from ..data import read_json, read_jsonl, write_json
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..settings import EIGENVALUE_ATOL, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import TFIDF, digest
from . import course
from .encode import MODELS, git, load_corpus, write_checksums
from .explore import KINDS, METRICS, center, copies, corpus_mean, dense, measure
from .full import ordered_ids
from .simulation import distances, mean_distance
from .step1 import (CONCENTRATED, EXTRA, VARIANTS, _draws, agreement, compare, interval, load_matrix,
                    read_json_text, relative)
from .step2 import (BASELINE, BASELINE_FILES, CLASSES, CLINC_REPLACEMENT_SEED, DRAWS, PER_CLASS,
                    RATES, ROOT, SAMPLES, SAMPLES_FILES, SIZE, baseline_table, check_first,
                    check_inputs, file_hashes, read_simulations, replacements, require_committed,
                    require_integers, reversals, start_run, verify_samples)
from .step2_predict import (PREDICTIONS, PREDICTIONS_FILES, check_predictions, prediction_inputs,
                            read_predictions)
from .wos_encode import CACHE, ENCODING, ENCODING_FILES, load_cache, load_wos_corpus

RESULTS = ROOT / "results"
MODULE = "diversity/followup/step2_score.py"
TESTS = "tests/test_step2_score.py"
STAGES = {BASELINE: BASELINE_FILES, SAMPLES: SAMPLES_FILES, ENCODING: ENCODING_FILES,
          PREDICTIONS: PREDICTIONS_FILES}
CACHE_FILES = ("run.json", "row_ids.json", "vectors.npy")

WOS_REPLACEMENT_SEED = 410_000  # + 3t + j
INTERVAL_SEEDS = {"wos": 480_000, "clinc150": 380_000}
SEED_NOTE = (
    "WOS base t and rate index j use default_rng(410000 + 3t + j) under the baseline replacement "
    "rule. The descriptive scores use the ordering of draw 0 only, with 310000 + 3t + j for "
    "CLINC150. Intervals resample bases with default_rng(480000) for WOS and default_rng(380000) "
    "for CLINC150, integers(0, 100, (10000, 1, 100)).")

FAMILIES = {"none": (), "tfidf": ("tfidf",), "minilm": ("minilm",), "bge": ("bge",),
            "qwen": ("qwen", "qwen4b")}
QUANTILES = {"q25": 25, "median": 50, "q75": 75, "p90": 90}
PREDICTORS = ("formula", "fixed")
CELL = ("t", "percent", "representation")
SCORE_KEYS = ("dataset", "representation", "t", "kind", "percent", "variant")
TABLE_KEYS = {
    "errors": CELL,
    "primary": ("excluded",),
    "error_summary": ("representation", "predictor"),
    "rate_difference": ("representation", "percent"),
    "p2": ("dataset", "percent", "variant", "representation", "kind", "metric"),
    "e4": ("dataset", "percent", "variant", "representation", "kind"),
    "direction": ("dataset", "representation"),
}
RESULTS_FILES = {"run.json", "simulations.csv", "replay.csv", "descriptive_scores.csv",
                 *(f"{name}.csv" for name in TABLE_KEYS)}
TEXT = {"dataset", "representation", "kind", "variant"}


# Pure functions with independent tests

def finite(values, *shape):
    """Return a Float64 array of this shape, where None accepts any positive length."""
    values = np.asarray(values, dtype=np.float64)
    if (values.ndim != len(shape) or not values.size
            or any(size not in (None, found) for size, found in zip(shape, values.shape))
            or not np.isfinite(values).all()):
        raise ValueError(f"Expected finite values of shape {shape}, got shape {values.shape}")
    return values


def absolute_errors(predicted, fixed, actual):
    """Return the absolute errors of the formula and the fixed baseline in percentage points."""
    predicted, actual = (finite(value, None, len(METHODS), len(RATES)) for value in (predicted, actual))
    fixed = finite(fixed, len(METHODS), len(RATES))
    if predicted.shape != actual.shape:
        raise ValueError("Predictions and measured rates cover different bases")
    if any(value.min() < 0 or value.max() > 1 for value in (predicted, fixed, actual)):
        raise ValueError("Probabilities must lie in [0, 1]")
    return 100 * np.abs(predicted - actual), 100 * np.abs(fixed - actual)


def primary(formula_errors, fixed_errors, seed):
    """Average formula minus fixed error per base, then over bases, leaving out one family at a time."""
    formula_errors, fixed_errors = (finite(value, None, len(METHODS), len(RATES))
                                    for value in (formula_errors, fixed_errors))
    if formula_errors.shape != fixed_errors.shape:
        raise ValueError("The two errors cover different bases")
    difference, result = formula_errors - fixed_errors, []
    for excluded, members in FAMILIES.items():
        kept = difference[:, [name not in members for name in METHODS]]
        values = kept.mean(axis=(1, 2))
        low, high = interval(values[None], seed)
        result.append({"excluded": excluded, "cells": kept[0].size, "mean": float(values.mean()),
                       "low": low, "high": high, "formula_better": high < 0})
    return result


def error_quantiles(errors, seed):
    """Pool the errors of all bases and rates. Resampling keeps every error of a base together."""
    errors = finite(errors, None, len(RATES))
    require_integers(seed=seed)
    if seed < 0:
        raise ValueError("seed must not be negative")
    chosen = _draws(int(seed), 1, len(errors))[:, 0]
    points = np.percentile(errors, list(QUANTILES.values()))
    resampled = np.percentile(errors[chosen].reshape(len(chosen), -1), list(QUANTILES.values()), axis=1)
    result = {}
    for name, point, values in zip(QUANTILES, points, resampled, strict=True):
        low, high = np.percentile(values, (2.5, 97.5))
        result.update({name: float(point), f"{name}_low": float(low), f"{name}_high": float(high)})
    return result


def rate_difference(actual, fixed, seed):
    """Return the mean WOS rate minus the fixed rate in percentage points, per rate and overall."""
    actual, fixed = finite(actual, None, len(RATES)), finite(fixed, len(RATES))
    columns = [*zip(RATES, actual.T, fixed), ("all", actual.mean(axis=1), fixed.mean())]
    result = []
    for percent, values, reference in columns:
        low, high = interval(100 * (values - reference)[None], seed)
        result.append({"percent": percent, "wos": float(100 * values.mean()),
                       "fixed": float(100 * reference),
                       "difference": float(100 * (values.mean() - reference)), "low": low, "high": high})
    return result


def first_sources(b, m, seed):
    """Return the source index of every position for the ordering of simulation draw 0."""
    require_integers(b=b, m=m, seed=seed)
    if seed < 0 or b < 1:
        raise ValueError("seed must not be negative and b must be positive")
    # The stream fills draws in order, so one draw equals the first of 10,000.
    order = np.random.default_rng(seed).random((1, CLASSES, b)).argsort(axis=2, kind="stable")[0]
    return {name: np.concatenate([c * b + copies(perm, m, k) for c, perm in enumerate(order)])
            for name, k in zip(VARIANTS, (m, 3, 1), strict=True)}


# Computation from vectors. matrices maps a representation to (matrix, row index).

def replacement_cells(bases, draws=DRAWS):
    """Yield (base, percent, changes, replay record) for every WOS base and rate."""
    for base in bases:
        for j, percent in enumerate(RATES):
            m, seed = PER_CLASS * percent // 100, WOS_REPLACEMENT_SEED + len(RATES) * base["t"] + j
            changes = replacements(PER_CLASS, m, seed, draws)
            yield base, percent, changes, {
                "t": base["t"], "percent": percent, "seed": seed, "replaced_per_class": m,
                "draws": draws, "changes_sha256": sha256(changes).hexdigest()}


def simulate(bases, matrices, draws=DRAWS):
    """Count the reversals of every cell, checking draw 0 against direct scoring."""
    simulations, replay, largest_gap, current = [], [], 0.0, None
    for base, percent, changes, record in replacement_cells(bases, draws):
        replay.append(record)
        if base["t"] != current:
            current = base["t"]
            X = {name: dense(matrix, course.positions(base["samples"], index))
                 for name, (matrix, index) in matrices.items()}
            D = {name: distances(vectors) for name, vectors in X.items()}
            if current % 10 == 0:
                print(f"simulated WOS base {current}", flush=True)
        for name in matrices:
            largest_gap = max(largest_gap, check_first(X[name], D[name], changes[0]))
            increased, tied, decreased = reversals(D[name], changes)
            simulations.append({"t": current, "representation": name, "percent": percent,
                                "clean_pairwise": float(mean_distance(D[name])), "draws": draws,
                                "increased": increased, "tied": tied, "decreased": decreased})
    return simulations, replay, largest_gap


def base_sources(t, seed_start):
    """Return the three source arrays per rate, matched to simulation draw 0."""
    result = {}
    for j, percent in enumerate(RATES):
        m, seed = PER_CLASS * percent // 100, seed_start + len(RATES) * t + j
        result[percent] = first_sources(PER_CLASS, m, seed)
        change = replacements(PER_CLASS, m, seed, 1)[0]
        if not np.array_equal(np.bincount(result[percent]["uniform"], minlength=SIZE) - 1, change):
            raise ValueError(f"The uniform copies of base {t} differ from simulation draw 0")
    return result


def describe(dataset, bases, matrices, seed_start):
    """Score the clean subset and the three copy versions of every base, raw and centered."""
    sources, rows = {base["t"]: base_sources(base["t"], seed_start) for base in bases}, []
    for name, (matrix, index) in matrices.items():
        mean = corpus_mean(matrix)
        for base in bases:
            X = dense(matrix, course.positions(base["samples"], index))
            for kind, vectors in zip(KINDS, (X, center(X, mean)), strict=True):
                key = {"dataset": dataset, "representation": name, "t": base["t"], "kind": kind}
                rows.append({**key, "percent": 0, "variant": "clean", **measure(vectors)})
                rows.extend({**key, "percent": percent, "variant": variant, **measure(vectors[source])}
                            for percent, versions in sources[base["t"]].items()
                            for variant, source in versions.items())
        print(f"described {dataset} {name}", flush=True)
    return rows


# Tables, derived only from published files

def cube(rows, field):
    """Arrange one value per cell as (base, representation, rate)."""
    values = {(row["t"], row["representation"], row["percent"]): row[field] for row in rows}
    count = len(values) // (len(METHODS) * len(RATES))
    try:
        return np.array([[[values[t, name, percent] for percent in RATES] for name in METHODS]
                         for t in range(count)])
    except KeyError as error:
        raise ValueError(f"Missing cell: {error}") from error


def error_tables(simulations, predictions, fixed_rows):
    fixed = np.array([row["reversal_rate"] for row in fixed_rows]).reshape(len(METHODS), len(RATES))
    predicted = cube(predictions, "predicted")
    actual = cube(simulations, "increased") / simulations[0]["draws"]
    errors = dict(zip(PREDICTORS, absolute_errors(predicted, fixed, actual), strict=True))
    seed, rows = INTERVAL_SEEDS["wos"], []
    for t, j, i in np.ndindex(len(actual), len(RATES), len(METHODS)):
        formula, constant = (float(errors[name][t, i, j]) for name in PREDICTORS)
        rows.append({"t": t, "percent": RATES[j], "representation": METHODS[i],
                     "predicted": float(predicted[t, i, j]), "fixed": float(fixed[i, j]),
                     "actual": float(actual[t, i, j]), "formula_error": formula,
                     "fixed_error": constant, "difference": formula - constant})
    return {"errors": rows, "primary": primary(errors["formula"], errors["fixed"], seed),
            "error_summary": [{"representation": name, "predictor": predictor,
                               "count": errors[predictor][:, i].size,
                               **error_quantiles(errors[predictor][:, i], seed)}
                              for i, name in enumerate(METHODS) for predictor in PREDICTORS],
            "rate_difference": [{"representation": name, **row} for i, name in enumerate(METHODS)
                                for row in rate_difference(actual[:, i], fixed[i], seed)]}


def with_interval(name, values, seed):
    low, high = interval(np.asarray(values, dtype=np.float64)[None], seed)
    return {name: float(np.mean(values)), f"{name}_low": low, f"{name}_high": high}


def p2_values(even, concentrated, metric, seed):
    """Compare concentrated with uniform copies. The uniform score sets the tolerance."""
    pairs = [compare(first[metric], second[metric])
             for first, second in zip(even, concentrated, strict=True)]
    directions = [direction for _, direction in pairs]
    return {"count": len(pairs), "higher": directions.count("up"), "tied": directions.count("tie"),
            "lower": directions.count("down"),
            **with_interval("higher_rate", [direction == "up" for direction in directions], seed),
            **with_interval("mean_difference", [-drop for drop, _ in pairs], seed)}


def rises(clean, dirty, metric):
    return np.array([compare(first[metric], second[metric])[1] == "up"
                     for first, second in zip(clean, dirty, strict=True)])


def ratios(rows):
    return [row["mean_norm2"] / row["lambda_max"] for row in rows]


def e4_values(clean, dirty, seed):
    """Agreement of the pairwise and q=inf rises, as in Step 1. A tie counts as not increased."""
    x, y = rises(clean, dirty, "pairwise"), rises(clean, dirty, "qinf")
    first, second = ([relative(a[metric], b[metric]) for a, b in zip(clean, dirty, strict=True)]
                     for metric in ("pairwise", "qinf"))
    _, kappa = agreement(x, y)
    if not np.isfinite([*first, *second]).all():
        rho, reason = np.nan, "undefined_relative_change"
    elif len(set(first)) == 1 or len(set(second)) == 1:
        rho, reason = np.nan, "constant_changes"
    else:
        rho, reason = float(spearmanr(first, second).statistic), ""
    a, b = x.mean(), y.mean()
    return {"count": len(x), "increased_pairwise": int(x.sum()), "increased_qinf": int(y.sum()),
            "increased_both": int((x & y).sum()), **with_interval("agreement", x == y, seed),
            "chance": float(a * b + (1 - a) * (1 - b)), "kappa": kappa,
            "kappa_reason": "chance_agreement_is_one" if np.isnan(kappa) else "",
            "spearman_rho": rho, "spearman_reason": reason,
            "ratio_median_clean": float(np.median(ratios(clean))),
            "ratio_median_dirty": float(np.median(ratios(dirty)))}


def descriptive_tables(scores):
    groups = {}
    for row in scores:  # check_scores guarantees that every group is ordered by base.
        groups.setdefault(tuple(row[key] for key in SCORE_KEYS if key != "t"), []).append(row)
    p2, e4, direction = [], [], []
    for dataset, seed in INTERVAL_SEEDS.items():
        for name in METHODS:
            for kind in KINDS:
                clean = groups[dataset, name, kind, 0, "clean"]
                for percent in RATES:
                    cell = {"dataset": dataset, "percent": percent}
                    versions = {variant: groups[dataset, name, kind, percent, variant]
                                for variant in VARIANTS}
                    p2.extend({**cell, "variant": variant, "representation": name, "kind": kind,
                               "metric": metric,
                               **p2_values(versions["uniform"], versions[variant], metric, seed)}
                              for variant in CONCENTRATED for metric in METRICS)
                    e4.extend({**cell, "variant": variant, "representation": name, "kind": kind,
                               **e4_values(clean, dirty, seed)} for variant, dirty in versions.items())
            clean = groups[dataset, name, "raw", 0, "clean"]
            same = np.array([rises(clean, dirty, "pairwise") == rises(clean, dirty, "qinf")
                             for dirty in (groups[dataset, name, "raw", percent, "uniform"]
                                           for percent in RATES)])
            direction.append({"dataset": dataset, "representation": name, "bases": len(clean),
                              "ratio_median_clean": float(np.median(ratios(clean))), "pairs": same.size,
                              **with_interval("agreement", same.mean(axis=0), seed)})
    return {"p2": p2, "e4": e4, "direction": direction}


def check_scores(scores, simulations):
    """Check coverage, ranges, identities, and the clean scores against each simulation table."""
    counts = {dataset: len(rows) // (len(METHODS) * len(RATES)) for dataset, rows in simulations.items()}
    versions = [(0, "clean"), *((percent, variant) for percent in RATES for variant in VARIANTS)]
    expected = [(dataset, name, t, kind, *version) for dataset in INTERVAL_SEEDS for name in METHODS
                for t in range(counts[dataset]) for kind in KINDS for version in versions]
    if [tuple(row[key] for key in SCORE_KEYS) for row in scores] != expected:
        raise ValueError("Descriptive scores do not cover every base, rate, and version in order")
    clean = {(dataset, row["representation"], row["t"]): row["clean_pairwise"]
             for dataset, rows in simulations.items() for row in rows}
    for row in scores:
        if not (np.isfinite([row[name] for name in (*METRICS, *EXTRA)]).all()
                and all(0 <= row[name] <= 2 for name in ("pairwise", "nearest_neighbor"))
                and all(1 - GRAM_ATOL <= row[name] <= SIZE + GRAM_ATOL for name in ("vendi", "q2", "qinf"))
                and course.close(row["qinf"] * row["lambda_max"], 1)
                and course.close(row["pairwise"], (1 - row["mean_norm2"]) * SIZE / (SIZE - 1))
                and row["mean_norm2"] <= row["lambda_max"] + EIGENVALUE_ATOL):
            raise ValueError(f"Inconsistent or out-of-range scores: {row}")
        if (row["kind"], row["variant"]) == ("raw", "clean") and not course.close(
                row["pairwise"], clean[row["dataset"], row["representation"], row["t"]]):
            raise ValueError(f"The clean score differs from the simulation table: {row}")


def build_tables(simulations, predictions, fixed_rows, clinc_simulations, scores):
    check_scores(scores, {"wos": simulations, "clinc150": clinc_simulations})
    return {**error_tables(simulations, predictions, fixed_rows), **descriptive_tables(scores)}


def read_scores(path):
    return [{key: value if key in TEXT else int(value) if key in SCORE_KEYS else float(value)
             for key, value in row.items()} for row in read_csv(path)]


def tables_from(directory):
    """Rebuild every table from the stored counts and scores and the committed earlier stages."""
    simulations = read_simulations(directory / "simulations.csv")
    baseline_table(simulations)  # Checks coverage and counts.
    clinc_simulations = read_simulations(BASELINE / "simulations.csv")
    fixed = read_csv(BASELINE / "baseline.csv")
    course.check_table("baseline", baseline_table(clinc_simulations), fixed, ("representation", "percent"))
    predictions = read_predictions(PREDICTIONS / "predictions.csv")
    check_predictions(predictions)
    return build_tables(simulations, predictions,
                        [{"reversal_rate": float(row["reversal_rate"])} for row in fixed],
                        clinc_simulations, read_scores(directory / "descriptive_scores.csv"))


# Files and the command line

def published(commit):
    """Return the remote-tracking branches that contain a commit."""
    return git("branch", "--remotes", "--contains", commit, "--format=%(refname:short)").splitlines()


def check_gates(confirmed):
    """Refuse to score before the predictions are committed, pushed, and confirmed."""
    if not confirmed:
        raise ValueError("Scoring needs --confirmed after the researcher has confirmed the predictions")
    record = start_run("step2_score")
    git("ls-files", "--error-unmatch", MODULE, TESTS)
    commits = {directory.name: require_committed(directory, files) for directory, files in STAGES.items()}
    remotes = published(commits[PREDICTIONS.name])
    if not remotes:
        raise ValueError(f"Push the predictions commit {commits[PREDICTIONS.name]} before scoring")
    if RESULTS.exists():
        raise FileExistsError(f"{RESULTS} already exists and will not be overwritten")
    missing = [str(root / key / name) for root in (CACHE, course.FP32) for key in MODELS
               for name in CACHE_FILES if not (root / key / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing cache files: {', '.join(missing)}")
    for directory, files in STAGES.items():
        course.check_directory(directory, files)
    check_inputs(read_json(PREDICTIONS / "run.json"), prediction_inputs(), PREDICTIONS)
    return {**record, "confirmed": confirmed, "stage_commits": commits, "remote_branches": remotes}


def wos_matrices():
    rows = load_wos_corpus()  # Checks the corpus checksum.
    ids, matrices = ordered_ids(rows), {}
    index = {row_id: i for i, row_id in enumerate(ids)}
    # TF-IDF comes last, so that an invalid cache stops the run before anything is fitted.
    for name, key in course.CACHE_KEYS.items():
        matrices[name] = load_cache(key, ids), index
    matrices["tfidf"] = course.fit_tfidf(rows), {row["id"]: i for i, row in enumerate(rows)}
    return {name: matrices[name] for name in METHODS}


def clinc_matrices():
    rows = load_corpus()
    ids = ordered_ids(rows)
    return {name: load_matrix(name, rows, ids)[:2] for name in METHODS}


def result_inputs():
    return {name: value for directory, files in STAGES.items()
            for name, value in file_hashes(directory, ("SHA256SUMS", *files)).items()}


def settings():
    return {"representations": list(METHODS), "percents": list(RATES), "draws": DRAWS,
            "sample_size": SIZE, "error_unit": "percentage points",
            "primary": "mean over bases of |formula - actual| - |fixed - actual|, equal cell weights",
            "families": FAMILIES, "kinds": list(KINDS), "metrics": list(METRICS), "extra": list(EXTRA),
            "variants": {"uniform": "m", "3": 3, "1": 1}, "tfidf": TFIDF,
            "centering": "subtract the full-corpus mean of unit rows, then L2",
            "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL, "gram_atol": GRAM_ATOL,
            "eigenvalue_atol": EIGENVALUE_ATOL,
            "interval": {"draws": 10_000, "percentiles": [2.5, 97.5], "method": "linear"}}


def seeds(bases):
    last = len(RATES) * bases - 1
    return {"wos_replacement": [WOS_REPLACEMENT_SEED, WOS_REPLACEMENT_SEED + last],
            "clinc150_replacement": [CLINC_REPLACEMENT_SEED, CLINC_REPLACEMENT_SEED + last],
            "interval": INTERVAL_SEEDS}


def score(confirmed):
    record, started = check_gates(confirmed), perf_counter()
    verify_samples()  # Replays both lists, so the split is the committed one.
    validation = read_jsonl(SAMPLES / "validation.jsonl")
    clinc_bases = read_jsonl(BASELINE / "bases.jsonl")
    seconds = {"check_stages": perf_counter() - started}

    before = perf_counter()
    matrices = wos_matrices()
    simulations, replay, gap = simulate(validation, matrices)
    seconds["wos_simulations"] = perf_counter() - before
    before = perf_counter()
    scores = describe("wos", validation, matrices, WOS_REPLACEMENT_SEED)
    del matrices
    scores.extend(describe("clinc150", clinc_bases, clinc_matrices(), CLINC_REPLACEMENT_SEED))
    seconds["descriptive_scores"] = perf_counter() - before

    before = perf_counter()
    with TemporaryDirectory(prefix=".results-", dir=ROOT) as directory:
        staging = Path(directory) / RESULTS.name
        staging.mkdir()
        course.write_csv(staging / "simulations.csv", simulations)
        course.write_csv(staging / "replay.csv", replay)
        course.write_csv(staging / "descriptive_scores.csv", scores)
        tables = tables_from(staging)  # Build the tables from what is published.
        for name, table in tables.items():
            course.write_csv(staging / f"{name}.csv", table)
        seconds.update(tables=perf_counter() - before, total=perf_counter() - started)
        write_json(staging / "run.json", {
            "stage": "Step 2 WOS validation scores and the primary comparison", **record,
            "seed": seeds(len(validation)), "seed_note": SEED_NOTE,
            "input_sha256": {**result_inputs(), "uv.lock": digest(Path("uv.lock"))},
            "settings": settings(), "first_draw_max_identity_gap": gap,
            "table_rows": {name: len(table) for name, table in tables.items()},
            "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(RESULTS)
    report(tables)
    print(f"Saved the validation scores and {len(tables)} tables to {RESULTS}")


def report(tables):
    print("Formula error minus fixed-baseline error, percentage points")
    for row in tables["primary"]:
        print(f"  without {row['excluded']:<6} {row['cells']:>2} cells  {row['mean']:+.3f} "
              f"[{row['low']:+.3f}, {row['high']:+.3f}]  formula better: {row['formula_better']}")


def verify():
    if not RESULTS.exists():
        print(f"{RESULTS} does not exist yet, so it was not verified")
        return
    course.check_directory(RESULTS, RESULTS_FILES)
    record = read_json(RESULTS / "run.json")
    check_inputs(record, result_inputs(), RESULTS)
    bases = read_jsonl(SAMPLES / "validation.jsonl")
    if record["settings"] != read_json_text(settings()) or record["seed"] != seeds(len(bases)):
        raise ValueError(f"{RESULTS} was built with different settings or seeds")
    tables = tables_from(RESULTS)
    for name, table in tables.items():
        course.check_table(name, table, read_csv(RESULTS / f"{name}.csv"), TABLE_KEYS[name])
    replay = [{key: str(value) for key, value in cell[3].items()} for cell in replacement_cells(bases)]
    if read_csv(RESULTS / "replay.csv") != replay:
        raise ValueError("The replacement arrays differ from the recorded hashes")
    report(tables)
    print(f"Verified {len(replay)} replacement arrays and {len(tables)} tables in {RESULTS}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("score", "verify"))
    parser.add_argument("--confirmed", action="store_true",
                        help="score only: the researcher has pushed and confirmed the predictions")
    arguments = parser.parse_args()
    if arguments.command == "score":
        score(arguments.confirmed)
    else:
        verify()


if __name__ == "__main__":
    main()
