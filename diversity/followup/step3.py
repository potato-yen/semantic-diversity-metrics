"""Step 3 checks of the formula on the existing WOS bases: experiments 1 and 3A.

exp1    simulates replacements on the same 100 calibration texts and compares the frozen
        formula predictions with three opponents.
exp3a   predicts from the first 2, 3, 5, 7 or 10 calibration texts of every class.
verify  rebuilds every table from the stored counts and predictions. No vector is read.

Neither experiment draws texts or scores validation texts. The measured rates, the formula
predictions, and the baseline are the frozen Step 2 files.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import norm

from ..data import read_json, write_json
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..settings import GRAM_ATOL
from ..vectors import digest
from . import course, wos
from .encode import git, write_checksums
from .explore import dense
from .simulation import check_distances, distances, params
from .simulation import predict as reversal_probability
from .step1 import interval, read_json_text
from .step2 import (CLASSES, RATES, SIZE, check_inputs, file_hashes, read_simulations,
                    require_committed, require_integers, reversals)
from .step2_predict import PREDICTIONS, calibrate as calibrate_full, read_calibration, read_predictions
from .step2_score import (BASELINE, FAMILIES, RESULTS, RESULTS_FILES, STAGES, absolute_errors, cube,
                          finite, wos_matrices)

ROOT = Path("outputs/followup/step3")
EXP1, EXP3A = ROOT / "exp1", ROOT / "exp3a"
MODULE, TESTS = "diversity/followup/step3.py", "tests/test_step3.py"

PER_CLASS = wos.CALIBRATION
CALIBRATION = CLASSES * PER_CLASS  # The 100 texts of one base.
DRAWS, BATCH = 1_000_000, 10_000
SIZES = (2, 3, 5, 7, 10)  # Calibration texts per class.
HALF, FULL = 5, 10
MARGIN = 0.5  # Percentage points, the practical limit fixed in the specification.
FEW_RISES = 10
REPLACEMENT_SEED = 510_000  # + 3t + j
INTERVAL_SEEDS = {"exp1": 580_000, "exp3a": 780_000}
OPPONENTS = {"A": "simulation on the 100 texts, unscaled",
             "B": "simulation on the 100 texts, scaled to n = 600 (primary)",
             "C": "mean measured rate of the other 99 bases (known before the specification)"}

INPUTS = {**STAGES, RESULTS: RESULTS_FILES}
FILES = {EXP1: {"run.json", "simulations.csv", "errors.csv", "comparisons.csv", "by_representation.csv"},
         EXP3A: {"run.json", "predictions.csv", "comparisons.csv", "by_size.csv"}}
KEYS = {"errors": ("t", "percent", "representation"), "by_representation": ("representation", "predictor"),
        "by_size": ("representation", "per_class")}


# Pure functions with independent tests

def count_rises(D, m, seed, draws, batch):
    """Count the replacements that raise the mean distance of 10 classes of 10 texts.

    One generator feeds all batches, so the count does not depend on the batch size.
    """
    D = check_distances(D)
    require_integers(m=m, seed=seed, draws=draws, batch=batch)
    if len(D) != CALIBRATION or m < 1 or 2 * m > PER_CLASS or seed < 0:
        raise ValueError(f"Expected {CALIBRATION} texts, 1 <= m <= {PER_CLASS // 2}, and a seed >= 0")
    if draws < 1 or batch < 1 or draws % batch:
        raise ValueError("batch must divide draws")
    return sum(reversals(D, changes)[0] for changes in change_batches(m, seed, draws, batch))


def change_batches(m, seed, draws, batch):
    """Yield copy-count changes under the Step 2 replacement rule."""
    rng = np.random.default_rng(seed)
    for _ in range(draws // batch):
        order = rng.random((batch, CLASSES, PER_CLASS)).argsort(axis=2, kind="stable")
        changes = np.zeros(order.shape, dtype=np.int8)
        np.put_along_axis(changes, order[:, :, :m], -1, axis=2)
        np.put_along_axis(changes, order[:, :, m:2 * m], 1, axis=2)
        yield changes.reshape(batch, CALIBRATION)


def scale(k, draws, n_from, n_to):
    """Move a simulated rise rate to another size, with the z value proportional to 1 / sqrt(n)."""
    require_integers(draws=draws)
    k, n_from, n_to = (np.asarray(value, dtype=np.float64) for value in (k, n_from, n_to))
    if not (draws > 0 and np.isfinite(k).all() and (k >= 0).all() and (k <= draws).all()
            and (n_from > 0).all() and (n_to > 0).all() and np.isfinite(n_from / n_to).all()):
        raise ValueError("Expected 0 <= k <= draws and positive sizes")
    result = norm.cdf(norm.ppf((k + 0.5) / (draws + 1)) * np.sqrt(n_from / n_to))
    return result if np.ndim(result) else float(result)


def leave_one_out(actual):
    """Return, for every cell, the mean over the other bases."""
    actual = finite(actual, None, len(METHODS), len(RATES))
    if len(actual) < 2:
        raise ValueError("Need at least two bases")
    return (actual.sum(axis=0) - actual) / (len(actual) - 1)


def comparison(first, second, seed):
    """Average first minus second per base, then over bases, leaving out one family at a time."""
    first, second = (finite(value, None, len(METHODS), len(RATES)) for value in (first, second))
    if first.shape != second.shape:
        raise ValueError("The two errors cover different bases")
    difference, result = first - second, []
    for excluded, members in FAMILIES.items():
        kept = difference[:, [name not in members for name in METHODS]]
        result.append({"excluded": excluded, "cells": kept[0].size,
                       **mean_interval(kept.mean(axis=(1, 2)), seed)})
    return result


def mean_interval(values, seed):
    low, high = interval(np.asarray(values)[None], seed)
    return {"mean": float(np.mean(values)), "low": low, "high": high,
            "verdict": "better" if high < 0 else "worse" if low > 0 else "unclear",
            "equivalent": -MARGIN < low and high < MARGIN}


def first_texts(samples, c):
    """Return the first c of the 10 calibration texts of every class, in list order."""
    require_integers(c=c)
    samples = list(samples)
    if not 2 <= c <= PER_CLASS or len(samples) != CALIBRATION:
        raise ValueError(f"Expected {CALIBRATION} samples and 2 to {PER_CLASS} per class")
    blocks = [samples[i:i + PER_CLASS] for i in range(0, CALIBRATION, PER_CLASS)]
    if all(isinstance(row, dict) and "y" in row for row in samples):
        labels = [{row["y"] for row in block} for block in blocks]
        if any(len(label) != 1 for label in labels) or len(set.union(*labels)) != CLASSES:
            raise ValueError("Samples must hold 10 contiguous classes")
    return [row for block in blocks for row in block[:c]]


def calibrate(X, c, percents):
    """Return (d_w, s_plus, reversal probabilities at n = 600) from c unit vectors per class."""
    require_integers(c=c)
    X = np.asarray(X)
    if c < 2 or X.ndim != 2 or len(X) != CLASSES * c:
        raise ValueError(f"Expected {CLASSES} blocks of {c} vectors, got shape {X.shape}")
    for percent in percents:
        require_integers(percent=percent)
        if not 0 < percent <= 50:
            raise ValueError("Every percent must lie in (0, 50]")
    dw, s_minus = params(distances(X), c)
    s_plus = (len(X) - 1) / len(X) * s_minus
    if s_plus <= GRAM_ATOL:
        raise ValueError("The normal approximation is undefined because s_plus is zero")
    return dw, s_plus, [reversal_probability(dw, s_plus, SIZE, percent / 100) for percent in percents]


# Frozen Step 2 values

def frozen():
    """Return the measured rates, formula predictions, and baseline as arrays."""
    simulations = read_simulations(RESULTS / "simulations.csv")
    actual = cube(simulations, "increased") / simulations[0]["draws"]
    formula = cube(read_predictions(PREDICTIONS / "predictions.csv"), "predicted")
    fixed = np.array([float(row["reversal_rate"]) for row in read_csv(BASELINE / "baseline.csv")])
    return actual, formula, fixed.reshape(len(METHODS), len(RATES))


def error(predicted, actual):
    """Return absolute errors in percentage points."""
    return absolute_errors(predicted, np.zeros((len(METHODS), len(RATES))), actual)[0]


def cells(count):
    """Yield (t, rate index, representation index) in file order."""
    return np.ndindex(count, len(RATES), len(METHODS))


# Experiment 1

def simulate(bases, matrices, draws=DRAWS, batch=BATCH):
    """Count rises on the 100 calibration texts. All representations share the replacements."""
    rows = []
    for base in bases:
        D = {name: distances(dense(matrix, course.positions(base["samples"], index)))
             for name, (matrix, index) in matrices.items()}
        for j, percent in enumerate(RATES):
            m, seed = PER_CLASS * percent // 100, REPLACEMENT_SEED + len(RATES) * base["t"] + j
            rises = dict.fromkeys(D, 0)
            for changes in change_batches(m, seed, draws, batch):
                for name, matrix in D.items():
                    rises[name] += reversals(matrix, changes)[0]
            rows.extend({"t": base["t"], "percent": percent, "representation": name, "seed": seed,
                         "draws": draws, "increased": count} for name, count in rises.items())
        if base["t"] % 10 == 0:
            print(f"simulated base {base['t']}", flush=True)
    return rows


def exp1_tables(rows, actual, formula):
    k, draws, seed = cube(rows, "increased"), rows[0]["draws"], INTERVAL_SEEDS["exp1"]
    predicted = {"formula": formula, "A": k / draws, "B": scale(k, draws, CALIBRATION, SIZE),
                 "C": leave_one_out(actual)}
    errors = {name: error(values, actual) for name, values in predicted.items()}
    table = [{"t": t, "percent": RATES[j], "representation": METHODS[i], "actual": float(actual[t, i, j]),
              **{name: float(values[t, i, j]) for name, values in predicted.items()},
              **{f"{name}_error": float(values[t, i, j]) for name, values in errors.items()}}
             for t, j, i in cells(len(actual))]
    by_representation = []
    for i, name in enumerate((*METHODS, "all")):
        part = slice(None) if name == "all" else slice(i, i + 1)
        for predictor, values in predicted.items():
            row = {"representation": name, "predictor": predictor,
                   "mean_error": float(errors[predictor][:, part].mean()),
                   "median_error": float(np.median(errors[predictor][:, part])),
                   "mean_signed": float(100 * (values - actual)[:, part].mean())}
            difference = (errors["formula"] - errors[predictor])[:, part].mean(axis=(1, 2))
            by_representation.append({**row, **{f"formula_minus_{key}": value for key, value
                                                in mean_interval(difference, seed).items()}})
    return {"errors": table, "by_representation": by_representation,
            "comparisons": [{"opponent": name, **row} for name in OPPONENTS
                            for row in comparison(errors["formula"], errors[name], seed)]}


def few_rises(rows):
    return sum(row["increased"] < FEW_RISES for row in rows)


# Experiment 3A

def predict_sizes(bases, matrices):
    rows = []
    for name, (matrix, index) in matrices.items():
        for base in bases:
            for c in SIZES:
                samples = first_texts(base["samples"], c)
                X = dense(matrix, course.positions(samples, index))
                dw, s_plus, probabilities = calibrate(X, c, RATES)
                if c == FULL and (dw, s_plus, probabilities) != calibrate_full(X, RATES):
                    raise ValueError("c = 10 differs from the Step 2 calibration")
                rows.extend({"per_class": c, "representation": name, "t": base["t"], "percent": percent,
                             "d_w": dw, "s_plus": s_plus, "predicted": probability}
                            for percent, probability in zip(RATES, probabilities, strict=True))
    return rows


def exp3a_tables(rows, actual, formula, fixed):
    seed = INTERVAL_SEEDS["exp3a"]
    predicted = {c: cube([row for row in rows if row["per_class"] == c], "predicted") for c in SIZES}
    if not np.allclose(predicted[FULL], formula, atol=1e-10, rtol=1e-8):
        raise ValueError("c = 10 differs from the frozen Step 2 predictions")
    errors = {c: error(values, actual) for c, values in predicted.items()}
    fixed_error = error(np.broadcast_to(fixed, actual.shape), actual)
    by_size = []
    for i, name in enumerate((*METHODS, "all")):
        part = slice(None) if name == "all" else slice(i, i + 1)
        for c in SIZES:
            row = {"representation": name, "per_class": c, "texts": CLASSES * c,
                   "mean_error": float(errors[c][:, part].mean()),
                   "median_error": float(np.median(errors[c][:, part])),
                   "mean_signed": float(100 * (predicted[c] - actual)[:, part].mean())}
            for label, reference in (("ten", errors[FULL]), ("fixed", fixed_error)):
                difference = (errors[c] - reference)[:, part].mean(axis=(1, 2))
                row.update({f"minus_{label}_{key}": value for key, value
                            in mean_interval(difference, seed).items() if key != "equivalent"})
            by_size.append(row)
    return {"comparisons": [{**row, "within_margin": row["high"] < MARGIN}
                            for row in comparison(errors[HALF], errors[FULL], seed)], "by_size": by_size}


# Files and the command line

def read_rows(path):
    text = {"representation"}
    whole = {"t", "percent", "seed", "draws", "increased", "per_class"}
    return [{key: value if key in text else int(value) if key in whole else float(value)
             for key, value in row.items()} for row in read_csv(path)]


def check_cover(rows, sizes=(None,)):
    """Every base, rate, and representation must appear once per calibration size."""
    expected = {(c, t, RATES[j], METHODS[i]) for c in sizes for t, j, i in cells(len(frozen()[0]))}
    found = [(row.get("per_class"), row["t"], row["percent"], row["representation"]) for row in rows]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("The stored rows do not cover every cell once")


def tables_from(directory, stage):
    actual, formula, fixed = frozen()
    if stage == EXP1:
        rows = read_rows(directory / "simulations.csv")
        check_cover(rows)
        if any(row["draws"] != DRAWS or not 0 <= row["increased"] <= DRAWS for row in rows):
            raise ValueError("Invalid simulation counts")
        return exp1_tables(rows, actual, formula)
    rows = read_rows(directory / "predictions.csv")
    check_cover(rows, SIZES)
    for row in rows:
        if not course.close(row["predicted"], reversal_probability(
                row["d_w"], row["s_plus"], SIZE, row["percent"] / 100)):
            raise ValueError(f"The prediction does not follow from d_w and s_plus: {row}")
    return exp3a_tables(rows, actual, formula, fixed)


def inputs():
    return {name: value for directory, files in INPUTS.items()
            for name, value in file_hashes(directory, ("SHA256SUMS", *files)).items()}


def settings(stage):
    shared = {"representations": list(METHODS), "percents": list(RATES), "target_size": SIZE,
              "interval": {"draws": 10_000, "percentiles": [2.5, 97.5], "method": "linear"},
              "margin": MARGIN, "families": FAMILIES}
    if stage == EXP1:
        return {**shared, "opponents": OPPONENTS, "draws": DRAWS, "batch": BATCH,
                "calibration_texts": CALIBRATION, "few_rises": FEW_RISES,
                "scaling": "Phi(Phi^-1((k + 0.5) / (draws + 1)) * sqrt(100 / 600))"}
    return {**shared, "per_class": list(SIZES), "primary": [HALF, FULL],
            "subset": "first c calibration texts of every class in drawn order"}


def seeds(stage, bases):
    result = {"interval": INTERVAL_SEEDS[stage.name]}
    if stage == EXP1:
        result["replacement"] = [REPLACEMENT_SEED, REPLACEMENT_SEED + len(RATES) * bases - 1]
    return result


def run(stage):
    record = course.start_run("step3")
    git("ls-files", "--error-unmatch", MODULE, TESTS)
    commits = {directory.name: require_committed(directory, files) for directory, files in INPUTS.items()}
    if stage.exists():
        raise FileExistsError(f"{stage} already exists and will not be overwritten")
    for directory, files in INPUTS.items():
        course.check_directory(directory, files)
    started, bases = perf_counter(), read_calibration()
    matrices = wos_matrices()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{stage.name}-", dir=ROOT) as directory:
        staging = Path(directory) / stage.name
        staging.mkdir()
        if stage == EXP1:
            rows = simulate(bases, matrices)
            course.write_csv(staging / "simulations.csv", rows)
            extra = {"cells_with_few_rises": few_rises(rows)}
        else:
            course.write_csv(staging / "predictions.csv", predict_sizes(bases, matrices))
            extra = {}
        tables = tables_from(staging, stage)  # Build the tables from what is published.
        for name, table in tables.items():
            course.write_csv(staging / f"{name}.csv", table)
        write_json(staging / "run.json", {
            "stage": f"Step 3 {stage.name}", **record, "seed": seeds(stage, len(bases)),
            "seed_note": "Experiment 1 uses default_rng(510000 + 3t + j) in 100 batches. "
                         "Experiment 3A draws nothing. Intervals resample the 100 bases.",
            "stage_commits": commits,
            "input_sha256": {**inputs(), "uv.lock": digest(Path("uv.lock"))},
            "settings": settings(stage), **extra, "seconds": perf_counter() - started,
            "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(stage)
    report(stage, tables)
    print(f"Saved {stage}")


def report(stage, tables):
    for row in tables["comparisons"]:
        print(f"  {row.get('opponent', 'c=5 minus c=10')} without {row['excluded']:<6} "
              f"{row['mean']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}] {row['verdict']}, "
              f"equivalent {row['equivalent']}")


def verify():
    for stage, files in FILES.items():
        if not stage.exists():
            print(f"{stage} does not exist yet, so it was not verified")
            continue
        course.check_directory(stage, files)
        record = read_json(stage / "run.json")
        check_inputs(record, inputs(), stage)
        if (record["settings"] != read_json_text(settings(stage))
                or record["seed"] != seeds(stage, len(read_calibration()))):
            raise ValueError(f"{stage} was built with different settings or seeds")
        if stage == EXP1 and record["cells_with_few_rises"] != few_rises(read_rows(stage / "simulations.csv")):
            raise ValueError("The recorded number of cells with few rises differs")
        tables = tables_from(stage, stage)
        for name, table in tables.items():
            keys = KEYS.get(name) or (("opponent", "excluded") if stage == EXP1 else ("excluded",))
            course.check_table(name, table, read_csv(stage / f"{name}.csv"), keys)
        report(stage, tables)
        print(f"Verified {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("exp1", "exp3a", "verify"))
    command = parser.parse_args().command
    verify() if command == "verify" else run({"exp1": EXP1, "exp3a": EXP3A}[command])


if __name__ == "__main__":
    main()
