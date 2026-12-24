"""Step 3 experiment 2 (more classes, larger n) and experiment 3B (more calibration texts).

sample   draws the new bases of both experiments and saves IDs only.
predict  needs the committed lists and opens the calibration lists only.
score    needs --confirmed and committed predictions that are already on a remote. It opens the
         validation lists for the first time and runs once.
verify   replays the lists and rebuilds every table from the stored counts and predictions.
         No vector is read.
"""

import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..data import read_json, read_jsonl, write_json, write_jsonl
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..metrics import cosine_gram
from ..sampling import draw, sampling_pool
from ..settings import GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import digest
from . import course, wos
from .encode import MODELS, git, input_sha256, load_corpus, write_checksums
from .simulation import check_distances, count_changes, distances, drops, mean_distance, params
from .simulation import predict as reversal_probability
from .step1 import read_json_text
from .step2 import (RATES, check_distinct, check_inputs, eligible_rows, file_hashes, read_e8_rows,
                    require_committed, require_integers, row_id)
from .step2_score import CACHE_FILES, clinc_matrices, cube, published, wos_matrices
from .step3 import comparison, error, mean_interval, scale
from .wos_encode import CACHE, ENCODING, ENCODING_FILES

ROOT = Path("outputs/followup/step3")
RAW = ROOT / "raw"  # Git-ignored.
MODULE, TESTS = "diversity/followup/step3_scale.py", "tests/test_step3_scale.py"

BASES, DRAWS, BATCH = 100, 10_000, 1_000
DOMAINS, VALIDATION, CALIBRATION = 5, 60, 10
FIXED_K = 2  # Classes per domain in the fixed calibration of 100 texts.
LEVELS = {"clinc150": (2, 4, 8, 15), "wos": (2, 4, 8)}  # Classes per domain.
SETTINGS = ("fixed", "growing")
OPPONENTS = ("fifty", "carry", "scaled_carry")
PRIMARY = {"dataset": "clinc150", "n": 4500, "setting": "fixed", "opponent": "fifty"}

SAMPLE_SEEDS = {"clinc150": 600_000, "wos": 605_000, "exp3b": 700_000}  # + t
REPLACEMENT_SEEDS = {"clinc150": 610_000, "wos": 630_000, "exp3b": 710_000}  # + 3 levels t + 3a + j
INTERVAL_SEEDS = {"clinc150": 680_000, "wos": 680_001, "exp3b": 780_001}

B_QUOTA, B_SIZES = 100, (10, 20, 40)  # Experiment 3B: texts per class, calibration texts per class.

STAGES = {
    "exp2-samples": {"run.json", "overlap.csv", *(f"{name}-{part}.jsonl" for name in LEVELS
                                                  for part in ("validation", "calibration"))},
    "exp3b-samples": {"run.json", "overlap.csv", "validation.jsonl", "calibration.jsonl"},
    "exp2-predictions": {"run.json", "predictions.csv"},
    "exp3b-predictions": {"run.json", "predictions.csv"},
    "exp2-results": {"run.json", "simulations.csv", "parameters.csv", "errors.csv", "comparisons.csv",
                     "by_size.csv", "domains.csv"},
    "exp3b-results": {"run.json", "simulations.csv", "errors.csv", "by_size.csv"},
}
EXPERIMENTS = ("exp2", "exp3b")
KEYS = {"overlap": ("dataset", "n"), "errors": ("dataset", "n", "t", "representation", "percent"),
        "comparisons": ("dataset", "n", "setting", "opponent", "excluded"),
        "by_size": ("dataset", "n", "representation", "predictor"), "domains": ("domain",)}
TEXT = {"dataset", "setting", "representation", "predictor", "opponent", "excluded", "domain"}
WHOLE = {"n", "t", "percent", "seed", "draws", "increased", "tied", "decreased", "per_class"}


# Pure functions with independent tests

def split(rows, per_class, validation):
    """Split contiguous classes of per_class rows into validation rows and the rest."""
    require_integers(per_class=per_class, validation=validation)
    rows = list(rows)
    if not 0 < validation < per_class or not rows or len(rows) % per_class:
        raise ValueError(f"Cannot split {len(rows)} rows into classes of {validation} of {per_class}")
    classes = [rows[i:i + per_class] for i in range(0, len(rows), per_class)]
    return [group[:validation] for group in classes], [group[validation:] for group in classes]


def nested(classes, domains, total, k):
    """Return the first k of the total classes of every domain, keeping the order."""
    require_integers(domains=domains, total=total, k=k)
    classes = list(classes)
    if domains < 1 or not 1 <= k <= total or len(classes) != domains * total:
        raise ValueError(f"Expected {domains} x {total} classes and 1 <= k <= {total}")
    return [group for d in range(domains) for group in classes[d * total:d * total + k]]


def check_replacement(classes, b, m, seed, draws, batch):
    require_integers(classes=classes, b=b, m=m, seed=seed, draws=draws, batch=batch)
    if classes < 1 or m < 1 or 2 * m > b or seed < 0 or draws < 1 or batch < 1 or draws % batch:
        raise ValueError(f"Cannot replace {m} of {b} texts in {classes} classes, "
                         f"{draws} draws in batches of {batch}, seed {seed}")


def change_batches(classes, b, m, seed, draws, batch):
    """Yield copy-count changes from one generator, so batches do not affect the result."""
    check_replacement(classes, b, m, seed, draws, batch)
    return _change_batches(classes, b, m, seed, draws, batch)


def _change_batches(classes, b, m, seed, draws, batch):
    rng = np.random.default_rng(seed)
    for _ in range(draws // batch):
        order = rng.random((batch, classes, b)).argsort(axis=2, kind="stable")
        changes = np.zeros(order.shape, dtype=np.int8)
        np.put_along_axis(changes, order[:, :, :m], -1, axis=2)
        np.put_along_axis(changes, order[:, :, m:2 * m], 1, axis=2)
        yield changes.reshape(batch, classes * b)


def count_reversals(D, classes, m, seed, draws, batch):
    """Return how many replacements raise, tie, or lower the mean pairwise distance."""
    D = check_distances(D)
    require_integers(classes=classes)
    if classes < 1 or len(D) % classes:
        raise ValueError(f"Cannot split {len(D)} texts into {classes} classes")
    if np.diag(D).any() or not np.allclose(D, D.T, rtol=0, atol=GRAM_ATOL):
        raise ValueError("Expected a symmetric distance matrix with a zero diagonal")
    total = np.zeros(2, dtype=int)
    for changes in change_batches(classes, len(D) // classes, m, seed, draws, batch):
        total += count_changes(mean_distance(D), drops(D, changes))
    return int(total[0]), int(total[1]), int(draws - total.sum())


def calibrate(X, classes, percents, n):
    """Return (d_w, s_plus, reversal probabilities at size n) from equal contiguous classes."""
    require_integers(classes=classes, n=n)
    if classes < 1 or n < 2 or X.ndim != 2 or not X.shape[0] or X.shape[0] % classes:
        raise ValueError(f"Expected {classes} equal blocks of vectors, got shape {X.shape}")
    dw, s_plus = spread(distances(X), classes)
    return dw, s_plus, formula(dw, s_plus, percents, n)


def spread(D, classes):
    """Return d_w and s_plus, whose mean distances include the text itself."""
    dw, s_minus = params(D, len(D) // classes)
    return dw, (len(D) - 1) / len(D) * s_minus


def formula(dw, s_plus, percents, n):
    for percent in percents:
        require_integers(percent=percent)
        if not 0 < percent <= 50:
            raise ValueError("Every percent must lie in (0, 50]")
    if s_plus <= GRAM_ATOL:
        raise ValueError("The normal approximation is undefined because s_plus is zero")
    return [reversal_probability(dw, s_plus, n, percent / 100) for percent in percents]


def overlap(bases):
    """Describe how many texts any two bases share."""
    bases = [list(base) for base in bases]
    sets = [set(base) for base in bases]
    if len(bases) < 2 or len({len(base) for base in bases}) != 1 or not bases[0] or any(
            len(unique) != len(base) for unique, base in zip(sets, bases, strict=True)):
        raise ValueError("Expected at least two bases of one size without repeated texts")
    shared = [len(a & b) for a, b in combinations(sets, 2)]
    return {"mean": float(np.mean(shared)), "maximum": max(shared),
            "share": float(np.mean(shared)) / len(bases[0]), "distinct": len(set.union(*sets))}


def without_domain(values, domains, name):
    """Return the values of the bases that do not contain the domain."""
    values, domains = list(values), list(domains)
    if len(values) != len(domains):
        raise ValueError("Every base needs one value and one set of domains")
    kept = [value for value, members in zip(values, domains, strict=True) if name not in members]
    if not kept:
        raise ValueError(f"Every base contains {name}")
    return kept


# Sampling. IDs only, no vector is read.

def quota_pool(rows, quota):
    """Group the eligible WOS rows by domain and Y, keeping only Y with the full quota."""
    pool = {}
    for row in eligible_rows(rows):
        pool.setdefault(row["yl1"], {}).setdefault(row["y"], []).append(
            {"id": row_id(row["row"]), "domain": row["yl1"], "label": row["y"]})
    return {domain: groups for domain, groups in (
        (domain, {y: group for y, group in groups.items() if len(group) >= quota})
        for domain, groups in pool.items()) if groups}


def draw_lists(pool, condition, seed_start, label="label", count=BASES):
    """Draw every base and return its validation and calibration records."""
    per_class = condition[2]
    records = {"validation": [], "calibration": []}
    for t in range(count):
        parts = split(draw(pool, condition, seed_start + t), per_class, VALIDATION)
        for name, classes in zip(records, parts, strict=True):
            records[name].append({"t": t, "seed": seed_start + t, "classes": [
                {"domain": group[0]["domain"], "label": group[0][label], "ids": [row["id"] for row in group]}
                for group in classes]})
    check_lists(records, condition)
    return records


def check_lists(records, condition):
    """Check quotas, distinct classes, disjoint texts, and distinct bases."""
    domains, total, per_class = condition
    for held_out, calibration in zip(records["validation"], records["calibration"], strict=True):
        names = [[(group["domain"], group["label"]) for group in part["classes"]]
                 for part in (held_out, calibration)]
        ids = [i for part in (held_out, calibration) for group in part["classes"] for i in group["ids"]]
        blocks = [names[0][d * total:(d + 1) * total] for d in range(domains)]
        if (names[0] != names[1] or len(set(names[0])) != domains * total
                or len({block[0][0] for block in blocks}) != domains
                or any(len({domain for domain, _ in block}) != 1 for block in blocks)
                or any(len(group["ids"]) != VALIDATION for group in held_out["classes"])
                or any(len(group["ids"]) != per_class - VALIDATION for group in calibration["classes"])
                or len(set(ids)) != domains * total * per_class):
            raise ValueError(f"Base {held_out['t']} breaks the sampling rules")
    check_distinct([{"samples": [{"id": i} for i in texts(base, total)]}
                    for base in records["validation"]])


def texts(base, k):
    """Return the ordered IDs of the first k classes of every domain."""
    total = len(base["classes"]) // DOMAINS
    return [i for group in nested(base["classes"], DOMAINS, total, k) for i in group["ids"]]


def build_lists(experiment):
    e8 = read_e8_rows()
    if experiment == "exp3b":
        return {"wos": draw_lists(quota_pool(e8, B_QUOTA), (DOMAINS, 2, B_QUOTA), SAMPLE_SEEDS["exp3b"])}
    per_class = VALIDATION + CALIBRATION
    return {"clinc150": draw_lists(sampling_pool(load_corpus(), per_class), (DOMAINS, 15, per_class),
                                   SAMPLE_SEEDS["clinc150"], "intent"),
            "wos": draw_lists(quota_pool(e8, per_class), (DOMAINS, 8, per_class), SAMPLE_SEEDS["wos"])}


def overlap_table(lists, levels):
    rows = []
    for dataset, records in lists.items():
        bases = records["validation"]
        shared = [len(domain_set(a) & domain_set(b)) for a, b in combinations(bases, 2)]
        rows.extend({"dataset": dataset, "n": DOMAINS * k * VALIDATION,
                     **overlap([texts(base, k) for base in bases]),
                     "mean_shared_domains": float(np.mean(shared))} for k in levels[dataset])
    return rows


def domain_set(base):
    return {group["domain"] for group in base["classes"]}


def levels(experiment):
    return {"wos": (2,)} if experiment == "exp3b" else LEVELS


def list_name(experiment, dataset, part):
    return f"{part}.jsonl" if experiment == "exp3b" else f"{dataset}-{part}.jsonl"


# Prediction from calibration texts

def matrix_loader(dataset):
    return clinc_matrices() if dataset == "clinc150" else wos_matrices()


def rows_of(matrix, index, ids):
    positions = course.positions([{"id": i} for i in ids], index)
    return matrix[positions]


def predict_exp2(dataset, bases, matrices):
    rows = []
    for name, (matrix, index) in matrices.items():
        for base in bases:
            for k in LEVELS[dataset]:
                n = DOMAINS * k * VALIDATION
                for setting, used in zip(SETTINGS, (FIXED_K, k), strict=True):
                    X = rows_of(matrix, index, texts(base, used))
                    rows.extend(prediction_rows(X, DOMAINS * used, n, {
                        "dataset": dataset, "n": n, "setting": setting, "representation": name,
                        "t": base["t"]}))
    return rows


def predict_exp3b(bases, matrices):
    rows = []
    for name, (matrix, index) in matrices.items():
        for base in bases:
            for c in B_SIZES:
                ids = [i for group in base["classes"] for i in group["ids"][:c]]
                rows.extend(prediction_rows(rows_of(matrix, index, ids), len(base["classes"]), 600, {
                    "dataset": "wos", "n": 600, "per_class": c, "representation": name, "t": base["t"]}))
    return rows


def prediction_rows(X, classes, n, key):
    dw, s_plus, probabilities = calibrate(X, classes, RATES, n)
    return [{**key, "percent": percent, "d_w": dw, "s_plus": s_plus, "predicted": probability}
            for percent, probability in zip(RATES, probabilities, strict=True)]


# Scoring from validation texts

def check_first(X, D, change):
    """Score draw 0 from the weighted sum of the vectors and compare it with the identity."""
    n, weights = len(D), 1 + change.astype(np.float64)
    total = np.asarray(X.T @ weights).ravel()
    polluted = (n - total @ total / n) / (n - 1)  # Mean of 1 - cosine over all pairs.
    clean = mean_distance(D)
    gap = abs(clean - polluted - drops(D, change[None])[0])
    if gap > PAIR_ATOL + PAIR_RTOL * abs(clean):
        raise ValueError(f"The replacement identity differs from direct scoring by {gap}")
    return float(gap)


def simulate(dataset, bases, matrices, ks, seed_start, draws=DRAWS, batch=BATCH):
    """Count reversals and measure d_w and s_plus on the validation texts of every size."""
    simulations, parameters, largest = [], [], 0.0
    for base in bases:
        ids = texts(base, ks[-1])
        X = {name: rows_of(matrix, index, ids) for name, (matrix, index) in matrices.items()}
        D = {name: distances(vectors) for name, vectors in X.items()}
        place = {i: p for p, i in enumerate(ids)}
        for a, k in enumerate(ks):
            keep, classes = [place[i] for i in texts(base, k)], DOMAINS * k
            n, whole = len(keep), k == ks[-1]
            part = {name: matrix if whole else matrix[np.ix_(keep, keep)] for name, matrix in D.items()}
            clean = {name: float(mean_distance(matrix)) for name, matrix in part.items()}
            for name, matrix in part.items():
                dw, s_plus = spread(matrix, classes)
                parameters.append({"dataset": dataset, "n": n, "t": base["t"], "representation": name,
                                   "d_w": dw, "s_plus": s_plus})
            for j, percent in enumerate(RATES):
                m = VALIDATION * percent // 100
                seed = seed_start + len(RATES) * (len(ks) * base["t"] + a) + j
                counts = {name: np.zeros(2, dtype=int) for name in part}
                for number, changes in enumerate(change_batches(classes, VALIDATION, m, seed, draws, batch)):
                    for name, matrix in part.items():
                        if number == 0:
                            largest = max(largest, check_first(X[name][keep], matrix, changes[0]))
                        counts[name] += count_changes(clean[name], drops(matrix, changes))
                simulations.extend({
                    "dataset": dataset, "n": n, "t": base["t"], "representation": name, "percent": percent,
                    "seed": seed, "clean_pairwise": clean[name], "draws": draws, "increased": int(up),
                    "tied": int(tied), "decreased": int(draws - up - tied)}
                    for name, (up, tied) in counts.items())
        if base["t"] % 10 == 0:
            print(f"scored {dataset} base {base['t']}", flush=True)
    return simulations, parameters, largest


# Tables, derived only from published files

def select(rows, **values):
    return [row for row in rows if all(row[key] == value for key, value in values.items())]


def parts():
    """Return (name, slice) for every representation and for all of them together."""
    return [*((name, slice(i, i + 1)) for i, name in enumerate(METHODS)), ("all", slice(None))]


def size_row(key, name, predictor, predicted, actual, part):
    errors = error(predicted, actual)[:, part]
    values = 100 * (predicted - actual)[:, part]
    return {**key, "representation": name, "predictor": predictor,
            "mean_predicted": float(100 * predicted[:, part].mean()),
            "mean_actual": float(100 * actual[:, part].mean()), "mean_error": float(errors.mean()),
            "median_error": float(np.median(errors)), "mean_signed": float(values.mean())}


def difference(prefix, first, second, actual, part, seed):
    """Compare the errors of two predictors, first minus second."""
    values = (error(first, actual) - error(second, actual))[:, part].mean(axis=(1, 2))
    return {f"{prefix}_{label}": value for label, value in mean_interval(values, seed).items()
            if label != "equivalent"}


def error_rows(key, predictors, actual):
    errors = {name: error(values, actual) for name, values in predictors.items()}
    return [{**key, "t": t, "representation": METHODS[i], "percent": RATES[j],
             "actual": float(actual[t, i, j]),
             **{name: float(values[t, i, j]) for name, values in predictors.items()},
             **{f"{name}_error": float(values[t, i, j]) for name, values in errors.items()}}
            for t, j, i in np.ndindex(len(actual), len(RATES), len(METHODS))]


def rates(simulations):
    return cube(simulations, "increased") / simulations[0]["draws"]


def known_parameters(parameters, n):
    """Return the formula values at the d_w and s_plus of the validation texts."""
    rows = [{**row, "percent": percent, "predicted": probability} for row in parameters
            for percent, probability in zip(RATES, formula(row["d_w"], row["s_plus"], RATES, n), strict=True)]
    return cube(rows, "predicted")


def exp2_tables(simulations, parameters, predictions, domains):
    errors, comparisons, by_size, domain_rows = [], [], [], []
    for dataset, ks in LEVELS.items():
        seed, base_counts = INTERVAL_SEEDS[dataset], select(simulations, dataset=dataset, n=600)
        carry = rates(base_counts)
        counted = cube(base_counts, "increased")
        for k in ks:
            n = DOMAINS * k * VALIDATION
            key = {"dataset": dataset, "n": n}
            actual = rates(select(simulations, **key))
            used = select(predictions, **key)
            known = select(parameters, **key)
            predictors = {
                **{name: cube(select(used, setting=name), "predicted") for name in SETTINGS},
                "known": known_parameters(known, n), "fifty": np.full(actual.shape, 0.5),
                "carry": carry, "scaled_carry": scale(counted, base_counts[0]["draws"], 600, n)}
            errors.extend(error_rows(key, predictors, actual))
            if n > 600:  # At 600 the carried rate is the measured rate itself.
                comparisons.extend({**key, "setting": setting, "opponent": opponent, **row}
                                   for setting in SETTINGS for opponent in OPPONENTS
                                   for row in comparison(error(predictors[setting], actual),
                                                         error(predictors[opponent], actual), seed))
            measured = {field: per_representation(known, field) for field in ("d_w", "s_plus")}
            estimated = {"known": measured, **{
                name: {field: per_representation(select(used, setting=name, percent=RATES[0]), field)
                       for field in measured} for name in SETTINGS}}
            for name, part in parts():
                for predictor, values in predictors.items():
                    row = {**size_row(key, name, predictor, values, actual, part),
                           **difference("fixed_minus", predictors["fixed"], values, actual, part, seed)}
                    estimates = estimated.get(predictor, {})
                    for field in ("d_w", "s_plus"):
                        value = estimates.get(field)
                        row[f"mean_{field}"] = float(value[:, part].mean()) if value is not None else np.nan
                        row[f"{field}_ratio"] = (float((value / measured[field])[:, part].mean())
                                                 if value is not None else np.nan)
                    by_size.append(row)
            if (dataset, n) == (PRIMARY["dataset"], PRIMARY["n"]):
                values = (error(predictors[PRIMARY["setting"]], actual)
                          - error(predictors[PRIMARY["opponent"]], actual)).mean(axis=(1, 2))
                for name in sorted(set.union(*domains)):
                    kept = without_domain(values, domains, name)
                    domain_rows.append({"domain": name, "bases": len(kept), "mean": float(np.mean(kept))})
    return {"errors": errors, "comparisons": comparisons, "by_size": by_size, "domains": domain_rows}


def per_representation(rows, field):
    """Arrange one value per base and representation as (base, representation)."""
    values = {(row["t"], row["representation"]): row[field] for row in rows}
    return np.array([[values[t, name] for name in METHODS] for t in range(len(values) // len(METHODS))])


def exp3b_tables(simulations, predictions):
    key, seed, actual = {"dataset": "wos", "n": 600}, INTERVAL_SEEDS["exp3b"], rates(simulations)
    predictors = {f"c{c}": cube(select(predictions, per_class=c), "predicted") for c in B_SIZES}
    return {"errors": error_rows(key, predictors, actual),
            "by_size": [{**size_row(key, name, predictor, values, actual, part),
                         **difference("minus_c10", values, predictors["c10"], actual, part, seed)}
                        for name, part in parts() for predictor, values in predictors.items()]}


# Files and the command line

def read_rows(path):
    return [{key: value if key in TEXT else int(value) if key in WHOLE else float(value)
             for key, value in row.items()} for row in read_csv(path)]


def check_cover(rows, keys, expected):
    found = [tuple(row[key] for key in keys) for row in rows]
    if len(found) != len(expected) or set(found) != set(expected):
        raise ValueError(f"The stored rows do not cover every {', '.join(keys)} once")


def sizes(experiment):
    return [(dataset, DOMAINS * k * VALIDATION) for dataset, ks in levels(experiment).items() for k in ks]


def read_predictions(experiment, directory):
    rows = read_rows(directory / "predictions.csv")
    field = "setting" if experiment == "exp2" else "per_class"
    check_cover(rows, ("dataset", "n", field, "representation", "t", "percent"),
                [(dataset, n, choice, name, t, percent) for dataset, n in sizes(experiment)
                 for choice in (SETTINGS if experiment == "exp2" else B_SIZES)
                 for name in METHODS for t in range(BASES) for percent in RATES])
    for row in rows:
        if not course.close(row["predicted"], reversal_probability(
                row["d_w"], row["s_plus"], row["n"], row["percent"] / 100)):
            raise ValueError(f"The prediction does not follow from d_w and s_plus: {row}")
    return rows


def read_simulations(experiment, directory):
    rows = read_rows(directory / "simulations.csv")
    check_cover(rows, ("dataset", "n", "representation", "t", "percent"),
                [(dataset, n, name, t, percent) for dataset, n in sizes(experiment)
                 for name in METHODS for t in range(BASES) for percent in RATES])
    if any(row["draws"] != DRAWS or row["increased"] + row["tied"] + row["decreased"] != DRAWS
           or min(row["increased"], row["tied"], row["decreased"]) < 0 for row in rows):
        raise ValueError("Invalid simulation counts")
    return rows


def result_tables(experiment, directory):
    simulations = read_simulations(experiment, directory)
    predictions = read_predictions(experiment, ROOT / f"{experiment}-predictions")
    if experiment == "exp3b":
        return exp3b_tables(simulations, predictions)
    parameters = read_rows(directory / "parameters.csv")
    check_cover(parameters, ("dataset", "n", "representation", "t"),
                [(dataset, n, name, t) for dataset, n in sizes(experiment)
                 for name in METHODS for t in range(BASES)])
    bases = read_jsonl(ROOT / "exp2-samples" / "clinc150-validation.jsonl")
    return exp2_tables(simulations, parameters, predictions, [domain_set(base) for base in bases])


def inputs(experiment, stage):
    """Return the hashes of the committed files that a stage depends on."""
    result = file_hashes(wos.OUTPUT, ("SHA256SUMS", "rows.csv"))
    if experiment == "exp2":
        result.update({key: value for key, value in input_sha256().items() if key != "uv.lock"})
    if stage != "samples":
        names = STAGES[f"{experiment}-samples"]
        if stage == "predictions":  # The validation lists stay closed.
            names = {name for name in names if "validation" not in name}
        result.update(file_hashes(ROOT / f"{experiment}-samples", ("SHA256SUMS", *names)))
        result.update(file_hashes(ENCODING, ("SHA256SUMS", *ENCODING_FILES)))
        result[course.FULL_RUN.as_posix()] = digest(course.FULL_RUN)
    if stage == "results":
        result.update(file_hashes(ROOT / f"{experiment}-predictions",
                                  ("SHA256SUMS", *STAGES[f"{experiment}-predictions"])))
    return result


def settings(experiment):
    shared = {"representations": list(METHODS), "percents": list(RATES), "bases": BASES,
              "validation_per_class": VALIDATION, "draws": DRAWS, "domains": DOMAINS}
    if experiment == "exp3b":
        return {**shared, "condition": [DOMAINS, 2, B_QUOTA], "calibration_per_class": list(B_SIZES),
                "status": "descriptive, run after seeing experiment 3A"}
    return {**shared, "classes_per_domain": LEVELS, "calibration_per_class": CALIBRATION,
            "fixed_calibration": f"first {FIXED_K} classes per domain", "primary": PRIMARY}


def seeds(experiment):
    names = LEVELS if experiment == "exp2" else ("exp3b",)
    return {name: {"sampling": SAMPLE_SEEDS[name], "replacement": REPLACEMENT_SEEDS[name],
                   "interval": INTERVAL_SEEDS[name]} for name in names}


def begin():
    record = course.start_run("step3_scale")
    git("ls-files", "--error-unmatch", MODULE, TESTS)
    return record


def check_absent(stage):
    for experiment in EXPERIMENTS:
        if (ROOT / f"{experiment}-{stage}").exists():
            raise FileExistsError(f"{experiment}-{stage} already exists and will not be overwritten")


def check_caches():
    missing = [str(root / key / name) for root in (CACHE, course.FP32) for key in MODELS
               for name in CACHE_FILES if not (root / key / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing cache files: {', '.join(missing)}")


def save(experiment, stage, record, write):
    """Write one stage directory atomically. write(staging) returns extra run.json fields."""
    target, started = ROOT / f"{experiment}-{stage}", perf_counter()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=ROOT) as directory:
        staging = Path(directory) / target.name
        staging.mkdir()
        extra = write(staging)
        write_json(staging / "run.json", {
            "stage": f"Step 3 {experiment} {stage}", **record, "seed": seeds(experiment),
            "seed_note": "Bases use seed + t. Replacements use seed + 3(levels t + level) + rate. "
                         "Intervals resample the 100 bases.",
            "input_sha256": {**inputs(experiment, stage), "uv.lock": digest(Path("uv.lock"))},
            "settings": settings(experiment), **extra, "seconds": perf_counter() - started,
            "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        if {path.name for path in staging.iterdir()} != STAGES[target.name] | {"SHA256SUMS"}:
            raise ValueError(f"Unexpected files in {target}")
        staging.rename(target)
    print(f"Saved {target}", flush=True)


def write_lists(experiment, staging):
    lists = build_lists(experiment)
    for dataset, records in lists.items():
        for part, rows in records.items():
            write_jsonl(staging / list_name(experiment, dataset, part), rows)
    course.write_csv(staging / "overlap.csv", overlap_table(lists, levels(experiment)))
    return {}


def sample():
    record = begin()
    check_absent("samples")
    for experiment in EXPERIMENTS:
        save(experiment, "samples", record, lambda staging: write_lists(experiment, staging))


def committed(*stages):
    return {f"{experiment}-{stage}": require_committed(ROOT / f"{experiment}-{stage}",
                                                       STAGES[f"{experiment}-{stage}"])
            for stage in stages for experiment in EXPERIMENTS}


def read_part(experiment, dataset, part):
    """Read one list after checking only that file against SHA256SUMS."""
    directory, name = ROOT / f"{experiment}-samples", list_name(experiment, dataset, part)
    lines = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if f"{digest(directory / name)}  {name}" not in lines:
        raise ValueError(f"Checksum mismatch: {directory / name}")
    return read_jsonl(directory / name)


def predict():
    record = {**begin(), "stage_commits": committed("samples")}
    check_absent("predictions")
    check_caches()
    rows = {"exp2": []}
    clinc = matrix_loader("clinc150")
    rows["exp2"].extend(predict_exp2("clinc150", read_part("exp2", "clinc150", "calibration"), clinc))
    del clinc
    matrices = matrix_loader("wos")
    rows["exp2"].extend(predict_exp2("wos", read_part("exp2", "wos", "calibration"), matrices))
    rows["exp3b"] = predict_exp3b(read_part("exp3b", "wos", "calibration"), matrices)
    for experiment in EXPERIMENTS:
        def write(staging):
            course.write_csv(staging / "predictions.csv", rows[experiment])
            read_predictions(experiment, staging)
            return {}
        save(experiment, "predictions", record, write)
    print("Commit the predictions, then stop until the researcher has pushed and confirmed them.")


def score(confirmed):
    if not confirmed:
        raise ValueError("Scoring needs --confirmed after the researcher has confirmed the predictions")
    record = begin()
    commits = committed("samples", "predictions")
    for experiment in EXPERIMENTS:
        commit = commits[f"{experiment}-predictions"]
        if not published(commit):
            raise ValueError(f"Push the predictions commit {commit} before scoring")
        for stage in ("samples", "predictions"):
            course.check_directory(ROOT / f"{experiment}-{stage}", STAGES[f"{experiment}-{stage}"])
    check_absent("results")
    if RAW.exists():
        raise FileExistsError(f"{RAW} holds the counts of an earlier run. Scoring runs only once.")
    check_caches()
    record.update(confirmed=confirmed, stage_commits=commits)
    simulations, parameters, gaps = {name: [] for name in EXPERIMENTS}, [], {}
    for dataset in LEVELS:
        matrices = matrix_loader(dataset)
        rows, measured, gaps[f"exp2-{dataset}"] = simulate(
            dataset, read_part("exp2", dataset, "validation"), matrices, LEVELS[dataset],
            REPLACEMENT_SEEDS[dataset])
        simulations["exp2"].extend(rows)
        parameters.extend(measured)
        if dataset == "wos":
            simulations["exp3b"], _, gaps["exp3b"] = simulate(
                dataset, read_part("exp3b", dataset, "validation"), matrices, (2,),
                REPLACEMENT_SEEDS["exp3b"])
        del matrices
    RAW.mkdir(parents=True, exist_ok=True)  # Local copy, so a later error cannot lose the counts.
    for name, rows in (*simulations.items(), ("parameters", parameters)):
        course.write_csv(RAW / f"{name}.csv", rows)
    for experiment in EXPERIMENTS:
        def write(staging):
            course.write_csv(staging / "simulations.csv", simulations[experiment])
            if experiment == "exp2":
                course.write_csv(staging / "parameters.csv", parameters)
            for name, table in result_tables(experiment, staging).items():
                course.write_csv(staging / f"{name}.csv", table)
            return {"first_draw_max_identity_gap": {name: value for name, value in gaps.items()
                                                    if name.startswith(experiment)}}
        save(experiment, "results", record, write)
    report()


def report():
    print("Formula error minus opponent error, percentage points")
    for row in read_csv(ROOT / "exp2-results" / "comparisons.csv"):
        if all(row[key] == str(value) for key, value in PRIMARY.items()):
            print(f"  primary, without {row['excluded']:<6} {float(row['mean']):+.3f} "
                  f"[{float(row['low']):+.3f}, {float(row['high']):+.3f}] {row['verdict']}, "
                  f"equivalent {row['equivalent']}")


def verify():
    for experiment in EXPERIMENTS:
        for stage in ("samples", "predictions", "results"):
            directory = ROOT / f"{experiment}-{stage}"
            if not directory.exists():
                print(f"{directory} does not exist yet, so it was not verified")
                continue
            course.check_directory(directory, STAGES[directory.name])
            record = read_json(directory / "run.json")
            check_inputs(record, inputs(experiment, stage), directory)
            if (record["settings"] != read_json_text(settings(experiment))
                    or record["seed"] != seeds(experiment)):
                raise ValueError(f"{directory} was built with different settings or seeds")
            if stage == "samples":
                lists = build_lists(experiment)
                for dataset, parts_ in lists.items():
                    for part, rows in parts_.items():
                        if read_jsonl(directory / list_name(experiment, dataset, part)) != rows:
                            raise ValueError(f"The stored {dataset} {part} list differs from a replay")
                tables = {"overlap": overlap_table(lists, levels(experiment))}
            else:
                tables = result_tables(experiment, directory) if stage == "results" else {}
                if stage == "predictions":
                    read_predictions(experiment, directory)
            for name, table in tables.items():
                course.check_table(name, table, read_csv(directory / f"{name}.csv"), KEYS[name])
            print(f"Verified {directory}")
    if (ROOT / "exp2-results").exists():
        report()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("sample", "predict", "score", "verify"))
    parser.add_argument("--confirmed", action="store_true",
                        help="score only: the researcher has pushed and confirmed the predictions")
    arguments = parser.parse_args()
    if arguments.command == "score":
        score(arguments.confirmed)
    else:
        {"sample": sample, "predict": predict, "verify": verify}[arguments.command]()


if __name__ == "__main__":
    main()
