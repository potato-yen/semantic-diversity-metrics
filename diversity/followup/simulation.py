"""E2, E3, E6, E7: replacement identity, reversal simulations, 100-text calibration, intervals."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

from ..data import read_json, read_jsonl, write_json, write_jsonl
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..metrics import cosine_gram
from ..settings import EIGENVALUE_ATOL, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import digest
from . import course, explore, frozen
from .encode import CORPUS_SHA256, git, input_sha256, load_corpus, write_checksums

OUTPUT = Path("outputs/followup")
GROUPS = 10
SIZES = (300, 600)
PERCENTS = (10, 30, 50)
BASES = 60
VALIDATION, CALIBRATION = 60, 10  # Texts per intent in the [21, t] selections.
DRAWS = {7: 2_000, 23: 1_000, 31: 10_000}  # Replacement draws per cell, by stream prefix.
OVERALL_BOOTSTRAP, METHOD_BOOTSTRAP, INTERVAL_DRAWS = 10_000, 5_000, 10_000
CELL = ["sample_size", "representation", "percent"]
METRICS = ("pairwise", "vendi", "qinf")
SEEDS = {"replacements": "[7,t] for E2 and E3, [23,t,percent] for E7, [31,t,n,percent] for E6",
         "selections": "[21,t]", "confidence_overall": 1, "confidence_by_representation": 2,
         "prediction_new_bases": 24}

PACKAGES = {  # Every package holds its own lists, replay hashes, raw tables, and derived tables.
    "E2": {"stage": "E2 replacement identity and expected drop", "lists": ("bases",), "streams": (7,),
           "raw": ("pairs", "simulations"), "tables": ("expectation", "summary")},
    "E3": {"stage": "E3 simulated reversal rates and formula error", "lists": ("bases", "selections"),
           "streams": (7, 31), "raw": ("simulations", "predictions"),
           "tables": ("summary", "formula_error", "formula_summary")},
    "E6": {"stage": "E6 reversal rates predicted from 100 texts", "lists": ("selections",),
           "streams": (31,), "raw": ("predictions",), "tables": ("errors", "summary")},
    "E7": {"stage": "E7 confidence and prediction intervals", "lists": ("bases",), "streams": (23,),
           "raw": ("pairs", "draws"), "tables": ("confidence_intervals", "prediction_intervals")},
}
ROWS = {"pairs": 900, "simulations": 900, "predictions": 1_800, "draws": 60_000}
KEYS = {"pairs": ["sample_size", "subset_id", "representation"],
        "simulations": ["t", "representation", "percent"],
        "predictions": ["t", "sample_size", "representation", "percent"], "draws": ["t", "draw"]}

# Rounded exploratory results, listed only for comparison. Rates and errors are percentages.
HISTORICAL_RATES = {
    300: {"tfidf": (22, 9, 4), "minilm": (39, 32, 27), "bge": (45, 41, 38), "qwen": (46, 42, 40),
          "qwen4b": (46, 44, 42)},
    600: {"tfidf": (29, 17, 11), "minilm": (42, 36, 32), "bge": (46, 44, 42), "qwen": (47, 44, 43),
          "qwen4b": (47, 46, 44)}}
HISTORICAL_ERRORS = {  # Formula median and 90th percentile, then the constant baseline.
    "tfidf": (2.1, 4.9, 2.3, 5.0), "minilm": (0.9, 2.0, 1.2, 2.8), "bge": (0.6, 1.2, 0.5, 1.5),
    "qwen": (0.4, 1.1, 0.6, 1.2), "qwen4b": (0.5, 1.2, 0.5, 1.2), "all": (0.7, 2.4, 0.7, 2.8)}
HISTORICAL_CONFIDENCE = {
    "pairwise": {"all": (36.1, 32.2, 39.9), "tfidf": (13.9, 9.4, 18.9), "minilm": (32.2, 25.6, 39.4),
                 "bge": (38.9, 32.8, 45.0), "qwen": (45.6, 37.8, 53.3), "qwen4b": (50.0, 42.2, 57.2)},
    "qinf_minus_vendi": {
        "all": (37.1, 33.3, 41.1), "tfidf": (22.2, 16.7, 28.3), "minilm": (31.7, 24.4, 39.4),
        "bge": (39.4, 33.3, 45.6), "qwen": (45.0, 37.2, 52.8), "qwen4b": (47.2, 39.4, 55.0)}}
HISTORICAL_PREDICTION = {"fixed_bases": (288, 364), "new_bases": (289, 365)}


# Distances and the replacement formulas

def distances(vectors):
    distance = 1 - np.clip(cosine_gram(vectors), -1, 1)
    np.fill_diagonal(distance, 0)
    return distance


def check_distances(D):
    D = np.asarray(D, dtype=np.float64)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or len(D) < 2 or not np.isfinite(D).all():
        raise ValueError("Expected a finite square distance matrix")
    return D


def check_distance_matrix(D):
    """Check the contract of a general distance matrix: finite, square, symmetric up to
    GRAM_ATOL, zero diagonal, and no entry below -GRAM_ATOL. No upper bound or positive
    semidefiniteness is required, because params and drop hold for any such matrix."""
    D = check_distances(D)
    if np.diag(D).any() or not np.allclose(D, D.T, rtol=0, atol=GRAM_ATOL):
        raise ValueError("Expected a symmetric distance matrix with a zero diagonal")
    if (D < -GRAM_ATOL).any():
        raise ValueError("Distances must not be negative")
    return D


def check_change(e, n):
    """One copy-count change per text: whole numbers of at least -1 that sum to zero."""
    e = np.asarray(e, dtype=np.float64)
    if e.shape != (n,) or not np.isfinite(e).all():
        raise ValueError(f"Expected {n} finite copy-count changes, got shape {e.shape}")
    if not np.array_equal(e, np.round(e)) or (e < -1).any() or e.sum() != 0:
        raise ValueError("Copy-count changes must be whole numbers of at least -1 that sum to zero")
    return e


def params(D, b):
    """Return (d_w, s_w), with s_w from mean distances that exclude the text itself."""
    D = check_distance_matrix(D)
    n = len(D)
    if b < 2 or n % b:
        raise ValueError(f"Cannot split {n} texts into groups of {b}")
    within = [D[i:i + b, i:i + b].sum() / (b * (b - 1)) for i in range(0, n, b)]
    means = (D.sum(axis=1) / (n - 1)).reshape(-1, b)
    return float(np.mean(within)), float(np.sqrt(means.var(axis=1, ddof=1).mean()))


def drops(D, changes):
    """Clean minus polluted mean pairwise distance, one value per row of copy-count changes.

    No input check: this is the inner loop of every simulation. Callers validate D and the
    changes once, as drop, step2.reversals and step3_scale.count_reversals do."""
    n = len(D)
    changes = changes.astype(np.float64, copy=False)
    linear = changes @ D.sum(axis=1)
    quadratic = np.einsum("ij,ij->i", changes @ D, changes)
    return -(2 * linear + quadratic) / (n * (n - 1))


def drop(D, e):
    D = check_distance_matrix(D)
    return float(drops(D, check_change(e, len(D))[None])[0])


def predict(dw, sw, n, r):
    """Historical approximation: s_w excludes the text itself and is not rescaled."""
    dw, sw, n, r = (np.asarray(value, dtype=np.float64) for value in (dw, sw, n, r))
    if not (np.isfinite(dw).all() and np.isfinite(sw).all() and (sw > 0).all()):
        raise ValueError("The normal approximation needs finite d_w and positive s_w")
    if not ((n > 0).all() and (r >= 0).all() and (r <= 0.5).all()):
        raise ValueError("Expected a positive size and a rate in [0, 0.5]")
    result = norm.cdf(-dw * np.sqrt(r / (2 * n)) / sw)
    return result if np.ndim(result) else float(result)


# Subset lists and replacement streams. None of these read vectors.

def frozen_bases(ledgers):
    """List the clean C subsets in ledger order, with texts sorted stably by intent."""
    bases = []
    for item in ledgers:
        if item["experiment"] != "C" or item["level"] != 0:
            continue
        intents = np.array([sample["intent"] for sample in item["samples"]])
        order = np.argsort(intents, kind="stable")
        blocks = intents[order].reshape(GROUPS, -1)
        if (blocks != blocks[:, :1]).any() or len(set(blocks[:, 0])) != GROUPS:
            raise ValueError(f"{item['subset_id']} does not have {GROUPS} equal intents")
        bases.append({"t": len(bases), "sample_size": item["sample_size"],
                      "baseline_id": item["subset_id"], "sampling_seed": item["seed"],
                      "intents": blocks[:, 0].tolist(),
                      "ids": [item["samples"][i]["id"] for i in order]})
    if [base["sample_size"] for base in bases] != [n for n in SIZES for _ in range(BASES // 2)]:
        raise ValueError("Unexpected number or order of clean C subsets")
    return bases


def draw_selections(rows):
    """Draw validation and calibration texts. n=300 uses the first half of each validation block."""
    labels = np.array([row["intent"] for row in rows])
    intents, selections = np.unique(labels), []
    for t in range(BASES):
        rng = np.random.default_rng([21, t])
        chosen, validation, calibration = rng.permutation(intents)[:GROUPS], [], []
        for intent in chosen:
            order = rng.permutation(np.flatnonzero(labels == intent))
            validation.extend(order[:VALIDATION])
            calibration.extend(order[VALIDATION:VALIDATION + CALIBRATION])
        if len(validation) != GROUPS * VALIDATION or len(calibration) != GROUPS * CALIBRATION:
            raise ValueError("An intent has too few texts")
        selections.append({"t": t, "seed": [21, t], "intents": chosen.tolist(),
                           "validation_ids": [rows[i]["id"] for i in validation],
                           "calibration_ids": [rows[i]["id"] for i in calibration]})
    return selections


def draw_replacements(rng, stream, n, percent):
    """Return random keys and copy-count changes. Each group removes m texts and copies the next m."""
    b = n // GROUPS
    m = b * percent // 100
    keys = rng.random((DRAWS[stream], GROUPS, b), dtype=np.float32 if stream == 31 else np.float64)
    order = keys.argsort(axis=2)  # Default sort, as in the exploratory scripts.
    changes = np.zeros(keys.shape, dtype=np.int8)
    np.put_along_axis(changes, order[:, :, :m], -1, axis=2)
    np.put_along_axis(changes, order[:, :, m:2 * m], 1, axis=2)
    return keys, changes.reshape(-1, n)


def replacement_stream(stream, t, n):
    """Yield (percent, changes, replay record) for one base."""
    shared = np.random.default_rng([7, t]) if stream == 7 else None
    for call, percent in enumerate(PERCENTS, start=1):
        seed = {7: [7, t], 23: [23, t, percent], 31: [31, t, n, percent]}[stream]
        keys, changes = draw_replacements(shared or np.random.default_rng(seed), stream, n, percent)
        yield percent, changes, {
            "stream": stream, "t": t, "sample_size": n, "percent": percent,
            "seed": " ".join(map(str, seed)), "call": call if stream == 7 else 1,
            "key_dtype": str(keys.dtype), "key_shape": " ".join(map(str, keys.shape)),
            "keys_sha256": sha256(keys).hexdigest(), "changes_sha256": sha256(changes).hexdigest()}


# Computation from vectors

def count_changes(clean, drop_values):
    """Count rises and ties with the shared tolerance."""
    tolerance = PAIR_ATOL + PAIR_RTOL * abs(clean)
    return int((drop_values < -tolerance).sum()), int((np.abs(drop_values) <= tolerance).sum())


def mean_distance(D):
    return D.sum() / (len(D) * (len(D) - 1))


def score_pairs(base, polluted, index, matrix, representation, D):
    """Score one clean subset and its polluted versions, and apply the identity to each."""
    def scores(ids):
        vectors = matrix[[index[sample_id] for sample_id in ids]]
        return explore.scores(vectors.toarray() if sparse.issparse(vectors) else vectors)

    clean = scores(base["ids"])
    place = {sample_id: i for i, sample_id in enumerate(base["ids"])}
    for item in polluted:
        changes = np.zeros(len(D))
        for entry in item["replacements"]:
            changes[place[entry["removed_id"]]] -= 1
            changes[place[entry["source_id"]]] += 1
        values = scores([sample["id"] for sample in item["samples"]])
        yield {"sample_size": base["sample_size"], "baseline_id": base["baseline_id"],
               "subset_id": item["subset_id"], "percent": item["level"],
               "representation": representation,
               **{f"{metric}_{kind}": source[metric] for metric in METRICS
                  for kind, source in (("clean", clean), ("polluted", values))},
               "identity_drop": drop(D, changes)}


def compute(ledgers, bases, selections, index, matrices):
    """Compute the raw tables once. All representations share every subset and replacement."""
    raw, replay = {name: [] for name in ROWS}, []
    polluted = defaultdict(list)
    for item in ledgers:
        if item["experiment"] == "C" and item["level"] != 0:
            polluted[item["sample_size"], item["baseline_id"]].append(item)

    def distance_sets(ids):
        positions = [index[sample_id] for sample_id in ids]
        return {name: distances(matrix[positions]) for name, matrix in matrices.items()}

    for base in bases:
        t, n = base["t"], base["sample_size"]
        D = distance_sets(base["ids"])
        spread = {name: params(value, n // GROUPS) for name, value in D.items()}
        for name in matrices:
            raw["pairs"].extend(score_pairs(base, polluted[n, base["baseline_id"]], index,
                                            matrices[name], name, D[name]))
        for percent, changes, record in replacement_stream(7, t, n):
            replay.append(record)
            for name in matrices:
                values = drops(D[name], changes)
                increased, tied = count_changes(mean_distance(D[name]), values)
                raw["simulations"].append({
                    "t": t, "sample_size": n, "representation": name, "percent": percent,
                    "draws": len(values), "d_w": spread[name][0], "s_minus": spread[name][1],
                    "mean_drop": values.mean(), "std_drop": values.std(ddof=1),
                    "increased": increased, "tied": tied})
        reversals = {name: np.zeros(DRAWS[23], dtype=int) for name in matrices}
        for percent, changes, record in replacement_stream(23, t, n):
            replay.append(record)
            for name in matrices:
                tolerance = PAIR_ATOL + PAIR_RTOL * mean_distance(D[name])
                reversals[name] += drops(D[name], changes) < -tolerance
        raw["draws"].extend({"t": t, "sample_size": n, "draw": draw,
                             **{name: int(values[draw]) for name, values in reversals.items()}}
                            for draw in range(DRAWS[23]))
        if t % 10 == 9:
            print(f"frozen bases: {t + 1}/{len(bases)}", flush=True)

    for selection in selections:
        t = selection["t"]
        full = distance_sets(selection["validation_ids"])
        calibration = {name: params(value, CALIBRATION)
                       for name, value in distance_sets(selection["calibration_ids"]).items()}
        for n in SIZES:
            keep = np.arange(GROUPS * VALIDATION).reshape(GROUPS, -1)[:, :n // GROUPS].ravel()
            D = {name: value[np.ix_(keep, keep)] for name, value in full.items()}
            spread = {name: params(value, n // GROUPS) for name, value in D.items()}
            for percent, changes, record in replacement_stream(31, t, n):
                replay.append(record)
                for name in matrices:
                    increased, tied = count_changes(mean_distance(D[name]), drops(D[name], changes))
                    raw["predictions"].append({
                        "t": t, "sample_size": n, "representation": name, "percent": percent,
                        "draws": len(changes), "increased": increased, "tied": tied,
                        "d_w": spread[name][0], "s_minus": spread[name][1],
                        "d_w_calibration": calibration[name][0],
                        "s_minus_calibration": calibration[name][1]})
        if t % 10 == 9:
            print(f"selections: {t + 1}/{len(selections)}", flush=True)
    return {name: pd.DataFrame(rows) for name, rows in raw.items()}, pd.DataFrame(replay)


# Tables derived from the raw tables alone

def matches(value, historical, unit):
    """Whether a value rounds to the published exploratory number."""
    return bool(abs(value - historical) <= unit / 2 + PAIR_ATOL)


def build_e2(raw):
    simulated, pairs = raw["simulations"], raw["pairs"]
    expectation = simulated[["t", *CELL, "draws", "mean_drop"]].copy()
    expectation["expected_drop"] = (2 * simulated["percent"] / 100 * simulated["d_w"]
                                    / (simulated["sample_size"] - 1))
    expectation["standard_error"] = simulated["std_drop"] / np.sqrt(simulated["draws"])
    expectation["z"] = ((expectation["mean_drop"] - expectation["expected_drop"])
                        / expectation["standard_error"])

    clean = pairs["pairwise_clean"]
    error = (clean - pairs["pairwise_polluted"] - pairs["identity_drop"]).abs()
    if not (error <= PAIR_ATOL + PAIR_RTOL * clean.abs()).all():
        raise ValueError(f"The replacement identity fails: maximum difference {error.max()}")
    identity = pairs[CELL].assign(error=error).groupby(CELL, sort=False)["error"].agg(["size", "max"])
    summary = []
    for key, group in expectation.groupby(CELL, sort=False):
        summary.append({**dict(zip(CELL, key)), "identity_pairs": identity.loc[key, "size"],
                        "identity_max_abs_difference": identity.loc[key, "max"],
                        "bases": len(group), "expected_drop": group["expected_drop"].mean(),
                        "simulated_drop": group["mean_drop"].mean(),
                        "rms_z": np.sqrt((group["z"] ** 2).mean()), "max_abs_z": group["z"].abs().max()})
    return {"expectation": expectation, "summary": pd.DataFrame(summary)}


def prediction_rates(predictions):
    """Return simulated and predicted rises in percent for every base."""
    result = predictions[["t", *CELL]].copy()
    result["simulated"] = 100 * predictions["increased"] / predictions["draws"]
    for name, suffix in (("full", ""), ("calibrated", "_calibration")):
        result[name] = 100 * predict(predictions[f"d_w{suffix}"], predictions[f"s_minus{suffix}"],
                                     predictions["sample_size"], predictions["percent"] / 100)
    return result


def build_e3(raw):
    summary = []
    for (n, name, percent), group in raw["simulations"].groupby(CELL, sort=False):
        rate = 100 * group["increased"].sum() / group["draws"].sum()
        historical = HISTORICAL_RATES[n][name][PERCENTS.index(percent)]
        summary.append({"sample_size": n, "representation": name, "percent": percent,
                        "bases": len(group), "increased_percent": rate,
                        "tied_percent": 100 * group["tied"].sum() / group["draws"].sum(),
                        "historical_percent": historical,
                        "matches_historical": matches(rate, historical, 1)})
    cells = prediction_rates(raw["predictions"]).groupby(CELL, sort=False)[
        ["simulated", "full", "calibrated"]].mean().reset_index()
    for name in ("full", "calibrated"):
        cells[f"{name}_abs_error"] = (cells[name] - cells["simulated"]).abs()
    totals = [{"formula": name, "cells": len(cells), "mean_abs_error": cells[f"{name}_abs_error"].mean(),
               "max_abs_error": cells[f"{name}_abs_error"].max()} for name in ("full", "calibrated")]
    return {"summary": pd.DataFrame(summary), "formula_error": cells,
            "formula_summary": pd.DataFrame(totals)}


def build_e6(raw):
    errors = prediction_rates(raw["predictions"].query("sample_size == 600")).drop(columns="full")
    groups = errors.groupby(CELL)["simulated"]
    # The constant baseline is the mean simulated rate of the other 59 bases.
    errors["constant"] = ((groups.transform("sum") - errors["simulated"])
                          / (groups.transform("size") - 1))
    for name in ("calibrated", "constant"):
        errors[f"{name}_abs_error"] = (errors[name] - errors["simulated"]).abs()
    summary = []
    for name in (*METHODS, "all"):
        group = errors if name == "all" else errors[errors["representation"] == name]
        for i, predictor in enumerate(("calibrated", "constant")):
            median, p90 = group[f"{predictor}_abs_error"].quantile([0.5, 0.9])
            old = HISTORICAL_ERRORS[name][2 * i:2 * i + 2]
            summary.append({"representation": name, "predictor": predictor, "count": len(group),
                            "median_abs_error": median, "p90_abs_error": p90,
                            "historical_median": old[0], "historical_p90": old[1],
                            "matches_historical": matches(median, old[0], 0.1)
                            and matches(p90, old[1], 0.1)})
    return {"errors": errors, "summary": pd.DataFrame(summary)}


def bootstrap_rises(pairs, rng, draws):
    """Resample clean subsets within each size, keeping every pair of a subset together."""
    counts = pairs.groupby(["sample_size", "baseline_id"])[list(METRICS)].sum()
    strata = [counts.loc[n].to_numpy() for n in SIZES]
    totals = [sum(values[rng.integers(0, len(values), len(values))].sum(axis=0) for values in strata)
              for _ in range(draws)]
    return pd.DataFrame(100 * np.array(totals) / len(pairs), columns=list(METRICS))


def build_e7(raw):
    pairs = raw["pairs"][["sample_size", "baseline_id", "representation"]].copy()
    for metric in METRICS:
        clean, polluted = raw["pairs"][f"{metric}_clean"], raw["pairs"][f"{metric}_polluted"]
        pairs[metric] = (clean - polluted < -(PAIR_ATOL + PAIR_RTOL * clean.abs())).astype(int)
    confidence = []
    by_method = np.random.default_rng(2)  # One stream, continued over the sorted names.
    for name in ("all", *sorted(METHODS)):
        group = pairs if name == "all" else pairs[pairs["representation"] == name]
        samples = (bootstrap_rises(group, np.random.default_rng(1), OVERALL_BOOTSTRAP) if name == "all"
                   else bootstrap_rises(group, by_method, METHOD_BOOTSTRAP))
        rates = 100 * group[list(METRICS)].mean()
        for quantity, value, values in (
                ("pairwise", rates["pairwise"], samples["pairwise"]),
                ("qinf_minus_vendi", rates["qinf"] - rates["vendi"], samples["qinf"] - samples["vendi"])):
            low, high = np.percentile(values, [2.5, 97.5])
            old = HISTORICAL_CONFIDENCE[quantity][name]
            confidence.append({
                "representation": name, "quantity": quantity, "pairs": len(group),
                "bootstrap_draws": len(values), "estimate_percent": value, "low": low, "high": high,
                "historical_estimate": old[0], "historical_low": old[1], "historical_high": old[2],
                "matches_historical": all(matches(new, reference, 0.1)
                                          for new, reference in zip((value, low, high), old))})

    draws = raw["draws"].sort_values(["t", "draw"])
    counts = draws[list(METHODS)].sum(axis=1).to_numpy().reshape(BASES, DRAWS[23])
    sizes = draws["sample_size"].to_numpy().reshape(BASES, DRAWS[23])[:, 0]
    rng, new_bases = np.random.default_rng(24), []
    for _ in range(INTERVAL_DRAWS):
        new_bases.append(sum(
            counts[rng.choice(np.flatnonzero(sizes == n), 30), rng.integers(0, DRAWS[23], 30)].sum()
            for n in SIZES))
    prediction = []
    for kind, totals in (("fixed_bases", counts.sum(axis=0)), ("new_bases", np.array(new_bases))):
        low, high = np.percentile(totals, [2.5, 97.5])
        old = HISTORICAL_PREDICTION[kind]
        prediction.append({"kind": kind, "draws": len(totals), "pairs": len(pairs),
                           "observed": pairs["pairwise"].sum(), "mean": totals.mean(),
                           "low": low, "high": high, "historical_low": old[0], "historical_high": old[1],
                           "matches_historical": matches(low, old[0], 1) and matches(high, old[1], 1)})
    return {"confidence_intervals": pd.DataFrame(confidence),
            "prediction_intervals": pd.DataFrame(prediction)}


BUILDERS = {"E2": build_e2, "E3": build_e3, "E6": build_e6, "E7": build_e7}


# Files and checks

def write_table(path, frame):
    frame.to_csv(path, index=False, lineterminator="\n")


def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")


def reread(frame):
    """Give a computed table the same types as one read from disk."""
    return read_table(StringIO(frame.to_csv(index=False)))


def check_table(name, actual, expected):
    """Compare text and integers exactly, and floats within the shared tolerance."""
    try:
        pd.testing.assert_frame_equal(reread(actual), expected.reset_index(drop=True),
                                      check_dtype=False, atol=PAIR_ATOL, rtol=PAIR_RTOL)
    except AssertionError as error:
        raise ValueError(f"{name} differs: {error}") from error


def check_replay(actual, expected):
    """Random keys must match exactly. Return the number of cells whose tied keys sorted differently.

    Float32 keys can tie, and NumPy's default sort may order ties differently on other processors.
    """
    check_table("replay", actual.drop(columns="changes_sha256"), expected.drop(columns="changes_sha256"))
    changed = actual["changes_sha256"].to_numpy() != expected["changes_sha256"].to_numpy()
    if (changed & (expected["key_dtype"] != "float32").to_numpy()).any():
        raise ValueError("Replacement arrays differ from the recorded hashes")
    return int(changed.sum())


def check_frozen_scores(pairs):
    """The pairwise and Vendi scores must match the published C results."""
    reference = read_table(course.FROZEN / "paired_differences.csv")
    for metric in ("pairwise", "vendi"):
        merged = pairs.merge(reference[reference["metric"] == metric], how="left",
                             on=["sample_size", "subset_id", "representation"], validate="one_to_one")
        for column, stored in ((f"{metric}_clean", "baseline_score"), (f"{metric}_polluted", "score")):
            if not np.isclose(merged[column], merged[stored], atol=PAIR_ATOL, rtol=PAIR_RTOL).all():
                raise ValueError(f"{column} differs from the frozen scores")


def package_files(name):
    package = PACKAGES[name]
    return {"run.json", "replay.csv", *(f"{item}.jsonl" for item in package["lists"]),
            *(f"{item}.csv" for item in (*package["raw"], *package["tables"]))}


def prepare(ledgers, rows):
    lists = {"bases": frozen_bases(ledgers), "selections": draw_selections(rows)}
    known = {row["id"] for row in rows}
    if any(not known.issuperset(base["ids"]) for base in lists["bases"]):
        raise ValueError("A frozen subset contains an unknown sample ID")
    return lists


def start_run():
    record = course.start_run("simulation")
    for name in ("explore", "frozen"):
        git("ls-files", "--error-unmatch", f"diversity/followup/{name}.py")
    return {**record, "seed": SEEDS,
            "seed_note": "NumPy default_rng. t starts at 0. The exact call order is in replay.csv."}


def run():
    record = start_run()
    existing = [str(OUTPUT / name) for name in PACKAGES if (OUTPUT / name).exists()]
    if existing:
        raise FileExistsError(f"{', '.join(existing)} already exist and will not be overwritten")
    started = perf_counter()
    ledgers = course.load_frozen()
    inputs = {**input_sha256(), **course.frozen_inputs()}
    rows, matrices, hashes = frozen.load()
    lists = prepare(ledgers, rows)
    seconds = {"load_and_validate": perf_counter() - started}
    before = perf_counter()
    raw, replay = compute(ledgers, lists["bases"], lists["selections"],
                          {row["id"]: i for i, row in enumerate(rows)},
                          {name: matrices[name] for name in METHODS})
    check_frozen_scores(raw["pairs"])
    seconds["shared_compute"] = perf_counter() - before

    with TemporaryDirectory(prefix=".simulation-", dir=OUTPUT) as directory:
        for name, package in PACKAGES.items():
            before, staging = perf_counter(), Path(directory) / name
            staging.mkdir()
            for item in package["lists"]:
                write_jsonl(staging / f"{item}.jsonl", lists[item])
            write_table(staging / "replay.csv", replay[replay["stream"].isin(package["streams"])])
            for item in package["raw"]:
                write_table(staging / f"{item}.csv", raw[item])
            tables = BUILDERS[name]({item: read_table(staging / f"{item}.csv")
                                     for item in package["raw"]})
            for item, table in tables.items():
                write_table(staging / f"{item}.csv", table)
            write_json(staging / "run.json", {
                "stage": package["stage"], **record, "input_sha256": inputs, "vectors_sha256": hashes,
                "settings": {"representations": list(METHODS), "groups": GROUPS, "sizes": SIZES,
                             "percents": PERCENTS,
                             "draws_by_stream": {str(key): DRAWS[key] for key in package["streams"]},
                             "s_w": "historical: excludes the text itself, no rescaling",
                             "computation_dtype": "float64", "gram_atol": GRAM_ATOL,
                             "eigenvalue_atol": EIGENVALUE_ATOL, "pair_atol": PAIR_ATOL,
                             "pair_rtol": PAIR_RTOL},
                "shared_run": "One computation produced E2, E3, E6, and E7.",
                "seconds": {**seconds, "tables": perf_counter() - before,
                            "elapsed": perf_counter() - started},
                "peak_rss_bytes": peak_rss()})
            write_checksums(staging)
            report(name, tables)
        course.load_frozen()  # The frozen package must be unchanged after the run.
        for name in PACKAGES:
            (Path(directory) / name).rename(OUTPUT / name)
    print(f"Saved {', '.join(PACKAGES)} to {OUTPUT}")


def report(name, tables):
    for item, table in tables.items():
        if item not in ("expectation", "errors"):  # These have one row per base.
            print(f"\n{name} {item}\n{table.to_string(index=False)}")


def load_package(name):
    directory = OUTPUT / name
    course.check_directory(directory, package_files(name))
    raw = {item: read_table(directory / f"{item}.csv") for item in PACKAGES[name]["raw"]}
    for item, table in raw.items():
        if len(table) != ROWS[item] or table.duplicated(KEYS[item]).any() or table.isna().any(axis=None):
            raise ValueError(f"{directory / item}.csv is incomplete")
    return raw, read_table(directory / "replay.csv")


def check_lists(name, lists):
    for item in PACKAGES[name]["lists"]:
        if read_jsonl(OUTPUT / name / f"{item}.jsonl") != lists[item]:
            raise ValueError(f"{name}: {item}.jsonl differs from the rebuilt lists")


def verify():
    """Rebuild lists, replacements, and derived tables from committed files, without vectors."""
    ledgers = course.load_frozen()
    lists = prepare(ledgers, load_corpus())
    inputs = {**course.frozen_inputs(), "clean_corpus_jsonl": CORPUS_SHA256}
    hashes = frozen.published()[0]
    replay = pd.DataFrame(
        [record for base in lists["bases"] for stream in (7, 23)
         for *_, record in replacement_stream(stream, base["t"], base["sample_size"])]
        + [record for selection in lists["selections"] for n in SIZES
           for *_, record in replacement_stream(31, selection["t"], n)])
    shared = {}
    for name, package in PACKAGES.items():
        raw, recorded = load_package(name)
        for item in package["raw"]:
            path = OUTPUT / name / f"{item}.csv"
            if shared.setdefault(item, digest(path)) != digest(path):
                raise ValueError(f"{path} differs from its copy in another package")
        record = read_json(OUTPUT / name / "run.json")
        if (record["vectors_sha256"] != hashes
                or any(record["input_sha256"].get(key) != value for key, value in inputs.items())):
            raise ValueError(f"{name} was built from different inputs")
        check_lists(name, lists)
        reordered = check_replay(replay[replay["stream"].isin(package["streams"])], recorded)
        if "pairs" in raw:
            check_frozen_scores(raw["pairs"])
        tables = BUILDERS[name](raw)
        for item, table in tables.items():
            check_table(f"{name} {item}", table, read_table(OUTPUT / name / f"{item}.csv"))
        report(name, tables)
        print(f"\nVerified {name}: {len(recorded)} replacement arrays "
              f"({reordered} with tied Float32 keys in another order), "
              f"{len(raw)} raw and {len(tables)} derived tables")


def verify_tfidf():
    """Refit TF-IDF from the raw CLINC150 files and recompute its share of every raw table."""
    ledgers, rows = course.load_frozen(), load_corpus()
    lists = prepare(ledgers, rows)
    raw, replay = compute(ledgers, lists["bases"], lists["selections"],
                          {row["id"]: i for i, row in enumerate(rows)}, {"tfidf": course.fit_tfidf(rows)})
    check_frozen_scores(raw["pairs"])
    print("TF-IDF pairwise and Vendi scores match the frozen C results")
    for name, package in PACKAGES.items():
        if not (OUTPUT / name).exists():
            print(f"{OUTPUT / name} does not exist yet, so it was not compared")
            continue
        stored, recorded = load_package(name)
        check_lists(name, lists)
        if check_replay(replay[replay["stream"].isin(package["streams"])], recorded):
            raise ValueError(f"{name}: tied Float32 keys sort differently here, so counts cannot match")
        for item, table in stored.items():
            if "representation" in table:
                table = table[table["representation"] == "tfidf"]
            check_table(f"{name} {item}", raw[item], table[list(raw[item].columns)])
        print(f"TF-IDF: {len(stored)} raw tables match {OUTPUT / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true",
                       help="rebuild lists, replacements, and tables from committed files without vectors")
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
