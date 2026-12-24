"""Step 2: WOS predictions frozen before scoring, validation simulations and comparisons."""

from collections import Counter

from build_step1 import (E4_FIELDS, E4_SPEC, KINDS, P2_COLUMNS, P2_FIELDS, P2_SPEC,
                         check_agreement, check_groups)
from shared import *
from sources import keyed, probability, require, require_close

STEP2 = "outputs/followup/step2/"
VARIANTS = ("clean", "uniform", "3", "1")
CELL = ("representation", "t", "percent")
CELLS = {(name, str(t), str(p)) for name in REPRESENTATIONS for t in range(100) for p in PERCENTS}


def comparison_table(rows, where):
    """Paired differences in percentage points, one row per left-out family."""
    better = "formula_better" in rows[0]
    spec = {"excluded": TEXT, "cells": INT, "mean": NUM, "low": NUM, "high": NUM}
    if not better:
        spec |= {"verdict": TEXT, "equivalent": BOOL}
    extra = [name for name in ("dataset", "setting", "opponent") if name in rows[0]]
    return table(rows, {**{name: TEXT for name in extra},
                        **({"n": INT} if "n" in rows[0] else {}), **spec}, where)


def simulations(rows, where, draws, prefix=(), expected=None):
    """Check direction counts and return the rows by key."""
    table_ = keyed(rows, (*prefix, *CELL), where, CELLS if expected is None else expected)
    for name, row in table_.items():
        counts = [integer(row[column], where) for column in ("increased", "tied", "decreased")]
        require(integer(row["draws"], where) == draws == sum(counts) and min(counts) >= 0,
                f"Counts of {name} in {where} do not add up to {draws} draws")
    return table_


def counts_grid(rows, column, prefix=()):
    return grid(lambda name, t, p: int(rows[(*prefix, name, str(t), str(p))][column]))


def check_split(calibration, validation):
    bases = []
    require([row["t"] for row in calibration] == [row["t"] for row in validation]
            == list(range(100)), "Step 2 bases are not t=0..99")
    for first, second in zip(calibration, validation, strict=True):
        t = first["t"]
        require(first["seed"] == second["seed"] == 400000 + t, f"Seed of step 2 base {t}")
        labels = blocks(first["samples"], 10, lambda row: (row["y"], row["yl1"]))
        require(labels == blocks(second["samples"], 60, lambda row: (row["y"], row["yl1"]))
                and len(labels) == 10, f"Classes of step 2 base {t}")
        ids = [row["id"] for part in (first, second) for row in part["samples"]]
        require(len(ids) == len(set(ids)) == 700, f"Split of step 2 base {t} overlaps")
        spread = Counter(domain for _, domain in labels)
        require(len(spread) == 5 and set(spread.values()) == {2}, f"Domains of step 2 base {t}")
        bases.append({"t": t, "seed": first["seed"], "classes": labels,
                      "calibrationIds": [encode_wos(row["id"]) for row in first["samples"]]})
    return bases


def read_predictions(sources):
    where = "step 2 predictions"
    rows = keyed(sources.csv(STEP2 + "predictions/predictions.csv",
                             (*CELL, "d_w", "s_plus", "predicted")), CELL, where, CELLS)
    predicted = grid(lambda name, t, p: probability(
        number(rows[name, str(t), str(p)]["predicted"], where), where))
    parameters = {}
    for column, label in (("d_w", "dW"), ("s_plus", "sPlus")):
        values = grid(lambda name, t, p: number(rows[name, str(t), str(p)][column], where))
        require(all(len(set(row)) == 1 for base in values.values() for row in base),
                f"{column} should not depend on the ratio")
        parameters[label] = {name: [row[0] for row in base] for name, base in values.items()}
    for name in REPRESENTATIONS:
        for t in range(100):
            for j, p in enumerate(PERCENTS):
                require_close(predicted_rate(parameters["dW"][name][t],
                                             parameters["sPlus"][name][t], p, 600),
                              predicted[name][t][j], f"Formula for {name} t={t} {p}%")
    return {"schema": "step2-predictions@1", "targetN": 600, "calibrationTexts": 100,
            "percents": PERCENTS, **parameters, "predicted": predicted}


def check_errors(sources, predicted, baseline, actual):
    where = "step 2 errors"
    rows = keyed(sources.csv(STEP2 + "results/errors.csv", (
        "t", "percent", "representation", "predicted", "fixed", "actual", "formula_error",
        "fixed_error", "difference")), CELL, where, CELLS)
    for (name, t, p), row in rows.items():
        t, j = int(t), PERCENTS.index(int(p))
        guess, fixed, truth = predicted[name][t][j], baseline[name][j], actual[name][t][j]
        for column, value in (("predicted", guess), ("fixed", fixed), ("actual", truth),
                              ("formula_error", error_pp(guess, truth)),
                              ("fixed_error", error_pp(fixed, truth))):
            require_close(number(row[column], where), value, f"{column} of {name} t={t} {p}%")
        require(abs(number(row["difference"], where)
                    - (error_pp(guess, truth) - error_pp(fixed, truth))) < 1e-9,
                f"difference of {name} t={t} {p}%")


def check_descriptive(sources, p2_rows, e4_rows, direction_rows):
    """Rebuild P2 counts and direction agreement from the first simulated replacement."""
    where = "step 2 descriptive scores"
    datasets = ("wos", "clinc150")
    expected = {(d, name, str(t), kind, p, v) for d in datasets for name in REPRESENTATIONS
                for t in range(100) for kind in KINDS
                for p, v in [("0", "clean"), *((str(q), v) for q in PERCENTS for v in VARIANTS[1:])]}
    rows = keyed(sources.csv(STEP2 + "results/descriptive_scores.csv", (
        "dataset", "representation", "t", "kind", "percent", "variant", *METRICS, "lambda_max",
        "mean_norm2")), ("dataset", "representation", "t", "kind", "percent", "variant"),
        where, expected)
    scores = {name: [number(row[metric], where) for metric in METRICS]
              for name, row in rows.items()}
    ratios = {name: number(row["mean_norm2"], where) / number(row["lambda_max"], where)
              for name, row in rows.items() if name[5] == "clean"}
    p2, e4 = {}, {}
    for d, name, t, kind, p, v in scores:
        if v == "clean":
            continue
        after = scores[d, name, t, kind, p, v]
        before = scores[d, name, t, kind, "0", "clean"]
        rises = [a - b > 1e-10 + 1e-8 * abs(b) for a, b in zip(after, before)]
        e4.setdefault((d, p, v, name, kind), []).append((rises[0], rises[4]))
        if v != "uniform":
            even = scores[d, name, t, kind, p, "uniform"]
            for m, metric in enumerate(METRICS):
                p2.setdefault((d, p, v, name, kind, metric), []).append((even[m], after[m]))
    check_groups(p2_rows, ("dataset", "percent", "variant", "representation", "kind", "metric"),
                 p2, P2_COLUMNS, "step 2 p2")
    check_agreement(e4_rows, ("dataset", "percent", "variant", "representation", "kind"), e4,
                    "step 2 e4")
    for row in direction_rows:
        d, name = row["dataset"], row["representation"]
        pairs = [pair for p in PERCENTS for pair in e4[d, str(p), "uniform", name, "raw"]]
        require_close(sum(a == b for a, b in pairs) / 300, number(row["agreement"], "direction"),
                      f"Agreement of {d} {name}")
        require_close(median(ratios[d, name, str(t), "raw", "0", "clean"] for t in range(100)),
                      number(row["ratio_median_clean"], "direction"), f"Ratio of {d} {name}")


def build(sources):
    bases = check_split(sources.jsonl(STEP2 + "wos-samples/calibration.jsonl"),
                        sources.jsonl(STEP2 + "wos-samples/validation.jsonl"))
    predictions = read_predictions(sources)

    where = "step 2 baseline"
    rows = keyed(sources.csv(STEP2 + "baseline/baseline.csv", (
        "representation", "percent", "bases", "increased", "tied", "decreased", "reversal_rate")),
        ("representation", "percent"), where,
        {(name, str(p)) for name in REPRESENTATIONS for p in PERCENTS})
    baseline = {}
    for (name, p), row in rows.items():
        increased = integer(row["increased"], where)
        require(sum(integer(row[c], where) for c in ("increased", "tied", "decreased"))
                == 1_000_000 and row["bases"] == "100", f"Baseline counts of {name} {p}%")
        require_close(number(row["reversal_rate"], where), increased / 1_000_000, "Baseline rate")
        baseline.setdefault(name, []).append(probability(number(row["reversal_rate"], where), where))

    rows = simulations(sources.csv(STEP2 + "results/simulations.csv", (
        "t", "representation", "percent", "clean_pairwise", "draws", "increased", "tied",
        "decreased")), "step 2 simulations", 10_000)
    increased, tied = counts_grid(rows, "increased"), counts_grid(rows, "tied")
    actual = {name: [[k / 10_000 for k in base] for base in increased[name]]
              for name in REPRESENTATIONS}
    check_errors(sources, predictions["predicted"], baseline, actual)

    fixed = {name: [baseline[name]] * 100 for name in REPRESENTATIONS}
    primary = sources.csv(STEP2 + "results/primary.csv",
                          ("excluded", "cells", "mean", "low", "high", "formula_better"))
    require([row["excluded"] for row in primary] == list(FAMILIES), "Step 2 primary rows")
    for row in primary:
        count = check_paired(number(row["mean"], "primary"), predictions["predicted"], fixed,
                             actual, row["excluded"], f"Step 2 primary without {row['excluded']}")
        require(count == integer(row["cells"], "primary"), "Step 2 primary cells")
        require((number(row["high"], "primary") < 0) == boolean(row["formula_better"], "primary"),
                "Step 2 primary verdict")

    summary = sources.csv(STEP2 + "results/error_summary.csv", (
        "representation", "predictor", "count",
        *(q + end for q in ("q25", "median", "q75", "p90") for end in ("", "_low", "_high"))))
    for row in summary:
        name = row["representation"]
        guess = predictions["predicted"] if row["predictor"] == "formula" else fixed
        values = [error_pp(a, b) for a, b in zip(flat(guess[name]), flat(actual[name]))]
        require_close(median(values), number(row["median"], "error summary"), "Median error")
    differences = sources.csv(STEP2 + "results/rate_difference.csv", (
        "representation", "percent", "wos", "fixed", "difference", "low", "high"))
    for row in differences:
        name, columns = row["representation"], (
            range(3) if row["percent"] == "all" else [PERCENTS.index(int(row["percent"]))])
        rate = fmean(base[j] for base in actual[name] for j in columns) * 100
        require_close(rate, number(row["wos"], "rates"), f"WOS rate of {name} {row['percent']}")

    p2_rows = sources.csv(STEP2 + "results/p2.csv", (
        "dataset", "percent", "variant", "representation", "kind", "metric", "count", *P2_FIELDS))
    e4_rows = sources.csv(STEP2 + "results/e4.csv", (
        "dataset", "percent", "variant", "representation", "kind", *E4_FIELDS))
    direction_rows = sources.csv(STEP2 + "results/direction.csv", (
        "dataset", "representation", "bases", "ratio_median_clean", "pairs", "agreement",
        "agreement_low", "agreement_high"))
    check_descriptive(sources, p2_rows, e4_rows, direction_rows)
    percent = scaled(0.01)
    quantiles = {q + end: (NUM, q + low) for q in ("q25", "median", "q75", "p90")
                 for end, low in (("", ""), ("Low", "_low"), ("High", "_high"))}
    where = {"dataset": TEXT, "percent": INT}
    result = {
        "step2/bases.json": {"schema": "step2-bases@1", "validationPerClass": 60,
                             "calibrationPerClass": 10, "bases": bases},
        "step2/predictions.json": predictions,
        "step2/baseline.json": {"schema": "step2-baseline@1", "percents": PERCENTS,
                                "bases": 100, "rates": baseline},
        "step2/results.json": {"schema": "step2-results@1", "percents": PERCENTS,
                               "draws": 10_000, "increased": increased, "tied": tied},
        "step2/stats.json": {
            "schema": "step2-stats@1",
            "primary": comparison_table(primary, "primary"),
            "errorSummary": table(summary, {"representation": TEXT, "predictor": TEXT,
                                            "count": INT, **quantiles}, "error summary"),
            "rateDifference": table(differences, {
                "representation": TEXT, "percent": TEXT, "wos": (percent, "wos"),
                "fixed": (percent, "fixed"), "differencePp": (NUM, "difference"),
                "lowPp": (NUM, "low"), "highPp": (NUM, "high")}, "rate difference"),
            "p2": table(p2_rows, {**where, **P2_SPEC}, "step 2 p2"),
            "e4": table(e4_rows, {**where, **E4_SPEC}, "step 2 e4"),
            "direction": table(direction_rows, {
                "dataset": TEXT, "representation": TEXT, "bases": INT,
                "ratio": (NUM, "ratio_median_clean"), "pairs": INT, "agreement": NUM,
                "agreementLow": (NUM, "agreement_low"),
                "agreementHigh": (NUM, "agreement_high")}, "direction")}}
    return result, {"predictions": predictions, "actual": actual, "increased": increased,
                    "fixed": fixed}
