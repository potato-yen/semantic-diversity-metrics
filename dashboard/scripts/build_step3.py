"""Step 3: comparison methods, scale extrapolation and calibration cost."""

from collections import Counter

from build_step2 import CELL, CELLS, comparison_table, counts_grid, simulations
from shared import *
from sources import keyed, probability, require, require_close

STEP3 = "outputs/followup/step3/"
SCALES = {"clinc150": {600: 2, 1200: 4, 2400: 8, 4500: 15}, "wos": {600: 2, 1200: 4, 2400: 8}}
PREDICTORS = ("fixed", "growing", "known", "fifty", "carry", "scaled_carry")
PER_CLASS = (2, 3, 5, 7, 10)
SEEDS = {"clinc150": (600000, 610000, 12), "wos": (605000, 630000, 9)}


def read_grid(rows, column, where, prefix=(), convert=number):
    return grid(lambda name, t, p: convert(rows[(*prefix, name, str(t), str(p))][column], where))


def rate(value, where):
    return probability(number(value, where), where)


def constant(rows, column, where, prefix=()):
    """d_w and s_plus are stored per ratio but must not depend on it."""
    values = read_grid(rows, column, where, prefix)
    require(all(len(set(row)) == 1 for base in values.values() for row in base),
            f"{column} depends on the ratio in {where}")
    return {name: [row[0] for row in base] for name, base in values.items()}


def check_formula(d_w, s_plus, predicted, n, where):
    for name in REPRESENTATIONS:
        for t in range(100):
            for j, p in enumerate(PERCENTS):
                require_close(predicted_rate(d_w[name][t], s_plus[name][t], p, n),
                              predicted[name][t][j], f"Formula in {where} for {name} t={t} {p}%")


def check_columns(rows, grids, actual, where, prefix=()):
    """Compare every probability and absolute error stored in an errors.csv file."""
    for name in REPRESENTATIONS:
        for t in range(100):
            for j, p in enumerate(PERCENTS):
                row, truth = rows[(*prefix, name, str(t), str(p))], actual[name][t][j]
                label = f"{where} {name} t={t} {p}%"
                require_close(rate(row["actual"], where), truth, f"actual of {label}")
                for column, values in grids.items():
                    require_close(rate(row[column], where), values[name][t][j],
                                  f"{column} of {label}")
                    require_close(number(row[f"{column}_error"], where),
                                  error_pp(values[name][t][j], truth), f"{column}_error of {label}")


def published(rows, column, where, prefix=()):
    """Take a checked probability from the source file, so output bytes do not depend on libm."""
    return read_grid(rows, column, where, prefix, rate)


def exp1(sources, step2):
    where = "exp1 errors"
    rivals = ("formula", "A", "B", "C")
    errors = keyed(sources.csv(STEP3 + "exp1/errors.csv", (
        "t", "percent", "representation", "actual", *rivals,
        *(f"{name}_error" for name in rivals))), CELL, where, CELLS)
    sims = keyed(sources.csv(STEP3 + "exp1/simulations.csv", (
        "t", "percent", "representation", "seed", "draws", "increased")), CELL,
        "exp1 simulations", CELLS)
    draws = 1_000_000
    for (_, t, p), row in sims.items():
        require(row["draws"] == str(draws) and int(row["seed"]) == 510000 + 3 * int(t)
                + PERCENTS.index(int(p)), "Exp1 draws or seed")
    rises, actual = counts_grid(sims, "increased"), step2["actual"]
    grids = {
        "formula": step2["predictions"]["predicted"],
        "A": {name: [[k / draws for k in row] for row in rises[name]] for name in rises},
        "B": {name: [[scaled_rate(k, draws, 100, 600) for k in row] for row in rises[name]]
              for name in rises},
        "C": {name: [[(sum(base[j] for base in actual[name]) - actual[name][t][j]) / 99
                      for j in range(3)] for t in range(100)] for name in actual}}
    check_columns(errors, grids, actual, where)
    comparisons = sources.csv(STEP3 + "exp1/comparisons.csv", (
        "opponent", "excluded", "cells", "mean", "low", "high", "verdict", "equivalent"))
    keyed(comparisons, ("opponent", "excluded"), "exp1 comparisons",
          {(name, family) for name in "ABC" for family in FAMILIES})
    for row in comparisons:
        check_paired(number(row["mean"], "exp1"), grids["formula"], grids[row["opponent"]], actual,
                     row["excluded"], f"Exp1 formula - {row['opponent']} without {row['excluded']}")
    summary = sources.csv(STEP3 + "exp1/by_representation.csv", (
        "representation", "predictor", "mean_error", "median_error", "mean_signed",
        "formula_minus_mean", "formula_minus_low", "formula_minus_high", "formula_minus_verdict",
        "formula_minus_equivalent"))
    for row in summary:
        check_error_row(row, grids[row["predictor"]], actual, "exp1 by_representation")
    return {"step3/exp1.json": {
        "schema": "step3-exp1@1", "percents": PERCENTS, "draws": draws, "increased": rises,
        "B": published(errors, "B", where), "C": published(errors, "C", where),
        "comparisons": comparison_table(comparisons, "exp1"),
        "summary": table(summary, {
            "representation": TEXT, "predictor": TEXT, "meanErrorPp": (NUM, "mean_error"),
            "medianErrorPp": (NUM, "median_error"), "meanSignedPp": (NUM, "mean_signed"),
            "formulaMinusPp": (NUM, "formula_minus_mean"), "lowPp": (NUM, "formula_minus_low"),
            "highPp": (NUM, "formula_minus_high")}, "exp1 summary")}}


def scale_lists(sources, dataset, corpus):
    """Check the nested lists and return one class table per base."""
    path = f"{STEP3}exp2-samples/{dataset}-"
    calibration = sources.jsonl(path + "calibration.jsonl")
    validation = sources.jsonl(path + "validation.jsonl")
    most = max(SCALES[dataset].values())
    bases, texts = [], {n: Counter() for n in SCALES[dataset]}
    require([row["t"] for row in calibration] == [row["t"] for row in validation]
            == list(range(100)), f"Exp2 {dataset} bases are not t=0..99")
    for first, second in zip(calibration, validation, strict=True):
        where = f"exp2 {dataset} base {first['t']}"
        require(first["seed"] == second["seed"] == SEEDS[dataset][0] + first["t"], f"Seed of {where}")
        labels = [(row["domain"], row["label"]) for row in first["classes"]]
        require(labels == [(row["domain"], row["label"]) for row in second["classes"]]
                and len(labels) == len(set(labels)) == 5 * most, f"Classes of {where}")
        ids = [i for part in (first, second) for row in part["classes"] for i in row["ids"]]
        require(len(ids) == len(set(ids)) == 70 * len(labels)
                and all(len(row["ids"]) == 10 for row in first["classes"])
                and all(len(row["ids"]) == 60 for row in second["classes"]), f"Quotas of {where}")
        groups = [labels[i:i + most] for i in range(0, len(labels), most)]
        require(all(len({domain for domain, _ in group}) == 1 for group in groups)
                and len({group[0][0] for group in groups}) == 5, f"Domain blocks of {where}")
        for n, k in SCALES[dataset].items():
            require(5 * k * 60 == n, f"Size {n} of {where}")
            texts[n].update(i for d in range(5) for row in second["classes"][d * most:d * most + k]
                            for i in row["ids"])
        bases.append({"t": first["t"], "seed": first["seed"],
                      "domains": [group[0][0] for group in groups],
                      "classes": [[corpus[label] if corpus else label[1] for label in group]
                                  for group in groups]})
    return bases, texts


def check_overlap(rows, dataset, texts):
    for n, counts in texts.items():
        row = rows[dataset, str(n)]
        require(integer(row["distinct"], "overlap") == len(counts), f"Distinct texts {dataset} {n}")
        shared = sum(k * (k - 1) // 2 for k in counts.values()) / 4950
        require_close(shared, number(row["mean"], "overlap"), f"Mean overlap {dataset} {n}")
        require_close(shared / n, number(row["share"], "overlap"), f"Share {dataset} {n}")


OVERLAP = ("dataset", "n", "mean", "maximum", "share", "distinct", "mean_shared_domains")
OVERLAP_SPEC = {"dataset": TEXT, "n": INT, "mean": NUM, "maximum": INT, "share": NUM,
                "distinct": INT, "meanSharedDomains": (NUM, "mean_shared_domains")}


def exp2(sources, corpus):
    result, overlap = {}, sources.csv(STEP3 + "exp2-samples/overlap.csv", OVERLAP)
    sizes = {(d, str(n)) for d in SCALES for n in SCALES[d]}
    overlap_rows = keyed(overlap, ("dataset", "n"), "exp2 overlap", sizes)
    prefix, scale_cells = ("dataset", "n"), {(*size, *cell) for size in sizes for cell in CELLS}
    predictions = keyed(sources.csv(STEP3 + "exp2-predictions/predictions.csv", (
        "dataset", "n", "setting", "representation", "t", "percent", "d_w", "s_plus",
        "predicted")), (*prefix, "setting", *CELL), "exp2 predictions",
        {(d, n, s, *cell) for d, n in sizes for s in ("fixed", "growing") for cell in CELLS})
    sims = simulations(sources.csv(STEP3 + "exp2-results/simulations.csv", (
        "dataset", "n", "t", "representation", "percent", "seed", "clean_pairwise", "draws",
        "increased", "tied", "decreased")), "exp2 simulations", 10_000, prefix, scale_cells)
    errors = keyed(sources.csv(STEP3 + "exp2-results/errors.csv", (
        "dataset", "n", "t", "representation", "percent", "actual", *PREDICTORS,
        *(f"{name}_error" for name in PREDICTORS))), (*prefix, *CELL), "exp2 errors", scale_cells)
    known = keyed(sources.csv(STEP3 + "exp2-results/parameters.csv", (
        "dataset", "n", "t", "representation", "d_w", "s_plus")),
        (*prefix, "representation", "t"), "exp2 parameters",
        {(d, n, name, str(t)) for d, n in sizes for name in REPRESENTATIONS for t in range(100)})
    require(len(sims) == len(errors) == 10_500 and len(predictions) == 21_000, "Exp2 row counts")
    all_grids, all_actual, domains_of = {}, {}, {}
    for dataset, scale in SCALES.items():
        bases, texts = scale_lists(sources, dataset, corpus if dataset == "clinc150" else None)
        check_overlap(overlap_rows, dataset, texts)
        domains_of[dataset] = [set(base["domains"]) for base in bases]
        payload = {"schema": "step3-exp2@1", "dataset": dataset, "draws": 10_000,
                   "percents": PERCENTS, "bases": bases, "sizes": []}
        start = {}
        for level, (n, k) in enumerate(scale.items()):
            at, where = (dataset, str(n)), f"exp2 {dataset} n={n}"
            for (name, t, p) in CELLS:
                seed = SEEDS[dataset][1] + SEEDS[dataset][2] * int(t) + 3 * level + PERCENTS.index(int(p))
                require(sims[(*at, name, t, p)]["seed"] == str(seed), f"Seed in {where}")
            rises = counts_grid(sims, "increased", at)
            actual = {name: [[v / 10_000 for v in row] for row in rises[name]] for name in rises}
            start = start or {"rises": rises, "actual": actual}
            size = {"n": n, "classesPerDomain": k, "increased": rises,
                    "tied": counts_grid(sims, "tied", at)}
            grids = {"fifty": {name: [[0.5] * 3] * 100 for name in rises}, "carry": start["actual"],
                     "scaled_carry": {name: [[scaled_rate(v, 10_000, 600, n) for v in row]
                                             for row in start["rises"][name]] for name in rises}}
            for setting in ("fixed", "growing"):
                pre = (*at, setting)
                d_w = constant(predictions, "d_w", where, pre)
                s_plus = constant(predictions, "s_plus", where, pre)
                grids[setting] = read_grid(predictions, "predicted", where, pre, rate)
                check_formula(d_w, s_plus, grids[setting], n, f"{where} {setting}")
                size[setting] = {"texts": 100 if setting == "fixed" else 50 * k, "dW": d_w,
                                 "sPlus": s_plus, "predicted": grids[setting]}
            if payload["sizes"]:
                for part in ("dW", "sPlus"):
                    require(size["fixed"][part] == payload["sizes"][0]["fixed"][part],
                            f"Fixed calibration changes at {where}")
            d_w, s_plus = ({name: [number(known[(*at, name, str(t))][column], where)
                                   for t in range(100)] for name in REPRESENTATIONS}
                           for column in ("d_w", "s_plus"))
            grids["known"] = {name: [[predicted_rate(d_w[name][t], s_plus[name][t], p, n)
                                      for p in PERCENTS] for t in range(100)]
                              for name in REPRESENTATIONS}
            check_columns(errors, grids, actual, where, at)
            size["known"] = {"dW": d_w, "sPlus": s_plus,
                             "predicted": published(errors, "known", where, at)}
            size["scaledCarry"] = published(errors, "scaled_carry", where, at)
            all_grids[dataset, n], all_actual[dataset, n] = grids, actual
            payload["sizes"].append(size)
        result[f"step3/exp2-{dataset}.json"] = payload

    by_size = sources.csv(STEP3 + "exp2-results/by_size.csv", (
        "dataset", "n", "representation", "predictor", "mean_predicted", "mean_actual",
        "mean_error", "median_error", "mean_signed", "fixed_minus_mean", "fixed_minus_low",
        "fixed_minus_high", "fixed_minus_verdict", "mean_d_w", "d_w_ratio", "mean_s_plus",
        "s_plus_ratio"))
    keyed(by_size, (*prefix, "representation", "predictor"), "exp2 by_size",
          {(*size, name, predictor) for size in sizes for name in (*REPRESENTATIONS, "all")
           for predictor in PREDICTORS})
    for row in by_size:
        at = row["dataset"], int(row["n"])
        check_error_row(row, all_grids[at][row["predictor"]], all_actual[at], f"exp2 by_size {at}")
        check_rates(row, all_grids[at][row["predictor"]], all_actual[at], f"exp2 by_size {at}")
    comparisons = sources.csv(STEP3 + "exp2-results/comparisons.csv", (
        "dataset", "n", "setting", "opponent", "excluded", "cells", "mean", "low", "high",
        "verdict", "equivalent"))
    keyed(comparisons, (*prefix, "setting", "opponent", "excluded"), "exp2 comparisons",
          {(d, n, s, o, family) for d, n in sizes if n != "600" for s in ("fixed", "growing")
           for o in ("fifty", "carry", "scaled_carry") for family in FAMILIES})
    for row in comparisons:
        at = row["dataset"], int(row["n"])
        check_paired(number(row["mean"], "exp2"), all_grids[at][row["setting"]],
                     all_grids[at][row["opponent"]], all_actual[at], row["excluded"],
                     f"Exp2 {at} {row['setting']} - {row['opponent']} without {row['excluded']}")
    domains = sources.csv(STEP3 + "exp2-results/domains.csv", ("domain", "bases", "mean"))
    primary = "clinc150", 4500
    for row in domains:
        kept = [t for t in range(100) if row["domain"] not in domains_of["clinc150"][t]]
        require(len(kept) == integer(row["bases"], "domains"), f"Bases without {row['domain']}")
        truth, guess = all_actual[primary], all_grids[primary]["fixed"]
        mean = fmean(error_pp(guess[name][t][j], truth[name][t][j]) - error_pp(0.5, truth[name][t][j])
                     for t in kept for name in REPRESENTATIONS for j in range(3))
        require_close(mean, number(row["mean"], "domains"), f"Mean without {row['domain']}")
    percent = scaled(0.01)
    result["step3/exp2-stats.json"] = {
        "schema": "step3-exp2-stats@1",
        "bySize": table(by_size, {
            "dataset": TEXT, "n": INT, "representation": TEXT, "predictor": TEXT,
            "meanPredicted": (percent, "mean_predicted"), "meanActual": (percent, "mean_actual"),
            "meanErrorPp": (NUM, "mean_error"), "medianErrorPp": (NUM, "median_error"),
            "meanSignedPp": (NUM, "mean_signed"), "fixedMinusPp": (NUM, "fixed_minus_mean"),
            "lowPp": (NUM, "fixed_minus_low"), "highPp": (NUM, "fixed_minus_high"),
            "dW": (OPT, "mean_d_w"), "dWRatio": (OPT, "d_w_ratio"),
            "sPlus": (OPT, "mean_s_plus"), "sPlusRatio": (OPT, "s_plus_ratio")}, "exp2 by_size"),
        "comparisons": comparison_table(comparisons, "exp2 comparisons"),
        "domains": table(domains, {"domain": TEXT, "bases": INT, "mean": NUM}, "exp2 domains"),
        "overlap": table(overlap, OVERLAP_SPEC, "exp2 overlap")}
    return result


def check_rates(row, predicted, actual, where):
    for column, values in (("mean_predicted", predicted), ("mean_actual", actual)):
        mean = fmean(v for name in cells(row["representation"]) for v in flat(values[name])) * 100
        require_close(mean, number(row[column], where), f"{column} in {where}")


def exp3a(sources, step2):
    where, actual = "exp3a predictions", step2["actual"]
    rows = keyed(sources.csv(STEP3 + "exp3a/predictions.csv", (
        "per_class", "representation", "t", "percent", "d_w", "s_plus", "predicted")),
        ("per_class", *CELL), where, {(str(c), *cell) for c in PER_CLASS for cell in CELLS})
    sizes, grids = [], {}
    for c in PER_CLASS:
        d_w, s_plus = (constant(rows, column, where, (str(c),)) for column in ("d_w", "s_plus"))
        grids[c] = read_grid(rows, "predicted", where, (str(c),), rate)
        check_formula(d_w, s_plus, grids[c], 600, f"{where} c={c}")
        sizes.append({"perClass": c, "texts": 10 * c, "dW": d_w, "sPlus": s_plus,
                      "predicted": grids[c]})
    for name in REPRESENTATIONS:
        for a, b in zip(flat(grids[10][name]), flat(step2["predictions"]["predicted"][name])):
            require_close(a, b, "Exp3A with 10 texts per class differs from Step 2")
    comparisons = sources.csv(STEP3 + "exp3a/comparisons.csv", (
        "excluded", "cells", "mean", "low", "high", "verdict", "equivalent", "within_margin"))
    require([row["excluded"] for row in comparisons] == list(FAMILIES), "Exp3A comparison rows")
    for row in comparisons:
        check_paired(number(row["mean"], "exp3a"), grids[5], grids[10], actual, row["excluded"],
                     f"Exp3A 5 - 10 without {row['excluded']}")
        require(boolean(row["within_margin"], "exp3a") == (number(row["high"], "exp3a") < 0.5),
                "Exp3A margin verdict")
    summary = sources.csv(STEP3 + "exp3a/by_size.csv", (
        "representation", "per_class", "texts", "mean_error", "median_error", "mean_signed",
        *(f"minus_{name}_{part}" for name in ("ten", "fixed")
          for part in ("mean", "low", "high", "verdict"))))
    keyed(summary, ("representation", "per_class"), "exp3a by_size",
          {(name, str(c)) for name in (*REPRESENTATIONS, "all") for c in PER_CLASS})
    for row in summary:
        check_error_row(row, grids[int(row["per_class"])], actual, f"exp3a c={row['per_class']}")
    return {"step3/exp3a.json": {
        "schema": "step3-exp3a@1", "percents": PERCENTS, "sizes": sizes,
        "comparisons": comparison_table(comparisons, "exp3a comparisons"),
        "summary": table(summary, {
            **calibration_spec("minus_ten"), "perClass": (INT, "per_class"), "texts": INT,
            "minusBaselinePp": (NUM, "minus_fixed_mean"),
            "minusBaselineLowPp": (NUM, "minus_fixed_low"),
            "minusBaselineHighPp": (NUM, "minus_fixed_high")}, "exp3a by_size")}}


def calibration_spec(reference):
    return {"representation": TEXT, "meanErrorPp": (NUM, "mean_error"),
            "medianErrorPp": (NUM, "median_error"), "meanSignedPp": (NUM, "mean_signed"),
            "minusReferencePp": (NUM, f"{reference}_mean"), "lowPp": (NUM, f"{reference}_low"),
            "highPp": (NUM, f"{reference}_high")}


def exp3b(sources):
    prefix, at = ("dataset", "n"), ("wos", "600")
    targets = {(*at, *cell) for cell in CELLS}
    calibration = sources.jsonl(STEP3 + "exp3b-samples/calibration.jsonl")
    validation = sources.jsonl(STEP3 + "exp3b-samples/validation.jsonl")
    bases, texts = [], Counter()
    require([row["t"] for row in calibration] == [row["t"] for row in validation]
            == list(range(100)), "Exp3B bases are not t=0..99")
    for first, second in zip(calibration, validation, strict=True):
        labels = [[row["label"], row["domain"]] for row in first["classes"]]
        ids = [i for part in (first, second) for row in part["classes"] for i in row["ids"]]
        require(first["seed"] == second["seed"] == 700000 + first["t"]
                and labels == [[row["label"], row["domain"]] for row in second["classes"]]
                and len(labels) == 10 and len(ids) == len(set(ids)) == 1000
                and all(len(row["ids"]) == 40 for row in first["classes"]),
                f"Exp3B split of base {first['t']}")
        texts.update(i for row in second["classes"] for i in row["ids"])
        bases.append({"t": first["t"], "seed": first["seed"], "classes": labels})
    overlap = sources.csv(STEP3 + "exp3b-samples/overlap.csv", OVERLAP)
    check_overlap(keyed(overlap, prefix, "exp3b overlap", {at}), "wos", {600: texts})

    where = "exp3b predictions"
    rows = keyed(sources.csv(STEP3 + "exp3b-predictions/predictions.csv", (
        "dataset", "n", "per_class", "representation", "t", "percent", "d_w", "s_plus",
        "predicted")), (*prefix, "per_class", *CELL), where,
        {(*at, str(c), *cell) for c in (10, 20, 40) for cell in CELLS})
    sims = simulations(sources.csv(STEP3 + "exp3b-results/simulations.csv", (
        "dataset", "n", "t", "representation", "percent", "seed", "clean_pairwise", "draws",
        "increased", "tied", "decreased")), "exp3b simulations", 10_000, prefix, targets)
    rises = counts_grid(sims, "increased", at)
    actual = {name: [[k / 10_000 for k in row] for row in rises[name]] for name in rises}
    sizes, grids = [], {}
    for c in (10, 20, 40):
        pre = (*at, str(c))
        d_w, s_plus = (constant(rows, column, where, pre) for column in ("d_w", "s_plus"))
        grids[f"c{c}"] = read_grid(rows, "predicted", where, pre, rate)
        check_formula(d_w, s_plus, grids[f"c{c}"], 600, f"{where} c={c}")
        sizes.append({"perClass": c, "texts": 10 * c, "dW": d_w, "sPlus": s_plus,
                      "predicted": grids[f"c{c}"]})
    errors = keyed(sources.csv(STEP3 + "exp3b-results/errors.csv", (
        "dataset", "n", "t", "representation", "percent", "actual", "c10", "c20", "c40",
        "c10_error", "c20_error", "c40_error")), (*prefix, *CELL), "exp3b errors", targets)
    check_columns(errors, grids, actual, "exp3b errors", at)
    summary = sources.csv(STEP3 + "exp3b-results/by_size.csv", (
        "dataset", "n", "representation", "predictor", "mean_predicted", "mean_actual",
        "mean_error", "median_error", "mean_signed", "minus_c10_mean", "minus_c10_low",
        "minus_c10_high", "minus_c10_verdict"))
    keyed(summary, ("representation", "predictor"), "exp3b by_size",
          {(name, c) for name in (*REPRESENTATIONS, "all") for c in grids})
    for row in summary:
        check_error_row(row, grids[row["predictor"]], actual, "exp3b by_size")
        check_rates(row, grids[row["predictor"]], actual, "exp3b by_size")

    subdomains = sources.csv("outputs/followup/E8/subdomains.csv", (
        "y", "yl1", "yl2", "rows", "duplicate", "conflicting", "too_long", "eligible", "qualifies"))
    eligible = {f"needs{quota}": sum(integer(row["eligible"], "subdomains") >= quota
                                     for row in subdomains) for quota in (70, 100)}
    used = {label for base in bases for label, _ in base["classes"]}
    require(used <= {int(row["y"]) for row in subdomains if int(row["eligible"]) >= 100},
            "Exp3B uses a subdomain without 100 eligible texts")

    def per_class(value, where):
        return INT(value.removeprefix("c"), where)
    return {"step3/exp3b.json": {
        "schema": "step3-exp3b@1", "percents": PERCENTS, "draws": 10_000, "bases": bases,
        "eligibleSubdomains": eligible, "increased": rises,
        "tied": counts_grid(sims, "tied", at), "sizes": sizes,
        "overlap": table(overlap, OVERLAP_SPEC, "exp3b overlap"),
        "summary": table(summary, {**calibration_spec("minus_c10"),
                                   "perClass": (per_class, "predictor"),
                                   "texts": (lambda v, w: 10 * per_class(v, w), "predictor")},
                         "exp3b by_size")}}


def build(sources, corpus, step2):
    return {**exp1(sources, step2), **exp2(sources, corpus), **exp3a(sources, step2),
            **exp3b(sources)}
