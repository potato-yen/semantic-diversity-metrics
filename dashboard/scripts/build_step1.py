"""Step 1: 200 new CLINC150 bases, three source arrangements, five metrics, raw and centred."""

from collections import Counter

from shared import *
from sources import close, direction, keyed, require, require_close

RESULTS, SAMPLES = "outputs/followup/step1/results/", "outputs/followup/step1/samples/"
KINDS, ARRANGEMENTS = ("raw", "centered"), ("uniform", "3", "1")
SIZES = (300, 600)
SHORT = {"decrease": "d", "tie": "t", "increase": "u"}
ID = ("representation", "kind", "metric")


def interval(name, factor=1, source=None):
    """Three converters for an estimate and its interval. A negative factor swaps the ends."""
    source = source or name
    low, high = ("_low", "_high") if factor > 0 else ("_high", "_low")
    return {name: (scaled(factor), source), f"{name}Low": (scaled(factor), source + low),
            f"{name}High": (scaled(factor), source + high)}


def check_lists(sources, corpus):
    bases = sources.jsonl(SAMPLES + "bases.jsonl")
    variants = sources.jsonl(SAMPLES + "variants.jsonl")
    require([base["t"] for base in bases] == list(range(200)), "Step 1 bases are not t=0..199")
    require([(row["t"], row["rate"]) for row in variants]
            == [(t, rate) for t in range(200) for rate in PERCENTS], "Step 1 variant records")
    files = {size: {"schema": "step1-samples@1", "n": size, "offsets": ID_OFFSETS,
                    "bases": [], "records": []} for size in SIZES}
    identical = set()
    for base in bases:
        size, samples = base["sample_size"], base["samples"]
        require(size == SIZES[base["t"] // 100] and base["base_id"] == base["t"] % 100
                and len(samples) == size == len({row["id"] for row in samples}),
                f"Step 1 base {base['t']}")
        labels = blocks(samples, size // 10, lambda row: (row["domain"], row["intent"]))
        require(len({domain for domain, _ in labels}) == 10, f"Domains of base {base['t']}")
        files[size]["bases"].append({"t": base["t"], "base": base["base_id"], "seed": base["seed"],
                                     "intents": [corpus[label] for label in labels],
                                     "ids": [encode_id(row["id"]) for row in samples]})
    for row in variants:
        base = bases[row["t"]]
        size, m = base["sample_size"], base["sample_size"] // 10 * row["rate"] // 100
        b = size // 10
        where = f"step 1 variant t={row['t']} rate={row['rate']}"
        require((row["sample_size"], row["base_id"], row["replaced_per_intent"])
                == (size, base["base_id"], m), f"Fields of {where}")
        require(all(sorted(order) == list(range(b)) for order in row["permutations"])
                and len(row["permutations"]) == 10, f"Permutations of {where}")
        removed = [order[:m] for order in row["permutations"]]
        donors = [order[m:2 * m] for order in row["permutations"]]
        for name in ARRANGEMENTS:
            k = m if name == "uniform" else int(name)
            expected = list(range(size))
            for c in range(10):
                for i, position in enumerate(removed[c]):
                    expected[c * b + position] = c * b + donors[c][i % k]
            require(row["sources"][name] == expected, f"Sources {name} of {where}")
            require(len(set(expected)) == size - 10 * m, f"Distinct texts of {where}")
        same = [name for name in ARRANGEMENTS[1:] if row["sources"][name] == row["sources"]["uniform"]]
        require(row["identical_to_uniform"] == same, f"identical_to_uniform of {where}")
        identical |= {(row["t"], row["rate"], name) for name in same}
        files[size]["records"].append({"t": row["t"], "percent": row["rate"], "seed": row["seed"],
                                       "removed": removed, "sources": donors})
    require(identical == {(t, 10, "3") for t in range(100)},
            "Three sources should equal uniform only at n=300, 10%")
    return files, identical


def read_scores(sources, identical):
    expected = {(name, kind, str(t), rate, variant) for name in REPRESENTATIONS for kind in KINDS
                for t in range(200) for rate, variant in
                [("0", "clean"), *((str(p), v) for p in PERCENTS for v in ARRANGEMENTS)]}
    rows = keyed(sources.csv(RESULTS + "scores.csv", (
        "representation", "kind", "t", "sample_size", "base_id", "rate", "variant", *METRICS,
        "lambda_max", "mean_norm2")),
        ("representation", "kind", "t", "rate", "variant"), "step 1 scores", expected)
    require(len(rows) * len(METRICS) == 100_000, "Expected 100,000 step 1 scores")
    scores = {}
    for name, row in rows.items():
        t = int(name[2])
        require((row["sample_size"], row["base_id"]) == (str(SIZES[t // 100]), str(t % 100)),
                f"Base of step 1 score {name}")
        scores[name[0], name[1], t, int(name[3]), name[4]] = [
            number(row[metric], "step 1 scores") for metric in METRICS]
    for name in REPRESENTATIONS:
        for kind in KINDS:
            for t, rate, variant in identical:
                require(all(close(a, b) for a, b in zip(scores[name, kind, t, rate, variant],
                                                        scores[name, kind, t, rate, "uniform"])),
                        "Identical lists have different scores")
    return scores


def check_groups(rows, keys, groups, columns, where):
    """Match stored direction counts and mean differences with the recomputed pairs."""
    for name, row in keyed(rows, keys, where, groups).items():
        group = groups[name]
        counts = Counter(direction(before, after) for before, after in group)
        for column, label in columns.items():
            require(integer(row[column], where) == counts[label], f"{column} of {name} in {where}")
        if group:
            mean = fmean(after - before for before, after in group)
            stored = (-number(row["mean_drop"], where) if "mean_drop" in row
                      else number(row["mean_difference"], where))
            require(abs(mean - stored) <= 1e-10 + 1e-8 * abs(stored), f"Mean of {name} in {where}")
        if "mean_relative_change" in row:
            require_close(fmean(after / before - 1 for before, after in group),
                          number(row["mean_relative_change"], where), f"Change of {name}")


P1_COLUMNS = {"decreased": "decrease", "tied": "tie", "increased": "increase"}
P2_COLUMNS = {"lower": "decrease", "tied": "tie", "higher": "increase"}
P1_FIELDS = ("count", "decreased", "tied", "increased", "increased_rate", "increased_rate_low",
             "increased_rate_high", "increased_rate_reason", "mean_drop", "mean_drop_low",
             "mean_drop_high", "mean_drop_reason", "mean_relative_change",
             "mean_relative_change_low", "mean_relative_change_high",
             "mean_relative_change_reason")
P1_SPEC = {"representation": TEXT, "kind": TEXT, "metric": TEXT, "arrangement": (TEXT, "variant"),
           "count": INT, "decrease": (INT, "decreased"), "tie": (INT, "tied"),
           "increase": (INT, "increased"), **interval("rate", 1, "increased_rate"),
           **interval("meanDelta", -1, "mean_drop"),
           **interval("meanRelativeChange", 1, "mean_relative_change")}
P2_FIELDS = ("higher", "tied", "lower", "higher_rate", "higher_rate_low", "higher_rate_high",
             "mean_difference", "mean_difference_low", "mean_difference_high")
P2_SPEC = {"representation": TEXT, "kind": TEXT, "metric": TEXT, "arrangement": (TEXT, "variant"),
           "count": INT, "lower": INT, "tie": (INT, "tied"), "higher": INT,
           **interval("rate", 1, "higher_rate"), **interval("meanDelta", 1, "mean_difference")}
E4_FIELDS = ("count", "increased_pairwise", "increased_qinf", "increased_both", "agreement",
             "agreement_low", "agreement_high", "chance", "kappa", "kappa_reason", "spearman_rho",
             "spearman_reason", "ratio_median_clean", "ratio_median_dirty")
E4_SPEC = {"representation": TEXT, "kind": TEXT, "arrangement": (TEXT, "variant"), "count": INT,
           "increasePairwise": (INT, "increased_pairwise"), "increaseQinf": (INT, "increased_qinf"),
           "increaseBoth": (INT, "increased_both"), **interval("agreement"), "chance": NUM,
           "kappa": OPT, "kappaReason": (REASON, "kappa_reason"), "rho": (OPT, "spearman_rho"),
           "rhoReason": (REASON, "spearman_reason"), "ratioClean": (NUM, "ratio_median_clean"),
           "ratioContaminated": (NUM, "ratio_median_dirty")}


def check_agreement(rows, keys, groups, where):
    """groups maps a key to pairs of rise indicators for pairwise distance and q=inf."""
    for name, row in keyed(rows, keys, where, groups).items():
        group = groups[name]
        n, first, second = len(group), sum(a for a, _ in group), sum(b for _, b in group)
        both, same = sum(a and b for a, b in group), sum(a == b for a, b in group) / len(group)
        require((n, first, second, both) == tuple(integer(row[column], where) for column in (
            "count", "increased_pairwise", "increased_qinf", "increased_both")),
            f"Rises of {name} in {where}")
        require_close(same, number(row["agreement"], where), f"Agreement of {name}")
        chance = (first * second + (n - first) * (n - second)) / n ** 2
        kappa = nullable(row["kappa"], where)
        if chance == 1:
            require(kappa is None and row["kappa_reason"], f"Kappa of {name} should be undefined")
        else:
            require(abs(kappa - (same - chance) / (1 - chance)) < 1e-9, f"Kappa of {name}")


def build(sources, corpus):
    files, identical = check_lists(sources, corpus)
    scores = read_scores(sources, identical)
    result = {f"step1/samples-{size}.json": files[size] for size in SIZES}

    p1, pooled, p2, e4 = {}, {}, {}, {}
    for name in REPRESENTATIONS:
        for kind in KINDS:
            clean = [scores[name, kind, t, 0, "clean"] for t in range(200)]
            dirty = {v: [scores[name, kind, t, p, v] for t in range(200) for p in PERCENTS]
                     for v in ARRANGEMENTS}
            p1_text = {v: [""] * len(METRICS) for v in ARRANGEMENTS}
            p2_text = {v: [""] * len(METRICS) for v in ARRANGEMENTS[1:]}
            for i in range(600):
                t, percent = i // 3, PERCENTS[i % 3]
                cell = (str(SIZES[t // 100]), str(percent))
                for v in ARRANGEMENTS:
                    found = []
                    for m, metric in enumerate(METRICS):
                        before, after = clean[t][m], dirty[v][i][m]
                        found.append(direction(before, after))
                        p1_text[v][m] += SHORT[found[-1]]
                        p1.setdefault((*cell, v, name, kind, metric), []).append((before, after))
                        if v == "uniform":
                            pooled.setdefault((v, name, kind, metric), []).append((before, after))
                            continue
                        even, group = dirty["uniform"][i][m], p2.setdefault(
                            (*cell, v, name, kind, metric), [])
                        if (t, percent, v) in identical:
                            p2_text[v][m] += "x"  # Same list as uniform: not a comparison.
                        else:
                            p2_text[v][m] += SHORT[direction(even, after)]
                            group.append((even, after))
                    e4.setdefault((*cell, v, name, kind), []).append(
                        (found[0] == "increase", found[4] == "increase"))
            result[f"step1/scores-{name}-{kind}.json"] = {
                "schema": "step1-scores@1", "representation": name, "kind": kind,
                "metrics": METRICS, "percents": PERCENTS, "clean": clean, "contaminated": dirty,
                "p1Directions": p1_text, "p2Directions": p2_text}

    cell = ("sample_size", "rate", "variant", *ID)
    where = {"n": (INT, "sample_size"), "percent": (INT, "rate")}
    p1_rows = sources.csv(RESULTS + "p1.csv", (*cell, *P1_FIELDS, "identical_to_uniform"))
    pooled_rows = sources.csv(RESULTS + "p1_pooled.csv", ("variant", *ID, *P1_FIELDS))
    p2_rows = sources.csv(RESULTS + "p2.csv", (*cell, "zero_difference_pairs", "compared",
                                               "reason", "count", *P2_FIELDS))
    e4_rows = sources.csv(RESULTS + "e4.csv", (*cell[:5], *E4_FIELDS))
    check_groups(p1_rows, cell, p1, P1_COLUMNS, "step 1 p1")
    check_groups(pooled_rows, ("variant", *ID), pooled, P1_COLUMNS, "step 1 p1_pooled")
    check_groups(p2_rows, cell, p2, P2_COLUMNS, "step 1 p2")
    check_agreement(e4_rows, cell[:5], e4, "step 1 e4")
    for row in p2_rows:
        excluded = (row["sample_size"], row["rate"], row["variant"]) == ("300", "10", "3")
        require((row["compared"], row["reason"], row["zero_difference_pairs"]) == (
            ("False", "identical_to_uniform", "100") if excluded else ("True", "", "0")),
            "Step 1 p2 exclusions")
    result["step1/stats.json"] = {
        "schema": "step1-stats@1",
        "p1": table(p1_rows, {**where, **P1_SPEC, "identicalToUniform":
                              (BOOL, "identical_to_uniform")}, "p1"),
        "p1Pooled": table(pooled_rows, P1_SPEC, "p1_pooled"),
        "p2": table(p2_rows, {**where, **P2_SPEC, "identicalPairs": (INT, "zero_difference_pairs"),
                              "compared": BOOL, "reason": REASON}, "p2"),
        "e4": table(e4_rows, {**where, **E4_SPEC}, "e4")}
    return result
