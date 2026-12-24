"""Course experiments A, B and C from the frozen subset lists and the FP32 scores."""

from collections import Counter

from shared import *
from sources import direction, keyed, require, require_close

COURSE = "outputs/followup/course/"
SAMPLES = "outputs/extension-4b/samples.jsonl"
SIZES, REPEATS = (300, 600), range(1, 31)
LEVELS = {"A": (10, 30, 50, 100, 150), "B": (1, 2, 5, 10), "C": (0, 10, 30, 50)}
INTENTS_PER_DOMAIN = {"A": lambda level: (10, level // 10), "B": lambda level: (level, 10 // level),
                      "C": lambda level: (10, 1)}
RESEARCH_DIRECTION = {"increased": "increase", "decreased": "decrease", "tied": "tie"}


def key(size, subset):
    return f"{size}/{subset}"


def check_subset(record, corpus):
    """Check one list against its design and return (intents in list order, texts per intent)."""
    size, kind, level = record["sample_size"], record["experiment"], record["level"]
    where = key(size, record["subset_id"])
    domains, per_domain = INTENTS_PER_DOMAIN[kind](level)
    per_intent = size // (domains * per_domain)
    require(record["condition"] == [domains, per_domain, per_intent], f"Condition of {where}")
    require(len(record["samples"]) == record["n"] == size, f"Size of {where}")
    labels = blocks(record["samples"], per_intent, lambda row: (row["domain"], row["intent"]))
    require(all(label in corpus for label in labels), f"Unknown intent in {where}")
    spread = Counter(domain for domain, _ in labels)
    require(len(spread) == domains and set(spread.values()) == {per_domain},
            f"Domain spread of {where}")
    unique = len({row["id"] for row in record["samples"]})
    require(unique == record["unique_texts"], f"Unique texts of {where}")
    require(unique == size * (100 - (level if kind == "C" else 0)) // 100, f"Copies in {where}")
    return [corpus[label] for label in labels], per_intent


def check_replacements(record, base, per_intent):
    """Replay every replacement of a contaminated list on its clean base."""
    where = key(record["sample_size"], record["subset_id"])
    ids, clean = [row["id"] for row in base["samples"]], [row["id"] for row in base["samples"]]
    pairs, copies = [], Counter()
    for item in record["replacements"]:
        position, source = item["position"], item["source_position"]
        require(clean[position] == item["removed_id"] and clean[source] == item["source_id"],
                f"Replacement ids at {position} of {where}")
        require(position // per_intent == source // per_intent and position != source,
                f"Replacement at {position} of {where} leaves its intent")
        ids[position] = clean[source]
        copies[source] += 1
        pairs.append([position, source])
    removed = {position for position, _ in pairs}
    require(len(removed) == len(pairs) == record["sample_size"] * record["level"] // 100,
            f"Number of replacements in {where}")
    require(max(copies.values()) == 1 and not removed & set(copies), f"Source limits of {where}")
    require(ids == [row["id"] for row in record["samples"]], f"Replayed list of {where}")
    return sorted(pairs)


def cliffs_delta(lower, higher):
    """P(higher > lower) - P(higher < lower)."""
    wins = sum((b > a) - (b < a) for a in lower for b in higher)
    return wins / (len(lower) * len(higher))


def rank_correlation(levels, means):
    order = sorted(range(len(means)), key=means.__getitem__)
    ranks = [0] * len(means)
    for rank, index in enumerate(order):
        ranks[index] = rank
    n = len(levels)
    return 1 - 6 * sum((rank - i) ** 2 for i, rank in enumerate(ranks)) / (n * (n * n - 1))


def read_scores(sources, records):
    expected = {(str(size), subset, name, metric) for size, subset in records
                for name in REPRESENTATIONS for metric in COURSE_METRICS}
    rows = keyed(sources.csv(COURSE + "scores.csv", (
        "sample_size", "subset_id", "experiment", "level", "repeat", "baseline_id",
        "representation", "metric", "score")),
        ("sample_size", "subset_id", "representation", "metric"), "course scores", expected)
    require(len(rows) == 11_700, "Expected 11,700 course scores")
    for (size, subset, _, _), row in rows.items():
        record = records[int(size), subset]
        require((row["experiment"], row["level"], row["repeat"], row["baseline_id"]) == (
            record["experiment"], str(record["level"]), str(record["repeat"]),
            record["baseline_id"] or ""), f"Score row {subset} disagrees with its list")
    return {name: number(row["score"], "course scores") for name, row in rows.items()}


def build(sources, corpus):
    lists = sources.jsonl(SAMPLES)
    records = {(row["sample_size"], row["subset_id"]): row for row in lists}
    design = [(size, f"{kind}-{level}-{repeat}") for size in SIZES for kind, levels in
              LEVELS.items() for level in levels for repeat in REPEATS]
    require(len(lists) == len(records) == 780 and set(records) == set(design),
            "Expected the 780 designed subsets exactly once")
    scores = read_scores(sources, records)

    def score(size, subset):
        return [[scores[str(size), subset, name, metric] for metric in COURSE_METRICS]
                for name in REPRESENTATIONS]

    subsets, bases, pairs, base_ids = [], [], [], {size: [] for size in SIZES}
    contaminated = []
    for size, subset in design:
        record = records[size, subset]
        intents, per_intent = check_subset(record, corpus)
        common = {"id": key(size, subset), "n": size, "repeat": record["repeat"],
                  "seed": record["seed"], "perIntent": per_intent, "intents": intents,
                  "scores": score(size, subset)}
        if record["experiment"] != "C":
            require(not record["replacements"], f"Unexpected replacements in {subset}")
            subsets.append({"experiment": record["experiment"], "level": record["level"], **common})
        elif record["level"] == 0:
            bases.append(common)
            base_ids[size].append([encode_id(row["id"]) for row in record["samples"]])
        else:
            contaminated.append(record)
    index = {base["id"]: i for i, base in enumerate(bases)}
    paired = check_paired_table(sources, scores)
    for record in contaminated:
        size, subset = record["sample_size"], record["subset_id"]
        base = records[size, record["baseline_id"]]
        require(record["baseline_id"] == f"C-0-{record['repeat']}", f"Base of {subset}")
        i = index[key(size, record["baseline_id"])]
        values = score(size, subset)
        pairs.append({
            "id": key(size, subset), "base": i, "n": size, "percent": record["level"],
            "seed": record["seed"],
            "replacements": check_replacements(record, base, bases[i]["perIntent"]),
            "scores": values,
            "delta": [[after - before for after, before in zip(*rows, strict=True)]
                      for rows in zip(values, bases[i]["scores"], strict=True)],
            "direction": [[paired[str(size), subset, name, metric] for metric in COURSE_METRICS]
                          for name in REPRESENTATIONS]})

    totals = {metric: Counter(pair["direction"][r][m] for pair in pairs
                              for r in range(len(REPRESENTATIONS)))
              for m, metric in enumerate(COURSE_METRICS)}
    axes = {"representations": REPRESENTATIONS, "metrics": COURSE_METRICS}
    return {
        "course/ab.json": {"schema": "course-ab@1", **axes, "subsets": subsets,
                           **level_tables(sources, scores)},
        "course/c.json": {"schema": "course-c@1", **axes, "bases": bases, "pairs": pairs,
                          "totals": {metric: {name: count[name] for name in DIRECTIONS}
                                     for metric, count in totals.items()},
                          "summary": pair_summary(sources, pairs)},
        **{f"course/c-ids-{size}.json": {"schema": "clinc-ids@1", "offsets": ID_OFFSETS,
                                         "ids": base_ids[size]} for size in SIZES},
    }


def check_paired_table(sources, scores):
    """The research file stores clean minus contaminated. Check it and return directions."""
    rows = keyed(sources.csv(COURSE + "paired_differences.csv", (
        "sample_size", "subset_id", "experiment", "level", "repeat", "baseline_id",
        "representation", "metric", "score", "baseline_score", "delta", "direction")),
        ("sample_size", "subset_id", "representation", "metric"), "course pairs")
    require(len(rows) == 2_700, "Expected 2,700 course pairs")
    result = {}
    for name, row in rows.items():
        size, subset, representation, metric = name
        clean = scores[size, row["baseline_id"], representation, metric]
        dirty = scores[name]
        require_close(number(row["baseline_score"], "pairs"), clean, f"Clean score of {name}")
        require_close(number(row["score"], "pairs"), dirty, f"Contaminated score of {name}")
        require(abs(number(row["delta"], "pairs") - (clean - dirty)) < 1e-12,
                f"Delta of {name} is not clean minus contaminated")
        found = direction(clean, dirty)
        require(RESEARCH_DIRECTION[row["direction"]] == found, f"Direction of {name}")
        result[name] = found
    return result


def level_tables(sources, scores):
    values = {}
    for (size, subset, name, metric), value in scores.items():
        kind, level, _ = subset.split("-")
        values.setdefault((size, kind, name, metric, level), []).append(value)
    keys = ("sample_size", "experiment", "representation", "metric")
    base = {"n": (INT, "sample_size"), "experiment": TEXT, "representation": TEXT, "metric": TEXT}

    summary = sources.csv(COURSE + "summary.csv", (*keys, "level", "count", "mean", "std"))
    means = {}
    for name, row in keyed(summary, (*keys, "level"), "course summary", values).items():
        group = values[name]
        require(len(group) == 30 == integer(row["count"], "summary"), f"Count of {name}")
        require_close(fmean(group), number(row["mean"], "summary"), f"Mean of {name}")
        require_close(stdev(group), number(row["std"], "summary"), f"SD of {name}")
        means[name] = fmean(group)

    spearman = sources.csv(COURSE + "spearman.csv", (*keys, "spearman_rho", "reason"))
    designs = {name[:4] for name in values}
    for name, row in keyed(spearman, keys, "course spearman", designs).items():
        levels = LEVELS[name[1]]
        rho = rank_correlation(levels, [means[(*name, str(level))] for level in levels])
        require_close(rho, number(row["spearman_rho"], "spearman"), f"Spearman of {name}")

    cliffs = sources.csv(COURSE + "cliffs_delta.csv",
                         (*keys, "lower_level", "higher_level", "cliffs_delta"))
    steps = {(*name, str(a), str(b)) for name in designs if name[1] in "AB"
             for a, b in zip(LEVELS[name[1]], LEVELS[name[1]][1:])}
    for name, row in keyed(cliffs, (*keys, "lower_level", "higher_level"), "cliffs", steps).items():
        delta = cliffs_delta(values[(*name[:4], name[4])], values[(*name[:4], name[5])])
        require_close(delta, number(row["cliffs_delta"], "cliffs"), f"Cliff's delta of {name}")

    def only(rows):
        return [row for row in rows if row["experiment"] in "AB"]
    return {
        "summary": table(only(summary), {**base, "level": INT, "count": INT, "mean": NUM,
                                         "sd": (NUM, "std")}, "summary"),
        "spearman": table(only(spearman), {**base, "rho": (OPT, "spearman_rho"),
                                           "reason": REASON}, "spearman"),
        "cliffs": table(only(cliffs), {**base, "lower": (INT, "lower_level"),
                                       "higher": (INT, "higher_level"),
                                       "delta": (NUM, "cliffs_delta")}, "cliffs"),
    }


def pair_summary(sources, pairs):
    groups = {}
    for pair in pairs:
        for r, name in enumerate(REPRESENTATIONS):
            for m, metric in enumerate(COURSE_METRICS):
                groups.setdefault((str(pair["n"]), name, metric, str(pair["percent"])), []).append(
                    (pair["delta"][r][m], pair["direction"][r][m]))
    keys = ("sample_size", "representation", "metric", "level")
    rows = keyed(sources.csv(COURSE + "paired_summary.csv", (
        *keys, "count", "mean_delta", "std_delta", "decreased", "tied", "increased")),
        keys, "course paired summary", groups)
    result = []
    for name, row in rows.items():
        group = groups[name]
        counts = Counter(found for _, found in group)
        mean, sd = (number(row[c], "paired summary") for c in ("mean_delta", "std_delta"))
        require_close(-fmean(delta for delta, _ in group), mean, f"Mean delta of {name}")
        require_close(stdev(delta for delta, _ in group), sd, f"SD of deltas of {name}")
        for research, label in RESEARCH_DIRECTION.items():
            require_close(counts[label] / 30, number(row[research], "paired summary"),
                          f"{research} share of {name}")
        result.append([int(name[0]), name[1], name[2], int(name[3]), len(group), -mean,
                       sd, *(counts[d] for d in DIRECTIONS)])
    return {"columns": ["n", "representation", "metric", "percent", "count", "meanDelta",
                        "sdDelta", *DIRECTIONS], "rows": result}
