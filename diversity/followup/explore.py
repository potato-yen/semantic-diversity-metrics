"""E1, E4 and E5: replay the exploratory score checks on the frozen v1-fp16 vectors."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.stats import spearmanr

from ..analysis import paired_change
from ..data import read_json, read_jsonl, write_json, write_jsonl
from ..extension import FORMAL, SIZES, read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..metrics import cosine_gram, diversity_scores
from ..settings import EIGENVALUE_ATOL, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import TFIDF, digest
from . import course, frozen
from .e9 import summarize_pairs
from .encode import CORPUS_SHA256, git, input_sha256, load_corpus, write_checksums

ROOT = Path("outputs/followup")
METRICS = ("pairwise", "nearest_neighbor", "vendi", "q2", "qinf")
KINDS = ("raw", "centered")
CLASSES = 10
BASES = 30  # Clean C bases per sample size.

BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 180_000, 10_000

CONCENTRATION_PERCENT = 30
ARRANGEMENTS = ("even", "three", "one")
# Each pair is (reference, arrangement). The reference also sets the tie tolerance.
COMPARISONS = (("clean", "even"), ("clean", "three"), ("clean", "one"),
               ("even", "three"), ("even", "one"))
TRIALS, PER_INTENT, COPIED, SELECTED = 60, 48, 12, 60
POOL = CLASSES * (PER_INTENT + COPIED)

SEEDS = {
    "E1": (None, course.SEED_NOTE),
    "E4": (BOOTSTRAP_SEED, "default_rng(180000) resamples clean bases 10,000 times for the "
                           "agreement intervals, n=300 first, then n=600. The draws are shared by every row."),
    "E5": ([8, 9], "default_rng([8, t]) places the copies and default_rng([9, t]) builds the "
                   "selection pools, with t from 0 to 59."),
}

SUBSET = ("sample_size", "subset_id")
METHOD = ("kind", "representation")
SCORE_KEYS = {"E1": (*METHOD, *SUBSET), "E4": (*METHOD, *SUBSET),
              "E5": ("representation", *SUBSET, "arrangement")}
COMPARISON = ("reference", "arrangement", "representation", "metric")
TABLE_KEYS = {
    "E1": {"paired_differences": (*METHOD, "metric", *SUBSET),
           "summary": (*METHOD, "metric"),
           "summary_by_condition": (*METHOD, "metric", "sample_size", "level"),
           "totals": ("kind", "metric")},
    "E4": {"pairs": (*METHOD, *SUBSET), "agreement": METHOD, "ratio": METHOD},
    "E5": {"concentration_pairs": (*COMPARISON, *SUBSET),
           "concentration_summary": COMPARISON,
           "concentration_by_size": (*COMPARISON, "sample_size"),
           "concentration_totals": ("reference", "arrangement", "metric"),
           "selection": ("method", "representation", "trial"),
           "selection_summary": ("method", "representation")},
}
RECORDS = {"E1": (), "E4": (), "E5": ("concentration", "selection")}
POOLED = ("totals", "concentration_totals")  # These need all five representations.
TEXT = {"subset_id", "experiment", "baseline_id", "representation", "kind", "arrangement"}
WHOLE = {"sample_size", "level"}


# Scores and vector operations

def measure(X):
    """Return the five scores with the largest eigenvalue of K/n and the squared mean norm."""
    X = np.asarray(X, dtype=np.float64)
    values = diversity_scores(X)  # Also rejects invalid rows and negative eigenvalues.
    gram, n = cosine_gram(X), len(X)
    spectrum = eigvalsh(gram / n)
    p = np.clip(spectrum, 0, None)
    p = p[p > 0] / p.sum()
    if not course.close(np.exp(-(p @ np.log(p))), values["vendi"]):
        raise ValueError("Vendi q=1 differs from diversity.metrics")
    return {**values, "q2": float(1 / (p @ p)), "qinf": float(1 / p.max()),
            "lambda_max": float(spectrum[-1]), "mean_norm2": float(gram.sum() / n ** 2)}


def scores(X):
    """Return the five scores of dense unit vectors."""
    values = measure(X)
    return {metric: values[metric] for metric in METRICS}


def center(X, mu):
    """Subtract the corpus mean and scale each row back to unit length."""
    shifted = np.asarray(X, dtype=np.float64) - mu
    norms = np.linalg.norm(shifted, axis=1, keepdims=True)
    # A norm within the Gram tolerance is rounding noise, so its direction has no meaning.
    if not np.isfinite(norms).all() or (norms <= GRAM_ATOL).any():
        raise ValueError("Centering produced zero or non-finite rows")
    return shifted / norms


def corpus_mean(matrix):
    return np.asarray(matrix.mean(axis=0), dtype=np.float64).ravel()


def dense(matrix, positions):
    values = matrix[positions]
    return values.toarray() if sparse.issparse(values) else values


def copies(perm, m, k):
    """Return the source position of every sentence in one class.

    The first m entries of perm are replaced. The next k entries are copied in rotation.
    """
    perm = np.asarray(perm)
    if perm.ndim != 1 or not np.array_equal(np.sort(perm), np.arange(len(perm))):
        raise ValueError("Expected a permutation of zero-based positions")
    if not 1 <= k <= m or m + k > len(perm):
        raise ValueError(f"Cannot replace {m} of {len(perm)} sentences from {k} sources")
    source = np.arange(len(perm))
    source[perm[:m]] = np.resize(perm[m:m + k], m)
    return source


# E1 and E4: scores of the frozen subsets

def subset_keys(ledgers, representations):
    return [{**{key: item[key] for key in (*SUBSET, "experiment", "level")},
             "baseline_id": item["baseline_id"] or "", "representation": representation, "kind": kind}
            for representation in representations for item in ledgers for kind in KINDS]


def measure_subsets(ledgers, rows, matrices):
    index = {row["id"]: i for i, row in enumerate(rows)}
    result = []
    for representation, matrix in matrices.items():
        started, mean = perf_counter(), corpus_mean(matrix)
        for item in ledgers:
            X = dense(matrix, course.positions(item["samples"], index))
            result.extend(measure(vectors) for vectors in (X, center(X, mean)))
        print(f"{representation}: {len(ledgers)} subsets, {perf_counter() - started:.1f} s", flush=True)
    return {"scores": [{**key, **values} for key, values in
                       zip(subset_keys(ledgers, matrices), result, strict=True)]}


def check_frozen(rows):
    """Raw scores of the frozen subsets must match the published ones within tolerance."""
    keys = ("sample_size", "subset_id", "representation")
    actual = [{**{key: row[key] for key in keys}, "metric": metric, "score": row[metric]}
              for row in rows for metric in METRICS[:3]]
    wanted = course.by_key(actual, course.SCORE_KEYS)
    expected = [{key: row[key] for key in (*course.SCORE_KEYS, "score")}
                for row in read_csv(course.FROZEN / "scores.csv")
                if tuple(row[key] for key in course.SCORE_KEYS) in wanted]
    course.check_table("frozen scores", actual, expected, course.SCORE_KEYS)


def check_subsets(base, ledgers, representations):
    rows, expected = base["scores"], subset_keys(ledgers, representations)
    if [{key: row[key] for key in expected[0]} for row in rows] != expected:
        raise ValueError("Scores do not cover the frozen subsets in ledger order")
    for row in rows:
        n = row["sample_size"]
        if not (np.isfinite([row[name] for name in (*METRICS, "lambda_max", "mean_norm2")]).all()
                and course.close(row["qinf"] * row["lambda_max"], 1)
                and course.close(row["pairwise"], (1 - row["mean_norm2"]) * n / (n - 1))
                and row["mean_norm2"] <= row["lambda_max"] + EIGENVALUE_ATOL):
            raise ValueError(f"Inconsistent scores: {row}")
    check_frozen([row for row in rows if row["kind"] == "raw"])


def paired_rows(rows):
    """Yield (clean row, polluted row) for every polluted C subset."""
    clean = {tuple(row[key] for key in (*METHOD, *SUBSET)): row
             for row in rows if row["experiment"] == "C" and row["level"] == 0}
    for row in rows:
        if row["experiment"] == "C" and row["level"] != 0:
            yield clean[row["kind"], row["representation"], row["sample_size"], row["baseline_id"]], row


def pooled(pairs, keys):
    """Count directions over all representations. Their raw differences are not averaged."""
    return [{key: value for key, value in row.items() if key not in ("mean_delta", "std_delta")}
            for row in summarize_pairs(pairs, keys)]


def e1_tables(base):
    pairs = []
    for clean, row in paired_rows(base["scores"]):
        for metric in METRICS:
            delta, direction = paired_change(clean[metric], row[metric])
            pairs.append({**{key: row[key] for key in (*METHOD, *SUBSET, "level", "baseline_id")},
                          "metric": metric, "clean": clean[metric], "score": row[metric],
                          "delta": delta, "direction": direction})
    keys = TABLE_KEYS["E1"]
    return {"paired_differences": pairs,
            "summary": summarize_pairs(pairs, keys["summary"]),
            "summary_by_condition": summarize_pairs(pairs, keys["summary_by_condition"]),
            "totals": pooled(pairs, keys["totals"])}


def bootstrap_draws():
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return {n: rng.integers(0, BASES, (BOOTSTRAP_DRAWS, BASES)) for n in SIZES}


def agreement_interval(pairs, draws):
    """Resample clean bases within each size, keeping all pairs of a base together."""
    total = np.zeros(BOOTSTRAP_DRAWS)
    for n, chosen in draws.items():
        counts = Counter()
        for pair in pairs:
            if pair["sample_size"] == n:
                counts[pair["baseline_id"]] += pair["same"]
        if len(counts) != BASES:
            raise ValueError(f"Expected {BASES} clean bases for n={n}, got {len(counts)}")
        total += np.array(list(counts.values()))[chosen].sum(axis=1)
    return [float(value) for value in np.percentile(total / len(pairs), (2.5, 97.5))]


def agreement(pairs, draws):
    up_pairwise = np.array([pair["direction_pairwise"] == "increased" for pair in pairs])
    up_qinf = np.array([pair["direction_qinf"] == "increased" for pair in pairs])
    a, b = up_pairwise.mean(), up_qinf.mean()
    observed = float((up_pairwise == up_qinf).mean())
    chance = float(a * b + (1 - a) * (1 - b))
    low, high = agreement_interval(pairs, draws)
    constant = chance == 1  # Both scores moved the same single way in every pair.
    return {"count": len(pairs), "increased_pairwise": int(up_pairwise.sum()),
            "increased_qinf": int(up_qinf.sum()), "increased_both": int((up_pairwise & up_qinf).sum()),
            "agreement": observed, "agreement_low": low, "agreement_high": high, "chance": chance,
            "kappa": np.nan if constant else (observed - chance) / (1 - chance),
            "kappa_reason": "chance_agreement_is_one" if constant else ""}


def rank_correlation(pairs):
    first, second = ([pair[f"change_{metric}"] for pair in pairs] for metric in ("pairwise", "qinf"))
    if len(set(first)) == 1 or len(set(second)) == 1:
        return {"spearman_rho": np.nan, "spearman_reason": "constant_changes"}
    return {"spearman_rho": float(spearmanr(first, second).statistic), "spearman_reason": ""}


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def e4_tables(base):
    pairs = []
    for clean, row in paired_rows(base["scores"]):
        pair = {key: row[key] for key in (*METHOD, *SUBSET, "level", "baseline_id")}
        for metric in ("pairwise", "qinf"):
            delta, direction = paired_change(clean[metric], row[metric])
            pair.update({f"delta_{metric}": delta, f"direction_{metric}": direction,
                         f"change_{metric}": row[metric] / clean[metric] - 1})
        # A tie counts as "not increased".
        pair["same"] = ((pair["direction_pairwise"] == "increased")
                        == (pair["direction_qinf"] == "increased"))
        pairs.append(pair)

    draws, rows = bootstrap_draws(), []
    for (kind, representation), group in grouped(pairs, METHOD).items():
        rows.append({"kind": kind, "representation": representation, **agreement(group, draws),
                     **rank_correlation(group)})
    if {row["representation"] for row in rows} == set(METHODS):
        for (kind,), group in grouped(pairs, ("kind",)).items():
            rows.append({"kind": kind, "representation": "all", **agreement(group, draws),
                         "spearman_rho": np.nan, "spearman_reason": "not_pooled_across_representations"})

    ratios = []
    for key, group in grouped(base["scores"], METHOD).items():
        values = np.array([row["mean_norm2"] / row["lambda_max"] for row in group])
        ratios.append({**dict(zip(METHOD, key)), "count": len(values), "min": float(values.min()),
                       "median": float(np.median(values)), "max": float(values.max())})
    return {"pairs": pairs, "agreement": rows, "ratio": ratios}


# E5: concentrated copies and selection by total distance

def concentration_records(ledgers):
    """Rebuild every copy position from the frozen ledger and the [8, t] streams."""
    clean = [item for item in ledgers if item["experiment"] == "C" and item["level"] == 0]
    records = []
    for t, item in enumerate(clean):
        n, b = item["sample_size"], item["sample_size"] // CLASSES
        m = b * CONCENTRATION_PERCENT // 100
        samples = sorted(item["samples"], key=lambda sample: sample["intent"])  # Stable.
        rng = np.random.default_rng([8, t])
        permutations = [rng.permutation(b) for _ in range(CLASSES)]
        sources = {name: np.concatenate([start + copies(perm, m, k) for start, perm
                                         in zip(range(0, n, b), permutations, strict=True)]).tolist()
                   for name, k in zip(ARRANGEMENTS, (m, 3, 1), strict=True)}
        # Total, distinct sentences, and replacements per class must not depend on k.
        kept = {tuple(sorted(set(source))) for source in sources.values()}
        if len(kept) != 1 or len(kept.pop()) != n - CLASSES * m or any(
                np.any(np.array(source) // b != np.arange(n) // b) for source in sources.values()):
            raise ValueError(f"Arrangements of {item['subset_id']} are not matched")
        records.append({"sample_size": n, "subset_id": item["subset_id"], "seed": [8, t],
                        "replaced_per_intent": m, "ids": [sample["id"] for sample in samples],
                        "permutations": [perm.tolist() for perm in permutations], "sources": sources})
    return records


def concentration_keys(records, representations):
    return [{"sample_size": record["sample_size"], "subset_id": record["subset_id"],
             "representation": representation, "arrangement": arrangement}
            for representation in representations for record in records
            for arrangement in ("clean", *ARRANGEMENTS)]


def selection_pools(rows):
    """Draw each pool, its starting sentence, and the random selection from [9, t]."""
    labels = np.array([row["intent"] for row in rows])
    intents = np.unique(labels)
    records = []
    for t in range(TRIALS):
        rng, pool = np.random.default_rng([9, t]), []
        for intent in rng.choice(intents, CLASSES, replace=False):
            chosen = rng.choice(np.flatnonzero(labels == intent), PER_INTENT, replace=False)
            pool.extend([*chosen, *chosen[:COPIED]])
        start = int(rng.integers(POOL))
        records.append({"trial": t, "seed": [9, t], "pool_ids": [rows[i]["id"] for i in pool],
                        "start": start, "random": rng.choice(POOL, SELECTED, replace=False).tolist(),
                        "selected": {kind: {} for kind in KINDS}})
    return records


def farthest_sum(distance, start, size):
    """Repeatedly add the sentence with the largest total distance to those already chosen."""
    total, chosen = distance[start].copy(), [start]
    while len(chosen) < size:
        total[chosen[-1]] = -np.inf
        chosen.append(int(total.argmax()))  # argmax returns the first position on ties.
        total += distance[chosen[-1]]
    return chosen


def pool_distance(vectors, codes):
    """Expand distances between distinct sentences, so copies tie exactly."""
    distance = 1 - np.clip(cosine_gram(vectors), -1, 1)
    np.fill_diagonal(distance, 0)
    return distance[np.ix_(codes, codes)]


def measure_e5(ledgers, rows, matrices):
    index = {row["id"]: i for i, row in enumerate(rows)}
    concentration, selection = concentration_records(ledgers), selection_pools(rows)
    result = []
    for representation, matrix in matrices.items():
        started, mean = perf_counter(), corpus_mean(matrix)
        for record in concentration:
            X = dense(matrix, [index[sample_id] for sample_id in record["ids"]])
            result.append(scores(X))
            result.extend(scores(X[record["sources"][name]]) for name in ARRANGEMENTS)
        for record in selection:
            distinct = list(dict.fromkeys(record["pool_ids"]))
            order = {sample_id: i for i, sample_id in enumerate(distinct)}
            codes = [order[sample_id] for sample_id in record["pool_ids"]]
            X = dense(matrix, [index[sample_id] for sample_id in distinct])
            for kind, vectors in zip(KINDS, (X, center(X, mean)), strict=True):
                record["selected"][kind][representation] = farthest_sum(
                    pool_distance(vectors, codes), record["start"], SELECTED)
        print(f"{representation}: {len(concentration)} bases and {len(selection)} pools, "
              f"{perf_counter() - started:.1f} s", flush=True)
    return {"scores": [{**key, **values} for key, values in
                       zip(concentration_keys(concentration, matrices), result, strict=True)],
            "concentration": concentration, "selection": selection}


def check_e5(base, ledgers, representations):
    if base["concentration"] != concentration_records(ledgers):
        raise ValueError("Copy positions differ from the ledger and the [8, t] streams")
    expected = concentration_keys(base["concentration"], representations)
    if [{key: row[key] for key in expected[0]} for row in base["scores"]] != expected:
        raise ValueError("Concentration scores are incomplete or out of order")
    if not np.isfinite([[row[metric] for metric in METRICS] for row in base["scores"]]).all():
        raise ValueError("Concentration scores contain non-finite values")
    check_frozen([row for row in base["scores"] if row["arrangement"] == "clean"])

    if [record["trial"] for record in base["selection"]] != list(range(TRIALS)):
        raise ValueError(f"Expected {TRIALS} ordered selection trials")
    for record in base["selection"]:
        pool, size = record["pool_ids"], PER_INTENT + COPIED
        greedy = [record["selected"][kind][name] for kind in KINDS for name in representations]
        if (len(pool) != POOL or len(set(pool)) != CLASSES * PER_INTENT
                or any(pool[i:i + COPIED] != pool[i + PER_INTENT:i + size] for i in range(0, POOL, size))
                or any(len(chosen) != SELECTED or len(set(chosen)) != SELECTED
                       or not set(chosen) <= set(range(POOL)) for chosen in (record["random"], *greedy))
                or any(chosen[0] != record["start"] for chosen in greedy)):
            raise ValueError(f"Invalid selection record for trial {record['trial']}")


def concentration_summary(pairs, keys):
    """Report arrangement minus reference, the opposite sign of the stored delta."""
    return [{**{key: row[key] for key in keys}, "count": row["count"], "higher": row["increased"],
             "tied": row["tied"], "lower": row["decreased"], "higher_rate": row["increased_rate"],
             "mean_difference": -row["mean_delta"], "std_difference": row["std_delta"]}
            for row in summarize_pairs(pairs, keys)]


def e5_tables(base):
    by_key = {tuple(row[key] for key in SCORE_KEYS["E5"]): row for row in base["scores"]}
    pairs = []
    for reference, arrangement in COMPARISONS:
        for (*key, name), row in by_key.items():
            if name != arrangement:
                continue
            baseline = by_key[*key, reference]
            for metric in METRICS:
                delta, direction = paired_change(baseline[metric], row[metric])
                pairs.append({"reference": reference, "arrangement": arrangement,
                              "representation": row["representation"], "metric": metric,
                              "sample_size": row["sample_size"], "subset_id": row["subset_id"],
                              "reference_score": baseline[metric], "score": row[metric],
                              "delta": delta, "direction": direction})

    chosen = []
    for record in base["selection"]:
        lists = [("random", "none", record["random"])]
        lists += [(kind, name, positions) for kind, group in record["selected"].items()
                  for name, positions in group.items()]
        chosen += [{"method": method, "representation": name, "trial": record["trial"],
                    "extra_copies": SELECTED - len({record["pool_ids"][i] for i in positions})}
                   for method, name, positions in lists]
    summary = []
    for key, group in grouped(chosen, ("method", "representation")).items():
        values = np.array([row["extra_copies"] for row in group])
        summary.append({"method": key[0], "representation": key[1], "count": len(values),
                        "mean": float(values.mean()), "std": float(values.std(ddof=1)),
                        "min": int(values.min()), "max": int(values.max())})
    keys = TABLE_KEYS["E5"]
    return {"concentration_pairs": pairs,
            **{name: concentration_summary(pairs, keys[name])
               for name in ("concentration_summary", "concentration_by_size")},
            "concentration_totals": pooled(pairs, keys["concentration_totals"]),
            "selection": chosen, "selection_summary": summary}


# Saving, checking, and the command line

MEASURE = {"E1": measure_subsets, "E4": measure_subsets, "E5": measure_e5}
CHECK = {"E1": check_subsets, "E4": check_subsets, "E5": check_e5}
TABLES = {"E1": e1_tables, "E4": e4_tables, "E5": e5_tables}


def files(name):
    return {"run.json", "scores.csv", *(f"{record}.jsonl" for record in RECORDS[name]),
            *(f"{table}.csv" for table in TABLE_KEYS[name])}


def select_ledgers(name):
    ledgers = course.load_frozen()
    return ledgers if name == "E4" else [item for item in ledgers if item["experiment"] == "C"]


def write_base(name, base, directory):
    course.write_csv(directory / "scores.csv", base["scores"])
    for record in RECORDS[name]:
        write_jsonl(directory / f"{record}.jsonl", base[record])


def read_base(name, directory):
    rows = [{key: value if key in TEXT else int(value) if key in WHOLE else float(value)
             for key, value in row.items()} for row in read_csv(directory / "scores.csv")]
    return {"scores": rows, **{record: read_jsonl(directory / f"{record}.jsonl")
                               for record in RECORDS[name]}}


def expected_inputs():
    """Return every committed input hash, including the caches, without reading a vector."""
    formal = FORMAL / "run.json"
    return {**course.frozen_inputs(), formal.as_posix(): digest(formal), **frozen.published()[0]}


def run(name):
    record = course.start_run("explore")
    git("ls-files", "--error-unmatch", "diversity/followup/frozen.py", "diversity/followup/e9.py")
    output = ROOT / name
    if output.exists():
        raise FileExistsError(f"{output} already exists and will not be overwritten")
    record["seed"], record["seed_note"] = SEEDS[name]
    started = perf_counter()
    ledgers = select_ledgers(name)
    rows, matrices, hashes = frozen.load()
    inputs = {**input_sha256(), **expected_inputs(), **hashes}
    seconds = {"load_and_validate": perf_counter() - started}

    before = perf_counter()
    base = MEASURE[name](ledgers, rows, matrices)
    seconds["measure"] = perf_counter() - before
    before = perf_counter()
    with TemporaryDirectory(prefix=f".{name}-", dir=ROOT) as directory:
        staging = Path(directory)
        write_base(name, base, staging)
        base = read_base(name, staging)  # Build the tables from exactly what is published.
        CHECK[name](base, ledgers, METHODS)
        tables = TABLES[name](base)
        for table, table_rows in tables.items():
            course.write_csv(staging / f"{table}.csv", table_rows)
        course.load_frozen()  # The frozen package must be unchanged after the run.
        seconds.update(check_and_summarize=perf_counter() - before, total=perf_counter() - started)
        write_json(staging / "run.json", {
            "stage": f"{name} exploratory replay on the frozen v1-fp16 vectors", **record,
            "input_sha256": inputs,
            "settings": {"representations": list(METHODS), "metrics": list(METRICS), "tfidf": TFIDF,
                         "gram_atol": GRAM_ATOL, "eigenvalue_atol": EIGENVALUE_ATOL,
                         "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL},
            "subsets": len(ledgers), "score_rows": len(base["scores"]),
            "table_rows": {table: len(table_rows) for table, table_rows in tables.items()},
            "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(output)
    report(name, tables)
    print(f"Saved {len(base['scores'])} score rows and {len(tables)} tables to {output}")


def read_committed(name, ledgers):
    """Check the committed files and their inputs, and return the stored measurements."""
    output = ROOT / name
    course.check_directory(output, files(name))
    recorded = read_json(output / "run.json")["input_sha256"]
    changed = [key for key, value in expected_inputs().items() if recorded.get(key) != value]
    if changed or recorded["clean_corpus_jsonl"] != CORPUS_SHA256:
        raise ValueError(f"{output} was built from different inputs: {changed}")
    base = read_base(name, output)
    CHECK[name](base, ledgers, METHODS)
    return base


def verify(name):
    """Rebuild every table from the committed measurements. No vectors are read."""
    base = read_committed(name, select_ledgers(name))
    tables = TABLES[name](base)
    for table, rows in tables.items():
        course.check_table(table, rows, read_csv(ROOT / name / f"{table}.csv"), TABLE_KEYS[name][table])
    report(name, tables)
    print(f"Verified {len(base['scores'])} score rows and {len(tables)} tables in {ROOT / name}")


def verify_tfidf(name):
    """Recompute the TF-IDF part from the raw CLINC150 files and compare it with the results."""
    ledgers = select_ledgers(name)
    committed = read_committed(name, ledgers)
    rows = load_corpus()
    base = MEASURE[name](ledgers, rows, {"tfidf": course.fit_tfidf(rows)})
    CHECK[name](base, ledgers, ("tfidf",))
    course.check_table("scores", base["scores"], course.only_tfidf(committed["scores"]), SCORE_KEYS[name])
    if name == "E5":
        for record in committed["selection"]:
            record["selected"] = {kind: {"tfidf": group["tfidf"]}
                                  for kind, group in record["selected"].items()}
        if base["selection"] != committed["selection"]:
            raise ValueError("The recomputed TF-IDF selections differ from the committed ones")
    tables = {table: rows for table, rows in TABLES[name](base).items() if table not in POOLED}
    for table, table_rows in tables.items():
        # "none" marks the random selection, which uses no representation.
        reference = [row for row in read_csv(ROOT / name / f"{table}.csv")
                     if row["representation"] in ("tfidf", "none")]
        course.check_table(table, table_rows, reference, TABLE_KEYS[name][table])
    print(f"TF-IDF: {len(base['scores'])} score rows and {len(tables)} tables match {ROOT / name}")


def report(name, tables):
    if name == "E1":
        for row in tables["totals"]:
            print(f"  {row['kind']:<8} {row['metric']:<16} increased {row['increased']}/{row['count']}")
    elif name == "E4":
        for row in tables["agreement"]:
            print(f"  {row['kind']:<8} {row['representation']:<7} agreement {row['agreement']:.3f} "
                  f"[{row['agreement_low']:.3f}, {row['agreement_high']:.3f}], "
                  f"kappa {row['kappa']:.3f}, rho {row['spearman_rho']:.3f}")
    else:
        for row in tables["concentration_totals"]:
            if (row["reference"], row["arrangement"]) == ("even", "one"):
                print(f"  one source above even copies, {row['metric']:<16} "
                      f"{row['increased']}/{row['count']}")
        for row in tables["selection_summary"]:
            print(f"  {row['method']:<8} {row['representation']:<7} mean extra copies {row['mean']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(TABLES))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true",
                       help="rebuild the tables from the committed measurements without vectors")
    modes.add_argument("--tfidf-only", action="store_true",
                       help="recompute TF-IDF from the raw data and compare without saving")
    arguments = parser.parse_args()
    if arguments.verify:
        verify(arguments.experiment)
    elif arguments.tfidf_only:
        verify_tfidf(arguments.experiment)
    else:
        run(arguments.experiment)


if __name__ == "__main__":
    main()
