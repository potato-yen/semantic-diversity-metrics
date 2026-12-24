"""Step 2 before the GPU stage: the fixed CLINC150 baseline and the WOS sample lists.

baseline  draws 100 CLINC150 bases (5 domains x 2 intents), simulates 10,000 uniform
          replacements per base and rate, and saves the 15 fixed reversal rates.
sample    requires the committed baseline, then draws the 100 WOS bases with their
          validation and calibration texts from the text-free E8 rows. No text is read.
verify    replays both draws and the replacement hashes, and rebuilds the baseline table
          from the stored counts. No vector or WOS text is read.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..data import read_json, read_jsonl, write_json, write_jsonl
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..sampling import draw, sampling_pool, validate_subset
from ..settings import GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import TFIDF, digest
from . import course, wos
from .encode import CORPUS_SHA256, git, input_sha256, load_corpus, write_checksums
from .explore import dense
from .full import ordered_ids
from .simulation import check_distances, count_changes, distances, drops, mean_distance
from .step1 import load_matrix, read_json_text

ROOT = Path("outputs/followup/step2")
BASELINE = ROOT / "baseline"
SAMPLES = ROOT / "wos-samples"
MODULE = "diversity/followup/step2.py"
TESTS = "tests/test_step2.py"

BASES = 100
DOMAINS, SUBCLASSES = 5, 2
CLASSES = DOMAINS * SUBCLASSES
PER_CLASS = wos.VALIDATION  # Texts per class in every n = 600 subset.
SIZE = CLASSES * PER_CLASS
RATES = (10, 30, 50)  # Percent of each class replaced, rate index j = 0, 1, 2.
DRAWS = 10_000
CLINC_CONDITION = (DOMAINS, SUBCLASSES, PER_CLASS)
WOS_CONDITION = (DOMAINS, SUBCLASSES, wos.QUOTA)

CLINC_SEED = 300_000  # + t
CLINC_REPLACEMENT_SEED = 310_000  # + 3t + j
WOS_SEED = 400_000  # + t

BASELINE_SEEDS = {"sampling": [CLINC_SEED, CLINC_SEED + BASES - 1],
                  "replacement": [CLINC_REPLACEMENT_SEED,
                                  CLINC_REPLACEMENT_SEED + len(RATES) * BASES - 1]}
BASELINE_SEED_NOTE = (
    "Base t uses sampling.draw(pool, (5, 2, 60), 300000 + t) on the clean corpus in its cleaning "
    "order. For rate index j, default_rng(310000 + 3t + j).random((10000, 10, 60)) is sorted "
    "stably along the last axis. The first m positions of each class are removed and the next "
    "m are copied once. All representations share these changes.")
SAMPLES_SEEDS = {"sampling": [WOS_SEED, WOS_SEED + BASES - 1]}
SAMPLES_SEED_NOTE = (
    "Base t uses sampling.draw(pool, (5, 2, 70), 400000 + t) on the eligible rows in file order, "
    "with domains and Y sorted as integers. The first 60 drawn rows of each Y are validation "
    "texts and the last 10 are calibration texts.")

BASELINE_FILES = {"run.json", "bases.jsonl", "simulations.csv", "replay.csv", "baseline.csv"}
SAMPLES_FILES = {"run.json", "validation.jsonl", "calibration.jsonl"}
CELL = ("representation", "percent")


# Pure functions with independent tests

def require_integers(**values):
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")


def replacements(b, m, seed, draws):
    """Return copy-count changes of shape (draws, 10b): -1 removed, +1 copied once more."""
    require_integers(b=b, m=m, seed=seed, draws=draws)
    if m < 1 or 2 * m > b or seed < 0 or draws < 1:
        raise ValueError(f"Cannot replace {m} of {b} texts per class in {draws} draws, seed {seed}")
    order = np.random.default_rng(seed).random((draws, CLASSES, b)).argsort(axis=2, kind="stable")
    changes = np.zeros(order.shape, dtype=np.int8)
    np.put_along_axis(changes, order[:, :, :m], -1, axis=2)
    np.put_along_axis(changes, order[:, :, m:2 * m], 1, axis=2)
    return changes.reshape(draws, CLASSES * b)


def reversals(D, changes):
    """Return how many replacements raise, tie, or lower the mean pairwise distance."""
    D, changes = check_distances(D), np.asarray(changes)
    if np.diag(D).any() or not np.allclose(D, D.T, rtol=0, atol=GRAM_ATOL):
        raise ValueError("Expected a symmetric distance matrix with a zero diagonal")
    if changes.ndim != 2 or changes.shape[1] != len(D) or not len(changes):
        raise ValueError(f"Expected changes of shape (draws, {len(D)}), got {changes.shape}")
    if not np.issubdtype(changes.dtype, np.integer) or (changes < -1).any() or changes.sum(axis=1).any():
        raise ValueError("Changes must be integers of at least -1 that sum to zero in every draw")
    increased, tied = count_changes(mean_distance(D), drops(D, changes))
    return increased, tied, len(changes) - increased - tied


def eligible_rows(rows):
    """Return the E8 rows that pass the duplicate, label, and length rules, in file order."""
    try:
        columns = {name: [row[name] for row in rows] for name in wos.COLUMNS}
    except KeyError as error:
        raise ValueError(f"Missing column: {error}") from error
    if not rows or len(set(columns["row"])) != len(rows):
        raise ValueError("Expected a non-empty list of unique rows")
    # first_row identifies each distinct text, so its string stands in for the text itself.
    kept = wos.eligible([str(value) for value in columns["first_row"]], columns["y"],
                        columns["yl1"], columns["yl2"], columns["tokens"])
    return [rows[i] for i in kept]


def wos_pool(rows):
    """Group the eligible rows by domain and Y, keeping only Y with the full quota.

    Y identifies a subdomain. YL2 does not, because two Y share (YL1, YL2) = (1, 10).
    """
    pool = {}
    for row in eligible_rows(rows):
        pool.setdefault(row["yl1"], {}).setdefault(row["y"], []).append(row)
    qualifying = {domain: {y: group for y, group in groups.items() if len(group) >= wos.QUOTA}
                  for domain, groups in pool.items()}
    return {domain: groups for domain, groups in qualifying.items() if groups}


def draw_wos(pool, seed):
    """Draw 5 domains x 2 subdomains x 70 rows and split each class 60 / 10 in drawn order."""
    require_integers(seed=seed)
    if seed < 0:
        raise ValueError("seed must not be negative")
    rows = draw(pool, WOS_CONDITION, seed)
    classes = [rows[i:i + wos.QUOTA] for i in range(0, len(rows), wos.QUOTA)]
    return ([row for group in classes for row in group[:wos.VALIDATION]],
            [row for group in classes for row in group[wos.VALIDATION:]])


# Shared by the later stages

def require_committed(directory, files):
    """Exactly these files and their checksum list must be committed and unchanged."""
    expected = {(directory / name).as_posix() for name in (*files, "SHA256SUMS")}
    if set(git("ls-files", "--", directory.as_posix()).splitlines()) != expected:
        raise ValueError(f"Commit exactly {sorted(expected)} first")
    if git("status", "--porcelain", "--untracked-files=all", "--", directory.as_posix()):
        raise ValueError(f"{directory} has uncommitted or untracked changes")
    return git("log", "-1", "--format=%H", "--", directory.as_posix())


def file_hashes(directory, files):
    return {(directory / name).as_posix(): digest(directory / name) for name in sorted(files)}


def check_inputs(record, expected, directory):
    changed = [key for key, value in expected.items() if record["input_sha256"].get(key) != value]
    if changed:
        raise ValueError(f"{directory} was built from different inputs: {changed}")


def start_run(name):
    record = course.start_run(name)
    git("ls-files", "--error-unmatch", MODULE, TESTS)
    return record


# CLINC150 baseline

def clinc_bases(rows, count=BASES):
    pool, bases = sampling_pool(rows, PER_CLASS), []
    for t in range(count):
        subset = draw(pool, CLINC_CONDITION, CLINC_SEED + t)
        validate_subset(subset, CLINC_CONDITION)
        bases.append({"t": t, "seed": CLINC_SEED + t, "condition": list(CLINC_CONDITION),
                      "samples": [{key: row[key] for key in ("id", "intent", "domain")}
                                  for row in subset]})
    check_distinct(bases)
    return bases


def check_distinct(bases):
    if len({frozenset(sample["id"] for sample in base["samples"]) for base in bases}) != len(bases):
        raise ValueError("Two bases contain the same texts")


def replacement_cells(bases, draws=DRAWS):
    """Yield (base, percent, changes, replay record) for every base and rate."""
    for base in bases:
        for j, percent in enumerate(RATES):
            m, seed = PER_CLASS * percent // 100, CLINC_REPLACEMENT_SEED + len(RATES) * base["t"] + j
            changes = replacements(PER_CLASS, m, seed, draws)
            yield base, percent, changes, {
                "t": base["t"], "percent": percent, "seed": seed, "replaced_per_class": m,
                "draws": draws, "changes_sha256": sha256(changes).hexdigest()}


def check_first(X, D, change):
    """Score one polluted subset from its vectors and return its gap to the identity."""
    clean = mean_distance(D)
    direct = clean - mean_distance(distances(X[np.repeat(np.arange(len(X)), 1 + change)]))
    gap = abs(direct - drops(D, change[None])[0])
    if gap > PAIR_ATOL + PAIR_RTOL * abs(clean):
        raise ValueError(f"The replacement identity differs from direct scoring by {gap}")
    return float(gap)


def simulate(bases, matrices, draws=DRAWS):
    """Count the reversals of every cell. matrices maps a representation to (matrix, index)."""
    simulations, replay, largest_gap, current = [], [], 0.0, None
    for base, percent, changes, record in replacement_cells(bases, draws):
        replay.append(record)
        if base["t"] != current:
            current = base["t"]
            X = {name: dense(matrix, course.positions(base["samples"], index))
                 for name, (matrix, index) in matrices.items()}
            D = {name: distances(vectors) for name, vectors in X.items()}
            if current % 10 == 0:
                print(f"base {current}", flush=True)
        for name in matrices:
            largest_gap = max(largest_gap, check_first(X[name], D[name], changes[0]))
            increased, tied, decreased = reversals(D[name], changes)
            simulations.append({"t": current, "representation": name, "percent": percent,
                                "clean_pairwise": float(mean_distance(D[name])), "draws": draws,
                                "increased": increased, "tied": tied, "decreased": decreased})
    return simulations, replay, largest_gap


def read_simulations(path):
    return [{key: value if key == "representation" else float(value) if key == "clean_pairwise"
             else int(value) for key, value in row.items()} for row in read_csv(path)]


def baseline_table(simulations, count=BASES, draws=DRAWS):
    """Average the reversal rate of every base with equal weight."""
    expected = [(t, percent, name) for t in range(count) for percent in RATES for name in METHODS]
    if [(row["t"], row["percent"], row["representation"]) for row in simulations] != expected:
        raise ValueError("Simulations do not cover every base, rate, and representation in order")
    for row in simulations:
        counts = [row[name] for name in ("increased", "tied", "decreased")]
        if (row["draws"] != draws or min(counts) < 0 or sum(counts) != draws
                or not 0 <= row["clean_pairwise"] <= 2):
            raise ValueError(f"Invalid simulation counts: {row}")
    table = []
    for name in METHODS:
        for percent in RATES:
            cell = [row for row in simulations if (row["representation"], row["percent"]) == (name, percent)]
            totals = {key: sum(row[key] for row in cell) for key in ("increased", "tied", "decreased")}
            # Every base has the same number of draws, so pooling equals the mean of the rates.
            table.append({"representation": name, "percent": percent, "bases": len(cell), **totals,
                          "reversal_rate": totals["increased"] / (len(cell) * draws)})
    return table


def baseline_settings():
    return {"condition": list(CLINC_CONDITION), "bases": BASES, "sample_size": SIZE,
            "percents": list(RATES), "draws": DRAWS, "representations": list(METHODS),
            "metric": "pairwise", "reversal": "clean - polluted < -(atol + rtol * |clean|)",
            "denominator": "all draws, ties included", "pair_atol": PAIR_ATOL,
            "pair_rtol": PAIR_RTOL, "tfidf": TFIDF, "cache_keys": course.CACHE_KEYS}


def baseline():
    record = start_run("step2")
    if BASELINE.exists():
        raise FileExistsError(f"{BASELINE} already exists and will not be overwritten")
    started = perf_counter()
    rows = load_corpus()  # Checks the corpus checksum.
    bases, ids = clinc_bases(rows), ordered_ids(rows)
    matrices, vectors = {}, {}
    for name in METHODS:
        matrix, index, hashes = load_matrix(name, rows, ids)
        matrices[name] = matrix, index
        if hashes is not None:
            vectors[course.CACHE_KEYS[name]] = hashes
    seconds = {"load_and_validate": perf_counter() - started}
    before = perf_counter()
    simulations, replay, gap = simulate(bases, matrices)
    seconds["simulate"] = perf_counter() - before

    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".baseline-", dir=ROOT) as directory:
        staging = Path(directory) / BASELINE.name
        staging.mkdir()
        write_jsonl(staging / "bases.jsonl", bases)
        course.write_csv(staging / "simulations.csv", simulations)
        course.write_csv(staging / "replay.csv", replay)
        table = baseline_table(read_simulations(staging / "simulations.csv"))
        course.write_csv(staging / "baseline.csv", table)
        seconds["total"] = perf_counter() - started
        write_json(staging / "run.json", {
            "stage": "Step 2 fixed CLINC150 baseline of pairwise reversal rates", **record,
            "seed": BASELINE_SEEDS, "seed_note": BASELINE_SEED_NOTE,
            "input_sha256": {**input_sha256(), course.FULL_RUN.as_posix(): digest(course.FULL_RUN)},
            "vectors": vectors, "settings": baseline_settings(),
            "first_draw_max_identity_gap": gap, "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(BASELINE)
    report_baseline(table)
    print(f"Saved the fixed baseline to {BASELINE}. Commit it before drawing the WOS bases.")


def report_baseline(table):
    for row in table:
        print(f"  {row['representation']:<7} {row['percent']}%  {100 * row['reversal_rate']:.3f}%")


def verify_baseline():
    course.check_directory(BASELINE, BASELINE_FILES)
    record = read_json(BASELINE / "run.json")
    rows = load_corpus()
    expected = {key: value for key, value in input_sha256().items() if key != "uv.lock"}
    check_inputs(record, {**expected, "clean_corpus_jsonl": CORPUS_SHA256,
                          course.FULL_RUN.as_posix(): digest(course.FULL_RUN)}, BASELINE)
    if record["settings"] != read_json_text(baseline_settings()) or record["seed"] != BASELINE_SEEDS:
        raise ValueError(f"{BASELINE} was built with different settings or seeds")
    for key in course.CACHE_KEYS.values():
        official = course.official_run(key)
        if record["vectors"].get(key) != {name: official[name]
                                          for name in ("ids_sha256", "vectors_sha256")}:
            raise ValueError(f"The {key} vectors differ from the committed encoding record")
    bases = clinc_bases(rows)
    if read_jsonl(BASELINE / "bases.jsonl") != bases:
        raise ValueError("The stored CLINC150 bases differ from a replay of the sampling rules")
    table = baseline_table(read_simulations(BASELINE / "simulations.csv"))
    course.check_table("baseline", table, read_csv(BASELINE / "baseline.csv"), CELL)
    replay = [cell[3] for cell in replacement_cells(bases)]
    if read_csv(BASELINE / "replay.csv") != [{key: str(value) for key, value in row.items()}
                                             for row in replay]:
        raise ValueError("The replacement arrays differ from the recorded hashes")
    report_baseline(table)
    print(f"Verified {len(bases)} CLINC150 bases, {len(replay)} replacement arrays, "
          f"and {len(table)} baseline rates")


# WOS sample lists

def row_id(row):
    return f"wos-{row:05d}"


def read_e8_rows():
    """Read the committed text-free rows after checking them against their checksums."""
    course.check_directory(wos.OUTPUT, wos.FILES)
    return wos.check_rows(read_csv(wos.OUTPUT / "rows.csv"))


def wos_lists(rows, count=BASES):
    """Return the validation and calibration records of every base."""
    pool = wos_pool(rows)
    lists = {"validation": [], "calibration": []}
    for t in range(count):
        parts = draw_wos(pool, WOS_SEED + t)
        for records, part in zip(lists.values(), parts, strict=True):
            records.append({"t": t, "seed": WOS_SEED + t, "samples": [
                {"id": row_id(row["row"]), **{key: row[key] for key in ("y", "yl1", "tokens")}}
                for row in part]})
    check_wos_lists(lists, pool)
    return lists


def check_wos_lists(lists, pool):
    """Check the quotas, class blocks, labels, lengths, and the split of every base."""
    known = {row_id(row["row"]): {key: row[key] for key in ("y", "yl1", "tokens")}
             for groups in pool.values() for group in groups.values() for row in group}
    for held_out, calibration in zip(lists["validation"], lists["calibration"], strict=True):
        t, order = held_out["t"], []
        for record, size in ((held_out, wos.VALIDATION), (calibration, wos.CALIBRATION)):
            samples = record["samples"]
            blocks = [{(row["yl1"], row["y"]) for row in samples[i:i + size]}
                      for i in range(0, len(samples), size)]
            if (len(samples) != CLASSES * size or any(len(block) != 1 for block in blocks)
                    or any(known.get(row["id"]) != {key: row[key] for key in ("y", "yl1", "tokens")}
                           or row["tokens"] > wos.MAX_TOKENS for row in samples)):
                raise ValueError(f"Base {t} breaks the class, label, or length rules")
            order.append([block.pop() for block in blocks])
        ids = [row["id"] for record in (held_out, calibration) for row in record["samples"]]
        if (order[0] != order[1] or len(set(order[0])) != CLASSES
                or len({domain for domain, _ in order[0]}) != DOMAINS
                or len(set(ids)) != CLASSES * wos.QUOTA):
            raise ValueError(f"Base {t} repeats a class or text")
    check_distinct(lists["validation"])


def sample_settings(rows):
    return {"condition": list(WOS_CONDITION), "bases": BASES,
            "validation_per_class": wos.VALIDATION, "calibration_per_class": wos.CALIBRATION,
            "population": "eligible E8 rows in file order", "population_rows": len(eligible_rows(rows)),
            "subdomain": "Y, with the YL1 mode as its domain",
            "qualifying_subdomains": sum(map(len, wos_pool(rows).values())),
            "id": "wos- and the five-digit zero-based row", "length": "MiniLM tokens with special tokens",
            "max_tokens": wos.MAX_TOKENS}


def sample_inputs():
    """The lists depend on the E8 rows. The baseline hashes record that it came first."""
    return {**file_hashes(wos.OUTPUT, ("SHA256SUMS", "rows.csv")),
            **file_hashes(BASELINE, ("SHA256SUMS", *BASELINE_FILES))}


def sample():
    record = start_run("step2")
    baseline_commit = require_committed(BASELINE, BASELINE_FILES)
    course.check_directory(BASELINE, BASELINE_FILES)
    if SAMPLES.exists():
        raise FileExistsError(f"{SAMPLES} already exists and will not be overwritten")
    started = perf_counter()
    rows = read_e8_rows()
    lists = wos_lists(rows)
    with TemporaryDirectory(prefix=".wos-samples-", dir=ROOT) as directory:
        staging = Path(directory) / SAMPLES.name
        staging.mkdir()
        for name, records in lists.items():
            write_jsonl(staging / f"{name}.jsonl", records)
        write_json(staging / "run.json", {
            "stage": "Step 2 WOS bases split into validation and calibration texts", **record,
            "seed": SAMPLES_SEEDS, "seed_note": SAMPLES_SEED_NOTE,
            "baseline_commit": baseline_commit, "source": wos.SOURCE,
            "input_sha256": {**sample_inputs(), "uv.lock": digest(Path("uv.lock"))},
            "settings": sample_settings(rows),
            "seconds": perf_counter() - started, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(SAMPLES)
    report_samples(lists)
    print(f"Saved the WOS lists to {SAMPLES}. Commit them before encoding.")


def report_samples(lists):
    for name, records in lists.items():
        tokens = np.array([row["tokens"] for record in records for row in record["samples"]])
        unique = len({row["id"] for record in records for row in record["samples"]})
        print(f"  {name}: {len(records)} bases, {len(tokens)} places, {unique} distinct texts, "
              f"tokens {tokens.min()}-{tokens.max()}, median {np.median(tokens):.0f}")


def verify_samples():
    course.check_directory(SAMPLES, SAMPLES_FILES)
    record, rows = read_json(SAMPLES / "run.json"), read_e8_rows()
    check_inputs(record, sample_inputs(), SAMPLES)
    if record["settings"] != sample_settings(rows) or record["seed"] != SAMPLES_SEEDS:
        raise ValueError(f"{SAMPLES} was drawn with different settings or seeds")
    lists = wos_lists(rows)
    for name, records in lists.items():
        if read_jsonl(SAMPLES / f"{name}.jsonl") != records:
            raise ValueError(f"The stored {name} list differs from a replay of the sampling rules")
    report_samples(lists)
    print(f"Verified {len(lists['validation'])} WOS bases against a fresh replay")


def verify():
    for directory, check in ((BASELINE, verify_baseline), (SAMPLES, verify_samples)):
        if directory.exists():
            check()
        else:
            print(f"{directory} does not exist yet, so it was not verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("baseline", "sample", "verify"))
    {"baseline": baseline, "sample": sample, "verify": verify}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
