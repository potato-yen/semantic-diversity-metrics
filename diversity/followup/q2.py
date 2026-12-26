"""Test the reversal formula on Vendi q=2, with the Step 2 bases and distances 1 - cosine^2.

For unit vectors, q2 = n^2 / sum(K^2) = n^2 / (n^2 - sum(D2)) with D2 = 1 - K^2, so q2 rises
exactly when the mean D2 rises. The formula therefore takes d_w and s_plus from D2 unchanged.

baseline  simulates the fixed CLINC150 q=2 reversal rates.
predict   needs the committed baseline. It applies the formula to the 100 calibration texts of
          every WOS base and simulates replacements on the same texts. No validation list is opened.
score     needs --confirmed and committed predictions that are already on a remote. It simulates
          the WOS validation texts and runs once.
verify    rebuilds every table from the stored counts and predictions. No vector is read.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..data import read_json, read_jsonl, write_json
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..metrics import cosine_gram
from ..settings import EIGENVALUE_ATOL, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL
from ..vectors import TFIDF, digest
from . import course, wos
from .encode import MODELS, git, write_checksums
from .explore import dense, measure
from .simulation import check_distances, count_changes
from .simulation import drops as mean_drops
from .step1 import read_json_text
from .step2 import (BASELINE as STEP2_BASELINE, BASELINE_FILES as STEP2_BASELINE_FILES, BASES, CELL,
                    CLASSES, DRAWS, PER_CLASS, RATES, SAMPLES, SAMPLES_FILES, SIZE, check_inputs,
                    file_hashes, replacements, require_committed)
from .step2_predict import CALIBRATION_FILES, read_calibration
from .step2_score import (CACHE_FILES, FAMILIES, RESULTS as STEP2_RESULTS, RESULTS_FILES as
                          STEP2_RESULTS_FILES, clinc_matrices, cube, primary, published, wos_matrices)
from .step3 import (BATCH as B_BATCH, CALIBRATION, DRAWS as B_DRAWS, FEW_RISES, change_batches, error,
                    mean_interval, scale)
from .step3_scale import error_rows, formula, known_parameters, parts, rates, spread
from .wos_encode import CACHE, ENCODING, ENCODING_FILES

ROOT = Path("outputs/followup/q2")
BASELINE, PREDICTIONS, RESULTS = ROOT / "baseline", ROOT / "predictions", ROOT / "results"
MODULE, TESTS, SPEC = "diversity/followup/q2.py", "tests/test_q2.py", "docs/followup/protocol-q2.md"

SEEDS = {"clinc150": 810_000, "wos": 820_000, "calibration": 830_000}  # + 3t + j
INTERVAL_SEED = 880_000
SEED_NOTE = (
    "The bases are those of Step 2. Base t and rate index j use default_rng(start + 3t + j) with "
    "start 810000 for CLINC150, 820000 for the WOS validation texts, and 830000 for the 1,000,000 "
    "draws on the 100 calibration texts. Intervals use default_rng(880000).integers(0, 100, "
    "(10000, 1, 100)).")

FILES = {BASELINE: {"run.json", "simulations.csv", "replay.csv", "baseline.csv"},
         PREDICTIONS: {"run.json", "predictions.csv", "simulations.csv"},
         RESULTS: {"run.json", "simulations.csv", "replay.csv", "parameters.csv", "errors.csv",
                   "primary.csv", "by_representation.csv"}}
STEP2_FILES = {STEP2_BASELINE: STEP2_BASELINE_FILES, SAMPLES: SAMPLES_FILES, ENCODING: ENCODING_FILES,
               STEP2_RESULTS: STEP2_RESULTS_FILES}
KEYS = {"errors": ("t", "representation", "percent"), "primary": ("excluded",),
        "by_representation": ("representation", "predictor")}
WHOLE = {"t", "percent", "seed", "replaced_per_class", "draws", "increased", "tied", "decreased"}


# Pure functions with independent tests

def squared_distances(X):
    """Return 1 - cosine^2 between unit vectors, with a zero diagonal."""
    D2 = 1 - np.clip(cosine_gram(np.asarray(X)), -1, 1) ** 2
    np.fill_diagonal(D2, 0)
    return D2


def squares(D2):
    """Return the sum of the squared cosines, n^2 - sum(D2).

    D2 must be 1 - cosine^2: finite, symmetric, zero diagonal, every entry in [0, 1] up to
    GRAM_ATOL. These
    checks are cheap and run on every call. Positive semidefiniteness of 1 - D2 is not
    checked here, because drops and reversals call this in the simulation loop; see
    check_squared_kernel."""
    D2 = check_distances(D2)
    total = len(D2) ** 2 - D2.sum()
    if np.diag(D2).any() or not np.allclose(D2, D2.T, rtol=0, atol=GRAM_ATOL) or total <= 0:
        raise ValueError("Expected a symmetric matrix of 1 - cosine^2 with a zero diagonal")
    if (D2 < -GRAM_ATOL).any() or (D2 > 1 + GRAM_ATOL).any():
        raise ValueError("Every entry of 1 - cosine^2 must lie in [0, 1]")
    return total


def check_squared_kernel(D2):
    """Full check of a D2 given directly: squares, plus K^2 = 1 - D2 positive semidefinite.

    One eigendecomposition, so call it once at an input boundary, not per draw. The study
    never needs it: D2 comes from unit vectors through squared_distances, which makes K^2
    positive semidefinite (Schur product theorem), and simulate compares each base with the
    eigenvalue score in check_direct. The tolerance follows metrics.vendi_from_spectrum."""
    squares(D2)
    D2 = np.asarray(D2, dtype=np.float64)
    smallest = np.linalg.eigvalsh((1 - D2) / len(D2))[0]
    if smallest < -EIGENVALUE_ATOL:
        raise ValueError(f"1 - D2 is not positive semidefinite: minimum eigenvalue of K^2/n {smallest}")
    return D2


def score(D2):
    return float(len(D2) ** 2 / squares(D2))


def drops(D2, changes):
    """Return clean minus polluted q=2, one value per row of copy-count changes."""
    n, clean = len(D2), squares(D2)
    changes = np.asarray(changes)
    if changes.ndim != 2 or changes.shape[1] != n or not len(changes):
        raise ValueError(f"Expected changes of shape (draws, {n}), got {changes.shape}")
    if not np.issubdtype(changes.dtype, np.integer) or (changes < -1).any() or changes.sum(axis=1).any():
        raise ValueError("Changes must be integers of at least -1 that sum to zero in every draw")
    gain = n * (n - 1) * mean_drops(D2, changes)  # Increase of the sum of squared cosines.
    return n ** 2 * gain / (clean * (clean + gain))


def reversals(D2, changes):
    """Return how many replacements raise, tie, or lower q=2 under the shared tolerance."""
    increased, tied = count_changes(score(D2), drops(D2, changes))
    return increased, tied, len(changes) - increased - tied


def calibrate(X, percents):
    """Return (d_w, s_plus, reversal probabilities at n = 600) from 10 blocks of 10 unit vectors."""
    X = np.asarray(X)
    if X.ndim != 2 or len(X) != CALIBRATION:
        raise ValueError(f"Expected {CLASSES} blocks of {wos.CALIBRATION} vectors, got shape {X.shape}")
    dw, s_plus = spread(squared_distances(X), CLASSES)
    return dw, s_plus, formula(dw, s_plus, percents, SIZE)


def predict_representation(bases, index, matrix, percents):
    """Predict every base and rate, ordered by t. Only calibration rows of matrix are read."""
    result = []
    for base in sorted(bases, key=lambda base: base["t"]):
        X = dense(matrix, course.positions(base["samples"], index))
        dw, s_plus, probabilities = calibrate(X, percents)
        result.extend({"t": base["t"], "percent": percent, "d_w": dw, "s_plus": s_plus,
                       "predicted": probability}
                      for percent, probability in zip(percents, probabilities, strict=True))
    return result


# Simulation. matrices maps a representation to (matrix, row index).

def check_direct(X, D2, change=None):
    """Score one version from its eigenvalues and return the relative gap to the D2 form."""
    expected = score(D2)
    if change is not None:
        X = X[np.repeat(np.arange(len(X)), 1 + change)]
        expected -= drops(D2, change[None])[0]
    direct = measure(X)["q2"]
    if not course.close(expected, direct):
        raise ValueError(f"q=2 is {direct} from the eigenvalues, but {expected} from D2")
    return abs(expected / direct - 1)


def replacement_cells(bases, seed_start, draws=DRAWS):
    """Yield (base, percent, changes, replay record) under the Step 2 replacement rule."""
    for base in bases:
        for j, percent in enumerate(RATES):
            m, seed = PER_CLASS * percent // 100, seed_start + len(RATES) * base["t"] + j
            changes = replacements(PER_CLASS, m, seed, draws)
            yield base, percent, changes, {
                "t": base["t"], "percent": percent, "seed": seed, "replaced_per_class": m,
                "draws": draws, "changes_sha256": sha256(changes).hexdigest()}


def load_base(base, matrices):
    X = {name: dense(matrix, course.positions(base["samples"], index))
         for name, (matrix, index) in matrices.items()}
    return X, {name: squared_distances(vectors) for name, vectors in X.items()}


def simulate(bases, matrices, seed_start, draws=DRAWS):
    """Count q=2 reversals of every cell and measure d_w and s_plus of every clean base."""
    simulations, replay, parameters, largest, current = [], [], [], 0.0, None
    for base, percent, changes, record in replacement_cells(bases, seed_start, draws):
        replay.append(record)
        if base["t"] != current:
            current = base["t"]
            X, D2 = load_base(base, matrices)
            for name in matrices:
                largest = max(largest, check_direct(X[name], D2[name]))
                dw, s_plus = spread(D2[name], CLASSES)
                parameters.append({"t": current, "representation": name, "d_w": dw, "s_plus": s_plus})
            if current % 10 == 0:
                print(f"simulated base {current}", flush=True)
        for name in matrices:
            largest = max(largest, check_direct(X[name], D2[name], changes[0]))
            increased, tied, decreased = reversals(D2[name], changes)
            simulations.append({"t": current, "representation": name, "percent": percent,
                                "clean_q2": score(D2[name]), "draws": draws, "increased": increased,
                                "tied": tied, "decreased": decreased})
    return simulations, replay, parameters, largest


def simulate_calibration(bases, matrices, draws=B_DRAWS, batch=B_BATCH):
    """Count q=2 rises on the 100 calibration texts and scale the rates to n = 600."""
    rows = []
    for base in bases:
        X, D2 = load_base(base, matrices)
        for j, percent in enumerate(RATES):
            m, seed = wos.CALIBRATION * percent // 100, SEEDS["calibration"] + len(RATES) * base["t"] + j
            rises = dict.fromkeys(D2, 0)
            for number, changes in enumerate(change_batches(m, seed, draws, batch)):
                for name, matrix in D2.items():
                    if number == 0:
                        check_direct(X[name], matrix, changes[0])
                    rises[name] += reversals(matrix, changes)[0]
            rows.extend({"t": base["t"], "representation": name, "percent": percent, "seed": seed,
                         "draws": draws, "increased": count,
                         "predicted": scale(count, draws, CALIBRATION, SIZE)}
                        for name, count in rises.items())
        if base["t"] % 10 == 0:
            print(f"simulated calibration base {base['t']}", flush=True)
    return rows


# Tables, derived only from published files

def read_rows(path):
    return [{key: value if key in ("representation", "changes_sha256") else int(value) if key in WHOLE
             else float(value) for key, value in row.items()} for row in read_csv(path)]


def check_cover(rows, fields=CELL, count=BASES):
    """Every base and representation, and every rate if present, must appear once."""
    rate_values = RATES if "percent" in fields else (None,)
    expected = {(t, name, percent) for t in range(count) for name in METHODS for percent in rate_values}
    found = [(row["t"], row["representation"], row.get("percent")) for row in rows]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("The stored rows do not cover every cell once")


def check_counts(simulations, draws=DRAWS):
    for row in simulations:
        counts = [row[name] for name in ("increased", "tied", "decreased")]
        if (row["draws"] != draws or min(counts) < 0 or sum(counts) != draws
                or not 1 - GRAM_ATOL <= row["clean_q2"] <= SIZE + GRAM_ATOL):
            raise ValueError(f"Invalid simulation counts: {row}")


def check_published_scores(simulations, dataset):
    """The clean scores must match the q=2 scores published in Step 2."""
    stored = {(int(row["t"]), row["representation"]): float(row["q2"])
              for row in read_csv(STEP2_RESULTS / "descriptive_scores.csv")
              if (row["dataset"], row["kind"], row["variant"]) == (dataset, "raw", "clean")}
    for row in simulations:
        if not course.close(row["clean_q2"], stored[row["t"], row["representation"]]):
            raise ValueError(f"The clean q=2 score differs from Step 2: {row}")


def baseline_table(simulations):
    """Average the reversal rate of every base with equal weight."""
    table = []
    for name in METHODS:
        for percent in RATES:
            cell = [row for row in simulations if (row["representation"], row["percent"]) == (name, percent)]
            totals = {key: sum(row[key] for row in cell) for key in ("increased", "tied", "decreased")}
            # Every base has the same number of draws, so pooling equals the mean of the rates.
            table.append({"representation": name, "percent": percent, "bases": len(cell), **totals,
                          "reversal_rate": totals["increased"] / sum(totals.values())})
    return table


def check_predictions(rows):
    check_cover(rows)
    for row in rows:
        (probability,) = formula(row["d_w"], row["s_plus"], (row["percent"],), SIZE)
        if not course.close(row["predicted"], probability):
            raise ValueError(f"The prediction does not follow from d_w and s_plus: {row}")


def check_scaled(rows, draws=B_DRAWS):
    check_cover(rows)
    for row in rows:
        if (row["draws"] != draws or not 0 <= row["increased"] <= draws or not course.close(
                row["predicted"], scale(row["increased"], draws, CALIBRATION, SIZE))):
            raise ValueError(f"Invalid simulation on the calibration texts: {row}")


def result_tables(simulations, parameters, predictions, scaled, fixed_rows):
    """Build the errors, the primary comparison, and the descriptive summary."""
    actual = rates(simulations)
    fixed = np.array([row["reversal_rate"] for row in fixed_rows]).reshape(len(METHODS), len(RATES))
    predictors = {"formula": cube(predictions, "predicted"),
                  "fixed": np.broadcast_to(fixed, actual.shape),
                  "scaled_simulation": cube(scaled, "predicted"), "fifty": np.full(actual.shape, 0.5),
                  "known": known_parameters(parameters, SIZE)}
    errors = {name: error(values, actual) for name, values in predictors.items()}
    summary = []
    for representation, part in parts():
        for name, values in predictors.items():
            difference = (errors["formula"] - errors[name])[:, part].mean(axis=(1, 2))
            gap = mean_interval(difference, INTERVAL_SEED)
            summary.append({
                "representation": representation, "predictor": name,
                "mean_predicted": float(100 * values[:, part].mean()),
                "mean_actual": float(100 * actual[:, part].mean()),
                "mean_error": float(errors[name][:, part].mean()),
                "median_error": float(np.median(errors[name][:, part])),
                "mean_signed": float(100 * (values - actual)[:, part].mean()),
                **{f"formula_minus_{key}": gap[key] for key in ("mean", "low", "high")}})
    return {"errors": error_rows({}, predictors, actual),
            "primary": primary(errors["formula"], errors["fixed"], INTERVAL_SEED),
            "by_representation": summary}


def read_baseline(directory=BASELINE):
    """Return the 15 fixed rates after rebuilding them from the stored counts."""
    simulations = read_rows(directory / "simulations.csv")
    check_cover(simulations)
    check_counts(simulations)
    table = baseline_table(simulations)
    course.check_table("baseline", table, read_csv(directory / "baseline.csv"), ("representation", "percent"))
    return simulations, table


def read_predictions(directory=PREDICTIONS):
    predictions, scaled = (read_rows(directory / f"{name}.csv") for name in ("predictions", "simulations"))
    check_predictions(predictions)
    check_scaled(scaled)
    return predictions, scaled


def tables_from(directory):
    simulations, parameters = (read_rows(directory / f"{name}.csv") for name in ("simulations", "parameters"))
    check_cover(simulations)
    check_counts(simulations)
    check_published_scores(simulations, "wos")
    check_cover(parameters, ("t", "representation"))
    return result_tables(simulations, parameters, *read_predictions(), read_baseline()[1])


# Files and the command line

def start(files):
    """Require a clean checkout and committed inputs, and return the run record."""
    record = course.start_run("q2")
    git("ls-files", "--error-unmatch", MODULE, TESTS, SPEC)
    commits = {directory.as_posix(): require_committed(directory, names) for directory, names in files.items()}
    for directory, names in files.items():
        course.check_directory(directory, names)
    return {**record, "stage_commits": commits}


def require_new(directory):
    if directory.exists():
        raise FileExistsError(f"{directory} already exists and will not be overwritten")


def require_caches(*roots):
    missing = [str(root / key / name) for root in roots for key in MODELS for name in CACHE_FILES
               if not (root / key / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing cache files: {', '.join(missing)}")


def stage_inputs(stage):
    """Hash the committed files that a stage opens."""
    used = {BASELINE: {STEP2_BASELINE: ("bases.jsonl",), STEP2_RESULTS: ("descriptive_scores.csv",)},
            PREDICTIONS: {BASELINE: FILES[BASELINE], SAMPLES: CALIBRATION_FILES, ENCODING: ENCODING_FILES},
            RESULTS: {BASELINE: FILES[BASELINE], PREDICTIONS: FILES[PREDICTIONS],
                      SAMPLES: ("validation.jsonl", "run.json"), ENCODING: ENCODING_FILES,
                      STEP2_RESULTS: ("descriptive_scores.csv",)}}[stage]
    hashes = {name: value for directory, files in used.items()
              for name, value in file_hashes(directory, ("SHA256SUMS", *files)).items()}
    if stage == BASELINE:
        hashes[course.FULL_RUN.as_posix()] = digest(course.FULL_RUN)
    return hashes


def settings(stage):
    shared = {"representations": list(METHODS), "percents": list(RATES), "bases": BASES,
              "sample_size": SIZE, "metric": "Vendi q=2 = n^2 / sum(K^2)", "distance": "1 - cosine^2",
              "reversal": "clean - polluted < -(atol + rtol * clean), on the q=2 score",
              "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL, "gram_atol": GRAM_ATOL,
              "eigenvalue_atol": EIGENVALUE_ATOL, "tfidf": TFIDF, "cache_keys": course.CACHE_KEYS}
    return {**shared, **{
        BASELINE: {"draws": DRAWS, "denominator": "all draws, ties included"},
        PREDICTIONS: {
            "calibration_texts": CALIBRATION, "simulation_draws": B_DRAWS, "batch": B_BATCH,
            "formula": "Phi(-d_w * sqrt(r / (2 * 600)) / s_plus), s_plus = 99/100 * s_minus, from D2",
            "scaling": "Phi(Phi^-1((k + 0.5) / (draws + 1)) * sqrt(100 / 600))", "few_rises": FEW_RISES},
        RESULTS: {
            "draws": DRAWS, "error_unit": "percentage points", "families": FAMILIES,
            "primary": "mean over bases of |formula - actual| - |fixed - actual|, equal cell weights",
            "interval": {"draws": 10_000, "percentiles": [2.5, 97.5], "method": "linear"}}}[stage]}


def seeds(stage):
    def span(name):
        return [SEEDS[name], SEEDS[name] + len(RATES) * BASES - 1]
    return {BASELINE: {"replacement": span("clinc150")}, PREDICTIONS: {"replacement": span("calibration")},
            RESULTS: {"replacement": span("wos"), "interval": INTERVAL_SEED}}[stage]


def save(stage, title, record, tables, build, started, **extra):
    """Write the raw tables, build the rest from the stored files, and publish the directory."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{stage.name}-", dir=ROOT) as directory:
        staging = Path(directory) / stage.name
        staging.mkdir()
        for name, rows in tables.items():
            course.write_csv(staging / f"{name}.csv", rows)
        built = build(staging)
        for name, rows in built.items():
            course.write_csv(staging / f"{name}.csv", rows)
        write_json(staging / "run.json", {
            "stage": title, **record, "seed": seeds(stage), "seed_note": SEED_NOTE,
            "input_sha256": {**stage_inputs(stage), "uv.lock": digest(Path("uv.lock"))},
            "settings": settings(stage), **extra, "seconds": perf_counter() - started,
            "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(stage)
    return built


def build_baseline(directory):
    simulations = read_rows(directory / "simulations.csv")
    check_cover(simulations)
    check_counts(simulations)
    check_published_scores(simulations, "clinc150")
    return {"baseline": baseline_table(simulations)}


def baseline():
    record = start({directory: STEP2_FILES[directory] for directory in (STEP2_BASELINE, STEP2_RESULTS)})
    require_new(BASELINE)
    require_caches(course.FP32)
    started = perf_counter()
    bases = read_jsonl(STEP2_BASELINE / "bases.jsonl")
    simulations, replay, _, gap = simulate(bases, clinc_matrices(), SEEDS["clinc150"])
    tables = save(BASELINE, "Fixed CLINC150 baseline of q=2 reversal rates", record,
                  {"simulations": simulations, "replay": replay}, build_baseline, started,
                  max_relative_gap_to_eigenvalues=gap)
    report_baseline(tables["baseline"])
    print(f"Saved {BASELINE}. Commit it before predicting.")


def report_baseline(table):
    for row in table:
        print(f"  {row['representation']:<7} {row['percent']}%  {100 * row['reversal_rate']:.3f}%")


def few_rises(scaled):
    return {name: sum(row["increased"] < FEW_RISES for row in scaled if row["representation"] == name)
            for name in METHODS}


def predict():
    # The Step 2 results are not an input here, and only calibration.jsonl is opened.
    record = start({BASELINE: FILES[BASELINE], ENCODING: ENCODING_FILES})
    record["stage_commits"][SAMPLES.as_posix()] = require_committed(SAMPLES, SAMPLES_FILES)
    require_new(PREDICTIONS)
    require_caches(CACHE)
    started = perf_counter()
    bases, matrices = read_calibration(), wos_matrices()
    predictions = [{"representation": name, **row} for name, (matrix, index) in matrices.items()
                   for row in predict_representation(bases, index, matrix, RATES)]
    scaled = simulate_calibration(bases, matrices)

    def check(directory):
        read_predictions(directory)
        return {}

    save(PREDICTIONS, "WOS q=2 reversal rates predicted from 100 calibration texts per base", record,
         {"predictions": predictions, "simulations": scaled}, check, started,
         cells_with_few_rises=few_rises(scaled))
    print(f"Saved {PREDICTIONS}. Commit it, then stop until the researcher has pushed and confirmed it.")


def score_validation(confirmed):
    if not confirmed:
        raise ValueError("Scoring needs --confirmed after the researcher has confirmed the predictions")
    record = start({**STEP2_FILES, BASELINE: FILES[BASELINE], PREDICTIONS: FILES[PREDICTIONS]})
    commit = record["stage_commits"][PREDICTIONS.as_posix()]
    remotes = published(commit)
    if not remotes:
        raise ValueError(f"Push the predictions commit {commit} before scoring")
    require_new(RESULTS)
    require_caches(CACHE)
    check_inputs(read_json(PREDICTIONS / "run.json"), stage_inputs(PREDICTIONS), PREDICTIONS)
    started = perf_counter()
    bases = read_jsonl(SAMPLES / "validation.jsonl")
    simulations, replay, parameters, gap = simulate(bases, wos_matrices(), SEEDS["wos"])
    tables = save(RESULTS, "WOS q=2 validation scores and the primary comparison",
                  {**record, "confirmed": confirmed, "remote_branches": remotes},
                  {"simulations": simulations, "replay": replay, "parameters": parameters},
                  tables_from, started, max_relative_gap_to_eigenvalues=gap)
    report(tables)
    print(f"Saved {RESULTS}")


def report(tables):
    print("Formula error minus fixed-baseline error, percentage points")
    for row in tables["primary"]:
        print(f"  without {row['excluded']:<6} {row['cells']:>2} cells  {row['mean']:+.3f} "
              f"[{row['low']:+.3f}, {row['high']:+.3f}]  formula better: {row['formula_better']}")


def verify_stage(stage):
    """Check the files, inputs, settings, and seeds of one stage, and return its record."""
    course.check_directory(stage, FILES[stage])
    record = read_json(stage / "run.json")
    check_inputs(record, stage_inputs(stage), stage)
    if record["settings"] != read_json_text(settings(stage)) or record["seed"] != seeds(stage):
        raise ValueError(f"{stage} was built with different settings or seeds")
    return record


def verify_replay(stage, bases, seed_start):
    replay = [{key: str(value) for key, value in cell[3].items()}
              for cell in replacement_cells(bases, seed_start)]
    if read_csv(stage / "replay.csv") != replay:
        raise ValueError(f"The replacement arrays of {stage} differ from the recorded hashes")


def verify():
    for stage in FILES:
        if not stage.exists():
            print(f"{stage} does not exist yet, so it was not verified")
            continue
        record = verify_stage(stage)
        if stage == BASELINE:
            simulations, table = read_baseline()
            check_published_scores(simulations, "clinc150")
            verify_replay(stage, read_jsonl(STEP2_BASELINE / "bases.jsonl"), SEEDS["clinc150"])
            report_baseline(table)
        elif stage == PREDICTIONS:
            _, scaled = read_predictions()
            if record["cells_with_few_rises"] != few_rises(scaled):
                raise ValueError("The recorded number of cells with few rises differs")
        else:
            tables = tables_from(stage)
            for name, table in tables.items():
                course.check_table(name, table, read_csv(stage / f"{name}.csv"), KEYS[name])
            verify_replay(stage, read_jsonl(SAMPLES / "validation.jsonl"), SEEDS["wos"])
            report(tables)
        print(f"Verified {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("baseline", "predict", "score", "verify"))
    parser.add_argument("--confirmed", action="store_true",
                        help="score only: the researcher has pushed and confirmed the predictions")
    arguments = parser.parse_args()
    if arguments.command == "score":
        score_validation(arguments.confirmed)
    else:
        {"baseline": baseline, "predict": predict, "verify": verify}[arguments.command]()


if __name__ == "__main__":
    main()
