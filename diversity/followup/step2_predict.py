"""Predict the WOS reversal rates from calibration texts only.

predict  requires the committed baseline, lists, and encoding records, then applies the fixed
         formula to the 100 calibration texts of every base. validation.jsonl is never opened.
verify   recomputes every prediction from the stored d_w and s_plus. No vector is read.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..data import read_json, read_jsonl, write_json
from ..extension import read_csv
from ..extension_4b import METHODS
from ..extension_models import peak_rss
from ..settings import GRAM_ATOL
from ..vectors import TFIDF, digest
from . import course, wos
from .encode import MODELS, git, write_checksums
from .explore import dense
from .full import ordered_ids
from .simulation import distances, params
from .simulation import predict as reversal_probability
from .step1 import read_json_text
from .step2 import (BASELINE, BASELINE_FILES, BASES, CLASSES, RATES, ROOT, SAMPLES, SAMPLES_FILES,
                    SIZE, check_inputs, file_hashes, require_committed, require_integers, start_run)
from .wos_encode import CACHE, ENCODING, ENCODING_FILES, load_cache, load_wos_corpus

PREDICTIONS = ROOT / "predictions"
PREDICTIONS_FILES = {"run.json", "predictions.csv"}
CALIBRATION_FILES = ("calibration.jsonl", "run.json")  # The only list files this program opens.
KEYS = ("representation", "t", "percent")


# Pure functions with independent tests

def calibrate(X, percents):
    """Return (d_w, s_plus, reversal probabilities at n = 600) from calibration unit vectors.

    The rows hold 10 classes in blocks of 10. s_plus uses mean distances that include the text
    itself, so it is (N - 1) / N times the s_minus of simulation.params.
    """
    for percent in percents:
        require_integers(percent=percent)
        if not 0 < percent <= 50:
            raise ValueError("Every percent must lie in (0, 50]")
    X = np.asarray(X)
    if X.ndim != 2 or len(X) != CLASSES * wos.CALIBRATION:
        raise ValueError(f"Expected {CLASSES} blocks of {wos.CALIBRATION} vectors, got shape {X.shape}")
    dw, s_minus = params(distances(X), wos.CALIBRATION)
    s_plus = (len(X) - 1) / len(X) * s_minus
    if s_plus <= GRAM_ATOL:  # Rounding keeps a zero spread from being exactly zero.
        raise ValueError("The normal approximation is undefined because s_plus is zero")
    return dw, s_plus, [reversal_probability(dw, s_plus, SIZE, percent / 100) for percent in percents]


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


# Files and the command line

def read_calibration(directory=SAMPLES):
    """Read the calibration list after checking only it and run.json against SHA256SUMS."""
    lines = (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for name in CALIBRATION_FILES:
        if f"{digest(directory / name)}  {name}" not in lines:
            raise ValueError(f"Checksum mismatch: {directory / name}")
    bases = read_jsonl(directory / "calibration.jsonl")
    if [base["t"] for base in bases] != list(range(BASES)):
        raise ValueError(f"Expected bases 0 to {BASES - 1} in order")
    for base in bases:
        samples = base["samples"]
        blocks = [{row["y"] for row in samples[i:i + wos.CALIBRATION]}
                  for i in range(0, len(samples), wos.CALIBRATION)]
        if (len({row["id"] for row in samples}) != CLASSES * wos.CALIBRATION
                or len(samples) != CLASSES * wos.CALIBRATION
                or any(len(block) != 1 for block in blocks) or len(set.union(*blocks)) != CLASSES):
            raise ValueError(f"Base {base['t']} does not hold {CLASSES} blocks of calibration texts")
    return bases


def prediction_inputs():
    return {**file_hashes(BASELINE, ("SHA256SUMS", "baseline.csv")),
            **file_hashes(SAMPLES, ("SHA256SUMS", *CALIBRATION_FILES)),
            **file_hashes(ENCODING, ("SHA256SUMS", *ENCODING_FILES))}


def settings():
    return {"representations": list(METHODS), "percents": list(RATES), "bases": BASES,
            "calibration_texts": CLASSES * wos.CALIBRATION, "target_size": SIZE,
            "formula": "Phi(-d_w * sqrt(r / (2 * 600)) / s_plus), s_plus = 99/100 * s_minus",
            "tfidf": TFIDF, "cache_keys": course.CACHE_KEYS}


def check_predictions(rows):
    expected = [(name, t, percent) for name in METHODS for t in range(BASES) for percent in RATES]
    if [tuple(row[key] for key in KEYS) for row in rows] != expected:
        raise ValueError("Predictions do not cover every representation, base, and rate in order")
    for row in rows:
        probability = reversal_probability(row["d_w"], row["s_plus"], SIZE, row["percent"] / 100)
        if not course.close(row["predicted"], probability):
            raise ValueError(f"The prediction does not follow from d_w and s_plus: {row}")


def read_predictions(path):
    return [{key: value if key == "representation" else int(value) if key in KEYS else float(value)
             for key, value in row.items()} for row in read_csv(path)]


def predict():
    record = start_run("step2_predict")
    git("ls-files", "--error-unmatch", "diversity/followup/wos_encode.py")
    commits = {directory.name: require_committed(directory, files) for directory, files in (
        (BASELINE, BASELINE_FILES), (SAMPLES, SAMPLES_FILES), (ENCODING, ENCODING_FILES))}
    missing = [str(CACHE / key / name) for key in MODELS
               for name in ("run.json", "row_ids.json", "vectors.npy")
               if not (CACHE / key / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing WOS cache files: {', '.join(missing)}")
    if PREDICTIONS.exists():
        raise FileExistsError(f"{PREDICTIONS} already exists and will not be overwritten")
    started = perf_counter()
    for directory, files in ((BASELINE, BASELINE_FILES), (ENCODING, ENCODING_FILES)):
        course.check_directory(directory, files)
    bases = read_calibration()
    rows = load_wos_corpus()  # Checks the corpus checksum.
    ids, result = ordered_ids(rows), []
    # TF-IDF comes last, so that an invalid cache stops the run before anything is fitted.
    for name in (*course.CACHE_KEYS, "tfidf"):
        if name == "tfidf":
            matrix, order = course.fit_tfidf(rows), [row["id"] for row in rows]
        else:
            matrix, order = load_cache(course.CACHE_KEYS[name], ids), ids
        index = {row_id: i for i, row_id in enumerate(order)}
        result.extend({"representation": name, **row}
                      for row in predict_representation(bases, index, matrix, RATES))
        del matrix
    result.sort(key=lambda row: METHODS.index(row["representation"]))  # Stable.

    with TemporaryDirectory(prefix=".predictions-", dir=ROOT) as directory:
        staging = Path(directory) / PREDICTIONS.name
        staging.mkdir()
        course.write_csv(staging / "predictions.csv", result)
        check_predictions(read_predictions(staging / "predictions.csv"))
        write_json(staging / "run.json", {
            "stage": "Step 2 WOS reversal rates predicted from 100 calibration texts per base",
            **record, "seed_note": "No random numbers are used.", "stage_commits": commits,
            "input_sha256": {**prediction_inputs(), "uv.lock": digest(Path("uv.lock"))},
            "settings": settings(), "seconds": perf_counter() - started,
            "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(PREDICTIONS)
    print(f"Saved {len(result)} predictions to {PREDICTIONS}. Commit them, then stop until the "
          "researcher has pushed and confirmed them.")


def verify():
    if not PREDICTIONS.exists():
        print(f"{PREDICTIONS} does not exist yet, so it was not verified")
        return
    course.check_directory(PREDICTIONS, PREDICTIONS_FILES)
    record = read_json(PREDICTIONS / "run.json")
    check_inputs(record, prediction_inputs(), PREDICTIONS)
    if record["settings"] != read_json_text(settings()):
        raise ValueError(f"{PREDICTIONS} was built with different settings")
    rows = read_predictions(PREDICTIONS / "predictions.csv")
    check_predictions(rows)
    print(f"Verified {len(rows)} predictions against the stored d_w and s_plus")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("predict", "verify"))
    {"predict": predict, "verify": verify}[parser.parse_args().command]()


if __name__ == "__main__":
    main()
