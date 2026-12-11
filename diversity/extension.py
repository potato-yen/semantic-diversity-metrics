"""Run the approved CLINC150 model and sample-size extension."""

from collections import Counter
from csv import DictReader, DictWriter
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .analysis import summarize
from .data import PROCESSED, read_json, read_jsonl, write_json, write_jsonl
from .extension_models import load_model_vectors, peak_rss, prepare_models
from .metrics import diversity_scores
from .sampling import controlled_subsets, scaled_conditions, validate_pair, validate_subset
from .settings import (
    C_COPIES_PER_INTENT, EIGENVALUE_ATOL, FORMAL_REPEATS, FORMAL_SEED_START, GRAM_ATOL, PAIR_ATOL, PAIR_RTOL,
)
from .vectors import digest, load_cache, software

FORMAL = Path("outputs/formal")
OUTPUT = Path("outputs/extension")
FORMAL_ARCHIVE = "4c67c44"
SEED_600 = 3000
METRICS = ("pairwise", "nearest_neighbor", "vendi")
REPRESENTATIONS = ("tfidf", "minilm", "bge", "qwen")
SIZES = (300, 600)
SCORE_FIELDS = ("sample_size", "subset_id", "experiment", "level", "repeat",
                "baseline_id", "representation", "metric", "score")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(DictReader(handle))


def verified_formal():
    checksum = (FORMAL / "SHA256SUMS").read_text()
    committed = subprocess.check_output(
        ["git", "show", f"{FORMAL_ARCHIVE}:outputs/formal/SHA256SUMS"], text=True)
    if checksum != committed:
        raise ValueError("Formal SHA256SUMS differs from the committed reference")
    hashes = {}
    for line in checksum.splitlines():
        expected, filename = line.split(maxsplit=1)
        if digest(FORMAL / filename) != expected:
            raise ValueError(f"Original formal file differs: {filename}")
        hashes[filename] = expected
    return hashes


def make_600_ledgers(rows):
    for metadata, subset in controlled_subsets(rows, FORMAL_REPEATS, SEED_600, multiplier=2):
        yield {"sample_size": 600, **metadata, "n": len(subset),
               "unique_texts": len({row["text"] for row in subset}),
               "samples": [{key: row[key] for key in ("id", "intent", "domain")} for row in subset]}


def conditions(size):
    multiplier = size // 300
    a, b, (base,) = scaled_conditions(multiplier)
    return {
        "A": {d * i: (d, i, n) for d, i, n in a},
        "B": {d: (d, i, n) for d, i, n in b},
        "C": {copies * 100 // 30: base for copies in C_COPIES_PER_INTENT},
    }


def verify_ledgers(ledgers, rows):
    eligible = {row["id"]: row for row in rows}
    by_size = {}
    for size, seed in ((300, FORMAL_SEED_START), (600, SEED_600)):
        levels = conditions(size)
        entries = [item for item in ledgers if item["sample_size"] == size]
        by_id = {item["subset_id"]: item for item in entries}
        expected = {(exp, level, r) for exp, group in levels.items() for level in group
                    for r in range(1, FORMAL_REPEATS + 1)}
        counts = Counter((item["experiment"], item["level"], item["repeat"]) for item in entries)
        if (len(by_id) != len(expected) or counts != dict.fromkeys(expected, 1)
                or {item["seed"] for item in entries} != set(range(seed, seed + len(expected)))):
            raise ValueError(f"Unexpected subset coverage or seeds for n={size}")
        for item in entries:
            exp, level = item["experiment"], item["level"]
            condition = levels[exp][level]
            if tuple(item["condition"]) != condition or item["n"] != size:
                raise ValueError(f"Incorrect design metadata for n={size}, {item['subset_id']}")
            subset = [eligible[sample["id"]] for sample in item["samples"]]
            if any(any(saved[field] != row[field] for field in ("intent", "domain"))
                   for saved, row in zip(item["samples"], subset, strict=True)):
                raise ValueError("Sample labels differ from the shared eligible population")
            copies = level * condition[2] // 100 if exp == "C" else 0
            validate_subset(subset, condition, copies)
            if item["unique_texts"] != size - condition[0] * condition[1] * copies:
                raise ValueError("Recorded unique text count differs from the design")
            if exp == "C":
                base = by_id[item["baseline_id"]]
                if (base["experiment"] != "C" or base["level"] != 0 or base["repeat"] != item["repeat"]
                        or base["seed"] != item["baseline_seed"]
                        or len(item["replacements"]) != size - item["unique_texts"]):
                    raise ValueError("Invalid pollution pairing")
                validate_pair([eligible[s["id"]] for s in base["samples"]], subset, item["replacements"])
            elif item["baseline_id"] is not None or item["replacements"]:
                raise ValueError("A and B require independent clean samples")
        by_size[size] = len(entries)
    if sum(by_size.values()) != len(ledgers):
        raise ValueError("Unexpected subset size")
    return by_size


def verify_scores(scores, ledgers, original, representations=REPRESENTATIONS):
    expected = {
        (item["sample_size"], item["subset_id"], rep, metric)
        for item in ledgers for rep in representations for metric in METRICS
    }
    by_id = {(item["sample_size"], item["subset_id"]): item for item in ledgers}
    keys = set()
    reused = []
    for row in scores:
        size, subset_id = int(row["sample_size"]), row["subset_id"]
        key = (size, subset_id, row["representation"], row["metric"])
        item = by_id[(size, subset_id)]
        if (row["experiment"] != item["experiment"] or int(row["level"]) != item["level"]
                or int(row["repeat"]) != item["repeat"]
                or row["baseline_id"] != (item["baseline_id"] or "") or key in keys):
            raise ValueError(f"Score metadata or uniqueness check failed: {key}")
        value = float(row["score"])
        low, high = (1 - GRAM_ATOL, size + GRAM_ATOL) if row["metric"] == "vendi" else (0, 2)
        if not low <= value <= high:
            raise ValueError(f"Nonfinite or out-of-range score: {key}: {value}")
        keys.add(key)
        if size == 300 and row["representation"] in REPRESENTATIONS[:2]:
            reused.append({k: v for k, v in row.items() if k != "sample_size"})
    if keys != expected or reused != original:
        raise ValueError("Incomplete score coverage or changed original score values/order")
    return len(keys), len(reused)


def score_subset(item, representation, index, matrix):
    started = perf_counter()
    positions = [index[sample["id"]] for sample in item["samples"]]
    values = diversity_scores(matrix[positions])
    metadata = {key: item[key] for key in SCORE_FIELDS[:6]}
    timing = {"sample_size": item["sample_size"], "subset_id": item["subset_id"],
              "representation": representation, "seconds": perf_counter() - started}
    scores = [{**metadata, "representation": representation, "metric": metric, "score": score}
              for metric, score in values.items()]
    return scores, timing


def compute(ledgers, original_scores, indices, matrices):
    scores = [{"sample_size": 300, **row} for row in original_scores]
    timings = []
    for item in ledgers:
        size = item["sample_size"]
        reps = REPRESENTATIONS[2:] if size == 300 else REPRESENTATIONS
        for rep in reps:
            subset_scores, timing = score_subset(item, rep, indices[rep], matrices[rep])
            scores.extend(subset_scores)
            timings.append(timing)
        if len(timings) % 120 == 0:
            print(f"Evaluated {len(timings)}/2340 new representation–subset combinations", flush=True)
    return scores, timings


def smoke_check(ledgers, indices, matrices, original_scores):
    checked_original = {(row["subset_id"], row["representation"], row["metric"]): float(row["score"])
                        for row in original_scores}
    checks = []
    for n in SIZES:
        for level in (0, 50):
            item = next(entry for entry in ledgers if entry["sample_size"] == n
                        and entry["experiment"] == "C" and entry["level"] == level)
            for rep, matrix in matrices.items():
                order = [indices[rep][s["id"]] for s in item["samples"]]
                result = diversity_scores(matrix[order])
                if not np.isfinite(list(result.values())).all():
                    raise ValueError(f"Invalid smoke-test scores for n={n}: {rep}")
                if level == 50 and abs(result["nearest_neighbor"]) > GRAM_ATOL:
                    raise ValueError(f"Each text should have an identical neighbor: n={n}, {rep}")
                original = n == 300 and rep in REPRESENTATIONS[:2]
                if original:
                    for metric, value in result.items():
                        expected = checked_original[item["subset_id"], rep, metric]
                        if not np.isclose(value, expected, atol=1e-12, rtol=1e-12):
                            raise ValueError(f"Archived score differs in smoke check: {item['subset_id']}, {rep}")
                checks.append({"sample_size": n, "subset_id": item["subset_id"], "representation": rep,
                               "archived_scores_compared": original})
    return checks


def validate_tables(directory, representations=REPRESENTATIONS):
    count = len(representations)
    expected = {"summary": 78 * count, "spearman": 18 * count, "cliffs_delta": 42 * count,
                "paired_differences": 540 * count, "paired_summary": 18 * count}
    for name, count in expected.items():
        rows = read_csv(directory / f"{name}.csv")
        if len(rows) != count or {row["sample_size"] for row in rows} != {"300", "600"}:
            raise ValueError(f"Unexpected stratified statistics: {name}")
        if name in ("summary", "paired_summary") and any(row["count"] != "30" for row in rows):
            raise ValueError(f"Every condition must have 30 values: {name}")
        if name == "spearman":
            for row in rows:
                if (row["spearman_rho"] == "NaN") != bool(row["reason"]):
                    raise ValueError("Undefined Spearman correlation must have a recorded reason")
    return expected


def checksum_outputs(output):
    with (output / "SHA256SUMS").open("w", encoding="utf-8") as handle:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                handle.write(f"{digest(path)}  {path.relative_to(output)}\n")


def main():
    from .extension_plots import plot_extension

    utc_start = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "run.json").exists():
        raise FileExistsError(f"Completed extension already exists at {OUTPUT}")
    hashes = verified_formal()
    original_samples = read_jsonl(FORMAL / "samples.jsonl")
    original_scores = read_csv(FORMAL / "scores.csv")
    formal_run = read_json(FORMAL / "run.json")
    input_hashes = read_json(PROCESSED / "eda.json")
    if (formal_run["preprocessing"] != input_hashes["preprocessing"]
            or formal_run["dataset"] != input_hashes["dataset"]):
        raise ValueError("Data source or preprocessing differs from the formal experiment")
    model_paths = prepare_models(OUTPUT)
    prepared = perf_counter()
    rows, legacy_index, matrices, legacy_provenance = load_cache()
    if formal_run["vectors"]["sha256"] != legacy_provenance["sha256"]:
        raise ValueError("The original TF-IDF or MiniLM vector cache has changed")
    provenance = {key: legacy_provenance[key] for key in REPRESENTATIONS[:2]}
    for rep, path in model_paths.items():
        matrices[rep], provenance[rep] = load_model_vectors(path)
        if matrices[rep].shape[0] != len(rows):
            raise ValueError(f"{rep} vectors differ from the common eligible population")
    extension_index = {row["id"]: i for i, row in enumerate(rows)}
    indices = {key: legacy_index if key in REPRESENTATIONS[:2] else extension_index for key in matrices}
    ledgers = [{"sample_size": 300, **item} for item in original_samples] + list(make_600_ledgers(rows))
    sizes = verify_ledgers(ledgers, rows)
    smoke = smoke_check(ledgers, indices, matrices, original_scores)
    ready = perf_counter()
    scores, timings = compute(ledgers, original_scores, indices, matrices)
    evaluated = perf_counter()
    qwen_tag = provenance["qwen"]["settings"]["model"].rsplit("-", 1)[-1]
    with TemporaryDirectory(prefix=".results-", dir=OUTPUT) as directory:
        staging = Path(directory)
        write_jsonl(staging / "samples.jsonl", ledgers)
        with (staging / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = DictWriter(handle, fieldnames=SCORE_FIELDS)
            writer.writeheader()
            writer.writerows(scores)
        saved_ledgers = read_jsonl(staging / "samples.jsonl")
        if [dict(item, sample_size=300) for item in original_samples] != saved_ledgers[:len(original_samples)]:
            raise ValueError("The integrated n=300 ledgers differ from the originals")
        verify_ledgers(saved_ledgers, rows)
        score_count, reused = verify_scores(read_csv(staging / "scores.csv"), saved_ledgers, original_scores)
        if len(ledgers) != 780 or score_count != 9360 or reused != 2340 or len(timings) != 2340:
            raise ValueError("Integrated extension counts differ from the design")
        # The archived CSV supplies strings. Normalize analysis types without
        # rewriting the original score strings in the exported score ledger.
        summarize([{**row, "level": int(row["level"]), "repeat": int(row["repeat"]),
                    "score": float(row["score"])} for row in scores], staging)
        tables = validate_tables(staging)
        summarized = perf_counter()
        plot_extension(staging, f"Qwen3 {qwen_tag}")
        plotted = perf_counter()
        if verified_formal() != hashes:
            raise ValueError("The formal output changed during execution")
        figures = list((staging / "figures").rglob("*.pdf"))
        if len(figures) != 13 or not all(p.with_suffix(".png").is_file() for p in figures):
            raise ValueError("Missing comparison figures")
        write_json(staging / "verification.json", {
            "subsets": len(ledgers), "subsets_by_size": sizes, "representation_subset_pairs": score_count // 3,
            "scores": score_count, "original_scores_reused": reused, "new_scores": score_count - reused,
            "unchanged_original_samples": len(original_samples), "formal_file_hashes_verified": len(hashes),
            "new_gram_matrices_checked_in_metrics": len(timings), "smoke_checks": smoke,
            "table_rows": tables, "figure_count": len(figures), "nonfinite_scores": 0,
            "model_vector_exclusions": 0,
        })
        write_json(staging / "run.json", {
            "stage": "extension", "started_utc": utc_start, "software": software(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_tracked_changes": subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], text=True).splitlines(),
            "uv_lock_sha256": digest(Path("uv.lock")), "original_formal_archive": FORMAL_ARCHIVE,
            "formal_hashes": hashes, "dataset": input_hashes["dataset"], "preprocessing": input_hashes["preprocessing"],
            "legacy_vector_cache_sha256": legacy_provenance["sha256"],
            "model_caches": {rep: str(path) for rep, path in model_paths.items()}, "representations": provenance,
            "settings": {"repeats": FORMAL_REPEATS, "sizes": list(SIZES), "original_seeds": [2000, 2389],
                         "new_seeds": [SEED_600, SEED_600 + sizes[600] - 1],
                         "conditions": {n: conditions(n) for n in SIZES},
                         "c_copies_per_intent": {n: [value * n // 300 for value in C_COPIES_PER_INTENT] for n in SIZES},
                         "gram_atol": GRAM_ATOL, "eigenvalue_atol": EIGENVALUE_ATOL,
                         "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL},
            "seconds": {"prepare_models": prepared - started, "load_and_validate_inputs": ready - prepared,
                        "evaluate": evaluated - ready, "save_summarize_verify": summarized - evaluated,
                        "plots": plotted - summarized, "total": perf_counter() - started},
            "peak_rss_bytes_evaluation_process": peak_rss(),
            "per_representation_and_subset": timings,
        })
        # Publish the result marker last so interrupted publication can be rerun.
        for path in staging.rglob("*"):
            if path.is_file() and path.name != "run.json":
                target = OUTPUT / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        (staging / "run.json").rename(OUTPUT / "run.json")
    checksum_outputs(OUTPUT)
    print(f"Extension: {len(ledgers)} subsets, {score_count} scores ({score_count - reused} new)", flush=True)


if __name__ == "__main__":
    main()
