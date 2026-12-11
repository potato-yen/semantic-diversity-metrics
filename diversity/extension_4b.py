"""Append scores from the verified Homelab 4B cache to the existing extension."""

from collections import Counter
from csv import DictWriter
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from subprocess import check_output
from tempfile import TemporaryDirectory
from time import perf_counter

from .analysis import summarize
from .data import read_json, read_jsonl, write_json
from .extension import (
    FORMAL, OUTPUT as ARCHIVE, REPRESENTATIONS, SCORE_FIELDS, checksum_outputs, read_csv,
    score_subset, validate_tables, verified_formal, verify_ledgers, verify_scores,
)
from .extension_models import MODELS, VECTOR_CACHE, load_model_vectors, peak_rss
from .vectors import CACHE, digest, software

OUTPUT = Path("outputs/extension-4b")
HOMELAB = Path("outputs/homelab-qwen4b")
QWEN4B = "qwen4b"
METHODS = (*REPRESENTATIONS, QWEN4B)


def archive_hashes():
    hashes = {}
    for line in (ARCHIVE / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        if digest(ARCHIVE / filename) != expected:
            raise ValueError(f"Archived extension file differs: {filename}")
        hashes[filename] = expected
    if not {"samples.jsonl", "scores.csv", "run.json"}.issubset(hashes):
        raise ValueError("Archived extension checksum is missing required inputs")
    return hashes


def load_4b(rows):
    vectors, manifest = load_model_vectors(VECTOR_CACHE / "qwen4b-cuda")
    remote = read_json(HOMELAB / "verification.json")
    name, revision, dimensions, *_ = MODELS[QWEN4B]
    config = manifest["settings"]
    if (config["model"] != name or config["revision"] != revision
            or tuple(vectors.shape) != (len(rows), dimensions)
            or remote["model"] != name or remote["revision"] != revision
            or remote["shape"] != list(vectors.shape) or remote["vectors_sha256"] != manifest["sha256"]
            or remote["eligible_sha256"] != config["eligible_sha256"]
            or remote["invalid_or_zero_vectors"] != 0):
        raise ValueError("The local cache differs from the verified Homelab 4B run")
    return vectors, manifest, remote


def verify_previous_tables(output, tables):
    counts = {}
    for name in tables:
        original = read_csv(ARCHIVE / f"{name}.csv")
        preserved = [row for row in read_csv(output / f"{name}.csv") if row["representation"] != QWEN4B]
        if preserved != original:
            raise ValueError(f"Previous statistical rows changed in {name}")
        counts[name] = len(preserved)
    return counts


def main():
    from .extension_plots import plot_extension

    if OUTPUT.exists():
        raise FileExistsError(f"Integrated extension already exists at {OUTPUT}")
    started_utc = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    previous_hashes = archive_hashes()
    formal_hashes = verified_formal()
    previous = read_csv(ARCHIVE / "scores.csv")
    previous_run = read_json(ARCHIVE / "run.json")
    original_scores = read_csv(FORMAL / "scores.csv")
    ledgers = read_jsonl(ARCHIVE / "samples.jsonl")
    rows = read_jsonl(CACHE / "eligible.jsonl")
    sizes = verify_ledgers(ledgers, rows)
    verify_scores(previous, ledgers, original_scores)
    if len(ledgers) != 780 or len(previous) != 9360:
        raise ValueError("Unexpected archived extension counts")
    matrix, manifest, remote = load_4b(rows)
    indices = {row["id"]: i for i, row in enumerate(rows)}
    loaded = perf_counter()

    scores, timings = [], []
    for item in ledgers:
        subset_scores, timing = score_subset(item, QWEN4B, indices, matrix)
        scores.extend(subset_scores)
        timings.append(timing)
    evaluated = perf_counter()

    with TemporaryDirectory(prefix=".extension-4b-", dir=OUTPUT.parent) as directory:
        staging = Path(directory)
        copyfile(ARCHIVE / "samples.jsonl", staging / "samples.jsonl")
        if digest(staging / "samples.jsonl") != previous_hashes["samples.jsonl"]:
            raise ValueError("The copied sample ledger changed")
        copyfile(ARCHIVE / "scores.csv", staging / "scores.csv")
        with (staging / "scores.csv").open("a", newline="", encoding="utf-8") as handle:
            DictWriter(handle, fieldnames=SCORE_FIELDS).writerows(scores)
        with (staging / "scores.csv").open("rb") as handle:
            prefix = handle.read((ARCHIVE / "scores.csv").stat().st_size)
        if prefix != (ARCHIVE / "scores.csv").read_bytes():
            raise ValueError("The archived score prefix is not byte-identical")
        combined = read_csv(staging / "scores.csv")
        count, formal_reused = verify_scores(combined, ledgers, original_scores, METHODS)
        new_counts = Counter((int(row["sample_size"]), row["metric"]) for row in scores)
        if count != 11700 or len(scores) != 2340 or len(timings) != 780 or (
            set(new_counts.values()) != {390} or len(new_counts) != 6
        ):
            raise ValueError("Unexpected score coverage for the 4B integration")

        summarize([{**row, "sample_size": int(row["sample_size"]), "level": int(row["level"]),
                    "repeat": int(row["repeat"]), "score": float(row["score"])}
                   for row in combined], staging)
        tables = validate_tables(staging, METHODS)
        preserved = verify_previous_tables(staging, tables)
        summarized = perf_counter()

        plot_extension(staging, "Qwen3 0.6B", additional_methods=((QWEN4B, "Qwen3 4B"),))
        figures = list((staging / "figures").rglob("*.pdf"))
        if len(figures) != 13 or not all(p.with_suffix(".png").is_file() for p in figures):
            raise ValueError("Incomplete comparison figures")
        if archive_hashes() != previous_hashes or verified_formal() != formal_hashes:
            raise ValueError("A source archive changed during evaluation")
        plotted = perf_counter()

        write_json(staging / "verification.json", {
            "subsets": len(ledgers), "subsets_by_size": sizes, "sample_ledger_byte_identical": True,
            "representation_subset_pairs": count // 3, "scores": count,
            "previous_extension_rows_byte_identical": len(previous), "original_formal_rows_reused": formal_reused,
            "qwen4b_new_scores": len(scores), "qwen4b_new_scores_per_size": {size: 1170 for size in sizes},
            "qwen4b_gram_matrices_checked": len(timings), "nonfinite_scores": 0,
            "table_rows": tables, "archived_table_rows_preserved": preserved,
            "archive_file_hashes_verified": len(previous_hashes), "formal_file_hashes_verified": len(formal_hashes),
            "figure_count": len(figures),
        })
        write_json(staging / "run.json", {
            "stage": "extension-4b-integration", "started_utc": started_utc,
            "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "software": software(), "uv_lock_sha256": digest(Path("uv.lock")),
            "previous_extension": str(ARCHIVE), "previous_extension_sha256": previous_hashes,
            "formal_sha256": formal_hashes, "dataset": previous_run["dataset"],
            "preprocessing": previous_run["preprocessing"], "settings": previous_run["settings"],
            "representations": {**previous_run["representations"], QWEN4B: manifest},
            "homelab_verification": remote, "seconds": {
                "load_and_validate": loaded - started, "evaluate_qwen4b": evaluated - loaded,
                "save_summarize_verify": summarized - evaluated, "plots_and_recheck": plotted - summarized,
                "total": plotted - started,
            },
            "peak_rss_bytes": peak_rss(), "per_representation_and_subset": timings,
        })
        checksum_outputs(staging)
        staging.rename(OUTPUT)
    print(f"{count} scores across {len(ledgers)} subsets, {len(scores)} new Qwen3-4B scores in {OUTPUT}")


if __name__ == "__main__":
    main()
