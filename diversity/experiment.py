"""Evaluate controlled subsets and save sample, score and provenance ledgers."""

from collections import Counter
from csv import DictWriter
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .analysis import summarize
from .data import PROCESSED, read_json, write_json, write_jsonl
from .metrics import diversity_scores
from .settings import (
    A, B, C_BASE, C_COPIES_PER_INTENT, EIGENVALUE_ATOL, FORMAL_SEED_START, GRAM_ATOL,
    MIN_PER_INTENT, PAIR_ATOL, PAIR_RTOL, SUBSET_SIZE,
)
from .vectors import digest, load_cache, software


def run(output, stage, repeats, make_subsets, plot_results=None):
    utc_start = datetime.now(timezone.utc).isoformat()
    source = {
        "git_commit": check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "worktree_dirty": bool(check_output(["git", "status", "--porcelain"], text=True).strip()),
        "uv_lock_sha256": digest(Path("uv.lock")),
    }
    started = perf_counter()
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new --output path")
    rows, index, matrices, vectors = load_cache()
    eda = read_json(PROCESSED / "eda.json")
    loaded = perf_counter()
    ledgers, scores, timings = [], [], []
    for metadata, samples in make_subsets(rows):
        ledgers.append({
            **metadata, "n": len(samples), "unique_texts": len({row["text"] for row in samples}),
            "samples": [{key: row[key] for key in ("id", "intent", "domain")} for row in samples],
        })
        # Reuse the ledger order, including copied IDs, for both representations.
        positions = [index[row["id"]] for row in samples]
        score_key = {key: metadata[key] for key in
                     ("subset_id", "experiment", "level", "repeat", "baseline_id")}
        for representation, matrix in matrices.items():
            before = perf_counter()
            values = diversity_scores(matrix[positions])
            timings.append({"subset_id": metadata["subset_id"], "representation": representation,
                            "seconds": perf_counter() - before})
            scores.extend({**score_key, "representation": representation, "metric": metric, "score": value}
                          for metric, value in values.items())
    evaluated = perf_counter()

    conditions = Counter((item["experiment"], item["level"]) for item in ledgers)
    expected_conditions = len(A) + len(B) + len(C_COPIES_PER_INTENT)
    if (len(conditions) != expected_conditions or set(conditions.values()) != {repeats}
            or len(scores) != expected_conditions * repeats * len(matrices) * 3):
        raise ValueError(f"{stage} did not evaluate all conditions and methods")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{stage}-", dir=output.parent) as directory:
        staging = Path(directory)
        write_jsonl(staging / "samples.jsonl", ledgers)
        with (staging / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = DictWriter(handle, fieldnames=list(scores[0]))
            writer.writeheader()
            writer.writerows(scores)
        summarize(scores, staging)
        summarized = perf_counter()
        if plot_results is not None:
            plot_results(staging)
        plotted = perf_counter()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(staging / "run.json", {
            "stage": stage,
            "started_utc": utc_start,
            "source": source,
            "hardware": {"logical_cpus": os.cpu_count()},
            "dataset": eda["dataset"],
            "preprocessing": eda["preprocessing"],
            "software": software(),
            "vectors": vectors,
            "settings": {
                "seed_start": min(item["seed"] for item in ledgers), "seed_end": max(item["seed"] for item in ledgers),
                "reserved_formal_seed_start": FORMAL_SEED_START, "repeats": repeats,
                "subset_size": SUBSET_SIZE, "minimum_rows_per_intent": MIN_PER_INTENT,
                "A": A, "B": B, "C": {"base": C_BASE, "copies_per_intent": C_COPIES_PER_INTENT},
                "gram_atol": GRAM_ATOL, "eigenvalue_atol": EIGENVALUE_ATOL,
                "pair_atol": PAIR_ATOL, "pair_rtol": PAIR_RTOL,
            },
            "subsets": len(ledgers), "scores": len(scores),
            "seconds": {"load_cache": loaded - started, "evaluate": evaluated - loaded,
                        "write_and_summarize": summarized - evaluated,
                        "plot": plotted - summarized,
                        "total": perf_counter() - started},
            "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "per_representation_and_subset": timings,
        })
        staging.rename(output)
    print(f"{stage.capitalize()}: {len(ledgers)} subsets, {len(scores)} scores in {output}")
