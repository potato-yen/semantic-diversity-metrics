"""Verify the downloaded L4 files and publish only timing and provenance."""

import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from ..data import read_json, write_json
from .encode import BLOCK_ROWS, MODELS, block_name, load_corpus, require_clean_checkout, write_checksums
from .full import load_reference, ordered_ids, verify_model


def main():
    commit = require_clean_checkout()
    root = Path("data/followup/clinc150-fp32")
    out = Path("outputs/followup/full")
    ids = ordered_ids(load_corpus())
    reference = load_reference()
    runs, rows = {}, []
    for key, config in MODELS.items():
        directory = root / key
        record = runs[key] = read_json(directory / "run.json")
        if (any(record[name] != reference[name] for name in ("environment", "input_sha256"))
                or any(record["settings"][name] != value for name, value in config.items())
                or len(record["blocks"]) != 703
                or record["source_commit"] != runs["minilm"]["source_commit"]):
            raise ValueError(f"Unexpected encoding record for {key}")
        for session in record["sessions"]:
            measured = session["measured_dtypes"]
            if any(set(counts) - {"torch.float32"} for counts in measured.values()):
                raise ValueError(f"Non-FP32 measurements for {key}")
        values = verify_model(directory, ids, config["dimension"])
        for start in range(0, len(ids), BLOCK_ROWS):
            block = BytesIO()
            np.save(block, values[start:start + BLOCK_ROWS], allow_pickle=False)
            if sha256(block.getvalue()).hexdigest() != record["blocks"][block_name(start)]["sha256"]:
                raise ValueError(f"Invalid {key} block at {start}")
        seconds = record["inference_seconds"]
        peak = max(s["gpu_peak_allocated_bytes"] for s in record["sessions"])
        rows.append([key, *values.shape, f"{seconds:.3f}", f"{len(ids)/seconds:.2f}",
                     f"{peak/2**30:.3f}", record["vectors_sha256"]])
    out.mkdir()
    write_json(out / "run.json", {"git_commit": commit, "seed": None,
                                  "command": "python -m diversity.followup.full_summary",
                                  "encoding_commit": runs["minilm"]["source_commit"], "runs": runs})
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["model", "rows", "dimension", "inference_seconds", "rows_per_second",
                         "peak_GiB", "vectors_sha256"])
        writer.writerows(rows)
    write_checksums(out)


if __name__ == "__main__":
    main()
