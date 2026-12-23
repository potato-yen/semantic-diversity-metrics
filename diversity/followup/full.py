"""Encode the full clean CLINC150 corpus once per model on an NVIDIA L4 (resumable)."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import platform
import shlex
import sys
from time import perf_counter

import numpy as np

from ..data import read_json
from ..extension_models import atomic_json, check_block, peak_rss
from ..settings import PAIR_ATOL
from ..vectors import digest
from .encode import (BATCH_ROWS, BLOCK_ROWS, MODELS, block_is_valid, block_name,
                     check_full_precision, encode_blocks, environment, git, input_sha256,
                     load_corpus, load_encoder, model_settings, require_clean_checkout)

CORPUS_ROWS = 22491
REFERENCE = Path("outputs/followup/P2-L4/report.json")
PROGRESS_BLOCKS = 100


def ordered_ids(rows):
    """Return every ID in ascending (words, characters, ID) order."""
    rows = list(rows)
    if not rows:
        raise ValueError("Need at least one row")
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("id", "text")):
            raise ValueError("Every row needs a non-blank string id and text")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Row IDs must be unique")
    ranked = sorted(rows, key=lambda row: (len(row["text"].split()), len(row["text"]), row["id"]))
    return [row["id"] for row in ranked]


def verify_model(directory, ids, dimension):
    """Check the saved IDs and vectors against run.json and return the vectors."""
    directory, ids = Path(directory), list(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a non-empty list of unique IDs")
    try:
        record = read_json(directory / "run.json")
        if not isinstance(record, dict):
            raise ValueError(f"Expected an object in {directory / 'run.json'}")
        for name, key in (("row_ids.json", "ids_sha256"), ("vectors.npy", "vectors_sha256")):
            if digest(directory / name) != record.get(key):
                raise ValueError(f"Checksum mismatch: {directory / name}")
        if read_json(directory / "row_ids.json") != ids:
            raise ValueError(f"Unexpected IDs or order in {directory / 'row_ids.json'}")
        values = np.load(directory / "vectors.npy", allow_pickle=False)
    except (OSError, EOFError) as error:
        raise ValueError(f"Cannot read the cache in {directory}: {error}") from error
    check_block(values, len(ids), dimension)
    if (not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values, axis=1), 1, rtol=0, atol=PAIR_ATOL)):
        raise ValueError("Vectors must be finite and unit length")
    return values


def check_complete(directory, record, ids):
    """Verify the vectors and that every block is intact and matches its slice."""
    dimension = record["settings"]["dimension"]
    values = verify_model(directory, ids, dimension)
    for start in range(0, len(ids), BLOCK_ROWS):
        expected = values[start:start + BLOCK_ROWS]
        if (not block_is_valid(directory, record, start, len(expected), dimension)
                or not np.array_equal(np.load(directory / block_name(start), allow_pickle=False),
                                      expected)):
            raise ValueError(f"vectors.npy does not match {block_name(start)}")


def load_reference():
    """Read the committed P2-L4 report after checking it against its checksum."""
    lines = (REFERENCE.parent / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if f"{digest(REFERENCE)}  {REFERENCE.name}" not in lines:
        raise ValueError(f"Checksum mismatch: {REFERENCE}")
    return read_json(REFERENCE)


def encode_full(key, output):
    import torch

    commit = require_clean_checkout()
    git("ls-files", "--error-unmatch", "diversity/followup/full.py")
    rows = load_corpus()  # Checks the corpus checksum.
    if len(rows) != CORPUS_ROWS:
        raise ValueError(f"Expected {CORPUS_ROWS} rows, got {len(rows)}")
    ids = ordered_ids(rows)
    by_id = {row["id"]: row["text"] for row in rows}
    texts = [by_id[row_id] for row_id in ids]
    ids_bytes = (json.dumps(ids, ensure_ascii=False, indent=0) + "\n").encode()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_full_precision(torch)
    settings = {**model_settings(key, 1), "order": "ascending words, characters, ID"}
    del settings["run"]
    identity = {"settings": settings, "environment": environment(torch), "source_commit": commit,
                "rows": len(ids), "ids_sha256": sha256(ids_bytes).hexdigest(),
                "input_sha256": input_sha256(), "reference_sha256": digest(REFERENCE)}
    reference = load_reference()
    for name in ("environment", "input_sha256"):
        if identity[name] != reference[name]:
            raise ValueError(f"The {name} differs from {REFERENCE}:\n"
                             f"  measured {identity[name]}\n  expected {reference[name]}")

    directory = output / key
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    record = read_json(path) if path.exists() else {
        **identity, "seed": None, "sessions": [], "blocks": {}}
    changed = [name for name, value in identity.items() if record.get(name) != value]
    if changed:
        raise ValueError(f"{directory} was started with different {', '.join(changed)}. "
                         "Use a new output folder.")
    ids_path = directory / "row_ids.json"
    if not ids_path.exists():
        pending = directory / "row_ids.tmp"
        pending.write_bytes(ids_bytes)
        pending.replace(ids_path)
    elif digest(ids_path) != identity["ids_sha256"]:
        raise ValueError(f"Checksum mismatch: {ids_path}")
    print(f"{key}: {directory}", flush=True)
    if "vectors_sha256" in record:
        check_complete(directory, record, ids)
        print("  complete and verified, skipped", flush=True)
        return

    total = len(range(0, len(ids), BLOCK_ROWS))
    session = {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
               "platform": platform.platform(), "blocks_encoded": 0,
               "command": shlex.join(["python", "-m", "diversity.followup.full", *sys.argv[1:]])}
    record["sessions"].append(session)
    started = perf_counter()
    embed, session["measured_dtypes"] = load_encoder(torch, settings, texts[:BATCH_ROWS])
    session["load_and_probe_seconds"] = perf_counter() - started
    print(f"  loaded in {session['load_and_probe_seconds']:.1f} s, "
          f"measured dtypes {session['measured_dtypes']}", flush=True)
    console = sys.stdout

    def save():
        session.update(elapsed_seconds=perf_counter() - started,
                       gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       peak_rss_bytes=peak_rss())
        atomic_json(path, record)

    def save_block():
        session["blocks_encoded"] += 1
        save()
        if len(record["blocks"]) % PROGRESS_BLOCKS == 0:
            print(f"  {len(record['blocks'])}/{total} blocks, "
                  f"{session['elapsed_seconds']:.0f} s", file=console, flush=True)

    save()
    # encode_blocks prints one line per block, so report progress from save_block instead.
    with redirect_stdout(StringIO()):
        encode_blocks(texts, directory, record, embed, save_block)
    # Every block that was not encoded now passed its checksum and value checks.
    session["blocks_verified_and_reused"] = total - session["blocks_encoded"]
    values = np.concatenate([np.load(directory / block_name(start), allow_pickle=False)
                             for start in range(0, len(ids), BLOCK_ROWS)])
    pending = directory / "pending.npy"
    np.save(pending, values, allow_pickle=False)
    pending.replace(directory / "vectors.npy")
    record["vectors_sha256"] = digest(directory / "vectors.npy")
    record["inference_seconds"] = sum(block["inference_seconds"]
                                      for block in record["blocks"].values())
    save()
    check_complete(directory, record, ids)
    print(f"  complete and verified: {values.shape}, inference {record['inference_seconds']:.1f} s, "
          f"{session['blocks_verified_and_reused']} blocks reused, "
          f"GPU peak {session['gpu_peak_allocated_bytes'] / 2**30:.2f} GiB, "
          f"sha256 {record['vectors_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    encode_full(arguments.model, arguments.output)


if __name__ == "__main__":
    main()
