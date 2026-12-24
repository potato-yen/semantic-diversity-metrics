"""Encode the 20,917 eligible WOS abstracts once per model on an NVIDIA L4 (resumable).

run      encodes one model on the GPU. Every text must fit the model without truncation.
summary  checks the downloaded caches in data/followup/wos-fp32 and publishes only their
         provenance, timing, and hashes. No vector or text is published.
"""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import platform
import re
import shlex
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..data import read_json, write_json
from ..extension_models import MODEL_CACHE, atomic_json, peak_rss
from ..vectors import TFIDF, digest
from . import course, wos
from .encode import (BATCH_ROWS, BLOCK_ROWS, MODELS, block_name, check_full_precision,
                     encode_blocks, environment, git, load_encoder, model_settings,
                     require_clean_checkout, write_checksums)
from .full import PROGRESS_BLOCKS, REFERENCE, check_complete, load_reference, ordered_ids, verify_model
from .step2 import (ROOT, SAMPLES, SAMPLES_FILES, eligible_rows, file_hashes, read_e8_rows,
                    require_committed, row_id)

MODULE = "diversity/followup/wos_encode.py"
CACHE = Path("data/followup/wos-fp32")
ENCODING = ROOT / "encoding"
ENCODING_FILES = {"run.json", "summary.csv"}
CORPUS_ROWS = 20_917
# SHA-256 of one {"id", "text"} JSON line per eligible row, in file order.
CORPUS_SHA256 = "9e66969e4bedd0b50c3f8a825f71ffd23dc2b96d7b62df396a3ceb171fa98cb4"
# Keys that encode_corpus adds to run.json next to the caller's identity.
RECORD_KEYS = {"rows", "ids_sha256", "texts_sha256", "sessions", "blocks",
               "vectors_sha256", "inference_seconds"}


def load_wos_corpus():
    """Return the eligible normalized abstracts as {id, text} rows in file order."""
    wos.fetch()
    texts, _, _ = wos.load_source()
    rows = [{"id": row_id(row["row"]), "text": texts[row["row"]]}
            for row in eligible_rows(read_e8_rows())]
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    found = sha256(content.encode()).hexdigest()
    if len(rows) != CORPUS_ROWS or found != CORPUS_SHA256:
        raise ValueError(f"The WOS corpus has {len(rows)} rows and hash {found}")
    check_tfidf_tokens(rows)
    return rows


def check_tfidf_tokens(rows):
    """Every text needs at least one TF-IDF token, or its vector would be zero."""
    token = re.compile(TFIDF["token_pattern"])
    empty = [row["id"] for row in rows if not token.search(row["text"].lower())]
    if empty:
        raise ValueError(f"No TF-IDF token in {empty}")


def corpus_inputs():
    return {wos.ARCHIVE.as_posix(): wos.CHECKSUMS[wos.ARCHIVE],
            **file_hashes(wos.OUTPUT, ("rows.csv",)), "wos_corpus_jsonl": CORPUS_SHA256,
            "uv.lock": digest(Path("uv.lock"))}


def json_bytes(values):
    return (json.dumps(values, ensure_ascii=False, indent=0) + "\n").encode()


def check_lengths(tokenizer, texts, max_length):
    """Return the longest untruncated length, which must fit the model."""
    longest = max(len(ids) for start in range(0, len(texts), wos.TOKENIZER_BATCH)
                  for ids in tokenizer(texts[start:start + wos.TOKENIZER_BATCH],
                                       truncation=False, padding=False)["input_ids"])
    if longest > max_length:
        raise ValueError(f"A text has {longest} tokens, over the limit of {max_length}")
    return longest


def encode_corpus(ids, texts, directory, identity, embed, session=None, measure=dict):
    """Encode texts in the given order, 8 per batch and 32 per block, and return unit vectors.

    run.json holds identity, the hashes of ids and texts, and every block hash. A later call
    must match all of them. It then reuses the recorded blocks and encodes the rest. session
    adds details of this call to run.json, and measure() refreshes them at every save.
    """
    ids, texts, directory = list(ids), list(texts), Path(directory)
    if (not ids or len(ids) != len(texts) or len(set(ids)) != len(ids)
            or any(not isinstance(value, str) or not value.strip() for value in (*ids, *texts))):
        raise ValueError("Expected matching non-blank texts and unique string IDs")
    settings = identity.get("settings") if isinstance(identity, dict) else None
    dimension = settings.get("dimension") if isinstance(settings, dict) else None
    if type(dimension) is not int or dimension < 1 or RECORD_KEYS & identity.keys():
        raise ValueError(f"identity needs settings.dimension and none of {sorted(RECORD_KEYS)}")
    fixed = {**json.loads(json.dumps(identity)), "rows": len(ids),
             "ids_sha256": sha256(json_bytes(ids)).hexdigest(),
             "texts_sha256": sha256(json_bytes(texts)).hexdigest()}

    directory.mkdir(parents=True, exist_ok=True)
    path, ids_path = directory / "run.json", directory / "row_ids.json"
    record = read_json(path) if path.exists() else {**fixed, "sessions": [], "blocks": {}}
    found = {key: value for key, value in record.items() if key in fixed or key not in RECORD_KEYS}
    if found != fixed:
        changed = sorted(key for key in {*found, *fixed} if found.get(key) != fixed.get(key))
        raise ValueError(f"{directory} was started with different {', '.join(changed)}. "
                         "Use a new output folder.")
    if not ids_path.exists():
        pending = directory / "row_ids.tmp"
        pending.write_bytes(json_bytes(ids))
        pending.replace(ids_path)
    if "vectors_sha256" in record:
        check_complete(directory, record, ids)
        return verify_model(directory, ids, dimension)

    total, console, started = len(range(0, len(ids), BLOCK_ROWS)), sys.stdout, perf_counter()
    session = {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
               "platform": platform.platform(), "blocks_encoded": 0, **(session or {})}
    record["sessions"].append(session)

    def save():
        session.update(elapsed_seconds=perf_counter() - started, peak_rss_bytes=peak_rss(), **measure())
        atomic_json(path, record)

    def save_block():
        session["blocks_encoded"] += 1
        save()
        if len(record["blocks"]) % PROGRESS_BLOCKS == 0:
            print(f"  {len(record['blocks'])}/{total} blocks, {session['elapsed_seconds']:.0f} s",
                  file=console, flush=True)

    save()
    # encode_blocks prints one line per block, so report progress from save_block instead.
    with redirect_stdout(StringIO()):
        encode_blocks(texts, directory, record, embed, save_block)
    session["blocks_verified_and_reused"] = total - session["blocks_encoded"]
    values = np.concatenate([np.load(directory / block_name(start), allow_pickle=False)
                             for start in range(0, len(ids), BLOCK_ROWS)])
    pending = directory / "pending.npy"
    np.save(pending, values, allow_pickle=False)
    pending.replace(directory / "vectors.npy")
    record["vectors_sha256"] = digest(directory / "vectors.npy")
    record["inference_seconds"] = sum(block["inference_seconds"] for block in record["blocks"].values())
    save()
    check_complete(directory, record, ids)
    return verify_model(directory, ids, dimension)


def ordered_corpus():
    """Return (ids, texts) in ascending (words, characters, ID) order."""
    rows = load_wos_corpus()
    texts = {row["id"]: row["text"] for row in rows}
    ids = ordered_ids(rows)
    return ids, [texts[row_id] for row_id in ids]


def wos_settings(key):
    settings = {**model_settings(key, 1), "order": "ascending words, characters, ID"}
    del settings["run"]
    return settings


def run(key, output):
    import torch
    from transformers import AutoTokenizer

    commit = require_clean_checkout()
    git("ls-files", "--error-unmatch", MODULE)
    samples_commit = require_committed(SAMPLES, SAMPLES_FILES)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_full_precision(torch)
    measured, reference = environment(torch), load_reference()  # Accepts an NVIDIA L4 only.
    if (measured != reference["environment"]
            or digest(Path("uv.lock")) != reference["input_sha256"]["uv.lock"]):
        raise ValueError(f"The environment differs from {REFERENCE}:\n"
                         f"  measured {measured}\n  expected {reference['environment']}")
    ids, texts = ordered_corpus()
    settings = wos_settings(key)
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"],
                                              padding_side=settings["padding_side"],
                                              cache_dir=MODEL_CACHE)
    identity = {"settings": settings, "environment": measured, "source_commit": commit,
                "samples_commit": samples_commit, "input_sha256": corpus_inputs(),
                "reference_sha256": digest(REFERENCE), "seed": None,
                "max_tokens": check_lengths(tokenizer, texts, settings["max_length"])}

    directory, embed, session = output / key, None, {}
    path = directory / "run.json"
    print(f"{key}: {directory}, longest text {identity['max_tokens']} tokens", flush=True)
    if not path.exists() or "vectors_sha256" not in read_json(path):  # Else only verify the cache.
        before = perf_counter()
        embed, dtypes = load_encoder(torch, settings, texts[:BATCH_ROWS])
        session = {"measured_dtypes": dtypes, "load_and_probe_seconds": perf_counter() - before,
                   "command": shlex.join(["python", "-m", "diversity.followup.wos_encode", *sys.argv[1:]])}
        print(f"  loaded in {session['load_and_probe_seconds']:.1f} s, dtypes {dtypes}", flush=True)

    values = encode_corpus(ids, texts, directory, identity, embed, session, lambda: {
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    record = read_json(path)
    print(f"  complete and verified: {values.shape}, inference {record['inference_seconds']:.1f} s, "
          f"sha256 {record['vectors_sha256']}", flush=True)


def check_record(key, record, ids, texts, values, reference, samples_commit):
    """Check one downloaded run.json against the fixed settings, inputs, and vector blocks."""
    starts = range(0, len(ids), BLOCK_ROWS)
    expected = {"settings": wos_settings(key), "environment": reference["environment"],
                "input_sha256": corpus_inputs(), "reference_sha256": digest(REFERENCE),
                "samples_commit": samples_commit, "rows": len(ids),
                "ids_sha256": sha256(json_bytes(ids)).hexdigest(),
                "texts_sha256": sha256(json_bytes(texts)).hexdigest()}
    changed = [name for name, value in expected.items() if record.get(name) != value]
    if changed or record["max_tokens"] > MODELS[key]["max_length"]:
        raise ValueError(f"Unexpected {key} encoding record: {changed}")
    if any(set(counts) != {"torch.float32"} for session in record["sessions"]
           for name, counts in session["measured_dtypes"].items() if counts or name != "buffers"):
        raise ValueError(f"Non-FP32 measurements for {key}")
    if set(record["blocks"]) != {block_name(start) for start in starts}:
        raise ValueError(f"Missing or unexpected {key} blocks")
    for start in starts:
        block = BytesIO()
        np.save(block, values[start:start + BLOCK_ROWS], allow_pickle=False)
        if sha256(block.getvalue()).hexdigest() != record["blocks"][block_name(start)]["sha256"]:
            raise ValueError(f"Invalid {key} block at {start}")


def summary():
    started = course.start_run("wos_encode")
    samples_commit = require_committed(SAMPLES, SAMPLES_FILES)
    if ENCODING.exists():
        raise FileExistsError(f"{ENCODING} already exists and will not be overwritten")
    (ids, texts), reference = ordered_corpus(), load_reference()
    runs, rows = {}, []
    for key, config in MODELS.items():
        values = verify_model(CACHE / key, ids, config["dimension"])
        record = runs[key] = read_json(CACHE / key / "run.json")
        check_record(key, record, ids, texts, values, reference, samples_commit)
        seconds = record["inference_seconds"]
        peak = max(session["gpu_peak_allocated_bytes"] for session in record["sessions"])
        rows.append({"model": key, "rows": len(values), "dimension": values.shape[1],
                     "max_tokens": record["max_tokens"], "inference_seconds": round(seconds, 3),
                     "rows_per_second": round(len(ids) / seconds, 2),
                     "peak_GiB": round(peak / 2**30, 3), "vectors_sha256": record["vectors_sha256"]})
    commits = {record["source_commit"] for record in runs.values()}
    if len(commits) != 1:
        raise ValueError(f"The models were encoded from different commits: {sorted(commits)}")
    with TemporaryDirectory(prefix=".encoding-", dir=ROOT) as directory:
        staging = Path(directory) / ENCODING.name
        staging.mkdir()
        course.write_csv(staging / "summary.csv", rows)
        write_json(staging / "run.json", {
            "stage": "Step 2 WOS encoding records of the four models", **started,
            "seed_note": "No random numbers are used.", "encoding_commit": commits.pop(), "runs": runs})
        write_checksums(staging)
        staging.rename(ENCODING)
    print(f"Saved the encoding records to {ENCODING}. Commit them before predicting.")


def load_cache(key, ids):
    """Load one WOS cache after matching it to the committed encoding record."""
    official = read_json(ENCODING / "run.json")["runs"][key]
    if read_json(CACHE / key / "run.json") != official:
        raise ValueError(f"{CACHE / key / 'run.json'} differs from {ENCODING / 'run.json'}")
    return verify_model(CACHE / key, ids, MODELS[key]["dimension"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("run", help="encode one model (resumable, NVIDIA L4 only)")
    encode.add_argument("--model", choices=MODELS, required=True)
    encode.add_argument("--output", type=Path, required=True)
    commands.add_parser("summary", help="verify the downloaded caches and publish their records")
    arguments = parser.parse_args()
    if arguments.command == "run":
        run(arguments.model, arguments.output)
    else:
        summary()


if __name__ == "__main__":
    main()
