"""Encode the fixed 100-sentence P2 list twice on an NVIDIA L4 and compare the runs."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from ..data import CHECKSUMS, RAW, clean, fetch, load_source, read_json, write_json
from ..extension_models import MODEL_CACHE, atomic_json, check_block, peak_rss
from ..settings import PAIR_ATOL, PAIR_RTOL
from ..vectors import digest, software

SAMPLE = 100
BATCH_ROWS = 8
BLOCK_ROWS = 32
RUNS = (1, 2)
GPU = "NVIDIA L4"
IDS_DIR = Path("outputs/followup/P2")
# Published as eligible_sha256 in outputs/extension-4b/homelab/verification.json.
CORPUS_SHA256 = "5e5ddc10a7c706256a257ba068f8cf62038f04e01b620f8a454f57fd405a0f37"
MODELS = {
    "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2",
               "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
               "dimension": 384, "pooling": "mean", "padding_side": "right", "max_length": 256},
    "bge": {"model": "BAAI/bge-base-en-v1.5",
            "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
            "dimension": 768, "pooling": "cls", "padding_side": "right", "max_length": 512},
    "qwen06b": {"model": "Qwen/Qwen3-Embedding-0.6B",
                "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
                "dimension": 1024, "pooling": "last", "padding_side": "left", "max_length": 32768},
    "qwen4b": {"model": "Qwen/Qwen3-Embedding-4B",
               "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
               "dimension": 2560, "pooling": "last", "padding_side": "left", "max_length": 32768},
}


def select_ids(rows):
    """Return 100 IDs evenly spaced over the (words, characters, ID) ordering."""
    rows = list(rows)
    if len(rows) < SAMPLE:
        raise ValueError(f"Need at least {SAMPLE} rows, got {len(rows)}")
    for row in rows:
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("id", "text")):
            raise ValueError("Every row needs a non-blank string id and text")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Row IDs must be unique")
    ranked = sorted(rows, key=lambda row: (len(row["text"].split()), len(row["text"]), row["id"]))
    return [ranked[i * (len(ranked) - 1) // (SAMPLE - 1)]["id"] for i in range(SAMPLE)]


def pool(hidden, mask, kind):
    """Pool FP32 hidden states of shape (rows, tokens, dimensions) into one FP32 row each."""
    import torch

    if kind not in ("mean", "cls", "last"):
        raise ValueError(f"Unknown pooling: {kind}")
    if not isinstance(hidden, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise ValueError("Hidden states and mask must be torch tensors")
    if hidden.dtype != torch.float32:
        raise ValueError(f"Hidden states must be float32, got {hidden.dtype}")
    if hidden.ndim != 3 or 0 in hidden.shape or mask.shape != hidden.shape[:2]:
        raise ValueError(f"Incompatible shapes: {tuple(hidden.shape)} and {tuple(mask.shape)}")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Mask values must be 0 or 1")
    mask = mask.to(hidden.device).bool()
    if not mask.any(dim=1).all():
        raise ValueError("Every row needs at least one attended token")
    if kind == "mean":
        # Zero the padding first so that it cannot affect the sum.
        pooled = (hidden.masked_fill(~mask[..., None], 0).sum(dim=1)
                  / mask.sum(dim=1, keepdim=True).to(torch.float32))
    elif kind == "cls":
        if not mask[:, 0].all():
            raise ValueError("CLS pooling needs an attended first token (right padding)")
        pooled = hidden[:, 0]
    else:
        positions = torch.arange(mask.shape[1], device=mask.device)
        last = torch.where(mask, positions, -1).amax(dim=1)
        pooled = hidden[torch.arange(len(hidden), device=hidden.device), last]
    if pooled.dtype != torch.float32 or not torch.isfinite(pooled).all():
        raise ValueError("Pooled output must be finite float32")
    return pooled


def normalize(values):
    """Convert a two-dimensional FP32 array to Float64, then scale each row to unit length."""
    if not isinstance(values, np.ndarray) or values.dtype != np.float32:
        raise ValueError("Expected a NumPy float32 array")
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(f"Expected a non-empty two-dimensional array, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("Vectors contain non-finite values")
    values = values.astype(np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("Vectors contain zero rows")
    return values / norms


def check_gpu(name):
    if name != GPU:
        raise ValueError(f"Expected {GPU}, got {name!r}")


def load_corpus():
    """Rebuild the clean corpus in memory from the pinned, checksummed CLINC150 files."""
    fetch()
    rows = clean(load_source()[0])[0]
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    if sha256(content.encode()).hexdigest() != CORPUS_SHA256:
        raise ValueError("The rebuilt clean corpus differs from the published one")
    return rows


def input_sha256():
    return {**{str(RAW / name): digest(RAW / name) for name in CHECKSUMS},
            "clean_corpus_jsonl": CORPUS_SHA256, "uv.lock": digest(Path("uv.lock"))}


def write_checksums(directory):
    paths = sorted(path for path in directory.rglob("*")
                   if path.is_file() and path.name not in ("SHA256SUMS", ".DS_Store"))
    (directory / "SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.relative_to(directory).as_posix()}\n" for path in paths),
        encoding="utf-8")


def load_fixed_ids(directory=IDS_DIR):
    """Read the committed list after checking it against its checksums."""
    listed = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        listed[name] = expected
    if set(listed) != {"ids.json", "run.json"}:
        raise ValueError(f"Unexpected entries in {directory / 'SHA256SUMS'}")
    for name, expected in listed.items():
        if digest(directory / name) != expected:
            raise ValueError(f"Checksum mismatch: {directory / name}")
    record = read_json(directory / "ids.json")
    ids = record["ids"]
    if len(ids) != SAMPLE or len(set(ids)) != SAMPLE:
        raise ValueError(f"Expected {SAMPLE} unique IDs")
    if record["corpus_sha256"] != CORPUS_SHA256 or record["source_sha256"] != CHECKSUMS:
        raise ValueError("The ID list was built from different source data")
    return record


def git(*arguments):
    return subprocess.check_output(["git", *arguments], text=True).strip()


def require_clean_checkout():
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked files have uncommitted changes")
    git("ls-files", "--error-unmatch", "diversity/followup/encode.py", "diversity/followup/p2.py")
    return git("rev-parse", "HEAD")


def model_settings(key, run):
    return {**MODELS[key], "run": run, "batch_rows": BATCH_ROWS, "block_rows": BLOCK_ROWS,
            "order": "fixed ID list order", "prefix": "", "inference_dtype": "float32",
            "tf32": False, "autocast": False, "attention": "sdpa",
            "normalization": "float64 L2 after float32 pooling"}


def environment(torch):
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is unavailable to torch {torch.__version__} "
                           f"(built for CUDA {torch.version.cuda}); check the driver version")
    check_gpu(torch.cuda.get_device_name(0))
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip()
    installed = software()
    packages = {**installed["packages"],
                **{name: version(name) for name in ("huggingface-hub", "tokenizers", "safetensors")}}
    return {"gpu": torch.cuda.get_device_name(0), "driver": driver, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "python": installed["python"],
            "packages": packages}


def check_full_precision(torch):
    if (torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
            or torch.is_autocast_enabled("cuda")):
        raise ValueError("TF32 and autocast must stay disabled")


def floating_dtypes(torch, value):
    if isinstance(value, torch.Tensor):
        return [str(value.dtype)] if value.is_floating_point() else []
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, (list, tuple)):
        return []
    return [dtype for item in value for dtype in floating_dtypes(torch, item)]


def load_encoder(torch, config, probe_texts):
    """Load one model and return (embed, measured dtypes).

    The probe batch warms the GPU up and records every module's floating output.
    Its vectors are discarded.
    """
    from transformers import AutoModel, AutoTokenizer

    options = {"revision": config["revision"], "cache_dir": MODEL_CACHE}
    tokenizer = AutoTokenizer.from_pretrained(config["model"], padding_side=config["padding_side"],
                                              **options)
    model = AutoModel.from_pretrained(config["model"], use_safetensors=True, dtype=torch.float32,
                                      attn_implementation="sdpa", **options).eval().to("cuda")
    arguments = {"use_cache": False} if config["pooling"] == "last" else {}

    def embed(texts):
        check_full_precision(torch)
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            tokens = tokenizer(texts, padding=True, truncation=True, max_length=config["max_length"],
                               return_tensors="pt").to("cuda")
            hidden = model(**tokens, **arguments).last_hidden_state
            return pool(hidden, tokens["attention_mask"], config["pooling"]).cpu().numpy()

    measured = {"parameters": Counter(str(value.dtype) for value in model.parameters()
                                      if value.is_floating_point()),
                "buffers": Counter(str(value.dtype) for value in model.buffers()
                                   if value.is_floating_point()),
                "module_outputs": Counter()}
    hooks = [module.register_forward_hook(
        lambda _module, _inputs, output: measured["module_outputs"].update(
            floating_dtypes(torch, output))) for module in model.modules()]
    probe = embed(probe_texts)
    for hook in hooks:
        hook.remove()
    measured["pooled"] = Counter({f"torch.{probe.dtype}": 1})
    if (not measured["parameters"] or not measured["module_outputs"]
            or any(set(counts) - {"torch.float32"} for counts in measured.values())):
        raise ValueError(f"Expected float32 throughout, measured {measured}")
    return embed, {name: dict(counts) for name, counts in measured.items()}


def block_name(start):
    return f"block-{start:03}.npy"


def block_is_valid(directory, record, start, rows, dimension):
    """Return False for a missing block and raise if a recorded block has changed."""
    entry = record["blocks"].get(block_name(start))
    path = directory / block_name(start)
    if entry is None or not path.exists():
        return False
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    check_block(np.load(path, allow_pickle=False), rows, dimension)
    return True


def encode_blocks(texts, directory, record, embed, save):
    """Encode the missing blocks in list order. A block is trusted only once it is recorded."""
    dimension = record["settings"]["dimension"]
    for start in range(0, len(texts), BLOCK_ROWS):
        block = texts[start:start + BLOCK_ROWS]
        if block_is_valid(directory, record, start, len(block), dimension):
            print(f"  {block_name(start)}: verified, skipped", flush=True)
            continue
        started = perf_counter()
        pooled = np.concatenate([embed(block[i:i + BATCH_ROWS])
                                 for i in range(0, len(block), BATCH_ROWS)])
        values = normalize(pooled)
        seconds = perf_counter() - started
        check_block(values, len(block), dimension)
        path = directory / block_name(start)
        pending = directory / "pending.npy"
        np.save(pending, values, allow_pickle=False)
        pending.replace(path)
        record["blocks"][path.name] = {
            "rows": len(block), "inference_seconds": seconds, "sha256": digest(path),
            "pooled_fp32_sha256": sha256(pooled.tobytes()).hexdigest()}
        save()
        print(f"  {path.name}: {start + len(block)}/{len(texts)} rows, {seconds:.3f} s", flush=True)


def check_run(directory, record):
    """Verify a completed run and return its vectors."""
    path = directory / "vectors.npy"
    if digest(path) != record["vectors_sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    values = np.load(path, allow_pickle=False)
    dimension = record["settings"]["dimension"]
    check_block(values, SAMPLE, dimension)
    for start in range(0, SAMPLE, BLOCK_ROWS):
        rows = min(BLOCK_ROWS, SAMPLE - start)
        if (not block_is_valid(directory, record, start, rows, dimension)
                or not np.array_equal(np.load(directory / block_name(start), allow_pickle=False),
                                      values[start:start + rows])):
            raise ValueError(f"{path} does not match {block_name(start)}")
    return values


def encode_model(key, run, output):
    import torch

    commit = require_clean_checkout()
    fixed = load_fixed_ids()
    # Look the committed IDs up. Nothing is sampled here.
    by_id = {row["id"]: row["text"] for row in load_corpus()}
    texts = [by_id[sample_id] for sample_id in fixed["ids"]]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    check_full_precision(torch)
    identity = {"settings": model_settings(key, run), "environment": environment(torch),
                "source_commit": commit, "ids_sha256": digest(IDS_DIR / "ids.json"),
                "input_sha256": input_sha256()}
    directory = output / key / f"run-{run}"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.json"
    record = read_json(path) if path.exists() else {**identity, "sessions": [], "blocks": {}}
    changed = [name for name, value in identity.items() if record[name] != value]
    if changed:
        raise ValueError(f"{directory} was started with different {', '.join(changed)}. "
                         "Use a new output folder.")
    print(f"{key} run {run}: {directory}", flush=True)
    if "vectors_sha256" in record:
        check_run(directory, record)
        print("  complete and verified, skipped", flush=True)
        return

    session = {"started_utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
               "platform": platform.platform()}
    record["sessions"].append(session)
    started = perf_counter()
    embed, session["measured_dtypes"] = load_encoder(torch, record["settings"], texts[:BATCH_ROWS])
    session["load_and_probe_seconds"] = perf_counter() - started
    print(f"  loaded in {session['load_and_probe_seconds']:.1f} s, "
          f"measured dtypes {session['measured_dtypes']}", flush=True)

    def save():
        session.update(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                       peak_rss_bytes=peak_rss())
        atomic_json(path, record)

    save()
    encode_blocks(texts, directory, record, embed, save)
    values = np.concatenate([np.load(directory / block_name(start), allow_pickle=False)
                             for start in range(0, SAMPLE, BLOCK_ROWS)])
    pending = directory / "pending.npy"
    np.save(pending, values, allow_pickle=False)
    pending.replace(directory / "vectors.npy")
    record["vectors_sha256"] = digest(directory / "vectors.npy")
    check_run(directory, record)
    save()
    print("  complete", flush=True)


def compare(first, second):
    """Describe how closely the second run reproduces the first."""
    difference = np.abs(second - first)
    return {"bitwise_equal": first.tobytes() == second.tobytes(),
            "bitwise_equal_rows": sum(a.tobytes() == b.tobytes()
                                      for a, b in zip(first, second, strict=True)),
            "within_tolerance": bool(np.allclose(second, first, atol=PAIR_ATOL, rtol=PAIR_RTOL)),
            "values_within_tolerance": float(
                np.isclose(second, first, atol=PAIR_ATOL, rtol=PAIR_RTOL).mean()),
            "max_absolute_difference": float(difference.max()),
            "min_same_sentence_cosine": float((first * second).sum(axis=1).min())}


def summarize_run(record, corpus_rows):
    seconds = sum(block["inference_seconds"] for block in record["blocks"].values())
    sessions = record["sessions"]
    return {"inference_seconds": seconds, "sentences_per_second": SAMPLE / seconds,
            "estimated_corpus_seconds": seconds * corpus_rows / SAMPLE,
            "load_and_probe_seconds": [session.get("load_and_probe_seconds") for session in sessions],
            **{name: max(session.get(name, 0) for session in sessions)
               for name in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes", "peak_rss_bytes")}}


def report(output):
    fixed = load_fixed_ids()
    models, reference = {}, None
    for key in MODELS:
        records = [read_json(output / key / f"run-{run}" / "run.json") for run in RUNS]
        for run, record in zip(RUNS, records, strict=True):
            if "vectors_sha256" not in record:
                raise ValueError(f"{key} run {run} is incomplete")
            if (record["settings"] != model_settings(key, run)
                    or record["ids_sha256"] != digest(IDS_DIR / "ids.json")):
                raise ValueError(f"{key} run {run} used different settings or IDs")
            check_gpu(record["environment"]["gpu"])
            shared = {name: record[name] for name in ("environment", "source_commit", "input_sha256")}
            reference = reference or shared
            if shared != reference:
                raise ValueError(f"{key} run {run} used a different environment, commit, or input")
        vectors = [check_run(output / key / f"run-{run}", record)
                   for run, record in zip(RUNS, records, strict=True)]
        pooled = [[record["blocks"][block_name(start)]["pooled_fp32_sha256"]
                   for start in range(0, SAMPLE, BLOCK_ROWS)] for record in records]
        models[key] = {"model": MODELS[key]["model"], "shape": list(vectors[0].shape),
                       "comparison": {"pooled_fp32_bitwise_equal": pooled[0] == pooled[1],
                                      **compare(*vectors)},
                       "runs": [summarize_run(record, fixed["corpus_rows"]) for record in records]}
    write_json(output / "report.json", {
        "stage": "P2 100-sentence encoding trial", **reference,
        "ids_sha256": digest(IDS_DIR / "ids.json"), "corpus_rows": fixed["corpus_rows"],
        "tolerance": {"absolute": PAIR_ATOL, "relative": PAIR_RTOL, "reference": "run 1"},
        "time_estimate": "linear in rows, inference only, excluding model download and load",
        "models": models})
    write_checksums(output)
    for key, result in models.items():
        comparison = result["comparison"]
        print(f"{key}: bitwise equal {comparison['bitwise_equal']}, "
              f"within tolerance {comparison['within_tolerance']}, "
              f"max difference {comparison['max_absolute_difference']:.3g}")
        for run, timing in zip(RUNS, result["runs"], strict=True):
            print(f"  run {run}: {timing['sentences_per_second']:.1f} sentences/s, "
                  f"peak {timing['gpu_peak_allocated_bytes'] / 2**30:.2f} GiB, "
                  f"{fixed['corpus_rows']} sentences in about "
                  f"{timing['estimated_corpus_seconds'] / 60:.1f} min")
    print(f"Saved {output / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="encode one model once (resumable, NVIDIA L4 only)")
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--run", type=int, choices=RUNS, required=True)
    run.add_argument("--output", type=Path, required=True)
    compared = commands.add_parser("report", help="verify all runs and compare them")
    compared.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "run":
        encode_model(arguments.model, arguments.run, arguments.output)
    else:
        report(arguments.output)


if __name__ == "__main__":
    main()
