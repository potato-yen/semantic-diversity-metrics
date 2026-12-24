"""Benchmark and cache the two additional representations in resumable blocks."""

from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np

from .data import DATA, read_json, read_jsonl, write_json
from .settings import CPU_THREADS, GRAM_ATOL
from .vectors import CACHE, digest, software

MODEL_CACHE = DATA / "models"
VECTOR_CACHE = DATA / "extension-vectors"
BLOCK_ROWS = 512
BENCHMARK_ROWS = 500
MODELS = {
    "bge": ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
            768, "cls", 512, "right"),
    "qwen4b": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b",
               2560, "last attended token", 32768, "left"),
    "qwen06b": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
                1024, "last attended token", 32768, "left"),
}
# Launch large MPS jobs in an isolated process. Stop if swap grows by 1 GiB
# for consecutive checks, leaving the already written blocks available.
SWAP_LIMIT_MIB = 1024


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else 1024 * value


def swap_mib():
    if sys.platform != "darwin":
        return None
    result = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    used = re.search(r"used\s*=\s*([\d.]+)([KMG])", result)
    return float(used[1]) * {"K": 1 / 1024, "M": 1, "G": 1024}[used[2]]


def memory(torch, device):
    result = {"peak_rss_bytes": peak_rss(), "system_swap_mib": swap_mib()}
    if device == "mps":
        result.update(mps_live_bytes=torch.mps.current_allocated_memory(),
                      mps_driver_bytes=torch.mps.driver_allocated_memory(),
                      mps_recommended_bytes=torch.mps.recommended_max_memory())
    return result


def normalize_batch(values, rows, dimensions):
    if values.shape != (len(rows), dimensions):
        raise ValueError(f"Expected {(len(rows), dimensions)} embeddings, got {values.shape}")
    values = values.astype(np.float64, copy=False)
    norms = np.linalg.norm(values, axis=1)
    invalid = ~np.isfinite(norms) | (norms == 0)
    if invalid.any():
        raise ValueError(f"Invalid model vectors for sample IDs: {[rows[i]['id'] for i in np.where(invalid)[0]]}")
    return values / norms[:, None]


def check_block(values, rows, dimensions):
    if (values.shape != (rows, dimensions) or values.dtype != np.float64
            or not np.allclose(np.linalg.norm(values, axis=1), 1, rtol=0, atol=GRAM_ATOL)):
        raise ValueError("Invalid checkpoint or vector cache")


def benchmark_rows(rows):
    ranked = sorted(rows, key=lambda row: (len(row["text"].split()), len(row["text"]), row["id"]))
    return [ranked[i] for i in np.linspace(0, len(ranked) - 1, min(BENCHMARK_ROWS, len(ranked)), dtype=int)]


def encode_rows(rows, batch_size, model, tokenizer, config, torch):
    # Length sorting reduces dynamic padding. Store each result at its original index.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    result = np.empty((len(rows), config["dimension"]), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = [rows[i] for i in indices]
            tokens = tokenizer([row["text"] for row in batch], padding=True, truncation=True,
                               max_length=config["max_length"], return_tensors="pt").to(config["device"])
            hidden = model(**tokens, use_cache=False).last_hidden_state if config["pooling"] != "cls" else (
                model(**tokens).last_hidden_state)
            # Qwen inputs use left padding, so each final position is attended.
            pooled = hidden[:, 0] if config["pooling"] == "cls" else hidden[:, -1]
            result[indices] = normalize_batch(pooled.cpu().numpy(), batch, config["dimension"])
    return result


def run_worker(key, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    cache = VECTOR_CACHE / f"{key}-{device}"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "progress.json"
    model_name, revision, dimension, pooling, max_length, padding = MODELS[key]
    settings = {"model": model_name, "revision": revision, "device": device, "dimension": dimension,
                "pooling": pooling, "max_length": max_length, "padding_side": padding,
                "prompt": "", "instruction": "", "prefix": "",
                "inference_dtype": "float16" if device == "mps" else "float32",
                "attention": "sdpa", "normalization": "float64 L2 after inference",
                "cpu_threads": CPU_THREADS, "software": software(),
                "huggingface_hub": version("huggingface-hub"),
                "torch_mps_high_watermark_ratio": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"),
                "eligible_sha256": digest(CACHE / "eligible.jsonl"), "block_rows": BLOCK_ROWS}
    direct = key == "qwen4b" and device == "mps" and os.environ.get("QWEN4B_DIRECT_MPS") == "1"
    if direct:
        # Cast one tensor at a time on CPU before placing it on MPS. A root
        # device map would also send the source BF16 tensors to the GPU.
        modules = ("embed_tokens", "layers", "norm", "rotary_emb")
        settings.update(device_map=dict.fromkeys(modules, "mps"), accelerate=version("accelerate"))
    if (cache / "manifest.json").exists():
        load_model_vectors(cache, expected=settings)
        print(f"Verified existing vectors at {cache}", flush=True)
        return
    rows = read_jsonl(CACHE / "eligible.jsonl")
    if path.exists():
        progress = read_json(path)
        if progress["settings"] != settings:
            raise ValueError(f"Existing checkpoints have different settings: {path}")
    else:
        progress = {"settings": settings, "loads": [], "benchmarks": [], "blocks": {}}
    atomic_json(path, progress)
    torch.set_num_threads(CPU_THREADS)
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is unavailable")
    baseline = swap_mib()
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, cache_dir=MODEL_CACHE,
                                              padding_side=padding)
    model = AutoModel.from_pretrained(model_name, revision=revision, cache_dir=MODEL_CACHE,
                                      use_safetensors=True, attn_implementation="sdpa",
                                      device_map=settings.get("device_map"),
                                      dtype=getattr(torch, settings["inference_dtype"])).eval().to(device)
    load = {"seconds": perf_counter() - started, **memory(torch, device), "initial_swap_mib": baseline}
    progress["loads"].append(load)
    atomic_json(path, progress)
    print(f"{model_name} loaded on {device}: {load}", flush=True)

    if "batch_size" not in progress:
        sample = benchmark_rows(rows)
        progress["benchmark_sample_ids"] = [row["id"] for row in sample]
        probes = (1, 4, 8, 16) if key == "qwen4b" else (8, 16, 32, 64)
        probe_rows = sample[::8][:64]
        fastest, selected = float("inf"), None
        for batch_size in probes:
            started = perf_counter()
            probe = {"batch_size": batch_size, "rows": len(probe_rows), "phase": "probe"}
            try:
                encode_rows(probe_rows, batch_size, model, tokenizer, settings, torch)
            except RuntimeError as error:
                if device != "mps" or "out of memory" not in str(error).lower():
                    raise
                probe["error"] = str(error)
            probe.update(seconds=perf_counter() - started, **memory(torch, device))
            progress["benchmarks"].append(probe)
            atomic_json(path, progress)
            print(probe, flush=True)
            if "error" in probe:
                torch.mps.empty_cache()
                break
            if probe["seconds"] < fastest:
                fastest, selected = probe["seconds"], batch_size
        if selected is None:
            raise RuntimeError("No stable benchmark batch size")
        started = perf_counter()
        measured = encode_rows(sample, selected, model, tokenizer, settings, torch)
        elapsed = perf_counter() - started
        check_block(measured, len(sample), dimension)
        progress["benchmarks"].append({
            "phase": "representative", "batch_size": selected, "rows": len(sample),
            "shape": list(measured.shape), "invalid_vectors": 0, "seconds": elapsed,
            "rows_per_second": len(sample) / elapsed, "estimated_full_seconds": elapsed * len(rows) / len(sample),
            **memory(torch, device),
        })
        progress["batch_size"] = selected
        atomic_json(path, progress)
        print(progress["benchmarks"][-1], flush=True)
    batch_size = progress["batch_size"]
    for start in range(0, len(rows), BLOCK_ROWS):
        block_rows = rows[start:start + BLOCK_ROWS]
        block = cache / f"block-{start:05}.npy"
        if block.exists():
            check_block(np.load(block, allow_pickle=False), len(block_rows), dimension)
            if block.name in progress["blocks"] and digest(block) != progress["blocks"][block.name]["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch: {block}")
            continue
        started = perf_counter()
        values = encode_rows(block_rows, batch_size, model, tokenizer, settings, torch)
        check_block(values, len(block_rows), dimension)
        pending = block.with_suffix(".tmp.npy")
        np.save(pending, values, allow_pickle=False)
        pending.replace(block)
        progress["blocks"][block.name] = {"rows": len(block_rows), "seconds": perf_counter() - started,
                                         "sha256": digest(block), **memory(torch, device)}
        atomic_json(path, progress)
        print(f"{key}: {start + len(block_rows)}/{len(rows)} rows", flush=True)
    del model
    if device == "mps":
        torch.mps.empty_cache()
    started = perf_counter()
    pending = cache / "vectors.tmp.npy"
    matrix = np.lib.format.open_memmap(pending, mode="w+", dtype=np.float64, shape=(len(rows), dimension))
    for start in range(0, len(rows), BLOCK_ROWS):
        values = np.load(cache / f"block-{start:05}.npy", allow_pickle=False)
        matrix[start:start + len(values)] = values
    matrix.flush()
    del matrix
    pending.replace(cache / "vectors.npy")
    manifest = {**progress, "shape": [len(rows), dimension], "sha256": digest(cache / "vectors.npy"),
                "assemble_seconds": perf_counter() - started}
    atomic_json(cache / "manifest.json", manifest)
    print(f"Completed {key}: {manifest['shape']} in {cache}", flush=True)


def load_model_vectors(cache, expected=None):
    manifest = read_json(cache / "manifest.json")
    settings = manifest["settings"]
    if ((expected is not None and settings != expected)
            or settings["eligible_sha256"] != digest(CACHE / "eligible.jsonl")
            or manifest["sha256"] != digest(cache / "vectors.npy")):
        raise ValueError(f"Model cache input or checksum mismatch: {cache}")
    matrix = np.load(cache / "vectors.npy", mmap_mode="r", allow_pickle=False)
    for start in range(0, len(matrix), BLOCK_ROWS):
        values = matrix[start:start + BLOCK_ROWS]
        check_block(values, len(values), settings["dimension"])
    if list(matrix.shape) != manifest["shape"]:
        raise ValueError(f"Manifest shape mismatch: {cache}")
    return matrix, manifest


def run_model(key, device, output):
    logfile = output / f"{key}-{device}.log"
    started = perf_counter()
    initial = swap_mib()
    peak = initial
    above = 0
    reason = None
    with logfile.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "diversity.extension_models", key, device],
            env={**os.environ, "HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "90",
                 "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.8"},
            stdout=log, stderr=subprocess.STDOUT,
        )
        while process.poll() is None:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                observed = swap_mib()
                if observed is not None:
                    peak = max(peak, observed)
                    above = above + 1 if observed - initial >= SWAP_LIMIT_MIB else 0
                    if device == "mps" and above >= 2:
                        reason = f"Swap grew by {observed - initial:.0f} MiB for two checks"
                        process.terminate()
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
        if process.returncode != 0 and reason is None:
            reason = f"Worker exited {process.returncode}; see {logfile.name}"
    progress = VECTOR_CACHE / f"{key}-{device}" / "progress.json"
    return {"key": key, "device": device, "model": MODELS[key][0], "revision": MODELS[key][1],
            "seconds": perf_counter() - started, "returncode": process.returncode,
            "reason": reason, "log": logfile.name, "swap_start_mib": initial, "swap_peak_mib": peak,
            "progress": read_json(progress) if progress.exists() else None}


def prepare_models(output):
    journal = output / "model_attempts.json"
    attempts = read_json(journal) if journal.exists() else []
    selected = {}
    for representation, candidates in (
        ("bge", (("bge", "cpu"),)),
        ("qwen", (("qwen4b", "mps"), ("qwen06b", "mps"), ("qwen06b", "cpu"))),
    ):
        for key, device in candidates:
            cache = VECTOR_CACHE / f"{key}-{device}"
            if (cache / "manifest.json").exists():
                load_model_vectors(cache)
                selected[representation] = cache
                break
            if key.startswith("qwen") and device == "mps" and any(
                a["key"] == key and a["device"] == device and a["reason"] for a in attempts
            ):
                # Respect a recorded MPS fallback; interruptions without a failed attempt resume.
                continue
            print(f"Preparing {MODELS[key][0]} on {device} (see {key}-{device}.log)", flush=True)
            attempt = run_model(key, device, output)
            attempts.append(attempt)
            atomic_json(journal, attempts)
            if not attempt["reason"]:
                selected[representation] = cache
                break
            print(attempt["reason"], flush=True)
        if representation not in selected:
            raise RuntimeError(f"Could not prepare {representation}; see {journal}")
    return selected


if __name__ == "__main__":
    run_worker(*sys.argv[1:])
