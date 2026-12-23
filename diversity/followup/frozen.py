"""Read the five v1-fp16 vector caches after matching them to the published hashes."""

from pathlib import Path

import numpy as np
from scipy import sparse

from ..data import read_json, read_jsonl
from ..extension import FORMAL
from ..extension_models import VECTOR_CACHE, check_block
from ..settings import GRAM_ATOL
from ..vectors import CACHE, digest
from .course import FROZEN, FROZEN_SUMS_SHA256, check_directory

ROWS = 22_491
CHECK_ROWS = 2_048
SHARED = ("tfidf.npz", "minilm.npy", "row_ids.json", "eligible.jsonl")
# Representation names follow the frozen tables, where "qwen" is Qwen3-Embedding-0.6B.
DENSE = {"minilm": CACHE / "minilm.npy",
         "bge": VECTOR_CACHE / "bge-cpu/vectors.npy",
         "qwen": VECTOR_CACHE / "qwen06b-mps/vectors.npy",
         "qwen4b": VECTOR_CACHE / "qwen4b-cuda/vectors.npy"}


def published():
    """Return the committed hashes and shapes. No cache is read.

    The pinned checksum list covers the frozen run.json, which pins the formal run.json.
    Together they record every cache file.
    """
    if digest(FROZEN / "SHA256SUMS") != FROZEN_SUMS_SHA256:
        raise ValueError(f"{FROZEN / 'SHA256SUMS'} differs from the published v1-fp16 list")
    check_directory(FROZEN)
    run = read_json(FROZEN / "run.json")
    if digest(FORMAL / "run.json") != run["formal_sha256"]["./run.json"]:
        raise ValueError(f"{FORMAL / 'run.json'} differs from the published formal run")
    shared = read_json(FORMAL / "run.json")["vectors"]["sha256"]
    hashes = {(CACHE / name).as_posix(): shared[name] for name in SHARED}
    hashes.update({path.as_posix(): run["representations"][name]["sha256"]
                   for name, path in DENSE.items() if name != "minilm"})
    shapes = {name: tuple(run["representations"][name]["shape"]) for name in ("tfidf", *DENSE)}
    return hashes, shapes


def load():
    """Return (rows, matrices, hashes). Row i of every matrix is the vector of rows[i]."""
    hashes, shapes = published()
    for name, expected in hashes.items():
        if digest(Path(name)) != expected:
            raise ValueError(f"{name} differs from the published v1-fp16 cache")
    rows = read_jsonl(CACHE / "eligible.jsonl")
    ids = [row["id"] for row in rows]
    if len(rows) != ROWS or len(set(ids)) != ROWS or read_json(CACHE / "row_ids.json") != ids:
        raise ValueError("The frozen caches are misaligned with the clean corpus IDs")

    matrices = {"tfidf": sparse.load_npz(CACHE / "tfidf.npz")}
    norms = sparse.linalg.norm(matrices["tfidf"], axis=1)
    if matrices["tfidf"].dtype != np.float64 or not np.allclose(norms, 1, rtol=0, atol=GRAM_ATOL):
        raise ValueError("The frozen TF-IDF rows are not Float64 unit vectors")
    for name, path in DENSE.items():
        # Memory mapping keeps the 4B matrix out of RAM until its rows are used.
        matrix = np.asarray(np.load(path, mmap_mode="r", allow_pickle=False))
        for start in range(0, len(matrix), CHECK_ROWS):
            block = matrix[start:start + CHECK_ROWS]
            check_block(block, len(block), shapes[name][1])
        matrices[name] = matrix
    for name, matrix in matrices.items():
        if matrix.shape != shapes[name] or matrix.shape[0] != ROWS:
            raise ValueError(f"The frozen {name} matrix has shape {matrix.shape}, expected {shapes[name]}")
    return rows, matrices, hashes
