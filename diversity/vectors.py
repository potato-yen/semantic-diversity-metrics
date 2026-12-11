"""Cache the two representations in the same order as their sample IDs."""

from collections import Counter
from hashlib import file_digest
from importlib.metadata import version
import platform
from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import DATA, PROCESSED, read_json, read_jsonl, write_json, write_jsonl
from .settings import BATCH_SIZE, CPU_THREADS, EMBEDDING_DIM, MIN_PER_INTENT, MODEL, MODEL_REVISION

CACHE = DATA / "vectors"
TFIDF = {"analyzer": "word", "ngram_range": (1, 1), "lowercase": True,
         "stop_words": None, "norm": "l2", "token_pattern": r"(?u)\b\w\w+\b"}
CACHED_FILES = ("tfidf.npz", "minilm.npy", "row_ids.json", "eligible.jsonl",
                "vector_exclusions.jsonl")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def software():
    packages = ("numpy", "pandas", "scipy", "scikit-learn",
                "sentence-transformers", "transformers", "torch", "matplotlib")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in packages}}


def qualifying_samples(rows, tfidf, embeddings):
    if embeddings.shape != (len(rows), EMBEDDING_DIM) or tfidf.shape[0] != len(rows):
        raise ValueError("Vector cache shape does not match the clean corpus")
    norms = np.linalg.norm(embeddings, axis=1)
    eligible, excluded = [], []
    for row, nnz, norm in zip(rows, tfidf.getnnz(axis=1), norms, strict=True):
        reasons = []
        if nnz == 0:
            reasons.append("zero_tfidf")
        if not np.isfinite(norm):
            reasons.append("nonfinite_minilm")
        elif norm == 0:
            reasons.append("zero_minilm")
        if reasons:
            excluded.append({**row, "reasons": reasons})
        else:
            eligible.append(row)
    valid = np.isfinite(norms) & (norms > 0)
    embeddings[valid] /= norms[valid, None]
    return eligible, excluded


def main():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(CPU_THREADS)
    clean_path = PROCESSED / "clean.jsonl"
    rows = read_jsonl(clean_path)
    input_digest = digest(clean_path)
    texts = [row["text"] for row in rows]

    started = perf_counter()
    tfidf = TfidfVectorizer(**TFIDF, dtype=np.float64).fit_transform(texts)
    fitted = perf_counter()
    model = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu",
                                cache_folder=str(DATA / "models"),
                                model_kwargs={"use_safetensors": True})
    loaded = perf_counter()
    embeddings = model.encode(texts, batch_size=BATCH_SIZE, convert_to_numpy=True,
                              show_progress_bar=True).astype(np.float64)
    encoded = perf_counter()
    eligible, excluded = qualifying_samples(rows, tfidf, embeddings)
    counts = Counter(row["intent"] for row in eligible)
    domains = Counter(row["domain"] for row in eligible)
    insufficient = {intent: counts[intent] for intent in sorted({row["intent"] for row in rows})
                    if counts[intent] < MIN_PER_INTENT}

    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "manifest.json"
    manifest.unlink(missing_ok=True)
    sparse.save_npz(CACHE / "tfidf.npz", tfidf)
    np.save(CACHE / "minilm.npy", embeddings, allow_pickle=False)
    write_json(CACHE / "row_ids.json", [row["id"] for row in rows])
    write_jsonl(CACHE / "eligible.jsonl", eligible)
    write_jsonl(CACHE / "vector_exclusions.jsonl", excluded)
    write_json(manifest, {
        "clean_sha256": input_digest,
        "sha256": {name: digest(CACHE / name) for name in CACHED_FILES},
        "software": software(),
        "tfidf": {"parameters": TFIDF, "shape": list(tfidf.shape)},
        "minilm": {"name": MODEL, "revision": MODEL_REVISION, "device": "cpu",
                   "torch_threads": CPU_THREADS, "batch_size": BATCH_SIZE,
                   "max_seq_length": model.max_seq_length, "shape": list(embeddings.shape),
                   "normalization": "L2 in float64 after model inference"},
        "population": {"eligible": len(eligible), "excluded": len(excluded),
                       "by_intent": dict(counts), "by_domain": dict(domains),
                       "insufficient_intents": insufficient},
        "seconds": {"tfidf_fit_transform": fitted - started, "minilm_model_load": loaded - fitted,
                    "minilm_encode": encoded - loaded, "qualify_and_cache": perf_counter() - encoded},
    })
    if insufficient or len(counts) != 150 or len(domains) != 10:
        raise ValueError(f"Ineligible sampling population: {insufficient}; "
                         f"{len(counts)} intents, {len(domains)} domains")
    print(f"Eligible: {len(eligible)} rows; {len(excluded)} vector exclusions; "
          f"{min(counts.values())}–{max(counts.values())} rows per intent")


def load_cache():
    manifest = read_json(CACHE / "manifest.json")
    if (manifest["clean_sha256"] != digest(PROCESSED / "clean.jsonl")
            or manifest["minilm"]["name"] != MODEL or manifest["minilm"]["revision"] != MODEL_REVISION
            or any(digest(CACHE / name) != manifest["sha256"][name] for name in CACHED_FILES)):
        raise ValueError("Vector cache does not match its inputs; rebuild with python -m diversity.vectors")
    rows = read_jsonl(CACHE / "eligible.jsonl")
    ids = read_json(CACHE / "row_ids.json")
    matrices = {"tfidf": sparse.load_npz(CACHE / "tfidf.npz"),
                "minilm": np.load(CACHE / "minilm.npy", allow_pickle=False)}
    if len(set(ids)) != len(ids) or any(matrix.shape[0] != len(ids) for matrix in matrices.values()):
        raise ValueError("Vector cache is misaligned with sample IDs")
    return rows, {sample_id: index for index, sample_id in enumerate(ids)}, matrices, manifest


if __name__ == "__main__":
    main()
