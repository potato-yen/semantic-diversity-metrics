"""Shared settings, data loading, and validation for the course project."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "course-project"
OUTPUTS = PROJECT / "outputs"
CLEAN = ROOT / "data" / "processed" / "clean.jsonl"
DOMAINS_JSON = ROOT / "data" / "raw" / "domains.json"
MINILM_DIR = ROOT / "data" / "followup" / "clinc150-fp32" / "minilm"

SEEDS = (101, 102, 103, 104, 105)
K_VALUES = (10, 150)
FEATURES = ("tfidf", "tfidf_svd", "minilm")
CLASSIFIERS = ("dummy", "knn", "tree")
SPLITS = ("A", "B")

EXPECTED = {"rows": 22491, "domains": 10, "intents": 150, "intents_per_domain": 15}
TFIDF = {"analyzer": "word", "ngram_range": (1, 1), "lowercase": True, "stop_words": None,
         "norm": "l2", "token_pattern": r"(?u)\b\w\w+\b", "min_df": 2}
SVD = {"n_components": 100, "algorithm": "randomized", "n_iter": 5, "random_state": 101}
KMEANS = {"init": "k-means++", "n_init": 10, "max_iter": 300, "tol": 1e-4, "algorithm": "lloyd"}
KNN = {"n_neighbors": 5, "metric": "cosine", "weights": "uniform", "algorithm": "brute"}
TREE = {"criterion": "gini", "min_samples_leaf": 5, "max_depth": None}
DUMMY = {"strategy": "uniform"}
SCORE_ATOL = 1e-12
GZIP = {"method": "gzip", "mtime": 0}


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def software():
    packages = ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in packages}}


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def load_data(path=CLEAN):
    """Return the clean corpus as a DataFrame sorted by ID."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; run: uv run --frozen python -m diversity.data")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    frame = pd.DataFrame(rows)[["id", "text", "intent", "domain"]]
    return frame.sort_values("id", kind="stable").reset_index(drop=True)


def validate_data(frame, domains_json=DOMAINS_JSON, expected=EXPECTED):
    """Raise ValueError on any integrity problem; return a summary of the checks."""
    problems = []
    for column in ("id", "text", "intent", "domain"):
        missing = frame[column].isna() | (frame[column].astype(str).str.strip() == "")
        if missing.any():
            problems.append(f"{int(missing.sum())} blank or missing {column} values")
    if frame["id"].duplicated().any():
        problems.append(f"{int(frame['id'].duplicated().sum())} duplicate IDs")
    if frame["text"].duplicated().any():
        problems.append(f"{int(frame['text'].duplicated().sum())} duplicate texts")
    per_intent = frame.groupby("intent")["domain"].nunique()
    if (per_intent != 1).any():
        problems.append(f"intents with several domains: {sorted(per_intent[per_intent != 1].index)}")
    mapping = frame.drop_duplicates("intent").set_index("intent")["domain"].to_dict()
    reference_checked = False
    if domains_json is not None and Path(domains_json).exists():
        reference = {intent: domain for domain, intents in read_json(domains_json).items()
                     for intent in intents}
        reference_checked = True
        if mapping != reference:
            problems.append("intent-domain mapping differs from data/raw/domains.json")
    intents_per_domain = Counter(mapping.values())
    observed = {"rows": len(frame), "domains": frame["domain"].nunique(),
                "intents": frame["intent"].nunique(),
                "intents_per_domain": sorted(set(intents_per_domain.values()))}
    if observed["rows"] != expected["rows"]:
        problems.append(f"expected {expected['rows']} rows, found {observed['rows']}")
    if observed["domains"] != expected["domains"] or observed["intents"] != expected["intents"]:
        problems.append(f"expected {expected['domains']} domains and {expected['intents']} intents")
    if observed["intents_per_domain"] != [expected["intents_per_domain"]]:
        problems.append(f"intents per domain: {dict(intents_per_domain)}")
    if problems:
        raise ValueError("; ".join(problems))
    return {**observed, "reference_mapping_checked": reference_checked,
            "checks": ["no blank or missing id/text/intent/domain", "unique IDs", "unique texts",
                       "one domain per intent", "counts match the specification"]}


def count_tables(frame):
    domains = (frame.groupby("domain").agg(intents=("intent", "nunique"), sentences=("id", "size"))
               .reset_index())
    intents = (frame.groupby(["domain", "intent"]).size().rename("sentences").reset_index()
               .sort_values(["domain", "intent"]))
    return domains, intents


def load_minilm(ids, corpus_ids=None, directory=MINILM_DIR):
    """Check the cache against ``corpus_ids`` (default ``ids``) and align it to ``ids``.

    Return (matrix, report), or (None, report) when any check fails.
    """
    corpus_ids = ids if corpus_ids is None else corpus_ids
    report = {"vectors": relative(Path(directory) / "vectors.npy"),
              "row_ids": relative(Path(directory) / "row_ids.json")}
    try:
        cached_ids = read_json(Path(directory) / "row_ids.json")
        vectors = np.load(Path(directory) / "vectors.npy", allow_pickle=False)
        problems = []
        if len(set(cached_ids)) != len(cached_ids):
            problems.append("duplicate cached IDs")
        if vectors.ndim != 2 or vectors.shape[0] != len(cached_ids):
            problems.append(f"vector rows {vectors.shape} do not match {len(cached_ids)} IDs")
        if set(cached_ids) != set(corpus_ids) or len(cached_ids) != len(corpus_ids):
            problems.append("cached IDs differ from the clean corpus IDs")
        if not np.isfinite(vectors).all():
            problems.append("NaN or Inf in vectors")
        if problems:
            return None, {**report, "available": False, "reason": "; ".join(problems)}
        position = {sample_id: index for index, sample_id in enumerate(cached_ids)}
        aligned = vectors[[position[sample_id] for sample_id in ids]]
        norms = np.linalg.norm(aligned, axis=1)
        return aligned, {**report, "available": True, "dtype": str(aligned.dtype),
                         "shape": list(aligned.shape), "sha256": file_sha256(Path(directory) / "vectors.npy"),
                         "norm_min": float(norms.min()), "norm_max": float(norms.max()),
                         "l2_normalized": bool(np.allclose(norms, 1.0, atol=1e-9)),
                         "used_as": "cached values, no further transformation"}
    except (OSError, ValueError) as error:
        return None, {**report, "available": False, "reason": f"{type(error).__name__}: {error}"}


def sample_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.std(ddof=1)) if len(values) > 1 else float("nan")
