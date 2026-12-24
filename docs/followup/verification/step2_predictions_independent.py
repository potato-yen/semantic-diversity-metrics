#!/usr/bin/env python3
"""Independent verification of Step 2 WOS encoding records and frozen predictions.

Implements Parts A and B directly from docs/followup/{protocol,wos,step2}.md
without importing or referencing any project code. Never reads validation.jsonl
and never prints or saves abstract text.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.feature_extraction.text import TfidfVectorizer

EXPECTED_ZIP_SHA256 = "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a"
EXPECTED_ELIGIBLE_ROWS = 20917
EXPECTED_BASES = 100
G_CLASSES = 10
B_PER_CLASS = 10
N_CALIBRATION = G_CLASSES * B_PER_CLASS
N_TARGET = 600
PERCENTS = (10, 30, 50)
REPRESENTATIONS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
MODEL_DIR_MAP = {
    "minilm": "minilm",
    "bge": "bge",
    "qwen": "qwen06b",
    "qwen4b": "qwen4b",
}
MODEL_SPECS = {
    "minilm": {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "dimension": 384,
        "pooling": "mean",
        "padding_side": "right",
        "max_length": 256,
    },
    "bge": {
        "model": "BAAI/bge-base-en-v1.5",
        "revision": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
        "dimension": 768,
        "pooling": "cls",
        "padding_side": "right",
        "max_length": 512,
    },
    "qwen06b": {
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "dimension": 1024,
        "pooling": "last",
        "padding_side": "left",
        "max_length": 32768,
    },
    "qwen4b": {
        "model": "Qwen/Qwen3-Embedding-4B",
        "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
        "dimension": 2560,
        "pooling": "last",
        "padding_side": "left",
        "max_length": 32768,
    },
}
TOL_ABS = 1e-10
TOL_REL = 1e-8
UNIT_TOL = 1e-10
BLOCK_SIZE = 32
EXPECTED_BLOCKS = math.ceil(EXPECTED_ELIGIBLE_ROWS / BLOCK_SIZE)  # 654
EXPECTED_SOURCE_COMMIT_PREFIX = "7e37e37"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(items: list[str]) -> str:
    payload = (json.dumps(items, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    return sha256_bytes(payload)


def within_tol(a: float, b: float) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= TOL_ABS + TOL_REL * abs(b)


def normalize_text(text: str) -> str:
    return " ".join(text.split()).lower()


def mode_min_tie(counts: Counter[int]) -> int:
    max_count = max(counts.values())
    return min(val for val, cnt in counts.items() if cnt == max_count)


def rebuild_eligible_corpus(zip_path: Path, rows_csv_path: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    """Part A.1: Rebuild the 20,917 eligible WOS corpus from WebOfScience.zip and E8/rows.csv."""
    zip_hash = sha256_file(zip_path)
    if zip_hash != EXPECTED_ZIP_SHA256:
        raise AssertionError(f"WebOfScience.zip SHA-256 mismatch: {zip_hash} != {EXPECTED_ZIP_SHA256}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_x = zf.read("WOS46985/X.txt").decode("utf-8").splitlines()
        raw_y = [int(v.strip()) for v in zf.read("WOS46985/Y.txt").decode("utf-8").splitlines()]
        raw_yl1 = [int(v.strip()) for v in zf.read("WOS46985/YL1.txt").decode("utf-8").splitlines()]
        raw_yl2 = [int(v.strip()) for v in zf.read("WOS46985/YL2.txt").decode("utf-8").splitlines()]

    n_raw = len(raw_x)
    if not (n_raw == 46985 and len(raw_y) == n_raw and len(raw_yl1) == n_raw and len(raw_yl2) == n_raw):
        raise AssertionError(f"Unexpected raw WOS line counts: {n_raw}, {len(raw_y)}, {len(raw_yl1)}, {len(raw_yl2)}")

    # Compute modes of YL1 and YL2 per Y over all 46,985 rows (smallest value on tie)
    yl1_by_y: dict[int, Counter[int]] = defaultdict(Counter)
    yl2_by_y: dict[int, Counter[int]] = defaultdict(Counter)
    for y, l1, l2 in zip(raw_y, raw_yl1, raw_yl2):
        yl1_by_y[y][l1] += 1
        yl2_by_y[y][l2] += 1
    yl1_mode = {y: mode_min_tie(c) for y, c in yl1_by_y.items()}
    yl2_mode = {y: mode_min_tie(c) for y, c in yl2_by_y.items()}

    # Normalize texts and compute first occurrence
    norm_texts = [normalize_text(line) for line in raw_x]
    seen: dict[str, int] = {}
    rebuilt_first_row: list[int] = []
    for idx, txt in enumerate(norm_texts):
        if txt not in seen:
            seen[txt] = idx
        rebuilt_first_row.append(seen[txt])

    # Cross-check against outputs/followup/E8/rows.csv
    e8_rows: list[dict[str, int]] = []
    with rows_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            e8_rows.append({k: int(v) for k, v in row.items()})

    if len(e8_rows) != n_raw:
        raise AssertionError(f"E8 rows.csv count mismatch: {len(e8_rows)} != {n_raw}")

    mismatches = {"row": 0, "y": 0, "yl1": 0, "yl2": 0, "first_row": 0}
    eligible_ids: list[str] = []
    eligible_texts: list[str] = []
    duplicates = 0
    label_conflicts = 0
    over_length = 0

    for i, er in enumerate(e8_rows):
        if er["row"] != i:
            mismatches["row"] += 1
        if er["y"] != raw_y[i]:
            mismatches["y"] += 1
        if er["yl1"] != raw_yl1[i]:
            mismatches["yl1"] += 1
        if er["yl2"] != raw_yl2[i]:
            mismatches["yl2"] += 1
        if er["first_row"] != rebuilt_first_row[i]:
            mismatches["first_row"] += 1

        is_first = rebuilt_first_row[i] == i
        is_mode_ok = (raw_yl1[i] == yl1_mode[raw_y[i]]) and (raw_yl2[i] == yl2_mode[raw_y[i]])
        is_len_ok = er["tokens"] <= 256

        if not is_first:
            duplicates += 1
        if not is_mode_ok:
            label_conflicts += 1
        if not is_len_ok:
            over_length += 1

        if is_first and is_mode_ok and is_len_ok:
            eligible_ids.append(f"wos-{i:05d}")
            eligible_texts.append(norm_texts[i])

    if any(mismatches.values()):
        raise AssertionError(f"E8 rows.csv disagrees with raw WebOfScience.zip: {mismatches}")
    if len(eligible_ids) != EXPECTED_ELIGIBLE_ROWS:
        raise AssertionError(f"Eligible count {len(eligible_ids)} != {EXPECTED_ELIGIBLE_ROWS}")

    stats = {
        "zip_sha256": zip_hash,
        "raw_rows": n_raw,
        "e8_zip_mismatches": mismatches,
        "duplicates": duplicates,
        "label_conflicts": label_conflicts,
        "over_256_tokens": over_length,
        "eligible_rows": len(eligible_ids),
    }
    return eligible_ids, eligible_texts, stats


def build_tfidf(eligible_texts: list[str]):
    vec = TfidfVectorizer(
        ngram_range=(1, 1),
        lowercase=True,
        stop_words=None,
        norm="l2",
        token_pattern=r"(?u)\b\w\w+\b",
        dtype=np.float64,
    )
    mat = vec.fit_transform(eligible_texts)
    if mat.dtype != np.float64:
        raise AssertionError(f"TF-IDF dtype is {mat.dtype}, expected float64")
    if mat.shape[0] != len(eligible_texts):
        raise AssertionError(f"TF-IDF row count {mat.shape[0]} != {len(eligible_texts)}")
    # Check finite and unit length for every row (also verifies every doc has >= 1 token)
    if not np.isfinite(mat.data).all():
        raise AssertionError("Non-finite entries in TF-IDF matrix")
    row_norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    max_norm_err = float(np.max(np.abs(row_norms - 1.0)))
    if max_norm_err > UNIT_TOL:
        raise AssertionError(f"TF-IDF row norm deviation {max_norm_err} > {UNIT_TOL}")
    return mat, {"vocab_size": mat.shape[1], "max_norm_err": max_norm_err}


def load_calibration_bases(calib_path: Path, eligible_id_set: set[str]) -> list[dict[str, Any]]:
    bases: list[dict[str, Any]] = []
    with calib_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            bases.append(json.loads(line))

    if len(bases) != EXPECTED_BASES:
        raise AssertionError(f"Expected {EXPECTED_BASES} calibration bases, got {len(bases)}")

    for idx, base in enumerate(bases):
        if base["t"] != idx:
            raise AssertionError(f"Base order mismatch at index {idx}: t={base['t']}")
        samples = base["samples"]
        if len(samples) != N_CALIBRATION:
            raise AssertionError(f"Base t={idx} has {len(samples)} samples, expected {N_CALIBRATION}")
        ids = [s["id"] for s in samples]
        if len(set(ids)) != N_CALIBRATION:
            raise AssertionError(f"Duplicate IDs in base t={idx}")
        missing = [sid for sid in ids if sid not in eligible_id_set]
        if missing:
            raise AssertionError(f"Base t={idx} contains non-eligible IDs: {missing[:5]}")
        # Verify 10 contiguous classes of 10 with distinct y
        block_ys = []
        for g in range(G_CLASSES):
            ys = {s["y"] for s in samples[g * B_PER_CLASS : (g + 1) * B_PER_CLASS]}
            if len(ys) != 1:
                raise AssertionError(f"Base t={idx} block {g} is not homogeneous in y: {ys}")
            block_ys.append(next(iter(ys)))
        if len(set(block_ys)) != G_CLASSES:
            raise AssertionError(f"Base t={idx} does not have {G_CLASSES} distinct classes")

    return bases


def compute_distance_matrix(X_sub) -> np.ndarray:
    """Compute explicit N x N cosine distance matrix from unit vectors (dense or sparse)."""
    if hasattr(X_sub, "toarray"):
        K = (X_sub @ X_sub.T).toarray()
    else:
        X_arr = np.asarray(X_sub, dtype=np.float64)
        if not np.isfinite(X_arr).all():
            raise ValueError("Non-finite values encountered in calibration subset vectors")
        K = X_arr @ X_arr.T
    if K.shape != (N_CALIBRATION, N_CALIBRATION):
        raise AssertionError(f"Unexpected Gram shape {K.shape}")
    if not np.isfinite(K).all():
        raise ValueError("Non-finite values in Gram matrix")
    sym_err = float(np.max(np.abs(K - K.T)))
    diag_err = float(np.max(np.abs(np.diag(K) - 1.0)))
    if sym_err > UNIT_TOL:
        raise AssertionError(f"Gram matrix symmetry error {sym_err} > {UNIT_TOL}")
    if diag_err > UNIT_TOL:
        raise AssertionError(f"Gram matrix diagonal error {diag_err} > {UNIT_TOL}")
    D = 1.0 - np.clip(K, -1.0, 1.0)
    np.fill_diagonal(D, 0.0)
    return D


def compute_calibration_stats(D: np.ndarray, *, mode: str = "s_plus") -> tuple[float, float, list[float]]:
    """Compute d_w, s, and predictions for percents=(10, 30, 50) from explicit D."""
    # Within-class mean pairwise off-diagonal distance, equal weight across 10 classes
    block_means = []
    for g in range(G_CLASSES):
        sl = slice(g * B_PER_CLASS, (g + 1) * B_PER_CLASS)
        block = D[sl, sl]
        block_means.append(float(block.sum()) / (B_PER_CLASS * (B_PER_CLASS - 1)))
    d_w = float(np.mean(block_means))

    # Row averages: include self in denominator (N=100) for s_plus; exclude self (N-1=99) for s_minus
    if mode == "s_plus":
        a = D.sum(axis=1) / float(N_CALIBRATION)
    elif mode == "s_minus":
        a = D.sum(axis=1) / float(N_CALIBRATION - 1)
    elif mode == "s_599_600":
        a = (D.sum(axis=1) / float(N_CALIBRATION - 1)) * (599.0 / 600.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    a_blocks = a.reshape(G_CLASSES, B_PER_CLASS)
    class_vars = np.var(a_blocks, axis=1, ddof=1)
    s_val = float(np.sqrt(np.mean(class_vars)))
    if s_val == 0.0 or not math.isfinite(s_val):
        raise ValueError(f"Invalid s value: {s_val}")

    preds = []
    for pct in PERCENTS:
        r = pct / 100.0
        z = -d_w * math.sqrt(r / (2.0 * N_TARGET)) / s_val
        preds.append(float(norm.cdf(z)))
    return d_w, s_val, preds


def predict_all_for_rep(
    rep_name: str,
    bases: list[dict[str, Any]],
    id_to_idx: dict[str, int],
    matrix,
    *,
    mode: str = "s_plus",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for base in bases:
        t = base["t"]
        idx = [id_to_idx[s["id"]] for s in base["samples"]]
        X_sub = matrix[idx]
        D = compute_distance_matrix(X_sub)
        d_w, s_val, preds = compute_calibration_stats(D, mode=mode)
        for pct, pred in zip(PERCENTS, preds):
            rows.append(
                {
                    "representation": rep_name,
                    "t": t,
                    "percent": pct,
                    "d_w": d_w,
                    "s_plus": s_val,
                    "predicted": pred,
                }
            )
    return rows


def save_predictions_csv(rows: list[dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["representation", "t", "percent", "d_w", "s_plus", "predicted"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "representation": r["representation"],
                    "t": r["t"],
                    "percent": r["percent"],
                    "d_w": repr(r["d_w"]),
                    "s_plus": repr(r["s_plus"]),
                    "predicted": repr(r["predicted"]),
                }
            )
    return sha256_file(out_path)


def compare_predictions(
    indep_rows: list[dict[str, Any]], pub_path: Path
) -> dict[str, Any]:
    """Part A.3: Compare independent predictions against published predictions.csv."""
    pub_rows: list[dict[str, Any]] = []
    with pub_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        pub_fields = list(reader.fieldnames or [])
        for r in reader:
            pub_rows.append(
                {
                    "representation": r["representation"],
                    "t": int(r["t"]),
                    "percent": int(r["percent"]),
                    "d_w": float(r["d_w"]),
                    "s_plus": float(r["s_plus"]),
                    "predicted": float(r["predicted"]),
                }
            )

    indep_keys = [(r["representation"], r["t"], r["percent"]) for r in indep_rows]
    pub_keys = [(r["representation"], r["t"], r["percent"]) for r in pub_rows]

    count_match = len(indep_rows) == len(pub_rows) == 1500
    keys_set_match = set(indep_keys) == set(pub_keys)
    order_match = indep_keys == pub_keys

    pub_by_key = {(r["representation"], r["t"], r["percent"]): r for r in pub_rows}
    indep_by_key = {(r["representation"], r["t"], r["percent"]): r for r in indep_rows}

    max_abs_diff = {"d_w": 0.0, "s_plus": 0.0, "predicted": 0.0}
    max_rel_diff = {"d_w": 0.0, "s_plus": 0.0, "predicted": 0.0}
    failures = {"d_w": 0, "s_plus": 0, "predicted": 0}
    failing_rows = 0

    for key in sorted(set(indep_keys) & set(pub_keys)):
        a = indep_by_key[key]
        b = pub_by_key[key]
        row_failed = False
        for col in ("d_w", "s_plus", "predicted"):
            diff = abs(a[col] - b[col])
            rel = diff / abs(b[col]) if b[col] != 0.0 else (0.0 if diff == 0.0 else float("inf"))
            if diff > max_abs_diff[col]:
                max_abs_diff[col] = diff
            if rel > max_rel_diff[col]:
                max_rel_diff[col] = rel
            if not within_tol(a[col], b[col]):
                failures[col] += 1
                row_failed = True
        if row_failed:
            failing_rows += 1

    return {
        "published_columns": pub_fields,
        "indep_count": len(indep_rows),
        "pub_count": len(pub_rows),
        "count_match": count_match,
        "keys_set_match": keys_set_match,
        "order_match": order_match,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "failures_per_col": failures,
        "failing_rows": failing_rows,
        "all_pass": count_match and keys_set_match and order_match and failing_rows == 0,
    }


def run_isolation_checks(
    bases: list[dict[str, Any]],
    neural_data: dict[str, tuple[dict[str, int], np.ndarray]],
    baseline_by_key: dict[tuple[str, int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Part A.4: Replace all 20,817 non-calibration rows with NaN per base; verify zero change."""
    results: dict[str, Any] = {}
    for rep in ("minilm", "bge", "qwen", "qwen4b"):
        id_to_idx, vectors = neural_data[rep]
        masked = np.full_like(vectors, np.nan)
        expected_nans = (vectors.shape[0] - N_CALIBRATION) * vectors.shape[1]
        max_diff = 0.0
        bases_checked = 0
        for base in bases:
            t = base["t"]
            idx = [id_to_idx[s["id"]] for s in base["samples"]]
            masked[idx] = vectors[idx]
            if int(np.isnan(masked).sum()) != expected_nans:
                raise AssertionError(f"Isolation NaN count mismatch for {rep} t={t}")
            D = compute_distance_matrix(masked[idx])
            d_w, s_plus, preds = compute_calibration_stats(D, mode="s_plus")
            for pct, pred in zip(PERCENTS, preds):
                orig = baseline_by_key[(rep, t, pct)]
                max_diff = max(
                    max_diff,
                    abs(d_w - orig["d_w"]),
                    abs(s_plus - orig["s_plus"]),
                    abs(pred - orig["predicted"]),
                )
            masked[idx] = np.nan
            bases_checked += 1
        results[rep] = {
            "bases_checked": bases_checked,
            "max_abs_diff": max_diff,
            "bitwise_identical": max_diff == 0.0,
        }
    return results


def run_sensitivity_checks(
    bases: list[dict[str, Any]],
    tfidf_idx: dict[str, int],
    tfidf_mat,
    neural_data: dict[str, tuple[dict[str, int], np.ndarray]],
    pub_path: Path,
) -> dict[str, Any]:
    """Part A.5: Verify comparison catches planted errors."""
    out: dict[str, Any] = {}

    def build_all(mode: str = "s_plus", swap_base0: bool = False) -> list[dict[str, Any]]:
        use_bases = bases
        if swap_base0:
            # Swap sample 0 (class 0) and sample 10 (class 1) in base t=0 only
            b0 = dict(bases[0])
            s0 = list(bases[0]["samples"])
            s0[0], s0[10] = s0[10], s0[0]
            b0["samples"] = s0
            use_bases = [b0] + bases[1:]

        rows: list[dict[str, Any]] = []
        for rep in REPRESENTATIONS:
            if rep == "tfidf":
                rows.extend(predict_all_for_rep(rep, use_bases, tfidf_idx, tfidf_mat, mode=mode))
            else:
                id_to_idx, vecs = neural_data[rep]
                rows.extend(predict_all_for_rep(rep, use_bases, id_to_idx, vecs, mode=mode))
        return rows

    # 1. s_minus instead of s_plus
    cmp_s_minus = compare_predictions(build_all(mode="s_minus"), pub_path)
    out["s_minus_instead_of_s_plus"] = {
        "detected": not cmp_s_minus["all_pass"],
        "failing_rows": cmp_s_minus["failing_rows"],
        "failures_per_col": cmp_s_minus["failures_per_col"],
        "max_abs_diff": cmp_s_minus["max_abs_diff"],
    }

    # 2. 599/600 scaling instead of 99/100
    cmp_599 = compare_predictions(build_all(mode="s_599_600"), pub_path)
    out["scaling_599_600"] = {
        "detected": not cmp_599["all_pass"],
        "failing_rows": cmp_599["failing_rows"],
        "failures_per_col": cmp_599["failures_per_col"],
        "max_abs_diff": cmp_599["max_abs_diff"],
    }

    # 3. One swapped calibration ID pair across two classes in base t=0
    cmp_swap = compare_predictions(build_all(mode="s_plus", swap_base0=True), pub_path)
    out["one_swapped_calibration_id_in_t0"] = {
        "detected": not cmp_swap["all_pass"],
        "failing_rows": cmp_swap["failing_rows"],
        "failures_per_col": cmp_swap["failures_per_col"],
        "max_abs_diff": cmp_swap["max_abs_diff"],
    }

    return out


def verify_encoding_record(
    worktree: Path,
    repo: Path,
    eligible_ids: list[str],
    eligible_texts: list[str],
) -> dict[str, Any]:
    """Part B: Verify encoding record, hashes, blocks, arrays, ordering, and environment."""
    enc_dir = worktree / "outputs/followup/step2/encoding"
    enc_run = json.loads((enc_dir / "run.json").read_text(encoding="utf-8"))
    p2_report = json.loads((worktree / "outputs/followup/P2-L4/report.json").read_text(encoding="utf-8"))
    worktree_uv_lock_sha = sha256_file(worktree / "uv.lock")
    e8_rows_sha = sha256_file(worktree / "outputs/followup/E8/rows.csv")
    zip_sha = sha256_file(repo / "data/followup/wos/WebOfScience.zip")

    # Check encoding/SHA256SUMS
    sums_ok = True
    sums_detail: dict[str, bool] = {}
    for line in (enc_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected_h, fname = line.split(None, 1)
        fname = fname.strip()
        actual_h = sha256_file(enc_dir / fname)
        ok = actual_h == expected_h
        sums_detail[fname] = ok
        sums_ok = sums_ok and ok

    # Parse summary.csv
    summary_by_model: dict[str, dict[str, str]] = {}
    with (enc_dir / "summary.csv").open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            summary_by_model[r["model"]] = r

    # Part B.4: Compute expected ascending (word_count, char_count, id) order
    paired = list(zip(eligible_ids, eligible_texts))
    paired.sort(key=lambda pair: (len(pair[1].split()), len(pair[1]), pair[0]))
    expected_ordered_ids = [p[0] for p in paired]
    expected_ordered_texts = [p[1] for p in paired]
    expected_ids_sha = canonical_json_sha256(expected_ordered_ids)
    expected_texts_sha = canonical_json_sha256(expected_ordered_texts)

    per_model: dict[str, Any] = {}
    all_pass = sums_ok

    for model_key, spec in MODEL_SPECS.items():
        mdir = repo / "data/followup/wos-fp32" / model_key
        vec_path = mdir / "vectors.npy"
        ids_path = mdir / "row_ids.json"
        local_run_path = mdir / "run.json"

        vec_sha = sha256_file(vec_path)
        ids_file_sha = sha256_file(ids_path)
        local_run = json.loads(local_run_path.read_text(encoding="utf-8"))
        pub_run = enc_run["runs"][model_key]
        sum_row = summary_by_model[model_key]

        # B.1: SHA-256 and local run.json equality
        vec_sha_match_run = vec_sha == pub_run["vectors_sha256"]
        vec_sha_match_sum = vec_sha == sum_row["vectors_sha256"]
        ids_sha_match_run = ids_file_sha == pub_run["ids_sha256"]
        local_equals_pub = local_run == pub_run

        # B.3: Array properties
        arr = np.load(vec_path, allow_pickle=False)
        dtype_ok = arr.dtype == np.float64
        shape_ok = arr.shape == (EXPECTED_ELIGIBLE_ROWS, spec["dimension"])
        finite_ok = bool(np.isfinite(arr).all())
        norms = np.linalg.norm(arr, axis=1)
        max_norm_err = float(np.max(np.abs(norms - 1.0)))
        unit_ok = max_norm_err <= UNIT_TOL

        # B.2: All 654 block hashes
        blocks = pub_run["blocks"]
        block_count_ok = len(blocks) == EXPECTED_BLOCKS
        block_mismatches = 0
        block_key_mismatches = 0
        block_row_mismatches = 0
        for start in range(0, EXPECTED_ELIGIBLE_ROWS, BLOCK_SIZE):
            end = min(start + BLOCK_SIZE, EXPECTED_ELIGIBLE_ROWS)
            key = f"block-{start:03d}.npy"
            if key not in blocks:
                block_key_mismatches += 1
                continue
            blk = blocks[key]
            if blk["rows"] != (end - start):
                block_row_mismatches += 1
            buf = io.BytesIO()
            np.save(buf, arr[start:end], allow_pickle=False)
            if sha256_bytes(buf.getvalue()) != blk["sha256"]:
                block_mismatches += 1
        blocks_ok = block_count_ok and block_key_mismatches == 0 and block_row_mismatches == 0 and block_mismatches == 0

        # B.4: Row order and ids_sha256 / texts_sha256
        row_ids = json.loads(ids_path.read_text(encoding="utf-8"))
        row_order_ok = row_ids == expected_ordered_ids
        ids_canonical_match = expected_ids_sha == pub_run["ids_sha256"] == ids_file_sha
        texts_canonical_match = expected_texts_sha == pub_run["texts_sha256"]

        # B.5: Environment, uv.lock, source_commit, dtypes, truncation, settings
        p2_report_sha = sha256_file(worktree / "outputs/followup/P2-L4/report.json")
        env_match_p2 = pub_run["environment"] == p2_report["environment"]
        uv_lock_match_p2 = pub_run["input_sha256"]["uv.lock"] == p2_report["input_sha256"]["uv.lock"]
        uv_lock_match_worktree = pub_run["input_sha256"]["uv.lock"] == worktree_uv_lock_sha
        zip_hash_match_run = pub_run["input_sha256"]["data/followup/wos/WebOfScience.zip"] == zip_sha
        e8_hash_match_run = pub_run["input_sha256"]["outputs/followup/E8/rows.csv"] == e8_rows_sha
        ref_sha_match_p2 = pub_run["reference_sha256"] == p2_report_sha
        single_clean_session = (
            len(pub_run["sessions"]) == 1
            and pub_run["sessions"][0]["blocks_encoded"] == EXPECTED_BLOCKS
            and pub_run["sessions"][0]["blocks_verified_and_reused"] == 0
        )
        commit_ok = (
            pub_run["source_commit"].startswith(EXPECTED_SOURCE_COMMIT_PREFIX)
            and pub_run["source_commit"] == enc_run["encoding_commit"]
        )

        # Check measured_dtypes across all sessions
        non_fp32_dtypes: list[str] = []
        measured_dtypes_summary: list[dict[str, Any]] = []
        for s_idx, sess in enumerate(pub_run["sessions"]):
            md = sess["measured_dtypes"]
            measured_dtypes_summary.append(md)
            for category, dtype_counts in md.items():
                for dtype_name, cnt in dtype_counts.items():
                    if cnt > 0 and dtype_name != "torch.float32":
                        non_fp32_dtypes.append(f"session[{s_idx}].{category}.{dtype_name}={cnt}")
        dtypes_fp32_only = len(non_fp32_dtypes) == 0

        # Check truncation & settings against protocol.md
        max_tokens = pub_run["max_tokens"]
        no_truncation = max_tokens <= spec["max_length"] and int(sum_row["max_tokens"]) == max_tokens
        settings = pub_run["settings"]
        settings_ok = (
            settings["model"] == spec["model"]
            and settings["revision"] == spec["revision"]
            and settings["dimension"] == spec["dimension"]
            and settings["pooling"] == spec["pooling"]
            and settings["padding_side"] == spec["padding_side"]
            and settings["max_length"] == spec["max_length"]
            and settings["batch_rows"] == 8
            and settings["block_rows"] == 32
            and settings["inference_dtype"] == "float32"
            and settings["tf32"] is False
            and settings["autocast"] is False
        )
        summary_meta_ok = (
            int(sum_row["rows"]) == EXPECTED_ELIGIBLE_ROWS
            and int(sum_row["dimension"]) == spec["dimension"]
            and pub_run["rows"] == EXPECTED_ELIGIBLE_ROWS
        )

        model_pass = all(
            [
                vec_sha_match_run,
                vec_sha_match_sum,
                ids_sha_match_run,
                local_equals_pub,
                dtype_ok,
                shape_ok,
                finite_ok,
                unit_ok,
                blocks_ok,
                row_order_ok,
                ids_canonical_match,
                texts_canonical_match,
                env_match_p2,
                uv_lock_match_p2,
                uv_lock_match_worktree,
                zip_hash_match_run,
                e8_hash_match_run,
                ref_sha_match_p2,
                single_clean_session,
                commit_ok,
                dtypes_fp32_only,
                no_truncation,
                settings_ok,
                summary_meta_ok,
            ]
        )
        all_pass = all_pass and model_pass

        per_model[model_key] = {
            "pass": model_pass,
            "vectors_sha256": vec_sha,
            "row_ids_sha256": ids_file_sha,
            "vec_sha_match_run": vec_sha_match_run,
            "vec_sha_match_summary": vec_sha_match_sum,
            "ids_sha_match_run": ids_sha_match_run,
            "local_run_equals_published": local_equals_pub,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "finite": finite_ok,
            "max_norm_err": max_norm_err,
            "unit_ok": unit_ok,
            "blocks_total": len(blocks),
            "block_mismatches": block_mismatches,
            "block_key_mismatches": block_key_mismatches,
            "block_row_mismatches": block_row_mismatches,
            "row_order_ok": row_order_ok,
            "ids_canonical_match": ids_canonical_match,
            "texts_canonical_match": texts_canonical_match,
            "env_match_p2": env_match_p2,
            "uv_lock_match_p2": uv_lock_match_p2,
            "uv_lock_match_worktree": uv_lock_match_worktree,
            "zip_hash_match_run": zip_hash_match_run,
            "e8_hash_match_run": e8_hash_match_run,
            "ref_sha_match_p2": ref_sha_match_p2,
            "single_clean_session": single_clean_session,
            "source_commit": pub_run["source_commit"],
            "commit_ok": commit_ok,
            "sessions_count": len(pub_run["sessions"]),
            "measured_dtypes": measured_dtypes_summary,
            "non_fp32_dtypes": non_fp32_dtypes,
            "dtypes_fp32_only": dtypes_fp32_only,
            "max_tokens": max_tokens,
            "model_limit": spec["max_length"],
            "no_truncation": no_truncation,
            "settings_ok": settings_ok,
            "summary_meta_ok": summary_meta_ok,
        }

    return {
        "encoding_sha256sums_ok": sums_ok,
        "encoding_sha256sums_detail": sums_detail,
        "expected_ids_sha256": expected_ids_sha,
        "expected_texts_sha256": expected_texts_sha,
        "worktree_uv_lock_sha256": worktree_uv_lock_sha,
        "p2_uv_lock_sha256": p2_report["input_sha256"]["uv.lock"],
        "all_pass": all_pass,
        "models": per_model,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for Step 2 WOS encoding and predictions.")
    parser.add_argument("--worktree", type=Path, required=True, help="Path to git worktree at commit 4b44ed3.")
    parser.add_argument("--repo", type=Path, required=True, help="Path to read-only REPO containing data/followup/wos*.")
    parser.add_argument("--out-csv", type=Path, required=True, help="Path to write independent 1,500 predictions CSV before reading published file.")
    parser.add_argument("--generate-only", action="store_true", help="Only run Part A.1-A.2 and save independent predictions without reading predictions.csv.")
    parser.add_argument("--skip-part-b", action="store_true", help="Skip Part B encoding record checks.")
    args = parser.parse_args()

    worktree = args.worktree.resolve()
    repo = args.repo.resolve()

    zip_path = repo / "data/followup/wos/WebOfScience.zip"
    rows_csv = worktree / "outputs/followup/E8/rows.csv"
    calib_path = worktree / "outputs/followup/step2/wos-samples/calibration.jsonl"
    pub_pred_path = worktree / "outputs/followup/step2/predictions/predictions.csv"

    # Part A.1: Rebuild eligible corpus
    eligible_ids, eligible_texts, corpus_stats = rebuild_eligible_corpus(zip_path, rows_csv)
    tfidf_idx = {sid: i for i, sid in enumerate(eligible_ids)}
    tfidf_mat, tfidf_stats = build_tfidf(eligible_texts)

    # Load calibration bases (NEVER touches validation.jsonl)
    bases = load_calibration_bases(calib_path, set(eligible_ids))

    # Load neural vectors and align by ID
    neural_data: dict[str, tuple[dict[str, int], np.ndarray]] = {}
    for rep, model_dir in MODEL_DIR_MAP.items():
        mdir = repo / "data/followup/wos-fp32" / model_dir
        row_ids = json.loads((mdir / "row_ids.json").read_text(encoding="utf-8"))
        if len(row_ids) != EXPECTED_ELIGIBLE_ROWS or set(row_ids) != set(eligible_ids):
            raise AssertionError(f"{model_dir} row_ids do not match eligible corpus IDs")
        vecs = np.load(mdir / "vectors.npy", allow_pickle=False)
        neural_data[rep] = ({sid: i for i, sid in enumerate(row_ids)}, vecs)

    # Part A.2: Compute independent predictions and SAVE BEFORE opening predictions.csv
    indep_rows: list[dict[str, Any]] = []
    for rep in REPRESENTATIONS:
        if rep == "tfidf":
            indep_rows.extend(predict_all_for_rep(rep, bases, tfidf_idx, tfidf_mat, mode="s_plus"))
        else:
            id_to_idx, vecs = neural_data[rep]
            indep_rows.extend(predict_all_for_rep(rep, bases, id_to_idx, vecs, mode="s_plus"))

    if len(indep_rows) != 1500:
        raise AssertionError(f"Expected 1500 independent rows, got {len(indep_rows)}")

    saved_csv_sha = save_predictions_csv(indep_rows, args.out_csv)

    report: dict[str, Any] = {
        "part_a": {
            "a1_corpus": corpus_stats,
            "a1_tfidf": tfidf_stats,
            "a2_saved_independent_predictions": {
                "rows": len(indep_rows),
                "sha256": saved_csv_sha,
            },
        }
    }

    if args.generate_only:
        print(json.dumps(report, indent=2, sort_keys=False))
        return 0

    # Part A.3: Open and compare with published predictions.csv ONLY AFTER saving independent CSV
    cmp_res = compare_predictions(indep_rows, pub_pred_path)
    report["part_a"]["a3_comparison"] = cmp_res

    # Part A.4: Isolation checks (all 100 bases across all 4 neural representations)
    baseline_by_key = {(r["representation"], r["t"], r["percent"]): r for r in indep_rows}
    iso_res = run_isolation_checks(bases, neural_data, baseline_by_key)
    report["part_a"]["a4_isolation"] = iso_res

    # Part A.5: Sensitivity checks (planted errors)
    sens_res = run_sensitivity_checks(bases, tfidf_idx, tfidf_mat, neural_data, pub_pred_path)
    report["part_a"]["a5_sensitivity"] = sens_res

    if not args.skip_part_b:
        report["part_b"] = verify_encoding_record(worktree, repo, eligible_ids, eligible_texts)

    print(json.dumps(report, indent=2, sort_keys=False))

    ok = cmp_res["all_pass"]
    ok = ok and all(v["bitwise_identical"] for v in iso_res.values())
    ok = ok and all(v["detected"] for v in sens_res.values())
    if not args.skip_part_b:
        ok = ok and report["part_b"]["all_pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
