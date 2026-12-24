#!/usr/bin/env python3
"""Independent verification of Step 3 experiments 2 and 3B sample lists and predictions.

Covers Parts A (population rebuild, RNG replay, invariants, overlap.csv) and B
(independent calibration predictions with pre-comparison SHA-256 snapshot,
frozen predictions comparison, NaN isolation test, and planted defect checks).

Hard safety invariant: validation vectors are NEVER loaded into any distance,
d_w, s_plus, simulation, or prediction calculation. Validation JSONL files are
read ONLY in Part A for ID/class/overlap verification.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

REPS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
NEURAL_DIR = {"minilm": "minilm", "bge": "bge", "qwen": "qwen06b", "qwen4b": "qwen4b"}
PERCENTS = (10, 30, 50)
EXP2_CLINC_K = (2, 4, 8, 15)
EXP2_WOS_K = (2, 4, 8)
EXP3B_C = (10, 20, 40)
EXPECTED_CLEAN_SHA = "5e5ddc10a7c706256a257ba068f8cf62038f04e01b620f8a454f57fd405a0f37"
TOL_ABS = 1e-10
TOL_REL = 1e-8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(text: str) -> str:
    return " ".join(text.split()).lower()


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_clinc_population(clean_jsonl: Path) -> tuple[dict[str, dict[str, list[str]]], list[str], list[str], dict[str, tuple[str, str]]]:
    actual_sha = sha256_file(clean_jsonl)
    if actual_sha != EXPECTED_CLEAN_SHA:
        raise ValueError(f"clean.jsonl SHA-256 mismatch: {actual_sha}")
    pool: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    ids: list[str] = []
    texts: list[str] = []
    meta: dict[str, tuple[str, str]] = {}
    with clean_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rid = row["id"]
            dom = row["domain"]
            lbl = row["intent"]
            pool[dom][lbl].append(rid)
            ids.append(rid)
            texts.append(row["text"])
            meta[rid] = (dom, lbl)
    if len(ids) != 22491:
        raise ValueError(f"Expected 22491 CLINC150 rows, got {len(ids)}")
    return {d: dict(v) for d, v in pool.items()}, ids, texts, meta


def mode_min_tie(counter: Counter[int]) -> int:
    max_cnt = max(counter.values())
    return min(k for k, v in counter.items() if v == max_cnt)


def build_wos_population(
    e8_rows_csv: Path,
) -> tuple[list[int], dict[int, tuple[int, int]], dict[int, dict[int, list[str]]], dict[int, dict[int, list[str]]], dict[str, tuple[int, int]]]:
    rows: list[dict[str, int]] = []
    yl1_by_y: dict[int, Counter[int]] = defaultdict(Counter)
    yl2_by_y: dict[int, Counter[int]] = defaultdict(Counter)
    with e8_rows_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rec = {k: int(v) for k, v in r.items()}
            rows.append(rec)
            yl1_by_y[rec["y"]][rec["yl1"]] += 1
            yl2_by_y[rec["y"]][rec["yl2"]] += 1
    if len(rows) != 46985:
        raise ValueError(f"Expected 46985 E8 rows, got {len(rows)}")

    modes = {y: (mode_min_tie(yl1_by_y[y]), mode_min_tie(yl2_by_y[y])) for y in yl1_by_y}

    eligible_row_nums: list[int] = []
    by_dom_y: dict[int, dict[int, list[str]]] = defaultdict(lambda: defaultdict(list))
    meta: dict[str, tuple[int, int]] = {}
    for rec in rows:
        y = rec["y"]
        m1, m2 = modes[y]
        if rec["row"] == rec["first_row"] and rec["yl1"] == m1 and rec["yl2"] == m2 and rec["tokens"] <= 256:
            rid = f"wos-{rec['row']:05d}"
            eligible_row_nums.append(rec["row"])
            by_dom_y[m1][y].append(rid)
            meta[rid] = (m1, y)

    if len(eligible_row_nums) != 20917:
        raise ValueError(f"Expected 20917 eligible WOS rows, got {len(eligible_row_nums)}")

    def filter_quota(quota: int) -> dict[int, dict[int, list[str]]]:
        out: dict[int, dict[int, list[str]]] = {}
        for dom in sorted(by_dom_y):
            kept = {y: rids for y, rids in by_dom_y[dom].items() if len(rids) >= quota}
            if kept:
                out[dom] = kept
        return out

    pool70 = filter_quota(70)
    pool100 = filter_quota(100)
    return eligible_row_nums, modes, pool70, pool100, meta


def draw_base(
    pool: dict,
    seed: int,
    n_domains: int,
    classes_per_domain: int,
    per_class: int,
    validation_per_class: int = 60,
) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    chosen_domains = rng.sample(sorted(pool.keys()), n_domains)
    val_classes: list[dict] = []
    cal_classes: list[dict] = []
    for dom in chosen_domains:
        chosen_labels = rng.sample(sorted(pool[dom].keys()), classes_per_domain)
        for lbl in chosen_labels:
            drawn = rng.sample(pool[dom][lbl], per_class)
            val_classes.append({"domain": dom, "label": lbl, "ids": drawn[:validation_per_class]})
            cal_classes.append({"domain": dom, "label": lbl, "ids": drawn[validation_per_class:]})
    return val_classes, cal_classes


def nested_classes(classes: list[dict], n_domains: int, total_per_domain: int, k: int) -> list[dict]:
    out: list[dict] = []
    for d in range(n_domains):
        start = d * total_per_domain
        out.extend(classes[start : start + k])
    return out


def compute_overlap_metrics(val_bases: list[dict], total_per_domain: int, k: int) -> dict[str, float | int]:
    id_sets: list[set[str]] = []
    dom_sets: list[set] = []
    n_per_base = 5 * k * 60
    for b in val_bases:
        sub = nested_classes(b["classes"], 5, total_per_domain, k)
        ids = [rid for cls in sub for rid in cls["ids"]]
        if len(ids) != n_per_base:
            raise ValueError(f"Expected {n_per_base} validation IDs, got {len(ids)}")
        id_sets.append(set(ids))
        dom_sets.append({cls["domain"] for cls in sub})

    num_bases = len(id_sets)
    pair_overlaps: list[int] = []
    shared_doms: list[int] = []
    for i in range(num_bases):
        si = id_sets[i]
        di = dom_sets[i]
        for j in range(i + 1, num_bases):
            pair_overlaps.append(len(si & id_sets[j]))
            shared_doms.append(len(di & dom_sets[j]))

    mean_ov = sum(pair_overlaps) / len(pair_overlaps)
    max_ov = max(pair_overlaps)
    share = mean_ov / n_per_base
    distinct = len(set().union(*id_sets))
    mean_shared_domains = sum(shared_doms) / len(shared_doms)
    return {
        "n": n_per_base,
        "mean": mean_ov,
        "maximum": max_ov,
        "share": share,
        "distinct": distinct,
        "mean_shared_domains": mean_shared_domains,
    }


def verify_sample_pair(
    name: str,
    pool: dict,
    meta: dict,
    val_path: Path,
    cal_path: Path,
    seed_start: int,
    classes_per_domain: int,
    per_class: int,
) -> tuple[list[dict], list[dict], dict]:
    val_records = read_jsonl(val_path)
    cal_records = read_jsonl(cal_path)
    if len(val_records) != 100 or len(cal_records) != 100:
        raise ValueError(f"{name}: expected 100 bases, got val={len(val_records)} cal={len(cal_records)}")

    mismatches = 0
    invariant_errors: list[str] = []
    expected_cal_len = per_class - 60

    for t in range(100):
        seed = seed_start + t
        exp_val, exp_cal = draw_base(pool, seed, 5, classes_per_domain, per_class, 60)
        vr = val_records[t]
        cr = cal_records[t]

        if vr.get("t") != t or vr.get("seed") != seed or vr.get("classes") != exp_val:
            mismatches += 1
        if cr.get("t") != t or cr.get("seed") != seed or cr.get("classes") != exp_cal:
            mismatches += 1

        # Invariants
        v_cls = vr["classes"]
        c_cls = cr["classes"]
        if len(v_cls) != 5 * classes_per_domain or len(c_cls) != 5 * classes_per_domain:
            invariant_errors.append(f"{name} t={t}: wrong class count")
        v_order = [(c["domain"], c["label"]) for c in v_cls]
        c_order = [(c["domain"], c["label"]) for c in c_cls]
        if v_order != c_order:
            invariant_errors.append(f"{name} t={t}: class order differs between val and cal")
        if len(set(v_order)) != len(v_order):
            invariant_errors.append(f"{name} t={t}: duplicate classes")
        doms = [d for d, _ in v_order]
        if len(set(doms)) != 5:
            invariant_errors.append(f"{name} t={t}: domain count != 5")
        for g in range(5):
            chunk_doms = set(doms[g * classes_per_domain : (g + 1) * classes_per_domain])
            if len(chunk_doms) != 1:
                invariant_errors.append(f"{name} t={t}: domains not contiguous")

        seen_ids: set[str] = set()
        for vc, cc in zip(v_cls, c_cls):
            if len(vc["ids"]) != 60 or len(cc["ids"]) != expected_cal_len:
                invariant_errors.append(f"{name} t={t}: bad per-class id count")
            for rid in vc["ids"] + cc["ids"]:
                if rid in seen_ids:
                    invariant_errors.append(f"{name} t={t}: duplicate/overlapping id {rid}")
                seen_ids.add(rid)
                if rid not in meta:
                    invariant_errors.append(f"{name} t={t}: ineligible id {rid}")
                elif meta[rid] != (vc["domain"], vc["label"]):
                    invariant_errors.append(f"{name} t={t}: metadata mismatch for {rid}")

    stats = {
        "name": name,
        "bases": 100,
        "replay_mismatches": mismatches,
        "invariant_errors": len(invariant_errors),
        "first_errors": invariant_errors[:5],
    }
    return val_records, cal_records, stats


def check_overlap_csv(
    csv_path: Path,
    expected_rows: list[tuple[str, dict[str, float | int]]],
) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        actual = list(csv.DictReader(f))
    if len(actual) != len(expected_rows):
        raise ValueError(f"{csv_path.name}: row count {len(actual)} != {len(expected_rows)}")
    max_float_diff = 0.0
    mismatches = 0
    for act, (ds, exp) in zip(actual, expected_rows):
        if act["dataset"] != ds or int(act["n"]) != exp["n"]:
            mismatches += 1
        if int(act["maximum"]) != exp["maximum"] or int(act["distinct"]) != exp["distinct"]:
            mismatches += 1
        for col in ("mean", "share", "mean_shared_domains"):
            diff = abs(float(act[col]) - float(exp[col]))
            if diff > max_float_diff:
                max_float_diff = diff
            if diff > 1e-12:
                mismatches += 1
    return {
        "file": csv_path.name,
        "rows": len(actual),
        "mismatches": mismatches,
        "max_float_diff": max_float_diff,
    }


def run_part_a(worktree: Path, data_root: Path) -> dict:
    clean_jsonl = data_root / "processed" / "clean.jsonl"
    e8_rows_csv = worktree / "outputs" / "followup" / "E8" / "rows.csv"
    exp2_dir = worktree / "outputs" / "followup" / "step3" / "exp2-samples"
    exp3b_dir = worktree / "outputs" / "followup" / "step3" / "exp3b-samples"

    clinc_pool, clinc_ids, _, clinc_meta = build_clinc_population(clean_jsonl)
    elig_rows, _, wos_pool70, wos_pool100, wos_meta = build_wos_population(e8_rows_csv)

    q70_counts = [len(wos_pool70[d]) for d in sorted(wos_pool70)]
    q100_counts = [len(wos_pool100[d]) for d in sorted(wos_pool100)]
    if sum(q70_counts) != 95 or q70_counts != [15, 14, 19, 9, 11, 18, 9]:
        raise ValueError(f"Unexpected WOS quota-70 counts: {q70_counts}")
    if sum(q100_counts) != 81 or q100_counts != [15, 14, 17, 9, 11, 7, 8]:
        raise ValueError(f"Unexpected WOS quota-100 counts: {q100_counts}")

    exp2_clinc_val, _, st_e2c = verify_sample_pair(
        "exp2_clinc150",
        clinc_pool,
        clinc_meta,
        exp2_dir / "clinc150-validation.jsonl",
        exp2_dir / "clinc150-calibration.jsonl",
        600000,
        15,
        70,
    )
    exp2_wos_val, _, st_e2w = verify_sample_pair(
        "exp2_wos",
        wos_pool70,
        wos_meta,
        exp2_dir / "wos-validation.jsonl",
        exp2_dir / "wos-calibration.jsonl",
        605000,
        8,
        70,
    )
    exp3b_wos_val, _, st_e3b = verify_sample_pair(
        "exp3b_wos",
        wos_pool100,
        wos_meta,
        exp3b_dir / "validation.jsonl",
        exp3b_dir / "calibration.jsonl",
        700000,
        2,
        100,
    )

    exp2_expected_ov = [("clinc150", compute_overlap_metrics(exp2_clinc_val, 15, k)) for k in EXP2_CLINC_K] + [
        ("wos", compute_overlap_metrics(exp2_wos_val, 8, k)) for k in EXP2_WOS_K
    ]
    exp3b_expected_ov = [("wos", compute_overlap_metrics(exp3b_wos_val, 2, 2))]

    ov_e2 = check_overlap_csv(exp2_dir / "overlap.csv", exp2_expected_ov)
    ov_e3b = check_overlap_csv(exp3b_dir / "overlap.csv", exp3b_expected_ov)

    return {
        "populations": {
            "clinc150_rows": len(clinc_ids),
            "clinc150_domains": len(clinc_pool),
            "clinc150_intents": sum(len(v) for v in clinc_pool.values()),
            "wos_eligible_rows": len(elig_rows),
            "wos_quota70_y": sum(q70_counts),
            "wos_quota70_by_domain": q70_counts,
            "wos_quota100_y": sum(q100_counts),
            "wos_quota100_by_domain": q100_counts,
        },
        "replays": [st_e2c, st_e2w, st_e3b],
        "overlaps": [ov_e2, ov_e3b],
    }


def calibrate_from_vectors(
    X: np.ndarray,
    n_classes: int,
    percents: tuple[int, ...],
    target_n: int,
    use_s_minus: bool = False,
) -> tuple[float, float, dict[int, float]]:
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    N = X.shape[0]
    if N % n_classes != 0:
        raise ValueError(f"N={N} not divisible by n_classes={n_classes}")
    b = N // n_classes
    if b < 2:
        raise ValueError("Need at least 2 texts per class")

    if not np.all(np.isfinite(X)):
        raise ValueError("Non-finite values in calibration matrix")

    K = np.asarray(X @ X.T, dtype=np.float64)
    if np.max(np.abs(K - K.T)) > 1e-10:
        raise ValueError("Gram matrix not symmetric within 1e-10")
    if np.max(np.abs(np.diag(K) - 1.0)) > 1e-10:
        raise ValueError("Gram matrix diagonal not 1 within 1e-10")

    D = 1.0 - np.clip(K, -1.0, 1.0)
    np.fill_diagonal(D, 0.0)

    blocks = D.reshape(n_classes, b, n_classes, b)
    class_means = np.array([blocks[g, :, g, :].sum() / (b * (b - 1)) for g in range(n_classes)], dtype=np.float64)
    d_w = float(np.mean(class_means))

    denom = (N - 1) if use_s_minus else N
    a_vec = D.sum(axis=1) / denom
    class_vars = np.var(a_vec.reshape(n_classes, b), axis=1, ddof=1)
    s_val = float(np.sqrt(np.mean(class_vars)))
    if not math.isfinite(s_val) or s_val <= 0.0:
        raise ValueError(f"Invalid dispersion: {s_val}")

    preds: dict[int, float] = {}
    for pct in percents:
        r = pct / 100.0
        z = -d_w * math.sqrt(r / (2.0 * target_n)) / s_val
        preds[pct] = norm_cdf(z)
    return d_w, s_val, preds


def fit_tfidf(ids: list[str], texts: list[str]) -> tuple[dict[str, int], object]:
    vec = TfidfVectorizer(
        ngram_range=(1, 1),
        lowercase=True,
        stop_words=None,
        norm="l2",
        token_pattern=r"(?u)\b\w\w+\b",
        dtype=np.float64,
    )
    mat = vec.fit_transform(texts)
    norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
    if np.max(np.abs(norms - 1.0)) > 1e-10:
        raise ValueError(f"TF-IDF non-unit row detected (max err {np.max(np.abs(norms - 1.0))})")
    return {rid: i for i, rid in enumerate(ids)}, mat


def load_neural_cache(cache_dir: Path) -> tuple[dict[str, int], np.ndarray]:
    with (cache_dir / "row_ids.json").open("r", encoding="utf-8") as f:
        ids = json.load(f)
    vecs = np.load(cache_dir / "vectors.npy", mmap_mode="r")
    if vecs.dtype != np.float64 or vecs.ndim != 2 or vecs.shape[0] != len(ids):
        raise ValueError(f"Unexpected cache shape/dtype in {cache_dir}: {vecs.shape} {vecs.dtype}")
    return {rid: i for i, rid in enumerate(ids)}, vecs


def slice_rows(mat: object, indices: list[int]) -> np.ndarray:
    if isinstance(mat, np.ndarray):
        return np.asarray(mat[indices], dtype=np.float64)
    return np.asarray(mat[indices].toarray(), dtype=np.float64)


def load_wos_eligible_texts(wos_zip: Path, eligible_row_nums: list[int]) -> tuple[list[str], list[str]]:
    with zipfile.ZipFile(wos_zip, "r") as zf:
        raw_lines = zf.read("WOS46985/X.txt").decode("utf-8").splitlines()
    if len(raw_lines) != 46985:
        raise ValueError(f"Expected 46985 lines in WOS46985/X.txt, got {len(raw_lines)}")
    ids = [f"wos-{r:05d}" for r in eligible_row_nums]
    texts = [norm_text(raw_lines[r]) for r in eligible_row_nums]
    return ids, texts


def load_all_representations(worktree: Path, data_root: Path) -> tuple[dict[str, tuple[dict[str, int], object]], dict[str, tuple[dict[str, int], object]]]:
    _, clinc_ids, clinc_texts, _ = build_clinc_population(data_root / "processed" / "clean.jsonl")
    elig_rows, _, _, _, _ = build_wos_population(worktree / "outputs" / "followup" / "E8" / "rows.csv")
    wos_ids, wos_texts = load_wos_eligible_texts(data_root / "followup" / "wos" / "WebOfScience.zip", elig_rows)

    clinc_reps: dict[str, tuple[dict[str, int], object]] = {"tfidf": fit_tfidf(clinc_ids, clinc_texts)}
    wos_reps: dict[str, tuple[dict[str, int], object]] = {"tfidf": fit_tfidf(wos_ids, wos_texts)}

    for rep, dirname in NEURAL_DIR.items():
        clinc_reps[rep] = load_neural_cache(data_root / "followup" / "clinc150-fp32" / dirname)
        wos_reps[rep] = load_neural_cache(data_root / "followup" / "wos-fp32" / dirname)
    return clinc_reps, wos_reps


def generate_predictions(
    worktree: Path,
    clinc_reps: dict[str, tuple[dict[str, int], object]],
    wos_reps: dict[str, tuple[dict[str, int], object]],
) -> tuple[list[dict], list[dict]]:
    # Read ONLY calibration JSONL files. Never read validation files here.
    exp2_clinc_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp2-samples" / "clinc150-calibration.jsonl")
    exp2_wos_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp2-samples" / "wos-calibration.jsonl")
    exp3b_wos_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp3b-samples" / "calibration.jsonl")

    exp2_rows: list[dict] = []
    for ds_name, bases, total_k, ks, rep_map in (
        ("clinc150", exp2_clinc_cal, 15, EXP2_CLINC_K, clinc_reps),
        ("wos", exp2_wos_cal, 8, EXP2_WOS_K, wos_reps),
    ):
        for rep in REPS:
            id_to_idx, mat = rep_map[rep]
            for base in bases:
                t = base["t"]
                classes = base["classes"]
                fixed_cls = nested_classes(classes, 5, total_k, 2)
                fixed_idx = [id_to_idx[rid] for c in fixed_cls for rid in c["ids"]]
                X_fixed = slice_rows(mat, fixed_idx)
                for k in ks:
                    target_n = 5 * k * 60
                    # fixed
                    dw_f, sp_f, pr_f = calibrate_from_vectors(X_fixed, 10, PERCENTS, target_n)
                    for pct in PERCENTS:
                        exp2_rows.append(
                            {
                                "dataset": ds_name,
                                "n": target_n,
                                "setting": "fixed",
                                "representation": rep,
                                "t": t,
                                "percent": pct,
                                "d_w": dw_f,
                                "s_plus": sp_f,
                                "predicted": pr_f[pct],
                            }
                        )
                    # growing
                    grow_cls = nested_classes(classes, 5, total_k, k)
                    grow_idx = [id_to_idx[rid] for c in grow_cls for rid in c["ids"]]
                    X_grow = slice_rows(mat, grow_idx)
                    dw_g, sp_g, pr_g = calibrate_from_vectors(X_grow, 5 * k, PERCENTS, target_n)
                    for pct in PERCENTS:
                        exp2_rows.append(
                            {
                                "dataset": ds_name,
                                "n": target_n,
                                "setting": "growing",
                                "representation": rep,
                                "t": t,
                                "percent": pct,
                                "d_w": dw_g,
                                "s_plus": sp_g,
                                "predicted": pr_g[pct],
                            }
                        )

    exp3b_rows: list[dict] = []
    for rep in REPS:
        id_to_idx, mat = wos_reps[rep]
        for base in exp3b_wos_cal:
            t = base["t"]
            classes = base["classes"]
            for c_val in EXP3B_C:
                cal_idx = [id_to_idx[rid] for cls in classes for rid in cls["ids"][:c_val]]
                X_cal = slice_rows(mat, cal_idx)
                dw, sp, pr = calibrate_from_vectors(X_cal, 10, PERCENTS, 600)
                for pct in PERCENTS:
                    exp3b_rows.append(
                        {
                            "c": c_val,
                            "representation": rep,
                            "t": t,
                            "percent": pct,
                            "d_w": dw,
                            "s_plus": sp,
                            "predicted": pr[pct],
                        }
                    )

    if len(exp2_rows) != 21000:
        raise ValueError(f"Expected 21000 exp2 rows, got {len(exp2_rows)}")
    if len(exp3b_rows) != 4500:
        raise ValueError(f"Expected 4500 exp3b rows, got {len(exp3b_rows)}")
    return exp2_rows, exp3b_rows


def write_snapshot(snapshot_dir: Path, exp2_rows: list[dict], exp3b_rows: list[dict]) -> dict[str, str]:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    e2_path = snapshot_dir / "independent_exp2_predictions.csv"
    e3b_path = snapshot_dir / "independent_exp3b_predictions.csv"
    e2_fields = ["dataset", "n", "setting", "representation", "t", "percent", "d_w", "s_plus", "predicted"]
    e3b_fields = ["c", "representation", "t", "percent", "d_w", "s_plus", "predicted"]

    with e2_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=e2_fields)
        w.writeheader()
        for r in exp2_rows:
            w.writerow({k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in e2_fields})
    with e3b_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=e3b_fields)
        w.writeheader()
        for r in exp3b_rows:
            w.writerow({k: (repr(r[k]) if isinstance(r[k], float) else r[k]) for k in e3b_fields})

    hashes = {
        "exp2_snapshot_sha256": sha256_file(e2_path),
        "exp3b_snapshot_sha256": sha256_file(e3b_path),
    }
    (snapshot_dir / "snapshot_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    return hashes


def load_snapshot(snapshot_dir: Path) -> tuple[list[dict], list[dict], dict[str, str]]:
    e2_path = snapshot_dir / "independent_exp2_predictions.csv"
    e3b_path = snapshot_dir / "independent_exp3b_predictions.csv"
    expected_hashes = json.loads((snapshot_dir / "snapshot_sha256.json").read_text(encoding="utf-8"))
    if sha256_file(e2_path) != expected_hashes["exp2_snapshot_sha256"]:
        raise ValueError("exp2 snapshot SHA-256 changed since generation")
    if sha256_file(e3b_path) != expected_hashes["exp3b_snapshot_sha256"]:
        raise ValueError("exp3b snapshot SHA-256 changed since generation")

    exp2_rows = []
    with e2_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            exp2_rows.append(
                {
                    "dataset": r["dataset"],
                    "n": int(r["n"]),
                    "setting": r["setting"],
                    "representation": r["representation"],
                    "t": int(r["t"]),
                    "percent": int(r["percent"]),
                    "d_w": float(r["d_w"]),
                    "s_plus": float(r["s_plus"]),
                    "predicted": float(r["predicted"]),
                }
            )
    exp3b_rows = []
    with e3b_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            exp3b_rows.append(
                {
                    "c": int(r["c"]),
                    "representation": r["representation"],
                    "t": int(r["t"]),
                    "percent": int(r["percent"]),
                    "d_w": float(r["d_w"]),
                    "s_plus": float(r["s_plus"]),
                    "predicted": float(r["predicted"]),
                }
            )
    return exp2_rows, exp3b_rows, expected_hashes


def detect_key_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str:
    for c in candidates:
        if c in fieldnames:
            return c
    raise ValueError(f"None of {candidates} found in columns {fieldnames}")


def compare_predictions_csv(
    label: str,
    frozen_csv: Path,
    own_rows: list[dict],
    is_exp2: bool,
) -> dict:
    with frozen_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        cols = list(reader.fieldnames or [])
        frozen_raw = list(reader)

    if is_exp2:
        ds_col = detect_key_column(cols, ("dataset",))
        n_col = detect_key_column(cols, ("n",))
        set_col = detect_key_column(cols, ("setting", "calibration"))
        rep_col = detect_key_column(cols, ("representation",))
        t_col = detect_key_column(cols, ("t", "base"))
        pct_col = detect_key_column(cols, ("percent",))

        def frozen_key(r: dict) -> tuple:
            return (r[ds_col], int(r[n_col]), r[set_col], r[rep_col], int(r[t_col]), int(r[pct_col]))

        def own_key(r: dict) -> tuple:
            return (r["dataset"], r["n"], r["setting"], r["representation"], r["t"], r["percent"])
    else:
        ds_col = detect_key_column(cols, ("dataset",)) if "dataset" in cols else None
        n_col = detect_key_column(cols, ("n",)) if "n" in cols else None
        c_col = detect_key_column(cols, ("c", "per_class", "calibration_per_class"))
        rep_col = detect_key_column(cols, ("representation",))
        t_col = detect_key_column(cols, ("t", "base"))
        pct_col = detect_key_column(cols, ("percent",))

        def frozen_key(r: dict) -> tuple:
            ds_val = r[ds_col] if ds_col else "wos"
            n_val = int(r[n_col]) if n_col else 600
            return (ds_val, n_val, int(r[c_col]), r[rep_col], int(r[t_col]), int(r[pct_col]))

        def own_key(r: dict) -> tuple:
            return ("wos", 600, r["c"], r["representation"], r["t"], r["percent"])

    own_map = {own_key(r): r for r in own_rows}
    frozen_keys = [frozen_key(r) for r in frozen_raw]
    frozen_map = {k: r for k, r in zip(frozen_keys, frozen_raw)}

    duplicate_frozen_keys = len(frozen_keys) - len(frozen_map)
    missing_in_frozen = sorted(set(own_map) - set(frozen_map))
    extra_in_frozen = sorted(set(frozen_map) - set(own_map))
    exact_order_match = frozen_keys == [own_key(r) for r in own_rows]

    max_diff = {col: 0.0 for col in ("d_w", "s_plus", "predicted")}
    max_tol_ratio = {col: 0.0 for col in ("d_w", "s_plus", "predicted")}
    exceed_count = {col: 0 for col in ("d_w", "s_plus", "predicted")}

    for k, own_r in own_map.items():
        fr = frozen_map.get(k)
        if fr is None:
            continue
        for col in ("d_w", "s_plus", "predicted"):
            a = own_r[col]
            b = float(fr[col])
            diff = abs(a - b)
            tol = TOL_ABS + TOL_REL * abs(b)
            if diff > max_diff[col]:
                max_diff[col] = diff
            if diff / tol > max_tol_ratio[col]:
                max_tol_ratio[col] = diff / tol
            if diff > tol:
                exceed_count[col] += 1

    extra: dict = {}
    if is_exp2:
        # Check fixed == growing at n=600 in both own and frozen
        fg_own_max = 0.0
        fg_frozen_max = 0.0
        fg_pairs = 0
        for ds in ("clinc150", "wos"):
            for rep in REPS:
                for t in range(100):
                    for pct in PERCENTS:
                        kf = (ds, 600, "fixed", rep, t, pct)
                        kg = (ds, 600, "growing", rep, t, pct)
                        fg_pairs += 1
                        for col in ("d_w", "s_plus", "predicted"):
                            fg_own_max = max(fg_own_max, abs(own_map[kf][col] - own_map[kg][col]))
                            if kf in frozen_map and kg in frozen_map:
                                fg_frozen_max = max(
                                    fg_frozen_max,
                                    abs(float(frozen_map[kf][col]) - float(frozen_map[kg][col])),
                                )
        extra["fixed_vs_growing_n600_pairs"] = fg_pairs
        extra["fixed_vs_growing_n600_own_max_diff"] = fg_own_max
        extra["fixed_vs_growing_n600_frozen_max_diff"] = fg_frozen_max

    return {
        "label": label,
        "frozen_columns": cols,
        "frozen_row_count": len(frozen_raw),
        "own_row_count": len(own_rows),
        "duplicate_frozen_keys": duplicate_frozen_keys,
        "missing_in_frozen": len(missing_in_frozen),
        "extra_in_frozen": len(extra_in_frozen),
        "exact_order_match_with_own_default_order": exact_order_match,
        "first_3_frozen_keys": [str(k) for k in frozen_keys[:3]],
        "max_abs_diff": max_diff,
        "max_diff_over_tol": max_tol_ratio,
        "exceed_tolerance_count": exceed_count,
        **extra,
    }


def run_isolation_check(
    worktree: Path,
    clinc_reps: dict[str, tuple[dict[str, int], object]],
    wos_reps: dict[str, tuple[dict[str, int], object]],
    reps_to_check: tuple[str, ...] = ("minilm", "bge"),
) -> dict:
    exp2_clinc_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp2-samples" / "clinc150-calibration.jsonl")
    exp2_wos_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp2-samples" / "wos-calibration.jsonl")
    exp3b_wos_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp3b-samples" / "calibration.jsonl")

    checks_done = 0
    bitwise_mismatches = 0

    for rep in reps_to_check:
        # CLINC150 exp2
        id_to_idx, mat = clinc_reps[rep]
        nan_buf = np.full(mat.shape, np.nan, dtype=np.float64)
        for base in exp2_clinc_cal:
            all_cal_idx = [id_to_idx[rid] for c in base["classes"] for rid in c["ids"]]
            nan_buf[all_cal_idx] = mat[all_cal_idx]
            # Confirm all outside rows are NaN
            if int(np.isnan(nan_buf[:, 0]).sum()) != mat.shape[0] - len(set(all_cal_idx)):
                raise RuntimeError("NaN isolation buffer count mismatch")
            for k in EXP2_CLINC_K:
                target_n = 5 * k * 60
                for setting, use_k in (("fixed", 2), ("growing", k)):
                    sub = nested_classes(base["classes"], 5, 15, use_k)
                    idx = [id_to_idx[rid] for c in sub for rid in c["ids"]]
                    r_norm = calibrate_from_vectors(slice_rows(mat, idx), 5 * use_k, PERCENTS, target_n)
                    r_iso = calibrate_from_vectors(slice_rows(nan_buf, idx), 5 * use_k, PERCENTS, target_n)
                    checks_done += 1
                    if r_norm != r_iso:
                        bitwise_mismatches += 1
            nan_buf[all_cal_idx] = np.nan

        # WOS exp2 + exp3b
        id_to_idx_w, mat_w = wos_reps[rep]
        nan_buf_w = np.full(mat_w.shape, np.nan, dtype=np.float64)
        for base in exp2_wos_cal:
            all_cal_idx = [id_to_idx_w[rid] for c in base["classes"] for rid in c["ids"]]
            nan_buf_w[all_cal_idx] = mat_w[all_cal_idx]
            if int(np.isnan(nan_buf_w[:, 0]).sum()) != mat_w.shape[0] - len(set(all_cal_idx)):
                raise RuntimeError("NaN isolation buffer count mismatch (WOS exp2)")
            for k in EXP2_WOS_K:
                target_n = 5 * k * 60
                for setting, use_k in (("fixed", 2), ("growing", k)):
                    sub = nested_classes(base["classes"], 5, 8, use_k)
                    idx = [id_to_idx_w[rid] for c in sub for rid in c["ids"]]
                    r_norm = calibrate_from_vectors(slice_rows(mat_w, idx), 5 * use_k, PERCENTS, target_n)
                    r_iso = calibrate_from_vectors(slice_rows(nan_buf_w, idx), 5 * use_k, PERCENTS, target_n)
                    checks_done += 1
                    if r_norm != r_iso:
                        bitwise_mismatches += 1
            nan_buf_w[all_cal_idx] = np.nan

        for base in exp3b_wos_cal:
            all_cal_idx = [id_to_idx_w[rid] for c in base["classes"] for rid in c["ids"]]
            nan_buf_w[all_cal_idx] = mat_w[all_cal_idx]
            if int(np.isnan(nan_buf_w[:, 0]).sum()) != mat_w.shape[0] - len(set(all_cal_idx)):
                raise RuntimeError("NaN isolation buffer count mismatch (WOS exp3b)")
            for c_val in EXP3B_C:
                idx = [id_to_idx_w[rid] for cls in base["classes"] for rid in cls["ids"][:c_val]]
                r_norm = calibrate_from_vectors(slice_rows(mat_w, idx), 10, PERCENTS, 600)
                r_iso = calibrate_from_vectors(slice_rows(nan_buf_w, idx), 10, PERCENTS, 600)
                checks_done += 1
                if r_norm != r_iso:
                    bitwise_mismatches += 1
            nan_buf_w[all_cal_idx] = np.nan

    return {
        "representations": list(reps_to_check),
        "datasets": ["clinc150 (exp2)", "wos (exp2)", "wos (exp3b)"],
        "bases_per_dataset": 100,
        "total_calibrations_checked": checks_done,
        "bitwise_mismatches": bitwise_mismatches,
    }


def run_planted_defects(
    worktree: Path,
    data_root: Path,
    clinc_reps: dict[str, tuple[dict[str, int], object]],
    wos_reps: dict[str, tuple[dict[str, int], object]],
) -> list[dict]:
    results: list[dict] = []
    clinc_pool, _, _, _ = build_clinc_population(data_root / "processed" / "clean.jsonl")
    exp2_clinc_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp2-samples" / "clinc150-calibration.jsonl")
    exp3b_wos_cal = read_jsonl(worktree / "outputs" / "followup" / "step3" / "exp3b-samples" / "calibration.jsonl")

    # 1. Wrong seed
    _, bad_cal = draw_base(clinc_pool, 600001, 5, 15, 70, 60)
    caught_seed = bad_cal != exp2_clinc_cal[0]["classes"]
    results.append({"defect": "wrong_seed (600001 vs 600000 on exp2 clinc t=0)", "caught": caught_seed})

    # 2. One swapped calibration ID (swap first ID of class 0 with first ID of class 1 in base t=0)
    id_to_idx, mat = clinc_reps["minilm"]
    base0_sub = nested_classes(exp2_clinc_cal[0]["classes"], 5, 15, 2)
    good_idx = [id_to_idx[rid] for c in base0_sub for rid in c["ids"]]
    bad_idx = list(good_idx)
    bad_idx[0], bad_idx[10] = bad_idx[10], bad_idx[0]
    dw_g, sp_g, pr_g = calibrate_from_vectors(slice_rows(mat, good_idx), 10, PERCENTS, 600)
    dw_b, sp_b, pr_b = calibrate_from_vectors(slice_rows(mat, bad_idx), 10, PERCENTS, 600)
    diff_swap = max(abs(dw_g - dw_b), abs(sp_g - sp_b), abs(pr_g[30] - pr_b[30]))
    results.append(
        {
            "defect": "one_swapped_calibration_id (exp2 clinc minilm t=0 n=600)",
            "caught": diff_swap > TOL_ABS + TOL_REL * abs(dw_g),
            "max_diff": diff_swap,
        }
    )

    # 3. Last instead of first c texts (exp3b wos minilm t=0 c=10)
    id_to_idx_w, mat_w = wos_reps["minilm"]
    b0_3b = exp3b_wos_cal[0]["classes"]
    first_idx = [id_to_idx_w[rid] for cls in b0_3b for rid in cls["ids"][:10]]
    last_idx = [id_to_idx_w[rid] for cls in b0_3b for rid in cls["ids"][-10:]]
    dw_f, sp_f, pr_f = calibrate_from_vectors(slice_rows(mat_w, first_idx), 10, PERCENTS, 600)
    dw_l, sp_l, pr_l = calibrate_from_vectors(slice_rows(mat_w, last_idx), 10, PERCENTS, 600)
    diff_last = max(abs(dw_f - dw_l), abs(sp_f - sp_l), abs(pr_f[30] - pr_l[30]))
    results.append(
        {
            "defect": "last_instead_of_first_c (exp3b wos minilm t=0 c=10)",
            "caught": diff_last > TOL_ABS + TOL_REL * abs(pr_f[30]),
            "max_diff": diff_last,
        }
    )

    # 4. (N-1)/N omitted (s_minus instead of s_plus)
    dw_m, sp_m, pr_m = calibrate_from_vectors(slice_rows(mat, good_idx), 10, PERCENTS, 600, use_s_minus=True)
    diff_denom = max(abs(sp_g - sp_m), abs(pr_g[30] - pr_m[30]))
    results.append(
        {
            "defect": "(N-1)/N_omitted (s_minus vs s_plus on exp2 clinc minilm t=0 n=600)",
            "caught": diff_denom > TOL_ABS + TOL_REL * abs(sp_g),
            "s_plus_diff": abs(sp_g - sp_m),
            "pred_30_diff": abs(pr_g[30] - pr_m[30]),
        }
    )

    # 5. Wrong target n (n=1200 instead of n=600)
    _, _, pr_n = calibrate_from_vectors(slice_rows(mat, good_idx), 10, PERCENTS, 1200)
    diff_n = max(abs(pr_g[p] - pr_n[p]) for p in PERCENTS)
    results.append(
        {
            "defect": "wrong_target_n (1200 vs 600 on exp2 clinc minilm t=0)",
            "caught": diff_n > TOL_ABS + TOL_REL * abs(pr_g[30]),
            "max_pred_diff": diff_n,
        }
    )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent verifier for Step 3 exp2 & exp3b lists and predictions.")
    parser.add_argument("--worktree", type=Path, default=Path("."), help="Path to repo/worktree root.")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to read-only data/ directory.")
    parser.add_argument("--snapshot-dir", type=Path, required=True, help="Directory to store/read pre-comparison prediction snapshots.")
    parser.add_argument("--mode", choices=("generate", "compare", "all"), default="all", help="Execution stage.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    output: dict = {"mode": args.mode}

    if args.mode in ("generate", "all"):
        output["part_a"] = run_part_a(args.worktree, args.data_root)
        clinc_reps, wos_reps = load_all_representations(args.worktree, args.data_root)
        exp2_rows, exp3b_rows = generate_predictions(args.worktree, clinc_reps, wos_reps)
        # Snapshot & hash BEFORE ever opening frozen predictions.csv
        output["part_b_snapshot"] = write_snapshot(args.snapshot_dir, exp2_rows, exp3b_rows)
        if args.mode == "all":
            e2_cmp = compare_predictions_csv(
                "exp2",
                args.worktree / "outputs" / "followup" / "step3" / "exp2-predictions" / "predictions.csv",
                exp2_rows,
                is_exp2=True,
            )
            e3b_cmp = compare_predictions_csv(
                "exp3b",
                args.worktree / "outputs" / "followup" / "step3" / "exp3b-predictions" / "predictions.csv",
                exp3b_rows,
                is_exp2=False,
            )
            output["part_b_compare"] = [e2_cmp, e3b_cmp]
            output["part_b_isolation"] = run_isolation_check(args.worktree, clinc_reps, wos_reps)
            output["part_b_defects"] = run_planted_defects(args.worktree, args.data_root, clinc_reps, wos_reps)
    elif args.mode == "compare":
        exp2_rows, exp3b_rows, snap_hashes = load_snapshot(args.snapshot_dir)
        output["part_b_snapshot_verified"] = snap_hashes
        e2_cmp = compare_predictions_csv(
            "exp2",
            args.worktree / "outputs" / "followup" / "step3" / "exp2-predictions" / "predictions.csv",
            exp2_rows,
            is_exp2=True,
        )
        e3b_cmp = compare_predictions_csv(
            "exp3b",
            args.worktree / "outputs" / "followup" / "step3" / "exp3b-predictions" / "predictions.csv",
            exp3b_rows,
            is_exp2=False,
        )
        output["part_b_compare"] = [e2_cmp, e3b_cmp]
        clinc_reps, wos_reps = load_all_representations(args.worktree, args.data_root)
        output["part_b_isolation"] = run_isolation_check(args.worktree, clinc_reps, wos_reps)
        output["part_b_defects"] = run_planted_defects(args.worktree, args.data_root, clinc_reps, wos_reps)

    output["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(output, indent=2))

    # Non-zero exit if any check failed
    if "part_a" in output:
        if any(r["replay_mismatches"] or r["invariant_errors"] for r in output["part_a"]["replays"]):
            return 1
        if any(o["mismatches"] for o in output["part_a"]["overlaps"]):
            return 1
    if "part_b_compare" in output:
        for c in output["part_b_compare"]:
            if c["duplicate_frozen_keys"] or c["missing_in_frozen"] or c["extra_in_frozen"]:
                return 1
            if any(v > 0 for v in c["exceed_tolerance_count"].values()):
                return 1
    if "part_b_isolation" in output and output["part_b_isolation"]["bitwise_mismatches"] > 0:
        return 1
    if "part_b_defects" in output and not all(d["caught"] for d in output["part_b_defects"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
