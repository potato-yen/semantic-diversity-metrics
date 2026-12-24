#!/usr/bin/env python3
"""Independent verification of Step 3 Experiments 2 and 3B official scoring run.

Self-contained verifier with two phases:
  1. --mode compute: Blindly recomputes all 12,000 cells (10,000 draws each)
     and validation parameters (d_w, s_plus) from raw/cached vectors, samples,
     and predictions only, using the norm-of-weighted-sum scoring route:
         pairwise(w) = (n - ||sum_i w_i x_i||^2 / n) / (n - 1)
     Saves per-level checkpoints and final snapshot (.npz) and prints SHA-256.
     Never opens exp2-results/ or exp3b-results/.
  2. --mode verify: Loads a saved blind snapshot, compares all items A-G
     against official exp2-results/ and exp3b-results/, and runs planted
     defect checks (item H).
  3. --mode all: Runs compute then verify.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import binom
from sklearn.feature_extraction.text import TfidfVectorizer

REPS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
REP_I = {r: i for i, r in enumerate(REPS)}
DENSE_FOLDERS = {"minilm": "minilm", "bge": "bge", "qwen": "qwen06b", "qwen4b": "qwen4b"}
PERCENTS = (10, 30, 50)
PCT_I = {p: i for i, p in enumerate(PERCENTS)}
M_PER_CLASS = (6, 18, 30)
B_VAL = 60
DRAWS = 10000
BATCH = 500
PAIR_ATOL = 1e-10
PAIR_RTOL = 1e-8
FAMILIES = (
    ("none", ()),
    ("tfidf", (0,)),
    ("minilm", (1,)),
    ("bge", (2,)),
    ("qwen", (3, 4)),
)
N_LIST = {"clinc150": [600, 1200, 2400, 4500], "wos": [600, 1200, 2400]}
N_MAP = {ds: {n: i for i, n in enumerate(ns)} for ds, ns in N_LIST.items()}
BOOT_SEED = {"clinc150": 680000, "wos": 680001, "exp3b": 780001}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def own_percentile(values: np.ndarray, q: float) -> float:
    """Linear-interpolation percentile implemented directly."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = arr.size
    if n == 0:
        raise ValueError("empty array")
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(arr[lo])
    frac = pos - lo
    return float(arr[lo] * (1.0 - frac) + arr[hi] * frac)


def bootstrap_ci(base_values: np.ndarray, seed: int, resamples: int = 10000) -> tuple[float, float, float]:
    vals = np.asarray(base_values, dtype=np.float64)
    n_bases = vals.shape[0]
    idx = np.random.default_rng(seed).integers(0, n_bases, size=(resamples, 1, n_bases))
    means = vals[idx].mean(axis=2).ravel()
    return float(vals.mean()), own_percentile(means, 2.5), own_percentile(means, 97.5)


def ci_verdict(lo: float, hi: float) -> str:
    if hi < 0.0:
        return "better"
    if lo > 0.0:
        return "worse"
    return "unclear"


def exact_binom_mad_pp(p: float, draws: int = DRAWS) -> float:
    """Exact E[|K/draws - p|] in percentage points for K ~ Binomial(draws, p)."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    m = int(math.floor(draws * p)) + 1
    return 100.0 * (2.0 * m * (1.0 - p) * float(binom.pmf(m, draws, p))) / draws


def load_clinc150_vectors(repo: Path):
    ids, texts = [], []
    with (repo / "data/processed/clean.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            ids.append(o["id"])
            texts.append(o["text"])
    if len(ids) != 22491:
        raise ValueError(f"Expected 22491 CLINC150 rows, got {len(ids)}")
    vec = TfidfVectorizer(
        ngram_range=(1, 1), lowercase=True, stop_words=None,
        norm="l2", token_pattern=r"(?u)\b\w\w+\b", dtype=np.float64,
    )
    tfidf_mat = vec.fit_transform(texts).tocsr()
    del texts
    norms = np.sqrt(np.asarray(tfidf_mat.power(2).sum(axis=1)).ravel())
    if not np.all(np.isfinite(norms)) or np.max(np.abs(norms - 1.0)) > 1e-10:
        raise ValueError("Invalid CLINC150 TF-IDF norms")
    dense = {}
    for rep, folder in DENSE_FOLDERS.items():
        d = repo / "data/followup/clinc150-fp32" / folder
        rids = json.loads((d / "row_ids.json").read_text(encoding="utf-8"))
        arr = np.load(d / "vectors.npy")
        if arr.dtype != np.float64 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid array in CLINC150 {rep}")
        if np.max(np.abs(np.linalg.norm(arr, axis=1) - 1.0)) > 1e-10:
            raise ValueError(f"Non-unit norms in CLINC150 {rep}")
        dense[rep] = ({i: k for k, i in enumerate(rids)}, arr)
    return ({i: k for k, i in enumerate(ids)}, tfidf_mat), dense


def load_wos_vectors(repo: Path):
    with (repo / "outputs/followup/E8/rows.csv").open("r", encoding="utf-8") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    yl1_c: dict[int, Counter] = defaultdict(Counter)
    yl2_c: dict[int, Counter] = defaultdict(Counter)
    for r in rows:
        yl1_c[r["y"]][r["yl1"]] += 1
        yl2_c[r["y"]][r["yl2"]] += 1
    yl1_m = {y: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for y, c in yl1_c.items()}
    yl2_m = {y: min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0] for y, c in yl2_c.items()}
    elig = [
        r["row"] for r in rows
        if r["first_row"] == r["row"]
        and r["yl1"] == yl1_m[r["y"]]
        and r["yl2"] == yl2_m[r["y"]]
        and r["tokens"] <= 256
    ]
    if len(elig) != 20917:
        raise ValueError(f"Expected 20917 eligible WOS rows, got {len(elig)}")
    wos_ids = [f"wos-{i:05d}" for i in elig]
    with zipfile.ZipFile(repo / "data/followup/wos/WebOfScience.zip") as zf:
        raw_lines = zf.read("WOS46985/X.txt").decode("utf-8").splitlines()
    texts = [" ".join(raw_lines[i].split()).lower() for i in elig]
    del raw_lines
    vec = TfidfVectorizer(
        ngram_range=(1, 1), lowercase=True, stop_words=None,
        norm="l2", token_pattern=r"(?u)\b\w\w+\b", dtype=np.float64,
    )
    tfidf_mat = vec.fit_transform(texts).tocsr()
    del texts
    norms = np.sqrt(np.asarray(tfidf_mat.power(2).sum(axis=1)).ravel())
    if not np.all(np.isfinite(norms)) or np.max(np.abs(norms - 1.0)) > 1e-10:
        raise ValueError("Invalid WOS TF-IDF norms")
    dense = {}
    for rep, folder in DENSE_FOLDERS.items():
        d = repo / "data/followup/wos-fp32" / folder
        rids = json.loads((d / "row_ids.json").read_text(encoding="utf-8"))
        arr = np.load(d / "vectors.npy")
        if arr.dtype != np.float64 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid array in WOS {rep}")
        if np.max(np.abs(np.linalg.norm(arr, axis=1) - 1.0)) > 1e-10:
            raise ValueError(f"Non-unit norms in WOS {rep}")
        dense[rep] = ({i: k for k, i in enumerate(rids)}, arr)
    return ({i: k for k, i in enumerate(wos_ids)}, tfidf_mat), dense


def nested_classes(classes: list[dict], domains: int, total: int, k: int) -> list[dict]:
    out = []
    for d in range(domains):
        out.extend(classes[d * total : d * total + k])
    return out


def validation_params_and_clean(X, G: int, b: int, is_sparse: bool) -> tuple[float, float, float]:
    n = G * b
    dw_acc = 0.0
    for g in range(G):
        Xg = X[g * b : (g + 1) * b]
        Kg = (Xg @ Xg.T).toarray() if is_sparse else (Xg @ Xg.T)
        Dg = 1.0 - np.clip(Kg, -1.0, 1.0)
        np.fill_diagonal(Dg, 0.0)
        dw_acc += float(Dg.sum()) / (b * (b - 1))
    d_w = dw_acc / G
    S0 = np.asarray(X.sum(axis=0)).ravel()
    a_plus = (1.0 - np.asarray(X @ S0).ravel() / n).reshape(G, b)
    s_plus = float(np.sqrt(np.mean(np.var(a_plus, axis=1, ddof=1))))
    clean = (n - float(np.dot(S0, S0)) / n) / (n - 1)
    return d_w, s_plus, clean


def score_base_level(
    t: int, base_obj: dict, total_per_domain: int, level_idx: int, k: int,
    seed_base: int, levels_count: int, tfidf_pack, dense_packs: dict,
):
    cls_list = nested_classes(base_obj["classes"], 5, total_per_domain, k)
    G = 5 * k
    n = G * B_VAL
    ids = [i for c in cls_list for i in c["ids"]]

    tfidf_idx, tfidf_mat = tfidf_pack
    X_tf = tfidf_mat[[tfidf_idx[i] for i in ids]]
    active = np.nonzero(np.diff(X_tf.tocsc().indptr))[0]
    X_tf_act = X_tf[:, active].tocsr()
    X_tf_T = X_tf_act.T.tocsr()

    X_dense = {
        rep: np.ascontiguousarray(dense_packs[rep][1][[dense_packs[rep][0][i] for i in ids]])
        for rep in ("minilm", "bge", "qwen", "qwen4b")
    }

    dw_arr = np.empty(5, dtype=np.float64)
    sp_arr = np.empty(5, dtype=np.float64)
    clean_arr = np.empty(5, dtype=np.float64)
    tol_arr = np.empty(5, dtype=np.float64)
    dw_arr[0], sp_arr[0], clean_arr[0] = validation_params_and_clean(X_tf_act, G, B_VAL, True)
    tol_arr[0] = PAIR_ATOL + PAIR_RTOL * abs(clean_arr[0])
    for ri, rep in enumerate(("minilm", "bge", "qwen", "qwen4b"), start=1):
        dw_arr[ri], sp_arr[ri], clean_arr[ri] = validation_params_and_clean(X_dense[rep], G, B_VAL, False)
        tol_arr[ri] = PAIR_ATOL + PAIR_RTOL * abs(clean_arr[ri])

    rises = np.zeros((5, 3), dtype=np.int32)
    ties = np.zeros((5, 3), dtype=np.int32)
    falls = np.zeros((5, 3), dtype=np.int32)
    min_rise_margin = np.full((5, 3), np.inf, dtype=np.float64)
    min_fall_margin = np.full((5, 3), np.inf, dtype=np.float64)

    cls_off = (np.arange(G) * B_VAL)[None, :, None]
    b_idx = np.arange(BATCH)[:, None]
    n_batches = DRAWS // BATCH

    for j, m in enumerate(M_PER_CLASS):
        seed = seed_base + 3 * (levels_count * t + level_idx) + j
        rng = np.random.default_rng(seed)
        for _ in range(n_batches):
            keys = rng.random((BATCH, G, B_VAL))
            order = np.argsort(keys, axis=-1, kind="stable")
            W = np.ones((BATCH, n), dtype=np.float64)
            rem = (order[:, :, :m] + cls_off).reshape(BATCH, G * m)
            add = (order[:, :, m : 2 * m] + cls_off).reshape(BATCH, G * m)
            W[b_idx, rem] = 0.0
            W[b_idx, add] = 2.0

            V_tf = X_tf_T @ W.T
            sq_tf = np.einsum("ij,ij->j", V_tf, V_tf)
            dirty = (n - sq_tf / n) / (n - 1)
            drop = clean_arr[0] - dirty
            tol = tol_arr[0]
            rises[0, j] += int(np.sum(drop < -tol))
            ties[0, j] += int(np.sum(np.abs(drop) <= tol))
            falls[0, j] += int(np.sum(drop > tol))
            min_rise_margin[0, j] = min(min_rise_margin[0, j], float(np.min(np.abs(drop + tol))))
            min_fall_margin[0, j] = min(min_fall_margin[0, j], float(np.min(np.abs(drop - tol))))

            for ri, rep in enumerate(("minilm", "bge", "qwen", "qwen4b"), start=1):
                V = W @ X_dense[rep]
                sq = np.einsum("ij,ij->i", V, V)
                dirty = (n - sq / n) / (n - 1)
                drop = clean_arr[ri] - dirty
                tol = tol_arr[ri]
                rises[ri, j] += int(np.sum(drop < -tol))
                ties[ri, j] += int(np.sum(np.abs(drop) <= tol))
                falls[ri, j] += int(np.sum(drop > tol))
                min_rise_margin[ri, j] = min(min_rise_margin[ri, j], float(np.min(np.abs(drop + tol))))
                min_fall_margin[ri, j] = min(min_fall_margin[ri, j], float(np.min(np.abs(drop - tol))))

        for ri in range(5):
            if rises[ri, j] + ties[ri, j] + falls[ri, j] != DRAWS:
                raise RuntimeError("Draw count mismatch")

    return t, dw_arr, sp_arr, clean_arr, rises, ties, falls, min_rise_margin, min_fall_margin


def run_dataset(
    label: str, bases: list[dict], levels: list[tuple[int, int, int]],
    total_per_domain: int, seed_base: int, tfidf_pack, dense_packs: dict,
    workers: int, ckpt_dir: Path | None,
):
    L, B = len(levels), len(bases)
    dw = np.empty((L, B, 5), dtype=np.float64)
    sp = np.empty((L, B, 5), dtype=np.float64)
    clean = np.empty((L, B, 5), dtype=np.float64)
    rises = np.empty((L, B, 5, 3), dtype=np.int32)
    ties = np.empty((L, B, 5, 3), dtype=np.int32)
    falls = np.empty((L, B, 5, 3), dtype=np.int32)
    m_rise = np.empty((L, B, 5, 3), dtype=np.float64)
    m_fall = np.empty((L, B, 5, 3), dtype=np.float64)
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    for a, k, n in levels:
        ckpt_path = ckpt_dir / f"{label}_a{a}_n{n}.npz" if ckpt_dir else None
        if ckpt_path and ckpt_path.exists():
            d = np.load(ckpt_path)
            dw[a], sp[a], clean[a] = d["d_w"], d["s_plus"], d["clean"]
            rises[a], ties[a], falls[a] = d["rises"], d["ties"], d["falls"]
            m_rise[a], m_fall[a] = d["min_rise_margin"], d["min_fall_margin"]
            print(f"[{label} n={n}] resumed from checkpoint", flush=True)
            continue
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(score_base_level, t, bases[t], total_per_domain, a, k, seed_base, L, tfidf_pack, dense_packs)
                for t in range(B)
            ]
            for idx_done, fut in enumerate(futs, start=1):
                t, dw_t, sp_t, cl_t, r_t, ti_t, f_t, mr_t, mf_t = fut.result()
                dw[a, t], sp[a, t], clean[a, t] = dw_t, sp_t, cl_t
                rises[a, t], ties[a, t], falls[a, t] = r_t, ti_t, f_t
                m_rise[a, t], m_fall[a, t] = mr_t, mf_t
                if idx_done % 25 == 0 or idx_done == B:
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)
                    print(f"  [{label} n={n}] {idx_done}/{B} in {time.perf_counter()-t0:.1f}s (RSS {rss:.2f} GiB)", flush=True)
        if ckpt_path:
            tmp = ckpt_dir / f".{ckpt_path.name}.tmp.npz"
            np.savez(tmp, d_w=dw[a], s_plus=sp[a], clean=clean[a], rises=rises[a], ties=ties[a],
                     falls=falls[a], min_rise_margin=m_rise[a], min_fall_margin=m_fall[a])
            os.replace(tmp, ckpt_path)
    return {"d_w": dw, "s_plus": sp, "clean": clean, "rises": rises, "ties": ties,
            "falls": falls, "min_rise_margin": m_rise, "min_fall_margin": m_fall}


def compute_blind_snapshot(repo: Path, worktree: Path, snapshot_path: Path, ckpt_dir: Path | None, workers: int) -> str:
    t0 = time.perf_counter()
    with (worktree / "outputs/followup/step3/exp2-samples/clinc150-validation.jsonl").open() as f:
        clinc_bases = [json.loads(line) for line in f]
    clinc_levels = [(0, 2, 600), (1, 4, 1200), (2, 8, 2400), (3, 15, 4500)]
    if ckpt_dir and all((ckpt_dir / f"exp2-clinc150_a{a}_n{n}.npz").exists() for a, _, n in clinc_levels):
        c_tf, c_dense = None, {}
    else:
        c_tf, c_dense = load_clinc150_vectors(repo)
    clinc_res = run_dataset("exp2-clinc150", clinc_bases, clinc_levels, 15, 610000, c_tf, c_dense, workers, ckpt_dir)
    del c_tf, c_dense
    gc.collect()

    with (worktree / "outputs/followup/step3/exp2-samples/wos-validation.jsonl").open() as f:
        wos_bases = [json.loads(line) for line in f]
    with (worktree / "outputs/followup/step3/exp3b-samples/validation.jsonl").open() as f:
        e3b_bases = [json.loads(line) for line in f]
    wos_levels = [(0, 2, 600), (1, 4, 1200), (2, 8, 2400)]
    e3b_levels = [(0, 2, 600)]
    if ckpt_dir and all((ckpt_dir / f"exp2-wos_a{a}_n{n}.npz").exists() for a, _, n in wos_levels) and all(
        (ckpt_dir / f"exp3b-wos_a{a}_n{n}.npz").exists() for a, _, n in e3b_levels
    ):
        w_tf, w_dense = None, {}
    else:
        w_tf, w_dense = load_wos_vectors(repo)
    wos_res = run_dataset("exp2-wos", wos_bases, wos_levels, 8, 630000, w_tf, w_dense, workers, ckpt_dir)
    e3b_res = run_dataset("exp3b-wos", e3b_bases, e3b_levels, 2, 710000, w_tf, w_dense, workers, ckpt_dir)
    del w_tf, w_dense
    gc.collect()

    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{p}_{k}": v for p, res in [("clinc", clinc_res), ("wos", wos_res), ("e3b", e3b_res)] for k, v in res.items()}
    tmp = snapshot_path.parent / (".tmp_" + snapshot_path.name)
    np.savez(tmp, **arrays)
    os.replace(tmp, snapshot_path)
    sha = sha256_file(snapshot_path)
    print(f"Blind snapshot saved in {time.perf_counter()-t0:.1f}s; SHA256={sha}", flush=True)
    return sha


def load_predictions(worktree: Path):
    pred_fixed = {ds: np.empty((len(ns), 100, 5, 3)) for ds, ns in N_LIST.items()}
    pred_grow = {ds: np.empty((len(ns), 100, 5, 3)) for ds, ns in N_LIST.items()}
    dw_fixed = {ds: np.empty((len(ns), 100, 5)) for ds, ns in N_LIST.items()}
    sp_fixed = {ds: np.empty((len(ns), 100, 5)) for ds, ns in N_LIST.items()}
    dw_grow = {ds: np.empty((len(ns), 100, 5)) for ds, ns in N_LIST.items()}
    sp_grow = {ds: np.empty((len(ns), 100, 5)) for ds, ns in N_LIST.items()}
    with (worktree / "outputs/followup/step3/exp2-predictions/predictions.csv").open() as f:
        for r in csv.DictReader(f):
            ds = r["dataset"]
            li, t, ri, pi = N_MAP[ds][int(r["n"])], int(r["t"]), REP_I[r["representation"]], PCT_I[int(r["percent"])]
            if r["setting"] == "fixed":
                pred_fixed[ds][li, t, ri, pi] = float(r["predicted"])
                dw_fixed[ds][li, t, ri] = float(r["d_w"])
                sp_fixed[ds][li, t, ri] = float(r["s_plus"])
            else:
                pred_grow[ds][li, t, ri, pi] = float(r["predicted"])
                dw_grow[ds][li, t, ri] = float(r["d_w"])
                sp_grow[ds][li, t, ri] = float(r["s_plus"])
    e3b_pred = {c: np.empty((100, 5, 3)) for c in (10, 20, 40)}
    e3b_dw = {c: np.empty((100, 5)) for c in (10, 20, 40)}
    e3b_sp = {c: np.empty((100, 5)) for c in (10, 20, 40)}
    with (worktree / "outputs/followup/step3/exp3b-predictions/predictions.csv").open() as f:
        for r in csv.DictReader(f):
            c = int(r["per_class"])
            t, ri, pi = int(r["t"]), REP_I[r["representation"]], PCT_I[int(r["percent"])]
            e3b_pred[c][t, ri, pi] = float(r["predicted"])
            e3b_dw[c][t, ri] = float(r["d_w"])
            e3b_sp[c][t, ri] = float(r["s_plus"])
    return (pred_fixed, pred_grow, dw_fixed, sp_fixed, dw_grow, sp_grow), (e3b_pred, e3b_dw, e3b_sp)


def build_derived(snap: dict, exp2_preds, e3b_preds):
    pred_fixed, pred_grow, dw_fixed, sp_fixed, dw_grow, sp_grow = exp2_preds
    e3b_pred, e3b_dw, e3b_sp = e3b_preds
    actual = {"clinc150": snap["clinc_rises"] / float(DRAWS), "wos": snap["wos_rises"] / float(DRAWS)}
    rises = {"clinc150": snap["clinc_rises"], "wos": snap["wos_rises"]}
    dw_val = {"clinc150": snap["clinc_d_w"], "wos": snap["wos_d_w"]}
    sp_val = {"clinc150": snap["clinc_s_plus"], "wos": snap["wos_s_plus"]}
    preds, errs = {}, {}
    for ds, ns in N_LIST.items():
        L = len(ns)
        known = np.empty((L, 100, 5, 3))
        fifty = np.full((L, 100, 5, 3), 0.5)
        carry = np.empty((L, 100, 5, 3))
        scaled = np.empty((L, 100, 5, 3))
        z600 = ndtri((rises[ds][0] + 0.5) / (DRAWS + 1.0))
        for li, n in enumerate(ns):
            carry[li] = actual[ds][0]
            scaled[li] = ndtr(z600 * math.sqrt(600.0 / n))
            for pi, pct in enumerate(PERCENTS):
                known[li, :, :, pi] = ndtr(-dw_val[ds][li] * math.sqrt((pct / 100.0) / (2.0 * n)) / sp_val[ds][li])
        preds[ds] = {"fixed": pred_fixed[ds], "growing": pred_grow[ds], "known": known,
                     "fifty": fifty, "carry": carry, "scaled_carry": scaled}
        errs[ds] = {k: 100.0 * np.abs(v - actual[ds]) for k, v in preds[ds].items()}
    e3b_act = snap["e3b_rises"][0] / float(DRAWS)
    e3b_err = {c: 100.0 * np.abs(e3b_pred[c] - e3b_act) for c in (10, 20, 40)}
    return actual, dw_val, sp_val, preds, errs, e3b_act, e3b_err


def check_simulations_rows(sim_rows: list[dict], snap: dict, is_exp3b: bool) -> tuple[int, float]:
    mismatches = 0
    max_clean = 0.0
    for r in sim_rows:
        ds, n, t = r["dataset"], int(r["n"]), int(r["t"])
        ri, pi = REP_I[r["representation"]], PCT_I[int(r["percent"])]
        if is_exp3b:
            pref, li, exp_seed = "e3b", 0, 710000 + 3 * t + pi
        else:
            pref, li = ("clinc" if ds == "clinc150" else "wos"), N_MAP[ds][n]
            exp_seed = (610000 + 12 * t + 3 * li + pi) if ds == "clinc150" else (630000 + 9 * t + 3 * li + pi)
        if int(r["seed"]) != exp_seed or int(r["draws"]) != DRAWS:
            mismatches += 1
            continue
        my_counts = (int(snap[f"{pref}_rises"][li, t, ri, pi]),
                     int(snap[f"{pref}_ties"][li, t, ri, pi]),
                     int(snap[f"{pref}_falls"][li, t, ri, pi]))
        of_counts = (int(r["increased"]), int(r["tied"]), int(r["decreased"]))
        if my_counts != of_counts:
            mismatches += 1
        max_clean = max(max_clean, abs(float(r["clean_pairwise"]) - float(snap[f"{pref}_clean"][li, t, ri])))
    return mismatches, max_clean


def check_parameters_rows(param_rows: list[dict], snap: dict) -> tuple[float, float]:
    max_dw, max_sp = 0.0, 0.0
    for r in param_rows:
        ds, n, t, ri = r["dataset"], int(r["n"]), int(r["t"]), REP_I[r["representation"]]
        pref, li = ("clinc" if ds == "clinc150" else "wos"), N_MAP[ds][n]
        max_dw = max(max_dw, abs(float(r["d_w"]) - float(snap[f"{pref}_d_w"][li, t, ri])))
        max_sp = max(max_sp, abs(float(r["s_plus"]) - float(snap[f"{pref}_s_plus"][li, t, ri])))
    return max_dw, max_sp


def check_comparisons_rows(comp_rows: list[dict], errs: dict, seed_override: dict | None = None) -> tuple[int, float]:
    mismatches = 0
    max_diff = 0.0
    fam_map = dict(FAMILIES)
    for r in comp_rows:
        ds, li = r["dataset"], N_MAP[r["dataset"]][int(r["n"])]
        keep = [i for i in range(5) if i not in fam_map[r["excluded"]]]
        base_diff = (errs[ds][r["setting"]][li][:, keep, :] - errs[ds][r["opponent"]][li][:, keep, :]).mean(axis=(1, 2))
        sd = seed_override[ds] if seed_override else BOOT_SEED[ds]
        m, lo, hi = bootstrap_ci(base_diff, sd)
        v = ci_verdict(lo, hi)
        eq = lo > -0.5 and hi < 0.5
        d = max(abs(m - float(r["mean"])), abs(lo - float(r["low"])), abs(hi - float(r["high"])))
        max_diff = max(max_diff, d)
        if d > 1e-10 or int(r["cells"]) != len(keep) * 3 or r["verdict"] != v or (r["equivalent"] == "True") != eq:
            mismatches += 1
    return mismatches, max_diff


def run_verify(repo: Path, worktree: Path, snapshot_path: Path) -> int:
    snap_sha = sha256_file(snapshot_path)
    snap = dict(np.load(snapshot_path))
    exp2_preds, e3b_preds = load_predictions(worktree)
    pred_fixed, pred_grow, dw_fixed, sp_fixed, dw_grow, sp_grow = exp2_preds
    e3b_pred, e3b_dw, e3b_sp = e3b_preds
    actual, dw_val, sp_val, preds, errs, e3b_act, e3b_err = build_derived(snap, exp2_preds, e3b_preds)

    print(f"=== BLIND SNAPSHOT ===")
    print(f"snapshot_sha256={snap_sha}")
    g_rise = float(min(snap["clinc_min_rise_margin"].min(), snap["wos_min_rise_margin"].min(), snap["e3b_min_rise_margin"].min()))
    g_fall = float(min(snap["clinc_min_fall_margin"].min(), snap["wos_min_fall_margin"].min(), snap["e3b_min_fall_margin"].min()))
    print(f"global_min_rise_margin={g_rise:.3e}, global_min_fall_margin={g_fall:.3e}")

    ok = True

    # === A: Counts ===
    exp2_sim_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp2-results/simulations.csv").open()))
    e3b_sim_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp3b-results/simulations.csv").open()))
    m2, c2 = check_simulations_rows(exp2_sim_rows, snap, False)
    m3, c3 = check_simulations_rows(e3b_sim_rows, snap, True)
    ok &= (m2 == 0 and m3 == 0 and c2 < 1e-10 and c3 < 1e-10 and len(exp2_sim_rows) == 10500 and len(e3b_sim_rows) == 1500)
    print(f"\n[A] Counts: exp2 rows={len(exp2_sim_rows)} mismatches={m2} max|clean_diff|={c2:.3e}; "
          f"exp3b rows={len(e3b_sim_rows)} mismatches={m3} max|clean_diff|={c3:.3e} -> {'PASS' if (m2==0 and m3==0) else 'FAIL'}")

    # === B: Validation parameters ===
    param_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp2-results/parameters.csv").open()))
    mdw, msp = check_parameters_rows(param_rows, snap)
    ok &= (len(param_rows) == 3500 and mdw < 1e-10 and msp < 1e-10)
    print(f"[B] Parameters: rows={len(param_rows)} max|d_w|={mdw:.3e} max|s_plus|={msp:.3e} -> {'PASS' if (mdw<1e-10 and msp<1e-10) else 'FAIL'}")

    # === C: All derived tables ===
    exp2_err_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp2-results/errors.csv").open()))
    e2_max = 0.0
    for r in exp2_err_rows:
        ds, li, t, ri, pi = r["dataset"], N_MAP[r["dataset"]][int(r["n"])], int(r["t"]), REP_I[r["representation"]], PCT_I[int(r["percent"])]
        e2_max = max(e2_max, abs(float(r["actual"]) - actual[ds][li, t, ri, pi]))
        for k in ("fixed", "growing", "known", "fifty", "carry", "scaled_carry"):
            e2_max = max(e2_max, abs(float(r[k]) - preds[ds][k][li, t, ri, pi]))
            e2_max = max(e2_max, abs(float(r[f"{k}_error"]) - errs[ds][k][li, t, ri, pi]))

    comp_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp2-results/comparisons.csv").open()))
    cm, cd = check_comparisons_rows(comp_rows, errs)

    bs_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp2-results/by_size.csv").open()))
    bs_max, bs_mis = 0.0, 0
    for r in bs_rows:
        ds, li = r["dataset"], N_MAP[r["dataset"]][int(r["n"])]
        keep = [0, 1, 2, 3, 4] if r["representation"] == "all" else [REP_I[r["representation"]]]
        pn = r["predictor"]
        p_arr = 100.0 * preds[ds][pn][li][:, keep, :]
        a_arr = 100.0 * actual[ds][li][:, keep, :]
        e_arr = errs[ds][pn][li][:, keep, :]
        f_arr = errs[ds]["fixed"][li][:, keep, :]
        fm, flo, fhi = bootstrap_ci((f_arr - e_arr).mean(axis=(1, 2)), BOOT_SEED[ds])
        fv = ci_verdict(flo, fhi)
        if fv != r["fixed_minus_verdict"]:
            bs_mis += 1
        vals = [
            (p_arr.mean(), r["mean_predicted"]), (a_arr.mean(), r["mean_actual"]),
            (e_arr.mean(), r["mean_error"]), (own_percentile(e_arr.ravel(), 50.0), r["median_error"]),
            ((p_arr - a_arr).mean(), r["mean_signed"]),
            (fm, r["fixed_minus_mean"]), (flo, r["fixed_minus_low"]), (fhi, r["fixed_minus_high"]),
        ]
        if pn in ("fixed", "growing", "known"):
            dw_p = (dw_fixed if pn == "fixed" else (dw_grow if pn == "growing" else dw_val))[ds][li][:, keep]
            sp_p = (sp_fixed if pn == "fixed" else (sp_grow if pn == "growing" else sp_val))[ds][li][:, keep]
            vals.extend([
                (dw_p.mean(), r["mean_d_w"]), ((dw_p / dw_val[ds][li][:, keep]).mean(), r["d_w_ratio"]),
                (sp_p.mean(), r["mean_s_plus"]), ((sp_p / sp_val[ds][li][:, keep]).mean(), r["s_plus_ratio"]),
            ])
        for myv, ofv in vals:
            bs_max = max(bs_max, abs(float(myv) - float(ofv)))

    with (worktree / "outputs/followup/step3/exp2-samples/clinc150-validation.jsonl").open() as f:
        base_domains = [set(c["domain"] for c in json.loads(line)["classes"]) for line in f]
    prim_base_diff = (errs["clinc150"]["fixed"][3] - errs["clinc150"]["fifty"][3]).mean(axis=(1, 2))
    dom_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp2-results/domains.csv").open()))
    dom_max, dom_mis = 0.0, 0
    for r in dom_rows:
        vals = [prim_base_diff[t] for t in range(100) if r["domain"] not in base_domains[t]]
        if len(vals) != int(r["bases"]):
            dom_mis += 1
        dom_max = max(dom_max, abs(float(np.mean(vals)) - float(r["mean"])))

    e3_err_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp3b-results/errors.csv").open()))
    e3_max = 0.0
    for r in e3_err_rows:
        t, ri, pi = int(r["t"]), REP_I[r["representation"]], PCT_I[int(r["percent"])]
        e3_max = max(e3_max, abs(float(r["actual"]) - e3b_act[t, ri, pi]))
        for c in (10, 20, 40):
            e3_max = max(e3_max, abs(float(r[f"c{c}"]) - e3b_pred[c][t, ri, pi]))
            e3_max = max(e3_max, abs(float(r[f"c{c}_error"]) - e3b_err[c][t, ri, pi]))

    e3_bs_rows = list(csv.DictReader((worktree / "outputs/followup/step3/exp3b-results/by_size.csv").open()))
    e3_bs_max, e3_bs_mis = 0.0, 0
    for r in e3_bs_rows:
        keep = [0, 1, 2, 3, 4] if r["representation"] == "all" else [REP_I[r["representation"]]]
        c = int(r["predictor"][1:])
        p_arr = 100.0 * e3b_pred[c][:, keep, :]
        a_arr = 100.0 * e3b_act[:, keep, :]
        e_arr = e3b_err[c][:, keep, :]
        m, lo, hi = bootstrap_ci((e_arr - e3b_err[10][:, keep, :]).mean(axis=(1, 2)), BOOT_SEED["exp3b"])
        if ci_verdict(lo, hi) != r["minus_c10_verdict"]:
            e3_bs_mis += 1
        for myv, ofv in [
            (p_arr.mean(), r["mean_predicted"]), (a_arr.mean(), r["mean_actual"]),
            (e_arr.mean(), r["mean_error"]), (own_percentile(e_arr.ravel(), 50.0), r["median_error"]),
            ((p_arr - a_arr).mean(), r["mean_signed"]),
            (m, r["minus_c10_mean"]), (lo, r["minus_c10_low"]), (hi, r["minus_c10_high"]),
        ]:
            e3_bs_max = max(e3_bs_max, abs(float(myv) - float(ofv)))

    c_ok = (e2_max < 1e-10 and cm == 0 and cd < 1e-10 and bs_mis == 0 and bs_max < 1e-10
            and dom_mis == 0 and dom_max < 1e-10 and e3_max < 1e-10 and e3_bs_mis == 0 and e3_bs_max < 1e-10)
    ok &= c_ok
    print(f"[C] Tables: exp2_errors({len(exp2_err_rows)}) max={e2_max:.2e}; comparisons({len(comp_rows)}) mis={cm} max={cd:.2e}; "
          f"by_size({len(bs_rows)}) mis={bs_mis} max={bs_max:.2e}; domains({len(dom_rows)}) mis={dom_mis} max={dom_max:.2e}; "
          f"exp3b_errors({len(e3_err_rows)}) max={e3_max:.2e}; exp3b_by_size({len(e3_bs_rows)}) mis={e3_bs_mis} max={e3_bs_max:.2e} "
          f"-> {'PASS' if c_ok else 'FAIL'}")

    # === D: Primary comparison ===
    print("\n[D] Primary comparison (CLINC150, n=4500, fixed 100 cal, formula - fifty):")
    for fam, excl in FAMILIES:
        keep = [i for i in range(5) if i not in excl]
        bd = (errs["clinc150"]["fixed"][3][:, keep, :] - errs["clinc150"]["fifty"][3][:, keep, :]).mean(axis=(1, 2))
        m, lo, hi = bootstrap_ci(bd, BOOT_SEED["clinc150"])
        print(f"  excl={fam:6s} cells={len(keep)*3:2d} mean={m:+.6f} 95%CI=[{lo:+.6f}, {hi:+.6f}] "
              f"verdict={ci_verdict(lo, hi)} equiv={lo>-0.5 and hi<0.5} bases_favor={int(np.sum(bd<0))}/100")

    # === F: Exploratory (NOT in spec) ===
    print("\n[F] EXPLORATORY (NOT IN SPEC):")
    print("  F1. known MAE vs exact binomial 10,000-draw simulation noise E[|K/10000 - p|]:")
    for ds, ns in N_LIST.items():
        for li, n in enumerate(ns):
            ke = errs[ds]["known"][li].ravel()
            p_k = preds[ds]["known"][li].ravel()
            mad = np.array([exact_binom_mad_pp(float(p)) for p in p_k])
            print(f"    {ds:8s} n={n:4d}: known_mae={ke.mean():.4f} pp, sim_noise={mad.mean():.4f} pp, "
                  f"noise/known={100*mad.mean()/ke.mean():.1f}%, excess={ke.mean()-mad.mean():+.4f} pp")
    print("  F2. Validation s_plus change with n (n_min -> n_max):")
    for ds, ns in N_LIST.items():
        parts = []
        for ri, rep in enumerate(REPS):
            s0, s1 = float(sp_val[ds][0, :, ri].mean()), float(sp_val[ds][-1, :, ri].mean())
            parts.append(f"{rep}={s0:.5f}->{s1:.5f}({100*(s1-s0)/s0:+.2f}%)")
        print(f"    {ds:8s}: " + ", ".join(parts))
    print("  F3. Bases favoring formula in primary comparison (CLINC150 n=4500 fixed vs fifty):")
    print(f"    overall (15 cells): {int(np.sum(prim_base_diff < 0))}/100 (min={prim_base_diff.min():+.3f}, max={prim_base_diff.max():+.3f})")
    for ri, rep in enumerate(REPS):
        bd_r = (errs["clinc150"]["fixed"][3][:, ri, :] - errs["clinc150"]["fifty"][3][:, ri, :]).mean(axis=1)
        print(f"    {rep:6s} (3 rates): {int(np.sum(bd_r < 0))}/100 (mean={bd_r.mean():+.3f}, min={bd_r.min():+.3f}, max={bd_r.max():+.3f})")

    # === G: Provenance ===
    print("\n[G] Provenance checks:")
    g_ok = True
    for rdir_name in ("exp2-results", "exp3b-results"):
        rdir = worktree / "outputs/followup/step3" / rdir_name
        sums_ok = True
        for line in (rdir / "SHA256SUMS").read_text().splitlines():
            digest, fname = line.split("  ", 1)
            if sha256_file(rdir / fname) != digest:
                sums_ok = False
        rj = json.loads((rdir / "run.json").read_text())
        inputs_ok = True
        for k, exp_h in rj["input_sha256"].items():
            p = (repo / "data/processed/clean.jsonl") if k == "clean_corpus_jsonl" else (
                (worktree / k) if (worktree / k).exists() else (repo / k)
            )
            if not p.exists() or sha256_file(p) != exp_h:
                inputs_ok = False
        g_ok &= (sums_ok and inputs_ok)
        print(f"  {rdir_name}: SHA256SUMS={'OK' if sums_ok else 'FAIL'}, "
              f"input_sha256({len(rj['input_sha256'])})={'OK' if inputs_ok else 'FAIL'}, "
              f"git_commit={rj['git_commit'][:7]}, seconds={rj['seconds']:.3f}")

    def git_out(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(worktree), *args], text=True).strip()

    code_diff = git_out("diff", "--name-only", "c2673ea..HEAD", "--", "diversity/", "tests/")
    code_unchanged = (code_diff == "")
    rc_anc = subprocess.call(["git", "-C", str(worktree), "merge-base", "--is-ancestor", "3786e52", "e48e570"])
    pred_ancestor = (rc_anc == 0)
    res_commits = git_out("log", "--format=%H", "--", "outputs/followup/step3/exp2-results", "outputs/followup/step3/exp3b-results").splitlines()
    single_commit = (len(res_commits) == 1)
    res_files = git_out("diff-tree", "--no-commit-id", "--name-only", "-r", res_commits[0]).splitlines()
    only_res_dirs = all(f.startswith(("outputs/followup/step3/exp2-results/", "outputs/followup/step3/exp3b-results/")) for f in res_files)
    out_diff_3786 = git_out("diff", "--name-only", "3786e52..HEAD", "--", "outputs/").splitlines()
    other_outputs_unchanged = all(f.startswith(("outputs/followup/step3/exp2-results/", "outputs/followup/step3/exp3b-results/")) for f in out_diff_3786)
    g_ok &= (code_unchanged and pred_ancestor and single_commit and only_res_dirs and other_outputs_unchanged)
    ok &= g_ok
    print(f"  git: code_unchanged_since_c2673ea={code_unchanged}, pred_3786e52_ancestor_of_e48e570={pred_ancestor}, "
          f"single_results_commit={single_commit}({res_commits[0][:7]}), only_results_dirs={only_res_dirs}, "
          f"other_outputs_unchanged={other_outputs_unchanged} -> {'PASS' if g_ok else 'FAIL'}")

    # === H: Planted defect checks ===
    print("\n[H] Planted defect tests:")
    h_ok = True
    # H1: Altered count
    bad_sims = [dict(r) for r in exp2_sim_rows]
    bad_sims[0]["increased"] = str(int(bad_sims[0]["increased"]) + 1)
    bad_sims[0]["decreased"] = str(int(bad_sims[0]["decreased"]) - 1)
    dm1, _ = check_simulations_rows(bad_sims, snap, False)
    caught1 = dm1 == 1
    h_ok &= caught1
    print(f"  H1 altered_count (+1/-1 on 1 cell): mismatches={dm1} -> {'CAUGHT' if caught1 else 'MISSED'}")

    # H2: Swapped sign
    bad_comp = [dict(r) for r in comp_rows]
    for r in bad_comp:
        m_old, lo_old, hi_old = float(r["mean"]), float(r["low"]), float(r["high"])
        r["mean"], r["low"], r["high"] = str(-m_old), str(-hi_old), str(-lo_old)
    dm2, dd2 = check_comparisons_rows(bad_comp, errs)
    caught2 = dm2 > 0 and dd2 > 1.0
    h_ok &= caught2
    print(f"  H2 swapped_sign (opponent - formula): mismatches={dm2}/{len(bad_comp)}, max_diff={dd2:.3f} pp -> {'CAUGHT' if caught2 else 'MISSED'}")

    # H3: Wrong seed (simulation seed off by +1 on 1 cell AND swapped bootstrap seeds 680000/680001)
    bad_sim_seed = [dict(r) for r in exp2_sim_rows]
    bad_sim_seed[0]["seed"] = str(int(bad_sim_seed[0]["seed"]) + 1)
    dm3_sim, _ = check_simulations_rows(bad_sim_seed, snap, False)
    dm3_boot, dd3_boot = check_comparisons_rows(comp_rows, errs, seed_override={"clinc150": 680001, "wos": 680000})
    caught3 = dm3_sim == 1 and dm3_boot > 0 and dd3_boot > 1e-4
    h_ok &= caught3
    print(f"  H3 wrong_seed: sim_seed_mismatches={dm3_sim}, boot_mismatches={dm3_boot}/{len(comp_rows)}, "
          f"max_boot_diff={dd3_boot:.5f} pp -> {'CAUGHT' if caught3 else 'MISSED'}")

    # H4: Own-size carry instead of n=600
    bad_errs = {ds: dict(d) for ds, d in errs.items()}
    bad_errs["clinc150"]["carry"] = np.zeros_like(errs["clinc150"]["carry"])
    dm4, dd4 = check_comparisons_rows(comp_rows, bad_errs)
    caught4 = dm4 > 0 and dd4 > 1.0
    h_ok &= caught4
    print(f"  H4 own_size_carry (carry=own n instead of n=600): mismatches={dm4}/{len(comp_rows)}, max_diff={dd4:.3f} pp -> {'CAUGHT' if caught4 else 'MISSED'}")

    # H5: Missing (n-1)/n factor in s_plus (i.e. using s_minus = n/(n-1) * s_plus)
    bad_params = [dict(r) for r in param_rows]
    for r in bad_params:
        n = int(r["n"])
        r["s_plus"] = str(float(r["s_plus"]) * n / (n - 1))
    _, md5 = check_parameters_rows(bad_params, snap)
    caught5 = md5 > 1e-6
    h_ok &= caught5
    print(f"  H5 missing_(n-1)/n_factor (s_minus instead of s_plus): max|s_plus_diff|={md5:.3e} -> {'CAUGHT' if caught5 else 'MISSED'}")

    ok &= h_ok
    print(f"\nOVERALL VERDICT: {'ALL CHECKS PASS' if ok else 'FAILURES DETECTED'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent verifier for Step 3 Exp 2 and 3B scoring.")
    ap.add_argument("--repo", type=Path, required=True, help="Read-only main repository with raw/cached data.")
    ap.add_argument("--worktree", type=Path, required=True, help="Worktree containing step3 samples, predictions, results.")
    ap.add_argument("--snapshot", type=Path, required=True, help="Path to write/read blind snapshot (.npz).")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Optional checkpoint directory for compute mode.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--mode", choices=("compute", "verify", "all"), default="all")
    args = ap.parse_args()

    if args.mode in ("compute", "all"):
        compute_blind_snapshot(args.repo, args.worktree, args.snapshot, args.ckpt_dir, args.workers)
    if args.mode in ("verify", "all"):
        return run_verify(args.repo, args.worktree, args.snapshot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
