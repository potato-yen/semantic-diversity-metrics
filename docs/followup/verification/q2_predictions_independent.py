"""Independent recomputation audit for outputs/followup/q2/{baseline,predictions}.

STRICT RULES:
- Never imports diversity.followup.q2.
- Never opens outputs/followup/step2/wos-samples/validation.jsonl.
- Never reads WOS rows from outputs/followup/step2/results/descriptive_scores.csv.
- Reads data/ read-only from the main checkout; writes only the --output report.
"""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import norm

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--repo", type=Path, default='.', help="checkout to verify")
PARSER.add_argument("--data-root", type=Path, default='data', help="directory with raw/ and followup/")
PARSER.add_argument("--output", type=Path, required=True, help="JSON report to write")
ARGS = PARSER.parse_args()
WORKTREE = ARGS.repo.resolve()
MAIN_DATA = ARGS.data_root.resolve()
OUT_JSON = ARGS.output

sys.path.insert(0, str(WORKTREE))

# Redirect read-only data paths BEFORE calling clinc_matrices / wos_matrices.
# Notice: diversity.followup.q2 is NEVER imported anywhere in this script.
from diversity import data as div_data
from diversity.followup import course, encode, wos, wos_encode
from diversity.followup.step2_score import clinc_matrices, wos_matrices

div_data.RAW = MAIN_DATA / "raw"
encode.RAW = MAIN_DATA / "raw"
course.FP32 = MAIN_DATA / "followup" / "clinc150-fp32"
wos.DATA = MAIN_DATA / "followup" / "wos"
wos.ARCHIVE = wos.DATA / "WebOfScience.zip"
wos.TOKENIZER = wos.DATA / "tokenizer.json"
wos.CHECKSUMS = {
    wos.ARCHIVE: "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a",
    wos.TOKENIZER: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
wos_encode.CACHE = MAIN_DATA / "followup" / "wos-fp32"

METHODS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
PAIR_ATOL = 1e-10
PAIR_RTOL = 1e-8


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dense_rows(matrix, positions):
    sub = matrix[positions]
    return sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub, dtype=np.float64)


def weighted_q2_counts(K2, changes):
    """Independent algorithm: compute clean_q2 and polluted_q2 directly via copy counts c = 1 + e."""
    n = K2.shape[0]
    n2 = float(n * n)
    clean_sum = float(K2.sum())
    clean_q2 = n2 / clean_sum
    c = (1 + changes).astype(np.float64)
    polluted_sum = np.einsum("ij,ij->i", c @ K2, c)
    polluted_q2 = n2 / polluted_sum
    drop = clean_q2 - polluted_q2
    tol = PAIR_ATOL + PAIR_RTOL * abs(clean_q2)
    inc = int((drop < -tol).sum())
    tied = int((np.abs(drop) <= tol).sum())
    dec = int((drop > tol).sum())
    assert inc + tied + dec == len(changes)
    min_margin = float(np.min(np.abs(np.abs(drop) - tol)))
    return clean_q2, inc, tied, dec, min_margin, drop


def direct_eigvalsh_q2(X):
    n = X.shape[0]
    K = X @ X.T
    vals = np.clip(eigvalsh(K / n), 0.0, None)
    p = vals[vals > 0]
    p = p / p.sum()
    return float(1.0 / np.dot(p, p))


def make_changes_batch(rng, batch, classes, b, m):
    order = rng.random((batch, classes, b)).argsort(axis=2, kind="stable")
    changes = np.zeros(order.shape, dtype=np.int8)
    np.put_along_axis(changes, order[:, :, :m], -1, axis=2)
    np.put_along_axis(changes, order[:, :, m:2 * m], 1, axis=2)
    return changes.reshape(batch, classes * b)


def audit_clinc150_baseline():
    t0 = perf_counter()
    print("=== Part 1: CLINC150 Fixed Baseline (all 100 bases) ===", flush=True)
    matrices = clinc_matrices()
    bases = read_jsonl_rows(WORKTREE / "outputs/followup/step2/baseline/bases.jsonl")
    stored_sim = {
        (int(r["t"]), r["representation"], int(r["percent"])): r
        for r in read_csv_rows(WORKTREE / "outputs/followup/q2/baseline/simulations.csv")
    }
    stored_replay = {
        (int(r["t"]), int(r["percent"])): r
        for r in read_csv_rows(WORKTREE / "outputs/followup/q2/baseline/replay.csv")
    }
    stored_baseline = {
        (r["representation"], int(r["percent"])): r
        for r in read_csv_rows(WORKTREE / "outputs/followup/q2/baseline/baseline.csv")
    }
    # Also check CLINC150 clean q2 against Step 2 descriptive_scores.csv (CLINC150 ONLY! Never WOS!)
    clinc_step2_clean = {}
    with open(WORKTREE / "outputs/followup/step2/results/descriptive_scores.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "clinc150" and r["kind"] == "raw" and r["variant"] == "clean":
                clinc_step2_clean[(int(r["t"]), r["representation"])] = float(r["q2"])

    assert len(bases) == 100
    assert len(stored_sim) == 1500
    assert len(stored_replay) == 300
    assert len(stored_baseline) == 15
    assert len(clinc_step2_clean) == 500

    max_clean_q2_diff = 0.0
    max_step2_q2_diff = 0.0
    max_eig_rel_diff = 0.0
    eig_checks = 0
    count_mismatches = []
    replay_mismatches = []
    min_tol_margin = float("inf")
    min_tol_cell = None
    agg = {(name, pct): [0, 0, 0] for name in METHODS for pct in RATES}

    for base in bases:
        t = base["t"]
        X_by_rep = {}
        K2_by_rep = {}
        for name in METHODS:
            mat, idx = matrices[name]
            X = dense_rows(mat, [idx[s["id"]] for s in base["samples"]])
            K = np.clip(X @ X.T, -1.0, 1.0)
            K2 = K * K
            np.fill_diagonal(K2, 1.0)
            X_by_rep[name] = X
            K2_by_rep[name] = K2
            if t < 10:
                eig_clean = direct_eigvalsh_q2(X)
                clean_q2 = (len(X) ** 2) / float(K2.sum())
                max_eig_rel_diff = max(max_eig_rel_diff, abs(clean_q2 / eig_clean - 1.0))
                eig_checks += 1

        for j, pct in enumerate(RATES):
            m = 60 * pct // 100
            seed = 810_000 + 3 * t + j
            rng = np.random.default_rng(seed)
            changes = make_changes_batch(rng, 10_000, 10, 60, m)
            h = sha256(changes).hexdigest()
            rep_row = stored_replay[(t, pct)]
            if (int(rep_row["seed"]) != seed or int(rep_row["replaced_per_class"]) != m
                    or int(rep_row["draws"]) != 10_000 or rep_row["changes_sha256"] != h):
                replay_mismatches.append((t, pct))

            for name in METHODS:
                clean_q2, inc, tied, dec, margin, drop_vec = weighted_q2_counts(K2_by_rep[name], changes)
                if margin < min_tol_margin:
                    min_tol_margin = margin
                    min_tol_cell = (t, name, pct)
                if t < 10:
                    c0 = 1 + changes[0]
                    X_pol = X_by_rep[name][np.repeat(np.arange(len(c0)), c0)]
                    eig_pol = direct_eigvalsh_q2(X_pol)
                    pol_q2 = clean_q2 - float(drop_vec[0])
                    max_eig_rel_diff = max(max_eig_rel_diff, abs(pol_q2 / eig_pol - 1.0))
                    eig_checks += 1

                row = stored_sim[(t, name, pct)]
                max_clean_q2_diff = max(max_clean_q2_diff, abs(clean_q2 - float(row["clean_q2"])))
                max_step2_q2_diff = max(max_step2_q2_diff, abs(clean_q2 - clinc_step2_clean[(t, name)]))
                if (inc, tied, dec) != (int(row["increased"]), int(row["tied"]), int(row["decreased"])):
                    count_mismatches.append({
                        "t": t, "rep": name, "pct": pct,
                        "ours": [inc, tied, dec],
                        "stored": [int(row["increased"]), int(row["tied"]), int(row["decreased"])],
                        "min_margin": margin,
                    })
                agg[(name, pct)][0] += inc
                agg[(name, pct)][1] += tied
                agg[(name, pct)][2] += dec
        if t % 20 == 0:
            print(f"  CLINC150 base {t} done ({perf_counter() - t0:.1f}s)", flush=True)

    baseline_diffs = []
    max_rate_diff = 0.0
    for name in METHODS:
        for pct in RATES:
            inc, tied, dec = agg[(name, pct)]
            rate = inc / (inc + tied + dec)
            row = stored_baseline[(name, pct)]
            rate_diff = abs(rate - float(row["reversal_rate"]))
            max_rate_diff = max(max_rate_diff, rate_diff)
            if (int(row["bases"]) != 100 or int(row["increased"]) != inc
                    or int(row["tied"]) != tied or int(row["decreased"]) != dec or rate_diff > 1e-15):
                baseline_diffs.append({
                    "rep": name, "pct": pct, "ours": [inc, tied, dec, rate],
                    "stored": [int(row["increased"]), int(row["tied"]), int(row["decreased"]), float(row["reversal_rate"])],
                })

    del matrices
    res = {
        "bases_checked": 100,
        "cells_checked": 1500,
        "replay_cells_checked": 300,
        "replay_mismatches": replay_mismatches,
        "count_mismatches": count_mismatches,
        "max_clean_q2_abs_diff": max_clean_q2_diff,
        "max_step2_clean_q2_abs_diff": max_step2_q2_diff,
        "eigvalsh_checks": eig_checks,
        "max_eigvalsh_rel_diff": max_eig_rel_diff,
        "min_tolerance_margin": min_tol_margin,
        "min_tolerance_cell": min_tol_cell,
        "baseline_rows_checked": 15,
        "baseline_mismatches": baseline_diffs,
        "max_baseline_rate_diff": max_rate_diff,
        "seconds": perf_counter() - t0,
    }
    print(f"  Part 1 done in {res['seconds']:.1f}s: count_mismatches={len(count_mismatches)}, "
          f"replay_mismatches={len(replay_mismatches)}, max_clean_q2_diff={max_clean_q2_diff:.3e}, "
          f"max_eig_rel_diff={max_eig_rel_diff:.3e}, min_tol_margin={min_tol_margin:.3e}", flush=True)
    return res


def audit_wos_calibration_and_b():
    t0 = perf_counter()
    print("=== Part 2 & 3: WOS Calibration (all 1500 formula predictions + Opponent B) ===", flush=True)
    # ONLY open calibration.jsonl! NEVER touch validation.jsonl!
    cal_bases = read_jsonl_rows(WORKTREE / "outputs/followup/step2/wos-samples/calibration.jsonl")
    assert len(cal_bases) == 100
    matrices = wos_matrices()

    stored_pred = {
        (r["representation"], int(r["t"]), int(r["percent"])): r
        for r in read_csv_rows(WORKTREE / "outputs/followup/q2/predictions/predictions.csv")
    }
    stored_b = {
        (int(r["t"]), r["representation"], int(r["percent"])): r
        for r in read_csv_rows(WORKTREE / "outputs/followup/q2/predictions/simulations.csv")
    }
    run_pred = json.loads((WORKTREE / "outputs/followup/q2/predictions/run.json").read_text(encoding="utf-8"))

    assert len(stored_pred) == 1500
    assert len(stored_b) == 1500

    # Part 2: all 1,500 formula predictions from calibration.jsonl only
    max_dw_diff = 0.0
    max_splus_diff = 0.0
    max_pred_diff = 0.0
    pred_mismatches = []

    for base in cal_bases:
        t = base["t"]
        assert len(base["samples"]) == 100
        # Verify 10 contiguous classes of 10
        for c in range(10):
            ys = {s["y"] for s in base["samples"][10 * c:10 * (c + 1)]}
            assert len(ys) == 1
        for name in METHODS:
            mat, idx = matrices[name]
            X = dense_rows(mat, [idx[s["id"]] for s in base["samples"]])
            K = np.clip(X @ X.T, -1.0, 1.0)
            D2 = 1.0 - K * K
            np.fill_diagonal(D2, 0.0)
            # Independent d_w and s_plus
            within_means = []
            for c in range(10):
                blk = D2[10 * c:10 * (c + 1), 10 * c:10 * (c + 1)]
                within_means.append(float(blk.sum()) / (10 * 9))
            dw = sum(within_means) / 10.0
            a_plus = D2.sum(axis=1) / 100.0
            class_vars = []
            for c in range(10):
                ac = a_plus[10 * c:10 * (c + 1)]
                mc = ac.mean()
                class_vars.append(float(((ac - mc) ** 2).sum()) / 9.0)
            s_plus = math.sqrt(sum(class_vars) / 10.0)

            for pct in RATES:
                r = pct / 100.0
                z = dw * math.sqrt(r / (2.0 * 600.0)) / s_plus
                prob = 0.5 * math.erfc(z / math.sqrt(2.0))
                row = stored_pred[(name, t, pct)]
                d_dw = abs(dw - float(row["d_w"]))
                d_sp = abs(s_plus - float(row["s_plus"]))
                d_pr = abs(prob - float(row["predicted"]))
                max_dw_diff = max(max_dw_diff, d_dw)
                max_splus_diff = max(max_splus_diff, d_sp)
                max_pred_diff = max(max_pred_diff, d_pr)
                if d_dw > 1e-12 or d_sp > 1e-12 or d_pr > 1e-12:
                    pred_mismatches.append((name, t, pct, d_dw, d_sp, d_pr))

    # Part 3A: Check scaling formula, seeds, draws, and cells_with_few_rises for ALL 1,500 rows
    max_b_scale_diff = 0.0
    b_formula_mismatches = []
    few_counts = {name: 0 for name in METHODS}
    zero_counts = {name: 0 for name in METHODS}
    for t in range(100):
        for j, pct in enumerate(RATES):
            expected_seed = 830_000 + 3 * t + j
            for name in METHODS:
                row = stored_b[(t, name, pct)]
                k = int(row["increased"])
                draws = int(row["draws"])
                seed = int(row["seed"])
                expected_pred = float(norm.cdf(norm.ppf((k + 0.5) / (draws + 1.0)) * math.sqrt(100.0 / 600.0)))
                diff = abs(expected_pred - float(row["predicted"]))
                max_b_scale_diff = max(max_b_scale_diff, diff)
                if seed != expected_seed or draws != 1_000_000 or not (0 <= k <= draws) or diff > 1e-12:
                    b_formula_mismatches.append((t, name, pct, seed, draws, k, diff))
                if k < 10:
                    few_counts[name] += 1
                if k == 0:
                    zero_counts[name] += 1

    few_rises_match = (few_counts == run_pred["cells_with_few_rises"])

    # Part 3B: Full 1,000,000-draw simulation on 10 representative bases (150 cells = 150,000,000 draws)
    b_bases_to_sim = [0, 1, 2, 10, 25, 50, 75, 97, 98, 99]
    b_sim_mismatches = []
    b_max_sim_pred_diff = 0.0
    b_min_tol_margin = float("inf")
    b_t0 = perf_counter()

    for t in b_bases_to_sim:
        base = cal_bases[t]
        K2_by_rep = {}
        for name in METHODS:
            mat, idx = matrices[name]
            X = dense_rows(mat, [idx[s["id"]] for s in base["samples"]])
            K = np.clip(X @ X.T, -1.0, 1.0)
            K2 = K * K
            np.fill_diagonal(K2, 1.0)
            K2_by_rep[name] = K2
        for j, pct in enumerate(RATES):
            m = 10 * pct // 100
            seed = 830_000 + 3 * t + j
            rng = np.random.default_rng(seed)
            rises = {name: 0 for name in METHODS}
            for _ in range(100):  # 100 batches of 10,000 = 1,000,000
                changes = make_changes_batch(rng, 10_000, 10, 10, m)
                for name in METHODS:
                    _, inc, _, _, margin, _ = weighted_q2_counts(K2_by_rep[name], changes)
                    rises[name] += inc
                    if margin < b_min_tol_margin:
                        b_min_tol_margin = margin
            for name in METHODS:
                k = rises[name]
                pred = float(norm.cdf(norm.ppf((k + 0.5) / 1_000_001.0) * math.sqrt(100.0 / 600.0)))
                row = stored_b[(t, name, pct)]
                diff = abs(pred - float(row["predicted"]))
                b_max_sim_pred_diff = max(b_max_sim_pred_diff, diff)
                if k != int(row["increased"]) or diff > 1e-12:
                    b_sim_mismatches.append({
                        "t": t, "rep": name, "pct": pct,
                        "ours_k": k, "stored_k": int(row["increased"]), "pred_diff": diff,
                    })
        print(f"  Opponent B base {t} done ({perf_counter() - b_t0:.1f}s)", flush=True)

    res = {
        "formula_bases_checked": 100,
        "formula_cells_checked": 1500,
        "max_dw_abs_diff": max_dw_diff,
        "max_s_plus_abs_diff": max_splus_diff,
        "max_predicted_abs_diff": max_pred_diff,
        "formula_mismatches": pred_mismatches,
        "b_all_cells_formula_checked": 1500,
        "b_max_scaling_abs_diff": max_b_scale_diff,
        "b_formula_mismatches": b_formula_mismatches,
        "b_few_rises_recomputed": few_counts,
        "b_few_rises_run_json": run_pred["cells_with_few_rises"],
        "b_few_rises_match": few_rises_match,
        "b_zero_rises_counts": zero_counts,
        "b_k0_lower_bound": float(norm.cdf(norm.ppf(0.5 / 1_000_001.0) * math.sqrt(100.0 / 600.0))),
        "b_simulated_bases": b_bases_to_sim,
        "b_simulated_cells": len(b_bases_to_sim) * 15,
        "b_simulated_draws_total": len(b_bases_to_sim) * 15 * 1_000_000,
        "b_sim_mismatches": b_sim_mismatches,
        "b_max_sim_pred_diff": b_max_sim_pred_diff,
        "b_min_tol_margin": b_min_tol_margin,
        "seconds": perf_counter() - t0,
    }
    print(f"  Part 2 & 3 done in {res['seconds']:.1f}s: formula_mismatches={len(pred_mismatches)}, "
          f"b_sim_mismatches={len(b_sim_mismatches)}, few_rises_match={few_rises_match}", flush=True)
    return res


def main():
    assert "diversity.followup.q2" not in sys.modules
    report = {
        "part1_clinc150_baseline": audit_clinc150_baseline(),
        "part2_3_wos_calibration_and_b": audit_wos_calibration_and_b(),
    }
    assert "diversity.followup.q2" not in sys.modules, "q2 module must NOT be imported!"
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
