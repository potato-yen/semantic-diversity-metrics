"""Math verification, data sanity audit, and API edge-case audit for diversity.followup.q2.

Does NOT touch WOS validation texts or WOS rows of descriptive_scores.csv.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.stats import norm

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--repo", type=Path, default='.', help="checkout to verify")
PARSER.add_argument("--output", type=Path, required=True, help="JSON report to write")
ARGS = PARSER.parse_args()
WORKTREE = ARGS.repo.resolve()
OUT_JSON = ARGS.output
sys.path.insert(0, str(WORKTREE))

from diversity.followup import q2


def check_math_identities():
    rng = np.random.default_rng(12345)
    results = {}

    # 1. Exact identity check across diverse vector geometries (including antipodal, low/high dim, rank-deficient)
    max_spectral_gap = 0.0
    max_drop_gap = 0.0
    for dim in (2, 5, 20, 300):
        X = rng.normal(size=(60, dim))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        # Flip sign of half vectors to ensure negative cosines
        X[::2] *= -1.0
        K = X @ X.T
        vals = np.clip(eigvalsh(K / len(X)), 0.0, None)
        p = vals / vals.sum()
        q2_eig = float(1.0 / np.dot(p, p))
        D2 = 1.0 - np.clip(K, -1.0, 1.0) ** 2
        np.fill_diagonal(D2, 0.0)
        S = float(D2.sum())
        P = len(X) ** 2 - S
        q2_d2 = len(X) ** 2 / P
        max_spectral_gap = max(max_spectral_gap, abs(q2_eig - q2_d2))

        # Random balanced replacement e
        e = np.zeros(len(X), dtype=np.int8)
        perm = rng.permutation(len(X))
        e[perm[:12]] = -1
        e[perm[12:24]] = 1
        X_pol = X[np.repeat(np.arange(len(X)), 1 + e)]
        K_pol = X_pol @ X_pol.T
        v_pol = np.clip(eigvalsh(K_pol / len(X)), 0.0, None)
        p_pol = v_pol / v_pol.sum()
        q2_pol_eig = float(1.0 / np.dot(p_pol, p_pol))
        delta = float(2.0 * e @ D2.sum(axis=1) + e @ D2 @ e)
        drop_formula = -len(X) ** 2 * delta / (P * (P - delta))
        drop_direct = q2_eig - q2_pol_eig
        max_drop_gap = max(max_drop_gap, abs(drop_formula - drop_direct))

    # 2. Tolerance boundary comparison: q2 tolerance vs D2 mean tolerance
    # Note: protocol-q2 says "不計容差時，q=2 反轉等同於 D2 的平均成對距離反轉。"
    # Let's confirm the exact algebraic relation for tie tolerance:
    # drop_q2 = -n^2 * Delta / (P * (P - Delta)), tol_q2 = 1e-10 + 1e-8 * q2
    # drop_d2 = -Delta / (n*(n-1)), tol_d2 = 1e-10 + 1e-8 * mean_d2
    results["max_spectral_gap"] = max_spectral_gap
    results["max_drop_gap"] = max_drop_gap

    # 3. Exact B lower bound at k=0, draws=1_000_000, 100 -> 600
    k0_bound = float(norm.cdf(norm.ppf(0.5 / 1_000_001.0) * math.sqrt(100.0 / 600.0)))
    results["b_k0_lower_bound"] = k0_bound
    results["b_k0_lower_bound_pct"] = 100.0 * k0_bound
    return results


def check_api_edge_cases():
    edges = {}

    # Edge 1: D2 with entries > 1 or < 0 passed directly to q2.score / q2.drops
    bad_d2_neg = np.array([[0.0, -0.5], [-0.5, 0.0]])
    try:
        v = q2.score(bad_d2_neg)
        edges["d2_negative_entries_accepted_by_score"] = v
    except ValueError as e:
        edges["d2_negative_entries_rejected"] = str(e)

    bad_d2_gt1 = np.array([[0.0, 1.5, 0.0, 0.0],
                           [1.5, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 0.0]])
    try:
        v = q2.score(bad_d2_gt1)
        edges["d2_gt1_entries_accepted_by_score"] = v
    except ValueError as e:
        edges["d2_gt1_entries_rejected"] = str(e)

    # Edge 2: D2 where clean > 0 but clean + gain <= 0 (non-unit-vector bogus D2)
    bad_d2_div0 = np.array([[0.0, 1.9, 0.0, 0.0],
                            [1.9, 0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.0, 1.9],
                            [0.0, 0.0, 1.9, 0.0]])
    # n=4, n^2=16, sum(D2)=7.6 -> clean = 8.4 > 0
    # Copy (0,1) heavily: c = [2, 2, 0, 0] -> e = [1, 1, -1, -1]
    # c^T D2 c = 2*2*1.9*2 = 15.2 -> clean + gain = 16 - 15.2 = 0.8; use 2.0 instead:
    bad_d2_neg_denom = np.array([[0.0, 2.5, 0.0, 0.0],
                                 [2.5, 0.0, 0.0, 0.0],
                                 [0.0, 0.0, 0.0, 2.5],
                                 [0.0, 0.0, 2.5, 0.0]])
    # sum(D2)=10, clean=6 > 0; c=[2,2,0,0] -> c^T D2 c = 20 -> clean + gain = -4 < 0!
    try:
        d = q2.drops(bad_d2_neg_denom, np.array([[1, 1, -1, -1]], dtype=np.int8))
        edges["bogus_d2_negative_polluted_denom_accepted"] = d.tolist()
    except ValueError as e:
        edges["bogus_d2_negative_polluted_denom_rejected"] = str(e)

    # Edge 3: Sparse matrix passed to q2.squared_distances
    X_sp = sparse.csr_matrix(np.eye(4))
    try:
        q2.squared_distances(X_sp)
        edges["sparse_to_squared_distances"] = "accepted"
    except ValueError as e:
        edges["sparse_to_squared_distances"] = f"ValueError: {e}"

    # Edge 4: Empty percents to q2.calibrate
    rng = np.random.default_rng(7)
    X100 = rng.normal(size=(100, 16))
    X100 /= np.linalg.norm(X100, axis=1, keepdims=True)
    try:
        res = q2.calibrate(X100, ())
        edges["empty_percents_calibrate"] = {"returned": [res[0], res[1], res[2]]}
    except ValueError as e:
        edges["empty_percents_calibrate"] = f"ValueError: {e}"

    # Edge 5: bool changes array passed to q2.drops
    D4 = q2.squared_distances(np.eye(4))
    try:
        q2.drops(D4, np.array([[False, False, False, False]]))
        edges["bool_changes"] = "accepted"
    except ValueError as e:
        edges["bool_changes"] = f"ValueError: {e}"

    return edges


def check_published_csv_sanity():
    """Sanity-check published q2 baseline and predictions CSVs (no WOS validation data)."""
    base_sim = list(csv.DictReader((WORKTREE / "outputs/followup/q2/baseline/simulations.csv").open()))
    pred_csv = list(csv.DictReader((WORKTREE / "outputs/followup/q2/predictions/predictions.csv").open()))
    pred_sim = list(csv.DictReader((WORKTREE / "outputs/followup/q2/predictions/simulations.csv").open()))

    # Distribution summary of formula predictions vs Opponent B predictions on WOS calibration
    by_rep = {}
    for rep in ("tfidf", "minilm", "bge", "qwen", "qwen4b"):
        f_vals = [float(r["predicted"]) for r in pred_csv if r["representation"] == rep]
        b_vals = [float(r["predicted"]) for r in pred_sim if r["representation"] == rep]
        k_vals = [int(r["increased"]) for r in pred_sim if r["representation"] == rep]
        dw_vals = [float(r["d_w"]) for r in pred_csv if r["representation"] == rep and r["percent"] == "10"]
        sp_vals = [float(r["s_plus"]) for r in pred_csv if r["representation"] == rep and r["percent"] == "10"]
        by_rep[rep] = {
            "formula_pred_min_max": [min(f_vals), max(f_vals)],
            "formula_pred_mean_pct": 100.0 * sum(f_vals) / len(f_vals),
            "b_pred_min_max": [min(b_vals), max(b_vals)],
            "b_pred_mean_pct": 100.0 * sum(b_vals) / len(b_vals),
            "b_k_min_max": [min(k_vals), max(k_vals)],
            "b_k_eq_0_cells": sum(k == 0 for k in k_vals),
            "b_k_lt_10_cells": sum(k < 10 for k in k_vals),
            "dw_min_max": [min(dw_vals), max(dw_vals)],
            "s_plus_min_max": [min(sp_vals), max(sp_vals)],
        }
    return {
        "baseline_sim_rows": len(base_sim),
        "pred_csv_rows": len(pred_csv),
        "pred_sim_rows": len(pred_sim),
        "all_finite_pred": all(math.isfinite(float(r[c])) for r in pred_csv for c in ("d_w", "s_plus", "predicted")),
        "all_finite_b": all(math.isfinite(float(r["predicted"])) for r in pred_sim),
        "wos_calibration_summary_by_rep": by_rep,
    }


def main():
    report = {
        "math_identities": check_math_identities(),
        "api_edge_cases": check_api_edge_cases(),
        "published_csv_sanity": check_published_csv_sanity(),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
