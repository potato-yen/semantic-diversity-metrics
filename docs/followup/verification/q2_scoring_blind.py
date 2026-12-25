"""Independent blind computation for the Vendi q=2 WOS validation scoring audit.

Strictly follows docs/followup/protocol-q2.md and docs/followup/protocol.md.
Does NOT import diversity.followup.q2 and does NOT read outputs/followup/q2/results/.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse

from diversity.followup.step2_score import wos_matrices

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--repo", type=Path, default='.', help="checkout to verify")
PARSER.add_argument("--snapshot", type=Path, required=True, help="directory of the blind results")
ARGS = PARSER.parse_args()
REPO = ARGS.repo.resolve()
OUT_DIR = ARGS.snapshot

METHODS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
CLASSES = 10
PER_CLASS = 60
SIZE = CLASSES * PER_CLASS  # 600
DRAWS = 10_000
WOS_SEED_BASE = 820_000
INTERVAL_SEED = 880_000

FAMILIES = {
    "none": (),
    "tfidf": ("tfidf",),
    "minilm": ("minilm",),
    "bge": ("bge",),
    "qwen": ("qwen", "qwen4b"),
}


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_changes(m: int, seed: int, draws: int = DRAWS) -> np.ndarray:
    """Return int8 array of shape (draws, 600) with -1 removed, +1 duplicated, 0 unchanged."""
    rng = np.random.default_rng(seed)
    keys = rng.random((draws, CLASSES, PER_CLASS))
    order = np.argsort(keys, axis=2, kind="stable")
    changes = np.zeros((draws, CLASSES, PER_CLASS), dtype=np.int8)
    np.put_along_axis(changes, order[:, :, :m], -1, axis=2)
    np.put_along_axis(changes, order[:, :, m : 2 * m], 1, axis=2)
    out = np.ascontiguousarray(changes.reshape(draws, SIZE))
    # Structural invariants
    assert out.dtype == np.int8 and out.shape == (draws, SIZE)
    assert np.all(changes.sum(axis=2) == 0)
    assert np.all((out == -1).sum(axis=1) == CLASSES * m)
    assert np.all((out == 1).sum(axis=1) == CLASSES * m)
    return out


def extract_dense(matrix, row_indices: list[int]) -> np.ndarray:
    sub = matrix[row_indices]
    if sparse.issparse(sub):
        X = sub.toarray().astype(np.float64, copy=False)
    else:
        X = np.asarray(sub, dtype=np.float64)
    assert X.shape[0] == SIZE
    assert np.isfinite(X).all()
    norms = np.linalg.norm(X, axis=1)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))
    assert max_norm_err <= 1e-10, f"Unit norm violated: {max_norm_err}"
    return X


def direct_eig_q2(X: np.ndarray, counts: np.ndarray) -> float:
    """Directly compute Vendi q=2 from eigenvalues of duplicated vectors X_dirty @ X_dirty.T / n."""
    idx = np.repeat(np.arange(len(counts)), counts)
    assert len(idx) == SIZE
    X_dirty = X[idx]
    K_dirty = X_dirty @ X_dirty.T
    evals = np.linalg.eigvalsh(K_dirty / SIZE)
    assert evals.min() >= -1e-10, f"Negative eigenvalue below -1e-10: {evals.min()}"
    p = np.maximum(evals, 0.0)
    p = p / p.sum()
    return float(1.0 / np.sum(p * p))


def compute_params_and_oracle(D2: np.ndarray) -> tuple[float, float, list[float]]:
    """Compute validation d_w, s_plus (denominator 600), and oracle formula predictions."""
    # d_w: mean of within-class off-diagonal distances across 10 contiguous blocks of 60
    block_means = []
    for c in range(CLASSES):
        s = c * PER_CLASS
        e = s + PER_CLASS
        block = D2[s:e, s:e]
        block_means.append(float(block.sum()) / (PER_CLASS * (PER_CLASS - 1)))
    d_w = float(np.mean(block_means))

    # s_plus: row sums / N (=600), within-class sample variance (ddof=1), mean across G=10, sqrt
    a_plus = D2.sum(axis=1) / float(SIZE)
    blocks_a = a_plus.reshape(CLASSES, PER_CLASS)
    class_vars = np.var(blocks_a, axis=1, ddof=1)
    s_plus = float(np.sqrt(np.mean(class_vars)))
    assert s_plus > 0.0

    oracle = []
    for percent in RATES:
        r = percent / 100.0
        z = -d_w * math.sqrt(r / (2.0 * SIZE)) / s_plus
        oracle.append(norm_cdf(z))
    return d_w, s_plus, oracle


def bootstrap_ci(base_values: np.ndarray, chosen: np.ndarray) -> tuple[float, float]:
    """base_values: shape (100,). chosen: shape (10000, 1, 100)."""
    boot = base_values[chosen].mean(axis=(1, 2))
    low, high = np.percentile(boot, (2.5, 97.5), method="linear")
    return float(low), float(high)


def main() -> None:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load validation bases
    val_path = REPO / "outputs/followup/step2/wos-samples/validation.jsonl"
    bases = load_jsonl(val_path)
    assert len(bases) == 100, f"Expected 100 bases, got {len(bases)}"
    for idx, base in enumerate(bases):
        assert base["t"] == idx
        samples = base["samples"]
        assert len(samples) == SIZE
        # Verify 10 contiguous classes of 60 each
        ys = [s["y"] for s in samples]
        seen = set()
        for c in range(CLASSES):
            block_ys = set(ys[c * PER_CLASS : (c + 1) * PER_CLASS])
            assert len(block_ys) == 1, f"Non-contiguous class in base {idx} block {c}"
            seen.update(block_ys)
        assert len(seen) == CLASSES, f"Expected 10 distinct classes in base {idx}"

    # 2. Load WOS matrices via allowed existing loader
    matrices = wos_matrices()
    assert tuple(matrices.keys()) == METHODS, f"Unexpected keys: {list(matrices.keys())}"
    print(f"Loaded matrices in {perf_counter() - t0:.2f}s", flush=True)

    # 3. Run all 1,500 cells x 10,000 draws using weighted-count q2' = n^2 / sum K^2_ij c_i c_j
    sim_rows = []
    replay_rows = []
    param_rows = []

    actual_cube = np.empty((100, len(METHODS), len(RATES)), dtype=np.float64)
    oracle_cube = np.empty((100, len(METHODS), len(RATES)), dtype=np.float64)

    max_eig_gap = 0.0
    max_raw_vs_clip_clean_gap = 0.0
    max_raw_vs_clip_dirty_gap = 0.0
    max_sym_err = 0.0
    max_diag_err = 0.0
    eig_checked = 0

    t_sim = perf_counter()
    for base in bases:
        t = base["t"]
        ids = [s["id"] for s in base["samples"]]

        # Precompute K2, D2, clean_q2, params for all 5 representations for this base
        X_by_rep = {}
        K2_by_rep = {}
        K2_raw_by_rep = {}
        clean_by_rep = {}
        for i, rep in enumerate(METHODS):
            mat, row_index = matrices[rep]
            row_ids = [row_index[doc_id] for doc_id in ids]
            X = extract_dense(mat, row_ids)
            K = X @ X.T
            max_sym_err = max(max_sym_err, float(np.max(np.abs(K - K.T))))
            max_diag_err = max(max_diag_err, float(np.max(np.abs(np.diag(K) - 1.0))))
            assert max_sym_err <= 1e-10 and max_diag_err <= 1e-10
            assert float(np.max(np.abs(K))) <= 1.0 + 1e-10

            K2_raw = K * K
            K2 = np.clip(K, -1.0, 1.0) ** 2
            np.fill_diagonal(K2, 1.0)
            D2 = 1.0 - K2
            np.fill_diagonal(D2, 0.0)

            clean_q2 = (SIZE * SIZE) / float(K2.sum())
            clean_q2_raw = (SIZE * SIZE) / float(K2_raw.sum())
            max_raw_vs_clip_clean_gap = max(max_raw_vs_clip_clean_gap, abs(clean_q2 - clean_q2_raw))

            d_w, s_plus, oracle_vals = compute_params_and_oracle(D2)
            param_rows.append({
                "t": t,
                "representation": rep,
                "d_w": repr(d_w),
                "s_plus": repr(s_plus),
                "oracle_10": repr(oracle_vals[0]),
                "oracle_30": repr(oracle_vals[1]),
                "oracle_50": repr(oracle_vals[2]),
            })
            for j, val in enumerate(oracle_vals):
                oracle_cube[t, i, j] = val

            X_by_rep[rep] = X
            K2_by_rep[rep] = K2
            K2_raw_by_rep[rep] = K2_raw
            clean_by_rep[rep] = clean_q2

        # For each rate, build changes once and score all 5 representations
        for j, percent in enumerate(RATES):
            m = PER_CLASS * percent // 100
            seed = WOS_SEED_BASE + len(RATES) * t + j
            changes = make_changes(m, seed, DRAWS)
            changes_hash = hashlib.sha256(changes.tobytes()).hexdigest()
            replay_rows.append({
                "t": t,
                "percent": percent,
                "seed": seed,
                "replaced_per_class": m,
                "draws": DRAWS,
                "changes_sha256": changes_hash,
            })

            C = (1 + changes).astype(np.float64)  # (10000, 600), values in {0, 1, 2}

            for i, rep in enumerate(METHODS):
                K2 = K2_by_rep[rep]
                clean_q2 = clean_by_rep[rep]

                # Weighted count method: q2' = n^2 / sum_{i,j} K^2_{ij} c_i c_j
                denom = np.einsum("ij,ij->i", C @ K2, C)
                dirty_q2 = (SIZE * SIZE) / denom

                # Check draw 0 vs raw K^2 and vs direct eigendecomposition (every 10th base -> 150 cells)
                c0 = (1 + changes[0]).astype(np.int64)
                denom0_raw = float(c0 @ K2_raw_by_rep[rep] @ c0)
                dirty0_raw = (SIZE * SIZE) / denom0_raw
                max_raw_vs_clip_dirty_gap = max(max_raw_vs_clip_dirty_gap, abs(float(dirty_q2[0]) - dirty0_raw))
                if t % 10 == 0:
                    eig_q2 = direct_eig_q2(X_by_rep[rep], c0)
                    gap = abs(eig_q2 - float(dirty_q2[0]))
                    max_eig_gap = max(max_eig_gap, gap)
                    assert gap <= 1e-10 + 1e-8 * abs(clean_q2), f"Eig gap too big: {gap}"
                    eig_checked += 1

                drops = clean_q2 - dirty_q2
                tol = 1e-10 + 1e-8 * abs(clean_q2)
                tied = int(np.sum(np.abs(drops) <= tol))
                increased = int(np.sum(drops < -tol))
                decreased = int(np.sum(drops > tol))
                assert increased + tied + decreased == DRAWS

                actual_cube[t, i, j] = increased / float(DRAWS)
                sim_rows.append({
                    "t": t,
                    "representation": rep,
                    "percent": percent,
                    "clean_q2": repr(clean_q2),
                    "draws": DRAWS,
                    "increased": increased,
                    "tied": tied,
                    "decreased": decreased,
                })

        if (t + 1) % 20 == 0:
            print(f"Completed base {t + 1}/100 ({perf_counter() - t_sim:.1f}s)", flush=True)

    # 4. Load committed predictions and fixed baseline (NOT touching results/)
    pred_rows = read_csv_rows(REPO / "outputs/followup/q2/predictions/predictions.csv")
    b_rows = read_csv_rows(REPO / "outputs/followup/q2/predictions/simulations.csv")
    base_rows = read_csv_rows(REPO / "outputs/followup/q2/baseline/baseline.csv")

    formula_cube = np.full((100, len(METHODS), len(RATES)), np.nan, dtype=np.float64)
    b_cube = np.full((100, len(METHODS), len(RATES)), np.nan, dtype=np.float64)
    b_k_cube = np.full((100, len(METHODS), len(RATES)), -1, dtype=np.int64)
    fixed_mat = np.full((len(METHODS), len(RATES)), np.nan, dtype=np.float64)

    rep_idx = {r: i for i, r in enumerate(METHODS)}
    rate_idx = {p: j for j, p in enumerate(RATES)}

    for row in pred_rows:
        formula_cube[int(row["t"]), rep_idx[row["representation"]], rate_idx[int(row["percent"])]] = float(row["predicted"])
    for row in b_rows:
        t_v, i_v, j_v = int(row["t"]), rep_idx[row["representation"]], rate_idx[int(row["percent"])]
        b_cube[t_v, i_v, j_v] = float(row["predicted"])
        b_k_cube[t_v, i_v, j_v] = int(row["increased"])
    for row in base_rows:
        fixed_mat[rep_idx[row["representation"]], rate_idx[int(row["percent"])]] = float(row["reversal_rate"])

    assert np.isfinite(formula_cube).all()
    assert np.isfinite(b_cube).all()
    assert (b_k_cube >= 0).all()
    assert np.isfinite(fixed_mat).all()

    fixed_cube = np.broadcast_to(fixed_mat[None, :, :], (100, len(METHODS), len(RATES))).copy()
    const50_cube = np.full((100, len(METHODS), len(RATES)), 0.5, dtype=np.float64)

    predictors = {
        "formula": formula_cube,
        "fixed": fixed_cube,
        "b_sim": b_cube,
        "const50": const50_cube,
        "oracle": oracle_cube,
    }

    abs_err = {name: 100.0 * np.abs(pred - actual_cube) for name, pred in predictors.items()}
    signed_err = {name: 100.0 * (pred - actual_cube) for name, pred in predictors.items()}

    # 5. Build errors.csv
    error_rows = []
    for t in range(100):
        for j, percent in enumerate(RATES):
            for i, rep in enumerate(METHODS):
                error_rows.append({
                    "t": t,
                    "percent": percent,
                    "representation": rep,
                    "actual": repr(float(actual_cube[t, i, j])),
                    "formula": repr(float(formula_cube[t, i, j])),
                    "fixed": repr(float(fixed_cube[t, i, j])),
                    "b_sim": repr(float(b_cube[t, i, j])),
                    "const50": repr(float(const50_cube[t, i, j])),
                    "oracle": repr(float(oracle_cube[t, i, j])),
                    "formula_abs_error": repr(float(abs_err["formula"][t, i, j])),
                    "fixed_abs_error": repr(float(abs_err["fixed"][t, i, j])),
                    "b_sim_abs_error": repr(float(abs_err["b_sim"][t, i, j])),
                    "const50_abs_error": repr(float(abs_err["const50"][t, i, j])),
                    "oracle_abs_error": repr(float(abs_err["oracle"][t, i, j])),
                    "primary_difference": repr(float(abs_err["formula"][t, i, j] - abs_err["fixed"][t, i, j])),
                })

    # 6. Bootstrap indices (exact spec: default_rng(880000).integers(0, 100, size=(10000, 1, 100)))
    chosen = np.random.default_rng(INTERVAL_SEED).integers(0, 100, size=(10_000, 1, 100))

    # 7. Build primary.csv
    primary_diff = abs_err["formula"] - abs_err["fixed"]
    primary_rows = []
    for excluded, members in FAMILIES.items():
        mask = [name not in members for name in METHODS]
        kept = primary_diff[:, mask, :]
        base_vals = kept.mean(axis=(1, 2))
        low, high = bootstrap_ci(base_vals, chosen)
        primary_rows.append({
            "excluded": excluded,
            "cells": int(kept[0].size),
            "mean": repr(float(base_vals.mean())),
            "low": repr(low),
            "high": repr(high),
            "formula_better": bool(high < 0.0),
        })

    # 8. Build by_representation.csv
    by_rep_rows = []
    groups = [(rep, [i]) for i, rep in enumerate(METHODS)] + [("all", list(range(len(METHODS))))]
    for group_name, idxs in groups:
        for pred_name in ("formula", "fixed", "b_sim", "const50", "oracle"):
            ae = abs_err[pred_name][:, idxs, :]
            se = signed_err[pred_name][:, idxs, :]
            mae = float(ae.mean())
            med_ae = float(np.median(ae))
            mean_se = float(se.mean())
            diff_base = (abs_err["formula"][:, idxs, :] - ae).mean(axis=(1, 2))
            diff_mean = float(diff_base.mean())
            if pred_name == "formula":
                diff_low, diff_high = 0.0, 0.0
            else:
                diff_low, diff_high = bootstrap_ci(diff_base, chosen)
            by_rep_rows.append({
                "representation": group_name,
                "predictor": pred_name,
                "cells": int(ae.size),
                "mae": repr(mae),
                "median_ae": repr(med_ae),
                "mean_signed_error": repr(mean_se),
                "formula_minus_predictor": repr(diff_mean),
                "diff_low": repr(diff_low),
                "diff_high": repr(diff_high),
            })

    # 9. Exploratory analysis (Task 4, NOT in spec)
    sub_reps = ("bge", "qwen", "qwen4b")
    sub_idxs = [rep_idx[r] for r in sub_reps]
    ef_sub = abs_err["formula"][:, sub_idxs, :]  # (100, 3, 3) -> 9 cells per base
    eb_sub = abs_err["b_sim"][:, sub_idxs, :]    # (100, 3, 3)
    diff_sub_base = (ef_sub - eb_sub).mean(axis=(1, 2))  # (100,)
    diff_sub_mean = float(diff_sub_base.mean())
    diff_sub_low, diff_sub_high = bootstrap_ci(diff_sub_base, chosen)

    ef_sub_base = ef_sub.mean(axis=(1, 2))
    eb_sub_base = eb_sub.mean(axis=(1, 2))
    ef_sub_low, ef_sub_high = bootstrap_ci(ef_sub_base, chosen)
    eb_sub_low, eb_sub_high = bootstrap_ci(eb_sub_base, chosen)

    k_counts = {}
    for i, rep in enumerate(METHODS):
        k_slice = b_k_cube[:, i, :]
        k_counts[rep] = {
            "total_cells": int(k_slice.size),
            "k_lt_10": int(np.sum(k_slice < 10)),
            "k_eq_0": int(np.sum(k_slice == 0)),
        }
    k_counts["all_5_reps"] = {
        "total_cells": int(b_k_cube.size),
        "k_lt_10": int(np.sum(b_k_cube < 10)),
        "k_eq_0": int(np.sum(b_k_cube == 0)),
    }
    k_sub = b_k_cube[:, sub_idxs, :]
    k_counts["bge_qwen_qwen4b"] = {
        "total_cells": int(k_sub.size),
        "k_lt_10": int(np.sum(k_sub < 10)),
        "k_eq_0": int(np.sum(k_sub == 0)),
    }

    exploratory = {
        "note": "Exploratory analysis outside protocol-q2.md specification",
        "subset_representations": list(sub_reps),
        "cells_per_base": 9,
        "bases": 100,
        "total_subset_cells": 900,
        "unit": "percentage_points",
        "interval_seed": INTERVAL_SEED,
        "formula_minus_b_mae": {
            "mean": diff_sub_mean,
            "low_95": diff_sub_low,
            "high_95": diff_sub_high,
        },
        "formula_mae_9cells": {
            "mean": float(ef_sub_base.mean()),
            "low_95": ef_sub_low,
            "high_95": ef_sub_high,
        },
        "b_mae_9cells": {
            "mean": float(eb_sub_base.mean()),
            "low_95": eb_sub_low,
            "high_95": eb_sub_high,
        },
        "b_simulation_k_counts": k_counts,
        "diagnostics": {
            "max_sym_err": max_sym_err,
            "max_diag_err": max_diag_err,
            "max_raw_vs_clip_clean_gap": max_raw_vs_clip_clean_gap,
            "max_raw_vs_clip_dirty_gap": max_raw_vs_clip_dirty_gap,
            "direct_eig_cells_checked": eig_checked,
            "direct_eig_max_gap": max_eig_gap,
            "elapsed_seconds": perf_counter() - t0,
        },
    }

    # 10. Write all blind outputs
    write_csv_rows(
        OUT_DIR / "simulations.csv",
        ["t", "representation", "percent", "clean_q2", "draws", "increased", "tied", "decreased"],
        sim_rows,
    )
    write_csv_rows(
        OUT_DIR / "replay.csv",
        ["t", "percent", "seed", "replaced_per_class", "draws", "changes_sha256"],
        replay_rows,
    )
    write_csv_rows(
        OUT_DIR / "parameters.csv",
        ["t", "representation", "d_w", "s_plus", "oracle_10", "oracle_30", "oracle_50"],
        param_rows,
    )
    write_csv_rows(
        OUT_DIR / "errors.csv",
        [
            "t", "percent", "representation", "actual",
            "formula", "fixed", "b_sim", "const50", "oracle",
            "formula_abs_error", "fixed_abs_error", "b_sim_abs_error", "const50_abs_error", "oracle_abs_error",
            "primary_difference",
        ],
        error_rows,
    )
    write_csv_rows(
        OUT_DIR / "primary.csv",
        ["excluded", "cells", "mean", "low", "high", "formula_better"],
        primary_rows,
    )
    write_csv_rows(
        OUT_DIR / "by_representation.csv",
        [
            "representation", "predictor", "cells",
            "mae", "median_ae", "mean_signed_error",
            "formula_minus_predictor", "diff_low", "diff_high",
        ],
        by_rep_rows,
    )
    with (OUT_DIR / "exploratory.json").open("w", encoding="utf-8") as f:
        json.dump(exploratory, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # 11. Compute and save SHA-256 of all blind outputs BEFORE opening results/
    files = sorted(p.name for p in OUT_DIR.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    checksum_lines = [f"{sha256_file(OUT_DIR / name)}  {name}" for name in files]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    print("\n=== BLIND OUTPUT SHA256SUMS ===")
    for line in checksum_lines:
        print(line)
    print(f"\nTotal elapsed: {perf_counter() - t0:.2f}s")
    print(f"Diagnostics: {json.dumps(exploratory['diagnostics'], indent=2)}")


if __name__ == "__main__":
    main()
