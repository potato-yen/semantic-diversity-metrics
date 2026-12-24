#!/usr/bin/env python3
"""Independent verification of the known-parameter signed-bias table in docs/followup/step3.md."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import numpy as np

SEEDS = {"clinc150": 680000, "wos": 680001}
SIZES = [
    ("clinc150", 600),
    ("clinc150", 1200),
    ("clinc150", 2400),
    ("clinc150", 4500),
    ("wos", 600),
    ("wos", 1200),
    ("wos", 2400),
]
REPS = ("bge", "minilm", "qwen", "qwen4b", "tfidf")
PERCENTS = (10, 30, 50)
N_BASES = 100
N_BOOT = 10000

# Published values in docs/followup/step3.md ("參數已知時，公式減實測")
TABLE_PUBLISHED = {
    ("clinc150", 600): ("-0.14", "-0.17", "-0.11"),
    ("clinc150", 1200): ("-0.08", "-0.12", "-0.05"),
    ("clinc150", 2400): ("-0.05", "-0.09", "-0.02"),
    ("clinc150", 4500): ("-0.05", "-0.09", "-0.02"),
    ("wos", 600): ("-0.10", "-0.13", "-0.07"),
    ("wos", 1200): ("-0.08", "-0.11", "-0.05"),
    ("wos", 2400): ("-0.07", "-0.10", "-0.04"),
}
CLAIMS_RANGE = ("0.05", "0.14")
ABS_ERR_RANGE = ("0.36", "0.40")
ABS_ERR_PUBLISHED = {
    ("clinc150", 600): "0.40",
    ("clinc150", 1200): "0.40",
    ("clinc150", 2400): "0.40",
    ("clinc150", 4500): "0.38",
    ("wos", 600): "0.36",
    ("wos", 1200): "0.38",
    ("wos", 2400): "0.39",
}


def phi(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def fmt2(x: float) -> str:
    s = f"{x:.2f}"
    return "0.00" if s == "-0.00" else s


def load_route1(errors_path: Path) -> tuple[dict, float]:
    cells: dict[tuple[str, int, int, str, int], tuple[float, float]] = {}
    max_col_diff = 0.0
    with errors_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (
                row["dataset"],
                int(row["n"]),
                int(row["t"]),
                row["representation"],
                int(row["percent"]),
            )
            if key in cells:
                raise ValueError(f"Duplicate key in errors.csv: {key}")
            known = float(row["known"])
            actual = float(row["actual"])
            known_err = float(row["known_error"])
            max_col_diff = max(max_col_diff, abs(known_err - 100.0 * abs(known - actual)))
            cells[key] = (known, actual)
    return cells, max_col_diff


def load_route2(params_path: Path, sims_path: Path) -> dict:
    params: dict[tuple[str, int, int, str], tuple[float, float]] = {}
    with params_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["n"]), int(row["t"]), row["representation"])
            if key in params:
                raise ValueError(f"Duplicate key in parameters.csv: {key}")
            params[key] = (float(row["d_w"]), float(row["s_plus"]))

    cells: dict[tuple[str, int, int, str, int], tuple[float, float]] = {}
    with sims_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            n = int(row["n"])
            t = int(row["t"])
            rep = row["representation"]
            pct = int(row["percent"])
            key = (ds, n, t, rep, pct)
            if key in cells:
                raise ValueError(f"Duplicate key in simulations.csv: {key}")
            d_w, s_plus = params[(ds, n, t, rep)]
            r = pct / 100.0
            known = phi(-d_w * math.sqrt(r / (2.0 * n)) / s_plus)
            actual = int(row["increased"]) / int(row["draws"])
            cells[key] = (known, actual)
    return cells


def analyze(
    cells: dict[tuple[str, int, int, str, int], tuple[float, float]],
    sign: float,
) -> dict[tuple[str, int], dict]:
    expected_total = len(SIZES) * N_BASES * len(REPS) * len(PERCENTS)
    if len(cells) != expected_total:
        raise ValueError(f"Expected {expected_total} cells, found {len(cells)}")

    out: dict[tuple[str, int], dict] = {}
    for ds, n in SIZES:
        base_signed = np.empty(N_BASES, dtype=np.float64)
        base_abs = np.empty(N_BASES, dtype=np.float64)
        rep_vals = {rep: [] for rep in REPS}
        for t in range(N_BASES):
            cell_signed = []
            cell_abs = []
            for rep in REPS:
                for pct in PERCENTS:
                    known, actual = cells[(ds, n, t, rep, pct)]
                    s_err = sign * 100.0 * (known - actual)
                    cell_signed.append(s_err)
                    cell_abs.append(abs(s_err))
                    rep_vals[rep].append(s_err)
            base_signed[t] = float(np.mean(cell_signed))
            base_abs[t] = float(np.mean(cell_abs))

        idx = np.random.default_rng(SEEDS[ds]).integers(0, N_BASES, size=(N_BOOT, 1, N_BASES))
        boot_means = base_signed[idx].mean(axis=2).ravel()
        lo, hi = np.percentile(boot_means, [2.5, 97.5], method="linear")
        out[(ds, n)] = {
            "mean": float(base_signed.mean()),
            "low": float(lo),
            "high": float(hi),
            "abs_mean": float(base_abs.mean()),
            "by_rep": {rep: float(np.mean(rep_vals[rep])) for rep in REPS},
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify known-parameter signed bias table.")
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="outputs/followup/step3/exp2-results",
        help="Directory containing errors.csv, parameters.csv, and simulations.csv.",
    )
    parser.add_argument(
        "--defect",
        choices=("none", "swap-sign"),
        default="none",
        help="Optional planted defect for verification self-test.",
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    sign = -1.0 if args.defect == "swap-sign" else 1.0

    cells_r1, max_known_err_col_diff = load_route1(results_dir / "errors.csv")
    cells_r2 = load_route2(results_dir / "parameters.csv", results_dir / "simulations.csv")

    if set(cells_r1.keys()) != set(cells_r2.keys()):
        print("FAIL: Route 1 and Route 2 key sets differ.")
        return 1

    max_dk = max(abs(cells_r1[k][0] - cells_r2[k][0]) for k in cells_r1)
    max_da = max(abs(cells_r1[k][1] - cells_r2[k][1]) for k in cells_r1)

    res_r1 = analyze(cells_r1, sign=sign)
    res_r2 = analyze(cells_r2, sign=sign)

    max_stat_diff = 0.0
    max_rep_diff = 0.0
    for key in SIZES:
        for field in ("mean", "low", "high", "abs_mean"):
            max_stat_diff = max(max_stat_diff, abs(res_r1[key][field] - res_r2[key][field]))
        for rep in REPS:
            max_rep_diff = max(
                max_rep_diff, abs(res_r1[key]["by_rep"][rep] - res_r2[key]["by_rep"][rep])
            )

    routes_agree = (
        max_dk <= 1e-12
        and max_da <= 1e-12
        and max_stat_diff <= 1e-12
        and max_rep_diff <= 1e-12
    )

    print(f"Defect mode: {args.defect}")
    print(f"Cells checked: {len(cells_r1)} (7 sizes x {N_BASES} bases x {len(REPS)} reps x {len(PERCENTS)} rates)")
    print()
    print("=== 1. Route 1 (errors.csv) vs Route 2 (parameters.csv + simulations.csv) ===")
    print(f"max |known_r1 - known_r2|       = {max_dk:.3e}")
    print(f"max |actual_r1 - actual_r2|     = {max_da:.3e}")
    print(f"max |known_error - 100|k - a||  = {max_known_err_col_diff:.3e}")
    print(f"max |summary_r1 - summary_r2|   = {max_stat_diff:.3e}")
    print(f"max |rep_mean_r1 - rep_mean_r2| = {max_rep_diff:.3e}")
    print(f"Routes agree (<= 1e-12): {routes_agree}")
    print()

    print("=== 2. Signed Error Table Comparison (percentage points, Route 1 / Route 2) ===")
    print(
        f"{'Dataset':<9} {'n':>5}  {'Mean (unrounded)':>16} {'Low (unrounded)':>16} {'High (unrounded)':>16}"
        f"  {'Computed 2dp':<22} {'Table 2dp':<22} {'Status'}"
    )
    table_diffs: list[str] = []
    for ds, n in SIZES:
        r = res_r1[(ds, n)]
        c_mean, c_low, c_high = fmt2(r["mean"]), fmt2(r["low"]), fmt2(r["high"])
        t_mean, t_low, t_high = TABLE_PUBLISHED[(ds, n)]
        row_diffs = []
        for label, c_val, t_val, raw in (
            ("mean", c_mean, t_mean, r["mean"]),
            ("low", c_low, t_low, r["low"]),
            ("high", c_high, t_high, r["high"]),
        ):
            if c_val != t_val:
                delta_2dp = float(c_val) - float(t_val)
                delta_raw = raw - float(t_val)
                msg = (
                    f"{ds} n={n} {label}: computed={c_val} (unrounded {raw:.10f}) "
                    f"vs table={t_val} (2dp diff {delta_2dp:+.2f}, raw diff {delta_raw:+.10f})"
                )
                row_diffs.append(f"{label}:{c_val}!={t_val}")
                table_diffs.append(msg)
        status = "MATCH" if not row_diffs else "MISMATCH (" + ", ".join(row_diffs) + ")"
        comp_str = f"{c_mean} [{c_low}, {c_high}]"
        tab_str = f"{t_mean} [{t_low}, {t_high}]"
        print(
            f"{ds:<9} {n:>5}  {r['mean']:>16.10f} {r['low']:>16.10f} {r['high']:>16.10f}"
            f"  {comp_str:<22} {tab_str:<22} {status}"
        )
    print(f"Table mismatches at 2dp: {len(table_diffs)} / {len(SIZES) * 3}")
    for d in table_diffs:
        print(f"  DIFF: {d}")
    print()

    print("=== 3. Adjacent Sentences & Claims Checks ===")
    all_neg = all(res_r1[k]["mean"] < 0.0 for k in SIZES)
    no_zero_in_ci = all(not (res_r1[k]["low"] <= 0.0 <= res_r1[k]["high"]) for k in SIZES)
    all_ci_neg = all(res_r1[k]["high"] < 0.0 for k in SIZES)

    clinc_abs = [abs(res_r1[("clinc150", n)]["mean"]) for n in (600, 1200, 2400, 4500)]
    wos_abs = [abs(res_r1[("wos", n)]["mean"]) for n in (600, 1200, 2400)]
    clinc_shrink_raw = all(a > b for a, b in zip(clinc_abs, clinc_abs[1:]))
    wos_shrink_raw = all(a > b for a, b in zip(wos_abs, wos_abs[1:]))
    clinc_2dp = [abs(float(fmt2(res_r1[("clinc150", n)]["mean"]))) for n in (600, 1200, 2400, 4500)]
    wos_2dp = [abs(float(fmt2(res_r1[("wos", n)]["mean"]))) for n in (600, 1200, 2400)]
    clinc_shrink_2dp = all(a > b for a, b in zip(clinc_2dp, clinc_2dp[1:]))
    wos_shrink_2dp = all(a > b for a, b in zip(wos_2dp, wos_2dp[1:]))

    mags = [abs(res_r1[k]["mean"]) for k in SIZES]
    min_mag, max_mag = min(mags), max(mags)
    claims_ok = all_neg and (fmt2(min_mag), fmt2(max_mag)) == CLAIMS_RANGE

    abs_vals = [res_r1[k]["abs_mean"] for k in SIZES]
    min_abs, max_abs = min(abs_vals), max(abs_vals)
    abs_range_ok = (fmt2(min_abs), fmt2(max_abs)) == ABS_ERR_RANGE
    abs_table_diffs = [
        f"{ds} n={n}: computed={fmt2(res_r1[(ds, n)]['abs_mean'])} vs table={ABS_ERR_PUBLISHED[(ds, n)]}"
        for ds, n in SIZES
        if fmt2(res_r1[(ds, n)]["abs_mean"]) != ABS_ERR_PUBLISHED[(ds, n)]
    ]

    print(f"All 7 means negative: {all_neg} (max mean = {max(res_r1[k]['mean'] for k in SIZES):.10f})")
    print(f"No 95% CI contains zero: {no_zero_in_ci} (all CIs strictly < 0: {all_ci_neg}, max high = {max(res_r1[k]['high'] for k in SIZES):.10f})")
    print(f"Point estimate |mean| shrinks strictly with n (unrounded):")
    print(f"  CLINC150: {clinc_shrink_raw} ({', '.join(f'{x:.10f}' for x in clinc_abs)})")
    print(f"  WOS:      {wos_shrink_raw} ({', '.join(f'{x:.10f}' for x in wos_abs)})")
    print(f"Point estimate |mean| shrinks strictly with n (computed 2dp):")
    print(f"  CLINC150: {clinc_shrink_2dp} ({', '.join(f'{x:.2f}' for x in clinc_2dp)})")
    print(f"  WOS:      {wos_shrink_2dp} ({', '.join(f'{x:.2f}' for x in wos_2dp)})")
    print(
        f"Claims table underestimation '0.05 to 0.14': {claims_ok} "
        f"(computed {fmt2(min_mag)} to {fmt2(max_mag)}; unrounded {min_mag:.10f} to {max_mag:.10f})"
    )
    print(
        f"Known-parameter absolute error '0.36 to 0.40': {abs_range_ok} "
        f"(computed {fmt2(min_abs)} to {fmt2(max_abs)}; unrounded {min_abs:.10f} to {max_abs:.10f})"
    )
    for ds, n in SIZES:
        a = res_r1[(ds, n)]["abs_mean"]
        print(f"  abs_err {ds:<8} n={n:>4}: {a:.10f} (2dp {fmt2(a)}, table {ABS_ERR_PUBLISHED[(ds, n)]})")
    print(f"Absolute error per-size 2dp mismatches: {len(abs_table_diffs)}")
    print()

    print("=== 4. Signed Mean by Representation and Size (percentage points) ===")
    header = f"{'Dataset':<9} {'n':>5}  " + "  ".join(f"{rep:>12}" for rep in REPS)
    print(header)
    non_negative: list[tuple[str, int, str, float]] = []
    for ds, n in SIZES:
        row_str = f"{ds:<9} {n:>5}  " + "  ".join(
            f"{res_r1[(ds, n)]['by_rep'][rep]:>+12.6f}" for rep in REPS
        )
        print(row_str)
        for rep in REPS:
            val = res_r1[(ds, n)]["by_rep"][rep]
            if val >= 0.0:
                non_negative.append((ds, n, rep, val))
    print(f"Any representation-size signed mean >= 0 (not negative): {bool(non_negative)} ({len(non_negative)} / {len(SIZES) * len(REPS)})")
    for ds, n, rep, val in non_negative:
        print(f"  NOT NEGATIVE: {ds} n={n} {rep} = {val:+.10f} pp (2dp {fmt2(val)})")
    print()

    overall_pass = (
        routes_agree
        and len(table_diffs) == 0
        and all_neg
        and no_zero_in_ci
        and all_ci_neg
        and clinc_shrink_raw
        and wos_shrink_raw
        and claims_ok
        and abs_range_ok
        and len(abs_table_diffs) == 0
    )
    print(f"OVERALL VERDICT: {'PASS' if overall_pass else 'FAIL'}")
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
