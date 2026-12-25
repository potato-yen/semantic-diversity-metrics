"""Compare blind audit outputs against committed outputs/followup/q2/results/,
verify SHA256SUMS and run.json input hashes, and run mutation discriminability tests.

Does NOT import diversity.followup.q2.
"""

import argparse
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--repo", type=Path, default='.', help="checkout to verify")
PARSER.add_argument("--snapshot", type=Path, required=True, help="directory of the blind results")
PARSER.add_argument("--output", type=Path, required=True, help="JSON report to write")
ARGS = PARSER.parse_args()
REPO = ARGS.repo.resolve()
BLIND = ARGS.snapshot
OFFICIAL = REPO / "outputs/followup/q2/results"
OUT_JSON = ARGS.output

METHODS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
PRED_MAP = {
    "formula": ("formula", "formula_abs_error", "formula_error"),
    "fixed": ("fixed", "fixed_abs_error", "fixed_error"),
    "scaled_simulation": ("b_sim", "b_sim_abs_error", "scaled_simulation_error"),
    "fifty": ("const50", "const50_abs_error", "fifty_error"),
    "known": ("oracle", "oracle_abs_error", "known_error"),
}
BLIND_TO_OFF_PRED = {
    "formula": "formula",
    "fixed": "fixed",
    "b_sim": "scaled_simulation",
    "const50": "fifty",
    "oracle": "known",
}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_blind_hashes() -> dict:
    lines = (BLIND / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    mismatches = []
    checked = 0
    for line in lines:
        expected, name = line.split("  ", 1)
        actual = sha256_file(BLIND / name)
        checked += 1
        if actual != expected:
            mismatches.append({"file": name, "expected": expected, "actual": actual})
    return {"checked": checked, "mismatches": mismatches}


def compare_simulations(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    b_map = {(int(r["t"]), r["representation"], int(r["percent"])): r for r in blind_rows}
    o_map = {(int(r["t"]), r["representation"], int(r["percent"])): r for r in official_rows}
    key_match = set(b_map.keys()) == set(o_map.keys())
    order_match = [
        (int(r["t"]), r["representation"], int(r["percent"])) for r in blind_rows
    ] == [
        (int(r["t"]), r["representation"], int(r["percent"])) for r in official_rows
    ]
    count_mismatches = []
    max_clean_abs = 0.0
    max_clean_rel = 0.0
    clean_tol_exceeded = 0
    for key in sorted(set(b_map.keys()) & set(o_map.keys())):
        br, orow = b_map[key], o_map[key]
        for col in ("draws", "increased", "tied", "decreased"):
            if int(br[col]) != int(orow[col]):
                count_mismatches.append({
                    "key": key, "col": col, "blind": int(br[col]), "official": int(orow[col])
                })
        bv, ov = float(br["clean_q2"]), float(orow["clean_q2"])
        ad = abs(bv - ov)
        rd = ad / max(abs(ov), 1e-30)
        if ad > 1e-10 + 1e-8 * abs(ov):
            clean_tol_exceeded += 1
        max_clean_abs = max(max_clean_abs, ad)
        max_clean_rel = max(max_clean_rel, rd)
    return {
        "rows_blind": len(blind_rows),
        "rows_official": len(official_rows),
        "keys_exact_match": key_match,
        "row_order_exact_match": order_match,
        "count_mismatch_count": len(count_mismatches),
        "count_mismatches_sample": count_mismatches[:5],
        "max_clean_q2_abs_diff": max_clean_abs,
        "max_clean_q2_rel_diff": max_clean_rel,
        "clean_q2_exceeding_spec_tol": clean_tol_exceeded,
        "passed": key_match and len(count_mismatches) == 0 and clean_tol_exceeded == 0,
    }


def compare_replay(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    b_map = {(int(r["t"]), int(r["percent"])): r for r in blind_rows}
    o_map = {(int(r["t"]), int(r["percent"])): r for r in official_rows}
    key_match = set(b_map.keys()) == set(o_map.keys())
    mismatches = []
    for key in sorted(set(b_map.keys()) & set(o_map.keys())):
        if b_map[key] != o_map[key]:
            mismatches.append({"key": key, "blind": b_map[key], "official": o_map[key]})
    return {
        "rows_blind": len(blind_rows),
        "rows_official": len(official_rows),
        "keys_exact_match": key_match,
        "mismatch_count": len(mismatches),
        "mismatches_sample": mismatches[:5],
        "passed": key_match and len(mismatches) == 0,
    }


def compare_parameters(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    b_map = {(int(r["t"]), r["representation"]): r for r in blind_rows}
    o_map = {(int(r["t"]), r["representation"]): r for r in official_rows}
    key_match = set(b_map.keys()) == set(o_map.keys())
    max_abs = {"d_w": 0.0, "s_plus": 0.0}
    max_rel = {"d_w": 0.0, "s_plus": 0.0}
    for key in sorted(set(b_map.keys()) & set(o_map.keys())):
        for col in ("d_w", "s_plus"):
            bv, ov = float(b_map[key][col]), float(o_map[key][col])
            ad = abs(bv - ov)
            rd = ad / max(abs(ov), 1e-30)
            max_abs[col] = max(max_abs[col], ad)
            max_rel[col] = max(max_rel[col], rd)
    return {
        "rows_blind": len(blind_rows),
        "rows_official": len(official_rows),
        "keys_exact_match": key_match,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "passed": key_match and max(max_abs.values()) <= 1e-13,
    }


def compare_errors(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    b_map = {(int(r["t"]), r["representation"], int(r["percent"])): r for r in blind_rows}
    o_map = {(int(r["t"]), r["representation"], int(r["percent"])): r for r in official_rows}
    key_match = set(b_map.keys()) == set(o_map.keys())
    col_pairs = [("actual", "actual")]
    for off_p, (b_p, b_err, off_err) in PRED_MAP.items():
        col_pairs.append((b_p, off_p))
        col_pairs.append((b_err, off_err))
    max_abs = {off_col: 0.0 for _, off_col in col_pairs}
    for key in sorted(set(b_map.keys()) & set(o_map.keys())):
        br, orow = b_map[key], o_map[key]
        for b_col, off_col in col_pairs:
            ad = abs(float(br[b_col]) - float(orow[off_col]))
            max_abs[off_col] = max(max_abs[off_col], ad)
    return {
        "rows_blind": len(blind_rows),
        "rows_official": len(official_rows),
        "keys_exact_match": key_match,
        "max_abs_diff": max_abs,
        "overall_max_abs_diff": max(max_abs.values()),
        "passed": key_match and max(max_abs.values()) <= 1e-12,
    }


def compare_primary(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    b_map = {r["excluded"]: r for r in blind_rows}
    o_map = {r["excluded"]: r for r in official_rows}
    key_match = set(b_map.keys()) == set(o_map.keys())
    mismatches = []
    max_abs = {"mean": 0.0, "low": 0.0, "high": 0.0}
    for key in sorted(set(b_map.keys()) & set(o_map.keys())):
        br, orow = b_map[key], o_map[key]
        if int(br["cells"]) != int(orow["cells"]) or str(br["formula_better"]) != str(orow["formula_better"]):
            mismatches.append({"key": key, "blind": br, "official": orow})
        for col in ("mean", "low", "high"):
            ad = abs(float(br[col]) - float(orow[col]))
            max_abs[col] = max(max_abs[col], ad)
    return {
        "rows_blind": len(blind_rows),
        "rows_official": len(official_rows),
        "keys_exact_match": key_match,
        "discrete_mismatches": mismatches,
        "max_abs_diff": max_abs,
        "overall_max_abs_diff": max(max_abs.values()),
        "passed": key_match and len(mismatches) == 0 and max(max_abs.values()) <= 1e-12,
    }


def compare_by_rep(blind_rows: list[dict], blind_err_rows: list[dict], official_rows: list[dict]) -> dict:
    # Also compute mean_predicted and mean_actual in percentage points from blind errors.csv
    by_group_vals = {}
    for r in blind_err_rows:
        for grp in (r["representation"], "all"):
            for off_p, (b_p, _, _) in PRED_MAP.items():
                by_group_vals.setdefault((grp, off_p), []).append((100.0 * float(r[b_p]), 100.0 * float(r["actual"])))

    b_map = {(r["representation"], BLIND_TO_OFF_PRED[r["predictor"]]): r for r in blind_rows}
    o_map = {(r["representation"], r["predictor"]): r for r in official_rows}
    key_match = set(b_map.keys()) == set(o_map.keys())
    col_map = [
        ("mae", "mean_error"),
        ("median_ae", "median_error"),
        ("mean_signed_error", "mean_signed"),
        ("formula_minus_predictor", "formula_minus_mean"),
        ("diff_low", "formula_minus_low"),
        ("diff_high", "formula_minus_high"),
    ]
    max_abs = {off_col: 0.0 for _, off_col in col_map}
    max_abs["mean_predicted"] = 0.0
    max_abs["mean_actual"] = 0.0

    for key in sorted(set(b_map.keys()) & set(o_map.keys())):
        br, orow = b_map[key], o_map[key]
        for b_col, off_col in col_map:
            ad = abs(float(br[b_col]) - float(orow[off_col]))
            max_abs[off_col] = max(max_abs[off_col], ad)
        preds = [x[0] for x in by_group_vals[key]]
        acts = [x[1] for x in by_group_vals[key]]
        max_abs["mean_predicted"] = max(max_abs["mean_predicted"], abs(float(np.mean(preds)) - float(orow["mean_predicted"])))
        max_abs["mean_actual"] = max(max_abs["mean_actual"], abs(float(np.mean(acts)) - float(orow["mean_actual"])))

    return {
        "rows_blind": len(blind_rows),
        "rows_official": len(official_rows),
        "keys_exact_match": key_match,
        "max_abs_diff": max_abs,
        "overall_max_abs_diff": max(max_abs.values()),
        "passed": key_match and max(max_abs.values()) <= 1e-12,
    }


def compare_clean_vs_step2(blind_sim_rows: list[dict]) -> dict:
    step2_path = REPO / "outputs/followup/step2/results/descriptive_scores.csv"
    s2 = {}
    with step2_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["dataset"] == "wos" and row["kind"] == "raw" and row["variant"] == "clean":
                s2[(int(row["t"]), row["representation"])] = float(row["q2"])
    blind_clean = {(int(r["t"]), r["representation"]): float(r["clean_q2"]) for r in blind_sim_rows}
    assert set(s2.keys()) == set(blind_clean.keys())
    max_abs = 0.0
    max_rel = 0.0
    for k, bv in blind_clean.items():
        sv = s2[k]
        ad = abs(bv - sv)
        rd = ad / max(abs(sv), 1e-30)
        max_abs = max(max_abs, ad)
        max_rel = max(max_rel, rd)
    return {
        "pairs_checked": len(blind_clean),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "passed": max_abs <= 1e-10,
    }


def check_official_checksums_and_run_json() -> dict:
    # 1. Check SHA256SUMS in results/, predictions/, baseline/
    dir_checks = {}
    for rel in ("outputs/followup/q2/results", "outputs/followup/q2/predictions", "outputs/followup/q2/baseline"):
        d = REPO / rel
        lines = (d / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
        listed = {}
        mismatches = []
        for line in lines:
            expected, name = line.split("  ", 1)
            listed[name] = expected
            actual = sha256_file(d / name)
            if actual != expected:
                mismatches.append({"file": name, "expected": expected, "actual": actual})
        actual_files = sorted(p.name for p in d.iterdir() if p.is_file() and p.name != "SHA256SUMS")
        dir_checks[rel] = {
            "files_checked": len(listed),
            "exact_file_set_match": sorted(listed.keys()) == actual_files,
            "mismatches": mismatches,
            "passed": sorted(listed.keys()) == actual_files and len(mismatches) == 0,
        }

    # 2. Check run.json input_sha256
    run_json = json.loads((OFFICIAL / "run.json").read_text(encoding="utf-8"))
    input_mismatches = []
    for rel_path, expected in run_json["input_sha256"].items():
        actual = sha256_file(REPO / rel_path)
        if actual != expected:
            input_mismatches.append({"path": rel_path, "expected": expected, "actual": actual})

    return {
        "sha256sums_dirs": dir_checks,
        "run_json_input_sha256_checked": len(run_json["input_sha256"]),
        "run_json_input_sha256_mismatches": input_mismatches,
        "run_json_input_sha256_passed": len(input_mismatches) == 0,
    }


def run_mutations(blind_sim, off_sim, blind_replay, off_replay, blind_primary, off_primary) -> dict:
    results = {}

    # Mutation 1: Alter 1 count in simulations.csv (t=0, minilm, 10%: increased +1, decreased -1)
    mut_sim = deepcopy(off_sim)
    for r in mut_sim:
        if int(r["t"]) == 0 and r["representation"] == "minilm" and int(r["percent"]) == 10:
            r["increased"] = str(int(r["increased"]) + 1)
            r["decreased"] = str(int(r["decreased"]) - 1)
            break
    res_m1 = compare_simulations(blind_sim, mut_sim)
    results["mutation_1_count_edit"] = {
        "description": "Increment increased by 1 (and decrement decreased by 1) in cell (t=0, minilm, 10%)",
        "detected": not res_m1["passed"],
        "mismatch_count": res_m1["count_mismatch_count"],
        "sample": res_m1["count_mismatches_sample"],
    }

    # Mutation 2a: Sign flip on primary.csv (negate mean, low, high and swap low/high, flip formula_better)
    mut_primary = deepcopy(off_primary)
    for r in mut_primary:
        old_low, old_high = float(r["low"]), float(r["high"])
        r["mean"] = repr(-float(r["mean"]))
        r["low"] = repr(-old_high)
        r["high"] = repr(-old_low)
        r["formula_better"] = str(float(r["high"]) < 0)
    res_m2a = compare_primary(blind_primary, mut_primary)
    results["mutation_2a_primary_sign_flip"] = {
        "description": "Negate primary.csv differences (fixed - formula instead of formula - fixed)",
        "detected": not res_m2a["passed"],
        "discrete_mismatch_count": len(res_m2a["discrete_mismatches"]),
        "max_abs_diff": res_m2a["max_abs_diff"],
    }

    # Mutation 2b: Sign flip on reversal direction (swap increased and decreased in simulations.csv)
    mut_sim_flip = deepcopy(off_sim)
    for r in mut_sim_flip:
        r["increased"], r["decreased"] = r["decreased"], r["increased"]
    res_m2b = compare_simulations(blind_sim, mut_sim_flip)
    results["mutation_2b_drop_sign_flip"] = {
        "description": "Swap increased and decreased counts (equivalent to dirty - clean drop sign flip)",
        "detected": not res_m2b["passed"],
        "mismatch_count": res_m2b["count_mismatch_count"],
    }

    # Mutation 3a: Wrong replacement seed (+1 on t=0, percent=10%: 820000 -> 820001)
    rng = np.random.default_rng(820_001)
    order = np.argsort(rng.random((10_000, 10, 60)), axis=2, kind="stable")
    ch = np.zeros((10_000, 10, 60), dtype=np.int8)
    np.put_along_axis(ch, order[:, :, :6], -1, axis=2)
    np.put_along_axis(ch, order[:, :, 6:12], 1, axis=2)
    wrong_hash = hashlib.sha256(np.ascontiguousarray(ch.reshape(10_000, 600)).tobytes()).hexdigest()
    mut_replay = deepcopy(off_replay)
    mut_replay[0]["changes_sha256"] = wrong_hash
    res_m3a = compare_replay(blind_replay, mut_replay)
    results["mutation_3a_wrong_replacement_seed"] = {
        "description": "Replace draw hash of (t=0, 10%) using seed 820001 instead of 820000",
        "detected": not res_m3a["passed"],
        "mismatch_count": res_m3a["mismatch_count"],
        "wrong_hash": wrong_hash,
    }

    # Mutation 3b: Wrong interval bootstrap seed (880001 instead of 880000)
    blind_err = read_csv(BLIND / "errors.csv")
    diff_cube = np.zeros((100, 5, 3), dtype=np.float64)
    rep_i = {m: i for i, m in enumerate(METHODS)}
    rate_j = {p: j for j, p in enumerate(RATES)}
    for r in blind_err:
        diff_cube[int(r["t"]), rep_i[r["representation"]], rate_j[int(r["percent"])]] = float(r["primary_difference"])
    chosen_wrong = np.random.default_rng(880_001).integers(0, 100, size=(10_000, 1, 100))
    mut_primary_seed = deepcopy(off_primary)
    families = {"none": (), "tfidf": ("tfidf",), "minilm": ("minilm",), "bge": ("bge",), "qwen": ("qwen", "qwen4b")}
    for r in mut_primary_seed:
        members = families[r["excluded"]]
        mask = [m not in members for m in METHODS]
        bv = diff_cube[:, mask, :].mean(axis=(1, 2))
        boot = bv[chosen_wrong].mean(axis=(1, 2))
        lo, hi = np.percentile(boot, (2.5, 97.5), method="linear")
        r["low"] = repr(float(lo))
        r["high"] = repr(float(hi))
    res_m3b = compare_primary(blind_primary, mut_primary_seed)
    results["mutation_3b_wrong_interval_seed"] = {
        "description": "Recompute primary.csv bootstrap intervals using seed 880001 instead of 880000",
        "detected": not res_m3b["passed"],
        "max_abs_diff": res_m3b["max_abs_diff"],
    }

    all_detected = all(v["detected"] for v in results.values())
    return {"all_mutations_detected": all_detected, "cases": results}


def main() -> None:
    blind_sim = read_csv(BLIND / "simulations.csv")
    off_sim = read_csv(OFFICIAL / "simulations.csv")
    blind_replay = read_csv(BLIND / "replay.csv")
    off_replay = read_csv(OFFICIAL / "replay.csv")
    blind_params = read_csv(BLIND / "parameters.csv")
    off_params = read_csv(OFFICIAL / "parameters.csv")
    blind_err = read_csv(BLIND / "errors.csv")
    off_err = read_csv(OFFICIAL / "errors.csv")
    blind_primary = read_csv(BLIND / "primary.csv")
    off_primary = read_csv(OFFICIAL / "primary.csv")
    blind_by_rep = read_csv(BLIND / "by_representation.csv")
    off_by_rep = read_csv(OFFICIAL / "by_representation.csv")

    report = {
        "blind_sha256_integrity": verify_blind_hashes(),
        "simulations": compare_simulations(blind_sim, off_sim),
        "clean_q2_vs_step2_descriptive": compare_clean_vs_step2(blind_sim),
        "replay": compare_replay(blind_replay, off_replay),
        "parameters": compare_parameters(blind_params, off_params),
        "errors": compare_errors(blind_err, off_err),
        "primary": compare_primary(blind_primary, off_primary),
        "by_representation": compare_by_rep(blind_by_rep, blind_err, off_by_rep),
        "checksums_and_run_json": check_official_checksums_and_run_json(),
        "mutations": run_mutations(blind_sim, off_sim, blind_replay, off_replay, blind_primary, off_primary),
    }

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
