"""Compare blind audit outputs against committed outputs/followup/q2/results/,
verify SHA256SUMS and run.json input hashes, and run mutation discriminability tests.

Does NOT import diversity.followup.q2.

Rows are matched by key, so row order is reported but is not a failure condition. Every
table fails on a duplicate, missing, extra or unreadable key, on a different row count,
and on any value that is not a finite number. The exit status is 0 only when every
section passes and every planted mutation is detected.

2026-12-26: hardened after the post-audit review (Astra F4). The version that produced
q2-scoring-raw.json is the one committed in 80c92ab.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--repo", type=Path, default='.', help="checkout to verify")
PARSER.add_argument("--snapshot", type=Path, required=True, help="directory of the blind results")
PARSER.add_argument("--output", type=Path, required=True, help="JSON report to write")
REPO = BLIND = OFFICIAL = OUT_JSON = None  # Set by configure(), so that tests can import this file.

METHODS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
BASES, DRAWS, SIZE = 100, 10_000, 600
FAMILIES = ("none", "tfidf", "minilm", "bge", "qwen")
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
CELLS = {(t, name, percent) for t in range(BASES) for name in METHODS for percent in RATES}


def configure(repo: Path, snapshot: Path, output: Path) -> None:
    global REPO, BLIND, OFFICIAL, OUT_JSON
    REPO = repo.resolve()
    BLIND = snapshot
    OFFICIAL = REPO / "outputs/followup/q2/results"
    OUT_JSON = output


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finite(value) -> float:
    """A CSV number that must be finite. NaN, Inf, blanks and text raise ValueError."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"not a finite number: {value!r}")
    return number


def whole(value) -> int:
    number = finite(value)
    if number != int(number):
        raise ValueError(f"not a whole number: {value!r}")
    return int(number)


def gap(a, b):
    """|a - b|, or None when either side is not a finite number. None is counted as a failure,
    so a bad value can neither pass a tolerance test nor vanish inside max()."""
    try:
        return abs(finite(a) - finite(b))
    except (TypeError, ValueError):
        return None


def index_rows(blind_rows: list[dict], official_rows: list[dict], key, expected=None, official_key=None):
    """Map key -> row on both sides and report every key problem.

    A duplicate key would otherwise let one row silently replace another in the map."""
    report, maps = {"rows_blind": len(blind_rows), "rows_official": len(official_rows)}, {}
    passed = len(blind_rows) == len(official_rows)
    order = {}
    for side, rows, side_key in (("blind", blind_rows, key), ("official", official_rows, official_key or key)):
        pairs, invalid = [], []
        for number, row in enumerate(rows):
            try:
                pairs.append((side_key(row), row))
            except (KeyError, TypeError, ValueError) as error:
                invalid.append({"row": number, "error": str(error)})
        counts = Counter(k for k, _ in pairs)
        duplicates = sorted(k for k, c in counts.items() if c > 1)
        maps[side] = dict(pairs)
        order[side] = [k for k, _ in pairs]
        report[f"invalid_keys_{side}"] = invalid[:5]
        report[f"duplicate_keys_{side}"] = duplicates[:5]
        report[f"duplicate_key_count_{side}"] = len(duplicates)
        passed = passed and not invalid and not duplicates
    blind_keys, official_keys = set(maps["blind"]), set(maps["official"])
    missing, extra = sorted(official_keys - blind_keys), sorted(blind_keys - official_keys)
    report["keys_exact_match"] = not missing and not extra
    report["missing_in_blind"] = missing[:5]
    report["extra_in_blind"] = extra[:5]
    passed = passed and report["keys_exact_match"]
    if expected is not None:
        report["keys_match_expected_cells"] = official_keys == expected
        passed = passed and official_keys == expected
    report["row_order_exact_match"] = order["blind"] == order["official"]  # Reported only.
    report["keys_passed"] = passed
    return report, maps["blind"], maps["official"], sorted(blind_keys & official_keys)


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
    return {"checked": checked, "mismatches": mismatches, "passed": checked > 0 and not mismatches}


def simulation_key(r):
    return (whole(r["t"]), r["representation"], whole(r["percent"]))


def invalid_simulation_rows(rows: list[dict]) -> list[dict]:
    """Counts must be whole, non-negative and add up to DRAWS; clean_q2 must lie in [1, n]."""
    invalid = []
    for number, r in enumerate(rows):
        try:
            counts = [whole(r[col]) for col in ("increased", "tied", "decreased")]
            draws, clean = whole(r["draws"]), finite(r["clean_q2"])
            problem = (draws != DRAWS or min(counts) < 0 or sum(counts) != draws
                       or not 1 - 1e-10 <= clean <= SIZE + 1e-10)
        except (KeyError, TypeError, ValueError):
            problem = True
        if problem:
            invalid.append({"row": number, "values": dict(r)})
    return invalid


def compare_simulations(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    keys, b_map, o_map, common = index_rows(blind_rows, official_rows, simulation_key, CELLS)
    invalid = {"blind": invalid_simulation_rows(blind_rows), "official": invalid_simulation_rows(official_rows)}
    count_mismatches = []
    max_clean_abs = 0.0
    max_clean_rel = 0.0
    clean_tol_exceeded = 0
    for key in common:
        br, orow = b_map[key], o_map[key]
        for col in ("draws", "increased", "tied", "decreased"):
            if gap(br[col], orow[col]) != 0:
                count_mismatches.append({"key": key, "col": col, "blind": br[col], "official": orow[col]})
        ad = gap(br["clean_q2"], orow["clean_q2"])
        if ad is None or not ad <= 1e-10 + 1e-8 * abs(finite(orow["clean_q2"])):
            clean_tol_exceeded += 1
        if ad is not None:
            max_clean_abs = max(max_clean_abs, ad)
            max_clean_rel = max(max_clean_rel, ad / max(abs(finite(orow["clean_q2"])), 1e-30))
    return {
        **keys,
        "invalid_rows_blind": invalid["blind"][:5],
        "invalid_rows_official": invalid["official"][:5],
        "invalid_row_count": len(invalid["blind"]) + len(invalid["official"]),
        "count_mismatch_count": len(count_mismatches),
        "count_mismatches_sample": count_mismatches[:5],
        "max_clean_q2_abs_diff": max_clean_abs,
        "max_clean_q2_rel_diff": max_clean_rel,
        "clean_q2_exceeding_spec_tol": clean_tol_exceeded,
        "passed": (keys["keys_passed"] and not invalid["blind"] and not invalid["official"]
                   and len(count_mismatches) == 0 and clean_tol_exceeded == 0),
    }


def compare_replay(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    expected = {(t, percent) for t in range(BASES) for percent in RATES}
    keys, b_map, o_map, common = index_rows(
        blind_rows, official_rows, lambda r: (whole(r["t"]), whole(r["percent"])), expected)
    mismatches = []
    for key in common:
        if b_map[key] != o_map[key]:
            mismatches.append({"key": key, "blind": b_map[key], "official": o_map[key]})
    return {
        **keys,
        "mismatch_count": len(mismatches),
        "mismatches_sample": mismatches[:5],
        "passed": keys["keys_passed"] and len(mismatches) == 0,
    }


def compare_values(b_map, o_map, common, col_pairs):
    """Largest absolute gap per official column, and how many pairs were not finite numbers."""
    max_abs = {off_col: 0.0 for _, off_col in col_pairs}
    invalid = 0
    for key in common:
        for b_col, off_col in col_pairs:
            ad = gap(b_map[key].get(b_col), o_map[key].get(off_col))
            if ad is None:
                invalid += 1
            else:
                max_abs[off_col] = max(max_abs[off_col], ad)
    return max_abs, invalid


def compare_parameters(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    expected = {(t, name) for t in range(BASES) for name in METHODS}
    keys, b_map, o_map, common = index_rows(
        blind_rows, official_rows, lambda r: (whole(r["t"]), r["representation"]), expected)
    max_abs, invalid = compare_values(b_map, o_map, common, [("d_w", "d_w"), ("s_plus", "s_plus")])
    max_rel = {"d_w": 0.0, "s_plus": 0.0}
    for key in common:
        for col in max_rel:
            ad = gap(b_map[key][col], o_map[key][col])
            if ad is not None:
                max_rel[col] = max(max_rel[col], ad / max(abs(finite(o_map[key][col])), 1e-30))
    return {
        **keys,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "nonfinite_value_count": invalid,
        "passed": keys["keys_passed"] and invalid == 0 and max(max_abs.values()) <= 1e-13,
    }


def compare_errors(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    keys, b_map, o_map, common = index_rows(blind_rows, official_rows, simulation_key, CELLS)
    col_pairs = [("actual", "actual")]
    for off_p, (b_p, b_err, off_err) in PRED_MAP.items():
        col_pairs.append((b_p, off_p))
        col_pairs.append((b_err, off_err))
    max_abs, invalid = compare_values(b_map, o_map, common, col_pairs)
    return {
        **keys,
        "max_abs_diff": max_abs,
        "overall_max_abs_diff": max(max_abs.values()),
        "nonfinite_value_count": invalid,
        "passed": keys["keys_passed"] and invalid == 0 and max(max_abs.values()) <= 1e-12,
    }


def compare_primary(blind_rows: list[dict], official_rows: list[dict]) -> dict:
    keys, b_map, o_map, common = index_rows(blind_rows, official_rows, lambda r: r["excluded"], set(FAMILIES))
    mismatches = []
    for key in common:
        br, orow = b_map[key], o_map[key]
        if gap(br["cells"], orow["cells"]) != 0 or str(br["formula_better"]) != str(orow["formula_better"]):
            mismatches.append({"key": key, "blind": br, "official": orow})
    max_abs, invalid = compare_values(b_map, o_map, common, [(col, col) for col in ("mean", "low", "high")])
    return {
        **keys,
        "discrete_mismatches": mismatches,
        "max_abs_diff": max_abs,
        "overall_max_abs_diff": max(max_abs.values()),
        "nonfinite_value_count": invalid,
        "passed": keys["keys_passed"] and invalid == 0 and len(mismatches) == 0 and max(max_abs.values()) <= 1e-12,
    }


def compare_by_rep(blind_rows: list[dict], blind_err_rows: list[dict], official_rows: list[dict]) -> dict:
    # Also compute mean_predicted and mean_actual in percentage points from blind errors.csv
    by_group_vals = {}
    invalid = 0
    for r in blind_err_rows:
        for grp in (r["representation"], "all"):
            for off_p, (b_p, _, _) in PRED_MAP.items():
                try:
                    pair = (100.0 * finite(r[b_p]), 100.0 * finite(r["actual"]))
                except (KeyError, TypeError, ValueError):
                    invalid += 1
                    continue
                by_group_vals.setdefault((grp, off_p), []).append(pair)

    expected = {(name, predictor) for name in (*METHODS, "all") for predictor in PRED_MAP}
    keys, b_map, o_map, common = index_rows(
        blind_rows, official_rows, lambda r: (r["representation"], BLIND_TO_OFF_PRED[r["predictor"]]),
        expected, official_key=lambda r: (r["representation"], r["predictor"]))
    col_map = [
        ("mae", "mean_error"),
        ("median_ae", "median_error"),
        ("mean_signed_error", "mean_signed"),
        ("formula_minus_predictor", "formula_minus_mean"),
        ("diff_low", "formula_minus_low"),
        ("diff_high", "formula_minus_high"),
    ]
    max_abs, value_invalid = compare_values(b_map, o_map, common, col_map)
    invalid += value_invalid
    max_abs["mean_predicted"] = 0.0
    max_abs["mean_actual"] = 0.0

    for key in common:
        orow = o_map[key]
        if key not in by_group_vals:
            invalid += 1
            continue
        preds = [x[0] for x in by_group_vals[key]]
        acts = [x[1] for x in by_group_vals[key]]
        for col, values in (("mean_predicted", preds), ("mean_actual", acts)):
            ad = gap(float(np.mean(values)), orow[col])
            if ad is None:
                invalid += 1
            else:
                max_abs[col] = max(max_abs[col], ad)

    return {
        **keys,
        "max_abs_diff": max_abs,
        "overall_max_abs_diff": max(max_abs.values()),
        "nonfinite_value_count": invalid,
        "passed": keys["keys_passed"] and invalid == 0 and max(max_abs.values()) <= 1e-12,
    }


def compare_clean_vs_step2(blind_sim_rows: list[dict]) -> dict:
    step2_path = REPO / "outputs/followup/step2/results/descriptive_scores.csv"
    with step2_path.open("r", encoding="utf-8", newline="") as f:
        s2_rows = [row for row in csv.DictReader(f)
                   if row["dataset"] == "wos" and row["kind"] == "raw" and row["variant"] == "clean"]
    # Each (t, representation) appears once per rate in the blind table; all must agree with Step 2.
    blind_clean = {}
    conflicting = invalid = 0
    for r in blind_sim_rows:
        try:
            key = (whole(r["t"]), r["representation"])
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        if key in blind_clean and gap(blind_clean[key], r["clean_q2"]) != 0:
            conflicting += 1
        blind_clean.setdefault(key, r["clean_q2"])
    s2, duplicates = {}, 0
    for row in s2_rows:
        key = (whole(row["t"]), row["representation"])
        duplicates += key in s2
        s2[key] = row["q2"]
    expected = {(t, name) for t in range(BASES) for name in METHODS}
    keys_match = set(s2) == set(blind_clean) == expected
    max_abs = 0.0
    max_rel = 0.0
    for k in set(s2) & set(blind_clean):
        ad = gap(blind_clean[k], s2[k])
        if ad is None:
            invalid += 1
            continue
        max_abs = max(max_abs, ad)
        max_rel = max(max_rel, ad / max(abs(finite(s2[k])), 1e-30))
    return {
        "pairs_checked": len(blind_clean),
        "keys_exact_match": keys_match,
        "step2_duplicate_keys": duplicates,
        "blind_conflicting_clean_scores": conflicting,
        "nonfinite_value_count": invalid,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "passed": keys_match and not duplicates and not conflicting and invalid == 0 and max_abs <= 1e-10,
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


def run_mutations(blind_sim, off_sim, blind_replay, off_replay, blind_primary, off_primary,
                  blind_params=None, off_params=None) -> dict:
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

    results.update(planted_key_and_value_errors(blind_sim, off_sim, blind_params, off_params))
    all_detected = all(v["detected"] for v in results.values())
    return {"all_mutations_detected": all_detected, "cases": results}


def planted_key_and_value_errors(blind_sim, off_sim, blind_params=None, off_params=None) -> dict:
    """Cases the 80c92ab version accepted (Astra F4), plus related key and value errors."""
    results = {}
    wrong = deepcopy(off_sim[0])
    wrong["increased"] = str(int(wrong["increased"]) + 1)
    wrong["decreased"] = str(int(wrong["decreased"]) - 1)
    cases = {
        "mutation_4_duplicate_key": ("Insert a copy of the first row with a wrong count before it",
                                     [wrong] + deepcopy(off_sim)),
        "mutation_5_nan_clean_q2": ("Set clean_q2 of the first row to NaN", deepcopy(off_sim)),
        "mutation_6_missing_row": ("Drop the last row", deepcopy(off_sim[:-1])),
        "mutation_7_count_not_conserved": ("Add 1 to tied in the first row on both sides",
                                           deepcopy(off_sim)),
    }
    cases["mutation_5_nan_clean_q2"][1][0]["clean_q2"] = "nan"
    blind_7 = deepcopy(blind_sim)
    cases["mutation_7_count_not_conserved"][1][0]["tied"] = str(int(off_sim[0]["tied"]) + 1)
    blind_7[0]["tied"] = str(int(blind_sim[0]["tied"]) + 1)
    for name, (description, mutated) in cases.items():
        result = compare_simulations(blind_7 if name.startswith("mutation_7") else blind_sim, mutated)
        results[name] = {"description": description, "detected": not result["passed"]}
    if blind_params is not None and off_params is not None:
        mutated = deepcopy(off_params)
        mutated[0]["d_w"] = "nan"
        results["mutation_8_nan_parameter"] = {
            "description": "Set d_w of the first parameter row to NaN",
            "detected": not compare_parameters(blind_params, mutated)["passed"]}
    return results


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
        "mutations": run_mutations(blind_sim, off_sim, blind_replay, off_replay, blind_primary, off_primary,
                                   blind_params, off_params),
    }
    checks = report["checksums_and_run_json"]
    report["passed"] = (
        all(report[name]["passed"] for name in ("blind_sha256_integrity", "simulations",
                                                 "clean_q2_vs_step2_descriptive", "replay", "parameters",
                                                 "errors", "primary", "by_representation"))
        and all(item["passed"] for item in checks["sha256sums_dirs"].values())
        and checks["run_json_input_sha256_passed"]
        and report["mutations"]["all_mutations_detected"])

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("PASSED" if report["passed"] else "FAILED")
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    ARGS = PARSER.parse_args()
    configure(ARGS.repo, ARGS.snapshot, ARGS.output)
    main()
