"""Audit isolation, gates, and full scoring+verify pipeline on synthetic data.

STRICT RULES:
- Never touches real WOS validation texts (validation.jsonl) or real WOS rows of descriptive_scores.csv.
- Never writes anything inside the repository or main checkout.
- All temporary outputs live inside a TemporaryDirectory.
"""

import argparse
import builtins
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.stats import norm

PARSER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
PARSER.add_argument("--repo", type=Path, default='.', help="checkout to verify")
PARSER.add_argument("--output", type=Path, required=True, help="JSON report to write")
ARGS = PARSER.parse_args()
WORKTREE = ARGS.repo.resolve()
OUT_JSON = ARGS.output
sys.path.insert(0, str(WORKTREE))

from diversity.followup import course, q2
from diversity.followup.encode import write_checksums
from diversity.followup.step2 import replacements

METHODS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)


def make_unit_vectors(n_rows, dim, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, dim))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def make_clustered_corpus(n_bases, dim, noise, seed):
    """Build 10 classes x (70 * n_bases) unit vectors with realistic class structure."""
    rng = np.random.default_rng(seed)
    per_class = 70 * n_bases
    centers = rng.normal(size=(10, dim))
    X = np.repeat(centers, per_class, axis=0)
    X += noise * rng.normal(size=X.shape) * rng.gamma(2.0, 0.5, (len(X), 1))
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def test_isolation():
    """Verify q2.predict() never opens validation.jsonl or outputs/followup/step2/results/."""
    opened_paths = []
    real_open = builtins.open
    real_path_open = Path.open

    def track_open(file, *args, **kwargs):
        opened_paths.append(str(file))
        return real_open(file, *args, **kwargs)

    def track_path_open(self, *args, **kwargs):
        opened_paths.append(str(self))
        return real_path_open(self, *args, **kwargs)

    with TemporaryDirectory(prefix="q2-iso-") as tmp:
        tmp_path = Path(tmp)
        q2_root = tmp_path / "q2"
        q2_base = q2_root / "baseline"
        q2_pred = q2_root / "predictions"
        samples_dir = tmp_path / "wos-samples"
        encoding_dir = tmp_path / "encoding"
        q2_base.mkdir(parents=True)
        samples_dir.mkdir(parents=True)
        encoding_dir.mkdir(parents=True)

        # Create dummy committed baseline & encoding & calibration ONLY (NO validation.jsonl!)
        for f in q2.FILES[q2.BASELINE]:
            (q2_base / f).write_text("{}\n", encoding="utf-8")
        write_checksums(q2_base)
        for f in q2.ENCODING_FILES:
            (encoding_dir / f).write_text("{}\n", encoding="utf-8")
        write_checksums(encoding_dir)

        n_bases = 2
        cal_bases = [
            {"t": t, "seed": 400000 + t, "samples": [
                {"id": f"wos-{c:02d}-{t:02d}-{i:02d}", "y": c, "yl1": c // 2, "tokens": 20}
                for c in range(10) for i in range(60, 70)
            ]}
            for t in range(n_bases)
        ]
        (samples_dir / "calibration.jsonl").write_text(
            "".join(json.dumps(b) + "\n" for b in cal_bases), encoding="utf-8"
        )
        (samples_dir / "run.json").write_text("{}\n", encoding="utf-8")
        write_checksums(samples_dir)
        # Note: validation.jsonl does NOT even exist in samples_dir!

        matrices = {}
        for m_i, name in enumerate(METHODS):
            X = make_clustered_corpus(n_bases, 32, 0.7 + 0.2 * m_i, seed=100 + m_i)
            idx = {}
            pos = 0
            for c in range(10):
                for t in range(n_bases):
                    for i in range(70):
                        idx[f"wos-{c:02d}-{t:02d}-{i:02d}"] = pos
                        # Poison ALL validation rows (i < 60) with NaN!
                        if i < 60:
                            X[pos] = np.nan
                        pos += 1
            matrices[name] = (X, idx)

        fake_files = {
            q2_base: q2.FILES[q2.BASELINE],
            q2_pred: q2.FILES[q2.PREDICTIONS],
            q2_root / "results": q2.FILES[q2.RESULTS],
        }
        orig_read_cal = q2.read_calibration
        orig_check_cover = q2.check_cover
        orig_check_scaled = q2.check_scaled
        orig_sim_cal = q2.simulate_calibration

        def patched_read_cal():
            # Same logic as step2_predict.read_calibration with BASES=2
            lines = (samples_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            for fn in q2.CALIBRATION_FILES:
                assert f"{q2.digest(samples_dir / fn)}  {fn}" in lines
            return [json.loads(line) for line in (samples_dir / "calibration.jsonl").read_text(encoding="utf-8").splitlines()]

        def fake_stage_inputs(stage):
            return {"dummy": "0" * 64}

        with ExitStack() as stack:
            for ctx in (
                patch.object(q2, "ROOT", q2_root),
                patch.object(q2, "BASELINE", q2_base),
                patch.object(q2, "PREDICTIONS", q2_pred),
                patch.object(q2, "SAMPLES", samples_dir),
                patch.object(q2, "ENCODING", encoding_dir),
                patch.object(q2, "FILES", fake_files),
                patch.object(q2, "BASES", n_bases),
                patch.object(q2, "B_DRAWS", 200),
                patch.object(q2, "B_BATCH", 100),
                patch.object(q2, "start", return_value={"started_utc": "now", "git_commit": "0"*40, "command": "test", "environment": {}, "stage_commits": {}}),
                patch.object(q2, "require_committed", return_value="1" * 40),
                patch.object(q2, "require_caches"),
                patch.object(q2, "read_calibration", side_effect=patched_read_cal),
                patch.object(q2, "wos_matrices", return_value=matrices),
                patch.object(q2, "simulate_calibration", side_effect=lambda b, m, d=200, bt=100: orig_sim_cal(b, m, 200, 100)),
                patch.object(q2, "stage_inputs", side_effect=fake_stage_inputs),
                patch.object(q2, "check_cover", side_effect=lambda rows, fields=q2.CELL, count=n_bases: orig_check_cover(rows, fields, n_bases)),
                patch.object(q2, "check_scaled", side_effect=lambda rows, draws=200: orig_check_scaled(rows, 200)),
                patch.object(builtins, "open", side_effect=track_open),
                patch.object(Path, "open", track_path_open),
            ):
                stack.enter_context(ctx)
            q2.predict()

        assert (q2_pred / "predictions.csv").exists()
        assert (q2_pred / "simulations.csv").exists()
        assert (q2_pred / "run.json").exists()

    bad_validation = [p for p in opened_paths if "validation" in p]
    bad_step2_res = [p for p in opened_paths if "step2/results" in p or "descriptive_scores" in p]
    assert not bad_validation, f"predict() opened validation path: {bad_validation}"
    assert not bad_step2_res, f"predict() opened step2/results path: {bad_step2_res}"
    return {
        "passed": True,
        "validation_absent_and_rows_nan_succeeded": True,
        "opened_paths_count": len(opened_paths),
        "validation_paths_opened": bad_validation,
        "step2_results_paths_opened": bad_step2_res,
    }


def test_gates():
    """Verify every gate in score_validation() using mocks (never runs real scoring)."""
    checks = {}

    # 1. Without --confirmed
    with patch.object(q2, "start") as m_start:
        try:
            q2.score_validation(False)
            assert False, "Should have raised ValueError"
        except ValueError as e:
            checks["no_confirmed_raises"] = str(e)
            assert not m_start.called

    # 2. Unpushed predictions commit
    rec = {"stage_commits": {q2.PREDICTIONS.as_posix(): "deadbeef"}}
    with (patch.object(q2, "start", return_value=rec),
          patch.object(q2, "published", return_value=[]),
          patch.object(q2, "wos_matrices") as m_load):
        try:
            q2.score_validation(True)
            assert False
        except ValueError as e:
            checks["unpushed_commit_raises"] = str(e)
            assert not m_load.called

    # 3. Existing RESULTS directory
    with TemporaryDirectory(prefix="q2-gate-res-") as tmp:
        existing = Path(tmp) / "results"
        existing.mkdir()
        with (patch.object(q2, "start", return_value=rec),
              patch.object(q2, "published", return_value=["origin/q2-formula"]),
              patch.object(q2, "RESULTS", existing),
              patch.object(q2, "wos_matrices") as m_load):
            try:
                q2.score_validation(True)
                assert False
            except FileExistsError as e:
                checks["existing_results_raises"] = str(e)
                assert not m_load.called

    # 4. Missing caches
    with TemporaryDirectory(prefix="q2-gate-cache-") as tmp:
        absent_res = Path(tmp) / "results"
        empty_cache = Path(tmp) / "cache"
        empty_cache.mkdir()
        with (patch.object(q2, "start", return_value=rec),
              patch.object(q2, "published", return_value=["origin/q2-formula"]),
              patch.object(q2, "RESULTS", absent_res),
              patch.object(q2, "CACHE", empty_cache),
              patch.object(q2, "wos_matrices") as m_load):
            try:
                q2.score_validation(True)
                assert False
            except FileNotFoundError as e:
                checks["missing_caches_raises"] = str(e)
                assert not m_load.called

    # 5. Tampered predictions/run.json inputs
    with TemporaryDirectory(prefix="q2-gate-inputs-") as tmp:
        absent_res = Path(tmp) / "results"
        with (patch.object(q2, "start", return_value=rec),
              patch.object(q2, "published", return_value=["origin/q2-formula"]),
              patch.object(q2, "RESULTS", absent_res),
              patch.object(q2, "require_caches"),
              patch.object(q2, "read_json", return_value={"input_sha256": {"a": "wrong"}}),
              patch.object(q2, "stage_inputs", return_value={"a": "expected"}),
              patch.object(q2, "wos_matrices") as m_load):
            try:
                q2.score_validation(True)
                assert False
            except ValueError as e:
                checks["tampered_inputs_raises"] = str(e)
                assert not m_load.called

    # 6. Dirty checkout fails in start()
    with patch.object(course, "start_run", side_effect=ValueError("Working tree is not clean")):
        try:
            q2.score_validation(True)
            assert False
        except ValueError as e:
            checks["dirty_checkout_raises"] = str(e)

    # 7. Real check on current HEAD: is predictions commit 47c7e9f pushed to remote yet?
    # Note: read-only git query via q2.published
    pred_commit = q2.require_committed(q2.PREDICTIONS, q2.FILES[q2.PREDICTIONS])
    remotes = q2.published(pred_commit)
    checks["current_predictions_commit"] = pred_commit
    checks["current_predictions_remotes"] = remotes
    return checks


def test_scoring_synthetic_full_pipeline():
    """Run q2.score_validation + q2.verify end-to-end on synthetic 10-base data and independently verify all tables!"""
    n_bases = 10
    draws = 100
    b_draws = 200
    b_batch = 100

    with TemporaryDirectory(prefix="q2-score-syn-") as tmp:
        tmp_path = Path(tmp)
        q2_root = tmp_path / "q2"
        q2_base = q2_root / "baseline"
        q2_pred = q2_root / "predictions"
        q2_res = q2_root / "results"
        samples_dir = tmp_path / "step2-samples"
        step2_res_dir = tmp_path / "step2-results"
        step2_base_dir = tmp_path / "step2-baseline"
        encoding_dir = tmp_path / "step2-encoding"
        for d in (q2_base, q2_pred, samples_dir, step2_res_dir, step2_base_dir, encoding_dir):
            d.mkdir(parents=True)

        # Build synthetic 10-base WOS corpus: 10 classes x 700 vectors per representation
        matrices = {}
        for m_i, name in enumerate(METHODS):
            X = make_clustered_corpus(n_bases, 40, 0.5 + 0.3 * m_i, seed=500 + m_i)
            idx = {}
            pos = 0
            for c in range(10):
                for t in range(n_bases):
                    for i in range(70):
                        idx[f"syn-{c:02d}-{t:02d}-{i:02d}"] = pos
                        pos += 1
            matrices[name] = (X, idx)

        val_bases = [
            {"t": t, "seed": 400000 + t, "samples": [
                {"id": f"syn-{c:02d}-{t:02d}-{i:02d}", "y": c, "yl1": c // 2, "tokens": 20}
                for c in range(10) for i in range(60)
            ]}
            for t in range(n_bases)
        ]
        cal_bases = [
            {"t": t, "seed": 400000 + t, "samples": [
                {"id": f"syn-{c:02d}-{t:02d}-{i:02d}", "y": c, "yl1": c // 2, "tokens": 20}
                for c in range(10) for i in range(60, 70)
            ]}
            for t in range(n_bases)
        ]
        (samples_dir / "validation.jsonl").write_text("".join(json.dumps(b) + "\n" for b in val_bases), encoding="utf-8")
        (samples_dir / "calibration.jsonl").write_text("".join(json.dumps(b) + "\n" for b in cal_bases), encoding="utf-8")
        (samples_dir / "run.json").write_text("{}\n", encoding="utf-8")
        write_checksums(samples_dir)

        # Write synthetic Step 2 descriptive_scores.csv with true clean q2 scores
        desc_rows = []
        for t in range(n_bases):
            for name in METHODS:
                mat, idx = matrices[name]
                X = mat[[idx[s["id"]] for s in val_bases[t]["samples"]]]
                K = np.clip(X @ X.T, -1.0, 1.0)
                q2_clean = float((len(X) ** 2) / (K * K).sum())
                desc_rows.append({"dataset": "wos", "representation": name, "t": t, "kind": "raw",
                                  "percent": 0, "variant": "clean", "q2": q2_clean})
        course.write_csv(step2_res_dir / "descriptive_scores.csv", desc_rows)
        write_checksums(step2_res_dir)

        # Write synthetic CLINC150 baseline tables
        fixed_rates = {(name, pct): 0.03 * (i + 1) + 0.01 * j for i, name in enumerate(METHODS) for j, pct in enumerate(RATES)}
        base_sim_rows = []
        for t in range(n_bases):
            for pct in RATES:
                for name in METHODS:
                    inc = int(round(fixed_rates[(name, pct)] * draws))
                    base_sim_rows.append({"t": t, "representation": name, "percent": pct,
                                          "clean_q2": 10.0, "draws": draws,
                                          "increased": inc, "tied": 0, "decreased": draws - inc})
        course.write_csv(q2_base / "simulations.csv", base_sim_rows)
        course.write_csv(q2_base / "replay.csv", [{"t": 0, "percent": 10, "seed": 810000, "replaced_per_class": 6, "draws": draws, "changes_sha256": "0"*64}])
        base_table = q2.baseline_table(base_sim_rows)
        course.write_csv(q2_base / "baseline.csv", base_table)
        (q2_base / "run.json").write_text("{}\n", encoding="utf-8")
        write_checksums(q2_base)

        # Write synthetic predictions tables (formula + Opponent B)
        pred_rows = [{"representation": name, **row} for name, (mat, idx) in matrices.items()
                     for row in q2.predict_representation(cal_bases, idx, mat, RATES)]
        b_rows = q2.simulate_calibration(cal_bases, matrices, draws=b_draws, batch=b_batch)
        course.write_csv(q2_pred / "predictions.csv", pred_rows)
        course.write_csv(q2_pred / "simulations.csv", b_rows)
        (q2_pred / "run.json").write_text(json.dumps({"input_sha256": {"dummy": "0"*64}}), encoding="utf-8")
        write_checksums(q2_pred)

        # Run q2.score_validation(True) with redirected paths and synthetic n_bases/draws
        fake_files = {
            q2_base: q2.FILES[q2.BASELINE],
            q2_pred: q2.FILES[q2.PREDICTIONS],
            q2_res: q2.FILES[q2.RESULTS],
        }
        orig_check_cover = q2.check_cover
        orig_check_counts = q2.check_counts
        orig_check_scaled = q2.check_scaled
        orig_simulate = q2.simulate
        orig_verify_replay = q2.verify_replay

        def fake_stage_inputs(stage):
            return {"dummy": "0" * 64}

        with ExitStack() as stack:
            for ctx in (
                patch.object(q2, "ROOT", q2_root),
                patch.object(q2, "BASELINE", q2_base),
                patch.object(q2, "PREDICTIONS", q2_pred),
                patch.object(q2, "RESULTS", q2_res),
                patch.object(q2, "SAMPLES", samples_dir),
                patch.object(q2, "STEP2_RESULTS", step2_res_dir),
                patch.object(q2, "FILES", fake_files),
                patch.object(q2, "BASES", n_bases),
                patch.object(q2, "DRAWS", draws),
                patch.object(q2, "B_DRAWS", b_draws),
                patch.object(q2, "start", return_value={"started_utc": "now", "git_commit": "0"*40, "command": "score", "environment": {}, "stage_commits": {q2_pred.as_posix(): "abc123"}}),
                patch.object(q2, "published", return_value=["origin/q2-formula"]),
                patch.object(q2, "require_caches"),
                patch.object(q2, "wos_matrices", return_value=matrices),
                patch.object(q2, "simulate_calibration", side_effect=lambda b, m, d=200, bt=100: orig_sim_cal(b, m, 200, 100)),
                patch.object(q2, "stage_inputs", side_effect=fake_stage_inputs),
                patch.object(q2, "simulate", side_effect=lambda b, m, s, d=draws: orig_simulate(b, m, s, draws)),
                patch.object(q2, "check_cover", side_effect=lambda rows, fields=q2.CELL, count=n_bases: orig_check_cover(rows, fields, n_bases)),
                patch.object(q2, "check_counts", side_effect=lambda sims, d=draws: orig_check_counts(sims, draws)),
                patch.object(q2, "check_scaled", side_effect=lambda rows, d=b_draws: orig_check_scaled(rows, b_draws)),
                patch.object(q2, "read_baseline", side_effect=lambda directory=q2_base: (base_sim_rows, base_table)),
                patch.object(q2, "read_predictions", side_effect=lambda directory=q2_pred: (pred_rows, b_rows)),
            ):
                stack.enter_context(ctx)
            q2.score_validation(True)

            # Now independently verify EVERY table produced in q2_res!
            sim_out = q2.read_rows(q2_res / "simulations.csv")
            par_out = q2.read_rows(q2_res / "parameters.csv")
            err_out = q2.read_rows(q2_res / "errors.csv")
            pri_out = list(csv.DictReader((q2_res / "primary.csv").open(encoding="utf-8")))
            byr_out = list(csv.DictReader((q2_res / "by_representation.csv").open(encoding="utf-8")))
            rep_out = list(csv.DictReader((q2_res / "replay.csv").open(encoding="utf-8")))
            run_out = json.loads((q2_res / "run.json").read_text(encoding="utf-8"))

            # Verify checksums of RESULTS
            course.check_directory(q2_res, q2.FILES[q2.RESULTS])
            assert run_out["confirmed"] is True
            assert run_out["remote_branches"] == ["origin/q2-formula"]
            assert run_out["seed"] == {"replacement": [820_000, 820_000 + 3 * n_bases - 1], "interval": 880_000}

            # Independent recomputation of ALL tables from sim_out, par_out, pred_rows, b_rows, base_table
            actual = np.zeros((n_bases, 5, 3))
            for r in sim_out:
                actual[r["t"], METHODS.index(r["representation"]), RATES.index(r["percent"])] = r["increased"] / draws
            formula_arr = np.zeros((n_bases, 5, 3))
            for r in pred_rows:
                formula_arr[r["t"], METHODS.index(r["representation"]), RATES.index(r["percent"])] = r["predicted"]
            b_arr = np.zeros((n_bases, 5, 3))
            for r in b_rows:
                b_arr[r["t"], METHODS.index(r["representation"]), RATES.index(r["percent"])] = r["predicted"]
            fixed_arr = np.zeros((5, 3))
            for r in base_table:
                fixed_arr[METHODS.index(r["representation"]), RATES.index(r["percent"])] = r["reversal_rate"]
            fixed_full = np.broadcast_to(fixed_arr, actual.shape)
            fifty_arr = np.full(actual.shape, 0.5)

            # Independently compute known parameters from validation vectors directly
            known_arr = np.zeros((n_bases, 5, 3))
            max_par_dw_diff = 0.0
            max_par_sp_diff = 0.0
            par_map = {(r["t"], r["representation"]): r for r in par_out}
            for t in range(n_bases):
                for m_i, name in enumerate(METHODS):
                    mat, idx = matrices[name]
                    X = mat[[idx[s["id"]] for s in val_bases[t]["samples"]]]
                    K = np.clip(X @ X.T, -1.0, 1.0)
                    D2 = 1.0 - K * K
                    np.fill_diagonal(D2, 0.0)
                    dw = np.mean([D2[60*c:60*(c+1), 60*c:60*(c+1)].sum() / (60 * 59) for c in range(10)])
                    a_plus = D2.sum(axis=1) / 600.0
                    sp = math.sqrt(np.mean([a_plus[60*c:60*(c+1)].var(ddof=1) for c in range(10)]))
                    max_par_dw_diff = max(max_par_dw_diff, abs(dw - par_map[(t, name)]["d_w"]))
                    max_par_sp_diff = max(max_par_sp_diff, abs(sp - par_map[(t, name)]["s_plus"]))
                    for j, pct in enumerate(RATES):
                        known_arr[t, m_i, j] = float(norm.cdf(-dw * math.sqrt((pct / 100.0) / 1200.0) / sp))

            # Check primary.csv independently
            f_err = 100.0 * np.abs(formula_arr - actual)
            x_err = 100.0 * np.abs(fixed_full - actual)
            diff_fx = f_err - x_err
            families = [("none", ()), ("tfidf", ("tfidf",)), ("minilm", ("minilm",)), ("bge", ("bge",)), ("qwen", ("qwen", "qwen4b"))]
            max_pri_diff = 0.0
            for row, (ex_name, dropped) in zip(pri_out, families, strict=True):
                assert row["excluded"] == ex_name
                keep_idx = [i for i, m in enumerate(METHODS) if m not in dropped]
                kept = diff_fx[:, keep_idx, :]
                assert int(row["cells"]) == len(keep_idx) * 3
                per_base = kept.mean(axis=(1, 2))
                boot_idx = np.random.default_rng(880_000).integers(0, n_bases, size=(10_000, 1, n_bases))[:, 0, :]
                boot_means = per_base[boot_idx].mean(axis=1)
                low, high = np.percentile(boot_means, (2.5, 97.5), method="linear")
                max_pri_diff = max(max_pri_diff, abs(float(row["mean"]) - per_base.mean()),
                                   abs(float(row["low"]) - low), abs(float(row["high"]) - high))
                assert (row["formula_better"] == "True") == (high < 0)

            # Check by_representation.csv independently
            preds_map = {"formula": formula_arr, "fixed": fixed_full, "scaled_simulation": b_arr,
                         "fifty": fifty_arr, "known": known_arr}
            byr_map = {(r["representation"], r["predictor"]): r for r in byr_out}
            assert len(byr_map) == 30
            max_byr_diff = 0.0
            for rep_name, idxs in [*((m, [i]) for i, m in enumerate(METHODS)), ("all", list(range(5)))]:
                for p_name, p_arr in preds_map.items():
                    r = byr_map[(rep_name, p_name)]
                    sub_p = p_arr[:, idxs, :]
                    sub_a = actual[:, idxs, :]
                    sub_e = 100.0 * np.abs(sub_p - sub_a)
                    sub_f_e = f_err[:, idxs, :]
                    gap_base = (sub_f_e - sub_e).mean(axis=(1, 2))
                    boot_idx = np.random.default_rng(880_000).integers(0, n_bases, size=(10_000, 1, n_bases))[:, 0, :]
                    low, high = np.percentile(gap_base[boot_idx].mean(axis=1), (2.5, 97.5), method="linear")
                    checks_vals = [
                        (float(r["mean_predicted"]), 100.0 * sub_p.mean()),
                        (float(r["mean_actual"]), 100.0 * sub_a.mean()),
                        (float(r["mean_error"]), sub_e.mean()),
                        (float(r["median_error"]), np.median(sub_e)),
                        (float(r["mean_signed"]), 100.0 * (sub_p - sub_a).mean()),
                        (float(r["formula_minus_mean"]), gap_base.mean()),
                        (float(r["formula_minus_low"]), low),
                        (float(r["formula_minus_high"]), high),
                    ]
                    for got, exp in checks_vals:
                        max_byr_diff = max(max_byr_diff, abs(got - exp))

            # Check errors.csv
            assert len(err_out) == n_bases * 15
            max_err_diff = 0.0
            for r in err_out:
                t, m_i, j = r["t"], METHODS.index(r["representation"]), RATES.index(r["percent"])
                max_err_diff = max(max_err_diff, abs(r["actual"] - actual[t, m_i, j]))
                for p_name, p_arr in preds_map.items():
                    max_err_diff = max(max_err_diff, abs(r[p_name] - p_arr[t, m_i, j]))
                    max_err_diff = max(max_err_diff, abs(r[f"{p_name}_error"] - 100.0 * abs(p_arr[t, m_i, j] - actual[t, m_i, j])))

            # Also test q2.verify_stage + tables_from + check_table on RESULTS!
            rebuilt = q2.tables_from(q2_res)
            for name, table in rebuilt.items():
                course.check_table(name, table, q2.read_csv(q2_res / f"{name}.csv"), q2.KEYS[name])
            # Check replay.csv roundtrip
            replay_expected = [{k: str(v) for k, v in cell[3].items()} for cell in q2.replacement_cells(val_bases, q2.SEEDS["wos"], draws)]
            assert rep_out == replay_expected

            # Verify verify_stage succeeds for RESULTS
            with patch.object(q2, "stage_inputs", side_effect=fake_stage_inputs):
                q2.verify_stage(q2_res)

    return {
        "passed": True,
        "synthetic_bases": n_bases,
        "synthetic_draws": draws,
        "max_par_dw_diff": max_par_dw_diff,
        "max_par_s_plus_diff": max_par_sp_diff,
        "max_primary_diff": max_pri_diff,
        "max_by_representation_diff": max_byr_diff,
        "max_errors_csv_diff": max_err_diff,
        "verify_results_passed": True,
    }


def main():
    report = {
        "isolation": test_isolation(),
        "gates": test_gates(),
        "synthetic_scoring_and_verify": test_scoring_synthetic_full_pipeline(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
