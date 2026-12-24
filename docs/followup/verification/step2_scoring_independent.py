"""Independent WOS Step 2 audit. Run "blind" and seal its snapshot before "compare"."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import random
import resource
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

REPS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
VERSIONS = ("uniform", "3", "1")
FAMILIES = ("none", "tfidf", "minilm", "bge", "qwen")
SAMPLE = tuple(range(0, 100, 11))
N, DRAWS = 600, 10_000
ATOL, RTOL, EIG_ATOL = 1e-10, 1e-8, 1e-10
WOS_ARCHIVE = Path("data/followup/wos/WebOfScience.zip")
E8_ROWS = Path("outputs/followup/E8/rows.csv")
STEP = Path("outputs/followup/step2")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def emit(label, value):
    print(label, json.dumps(value, sort_keys=True), flush=True)


def tolerance(reference):
    return ATOL + RTOL * abs(reference)


def quantiles(values, probabilities):
    ordered = np.sort(values, axis=-1)
    indices = np.asarray(probabilities) * (ordered.shape[-1] - 1)
    lower = np.floor(indices).astype(int)
    upper = np.ceil(indices).astype(int)
    return ordered[..., lower] + (indices - lower) * (ordered[..., upper] - ordered[..., lower])


def resamples(seed):
    return np.random.default_rng(seed).integers(0, 100, size=(10_000, 1, 100))[:, 0]


def interval(boot):
    return quantiles(boot, (0.025, 0.975)).tolist()


def true_peak_mib():
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def eligible_samples(repo, step):
    rows = [dict((key, int(value)) for key, value in row.items()) for row in csv_rows(repo / E8_ROWS)]
    modal = defaultdict(lambda: [Counter(), Counter()])
    for row in rows:
        for tally, label in zip(modal[row["y"]], ("yl1", "yl2")):
            tally[row[label]] += 1
    modes = {y: tuple(min(counts, key=lambda k: (-counts[k], k)) for counts in pair)
             for y, pair in modal.items()}
    eligible = [row for row in rows if row["row"] == row["first_row"] and row["tokens"] <= 256
                and (row["yl1"], row["yl2"]) == modes[row["y"]]]
    assert len(rows) == 46_985 and len(eligible) == 20_917
    by_y = defaultdict(list)
    for row in eligible:
        by_y[row["y"]].append(row)
    by_domain = defaultdict(dict)
    for y, group in by_y.items():
        if len(group) >= 70:
            by_domain[modes[y][0]][y] = group
    assert len(by_domain) == 7 and sum(map(len, by_domain.values())) == 95
    ids = [f"wos-{row['row']:05d}" for row in eligible]
    assert [row["row"] for row in eligible] == sorted(row["row"] for row in eligible)
    manifests = []
    for part in ("validation", "calibration"):
        with (step / "wos-samples" / f"{part}.jsonl").open(encoding="utf-8") as f:
            manifests.append([json.loads(line) for line in f])
    assert all(len(rows) == 100 for rows in manifests)
    for t, (validation, calibration) in enumerate(zip(*manifests)):
        rng = random.Random(400_000 + t)
        val, cal = [], []
        for domain in rng.sample(sorted(by_domain), 5):
            for y in rng.sample(sorted(by_domain[domain]), 2):
                group = rng.sample(by_domain[domain][y], 70)
                expected = [{"id": f"wos-{row['row']:05d}", "y": y, "yl1": domain,
                             "tokens": row["tokens"]} for row in group]
                val.extend(expected[:60])
                cal.extend(expected[60:])
        for observed, expected in ((validation, val), (calibration, cal)):
            assert (observed["t"], observed["seed"], observed["samples"]) == (t, 400_000 + t, expected), t
    emit("eligibility_and_samples", {"eligible": len(ids), "subdomains": 95, "verified_manifest_rows": 70_000})
    return ids, [[row["id"] for row in base["samples"]] for base in manifests[0]]


def default_matrix(repo, rep, eligible):
    if rep == "tfidf":
        wanted = {int(row_id[4:]) for row_id in eligible}

        def documents():
            with ZipFile(repo / WOS_ARCHIVE) as archive, archive.open("WOS46985/X.txt") as member:
                for index, line in enumerate(io.TextIOWrapper(member, encoding="utf-8")):
                    if index in wanted:
                        yield " ".join(line.lower().split())

        matrix = TfidfVectorizer(dtype=np.float64).fit_transform(documents())
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
        assert matrix.shape[0] == len(eligible) and np.all(np.isfinite(norms)) and np.all(norms > 0)
        matrix = matrix.multiply(1 / norms[:, None]).tocsr()
        return {row_id: i for i, row_id in enumerate(eligible)}, matrix, np.asarray(matrix.mean(axis=0)).ravel()
    cache = repo / "data/followup/wos-fp32" / ({"qwen": "qwen06b"}.get(rep, rep))
    ids = json.loads((cache / "row_ids.json").read_text(encoding="utf-8"))
    assert len(set(ids)) == len(ids) == len(eligible) and set(ids) == set(eligible)
    vectors = np.load(cache / "vectors.npy", mmap_mode="r", allow_pickle=False)
    assert vectors.dtype in (np.dtype('float32'), np.dtype('float64')) and vectors.ndim == 2 and len(vectors) == len(ids)
    matrix = np.empty(vectors.shape, dtype=np.float64)
    for start in range(0, len(ids), 1024):
        block = matrix[start:start + 1024]
        block[:] = vectors[start:start + 1024]
        lengths = np.linalg.norm(block, axis=1)
        assert np.all(np.isfinite(lengths)) and np.all(lengths > 0)
        block /= lengths[:, None]
    return {row_id: i for i, row_id in enumerate(ids)}, matrix, matrix.mean(axis=0)


def replacements(seed, m):
    order = np.argsort(np.random.default_rng(seed).random((DRAWS, 10, 60)), axis=2, kind="stable")
    changes = np.zeros(order.shape, dtype=np.int8)
    np.put_along_axis(changes, order[..., :m], -1, axis=2)
    np.put_along_axis(changes, order[..., m:2*m], 1, axis=2)
    return changes.reshape(DRAWS, N), order[0] + 60 * np.arange(10)[:, None]


def replacement_cache(directory):
    replay, orders = {}, {}
    cache = np.memmap(directory / "draws.bits", mode="w+", dtype=np.uint8, shape=(300, 2, DRAWS, N//8))
    for t in range(100):
        for j, rate in enumerate(RATES):
            i, m = 3*t + j, 60 * rate // 100
            seed = 410_000 + i
            changes, orders[t, rate] = replacements(seed, m)
            cache[i, 0] = np.packbits(changes == -1, axis=1)
            cache[i, 1] = np.packbits(changes == 1, axis=1)
            replay[t, rate] = (seed, m, hashlib.sha256(changes.tobytes(order="C")).hexdigest())
    cache.flush()
    return cache, replay, orders


def gram(values):
    kernel = values @ values.T
    return kernel.toarray() if sparse.issparse(kernel) else kernel


def check_gram(kernel):
    assert np.max(abs(kernel - kernel.T)) <= ATOL
    assert np.max(abs(np.diag(kernel) - 1)) <= ATOL


def distances(kernel):
    distance = 1 - np.clip(kernel, -1, 1)
    np.fill_diagonal(distance, 0)
    return distance


def scores(kernel):
    distance = distances(kernel)
    pair = float(distance.sum() / (N * (N - 1)))
    np.fill_diagonal(distance, np.inf)
    neighbor = float(distance.min(axis=1).mean())
    eig = np.linalg.eigvalsh(kernel / N)
    assert eig[0] >= -EIG_ATOL
    p = np.maximum(eig, 0)
    p /= p.sum()
    positive = p[p > 0]
    return [pair, neighbor, float(np.exp(-positive @ np.log(positive))),
            float(1 / (p @ p)), float(1 / p[-1]), float(eig[-1]), float(kernel.mean())]


def describe(kernel, values, mean, orders, t, rep):
    # This Gram formula is (x_i - mean) dot (x_j - mean), normalized by row.
    projection = np.asarray(values @ mean).ravel()
    centered = kernel - projection[:, None] - projection[None, :] + mean @ mean
    lengths = np.sqrt(np.diag(centered))
    assert np.all(np.isfinite(lengths)) and np.all(lengths > 0)
    centered /= lengths[:, None] * lengths[None, :]
    records = []
    for process, k in (("raw", kernel), ("centered", centered)):
        check_gram(k)
        records.append([t, rep, process, 0, "clean", *scores(k)])
        for rate in RATES:
            order = orders[t, rate]
            m = 60 * rate // 100
            for version in VERSIONS:
                sources = m if version == "uniform" else int(version)
                selection = order.copy()
                selection[:, :m] = order[:, m:m + sources][:, np.arange(m) % sources]
                indices = selection.ravel()
                records.append([t, rep, process, rate, version, *scores(k[np.ix_(indices, indices)])])
    return records


def simulation(values, packed, m, clean, factor, ridge):
    multiplicities = 1.0 + np.unpackbits(packed[1], axis=1) - np.unpackbits(packed[0], axis=1)
    summed = multiplicities @ factor
    squared = np.einsum("ij,ij->i", summed, summed) - ridge * (N + 20*m)
    dirty = (N*N - squared) / (N * (N - 1))
    explicit = np.repeat(np.arange(N), multiplicities[0].astype(int))
    assert len(explicit) == N
    direct = float(distances(gram(values[explicit])).sum() / (N * (N - 1)))
    residual = abs(direct - dirty[0])
    limit = tolerance(clean)
    assert residual <= limit
    rise, tie = dirty - clean > limit, abs(dirty - clean) <= limit
    # Keep the nearest approaches from both sides of the tolerance band.
    gap = abs(dirty - clean) - limit
    closest = []
    for mask in (gap <= 0, gap > 0):
        if mask.any():
            index = int(np.argmin(np.where(mask, abs(gap), np.inf)))
            closest.append([float(abs(gap[index])), index, float(dirty[index] - clean), limit])
        else:
            closest.append(None)
    return [int(rise.sum()), int(tie.sum()), int(DRAWS - rise.sum() - tie.sum())], residual, closest


def statistical_tables(step, simulations):
    prediction, actual = np.full((100, 5, 3), np.nan), np.full((100, 5, 3), np.nan)
    fixed = np.full((5, 3), np.nan)
    for row in csv_rows(step / "baseline/baseline.csv"):
        fixed[REPS.index(row["representation"]), RATES.index(int(row["percent"]))] = float(row["reversal_rate"])
    for row in csv_rows(step / "predictions/predictions.csv"):
        prediction[int(row["t"]), REPS.index(row["representation"]), RATES.index(int(row["percent"]))] = float(row["predicted"])
    for t, rep, rate, clean, count, *_ in simulations:
        actual[t, REPS.index(rep), RATES.index(rate)] = count / DRAWS
    assert all(np.all(np.isfinite(a) & (a >= 0) & (a <= 1)) for a in (prediction, actual, fixed))
    formula_abs, fixed_abs = 100 * abs(prediction - actual), 100 * abs(fixed - actual)
    diff = formula_abs - fixed_abs
    boot = resamples(480_000)
    primary = {}
    for excluded in FAMILIES:
        keep = [i for i, rep in enumerate(REPS)
                if excluded == "none" or (rep != excluded and (excluded != "qwen" or rep != "qwen4b"))]
        level = diff[:, keep, :].mean(axis=(1, 2))
        low, high = interval(level[boot].mean(axis=1))
        primary[excluded] = [3 * len(keep), float(level.mean()), low, high, high < 0]
    summary, gaps, errors = [], [], []
    probs = (0.25, 0.5, 0.75, 0.90)
    for i, rep in enumerate(REPS):
        for method, values in (("formula", formula_abs[:, i]), ("fixed", fixed_abs[:, i])):
            estimate = quantiles(values.ravel(), probs)
            sampled = quantiles(values[boot].reshape(10_000, -1), probs)
            summary.append([rep, method, *estimate.tolist(), *[interval(sampled[:, k]) for k in range(4)]])
        for j, rate in enumerate((*RATES, "all")):
            obs = actual[:, i, j] if j < 3 else actual[:, i].mean(axis=1)
            ref = fixed[i, j] if j < 3 else fixed[i].mean()
            gap = 100 * (obs - ref)
            gaps.append([rep, rate, float(100 * obs.mean()), float(100 * ref), float(gap.mean()),
                         *interval(gap[boot].mean(axis=1))])
        for t in range(100):
            for j, rate in enumerate(RATES):
                errors.append([t, rep, rate, prediction[t, i, j], fixed[i, j], actual[t, i, j],
                               formula_abs[t, i, j], fixed_abs[t, i, j], diff[t, i, j]])
    cell = diff.mean(axis=0)
    exploratory = {"negative_bases": int((diff.mean(axis=(1, 2)) < 0).sum()),
                   "nonnegative_cells": [[rep, rate, float(cell[i, j])] for i, rep in enumerate(REPS)
                                         for j, rate in enumerate(RATES) if cell[i, j] >= 0],
                   "cell_means": dict(zip(REPS, cell.tolist())),
                   "signed_formula_minus_actual_pp": dict(zip(REPS, (100*(prediction-actual)).mean(axis=(0, 2)).tolist()))}
    wrong_indices = np.random.default_rng(480_000).integers(0, diff.size, size=(10_000, diff.size))
    defects = {"swapped_sign": float(-diff.mean()),
               "cell_resampling_interval": interval(diff.ravel()[wrong_indices].mean(axis=1)),
               "wrong_bootstrap_seed_interval": interval(diff.mean(axis=(1, 2))[resamples(480_001)].mean(axis=1)),
               "wrong_replacement_seed_sha": hashlib.sha256(replacements(410_001, 6)[0].tobytes()).hexdigest()}
    return dict(primary=primary, error_summary=summary, rate_difference=gaps, errors=errors,
                exploratory=exploratory, defects=defects)


def blind(args):
    step = args.worktree / STEP
    ids, validation = eligible_samples(args.repo, step)
    simulations, descriptions = [], []
    direct_max, nearest = [0.0], [None, None]
    with tempfile.TemporaryDirectory(prefix="step2-independent-") as temp:
        packed, replay, orders = replacement_cache(Path(temp))
        emit("replacement_arrays", len(replay))
        for rep in REPS:
            start = perf_counter()
            index, matrix, mean = default_matrix(args.repo, rep, ids)
            for t, rows in enumerate(validation):
                values = matrix[[index[key] for key in rows]]
                kernel = gram(values)
                check_gram(kernel)
                clean = float(distances(kernel).sum() / (N * (N - 1)))
                ridge = 1e-10
                # K + ridge*I = L L^T, so ||multiplicities @ L||^2
                # equals the required squared norm plus ridge*||multiplicities||^2.
                factor = np.linalg.cholesky(kernel + ridge * np.eye(N))
                for j, rate in enumerate(RATES):
                    _, m, _ = replay[t, rate]
                    counts, residual, closest = simulation(values, packed[3*t+j], m, clean, factor, ridge)
                    simulations.append([t, rep, rate, clean, *counts])
                    if residual > direct_max[0]:
                        direct_max = [float(residual), t, rep, rate]
                    for side, approach in enumerate(closest):
                        if approach is not None and (nearest[side] is None or approach[0] < nearest[side][0]):
                            nearest[side] = [*approach, t, rep, rate]
                if t in SAMPLE:
                    descriptions.extend(describe(kernel, values, mean, orders, t, rep))
            emit("representation", {"name": rep, "seconds": round(perf_counter() - start, 3),
                                    "peak_mib": round(true_peak_mib(), 1)})
            del matrix
    stats = statistical_tables(step, simulations)
    snapshot = dict(simulations=simulations, replay=[[*key, *record] for key, record in replay.items()],
                    descriptions=descriptions, max_direct_residual=direct_max, nearest_boundary=nearest, **stats)
    with args.snapshot.open("x", encoding="utf-8") as output:
        json.dump(snapshot, output, allow_nan=False, sort_keys=True, separators=(",", ":"))
        output.write("\n")
    emit("sealed_snapshot_sha256", sha(args.snapshot))
    for key in ("primary", "exploratory", "max_direct_residual", "nearest_boundary", "defects"):
        emit(key, snapshot[key])


class Audit:
    def __init__(self):
        self.failures = 0

    def check(self, condition, label, detail=None):
        if not condition:
            self.failures += 1
            emit("FAIL " + label, detail)
        return bool(condition)

    def table(self, name, supplied, expected, keys, fields):
        def index(records):
            return {tuple(str(row[k]) for k in keys): row for row in records}
        official, independent = index(supplied), index(expected)
        self.check(len(official) == len(supplied), name + " duplicate official keys")
        self.check(len(independent) == len(expected), name + " duplicate independent keys")
        self.check(official.keys() == independent.keys(), name + " row keys",
                   {"official_only": sorted(official.keys() - independent.keys()),
                    "independent_only": sorted(independent.keys() - official.keys())})
        different, worst, numeric = [], None, 0
        for key in sorted(official.keys() & independent.keys()):
            for field in fields:
                got, want = official[key][field], independent[key][field]
                if isinstance(want, (float, np.floating)):
                    observed = float(got) if got != "" else float("nan")
                    numeric += 1
                    if np.isnan(want):
                        self.check(np.isnan(observed), name + " undefined value", [key, field, got])
                        continue
                    delta = observed - want
                    self.check(abs(delta) <= tolerance(observed), name + " numerical discrepancy",
                               [key, field, got, want, delta])
                    if delta:
                        different.append([key, field, delta])
                        if worst is None or abs(delta) > abs(worst[-1]):
                            worst = [key, field, observed, want, delta]
                else:
                    self.check(str(got).lower() == str(want).lower(), name + " exact discrepancy",
                               [key, field, got, want])
        emit("table", {"file": name, "rows": len(official), "numeric_fields": numeric,
                       "different_float_fields": len(different), "largest_float_delta": worst})
        # Preserve every binary64 discrepancy without hiding protocol-level failures.
        if different:
            emit("float_deltas " + name, different)


def expected_simulations(snapshot):
    return [dict(zip(("t", "representation", "percent", "clean_pairwise", "increased", "tied", "decreased"),
                     row), draws=DRAWS) for row in snapshot["simulations"]]


def expected_replay(snapshot):
    return [dict(zip(("t", "percent", "seed", "replaced_per_class", "changes_sha256"),
                     row), draws=DRAWS) for row in snapshot["replay"]]


def git(worktree, *arguments):
    import subprocess
    return subprocess.check_output(["git", "-C", str(worktree), *arguments], text=True).strip()


def manifests(audit, results):
    manifest = results / "SHA256SUMS"
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        audit.check(name not in entries, "SHA256SUMS duplicate", name)
        entries[name] = digest
    filenames = {path.name for path in results.iterdir() if path.name != manifest.name}
    audit.check(entries.keys() == filenames, "SHA256SUMS coverage", sorted(filenames ^ entries.keys()))
    for name, expected in entries.items():
        audit.check(sha(results / name) == expected, "SHA256SUMS content", name)
    emit("results_manifest", {"entries": len(entries), "sha256": sha(manifest)})


def git_provenance(audit, worktree, recorded_commit):
    relative = str(STEP / "results")
    result_commits = git(worktree, "log", "--full-history", "--format=%H", "--all", "HEAD", "--", relative).splitlines()
    audit.check(len(result_commits) == 1, "exactly one results commit", result_commits)
    prediction_commit = git(worktree, "rev-parse", "07cf074")
    prediction_tip = git(worktree, "log", "-1", "--format=%H", "--", str(STEP / "predictions"))
    audit.check(prediction_tip == prediction_commit, "prediction directory last commit", prediction_tip)
    audit.check(git(worktree, "merge-base", prediction_commit, recorded_commit) == prediction_commit,
                "predictions ancestor of recorded commit", [prediction_commit, recorded_commit])
    if result_commits:
        audit.check(git(worktree, "merge-base", prediction_commit, result_commits[0]) == prediction_commit
                    and prediction_commit != result_commits[0], "predictions precede results", result_commits)
        audit.check(git(worktree, "merge-base", recorded_commit, result_commits[0]) == recorded_commit,
                    "recorded commit ancestor of results", [recorded_commit, result_commits[0]])
    scopes = ("diversity", "tests")
    diff = git(worktree, "diff", "--stat", "d71c9d7", "HEAD", "--", *scopes)
    audit.check(not diff, "code changed since d71c9d7", diff)
    diff_at_run = git(worktree, "diff", "--stat", "d71c9d7", recorded_commit, "--", *scopes)
    audit.check(not diff_at_run, "recorded code changed since d71c9d7", diff_at_run)
    emit("git_provenance", {"recorded_commit": recorded_commit, "prediction_commit": prediction_commit,
                           "results_commits": result_commits, "code_diff_stat": diff,
                           "recorded_code_diff_stat": diff_at_run})


def plant_defects(audit, snapshot, official, replay):
    # Compare mutated copies under the same per-row checks, without modifying results.
    count_fields = ("increased", "tied", "decreased")
    source = next(row for row in official["simulations"] if
                  (row["t"], row["representation"], row["percent"]) == ("0", "tfidf", "10"))
    expected = next(row for row in expected_simulations(snapshot) if
                    (row["t"], row["representation"], row["percent"]) == (0, "tfidf", 10))
    counts = [int(source[field]) for field in count_fields]
    altered = [counts[0] + 1, counts[1], counts[2] - 1]
    want_counts = [expected[field] for field in count_fields]
    expected_primary = snapshot["primary"]["none"]
    proposed = snapshot["defects"]
    primary_row = next(row for row in official["primary"] if row["excluded"] == "none")
    primary_official = [float(primary_row[k]) for k in ("mean", "low", "high")]
    wrong_cell = proposed["cell_resampling_interval"]
    wrong_bootstrap = proposed["wrong_bootstrap_seed_interval"]
    correct_sha = replay[0]["changes_sha256"]
    wrong_sha = proposed["wrong_replacement_seed_sha"]
    planted = {
        "altered_count_preserving_total": [altered != want_counts, altered, want_counts],
        "swapped_formula_fixed": [abs(proposed["swapped_sign"] - expected_primary[1]) > tolerance(expected_primary[1]),
                                  proposed["swapped_sign"], primary_official[0]],
        "cell_level_resampling": [any(abs(a-b) > tolerance(b) for a, b in zip(wrong_cell, expected_primary[2:4])),
                                 wrong_cell, primary_official[1:]],
        "wrong_replacement_seed": [wrong_sha != correct_sha, wrong_sha, correct_sha],
        "wrong_bootstrap_seed": [any(abs(a-b) > tolerance(b) for a, b in zip(wrong_bootstrap, expected_primary[2:4])),
                                 wrong_bootstrap, primary_official[1:]],
    }
    for name, (detected, mutated, original) in planted.items():
        audit.check(detected, "missed planted defect", name)
        emit("planted_defect", {"name": name, "detected": detected, "mutated": mutated, "reference": original})


def p2_statistics(uniform, concentrated, boot):
    delta = concentrated - uniform
    higher = delta > tolerance(uniform)
    output = {"pairs": delta.size, "higher": int(higher.sum())}
    for name, values in (("higher_rate", higher), ("mean_difference", delta)):
        by_base = values.reshape(100, -1).mean(axis=1)
        output[name] = float(by_base.mean())
        output[name + "_low"], output[name + "_high"] = interval(by_base[boot].mean(axis=1))
    return output


def e4_statistics(clean, dirty, boot):
    # The first two columns are mean pairwise distance and Vendi q=infinity.
    up = dirty - clean > tolerance(clean)
    agrees = up[..., 0] == up[..., 1]
    a, b = up.reshape(-1, 2).mean(axis=0)
    chance = a*b + (1-a)*(1-b)
    by_base = agrees.reshape(100, -1).mean(axis=1)
    agreement = float(by_base.mean())
    low, high = interval(by_base[boot].mean(axis=1))
    relative = (dirty / clean - 1).reshape(-1, 2)
    spearman = (float(spearmanr(relative[:, 0], relative[:, 1]).statistic)
                if np.all(np.ptp(relative, axis=0) > 0) else float("nan"))
    return {"pairs": agrees.size, "agree": int(agrees.sum()), "agreement": agreement,
            "low": low, "high": high, "pairwise_up": int(up[..., 0].sum()),
            "vendi_inf_up": int(up[..., 1].sum()), "pairwise_up_rate": float(a),
            "vendi_inf_up_rate": float(b), "kappa": float((agreement - chance) / (1 - chance))
            if chance != 1 else float("nan"), "spearman": spearman}


METRICS = ("pairwise", "nearest_neighbor", "vendi", "q2", "qinf")
SCORE_FIELDS = (*METRICS, "lambda_max", "mean_norm2")
SCORE_KEYS = ("dataset", "t", "representation", "kind", "percent", "variant")


def table_rows(audit, directory, name, expected, keys):
    observed = csv_rows(directory / f"{name}.csv")
    audit.check(bool(observed) and observed[0].keys() == expected[0].keys(),
                name + " columns", [list(observed[0]) if observed else [], list(expected[0])])
    if observed and set(expected[0]).issubset(observed[0]):
        audit.table(name + ".csv", observed, expected, keys, [k for k in expected[0] if k not in keys])
    return observed


def descriptive_tables(audit, directory, snapshot):
    rows = csv_rows(directory / "descriptive_scores.csv")
    subset = [row for row in rows if row["dataset"] == "wos" and int(row["t"]) in SAMPLE]
    independent = [dict(zip(SCORE_KEYS + SCORE_FIELDS, ("wos", *record)))
                   for record in snapshot["descriptions"]]
    audit.check(rows[0].keys() == independent[0].keys(), "descriptive score columns", sorted(rows[0]))
    audit.table("descriptive_scores.csv WOS sample", subset, independent, SCORE_KEYS, SCORE_FIELDS)

    def score_key(row):
        return (row["dataset"], int(row["t"]), row["representation"], row["kind"],
                int(row["percent"]), row["variant"])

    index = {score_key(row): [float(row[k]) for k in SCORE_FIELDS] for row in rows}
    expected_keys = {(dataset, t, rep, kind, rate, version)
                     for dataset in ("wos", "clinc150") for t in range(100) for rep in REPS
                     for kind in ("raw", "centered") for rate, version in
                     [(0, "clean"), *((r, v) for r in RATES for v in VERSIONS)]}
    audit.check(len(index) == len(rows) and index.keys() == expected_keys, "descriptive score key grid",
                {"rows": len(rows), "duplicates": len(rows) - len(index),
                 "missing": sorted(expected_keys - index.keys()), "extra": sorted(index.keys() - expected_keys)})
    audit.check(np.all(np.isfinite(list(index.values()))), "nonfinite descriptive score")
    p2, e4, direction = [], [], []
    for dataset, seed in (("wos", 480_000), ("clinc150", 380_000)):
        boot = resamples(seed)
        for rep in REPS:
            for kind in ("raw", "centered"):
                def block(rate, version):
                    return np.asarray([index[dataset, t, rep, kind, rate, version] for t in range(100)])

                clean = block(0, "clean")
                clean_ratio = float(quantiles(clean[:, 6] / clean[:, 5], (0.5,))[0])
                agree_inputs = []
                for rate in RATES:
                    uniform = block(rate, "uniform")
                    for version in VERSIONS:
                        key = dict(dataset=dataset, percent=rate, variant=version, representation=rep, kind=kind)
                        dirty = uniform if version == "uniform" else block(rate, version)
                        if version == "uniform":
                            agree_inputs.append(dirty[:, [0, 4]])
                        else:
                            for j, metric in enumerate(METRICS):
                                counts = p2_statistics(uniform[:, j], dirty[:, j], boot)
                                change = dirty[:, j] - uniform[:, j]
                                tied = int(np.count_nonzero(abs(change) <= tolerance(uniform[:, j])))
                                higher = counts.pop("higher")
                                p2.append(dict(key, metric=metric, count=counts.pop("pairs"),
                                               higher=higher, tied=tied, lower=100 - higher - tied, **counts))
                        values = e4_statistics(clean[:, [0, 4]], dirty[:, [0, 4]], boot)
                        delta = dirty[:, [0, 4]] - clean[:, [0, 4]]
                        increased_both = int(np.all(delta > tolerance(clean[:, [0, 4]]), axis=1).sum())
                        kappa, spearman = values["kappa"], values["spearman"]
                        a, b = values["pairwise_up_rate"], values["vendi_inf_up_rate"]
                        e4.append(dict(key, count=values["pairs"], increased_pairwise=values["pairwise_up"],
                                       increased_qinf=values["vendi_inf_up"], increased_both=increased_both,
                                       agreement=values["agreement"], agreement_low=values["low"],
                                       agreement_high=values["high"], chance=a*b+(1-a)*(1-b), kappa=kappa,
                                       kappa_reason="chance_agreement_is_one" if np.isnan(kappa) else "",
                                       spearman_rho=spearman, spearman_reason="" if np.isfinite(spearman) else "constant",
                                       ratio_median_clean=clean_ratio,
                                       ratio_median_dirty=float(quantiles(dirty[:, 6] / dirty[:, 5], (0.5,))[0])))
                if kind == "raw":
                    paired = np.stack(agree_inputs, axis=1)
                    values = e4_statistics(clean[:, None, [0, 4]], paired, boot)
                    direction.append(dict(dataset=dataset, representation=rep, bases=100, ratio_median_clean=clean_ratio,
                                          pairs=values["pairs"], agreement=values["agreement"],
                                          agreement_low=values["low"], agreement_high=values["high"]))
    keys = ("dataset", "percent", "variant", "representation", "kind")
    table_rows(audit, directory, "p2", p2, (*keys, "metric"))
    table_rows(audit, directory, "e4", e4, keys)
    table_rows(audit, directory, "direction", direction, ("dataset", "representation"))


def check_inputs(audit, args, run):
    recorded = run["input_sha256"]
    expected_names = {"uv.lock"}
    for stage in ("baseline", "wos-samples", "encoding", "predictions"):
        expected_names.update(str(p.relative_to(args.worktree))
                              for p in (args.worktree / STEP / stage).iterdir() if p.is_file())
    audit.check(recorded.keys() == expected_names, "run input hash coverage", sorted(recorded.keys() ^ expected_names))
    for name, digest in recorded.items():
        audit.check(sha(args.worktree / name) == digest, "run input SHA-256", name)
    audit.check(sha(args.repo / WOS_ARCHIVE) == "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a",
                "WOS archive SHA-256")
    encoding = json.loads((args.worktree / STEP / "encoding/run.json").read_text(encoding="utf-8"))
    for model in ("minilm", "bge", "qwen06b", "qwen4b"):
        metadata = encoding["runs"][model]
        cache = args.repo / "data/followup/wos-fp32" / model
        for file, field in (("row_ids.json", "ids_sha256"), ("vectors.npy", "vectors_sha256")):
            audit.check(sha(cache / file) == metadata[field], "encoding hash", [model, file])
        for relative in (WOS_ARCHIVE, E8_ROWS):
            audit.check(sha(args.repo / relative) == metadata["input_sha256"][str(relative)],
                        "encoding source hash", [model, str(relative)])
    audit.check(run["confirmed"] and "--confirmed" in run["command"], "recorded confirmation")
    audit.check(run["stage_commits"]["predictions"] == git(args.worktree, "rev-parse", "07cf074"),
                "recorded prediction commit", run["stage_commits"]["predictions"])
    audit.check(run["seed"] == {"wos_replacement": [410_000, 410_299], "clinc150_replacement": [310_000, 310_299],
                               "interval": {"wos": 480_000, "clinc150": 380_000}},
                "recorded seed schedule", run["seed"])
    clinc = csv_rows(args.worktree / STEP / "baseline/replay.csv")
    observed = sorted((int(row["t"]), int(row["percent"]), int(row["seed"])) for row in clinc)
    expected = [(t, rate, 310_000 + 3*t + j) for t in range(100) for j, rate in enumerate(RATES)]
    audit.check(observed == expected, "CLINC150 replay seed schedule")
    emit("run_inputs", {"run_input_hashes": len(recorded), "cache_file_hashes": 8,
                        "encoding_source_hashes": 8, "clinc_replay_seeds": len(clinc),
                        "recorded_seeds": run["seed"], "recorded_confirmation": run["confirmed"],
                        "official_runtime_seconds": run["seconds"]["total"]})


def compare(args):
    digest = sha(args.snapshot)
    if args.sha256 != digest:
        raise SystemExit("Supply the recorded SHA-256 of the blind snapshot with --sha256.")
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    emit("verified_blind_snapshot_sha256", digest)
    audit = Audit()
    directory = args.worktree / STEP / "results"
    manifests(audit, directory)
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    check_inputs(audit, args, run)
    git_provenance(audit, args.worktree, run["git_commit"])
    cell_keys = ("t", "representation", "percent")
    simulations = table_rows(audit, directory, "simulations", expected_simulations(snapshot), cell_keys)
    replay = table_rows(audit, directory, "replay", expected_replay(snapshot), ("t", "percent"))
    clean = {(r[0], r[1]): r[3] for r in snapshot["simulations"]}
    emit("reversal_totals", {
        rep: [sum(row[k] for row in snapshot["simulations"] if row[1] == rep) for k in (4, 5, 6)]
        for rep in REPS
    })
    emit("clean_scores", {"unique_base_representation_pairs": len(clean), "published_cells": len(simulations),
                          "pairwise_draw_zero_max_residual": snapshot["max_direct_residual"]})
    primary = table_rows(audit, directory, "primary", [
        dict(zip(("excluded", "cells", "mean", "low", "high", "formula_better"), (key, *value)))
        for key, value in snapshot["primary"].items()
    ], ("excluded",))
    table_rows(audit, directory, "errors", [
        dict(zip(cell_keys + ("predicted", "fixed", "actual", "formula_error", "fixed_error", "difference"), row))
        for row in snapshot["errors"]
    ], cell_keys)
    names = ("q25", "median", "q75", "p90")
    summaries = []
    for rep, predictor, *row in snapshot["error_summary"]:
        expected = dict(representation=rep, predictor=predictor, count=300)
        for name, point, (low, high) in zip(names, row[:4], row[4:]):
            expected.update({name: point, name + "_low": low, name + "_high": high})
        summaries.append(expected)
    table_rows(audit, directory, "error_summary", summaries, ("representation", "predictor"))
    table_rows(audit, directory, "rate_difference", [
        dict(zip(("representation", "percent", "wos", "fixed", "difference", "low", "high"), row))
        for row in snapshot["rate_difference"]
    ], ("representation", "percent"))
    descriptive_tables(audit, directory, snapshot)
    plant_defects(audit, snapshot, {"simulations": simulations, "primary": primary}, replay)
    emit("comparison_failures", audit.failures)
    return not audit.failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("blind", "compare"))
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--worktree", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    emit("environment", {"platform": platform.platform(), "python": platform.python_version(),
                         "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__})
    started = perf_counter()
    passed = True
    if args.phase == "blind":
        blind(args)
    else:
        passed = compare(args)
    emit("runtime", {"phase": args.phase, "seconds": round(perf_counter() - started, 3),
                     "peak_mib": round(true_peak_mib(), 1)})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
