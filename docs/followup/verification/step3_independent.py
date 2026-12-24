#!/usr/bin/env python3
"""Blind Step 3 audit. Run 'blind' first, then pass its printed SHA-256 to 'compare'."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time
import zipfile

import numpy as np
import scipy
from scipy.special import ndtr, ndtri
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

REPS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
SIZES = (2, 3, 5, 7, 10)
EXCLUSIONS = ("none", "tfidf", "minilm", "bge", "qwen")
SHAPE = (100, 5, 3)
ATOL, RTOL = 1e-10, 1e-8
DRAWS, BATCH = 1_000_000, 10_000
STEP2 = Path("outputs/followup/step2")
STEP3 = Path("outputs/followup/step3")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def index(row):
    return int(row["t"]), REPS.index(row["representation"]), RATES.index(int(row["percent"]))


def cube(table, column, dtype=float):
    keys = [index(row) for row in table]
    assert len(keys) == len(set(keys)) == np.prod(SHAPE)
    result = np.empty(SHAPE, dtype=dtype)
    for key, row in zip(keys, table, strict=True):
        result[key] = dtype(row[column])
    assert np.isfinite(result).all()
    return result


def corpus(archive, e8):
    assert sha(archive) == "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a"
    metadata = [tuple(map(int, (r[k] for k in ("row", "y", "yl1", "yl2", "tokens", "first_row"))))
                for r in rows(e8)]
    with zipfile.ZipFile(archive) as source:
        labels = [list(map(int, source.read(f"WOS46985/{name}.txt").split()))
                  for name in ("Y", "YL1", "YL2")]
        texts = [" ".join(line.decode("utf-8").split()).lower()
                 for line in source.open("WOS46985/X.txt")]
    assert len(texts) == len(metadata) == 46985
    assert len(labels[0]) == len(labels[1]) == len(labels[2]) == len(texts)
    by_y = defaultdict(list)
    for y, domain, sub in zip(*labels, strict=True):
        by_y[y].append((domain, sub))
    modes = {}
    for y, pairs in by_y.items():
        modes[y] = tuple(min((-n, value) for value, n in Counter(col).items())[1]
                         for col in zip(*pairs, strict=True))
    first = {}
    ids, eligible, pool = [], [], defaultdict(list)
    for i, (row, y, domain, sub, tokens, original) in enumerate(metadata):
        assert row == i and (y, domain, sub) == tuple(col[i] for col in labels)
        assert original == first.setdefault(texts[i], i)
        if i == original and (domain, sub) == modes[y] and 0 < tokens <= 256:
            doc = f"wos-{i:05}"
            ids.append(doc)
            eligible.append(texts[i])
            pool[(domain, y)].append({"id": doc, "y": y, "yl1": domain, "tokens": tokens})
    del texts, first
    pool = {key: value for key, value in pool.items() if len(value) >= 70}
    assert len(ids) == 20917 and len(pool) == 95
    tfidf = TfidfVectorizer(dtype=np.float64, token_pattern=r"(?u)\b\w\w+\b").fit_transform(eligible)
    assert np.all(np.diff(tfidf.indptr) > 0)
    return ids, tfidf, pool


def samples(path, pool):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 100
    domains = sorted({d for d, _ in pool})
    result = []
    for t, base in enumerate(records):
        seed = 400000 + t
        rng = random.Random(seed)
        expected = []
        for d in rng.sample(domains, 5):
            for y in rng.sample(sorted(y for domain, y in pool if d == domain), 2):
                expected.extend(rng.sample(pool[d, y], 70)[60:])
        assert base["t"] == t and base["seed"] == seed and base["samples"] == expected, t
        result.append([row["id"] for row in base["samples"]])
    return result


def grams(all_ids, tfidf, cache, calibration):
    lookup = {value: i for i, value in enumerate(all_ids)}
    vectors = [tfidf]
    positions = [np.array([[lookup[doc] for doc in base] for base in calibration])]
    for name in REPS[1:]:
        folder = cache / ("qwen06b" if name == "qwen" else name)
        ids = json.loads((folder / "row_ids.json").read_text())
        lookup = {doc: i for i, doc in enumerate(ids)}
        vec = np.load(folder / "vectors.npy", mmap_mode="r")
        assert len(ids) == len(lookup) == len(vec) and lookup.keys() == set(all_ids)
        assert vec.dtype == np.float64 and vec.ndim == 2
        vectors.append(vec)
        positions.append(np.array([[lookup[doc] for doc in base] for base in calibration]))
    for t in range(100):
        xs = [v[p[t]] for v, p in zip(vectors, positions, strict=True)]
        gram = np.stack([(xs[0] @ xs[0].T).toarray(), *(x @ x.T for x in xs[1:])])
        assert np.all(np.abs(gram.diagonal(axis1=1, axis2=2) - 1) <= ATOL)
        yield t, gram


def parameters(gram, c, last=False):
    block = np.arange(100).reshape(10, 10)
    take = (block[:, -c:] if last else block[:, :c]).ravel()
    size = take.size
    distance = 1 - np.clip(gram[:, take[:, None], take], -1, 1)
    diag = np.arange(size)
    distance[:, diag, diag] = 0
    dw = np.stack([distance[:, g:g+c, g:g+c].sum(axis=(1, 2))
                   for g in range(0, size, c)], axis=1).mean(axis=1) / (c * (c - 1))
    a = distance.sum(axis=2).reshape(5, 10, c) / size
    spread = np.sqrt(a.var(axis=-1, ddof=1).mean(axis=-1))
    assert np.all(np.isfinite(dw)) and np.all(np.isfinite(spread) & (spread > 0))
    return dw, spread


def predict(dw, spread):
    return ndtr(-dw[..., None] / spread[..., None] * np.sqrt(np.array(RATES) / 120000))


def coordinates(gram):
    # Express the original unit vectors in a basis of at most 100 dimensions.
    values, basis = np.linalg.eigh(gram)
    assert values.min() >= -ATOL
    coords = basis * np.sqrt(values.clip(min=0))[:, None, :]
    assert np.max(np.abs(coords @ coords.swapaxes(1, 2) - gram)) < ATOL
    return coords.transpose(1, 0, 2).reshape(100, 500).copy()


def simulate(coords, seed, m, draws=DRAWS):
    # For unit rows the contaminated distance is (100² - ||multiplicities @ X||²)/9900.
    # The same calculation with all multiplicities equal to one gives the clean distance.
    rng = np.random.default_rng(seed)
    clean_norm = (coords.sum(axis=0).reshape(5, 100) ** 2).sum(axis=1)
    clean = (10000 - clean_norm) / 9900
    threshold = ATOL + RTOL * np.abs(clean)
    counts = np.zeros(5, dtype=np.int64)
    nearest = np.full(5, np.inf)
    near = np.zeros((3, 5), dtype=np.int64)
    bands = (1e-14, 1e-12, 1e-10)
    offsets = 10 * np.arange(10)[None, :, None]
    batch_row = np.arange(BATCH)[:, None, None]
    for _ in range(draws // BATCH):
        order = rng.random((BATCH, 10, 10)).argsort(axis=2, kind="stable") + offsets
        multiplicity = np.ones((BATCH, 100))
        multiplicity[batch_row, order[:, :, :m]] = 0
        multiplicity[batch_row, order[:, :, m:2*m]] = 2
        sums = (multiplicity @ coords).reshape(BATCH, 5, 100)
        contaminated_norm = np.einsum("bij,bij->bi", sums, sums)
        margin = (clean_norm - contaminated_norm) / 9900 - threshold
        counts += (margin > 0).sum(axis=0)
        absolute = np.abs(margin)
        nearest = np.minimum(nearest, absolute.min(axis=0))
        for i, band in enumerate(bands):
            near[i] += (absolute <= band).sum(axis=0)
    return counts, nearest, near


def bootstrap(seed):
    return np.random.default_rng(seed).integers(100, size=(10000, 100))


def comparison(cell_differences, resample):
    base = cell_differences.reshape(100, -1).mean(axis=1)
    boot = np.sort(base[resample].mean(axis=1))
    location = np.array([0.025, 0.975]) * (len(boot) - 1)
    left = location.astype(int)
    low, high = boot[left] + (location - left) * (boot[left + 1] - boot[left])
    return dict(cells=cell_differences.size, mean=base.mean(), low=low, high=high,
                verdict="better" if high < 0 else "worse" if low > 0 else "unclear",
                equivalent=bool(-0.5 < low and high < 0.5))


def exclusions(diff, resample):
    return [dict(excluded=exclude, **comparison(diff[:, [
        not rep.startswith(exclude) for rep in REPS]], resample)) for exclude in EXCLUSIONS]


def interval_on_retained(diff, mask, resample):
    # Equal weight for surviving cells, first within base, then across bases.
    keep = mask.sum(axis=(1, 2))
    assert keep.min() > 0
    base = np.where(mask, diff, 0).sum(axis=(1, 2)) / keep
    return comparison(base, resample) | {"cells": int(mask.sum())}


def describe(k, dw, spread, pred, actual, fixed, frozen):
    boot1, boot3 = bootstrap(580000), bootstrap(780000)
    scale = lambda k: ndtr(ndtri((k + 0.5) / (DRAWS + 1)) / np.sqrt(6))
    loo = np.stack([np.delete(actual, t, axis=0).mean(axis=0) for t in range(100)])
    opponents = dict(formula=frozen, A=k / DRAWS, B=scale(k), C=loo)
    signed = {key: 100 * (prob - actual) for key, prob in opponents.items()}
    err = {key: np.abs(error) for key, error in signed.items()}
    e3 = 100 * (pred - actual)
    fixederr = 100 * np.abs(fixed - actual)
    diff = err["formula"] - err["B"]
    tables1 = {key: exclusions(err["formula"] - err[key], boot1) for key in "ABC"}
    reps1 = {rep: {key: (error[:, i].mean(), signed[key][:, i].mean(),
                        comparison((err["formula"] - error)[:, i], boot1))
                   for key, error in err.items()} for i, rep in enumerate(REPS)}
    tables3 = exclusions(np.abs(e3[2]) - np.abs(e3[-1]), boot3)
    tables3 = [row | {"within_margin": bool(row["high"] < 0.5)} for row in tables3]
    by_size = {}
    for c, error in zip(SIZES, e3, strict=True):
        by_size[c] = {}
        for rep, sel in [("all", slice(None)), *((name, i) for i, name in enumerate(REPS))]:
            ae = np.abs(error[:, sel])
            by_size[c][rep] = dict(mae=ae.mean(), median=np.median(ae), bias=error[:, sel].mean(),
                                   vs10=comparison(ae - np.abs(e3[-1, :, sel]), boot3),
                                   vs_fixed=comparison(ae - fixederr[:, sel], boot3))
    thin = (k[:, 0, 2] < 10)
    explore = dict(
        low_count_by_rep_rate=(k < 10).sum(axis=0).tolist(),
        zero_count_by_rep_rate=(k == 0).sum(axis=0).tolist(),
        tfidf_contribution=diff[:, 0].sum() / diff.size,
        tfidf50_low_count_contribution=diff[thin, 0, 2].sum() / diff.size,
        omit_k_lt_10=interval_on_retained(diff, k >= 10, boot1),
        omit_k_eq_0=interval_on_retained(diff, k > 0, boot1),
        no_smoothing_positive_k=interval_on_retained(
            err["formula"] - 100 * np.abs(ndtr(ndtri(k / DRAWS) / np.sqrt(6)) - actual),
            k > 0, boot1),
        absolute_error_r=np.corrcoef(err["formula"].ravel(), err["B"].ravel())[0, 1],
        signed_error_r=np.corrcoef(signed["formula"].ravel(), signed["B"].ravel())[0, 1],
        absolute_error_r_per_rep=[np.corrcoef(err["formula"][:, i].ravel(),
                                            err["B"][:, i].ravel())[0, 1] for i in range(5)],
        base_mean_absolute_error_r=np.corrcoef(err["formula"].mean(axis=(1, 2)),
                                             err["B"].mean(axis=(1, 2)))[0, 1],
        calibration_decomposition={},
    )
    # Average all orders of switching d_w, s_minus, and the finite-N factor from c=10.
    for i, c in enumerate(SIZES[:-1]):
        before = (dw[-1], spread[-1] / 0.99, 0.99)
        factor = 1 - 1 / (10 * c)
        after = (dw[i], spread[i] / factor, factor)
        means = {}
        for n in range(4):
            for use in combinations(range(3), n):
                d, s, f = [after[j] if j in use else before[j] for j in range(3)]
                means[use] = 100 * predict(d, s * f).mean(axis=(0, 2))
        contributions = []
        for j in range(3):
            contribution = np.zeros(5)
            for use, mean in means.items():
                if j not in use:
                    weight = 1 / (3 * (2 if len(use) == 1 else 1))
                    contribution += weight * (means[tuple(sorted((*use, j)))] - mean)
            contributions.append(contribution)
        explore["calibration_decomposition"][c] = dict(
            columns=["dw", "s_minus", "factor"], change_by_rep=np.array(contributions).T.tolist(),
            change_mean=np.mean(contributions, axis=1).tolist(),
            without_factor_c_vs_10=(100 * (predict(dw[i], spread[i] / factor)
                                           - predict(dw[-1], spread[-1] / 0.99)).mean()),
            raw_parameter_means=[dw[i].mean(), spread[i].mean(), (spread[i] / factor).mean()],
        )
    summary = dict(mae={key: values.mean() for key, values in err.items()},
                   bias={key: values.mean() for key, values in signed.items()},
                   comparisons1=tables1, by_representation=reps1, comparisons3=tables3,
                   by_size=by_size, exploratory=explore)
    return opponents, err, summary


def replay_base(item):
    t, gram = item
    dw, spread = map(np.array, zip(*(parameters(gram, c) for c in SIZES), strict=True))
    coords = coordinates(gram)
    counts, nearest, near = zip(*(simulate(coords, 510000 + 3*t + j, rate // 10)
                                  for j, rate in enumerate(RATES)), strict=True)
    defects = None
    if t == 0:
        defects = simulate(coords, 510001, 1)[0], predict(*parameters(gram, 5, last=True))
    return t, dw, spread, np.stack(counts, axis=-1), np.stack(nearest, axis=-1), np.stack(near, axis=-1), defects


def blind(worktree, source, snapshot, workers):
    start = time.monotonic()
    print(f"Platform {platform.machine()} macOS {platform.mac_ver()[0]}, Python {sys.version.split()[0]}, "
          f"NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}", flush=True)
    step2 = worktree / STEP2
    archive = source / "data/followup/wos/WebOfScience.zip"
    e8 = worktree / "outputs/followup/E8/rows.csv"
    all_ids, tfidf, pool = corpus(archive, e8)
    calibration = samples(step2 / "wos-samples/calibration.jsonl", pool)
    old_sim = rows(step2 / "results/simulations.csv")
    assert all(int(r["draws"]) == 10000 and
               sum(int(r[col]) for col in ("increased", "tied", "decreased")) == 10000 for r in old_sim)
    actual = cube(old_sim, "increased", int) / 10000
    old = rows(step2 / "predictions/predictions.csv")
    frozen = cube(old, "predicted")
    fixed = np.full((5, 3), np.nan)
    for row in rows(step2 / "baseline/baseline.csv"):
        key = REPS.index(row["representation"]), RATES.index(int(row["percent"]))
        assert np.isnan(fixed[key])
        fixed[key] = float(row["reversal_rate"])
    assert np.isfinite(fixed).all()
    k, near = np.empty(SHAPE, dtype=np.int64), np.empty((3, *SHAPE), dtype=np.int64)
    nearest = np.empty(SHAPE)
    dw, spread = np.empty((5, 100, 5)), np.empty((5, 100, 5))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        bases = grams(all_ids, tfidf, source / "data/followup/wos-fp32", calibration)
        for t, d, s, counts, distance, bands, defects in executor.map(replay_base, bases):
            dw[:, t], spread[:, t], k[t], nearest[t], near[:, t] = d, s, counts, distance, bands
            if defects is not None:
                bad_seed, bad_last = defects
            if (t + 1) % 10 == 0:
                print(f"Completed {t+1}/100 bases in {time.monotonic()-start:.1f} s", flush=True)
    pred = predict(dw, spread)
    opponents, err, summary = describe(k, dw, spread, pred, actual, fixed, frozen)
    with snapshot.open("xb") as output:
        np.savez_compressed(output, k=k, near=near, nearest=nearest, dw=dw, spread=spread,
                            pred=pred, frozen=frozen, frozen_dw=cube(old, "d_w"),
                            frozen_spread=cube(old, "s_plus"), actual=actual, fixed=fixed,
                            **opponents, **{f"err_{key}": val for key, val in err.items()},
                            bad_seed=bad_seed, bad_last=bad_last, summary=json.dumps(summary))
    print(f"Blind snapshot SHA-256 {sha(snapshot)}", flush=True)
    print(f"Blind runtime {time.monotonic()-start:.2f} s, peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} MiB", flush=True)


def field_ok(found, expected):
    if isinstance(expected, (bool, np.bool_)):
        return str(found).lower() == str(bool(expected)).lower()
    if isinstance(expected, (int, np.integer)):
        try:
            return int(str(found)) == expected
        except ValueError:
            return False
    if isinstance(expected, (float, np.floating)):
        try:
            return bool(np.isclose(float(found), expected, rtol=RTOL, atol=ATOL))
        except (TypeError, ValueError):
            return False
    return found == expected


def check_rows(label, table, key_fields, expected):
    seen = set()
    errors, maxima = [], {}
    cells = 0
    for row in table:
        key = tuple(row[k] for k in key_fields)
        if key in seen or key not in expected:
            errors.append(f"unexpected or duplicate row {key}")
            continue
        seen.add(key)
        extra = row.keys() - set(key_fields) - expected[key].keys()
        if extra:
            errors.append(f"{key} unexpected columns {sorted(extra, key=str)}")
        for field, value in expected[key].items():
            cells += 1
            found = row.get(field)
            if not field_ok(found, value):
                errors.append(f"{key} {field}: stored={found!r}, independent={value!r}")
            elif isinstance(value, (float, np.floating)):
                maxima[field] = max(maxima.get(field, 0), abs(float(found) - value))
    errors.extend(f"missing row {key}" for key in sorted(expected.keys() - seen))
    print(f"{label}: {len(table)} rows, {cells} fields, {len(errors)} discrepancies")
    if maxima:
        print("  maximum absolute rounding differences: " +
              ", ".join(f"{field}={value:.3g}" for field, value in sorted(maxima.items())))
    for error in errors:
        print(f"  {error}")
    return len(errors)


def git(worktree, *args):
    command = ["git", "-C", str(worktree), *map(str, args)]
    return subprocess.check_output(command, text=True).strip()


def ancestor(worktree, older, newer):
    command = ["git", "-C", str(worktree), "merge-base", "--is-ancestor", older, newer]
    return subprocess.run(command, check=False).returncode == 0


def manifest(directory):
    listed = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, file = line.split(maxsplit=1)
        file = file.removeprefix("*")
        assert Path(file).name == file and file not in listed
        listed[file] = digest
    expected = {p.name for p in directory.iterdir() if p.name != "SHA256SUMS"}
    failures = sorted((set(listed) ^ expected) |
                      {p for p in set(listed) & expected if sha(directory / p) != listed[p]})
    print(f"  {len(listed)} manifest entries, failures={failures}")
    return len(failures)


def mutations(data, summary):
    k = data["k"]
    b = summary["comparisons1"]["B"][0]
    alternatives = (
        ("altered count", k[0, 0, 0] + 1, k[0, 0, 0]),
        ("swapped comparison sign", -b["mean"], b["mean"]),
        ("wrong replacement seed 510001 in place of 510000", data["bad_seed"][0], k[0, 0, 0]),
        ("wrong bootstrap seed 580001 in place of 580000", comparison(
            data["err_formula"] - data["err_B"], bootstrap(580001))["low"], b["low"]),
        ("LOO including own base", data["actual"][:, 0, 0].mean(), data["C"][0, 0, 0]),
        ("last c=5 instead of first c=5", data["bad_last"][0, 0], data["pred"][2, 0, 0, 0]),
    )
    misses = 0
    for label, mutant, reference in alternatives:
        caught = not field_ok(str(mutant), reference)
        misses += not caught
        print(f"  {label}: {'caught' if caught else 'MISSED'} ({mutant:.12g} vs {reference:.12g})")
    return misses


def compare_tables(worktree, data, summary):
    exp1, exp3 = (worktree / STEP3 / name for name in ("exp1", "exp3a"))
    dimensions = ("t", "representation", "percent")
    keys = {(str(t), rep, str(rate)): (t, i, j) for t in range(100)
            for i, rep in enumerate(REPS) for j, rate in enumerate(RATES)}
    k = data["k"]
    simulations = rows(exp1 / "simulations.csv")
    failures = check_rows("A exp1/simulations.csv", simulations, dimensions, {
        key: dict(seed=510000 + 3*t + j, draws=DRAWS, increased=k[t, i, j])
        for key, (t, i, j) in keys.items()
    })
    for row in simulations:
        t, i, j = index(row)
        if not field_ok(row["increased"], k[t, i, j]):
            print(f"  {(t, REPS[i], RATES[j])}: nearest rise boundary {data['nearest'][t, i, j]:.12g}, "
                  f"draws within 1e-14, 1e-12, 1e-10: {data['near'][:, t, i, j].tolist()}")
    prob = {name: data[name] for name in ("formula", "A", "B", "C")}
    err = {name: data[f"err_{name}"] for name in prob}
    actual = data["actual"]
    failures += check_rows("B exp1/errors.csv", rows(exp1 / "errors.csv"), dimensions, {
        key: {"actual": actual[idx], **{name: arr[idx] for name, arr in prob.items()},
              **{f"{name}_error": arr[idx] for name, arr in err.items()}}
        for key, idx in keys.items()
    })
    failures += check_rows("B exp1/comparisons.csv", rows(exp1 / "comparisons.csv"),
                           ("opponent", "excluded"), {
        (name, row["excluded"]): stored_comparison(row)
        for name, group in summary["comparisons1"].items() for row in group
    })
    expected_rep = {}
    for rep, select in [("all", slice(None)), *((name, i) for i, name in enumerate(REPS))]:
        for name, ae in err.items():
            part = ae[:, select]
            delta = (summary["by_representation"][rep][name][2] if rep != "all"
                     else comparison(err["formula"] - ae, bootstrap(580000)))
            expected_rep[rep, name] = dict(mean_error=part.mean(), median_error=np.median(part),
                                           mean_signed=100 * (prob[name] - actual)[:, select].mean(),
                                           **{f"formula_minus_{field}": value for field, value in delta.items()
                                              if field != "cells"})
    failures += check_rows("B exp1/by_representation.csv", rows(exp1 / "by_representation.csv"),
                           ("representation", "predictor"), expected_rep)
    d, s, pred = data["dw"], data["spread"], data["pred"]
    official = rows(exp3 / "predictions.csv")
    failures += check_rows("C exp3a/predictions.csv", official, ("per_class", *dimensions), {
        (str(c), *key): dict(d_w=d[i, t, rep], s_plus=s[i, t, rep], predicted=pred[i, t, rep, j])
        for i, c in enumerate(SIZES) for key, (t, rep, j) in keys.items()
    })
    frozen = {"d_w": data["frozen_dw"], "s_plus": data["frozen_spread"], "predicted": data["frozen"]}
    failures += check_rows("C published c=10 vs Step 2", [row for row in official if row["per_class"] == "10"],
                           ("per_class", *dimensions), {
        ("10", *key): {field: arr[idx] for field, arr in frozen.items()} for key, idx in keys.items()
    })
    for field, recomputed in (("d_w", d[-1, ..., None]), ("s_plus", s[-1, ..., None]), ("predicted", pred[-1])):
        mismatch = ~np.isclose(recomputed, frozen[field], rtol=RTOL, atol=ATOL)
        failures += int(mismatch.sum())
        print(f"C independent c=10 vs Step 2 {field}: {mismatch.sum()} discrepancies, "
              f"max absolute difference {np.max(np.abs(recomputed-frozen[field])):.3g}")
        for t, rep, j in np.argwhere(mismatch):
            print(f"  {(int(t), REPS[rep], RATES[j])}: Step 2 {frozen[field][t, rep, j]:.17g}, "
                  f"independent {np.broadcast_to(recomputed, SHAPE)[t, rep, j]:.17g}")
    failures += check_rows("C exp3a/comparisons.csv", rows(exp3 / "comparisons.csv"), ("excluded",), {
        (row["excluded"],): stored_comparison(row) for row in summary["comparisons3"]
    })
    failures += check_rows("C exp3a/by_size.csv", rows(exp3 / "by_size.csv"), ("per_class", "representation"), {
        (c, which): dict(texts=10 * int(c), mean_error=row["mae"], median_error=row["median"],
                         mean_signed=row["bias"], **{
                             f"minus_{name}_{field}": row[key][field]
                             for name, key in (("ten", "vs10"), ("fixed", "vs_fixed"))
                             for field in ("mean", "low", "high", "verdict")})
        for c, rep in summary["by_size"].items() for which, row in rep.items()
    })
    return failures


def stored_comparison(row):
    # CSV reports the number of eligible cells per base.
    return {field: value // 100 if field == "cells" else value
            for field, value in row.items() if field != "excluded"}


def report_numbers(data, summary):
    def packed(row):
        return (f"{row['mean']:+.9f} [{row['low']:+.9f}, {row['high']:+.9f}] "
                f"{row['verdict']} equivalent={row['equivalent']}" +
                (f" within_margin={row['within_margin']}" if "within_margin" in row else ""))

    print("A: replay totals by representation and rate (10, 30, 50)")
    print(data["k"].sum(axis=0))
    print(f"  nearest rise-boundary distance {data['nearest'].min():.12g}; "
          f"draws within 1e-14, 1e-12, 1e-10: {data['near'].sum(axis=(1, 2, 3)).tolist()}")
    print("B/D/G: all means in percentage points")
    for key, score in summary["mae"].items():
        print(f"  {key}: MAE {score:.9f}, signed bias {summary['bias'][key]:+.9f}")
    for key, comparisons in summary["comparisons1"].items():
        for row in comparisons:
            print(f"  formula - {key}, exclude {row['excluded']}, {row['cells']} cells: {packed(row)}")
    for rep, method in summary["by_representation"].items():
        for name, (mae, bias, diff) in method.items():
            print(f"  {rep}, {name}: MAE {mae:.9f}, bias {bias:+.9f}, formula - {name}: {packed(diff)}")
    e1 = data["err_formula"] - data["err_B"]
    p1 = 100 * (data["formula"] - data["B"])
    print(f"  formula vs B: {np.count_nonzero(np.abs(p1) < 1)}/{p1.size} cells with predicted rates "
          f"<1 pp apart, {np.count_nonzero(np.abs(e1) < 1)}/{e1.size} cell absolute errors "
          f"<1 pp apart, {np.count_nonzero(np.abs(e1.mean(axis=(1, 2))) < 1)}/100 base MAEs <1 pp apart")
    print("C/G: c=5 minus c=10")
    for row in summary["comparisons3"]:
        print(f"  exclude {row['excluded']}, {row['cells']} cells: {packed(row)}")
    for c, results in summary["by_size"].items():
        for rep, row in results.items():
            print(f"  c={c}, {rep}: MAE {row['mae']:.9f}, median {row['median']:.9f}, "
                  f"bias {row['bias']:+.9f}, c - 10: {packed(row['vs10'])}, "
                  f"c - fixed: {packed(row['vs_fixed'])}")
    print("E: exploratory results outside the protocol")
    print(json.dumps(summary["exploratory"], indent=2))
    print("  c=10 mean d_w, s_plus, s_minus:", data["dw"][-1].mean(),
          data["spread"][-1].mean(), data["spread"][-1].mean() / 0.99)


def history(worktree):
    head = git(worktree, "rev-parse", "HEAD")
    print(f"F: provenance at {head}")
    failures = 0
    code, spec1, spec2, step2 = "75b0d85", "dda9d4b", "e24ad0e", "a1b7116"
    for first, second in [(step2, spec1), (spec1, spec2), (spec2, code), (code, head)]:
        ordered = ancestor(worktree, first, second)
        failures += not ordered
        print(f"  {first} before {second}: {ordered}")
    for name, commit, paths in [("code and tests", code, ("diversity", "tests")),
                                ("all Step 2 output paths", step2, (STEP2,))]:
        changes = git(worktree, "diff", "--name-status", commit, "HEAD", "--", *paths)
        touches = git(worktree, "log", "--full-history", "--format=%h", f"{commit}..HEAD", "--", *paths)
        dirty = git(worktree, "status", "--porcelain", "--", *paths)
        tracked = len(git(worktree, "ls-tree", "-r", "--name-only", "HEAD", "--", *paths).splitlines())
        failures += bool(changes or touches or dirty)
        print(f"  {name}: {tracked} tracked files, commit diff={changes!r}, "
              f"later path commits={touches!r}, worktree status={dirty!r}")
    for experiment in ("exp1", "exp3a"):
        path = STEP3 / experiment
        commits = git(worktree, "log", "--full-history", "--format=%H", "HEAD", "--", path).splitlines()
        dirty = git(worktree, "status", "--porcelain", "--", path)
        run = json.loads((worktree / path / "run.json").read_text())
        ordered = len(commits) == 1 and ancestor(worktree, code, commits[0])
        failures += not ordered or bool(dirty)
        print(f"  {experiment}: result commits={commits}, after code={ordered}, worktree status={dirty!r}")
        failures += manifest(worktree / path)
        yield run, commits, failures
        failures = 0


def run_inputs(worktree, run, commits, name, low_counts):
    known_code = git(worktree, "rev-parse", "75b0d85")
    code_matches = run["git_commit"] == known_code
    has_result = len(commits) == 1 and ancestor(worktree, run["git_commit"], commits[0])
    seed = {"interval": 580000, "replacement": [510000, 510299]} if name == "exp1" else {"interval": 780000}
    seed_matches = run["seed"] == seed
    tail_matches = name != "exp1" or run["cells_with_few_rises"] == low_counts
    failures = sum(not ok for ok in (code_matches, has_result, seed_matches, tail_matches))
    print(f"  run commit matches code={code_matches}, result descends from run={has_result}, "
          f"seeds match={seed_matches}, low-count summary matches={tail_matches}")
    for stage, commit in run["stage_commits"].items():
        path = STEP2 / stage
        latest = git(worktree, "log", "-1", "--format=%H", "a1b7116", "--", path)
        ok = ancestor(worktree, commit, "a1b7116") and latest == commit
        failures += not ok
        print(f"  stage {stage}, recorded commit {commit}, last before freeze={ok}")
    expected = run["input_sha256"]
    expected_paths = {"uv.lock"} | {
        str(p) for stage in ("baseline", "wos-samples", "encoding", "predictions", "results")
        for p in (STEP2 / stage / f.name for f in (worktree / STEP2 / stage).iterdir())}
    bad = sorted(expected.keys() ^ expected_paths)
    recorded_only = []
    for file, wanted in expected.items():
        path = Path(file)
        if path.is_absolute() or ".." in path.parts:
            bad.append("<invalid recorded path>")
            continue
        if path.name == "validation.jsonl":
            # The brief excludes this file. Check its recorded digest via its frozen manifest and
            # its unchanged Git blob ID, without reading or hashing its bytes.
            manifest_line = next(line for line in (worktree / path.parent / "SHA256SUMS").read_text().splitlines()
                                 if line.split()[-1] == path.name)
            listed = manifest_line.split()[0]
            unchanged = git(worktree, "rev-parse", f"a1b7116:{path}") == git(worktree, "rev-parse", f"HEAD:{path}")
            recorded_only.append(file)
            if listed != wanted or not unchanged:
                bad.append(file)
        elif not (worktree / path).is_file() or sha(worktree / path) != wanted:
            bad.append(file)
    print(f"  inputs: {len(expected) - len(recorded_only)} checked from bytes, "
          f"{len(recorded_only)} ledger and Git only, failures={bad}")
    return failures + len(bad)


def frozen_cache(worktree, source):
    encoding = json.loads((worktree / STEP2 / "encoding/run.json").read_text())["runs"]
    external = ("data/followup/wos/WebOfScience.zip", "outputs/followup/E8/rows.csv")
    observed = {external[0]: sha(source / external[0]), external[1]: sha(worktree / external[1])}
    failures = 0
    for model, record in encoding.items():
        cache = source / "data/followup/wos-fp32" / model
        ok = [sha(cache / "row_ids.json") == record["ids_sha256"],
              sha(cache / "vectors.npy") == record["vectors_sha256"],
              *(observed[file] == record["input_sha256"][file] for file in external)]
        failures += sum(not value for value in ok)
        print(f"  Step 2 encoding record {model}: ID file, vector file, WOS archive, E8 rows match {ok}")
    print("  Step 3 run.json does not directly list the WOS archive, E8 rows or neural caches.")
    return failures


def compare(worktree, source, snapshot, expected_hash):
    start = time.monotonic()
    actual_hash = sha(snapshot)
    if expected_hash != actual_hash:
        raise SystemExit("Snapshot SHA-256 differs from the recorded blind digest")
    print(f"Verified blind snapshot SHA-256 before reading Step 3: {actual_hash}")
    with np.load(snapshot, allow_pickle=False) as loaded:
        data = dict(loaded)
    summary = json.loads(str(data["summary"]))
    failures = compare_tables(worktree, data, summary)
    report_numbers(data, summary)
    c = summary["comparisons1"]["C"][0]
    external = (1.35, 1.16, 0.19, 0.08, 0.30)
    observed = (summary["mae"]["formula"], summary["mae"]["C"], c["mean"], c["low"], c["high"])
    better = [rep for rep, row in summary["by_representation"].items() if row["C"][2]["mean"] < 0]
    matches = tuple(round(value, 2) for value in observed) == external and better == ["minilm"]
    failures += not matches
    print(f"D: matches all externally supplied rounded values and MiniLM-only advantage: {matches}")
    for name, (run, commits, count) in zip(("exp1", "exp3a"), history(worktree), strict=True):
        failures += count + run_inputs(worktree, run, commits, name, int((data["k"] < 10).sum()))
    failures += frozen_cache(worktree, source)
    print("H: in-memory planted defects")
    failures += mutations(data, summary)
    print(f"Comparison runtime {time.monotonic()-start:.2f} s, discrepancies or missed defects: {failures}")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("blind", "compare"))
    parser.add_argument("--worktree", type=Path, default=Path.cwd())
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--snapshot-sha256")
    args = parser.parse_args()
    if args.mode == "blind":
        blind(args.worktree, args.source, args.snapshot, args.workers)
        return 0
    if not args.snapshot_sha256:
        parser.error("compare requires --snapshot-sha256 from the completed blind run")
    return compare(args.worktree, args.source, args.snapshot, args.snapshot_sha256)


if __name__ == "__main__":
    raise SystemExit(main())
