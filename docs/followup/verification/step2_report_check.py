"""Check the Step 2 report using only published outputs and read-only local inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import random
import resource
import sys
from zipfile import ZipFile

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer


METHODS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
RATES = (10, 30, 50)
DATASETS = ("wos", "clinc150")
METRICS = ("nearest_neighbor", "pairwise", "qinf", "q2", "vendi")
ZERO = 1e-12


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index_rows(rows, *fields):
    table = {tuple(row[field] for field in fields): row for row in rows}
    assert len(table) == len(rows), fields
    return table


def compare_row(row, **values):
    for key, value in values.items():
        np.testing.assert_allclose(float(row[key]), value, atol=2e-12, rtol=0, err_msg=key)


def claim(label, stated, computed):
    print(f"{'OK' if stated == computed else 'MISMATCH'} {label}: claimed {stated}; computed {computed}")


def percent_range(values):
    values = tuple(values)
    return f"{100 * min(values):.1f}–{100 * max(values):.1f}"


def boot_indexes(seed):
    return np.random.default_rng(seed).integers(0, 100, size=(10000, 1, 100))[:, 0, :]


def percentile_interval(values, boot):
    return np.quantile(values[boot].mean(axis=1), (0.025, 0.975))


def error_audit(outputs):
    fixed, measured = [], []
    for stage in ("baseline", "results"):
        counts = index_rows(csv_rows(outputs / stage / "simulations.csv"),
                            "t", "representation", "percent")
        cube = np.empty((100, 5, 3))
        for t, base in enumerate(cube):
            for j, name in enumerate(METHODS):
                for k, rate in enumerate(RATES):
                    row = counts[str(t), name, str(rate)]
                    up, tie, down = (int(row[key]) for key in ("increased", "tied", "decreased"))
                    assert up + tie + down == int(row["draws"]) == 10000
                    base[j, k] = up / 10000
        if stage == "baseline":
            fixed = cube.mean(axis=0)
            fixed_csv = index_rows(csv_rows(outputs / "baseline/baseline.csv"),
                                   "representation", "percent")
            for j, name in enumerate(METHODS):
                for k, rate in enumerate(RATES):
                    compare_row(fixed_csv[name, str(rate)], bases=100, reversal_rate=fixed[j, k])
        else:
            measured = cube
    predictions = index_rows(csv_rows(outputs / "predictions/predictions.csv"),
                             "t", "representation", "percent")
    errors_csv = index_rows(csv_rows(outputs / "results/errors.csv"), "t", "representation", "percent")
    assert len(predictions) == len(errors_csv) == 1500
    claim("published predictions", "1500", str(len(predictions)))
    predicted = np.zeros_like(measured)
    for t, base in enumerate(predicted):
        for j, name in enumerate(METHODS):
            for k, rate in enumerate(RATES):
                key = str(t), name, str(rate)
                base[j, k] = float(predictions[key]["predicted"])
                reported = errors_csv[key]
                compare_row(reported, predicted=base[j, k], fixed=fixed[j, k], actual=measured[t, j, k])
    signed = 100 * (predicted - measured)
    formula = np.abs(signed)
    baseline = 100 * np.abs(fixed - measured)
    difference = formula - baseline
    boot = boot_indexes(480000)
    published = index_rows(csv_rows(outputs / "results/primary.csv"), "excluded")
    exclusions = [("none", set()), ("tfidf", {0}), ("minilm", {1}), ("bge", {2}), ("qwen", {3, 4})]
    stated_primary = ("15 -7.84 [-8.04, -7.64]", "12 -8.93 [-9.12, -8.74]",
                      "12 -7.43 [-7.58, -7.27]", "12 -8.99 [-9.23, -8.75]",
                      "9 -5.41 [-5.71, -5.13]")
    for (label, excluded), stated in zip(exclusions, stated_primary, strict=True):
        kept = [i for i in range(5) if i not in excluded]
        per_base = difference[:, kept].mean(axis=(1, 2))
        low, high = percentile_interval(per_base, boot)
        cells = 3 * len(kept)
        compare_row(published[label,], cells=cells, mean=per_base.mean(), low=low, high=high)
        assert high < 0
        claim(f"primary / exclude {label}", stated,
              f"{cells} {per_base.mean():.2f} [{low:.2f}, {high:.2f}]")
        if label == "none":
            claim("main README mean improvement and 95% endpoints", "7.84 [7.64, 8.04]",
                  f"{-per_base.mean():.2f} [{-high:.2f}, {-low:.2f}]")
            claim("post hoc WOS bases with a negative difference, out of 100", "100",
                  str(np.count_nonzero(per_base < 0)))
            print(f"Post hoc per-base difference range in pp: {per_base.min():.6f} to {per_base.max():.6f}")
    stated_rows = ("25.1/12.2/6.6 29.9/18.0/11.9 1.58 5.18 -0.55",
                   "34.9/25.0/19.3 42.3/36.9/33.4 1.37 10.93 -0.07",
                   "43.8/39.4/36.4 46.3/43.6/41.8 0.70 4.12 -0.26",
                   "39.1/31.5/26.6 46.8/44.5/43.0 0.97 13.09 -0.03",
                   "39.3/31.8/27.1 47.5/45.5/44.3 1.17 13.79 -0.16")
    measured_means = measured.mean(axis=0)
    print("Reversal/error columns: WOS % by rate | fixed % by rate | both median AE pp | mean bias pp")
    for j, name in enumerate(METHODS):
        fields = ["/".join(f"{100 * x:.1f}" for x in v) for v in (measured_means[j], fixed[j])]
        fields.extend(f"{v:.2f}" for v in (np.median(formula[:, j]), np.median(baseline[:, j]),
                                           signed[:, j].mean()))
        claim(name, stated_rows[j], " ".join(fields))
    claim("grouped error denominator: 100 bases x 3 rates", "300", str(formula[:, 0].size))
    bias = -signed.mean(axis=(0, 2))
    claim("mean underestimation across representations, pp", "0.03–0.55",
          f"{bias.min():.2f}–{bias.max():.2f}")
    claim("followup README WOS reversal range, %", "6.6–43.8", percent_range(measured_means.flat))
    claim("WOS means lower than fixed baseline, of 15", "15",
          str(np.count_nonzero(measured_means < fixed)))


def scores_cube(scores, dataset, name, kind, rate, variant, metric):
    return np.array([float(scores[dataset, name, str(t), kind, str(rate), variant][metric])
                     for t in range(100)])


def tolerance(reference):
    return 1e-10 + 1e-8 * np.abs(reference)


def descriptions(outputs, scores):
    p2 = index_rows(csv_rows(outputs / "results/p2.csv"),
                    "dataset", "representation", "kind", "percent", "variant", "metric")
    direction = index_rows(csv_rows(outputs / "results/direction.csv"), "dataset", "representation")
    stated_p2 = (("0.019–0.064", "0.067–0.219", "0.118–0.379"),
                 ("0.012–0.038", "0.059–0.193", "0.110–0.353"),
                 ("0.009–0.030", "0.032–0.108", "0.060–0.199"),
                 ("0.005–0.018", "0.029–0.095", "0.056–0.185"))
    stated_shares = (("3000 (100.0%)", "563 (18.8%)", "556 (18.5%)", "221 (7.4%)", "2 (0.1%)"),
                     ("3000 (100.0%)", "904 (30.1%)", "920 (30.7%)", "615 (20.5%)", "45 (1.5%)"))
    figure_gaps = (("0.379", "0.236", "0.118", "0.221", "0.215"),
                   ("0.199", "0.110", "0.060", "0.066", "0.062"))
    stated_direction = (
        ("96.0 [93.7, 98.0] 0.936", "78.3 [73.7, 83.0] 0.669", "99.7 [99.0, 100.0] 0.998",
         "97.7 [96.0, 99.0] 0.988", "97.7 [95.7, 99.3] 0.994"),
        ("86.3 [82.0, 90.3] 0.827", "89.0 [85.3, 92.3] 0.896", "97.7 [96.0, 99.0] 0.994",
         "98.7 [97.3, 99.7] 0.990", "97.3 [95.0, 99.0] 0.982"),
    )
    agreements, ratios, centered_qinf = [], [], []
    clinc_intervals = {}
    for i, dataset in enumerate(DATASETS):
        boot = boot_indexes(480000 if dataset == "wos" else 380000)
        counts = Counter()
        gaps = defaultdict(list)
        for j, name in enumerate(METHODS):
            for variant in ("1", "3"):
                for rate in RATES:
                    for metric in METRICS:
                        uniform = scores_cube(scores, dataset, name, "raw", rate, "uniform", metric)
                        concentrated = scores_cube(scores, dataset, name, "raw", rate, variant, metric)
                        diff = concentrated - uniform
                        higher = int(np.count_nonzero(diff > tolerance(uniform)))
                        compare_row(p2[dataset, name, "raw", str(rate), variant, metric],
                                    count=100, higher=higher, mean_difference=diff.mean())
                        counts[metric] += higher
                        if metric == "nearest_neighbor":
                            gaps[variant, rate].append(diff.mean())
                            if variant == "1" and rate == 50:
                                claim(f"figure P2 gap {dataset} {name}",
                                      figure_gaps[i][j], f"{diff.mean():.3f}")
        for j, variant in enumerate(("1", "3")):
            for k, rate in enumerate(RATES):
                means = gaps[variant, rate]
                claim(f"P2 NN mean gap range {dataset} {variant} source(s) {rate}%",
                      stated_p2[2*i + j][k], f"{min(means):.3f}–{max(means):.3f}")
        for metric, stated in zip(METRICS, stated_shares[i], strict=True):
            count = counts[metric]
            claim(f"P2 higher {dataset} {metric} (of 3,000)", stated, f"{count} ({count/3000:.1%})")

        for kind in ("raw", "centered"):
            pairwise_rates = []
            for j, name in enumerate(METHODS):
                increased = {}
                for metric in ("pairwise", "qinf"):
                    clean = scores_cube(scores, dataset, name, kind, 0, "clean", metric)
                    uniform = np.array([scores_cube(scores, dataset, name, kind, rate, "uniform", metric)
                                        for rate in RATES])
                    increased[metric] = uniform - clean > tolerance(clean)
                pairwise_rates.append(increased["pairwise"].mean())
                if dataset == "clinc150" and name == "tfidf":
                    centered_qinf.append(increased["qinf"].mean())
                if kind != "raw":
                    continue
                same = increased["pairwise"] == increased["qinf"]
                agreement = same.mean()
                low, high = percentile_interval(same.mean(axis=0), boot)
                if dataset == "clinc150" and name in ("tfidf", "minilm"):
                    clinc_intervals[name] = low, high
                norm = scores_cube(scores, dataset, name, kind, 0, "clean", "mean_norm2")
                eigen = scores_cube(scores, dataset, name, kind, 0, "clean", "lambda_max")
                ratio = np.median(norm / eigen)
                compare_row(direction[dataset, name], bases=100, pairs=same.size, ratio_median_clean=ratio,
                            agreement=agreement, agreement_low=low, agreement_high=high)
                agreements.append(agreement)
                ratios.append(ratio)
                claim(f"direction {dataset} {name} (% with interval, then ratio)", stated_direction[i][j],
                      f"{100*agreement:.1f} [{100*low:.1f}, {100*high:.1f}] {ratio:.3f}")
            stated = (("16.3–40.0", "0.0–23.3"), ("23.0–47.0", "10.3–30.3"))[i][kind == "centered"]
            claim(f"centering {dataset} {kind} pairwise range % (300 comparisons per representation)",
                  stated, percent_range(pairwise_rates))
    claim("centering CLINC150 TF-IDF q=inf raw to centered", "29.3–30.7",
          "–".join(f"{100*x:.1f}" for x in centered_qinf))
    claim("followup README agreement range %", "78.3–99.7", percent_range(agreements))
    claim("scatter total points / above 0.98", "10 / 6", f"{len(ratios)} / {sum(x > 0.98 for x in ratios)}")
    lows, highs = zip(*clinc_intervals.values(), strict=True)
    print(f"CLINC150 TF-IDF/MiniLM interval overlap in %: {100*max(lows):.6f} to {100*min(highs):.6f}")
    assert max(lows) < min(highs)


def samples_file(path, category, domain, per_class, seed):
    bases = json_lines(path)
    assert len(bases) == 100
    for t, base in enumerate(bases):
        assert base["t"] == t and base["seed"] == seed + t
        rows = base["samples"]
        assert len(rows) == len({row["id"] for row in rows}) == 10 * per_class
        groups = [rows[i:i+per_class] for i in range(0, len(rows), per_class)]
        classes = []
        domains = []
        for group in groups:
            assert len({(row[category], row[domain]) for row in group}) == 1
            classes.append(group[0][category])
            domains.append(group[0][domain])
        assert len(set(classes)) == 10 and sorted(Counter(domains).values()) == [2] * 5
        if category == "y":
            assert max(row["tokens"] for row in rows) <= 256
    return bases


def base_ids(bases):
    return [[row["id"] for row in base["samples"]] for base in bases]


def overlap(wos, calibration):
    pairs = list(combinations(map(set, wos), 2))
    shared = sum(bool(a & b) for a, b in pairs)
    positions = sum(map(len, wos))
    unique = len(set().union(*map(set, wos)))
    claim("WOS validation positions / distinct IDs", "60000 / 17355", f"{positions} / {unique}")
    claim("WOS base pairs sharing at least one article", "72%", f"{shared/len(pairs):.0%}")
    print(f"Overlap numerator and denominator: {shared}/{len(pairs)} = {shared/len(pairs):.9%}")
    assert all(set(v).isdisjoint(c) for v, c in zip(wos, calibration, strict=True))
    claim("calibration/validation per WOS base", "100 / 600", f"{len(calibration[0])} / {len(wos[0])}")


def wos_texts(e8, archive_path):
    assert digest(archive_path) == "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a"
    rows = [{key: int(value) for key, value in row.items()} for row in csv_rows(e8)]
    assert [row["row"] for row in rows] == list(range(len(rows)))
    modes = []
    for column in ("yl1", "yl2"):
        counters = defaultdict(Counter)
        for row in rows:
            counters[row["y"]][row[column]] += 1
        modes.append({y: min(c, key=lambda n: (-c[n], n)) for y, c in counters.items()})
    conflict = 0
    first = {}
    texts = {}
    with ZipFile(archive_path) as archive, archive.open("WOS46985/X.txt") as stream:
        for row, line in zip(rows, stream, strict=True):
            text = " ".join(line.decode("utf-8").split()).lower()
            i = row["row"]
            assert first.setdefault(text, i) == row["first_row"]
            if i != row["first_row"]:
                continue
            if any(row[col] != mode[row["y"]] for col, mode in zip(("yl1", "yl2"), modes)):
                conflict += 1
            elif row["tokens"] <= 256:
                texts[f"wos-{i:05d}"] = text
    claim("WOS eligible population / conflicting rows excluded", "20917 / 170", f"{len(texts)} / {conflict}")
    return texts


def check_metadata(tree, outputs):
    rows = csv_rows(outputs / "encoding/summary.csv")
    runs = read_json(outputs / "encoding/run.json")["runs"]
    stated = ("384 256 26.3 795.98 0.12", "768 256 114.6 182.46 0.48",
              "1024 299 647.2 32.32 2.34", "2560 299 4380.7 4.77 15.44")
    for row, target in zip(rows, stated, strict=True):
        run = runs[row["model"]]
        num_rows = sum(block["rows"] for block in run["blocks"].values())
        seconds = sum(block["inference_seconds"] for block in run["blocks"].values())
        peak = max(s["gpu_peak_allocated_bytes"] for s in run["sessions"]) / 2**30
        assert num_rows == int(row["rows"]) == 20917
        assert run["source_commit"].startswith("7e37e37") and len(run["sessions"]) == 1
        assert run["environment"]["gpu"] == "NVIDIA L4"
        assert run["max_tokens"] == int(row["max_tokens"])
        assert run["settings"]["dimension"] == int(row["dimension"])
        compare_row(row, inference_seconds=round(seconds, 3),
                    rows_per_second=round(num_rows / seconds, 2), peak_GiB=round(peak, 3))
        claim(f"encoding {row['model']} (dim, max tokens, seconds, rows/s, peak GiB)",
              target, f"{row['dimension']} {row['max_tokens']} {seconds:.1f} {num_rows/seconds:.2f} {peak:.2f}")
        print(f"Encoding {row['model']}: {num_rows} rows, 1 recorded session, peak {peak:.12f} GiB "
              f"(CSV already rounded to {row['peak_GiB']}).")
    history = csv_rows(tree / "outputs/followup/E6/errors.csv")
    medians = [np.median([float(row[field]) for row in history])
               for field in ("calibrated_abs_error", "constant_abs_error")]
    claim("main README E6 historical median abs errors in pp", "0.7 / 0.7",
          " / ".join(f"{value:.1f}" for value in medians))
    print(f"E6 medians in pp: {medians[0]:.9f} / {medians[1]:.9f}")
    p2 = csv_rows(tree / "outputs/followup/step1/results/p2.csv")
    facts = [row for row in p2 if row["kind"] == "raw" and row["metric"] == "nearest_neighbor"]
    step1_zero = sum(int(row["zero_difference_pairs"]) for row in facts
                     if (row["sample_size"], row["rate"], row["variant"]) == ("300", "10", "3"))
    print(f"Step 1 raw NN n=300, 10%, three sources identical-to-uniform cells: {step1_zero}; "
          f"retained comparisons: {sum(int(row['count']) for row in facts)}; "
          f"higher: {sum(int(row['higher']) for row in facts)}")


def design(outputs, bases):
    ledgers = {}
    for dataset, seed0, stage in (("wos", 410000, "results"), ("clinc150", 310000, "baseline")):
        replay = index_rows(csv_rows(outputs / stage / "replay.csv"), "t", "percent")
        ids = bases[dataset]
        for t, base in enumerate(ids):
            for j, rate in enumerate(RATES):
                m = rate * 60 // 100
                seed = seed0 + 3*t + j
                keys = np.random.default_rng(seed).random((10000, 10, 60))
                order = np.argsort(keys, axis=-1, kind="stable")
                del keys
                changes = np.zeros(order.shape, dtype=np.int8)
                draws = np.arange(10000)[:, None, None]
                groups = np.arange(10)[None, :, None]
                changes[draws, groups, order[:, :, :m]] = -1
                changes[draws, groups, order[:, :, m:2*m]] = 1
                row = replay[str(t), str(rate)]
                assert (int(row["seed"]), int(row["replaced_per_class"]), int(row["draws"])) == (seed, m, 10000)
                assert hashlib.sha256(changes).hexdigest() == row["changes_sha256"], (dataset, t, rate)
                order0 = order[0] + 60 * np.arange(10)[:, None]
                del order, changes
                retained = np.sort(order0[:, m:].ravel())
                removed = order0[:, :m]
                versions = {}
                source_sets = {}
                assert len(retained) == 600 - 10*m
                for k in (m, 3, 1):
                    perm = np.arange(600).reshape(10, 60)
                    perm[groups[0], removed % 60] = order0[:, m + np.arange(m) % k]
                    perm = perm.ravel()
                    count = np.bincount(perm, minlength=len(base))
                    sources = np.flatnonzero(count > 1)
                    assert np.array_equal(np.flatnonzero(count), retained)
                    assert np.array_equal(count.reshape(10, 60).sum(axis=1), np.full(10, 60))
                    assert np.array_equal(perm // 60, np.arange(600) // 60)
                    assert len(sources) == 10*k and len(perm) == 600
                    variant = "uniform" if k == m else str(k)
                    versions[variant] = perm
                    source_sets[variant] = sources
                lost = {}
                for variant in ("3", "1"):
                    u, c = source_sets["uniform"], source_sets[variant]
                    assert set(c) < set(u)
                    lost[variant] = np.setdiff1d(u, c)
                    assert len(lost[variant]) == 10*(m-int(variant))
                ledgers[dataset, t, rate] = retained, versions, lost
        print(f"{dataset}: {len(replay)} full replacement-stream hashes match. Draw 0 verified same retained "
              "positions, equal totals/class counts, strict source inclusion and 10(m-k) lost sources.")
    print("Lost sources by 10/30/50%: k=3 yields 30/150/270, k=1 yields 50/170/290.")
    return ledgers


def nearest(distance, positions):
    multiset = distance[np.ix_(positions, positions)]
    np.fill_diagonal(multiset, np.inf)
    return multiset.min(axis=1).mean()


def synthetic():
    rng = random.Random(77344)
    tied = 0
    strict = 0
    reverse_without_nesting = 0
    for trial in range(20000):
        ntypes = rng.randint(3, 8)
        # Alternate exact cosine distances between signed basis vectors (collisions possible)
        # with a shared directed distance table that need not satisfy a triangle inequality.
        if trial % 2:
            vectors = np.eye(4)[[rng.randrange(4) for _ in range(ntypes)]]
            vectors *= np.array([rng.choice((-1, 1)) for _ in range(ntypes)])[:, None]
            distance = 1 - vectors @ vectors.T
        else:
            distance = np.array(rng.choices(range(4), k=ntypes**2)).reshape(ntypes, ntypes)
            distance = distance.astype(float)
            np.fill_diagonal(distance, 0)
        u = set(rng.sample(range(ntypes), rng.randint(1, ntypes)))
        c = set(rng.sample(sorted(u), rng.randint(1, len(u))))
        r = list(range(ntypes))
        copies = ntypes + 2
        u_pos = r + sorted(u) + rng.choices(sorted(u), k=copies-len(u))
        c_pos = r + sorted(c) + rng.choices(sorted(c), k=copies-len(c))
        delta = distance.copy()
        np.fill_diagonal(delta, np.inf)
        predicted = sum(delta.min(axis=1)[list(u-c)]) / len(u_pos)
        gap = nearest(distance, c_pos) - nearest(distance, u_pos)
        assert abs(gap - predicted) < 1e-12
        assert (gap > 1e-12) == (predicted > 0)
        tied += abs(gap) <= 1e-12
        strict += gap > 1e-12
        other = set(rng.sample(r, rng.randint(1, ntypes)))
        if not other <= u:
            other_pos = r + sorted(other) + rng.choices(sorted(other), k=copies-len(other))
            reverse_without_nesting += nearest(distance, other_pos) < nearest(distance, u_pos) - 1e-12
    assert tied and strict and reverse_without_nesting
    print(f"Synthetic trials: 20000, nested ties {tied}, strict {strict}, counterexamples 0. "
          f"Without nesting found {reverse_without_nesting} reversals.")
    # A=(1,0), B=(0,1), C=(-1,0), D=(1,0); the normalised distinct texts A and D collide.
    x = np.array([[1, 0], [0, 1], [-1, 0], [1, 0]])
    distance = 1 - x @ x.T
    print("Non-nesting cosine example: R=A,B,C,D; uniform extras A,D; concentrated extras B,B; "
          f"NN_u={nearest(distance.astype(float), [0,1,2,3,0,3]):.9f} "
          f"NN_c={nearest(distance.astype(float), [0,1,2,3,1,1]):.9f}")


def exact_collisions(matrix, index, ids):
    fingerprints = defaultdict(list)
    for row_id in sorted(ids):
        value = matrix[index[row_id]]
        if isinstance(matrix, np.ndarray):
            key = np.ascontiguousarray(value).tobytes()
        else:
            key = value.indices.tobytes(), value.data.tobytes()
        fingerprints[key].append(row_id)
    return {pair for matches in fingerprints.values() for pair in combinations(matches, 2)}


def check_vectors(repo, tree, scores, bases, design_rows):
    corpora = {
        "wos": wos_texts(tree / "outputs/followup/E8/rows.csv", repo / "data/followup/wos/WebOfScience.zip"),
        "clinc150": {row["id"]: row["text"] for row in json_lines(repo / "data/processed/clean.jsonl")},
    }
    encoding = {
        "wos": read_json(tree / "outputs/followup/step2/encoding/run.json")["runs"],
        "clinc150": read_json(tree / "outputs/followup/full/run.json")["runs"],
    }
    min_positive, min_gap, max_residual, max_copy, max_direct = np.inf, np.inf, 0., 0., 0.
    checked = 0
    wos_in_base = {}
    for dataset in DATASETS:
        texts = corpora[dataset]
        ids_used = set().union(*map(set, bases[dataset]))
        assert len({texts[row_id] for row_id in ids_used}) == len(ids_used)
        for name in METHODS:
            if name == "tfidf":
                index = {row_id: i for i, row_id in enumerate(texts)}
                matrix = TfidfVectorizer(dtype=np.float64, analyzer="word", ngram_range=(1, 1),
                                         lowercase=True, stop_words=None, norm="l2",
                                         token_pattern=r"(?u)\b\w\w+\b").fit_transform(texts.values())
                matrix.sort_indices()
            else:
                cache = "qwen06b" if name == "qwen" else name
                path = repo / "data/followup" / f"{dataset}-fp32" / cache
                ids = read_json(path / "row_ids.json")
                index = {row_id: i for i, row_id in enumerate(ids)}
                assert len(index) == len(ids) and index.keys() == texts.keys()
                matrix = np.load(path / "vectors.npy", mmap_mode="r", allow_pickle=False)
                assert matrix.dtype == np.float64 and len(matrix) == len(ids)
                run = encoding[dataset][cache]
                assert digest(path / "row_ids.json") == run["ids_sha256"]
                assert digest(path / "vectors.npy") == run["vectors_sha256"]
            collisions = exact_collisions(matrix, index, ids_used)
            occurrences = Counter()
            base_sets = list(map(set, bases[dataset]))
            for a, b in sorted(collisions):
                count = sum(a in base and b in base for base in base_sets)
                if count:
                    occurrences[(a, b)] = count
            if dataset == "wos":
                wos_in_base[name] = set(occurrences)
                print(f"WOS vector equality {name}: {len(collisions)} pairs across union, "
                      f"{len(occurrences)} in at least one base; ID pairs/base counts {dict(occurrences)}")
            smallest, worst_gap, worst_score = 600, 0., 0.
            zero_by_rate = Counter()
            for t, ids in enumerate(bases[dataset]):
                positions = [index[row_id] for row_id in ids]
                x = matrix[positions]
                if not isinstance(matrix, np.ndarray):
                    x = x.toarray()
                gram = x @ x.T
                np.testing.assert_allclose(gram.diagonal(), 1., atol=1e-10, rtol=0)
                distance = 1 - np.clip(gram, -1., 1.)
                for rate in RATES:
                    retained, versions, lost = design_rows[dataset, t, rate]
                    retained_dist = distance[np.ix_(retained, retained)]
                    np.fill_diagonal(retained_dist, np.inf)
                    delta = np.full(600, np.nan)
                    delta[retained] = retained_dist.min(axis=1)
                    direct, published = {}, {}
                    for variant, order in versions.items():
                        direct[variant] = nearest(distance, order)
                        published[variant] = float(scores[dataset, name, str(t), "raw", str(rate),
                                                          variant]["nearest_neighbor"])
                        worst_score = max(worst_score, abs(direct[variant] - published[variant]))
                        is_copy = np.bincount(order, minlength=600)[order] > 1
                        max_copy = max(max_copy, distance[order[is_copy], order[is_copy]].max())
                    for variant, lost_ids in lost.items():
                        d = delta[lost_ids]
                        npositive = np.count_nonzero(d > ZERO)
                        zero_by_rate[rate, variant] += len(d) - npositive
                        smallest = min(smallest, npositive)
                        gap = d.sum() / 600
                        min_gap = min(min_gap, gap)
                        worst_gap = max(worst_gap, abs(gap - (published[variant] - published["uniform"])))
                        max_direct = max(max_direct, abs(gap - (direct[variant] - direct["uniform"])))
                        checked += 1
            print(f"NN {dataset} {name}: 600 cells, minimum #delta>{ZERO:g} = {smallest}, "
                  f"max published gap residual {worst_gap:.3e}, max direct-score residual {worst_score:.3e}, "
                  f"delta<={ZERO:g} counts by (rate, variant) {dict(zero_by_rate)}")
            min_positive = min(min_positive, smallest)
            max_residual = max(max_residual, worst_gap)
    claim("raw P2 cells checked / min strictly positive lost sources", "6000 / >=27",
          f"{checked} / {'>=27' if min_positive >= 27 else min_positive}")
    print(f"All cells: minimum positive count {min_positive}, minimum gap {min_gap:.12g}, "
          f"max abs sum(delta)/600 minus published gap {max_residual:.3e}, "
          f"max same residual using direct multiset scores {max_direct:.3e}, "
          f"largest computed exact-copy distance {max_copy:.3e}")
    anchors = [wos_in_base[name] for name in METHODS[:3]]
    claim("distinct WOS ID pairs co-occurring and identical in TF-IDF, MiniLM, and BGE",
          "1", str(len(set.intersection(*anchors))))
    assert checked == 6000 and min_positive > 0 and max_residual < ZERO


def figures(tree, outputs):
    folder = outputs / "figures"
    expected = {"direction.pdf", "direction.png", "p2_concentration.pdf", "p2_concentration.png", "run.json"}
    seen = set()
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        sha, file = line.split()
        assert digest(folder / file) == sha
        seen.add(file)
    assert seen == expected
    record = read_json(folder / "run.json")
    inputs = {"outputs/followup/step2/results/p2.csv", "outputs/followup/step2/results/direction.csv"}
    assert record["input_sha256"].keys() == inputs
    for file, sha in sorted(record["input_sha256"].items()):
        assert digest(tree / file) == sha
        print(f"Figure recorded input matches {file}: {sha}")
    print(f"Figure SHA256SUMS matches all five files. Generator commit {record['git_commit']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", type=Path, required=True, help="Checkout with frozen published outputs")
    parser.add_argument("--repo", type=Path, required=True, help="Read-only repo with local vectors and corpora")
    args = parser.parse_args()
    tree, repo = args.worktree, args.repo
    outputs = tree / "outputs/followup/step2"
    print(f"Python {platform.python_version()}, {platform.system()} {platform.release()} {platform.machine()}, "
          f"NumPy {np.__version__}, scikit-learn {sklearn.__version__}; CPU only")
    error_audit(outputs)
    scores = index_rows(csv_rows(outputs / "results/descriptive_scores.csv"),
                        "dataset", "representation", "t", "kind", "percent", "variant")
    descriptions(outputs, scores)
    check_metadata(tree, outputs)
    figures(tree, outputs)
    wos = samples_file(outputs / "wos-samples/validation.jsonl", "y", "yl1", 60, 400000)
    calibration = samples_file(outputs / "wos-samples/calibration.jsonl", "y", "yl1", 10, 400000)
    clinc = samples_file(outputs / "baseline/bases.jsonl", "intent", "domain", 60, 300000)
    bases = {"wos": base_ids(wos), "clinc150": base_ids(clinc)}
    overlap(bases["wos"], base_ids(calibration))
    synthetic()
    ledgers = design(outputs, bases)
    check_vectors(repo, tree, scores, bases, ledgers)
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"Peak RSS bytes: {maxrss if sys.platform == 'darwin' else maxrss * 1024}")


if __name__ == "__main__":
    main()
