"""CPU-only, specification-based replay. No project modules are imported."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
from hashlib import file_digest, sha256
import json
from math import fsum, isclose, isfinite
from pathlib import Path
from random import Random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

CORPUS_SHA = "5e5ddc10a7c706256a257ba068f8cf62038f04e01b620f8a454f57fd405a0f37"
WOS_SHA = {
    "WebOfScience.zip": "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
MODELS = {"minilm": ("minilm", 384), "bge": ("bge", 768),
          "qwen": ("qwen06b", 1024), "qwen4b": ("qwen4b", 2560)}
WORD = r"(?u)\b\w\w+\b"
PERCENTS = (10, 30, 50)
N, DRAWS, BASES = 600, 10000, 100


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def tolerance(clean):
    return 1e-10 + 1e-8 * abs(clean)


def draw(pool, seed, count):
    rng = Random(seed)
    for domain in rng.sample(sorted(pool), 5):
        for label in rng.sample(sorted(pool[domain]), 2):
            yield domain, label, rng.sample(pool[domain][label], count)


def replacements(seed, m):
    keys = np.random.default_rng(seed).random((DRAWS, 10, 60), dtype=np.float64)
    rank = np.argsort(keys, axis=-1, kind="stable")
    changes = np.zeros(rank.shape, dtype=np.int8)
    changes[np.arange(DRAWS)[:, None, None], np.arange(10)[None, :, None],
            rank[:, :, :2 * m]] = np.repeat((-1, 1), m)
    return changes.reshape(DRAWS, N)


def unit_gram(matrix):
    gram = matrix @ matrix.T
    if not isinstance(gram, np.ndarray):
        gram = gram.toarray()
    require(np.all(np.isfinite(gram)) and
            np.max(np.abs(gram - gram.T)) <= 1e-10 and
            np.max(np.abs(gram.diagonal() - 1)) <= 1e-10,
            "nonfinite, asymmetric or non-unit CLINC150 Gram")
    return gram


def score_counts(gram, distance, clean, weights):
    # For unit vectors, ||sum_i w_i x_i||² = w^T K w. Evaluate the
    # polluted score directly from this norm and subtract it from clean.
    norms = np.einsum("ij,ij->i", weights @ gram, weights)
    polluted = (N - norms / N) / (N - 1)
    drop = clean - polluted
    e = weights[0] - 1
    direct_ids = np.repeat(np.arange(N), weights[0].astype(int))
    direct = distance[np.ix_(direct_ids, direct_ids)].sum() / (N * (N - 1))
    identity_drop = (2 * (e @ distance).sum() + (e @ distance) @ e) / (N * (N - 1))
    identity_error = float(abs((direct - clean) - identity_drop))
    norm_error = float(abs(direct - polluted[0]))
    tol = tolerance(clean)
    require(max(identity_error, norm_error) <= tol, "CLINC150 direct draw-zero disagreement")
    up = int(np.count_nonzero(drop < -tol))
    down = int(np.count_nonzero(drop > tol))
    gap = np.abs(np.abs(drop) - tol)
    nearest = int(np.argmin(gap))
    return {
        "up": up, "tie": DRAWS - up - down, "down": down, "clean": clean,
        "boundary": [float(gap[nearest]), nearest, float(drop[nearest]), tol],
        "direct_identity_error": identity_error, "direct_norm_error": norm_error,
    }


def baseline(corpus, cache):
    require(digest(corpus) == CORPUS_SHA, "CLINC150 corpus digest")
    rows = read_jsonl(corpus)
    ids = [row["id"] for row in rows]
    require(len(ids) == len(set(ids)) == 22491, "CLINC150 population or duplicate IDs")
    pool = defaultdict(lambda: defaultdict(list))
    for pos, row in enumerate(rows):
        pool[row["domain"]][row["intent"]].append(pos)
    require(len(pool) == 10 and sum(map(len, pool.values())) == 150, "CLINC150 classes")

    matrices = {
        "tfidf": TfidfVectorizer(analyzer="word", ngram_range=(1, 1), lowercase=True,
                                 stop_words=None, norm="l2", token_pattern=WORD,
                                 dtype=np.float64).fit_transform(row["text"] for row in rows)
    }
    tfidf = matrices["tfidf"]
    require(np.all(tfidf.getnnz(axis=1) > 0) and np.all(np.isfinite(tfidf.data)), "CLINC150 TF-IDF")
    indices = {"tfidf": dict(zip(ids, range(len(ids))))}
    for name, (folder, dim) in MODELS.items():
        location = cache / folder
        order = read_json(location / "row_ids.json")
        values = np.load(location / "vectors.npy", allow_pickle=False, mmap_mode="r")
        require(len(order) == len(ids) and set(order) == set(ids), f"{name} cache IDs")
        require(values.shape == (len(ids), dim) and values.dtype == np.float64, f"{name} cache shape or dtype")
        for start in range(0, len(ids), 512):
            norms = np.linalg.norm(values[start:start + 512], axis=1)
            require(np.all(np.isfinite(norms)) and np.max(np.abs(norms - 1)) <= 1e-10,
                    f"{name} cache has invalid or non-unit rows")
        matrices[name] = values
        indices[name] = dict(zip(order, range(len(order))))

    bases, replays, counts = [], [], []
    for t in range(BASES):
        seed = 300000 + t
        samples = [{"id": ids[pos], "domain": domain, "intent": intent}
                   for domain, intent, positions in draw(pool, seed, 60) for pos in positions]
        bases.append({"t": t, "seed": seed, "condition": [5, 2, 60], "samples": samples})
        grams = {}
        for name, matrix in matrices.items():
            gram = unit_gram(matrix[[indices[name][row["id"]] for row in samples]])
            distance = 1 - np.clip(gram, -1, 1)
            np.fill_diagonal(distance, 0)
            grams[name] = (gram, distance, float(distance.sum() / (N * (N - 1))))
        for j, percent in enumerate(PERCENTS):
            replacement_seed = 310000 + 3 * t + j
            changes = replacements(replacement_seed, 60 * percent // 100)
            replays.append({"t": t, "percent": percent, "seed": replacement_seed,
                            "sha256": sha256(changes).hexdigest()})
            weights = changes.astype(np.float64) + 1
            for name, (gram, distance, clean) in grams.items():
                counts.append({"t": t, "percent": percent, "representation": name,
                               **score_counts(gram, distance, clean, weights)})
        if (t + 1) % 25 == 0:
            print(f"A computed {t + 1}/{BASES} CLINC150 bases", flush=True)
    means = []
    for name in matrices:
        for percent in PERCENTS:
            cells = [row for row in counts if (row["representation"], row["percent"]) == (name, percent)]
            totals = {direction: sum(row[direction] for row in cells) for direction in ("up", "tie", "down")}
            means.append({"representation": name, "percent": percent, **totals,
                          "rate": fsum(row["up"] / DRAWS for row in cells) / BASES})
    return {"bases": bases, "replays": replays, "counts": counts, "means": means}


def mode(values):
    frequencies = Counter(values)
    return min(frequencies, key=lambda value: (-frequencies[value], value))


def wos_population(location):
    for name, expected in WOS_SHA.items():
        require(digest(location / name) == expected, f"WOS input digest {name}")
    with ZipFile(location / "WebOfScience.zip") as archive:
        def lines(member):
            data = archive.read(f"WOS46985/{member}.txt").decode("utf-8")
            return data.removesuffix("\r\n").split("\r\n")

        texts = [" ".join(line.split()).lower() for line in lines("X")]
        labels = list(zip(*(map(int, lines(name)) for name in ("Y", "YL1", "YL2")), strict=True))
    require(len(texts) == len(labels) == 46985, "WOS source row count")
    tokenizer = Tokenizer.from_file(str(location / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    first, by_class, rows = {}, defaultdict(list), []
    for start in range(0, len(texts), 128):
        batch = tokenizer.encode_batch(texts[start:start + 128], add_special_tokens=True)
        for pos, encoding in enumerate(batch, start):
            y, yl1, yl2 = labels[pos]
            row = {"row": pos, "y": y, "yl1": yl1, "yl2": yl2, "tokens": len(encoding.ids),
                   "first_row": first.setdefault(texts[pos], pos)}
            rows.append(row)
            by_class[y].append(row)

    pool, subdomains, eligible = defaultdict(dict), [], {}
    word = re.compile(WORD)
    for y, group in sorted(by_class.items()):
        yl1, yl2 = (mode(row[field] for row in group) for field in ("yl1", "yl2"))
        duplicates = conflicts = too_long = 0
        usable = []
        for row in group:
            duplicate = row["first_row"] != row["row"]
            conflict = (row["yl1"], row["yl2"]) != (yl1, yl2)
            long = row["tokens"] > 256
            duplicates += duplicate
            conflicts += conflict
            too_long += long
            if not (duplicate or conflict or long):
                pos = row["row"]
                require(word.search(texts[pos]) is not None, f"WOS row {pos} has no word token")
                sample = {"id": f"wos-{pos:05}", "y": y, "yl1": yl1, "tokens": row["tokens"]}
                eligible[sample["id"]] = sample
                usable.append(sample)
        qualifying = len(usable) >= 70
        if qualifying:
            pool[yl1][y] = usable
        subdomains.append({"y": y, "yl1": yl1, "yl2": yl2, "total": len(group),
                           "duplicate": duplicates, "label_conflict": conflicts, "too_long": too_long,
                           "eligible": len(usable), "qualifying": qualifying})
    require(len(eligible) == 20917 and sum(map(len, pool.values())) == 95 and len(pool) == 7,
            "WOS population totals differ from protocol")
    return rows, subdomains, eligible, pool


def wos_splits(pool):
    validation, calibration = [], []
    for t in range(BASES):
        seed = 400000 + t
        groups = [sample for _, _, sample in draw(pool, seed, 70)]
        for dest, chosen in ((validation, slice(60)), (calibration, slice(60, 70))):
            dest.append({"t": t, "seed": seed, "samples": [row for group in groups for row in group[chosen]]})
    return validation, calibration


def compute(corpus, cache, wos, snapshot):
    started = perf_counter()
    result = baseline(corpus, cache)
    print(f"A independent compute {perf_counter() - started:.2f} s", flush=True)
    started = perf_counter()
    rows, subdomains, eligible, pool = wos_population(wos)
    validation, calibration = wos_splits(pool)
    result.update(rows=rows, subdomains=subdomains, eligible=eligible,
                  validation=validation, calibration=calibration)
    print(f"B/C independent compute {perf_counter() - started:.2f} s", flush=True)
    with snapshot.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True, separators=(",", ":"))
    print(f"Independent text-free snapshot saved before comparison, SHA-256 {digest(snapshot)}", flush=True)


def split_issues(validation, calibration, eligible):
    issues = set()
    if len(validation) != BASES or len(calibration) != BASES:
        issues.add("base count")
    seen = set()
    for t, (val, cal) in enumerate(zip(validation, calibration)):
        if any(base["t"] != t or base["seed"] != 400000 + t for base in (val, cal)):
            issues.add(f"t={t} seed/index")
        ordered_classes = []
        sample_sets = []
        for split, base, size in (("validation", val, 60), ("calibration", cal, 10)):
            samples = base["samples"]
            ids = {row["id"] for row in samples}
            sample_sets.append(ids)
            if len(samples) != 10 * size or len(ids) != len(samples):
                issues.add(f"t={t} {split} size/uniqueness")
            classes = [(row["yl1"], row["y"]) for row in samples[::size]]
            ordered_classes.append(classes)
            if any((row["yl1"], row["y"]) != classes[pos // size]
                   for pos, row in enumerate(samples)):
                issues.add(f"t={t} {split} class blocks")
            if len(set(classes)) != 10 or sorted(Counter(domain for domain, _ in classes).values()) != [2] * 5:
                issues.add(f"t={t} {split} domain/class balance")
            for row in samples:
                if row["tokens"] > 256:
                    issues.add(f"t={t} {split} token limit")
                if eligible.get(row["id"]) != row:
                    issues.add(f"t={t} {split} eligibility or metadata")
        if ordered_classes[0] != ordered_classes[1]:
            issues.add(f"t={t} split class order")
        if sample_sets[0] & sample_sets[1]:
            issues.add(f"t={t} split overlap")
        union = frozenset().union(*sample_sets)
        if union in seen:
            issues.add(f"t={t} duplicate base")
        seen.add(union)
    return sorted(issues)


def seed_issues(bases, replays, validation, calibration):
    declarations = {
        "pilot": (1000, 1038), "formal": (2000, 2389), "extension": (3000, 3389),
        "exploration": (100000, 199999), "step1": (200000, 299999),
        "baseline sampling": (300000, 309999), "baseline replacements": (310000, 379999),
        "baseline intervals": (380000, 399999), "WOS sampling": (400000, 409999),
        "WOS replacements": (410000, 479999), "WOS intervals": (480000, 499999),
    }
    actual = {
        "baseline sampling": [row["seed"] for row in bases],
        "baseline replacements": [row["seed"] for row in replays],
        "baseline intervals": [380000],
        "WOS sampling": [row["seed"] for row in validation],
        "WOS replacements": list(range(410000, 410300)),
        "WOS intervals": [480000],
    }
    issues = []
    for role, seeds in actual.items():
        lo, hi = declarations[role]
        if len(seeds) != len(set(seeds)) or any(not lo <= seed <= hi for seed in seeds):
            issues.append(f"{role} duplicate seed or out of range")
        for other, (other_lo, other_hi) in declarations.items():
            if other != role and any(other_lo <= seed <= other_hi for seed in seeds):
                issues.append(f"{role} overlaps {other}")
    if [row["seed"] for row in calibration] != actual["WOS sampling"]:
        issues.append("calibration and validation seeds differ")
    return issues


def record_differences(expected, actual, fields, label):
    issues = []
    if len(expected) != len(actual):
        issues.append(f"{label} row count expected={len(expected)} actual={len(actual)}")
    for pos, (left, right) in enumerate(zip(expected, actual)):
        different = [field for field in fields if left.get(field) != right.get(field)]
        if different:
            issues.append(f"{label} row={pos} fields={','.join(different)}")
    return issues


def report(label, issues):
    print(f"{label} {'FAIL' if issues else 'PASS'} ({len(issues)} discrepancies)")
    for issue in issues:
        print(f"  {issue}")
    return bool(issues)


HISTORY = ("e71d1fe", "1d935da", "6013335", "0ddcacd")
BASE_FILES = {"bases.jsonl", "simulations.csv", "replay.csv", "baseline.csv",
              "run.json", "SHA256SUMS"}
LIST_FILES = {"validation.jsonl", "calibration.jsonl", "run.json", "SHA256SUMS"}
E8_FILES = {"rows.csv", "subdomains.csv", "domains.csv", "exclusions.csv", "run.json", "SHA256SUMS"}


def verify_manifest(directory, files, label):
    issues = []
    manifest = directory / "SHA256SUMS"
    entries = {}
    for num, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not match or match[2] not in files - {manifest.name} or match[2] in entries:
            issues.append(f"{label} invalid manifest entry at line {num}")
            continue
        entries[match[2]] = match[1]
    if set(entries) != files - {manifest.name} or {path.name for path in directory.iterdir()} != files:
        issues.append(f"{label} checksum coverage or directory contents")
    for name, expected in entries.items():
        if not (directory / name).is_file() or expected != digest(directory / name):
            issues.append(f"{label} SHA-256 {name}")
    print(f"E {label} manifest entries={len(entries)}")
    return issues


def git_metadata(step2):
    repo = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(("git", "-C", str(repo), *args), text=True).splitlines()

    issues = []
    target = "outputs/followup/step2"
    allowed = (
        {"docs/followup/protocol.md"},
        {".gitignore", "docs/followup/step2.md", "diversity/followup/step2.py",
         "diversity/followup/step2_predict.py", "diversity/followup/wos_encode.py",
         "tests/test_step2.py", "tests/test_step2_isolation.py"},
        {f"{target}/baseline/{name}" for name in BASE_FILES},
        {f"{target}/wos-samples/{name}" for name in LIST_FILES},
    )
    chain = git("log", "--first-parent", "--reverse", "--format=%h", f"{HISTORY[0]}^..{HISTORY[-1]}")
    if chain != list(HISTORY):
        issues.append("protocol, code, baseline, lists first-parent order")
    if git("merge-base", HISTORY[-1], "HEAD") != git("rev-parse", HISTORY[-1]):
        issues.append("lists commit is not an ancestor of HEAD")
    for i, (commit, approved) in enumerate(zip(HISTORY, allowed)):
        changes = git("diff-tree", "--no-commit-id", "--name-only", "-r", commit)
        if set(changes) != approved:
            issues.append(f"{commit} changed path set")
        print(f"E commit {commit} paths={len(changes)}")
        if i >= 2:
            for relative in sorted(approved):
                filename = step2 / Path(relative).relative_to(target)
                if git("rev-parse", f"{commit}:{relative}") != git("hash-object", str(filename)):
                    issues.append(f"{commit} differs from present {relative}")
    if {path.name for path in step2.iterdir()} != {"baseline", "wos-samples"}:
        issues.append("unexpected Step 2 publication directory")
    print(f"E git order {' -> '.join(chain)}")
    return issues


def cache_hashes(corpus, cache):
    root = corpus.resolve().parents[2]
    values = {"clean_corpus_jsonl": digest(corpus)}
    for name in ("data/raw/data_full.json", "data/raw/domains.json", "uv.lock"):
        path = root / name
        if path.is_file():
            values[name] = digest(path)
    issues, refs, checked = [], {}, 0
    for folder, _ in MODELS.values():
        directory = cache / folder
        run = read_json(directory / "run.json")
        refs[folder] = {}
        for field, name in (("vectors_sha256", "vectors.npy"), ("ids_sha256", "row_ids.json")):
            refs[folder][field] = digest(directory / name)
            if run.get(field) != refs[folder][field]:
                issues.append(f"{folder} cache {field}")
            checked += 1
        if run.get("input_sha256") != values or len(values) != 4:
            issues.append(f"{folder} cache source input hashes or missing inputs")
        checked += len(values)
    print(f"E cache digest checks={checked} (cache files and named source inputs)")
    return issues, values, refs


def exactly_nested(expected, actual, label):
    issues = []
    if len(expected) != len(actual):
        issues.append(f"{label} expected {len(expected)} bases, got {len(actual)}")
    for t, (want, got) in enumerate(zip(expected, actual)):
        if set(got) != set(want) or any(got.get(key) != want[key] for key in want if key != "samples"):
            issues.append(f"{label} t={t} base metadata/schema")
        issues.extend(record_differences(
            want["samples"], got["samples"], tuple(want["samples"][0]), f"{label} t={t}"))
        for pos, (left, right) in enumerate(zip(want["samples"], got["samples"])):
            if set(left) != set(right):
                issues.append(f"{label} t={t} sample={pos} unexpected or missing fields")
    return issues


DIRECTIONS = {"up": "increased", "tie": "tied", "down": "decreased"}


def count_differences(wanted, published):
    return [f"{field} expected={wanted[field]} actual={published[column]}"
            for field, column in DIRECTIONS.items() if wanted[field] != int(published[column])]


def indexed(rows, fields):
    keys = [tuple(str(row[field]) for field in fields) for row in rows]
    return dict(zip(keys, rows))


def compare_baseline(result, directory, bases):
    issues = exactly_nested(result["bases"], bases, "CLINC150 bases")
    replay_rows = read_csv(directory / "replay.csv")
    actual_replay = [
        {"t": int(row["t"]), "percent": int(row["percent"]), "seed": int(row["seed"]),
         "sha256": row["changes_sha256"]} for row in replay_rows
    ]
    issues.extend(record_differences(result["replays"], actual_replay,
                                     ("t", "percent", "seed", "sha256"), "replacements"))
    if any(int(row["draws"]) != DRAWS or int(row["replaced_per_class"]) != 60 * int(row["percent"]) // 100
           for row in replay_rows):
        issues.append("replacement draws or replacement count per class")

    clean_gaps = []
    keys = ("t", "representation", "percent")
    wanted = indexed(result["counts"], keys)
    published = read_csv(directory / "simulations.csv")
    actual = indexed(published, keys)
    if set(wanted) != set(actual) or len(published) != len(wanted):
        issues.append("simulation keys/row count/duplicate keys")
    for key, row in wanted.items():
        if key not in actual:
            issues.append(f"missing simulation {key}")
            continue
        counter = actual[key]
        discrepancies = count_differences(row, counter)
        if discrepancies:
            gap, draw_index, drop, tol = row["boundary"]
            issues.append(f"simulation {key} {', '.join(discrepancies)}; "
                          f"nearest boundary gap={gap:.17g} draw={draw_index} drop={drop:.17g} tol={tol:.17g}")
        if int(counter["draws"]) != DRAWS:
            issues.append(f"simulation {key} draw count")
        if "clean" in row:
            saved = float(counter["clean_pairwise"])
            gap = abs(row["clean"] - saved)
            clean_gaps.append(gap)
            if not isfinite(saved) or gap > tolerance(row["clean"]):
                issues.append(f"simulation {key} clean pairwise absolute gap={gap:.17g}")

    keys = ("representation", "percent")
    wanted_means = indexed(result["means"], keys)
    published_means = read_csv(directory / "baseline.csv")
    actual_means = indexed(published_means, keys)
    if set(wanted_means) != set(actual_means) or len(published_means) != len(wanted_means):
        issues.append("baseline mean keys/row count/duplicate keys")
    for key, row in wanted_means.items():
        if key not in actual_means:
            issues.append(f"missing baseline mean {key}")
            continue
        saved = actual_means[key]
        delta = row["rate"] - float(saved["reversal_rate"])
        if not isfinite(delta) or abs(delta) > tolerance(row["rate"]):
            issues.append(f"baseline mean {key} absolute gap={abs(delta):.17g}")
        if int(saved["bases"]) != BASES:
            issues.append(f"baseline mean {key} base count")
        issues.extend(f"baseline mean {key} {difference}" for difference in count_differences(row, saved))
        print(f"A mean {key[0]:6} {key[1]}% independent={row['rate']:.17g} "
              f"published={saved['reversal_rate']} delta={delta:+.3g} "
              f"up/tie/down={row['up']}/{row['tie']}/{row['down']}")

    rows = result["counts"]
    closest = min(rows, key=lambda row: row["boundary"][0])
    gap, draw_index, drop, tol = closest["boundary"]
    print(f"A {len(bases)} bases, {len(actual_replay)} array hashes, {len(published)} cells, "
          f"{len(rows) * DRAWS} draws, {len(published_means)} means")
    print(f"A nearest boundary gap={gap:.17g} t={closest['t']} {closest['representation']} "
          f"{closest['percent']}% draw={draw_index} drop={drop:.17g} tol={tol:.17g}")
    print(f"A draw zero max direct/identity gap={max(r['direct_identity_error'] for r in rows):.17g}, "
          f"direct/norm gap={max(r['direct_norm_error'] for r in rows):.17g}")
    if clean_gaps:
        print(f"A clean score rounding differences={sum(gap != 0 for gap in clean_gaps)}/{len(clean_gaps)}, "
              f"max absolute gap={max(clean_gaps):.17g}")
    return issues, actual_replay, actual


def compare_population(result, directory):
    rows = read_csv(directory / "rows.csv")
    subdomains = read_csv(directory / "subdomains.csv")
    mapping = {"total": "rows", "label_conflict": "conflicting", "qualifying": "qualifies"}
    issues = []
    for name, published, aliases in (("rows", rows, {}), ("subdomains", subdomains, mapping)):
        expected = result[name]
        fields = {field: aliases.get(field, field) for field in expected[0]}
        if any(set(row) != set(fields.values()) for row in published):
            issues.append(f"E8 {name} column set")
        converted = [{field: ({"True": True, "False": False}[row[column]] if field == "qualifying"
                              else int(row[column])) for field, column in fields.items()} for row in published]
        issues.extend(record_differences(expected, converted, fields, f"E8 {name}"))
    qualifying = Counter(row["yl1"] for row in result["subdomains"] if row["qualifying"])
    totals = {key: sum(row[key] for row in result["subdomains"])
              for key in ("duplicate", "label_conflict", "too_long", "eligible")}
    print(f"B rows={len(rows)}, subdomains={len(subdomains)}, qualifying={sum(qualifying.values())}, "
          f"qualifying by YL1={sorted(qualifying.items())}, independent totals={totals}")
    return issues


def challenge(result, validation, calibration, published_counts):
    if split_issues(validation, calibration, result["eligible"]):
        return ["published split failed before mutation"]
    problems = []
    for name, target in (("overlap", "split overlap"), ("swapped class", "split class order"),
                         ("wrong seed", "seed/index"), ("over-length source row", "validation token limit")):
        val, cal = deepcopy(validation), deepcopy(calibration)
        if name == "overlap":
            cal[0]["samples"][0] = val[0]["samples"][0]
        elif name == "swapped class":
            samples = cal[0]["samples"]
            samples[:20] = samples[10:20] + samples[:10]
        elif name == "wrong seed":
            val[0]["seed"] += 1
        else:
            sample = val[0]["samples"][0]
            source = next(row for row in result["rows"] if row["tokens"] > 256 and
                          (row["y"], row["yl1"]) == (sample["y"], sample["yl1"]))
            sample.update(id=f"wos-{source['row']:05}", tokens=source["tokens"])
        observed = split_issues(val, cal, result["eligible"])
        if f"t=0 {target}" not in observed:
            problems.append(f"undetected {name}")
        print(f"D {name} -> {', '.join(observed)}")
    row = result["counts"][0]
    saved = published_counts[tuple(str(row[key]) for key in ("t", "representation", "percent"))].copy()
    saved["decreased"] = str(int(saved["decreased"]) + 1)
    caught = count_differences(row, saved)
    if len(caught) != 1 or not caught[0].startswith("down "):
        problems.append("altered count did not fail exactly the down check")
    print(f"D altered count -> {', '.join(caught)}")
    return problems


def provenance(corpus, cache, wos, e8, step2):
    base, lists = step2 / "baseline", step2 / "wos-samples"
    issues, inputs, refs = cache_hashes(corpus, cache)
    repo = Path(__file__).resolve().parents[3]
    discrepancies = git_metadata(step2)
    issues.extend(discrepancies)
    base_run, lists_run, e8_run = (read_json(path / "run.json") for path in (base, lists, e8))
    baseline_inputs = {**inputs, "outputs/followup/full/run.json": digest(repo / "outputs/followup/full/run.json")}
    list_files = {f"outputs/followup/step2/baseline/{name}": base / name for name in BASE_FILES}
    list_files.update({f"outputs/followup/E8/{name}": e8 / name for name in ("rows.csv", "SHA256SUMS")})
    list_files["uv.lock"] = repo / "uv.lock"
    wos_files = {f"data/followup/wos/{name}": wos / name for name in WOS_SHA}
    wos_files["uv.lock"] = repo / "uv.lock"
    for name, run, expected, path, files in (
        ("baseline", base_run, baseline_inputs, base, BASE_FILES),
        ("wos-samples", lists_run, {rel: digest(p) for rel, p in list_files.items()}, lists, LIST_FILES),
        ("E8", e8_run, {rel: digest(p) for rel, p in wos_files.items()}, e8, E8_FILES),
    ):
        issues.extend(verify_manifest(path, files, name))
        recorded = run.get("input_sha256", {})
        if set(recorded) != set(expected):
            issues.append(f"{name} input hash key set")
        issues.extend(f"{name} input SHA-256 {rel}" for rel in sorted(expected) if recorded.get(rel) != expected[rel])
        print(f"E {name} input hashes={len(expected)}")
    with ZipFile(wos / "WebOfScience.zip") as archive:
        members = {f"WOS46985/{name}.txt" for name in ("X", "Y", "YL1", "YL2")}
        if e8_run.get("member_sha256") != {name: sha256(archive.read(name)).hexdigest() for name in members}:
            issues.append("E8 zip member digests")
    if base_run.get("vectors") != refs:
        issues.append("baseline four cache vector / ID digests")
    if base_run.get("seed") != {"sampling": [300000, 300099], "replacement": [310000, 310299]}:
        issues.append("baseline run seed range")
    if lists_run.get("seed") != {"sampling": [400000, 400099]}:
        issues.append("WOS run seed range")
    for label, recorded, expected in (
        ("baseline git_commit", base_run.get("git_commit"), HISTORY[1]),
        ("lists git_commit", lists_run.get("git_commit"), HISTORY[2]),
        ("lists baseline_commit", lists_run.get("baseline_commit"), HISTORY[2]),
    ):
        full = subprocess.check_output(("git", "-C", str(repo), "rev-parse", expected), text=True).strip()
        if recorded != full:
            issues.append(f"{label} expected {expected}")
    print("E linked baseline=6013335; 8 baseline cache references and 4 E8 zip-member digests checked")
    print("E git content scope: artifact schemas/replay and git paths/blob identities; source/test blobs unread")
    return issues


def compare(result, corpus, cache, wos, e8, step2):
    bases = read_jsonl(step2 / "baseline" / "bases.jsonl")
    validation = read_jsonl(step2 / "wos-samples" / "validation.jsonl")
    calibration = read_jsonl(step2 / "wos-samples" / "calibration.jsonl")
    a, replays, counters = compare_baseline(result, step2 / "baseline", bases)
    failed = report("A baseline", a)
    failed |= report("B WOS population", compare_population(result, e8))
    issues = split_issues(validation, calibration, result["eligible"])
    issues.extend(seed_issues(bases, replays, validation, calibration))
    for label, actual in (("validation", validation), ("calibration", calibration)):
        issues.extend(exactly_nested(result[label], actual, label))
    print(f"C bases={len(validation)} validation/calibration entries="
          f"{sum(len(r['samples']) for r in validation)}/{sum(len(r['samples']) for r in calibration)}, "
          f"max listed tokens={max(s['tokens'] for base in validation + calibration for s in base['samples'])}")
    print("C actual seed ranges 300000-300099, 310000-310299, 400000-400099; WOS splits share each base seed")
    failed |= report("C WOS lists and splits", issues)
    failed |= report("D five in-memory mutations", challenge(result, validation, calibration, counters))
    failed |= report("E provenance (source/test content inspection excluded)", provenance(corpus, cache, wos, e8, step2))
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "cache", "wos", "e8", "step2"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    started = perf_counter()
    print(f"Step 2 independent CPU verification (Python {sys.version.split()[0]}, NumPy {np.__version__})")
    print("Counts use weighted unit-vector norms; draw zero also checks direct pair distances and the identity.")
    with TemporaryDirectory(prefix="step2-independent-") as scratch:
        snapshot = Path(scratch) / "replay.json"
        compute(args.corpus, args.cache, args.wos, snapshot)
        failed = compare(read_json(snapshot), **vars(args))
    print(f"Total runtime {perf_counter() - started:.2f} s")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
