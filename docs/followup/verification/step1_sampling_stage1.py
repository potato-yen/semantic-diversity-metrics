"""Step 1 sampling audit using only the protocol and manifests."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

import numpy as np

DIGEST = "5e5ddc10a7c706256a257ba068f8cf62038f04e01b620f8a454f57fd405a0f37"
RATES = (10, 30, 50)
MODES = ("uniform", "3", "1")


def require(condition, rule):
    if not condition:
        raise ValueError(rule)


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def check_base(record, t, corpus):
    n = 300 if t < 100 else 600
    b = n // 10
    require((record["t"], record["sample_size"], record["base_id"]) ==
            (t, n, t % 100), "base numbering")
    require(record["seed"] == 200000 + t, "base seed")
    require(record["condition"] == [10, 1, b], "base condition")
    samples = record["samples"]
    require(len(samples) == n, "base length")
    ids = [row["id"] for row in samples]
    require(len(set(ids)) == n, "duplicate ID")
    require(all(key in corpus for key in ids), "ID missing from corpus")
    require(len({corpus[key]["text"] for key in ids}) == n, "duplicate text")
    labels = [(row["domain"], row["intent"]) for row in samples]
    require(all(label == (corpus[key]["domain"], corpus[key]["intent"])
                for key, label in zip(ids, labels)), "corpus labels")
    blocks = labels[::b]
    require(labels == [label for label in blocks for _ in range(b)], "intent blocks")
    require(len({domain for domain, _ in blocks}) == 10, "domain quota")
    return frozenset(ids)


def check_variant(record, base, j):
    t, n = base["t"], base["sample_size"]
    rate = RATES[j]
    b = n // 10
    m = rate * b // 100
    require(tuple(record[k] for k in ("t", "sample_size", "base_id", "rate_index", "rate")) ==
            (t, n, base["base_id"], j, rate), "variant numbering")
    require(record["seed"] == 210000 + 3*t + j, "replacement seed")
    require(record["replaced_per_intent"] == m, "replacement quota metadata")
    labels = [row["intent"] for row in base["samples"]]
    ids = [row["id"] for row in base["samples"]]
    sources = record["sources"]
    require(set(sources) == set(MODES), "variant modes")
    summaries = []
    for mode, count in zip(MODES, (m, 3, 1)):
        indices = sources[mode]
        require(len(indices) == n, "variant length")
        require(all(type(src) is int and 0 <= src < n for src in indices), "source bounds")
        targets = {i for i, src in enumerate(indices) if i != src}
        require(all(labels[i] == labels[src] for i, src in enumerate(indices)), "cross-intent source")
        require(targets.isdisjoint(indices), "source is a target")
        for start in range(0, n, b):
            positions = [i for i in range(start, start+b) if i in targets]
            require(len(positions) == m, "replacement quota")
            extra = Counter(indices[i] for i in positions)
            require(len(extra) == count, f"{mode} source count")
            require(max(extra.values()) - min(extra.values()) <= 1, "unbalanced source counts")
        unique = {ids[src] for src in indices}
        label_counts = Counter(labels[src] for src in indices)
        require(label_counts == Counter(labels), "intent distribution")
        require(100*(n-len(unique)) == rate*n, "duplicate rate")
        summaries.append((targets, unique, label_counts))
    require(summaries[0] == summaries[1] == summaries[2], "P2 pair controls")
    expected_equal = n == 300 and rate == 10
    require((sources["uniform"] == sources["3"]) == expected_equal, "uniform/3 equality")
    require(sources["1"] != sources["uniform"] and sources["1"] != sources["3"], "single-source equality")
    require(record["identical_to_uniform"] == (["3"] if expected_equal else []), "equality marker")


def reconstruct(n, rate, seed):
    b = n // 10
    m = rate*b // 100
    rng = np.random.default_rng(seed)
    result = {mode: list(range(n)) for mode in MODES}
    for start in range(0, n, b):
        order = rng.permutation(b).tolist()
        for mode, count in zip(MODES, (m, 3, 1)):
            donors = order[m:m+count]
            for i, target in enumerate(order[:m]):
                result[mode][start+target] = start+donors[i % count]
    return result


def injected_checks(base, variant, corpus):
    def reject(label, expected, check, row):
        try:
            check(row)
        except ValueError as exc:
            require(str(exc) == expected, f"{label}: unexpected rejection {exc}")
            print(f"Mutation caught: {label} ({exc})")
        else:
            raise ValueError(f"Mutation escaped: {label}")

    for label, key in (("duplicate sentence", "duplicate ID"), ("one missing sentence", "base length")):
        row = deepcopy(base)
        if key == "duplicate ID":
            row["samples"][1] = deepcopy(row["samples"][0])
        else:
            row["samples"].pop()
        reject(label, key, lambda record: check_base(record, 0, corpus), row)

    single = variant["sources"]["1"]
    target = next(i for i in range(30) if single[i] != i)
    other_target = next(i for i in range(target+1, 30) if single[i] != i)
    survivor = next(i for i in range(30) if i == single[i] and i != single[target])
    for label, donor, error in (
        ("cross-intent", 30, "cross-intent source"),
        ("removed source", other_target, "source is a target"),
        ("two sources in single-source mode", survivor, "1 source count"),
    ):
        row = deepcopy(variant)
        row["sources"]["1"][target] = donor
        reject(label, error, lambda record: check_variant(record, base, 0), row)
    row = deepcopy(variant)
    row["seed"] += 1
    reject("wrong seed", "replacement seed", lambda record: check_variant(record, base, 0), row)


def describe(rows, base_sets, population):
    intent_counts = Counter()
    domain_positions = defaultdict(Counter)
    selections = Counter()
    for row in rows:
        b = row["sample_size"] // 10
        for pos, sample in enumerate(row["samples"][::b]):
            intent_counts[sample["intent"]] += 1
            domain_positions[sample["domain"]][pos+1] += 1
        selections.update(sample["id"] for sample in row["samples"])
    print("Intent selections, including zeros:", sorted(
        (intent, intent_counts[intent]) for intent in {row["intent"] for row in population}))
    print("Domain positions 1–10:", [(d, [c[i] for i in range(1, 11)])
          for d, c in sorted(domain_positions.items())])
    print("Sentence selection histogram (frequency -> sentence count):",
          sorted(Counter(selections[row["id"]] for row in population).items()))
    buckets = defaultdict(Counter)
    relative_ranks = Counter()
    within_intent = Counter()
    for i, row in enumerate(population):
        intent = row["intent"]
        within_intent[intent] += 1
        relative_ranks[within_intent[intent]] += selections[row["id"]]
        buckets[i*10 // len(population)][bool(selections[row["id"]])] += 1
    print("Distinct selected rows by cleaning-order decile (selected / total):",
          [(v[True], sum(v.values())) for _, v in sorted(buckets.items())])
    print("Selection totals by within-intent cleaning rank:", sorted(relative_ranks.items()))
    for sizes in ((300, 300), (300, 600), (600, 600)):
        overlap = [len(base_sets[a] & base_sets[b]) for a, b in combinations(range(200), 2)
                   if (rows[a]["sample_size"], rows[b]["sample_size"]) == sizes]
        print(f"Overlap {sizes}: pairs={len(overlap)}, min={min(overlap)}, "
              f"mean={mean(overlap):.3f}, max={max(overlap)}, zero={overlap.count(0)}")


def main():
    parser = argparse.ArgumentParser()
    for name in ("corpus", "bases", "variants", "run", "old"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print("""規格（protocol.md 第 39、43、52、110 行，proposal.md 第 165 行）
基底：「以 sampling.draw、(10,1,n/10)、種子 200000+t 依清洗順序母體抽取。」
「各領域內隨機選擇指定數量的意圖，再從各意圖進行等量、不重複的語句抽樣。」
「按 n=300、600 各自從 0 編號 100 個基底，合併序號 t=0…199。」
種子、清洗母體列序與清單間的編號已定義。基底 RNG、內部母體分組排序、呼叫順序及基底內輸出順序未由文字完整定義，因此無法單靠文字精確重建。
替換：「每個 default_rng(210000+3t+j) 按抽出順序對十類各呼叫一次 permutation(b)，b=n/10。沿用 E5 前 m 個位置移除，接續 m、3、1 個來源依序循環。」
「各類來源均勻、3、1，配對控制如 P2。」
P2：「集中與均勻版本必須共用乾淨基底、被替換位置，測試總數、獨特句集合、意圖分布、各意圖替換數逐一相同。」
E5：「取前 m 個目標，其後 m、3、1 個來源循環複製。」
第 114 行另定義「全域零起始來源索引陣列」。給定有序基底，替換的 RNG、種子、呼叫順序、位置母體排序與輸出位置皆已定義。來源索引重建不讀 permutations 欄。""", flush=True)
    print("NumPy:", np.__version__)
    require(sha256(args.corpus.read_bytes()).hexdigest() == DIGEST, "corpus SHA-256")
    population = read_lines(args.corpus)
    corpus = {row["id"]: row for row in population}
    require(len(population) == len(corpus) == 22491, "corpus size and IDs")
    normalized = [" ".join(row["text"].split()).lower() for row in population]
    require(len(set(normalized)) == len(population) and all(normalized), "unique normalized corpus")
    require(all(text == row["text"] == " ".join(row["raw_text"].split()).lower()
                for text, row in zip(normalized, population)), "stored normalization")
    labels = Counter((row["domain"], row["intent"]) for row in population)
    require(len(labels) == len({intent for _, intent in labels}) == 150, "unique intents")
    domains = Counter(domain for domain, _ in labels)
    require(len(domains) == 10 and set(domains.values()) == {15}, "domain structure")
    require(min(labels.values()) >= 60, "corpus intent quota")
    print(f"Corpus: {DIGEST}; 22491 unique IDs/texts; 10 domains × 15 intents; "
          f"sentences per intent {min(labels.values())}–{max(labels.values())}")

    rows, variants, old = map(read_lines, (args.bases, args.variants, args.old))
    require(len(rows) == 200 and len(variants) == 600, "manifest counts")
    base_sets = [check_base(row, t, corpus) for t, row in enumerate(rows)]
    require(len(set(base_sets)) == 200, "duplicate bases")
    old_clean = [row for row in old if row["experiment"] == "C" and int(row["level"]) == 0]
    require(len(old_clean) == 60 and all(not row["replacements"] for row in old_clean), "old clean C inventory")
    old_sets = {frozenset(sample["id"] for sample in row["samples"]) for row in old_clean}
    require(set(base_sets).isdisjoint(old_sets), "matches old clean C base")
    print(f"Bases: 200 (100 per size), {sum(map(len, base_sets))} rows; "
          f"19900 new/new and {200*len(old_clean)} new/old C comparisons; no equal sets")
    comparisons = 0
    for index, record in enumerate(variants):
        t, j = divmod(index, 3)
        check_variant(record, rows[t], j)
        n = rows[t]["sample_size"]
        expected = reconstruct(n, RATES[j], 210000+3*t+j)
        require(record["sources"] == expected, f"source replay t={t}, j={j}")
        comparisons += 3*n
    print(f"Variants: 600 groups, 1800 versions, {comparisons} exact source-index matches; "
          "100 expected uniform/3 equalities; all P2 controls and concentrations pass")

    run = json.loads(args.run.read_text())
    require(run["input_sha256"]["clean_corpus_jsonl"] == DIGEST, "run corpus digest")
    reservations = {
        "Pilot": range(1000, 1039), "old formal": range(2000, 2390),
        "extension": range(3000, 3390), "exploration": range(100000, 200000),
        "baseline": range(300000, 400000), "WOS": range(400000, 500000),
    }
    old_seeds = {row["seed"] for row in old}
    require(old_seeds == set(reservations["old formal"]) | set(reservations["extension"]), "old seeds")
    print(f"Old manifest: {len(old)} records, {len(old_seeds)} distinct seeds, "
          "2000–2389 and 3000–3389")
    for purpose, values, reserved, expected in (
        ("sampling", [row["seed"] for row in rows], range(200000, 210000), range(200000, 200200)),
        ("replacement", [row["seed"] for row in variants], range(210000, 280000), range(210000, 210600)),
        ("interval", list(range(run["seed"]["interval"][0], run["seed"]["interval"][1]+1)),
         range(280000, 300000), range(280000, 280003)),
    ):
        require(values == list(expected), f"{purpose} seed assignments")
        require(run["seed"][purpose] == [min(values), max(values)], f"{purpose} run metadata")
        require(len(values) == len(set(values)) and set(values) <= set(reserved), f"{purpose} allocation")
        reservations[purpose] = reserved
        print(f"Seeds {purpose}: {min(values)}–{max(values)}, {len(values)} unique; "
              f"reserved {reserved.start}–{reserved.stop-1}")
    require(all(a.stop <= b.start or b.stop <= a.start
                for a, b in combinations(reservations.values(), 2)), "seed reservations overlap")
    print("All seed reservations disjoint. Interval: range recorded in manifest, 280000/280001 by size "
          "and 280002 pooled per protocol; downstream use outside sampling audit.")
    injected_checks(rows[0], variants[0], corpus)
    describe(rows, base_sets, population)
    print("描述性檢查：所有意圖、領域位置組合、清洗順序十分位與類內列序均有觀測到抽樣。未見明顯結構性異常，未設定成敗門檻或進行顯著性檢定。")
    print("Stage 1 checks passed.")


if __name__ == "__main__":
    main()
