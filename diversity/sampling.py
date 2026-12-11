"""Construct and validate controlled subsets from the common population."""

from collections import Counter
from itertools import count
from random import Random

from .settings import (
    A, B, C_BASE, C_COPIES_PER_INTENT, FORMAL_REPEATS, FORMAL_SEED_START, MIN_PER_INTENT,
    PILOT_REPEATS, PILOT_SEED_START,
)


def sampling_pool(rows, minimum_per_intent=MIN_PER_INTENT):
    pool = {}
    for row in rows:
        pool.setdefault(row["domain"], {}).setdefault(row["intent"], []).append(row)
    if (len({row["id"] for row in rows}) != len(rows)
            or len({row["text"] for row in rows}) != len(rows)
            or any(not row["text"] for row in rows)):
        raise ValueError("Sampling population requires globally unique IDs and nonblank unique texts")
    if (len(pool) != 10 or any(len(intents) != 15 for intents in pool.values())
            or len({row["intent"] for row in rows}) != 150
            or any(len(samples) < minimum_per_intent for intents in pool.values()
                   for samples in intents.values())):
        raise ValueError(f"Expected 10 domains, each with 15 distinct intents of at least {minimum_per_intent} utterances")
    return pool


def draw(pool, condition, seed):
    domains, intents, per_intent = condition
    rng = Random(seed)
    rows = []
    for domain in rng.sample(sorted(pool), domains):
        for intent in rng.sample(sorted(pool[domain]), intents):
            rows.extend(rng.sample(pool[domain][intent], per_intent))
    return rows


def corrupt(base, copies_per_intent, seed):
    rng = Random(seed)
    result = base.copy()
    replacements = []
    positions = {}
    for index, row in enumerate(base):
        positions.setdefault(row["intent"], []).append(index)
    for indices in positions.values():
        targets = rng.sample(indices, copies_per_intent)
        retained = [index for index in indices if index not in targets]
        sources = rng.sample(retained, copies_per_intent)
        for target, source in zip(targets, sources, strict=True):
            result[target] = base[source]
            replacements.append({"position": target, "removed_id": base[target]["id"],
                                 "source_position": source, "source_id": base[source]["id"]})
    return result, replacements


def validate_subset(rows, condition, copies_per_intent=0):
    domains, intents, per_intent = condition
    expected_size = domains * intents * per_intent
    if len(rows) != expected_size:
        raise ValueError(f"Expected {expected_size} samples, got {len(rows)}")
    distribution = {}
    for row in rows:
        distribution.setdefault(row["domain"], {}).setdefault(row["intent"], []).append(row["text"])
    if len(distribution) != domains or any(len(group) != intents for group in distribution.values()):
        raise ValueError("Unexpected domain or intent coverage")
    for group in distribution.values():
        for texts in group.values():
            counts = Counter(texts)
            if (len(texts) != per_intent or len(counts) != per_intent - copies_per_intent
                    or max(counts.values()) > 2):
                raise ValueError("Unexpected intent size, duplicate ratio or source copy count")
    if len({row["text"] for row in rows}) != expected_size - domains * intents * copies_per_intent:
        raise ValueError("Unexpected overall number of unique utterances")


def validate_pair(base, result, replacements):
    if len(base) != len(result):
        raise ValueError("Polluted subset size differs from its baseline")
    targets = {entry["position"] for entry in replacements}
    sources = {entry["source_position"] for entry in replacements}
    if (len(targets) != len(replacements) or len(sources) != len(replacements)
            or targets & sources or any(not 0 <= index < len(base) for index in targets | sources)):
        raise ValueError("Invalid replacement positions or repeated sources")
    restored = base.copy()
    for entry in replacements:
        target, source = entry["position"], entry["source_position"]
        removed, copied = base[target], base[source]
        if (removed["id"] != entry["removed_id"] or copied["id"] != entry["source_id"]
                or (removed["domain"], removed["intent"]) != (copied["domain"], copied["intent"])):
            raise ValueError("Replacement provenance or intent differs from the baseline")
        restored[target] = copied
    if restored != result:
        raise ValueError("Replacement log does not reconstruct the polluted subset")


def scaled_conditions(multiplier):
    return tuple(tuple((d, i, n * multiplier) for d, i, n in conditions)
                 for conditions in (A, B, (C_BASE,)))


def controlled_subsets(rows, repeats, seed_start, *, multiplier=1):
    a, b, (c_base,) = scaled_conditions(multiplier)
    pool = sampling_pool(rows, MIN_PER_INTENT * multiplier)
    seeds = count(seed_start)
    for experiment, conditions in (("A", a), ("B", b)):
        for condition in conditions:
            level = condition[0] * condition[1] if experiment == "A" else condition[0]
            for repeat in range(1, repeats + 1):
                seed = next(seeds)
                subset = draw(pool, condition, seed)
                validate_subset(subset, condition)
                yield ({"subset_id": f"{experiment}-{level}-{repeat}", "experiment": experiment,
                        "level": level, "repeat": repeat, "seed": seed,
                        "condition": condition, "baseline_id": None, "replacements": []}, subset)
    for repeat in range(1, repeats + 1):
        base_seed = next(seeds)
        base = draw(pool, c_base, base_seed)
        baseline_id = f"C-0-{repeat}"
        for original in C_COPIES_PER_INTENT:
            copies = original * multiplier
            level = copies * 100 // c_base[2]
            seed = next(seeds) if copies else base_seed
            subset, replacements = corrupt(base, copies, seed) if copies else (base, [])
            validate_subset(subset, c_base, copies)
            validate_pair(base, subset, replacements)
            yield ({"subset_id": f"C-{level}-{repeat}", "experiment": "C",
                    "level": level, "repeat": repeat, "seed": seed, "baseline_seed": base_seed,
                    "condition": c_base, "baseline_id": baseline_id,
                    "replacements": replacements}, subset)


def pilot_subsets(rows):
    conditions = len(A) + len(B) + len(C_COPIES_PER_INTENT)
    if PILOT_SEED_START + conditions * PILOT_REPEATS > FORMAL_SEED_START:
        raise ValueError("Pilot seeds overlap the formal experiment range")
    return controlled_subsets(rows, PILOT_REPEATS, PILOT_SEED_START)


def formal_subsets(rows):
    return controlled_subsets(rows, FORMAL_REPEATS, FORMAL_SEED_START)
