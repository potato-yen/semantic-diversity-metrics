"""Fetch the pinned CLINC150 release, inspect it, and record cleaning decisions."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

DATA = Path("data")
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
REVISION = "828f8093932c8fe6ca7936c3d2e52903b1c523de"
SOURCE = f"https://raw.githubusercontent.com/clinc/oos-eval/{REVISION}/data"
CHECKSUMS = {
    "data_full.json": "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0",
    "domains.json": "b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a",
}
SPLITS = {"train": 100, "val": 20, "test": 30}
PREPROCESSING = {
    "normalization": "Python str.split(), join with one space, then str.lower()",
    "same_intent": "keep the first source row in train, val, test order",
    "cross_intent": "exclude every row sharing that normalized text",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def normalize(text):
    return " ".join(text.split()).lower() if text is not None else ""


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, expected in CHECKSUMS.items():
        path = RAW / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                content = response.read()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"CLINC150 checksum mismatch for {path}")
        if not path.exists():
            temporary = path.with_suffix(".download")
            temporary.write_bytes(content)
            temporary.chmod(0o444)
            temporary.replace(path)


def load_source():
    dataset = read_json(RAW / "data_full.json")
    domains = read_json(RAW / "domains.json")
    intent_domain = {intent: domain for domain, intents in domains.items() for intent in intents}
    if (len(domains) != 10 or any(len(intents) != 15 for intents in domains.values())
            or len(intent_domain) != 150):
        raise ValueError("Expected 10 domains with 15 distinct intents each")

    rows = []
    for split, expected in SPLITS.items():
        counts = Counter(intent for _, intent in dataset[split])
        if counts != dict.fromkeys(intent_domain, expected):
            raise ValueError(f"Unexpected intent counts in {split}")
        for index, (original, intent) in enumerate(dataset[split]):
            rows.append({"id": f"{split}:{index:05}", "split": split, "index": index,
                         "raw_text": original, "text": normalize(original),
                         "intent": intent, "domain": intent_domain[intent]})
    excluded_splits = {split: len(values) for split, values in dataset.items() if split not in SPLITS}
    return rows, excluded_splits


def inspect(rows):
    lengths = [len(row["text"].split()) for row in rows]
    return {
        "rows": len(rows),
        "by_split": dict(Counter(row["split"] for row in rows)),
        "by_domain": dict(Counter(row["domain"] for row in rows)),
        "by_intent": dict(Counter(row["intent"] for row in rows)),
        "missing_text": sum(row["raw_text"] is None for row in rows),
        "blank_text": sum(row["raw_text"] is not None and not row["text"] for row in rows),
        "whitespace_token_count": {"min": min(lengths), "median": median(lengths),
                                   "max": max(lengths)},
    }


def clean(rows):
    groups = {}
    for row in rows:
        if row["text"]:
            groups.setdefault(row["text"], []).append(row)
    conflicts = {value for value, group in groups.items()
                 if len({row["intent"] for row in group}) > 1}

    kept, audit = [], []
    for row in rows:
        value = row["text"]
        kept_id = None
        if not value:
            decision = "missing_text" if row["raw_text"] is None else "blank_text"
        elif value in conflicts:
            decision = "cross_intent_duplicate"
        else:
            kept_id = groups[value][0]["id"]
            decision = "kept" if kept_id == row["id"] else "same_intent_duplicate"
        if decision == "kept":
            kept.append(row)
        audit.append({**row, "decision": decision, "kept_id": kept_id})
    return kept, audit, {
        "kept": len(kept),
        "decisions": dict(Counter(row["decision"] for row in audit)),
        "cross_intent_duplicate_groups": len(conflicts),
        "same_intent_duplicate_groups": sum(len(group) > 1 and value not in conflicts
                                            for value, group in groups.items()),
        "by_intent": dict(Counter(row["intent"] for row in kept)),
        "by_domain": dict(Counter(row["domain"] for row in kept)),
    }


def main():
    started = perf_counter()
    fetch()
    fetch_seconds = perf_counter() - started
    rows, excluded_splits = load_source()
    eda = inspect(rows)
    kept, audit, cleaning = clean(rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROCESSED / "clean.jsonl", kept)
    write_jsonl(PROCESSED / "cleaning_audit.jsonl", audit)
    write_json(PROCESSED / "eda.json", {
        "dataset": {"source": SOURCE, "revision": REVISION, "sha256": CHECKSUMS},
        "preprocessing": PREPROCESSING,
        "in_scope": eda, "excluded_splits": excluded_splits, "cleaning": cleaning,
        "seconds": {"fetch_and_verify": fetch_seconds,
                    "eda_and_cleaning": perf_counter() - started - fetch_seconds},
    })
    print(f"CLINC150: {len(rows)} in-scope rows, {len(kept)} after cleaning")


if __name__ == "__main__":
    main()
