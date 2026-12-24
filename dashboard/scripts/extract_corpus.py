"""Extract the small CLINC150 metadata file the dashboard needs from the pinned raw release.

This is the only step that reads corpus text. It reuses the research cleaning rules in
diversity/data.py and writes dashboard/source/clinc150-corpus.json, which is committed so that
generate_data.py and CI never need the raw files.

    python dashboard/scripts/extract_corpus.py --raw data/raw
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from diversity import data as research  # noqa: E402

OUTPUT = ROOT / "dashboard/source/clinc150-corpus.json"
EXAMPLES_PER_INTENT = 3
LICENCE = {
    "name": "CC BY 3.0 Unported",
    "url": "https://creativecommons.org/licenses/by/3.0/",
    "file": f"https://github.com/clinc/oos-eval/blob/{research.REVISION}/LICENSE",
    "attribution": "Larson et al. (2019), An Evaluation Dataset for Intent Classification "
                   "and Out-of-Scope Prediction, EMNLP-IJCNLP 2019",
    "paper": "https://www.aclweb.org/anthology/D19-1131",
    "changes": "Sentences are shown unmodified. Three kept rows per intent are listed.",
}


def build(raw):
    research.RAW = raw
    for name, expected in research.CHECKSUMS.items():
        if research.sha256((raw / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"CLINC150 checksum mismatch for {name}")
    rows, _ = research.load_source()
    kept, _, summary = research.clean(rows)
    grouped = {}
    for row in kept:
        grouped.setdefault(row["domain"], {}).setdefault(row["intent"], []).append(row)
    domains = [{"name": domain, "intents": [
        {"name": intent, "count": len(items),
         "examples": [{"id": row["id"], "text": row["raw_text"]}
                      for row in items[:EXAMPLES_PER_INTENT]]}
        for intent, items in sorted(intents.items())]}
        for domain, intents in sorted(grouped.items())]
    return {
        "dataset": "CLINC150",
        "source": research.SOURCE,
        "revision": research.REVISION,
        "sha256": research.CHECKSUMS,
        "preprocessing": research.PREPROCESSING,
        "example_rule": f"first {EXAMPLES_PER_INTENT} kept rows per intent in train, val, test order",
        "licence": LICENCE,
        "rows_in_scope": len(rows),
        "rows_kept": summary["kept"],
        "domains": domains,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    text = json.dumps(build(parser.parse_args().raw), ensure_ascii=False, indent=1) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(ROOT)} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
