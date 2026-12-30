"""Build the dashboard JSON from committed research files, or check that it is current.

    python dashboard/scripts/generate_data.py            # verify everything, then replace the JSON
    python dashboard/scripts/generate_data.py --check    # verify and compare with the committed JSON

Only the standard library is used. No text, vector or model is read and outputs/ is never written.
Any mismatch stops the run before a file is replaced.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import anchors
import build_core
import build_explore
import build_step1
import build_step2
import build_step3
from sources import DataError, Sources, require

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "dashboard/public/data"
CORPUS = "dashboard/source/clinc150-corpus.json"
REPOSITORY = "https://github.com/potato-yen/semantic-diversity-metrics"
# Research commit the site describes. Update it together with the sources, never to HEAD.
REVISION = "75f2f77ca8d4cea7120c054141dd12a97aa3caec"

# Verification state of each scored package. A record is pinned by hash, so an updated record
# stops the build until a person has read it and changed the status here.
# The core experiments' record predates their rename and keeps its original file name.
RECORDS = "docs/followup/verification/"
VERIFICATION = {
    "core": ("verified", RECORDS + "course.md"),
    "step1": ("verified", RECORDS + "step1.md"),
    "step2": ("verified", RECORDS + "step2.md"),
    "exp1": ("verified", RECORDS + "step3.md"),
    "exp2": ("verified", RECORDS + "step3.md"),
    "exp3a": ("verified", RECORDS + "step3.md"),
    "exp3b": ("verified", RECORDS + "step3.md"),
}
RECORD_HASHES = {
    RECORDS + "course.md": "16567062e27f62dcac8bf256eafed970cba09a12225df15993a1ed9cd69928e1",
    RECORDS + "step1.md": "bcc64df967b705ece03785dc89404fc495797679d1ad5e1f6a3e4f27e8d598ee",
    RECORDS + "step2.md": "42f3d8ffa12d7eef14cd1b5bfb5951554416e65f6ac55d25a6ae7e0eef9b1184",
    RECORDS + "step3.md": "8834f2630831c8554f5e02403ea87a226a318795083d1583b11058fad2ef1395",
}
RUNS = {
    "core": "outputs/followup/core/run.json",
    "step1": "outputs/followup/step1/results/run.json",
    "step2Predictions": "outputs/followup/step2/predictions/run.json",
    "step2": "outputs/followup/step2/results/run.json",
    "exp1": "outputs/followup/step3/exp1/run.json",
    "exp2Predictions": "outputs/followup/step3/exp2-predictions/run.json",
    "exp2": "outputs/followup/step3/exp2-results/run.json",
    "exp3a": "outputs/followup/step3/exp3a/run.json",
    "exp3bPredictions": "outputs/followup/step3/exp3b-predictions/run.json",
    "exp3b": "outputs/followup/step3/exp3b-results/run.json",
}


def corpus_index(corpus):
    names = [(domain["name"], intent["name"]) for domain in corpus["domains"]
             for intent in domain["intents"]]
    require(names == sorted(set(names)), "Corpus intents must be unique and sorted")
    require([len(domain["intents"]) for domain in corpus["domains"]] == [15] * 10,
            "Expected 10 domains with 15 intents")
    total = sum(intent["count"] for domain in corpus["domains"] for intent in domain["intents"])
    require(total == corpus["rows_kept"], "Intent counts do not add up to the cleaned corpus")
    return {name: i for i, name in enumerate(names)}


def corpus_file(corpus):
    return {"schema": "corpus@1", "rows": corpus["rows_kept"], "rowsInScope": corpus["rows_in_scope"],
            "source": corpus["source"], "revision": corpus["revision"],
            "licence": corpus["licence"], "exampleRule": corpus["example_rule"],
            "domains": corpus["domains"]}


def provenance(sources):
    runs = {}
    for name, path in RUNS.items():
        run = sources.json(path)
        runs[name] = {"path": path, "commit": run["git_commit"], "startedUtc": run["started_utc"],
                      "stageCommits": run.get("stage_commits", {})}
    status = {}
    for name, (state, record) in VERIFICATION.items():
        sources.read(record)
        require(sources.hashes[record] == RECORD_HASHES[record],
                f"{record} changed. Read it, then update VERIFICATION and RECORD_HASHES")
        status[name] = {"scored": True, "independentCheck": state, "record": record}
    return runs, status


def check_revision(sources):
    """When git history is available, every source must equal its version at REVISION.

    Returns False when REVISION cannot be resolved, as in a shallow clone or a copy without Git.
    The source hashes and data checks still run; only this comparison is skipped.
    """
    def git(*arguments):
        return subprocess.run(["git", "-C", str(sources.root), *arguments], capture_output=True)
    paths = [path for path in sources.hashes if not path.startswith("dashboard/")]
    try:
        missing = git("cat-file", "-e", f"{REVISION}^{{commit}}").returncode != 0
    except OSError:
        missing = True
    if missing:
        print(f"Warning: commit {REVISION[:7]} is not available, for example in a shallow clone. "
              f"Skipped: comparing the {len(paths)} research sources with {REVISION[:7]}. "
              "Their SHA-256 hashes and the data checks still ran.", file=sys.stderr)
        return False
    result = git("diff", "--name-only", REVISION, "--", *paths)
    # An empty stdout from a failed diff is not evidence that nothing changed.
    require(result.returncode == 0,
            f"Could not compare the sources with {REVISION[:7]}: git diff exited with "
            f"{result.returncode}: {result.stderr.decode(errors='replace').strip()}")
    changed = result.stdout.decode().split()
    require(not changed, f"Sources differ from {REVISION[:7]}: {changed[:3]}")
    return True


def build(root=ROOT, report=None):
    """Return the encoded files. When given, report records whether REVISION was compared."""
    sources = Sources(root)
    corpus = sources.json(CORPUS)
    index = corpus_index(corpus)
    files = {"corpus/clinc150.json": corpus_file(corpus)}
    files |= build_core.build(sources, index)
    files |= build_step1.build(sources, index)
    step2_files, step2 = build_step2.build(sources)
    files |= step2_files
    files |= build_step3.build(sources, index, step2)
    explore, wos_rows = build_explore.build(sources)
    files |= explore
    runs, status = provenance(sources)
    anchors.check(files)
    checked = check_revision(sources)
    if report is not None:
        report["revision_checked"] = checked
    encoded = {path: encode(value) for path, value in sorted(files.items())}
    manifest = {
        "schema": "manifest@1", "schemaVersion": 1, "repository": REPOSITORY,
        "sourceRevision": REVISION, "status": status, "runs": runs,
        "datasets": {
            "clinc150": {"rows": corpus["rows_kept"], "domains": 10, "classes": 150},
            "wos": {"rows": wos_rows, "domains": 7, "classes": 134}},
        "units": {"rate": "probability 0-1", "Pp": "percentage points",
                  "percent": "replacement ratio in percent",
                  "delta": "contaminated minus clean, or concentrated minus uniform"},
        "sources": dict(sorted(sources.hashes.items())),
        "files": {path: {"bytes": len(content), "sha256": sha256(content).hexdigest()}
                  for path, content in encoded.items()}}
    encoded["manifest.json"] = json.dumps(manifest, indent=1, allow_nan=False).encode() + b"\n"
    return encoded


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8") + b"\n"


def compare(encoded, directory):
    current = {str(path.relative_to(directory)): path.read_bytes()
               for path in directory.rglob("*.json")} if directory.is_dir() else {}
    problems = [f"missing {path}" for path in encoded.keys() - current.keys()]
    problems += [f"unexpected {path}" for path in current.keys() - encoded.keys()]
    problems += [f"stale {path}" for path in encoded.keys() & current.keys()
                 if encoded[path] != current[path]]
    return sorted(problems)


def replace(encoded, directory):
    """Write everything beside the target first, then swap the directories."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".data-") as temporary:
        staged, previous = Path(temporary) / "new", Path(temporary) / "old"
        for path, content in encoded.items():
            target = staged / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        if directory.exists():
            directory.rename(previous)
        staged.rename(directory)
        shutil.rmtree(previous, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the committed JSON")
    arguments = parser.parse_args()
    report = {}
    try:
        encoded = build(report=report)
    except DataError as error:
        sys.exit(f"Data check failed: {error}")
    total = sum(map(len, encoded.values()))
    skipped = "" if report["revision_checked"] else f"; the comparison with {REVISION[:7]} was skipped"
    if arguments.check:
        problems = compare(encoded, PUBLIC)
        if problems:
            sys.exit("Committed dashboard data is not current:\n  " + "\n  ".join(problems))
        print(f"Checked {len(encoded)} files ({total / 1e6:.1f} MB), "
              f"identical to the committed data{skipped}")
    else:
        replace(encoded, PUBLIC)
        print(f"Wrote {len(encoded)} files ({total / 1e6:.1f} MB) "
              f"to {PUBLIC.relative_to(ROOT)}{skipped}")


if __name__ == "__main__":
    main()
