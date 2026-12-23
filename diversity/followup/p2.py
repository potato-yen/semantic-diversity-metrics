"""Generate the fixed P2 ID list, pin the Colab notebook, and verify both on a CPU."""

import argparse
import ast
from datetime import datetime, timezone
from pathlib import Path
import re
import shlex
import sys
from time import perf_counter

from ..data import CHECKSUMS, REVISION, SOURCE, read_json, write_json
from ..vectors import software
from .encode import (CORPUS_SHA256, IDS_DIR, git, input_sha256, load_corpus, load_fixed_ids,
                     require_clean_checkout, select_ids, write_checksums)

NOTEBOOK = Path("docs/followup/p2.ipynb")
# Matches the notebook's assignment inside its JSON string.
COMMIT_LINE = re.compile(r'COMMIT = \\"([^"\\]*)\\"')


def generate(output):
    started = perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    commit = require_clean_checkout()
    if output.exists():
        raise FileExistsError(f"{output} already exists and will not be overwritten")
    rows = load_corpus()
    ids = select_ids(rows)
    listing = {
        "source": SOURCE, "source_revision": REVISION, "source_sha256": CHECKSUMS,
        "corpus_sha256": CORPUS_SHA256, "corpus_rows": len(rows),
        "rule": "sort by (whitespace words, characters, ID); take floor(i * (L - 1) / 99), i = 0..99",
        "ids": ids}
    record = {
        "stage": "P2 fixed ID list", "started_utc": started_utc, "git_commit": commit,
        "command": shlex.join(["python", "-m", "diversity.followup.p2", *sys.argv[1:]]),
        "seed": None, "seed_note": "The selection rule is deterministic and uses no random numbers",
        "software": software(), "input_sha256": input_sha256(),
        "elapsed_seconds": perf_counter() - started}
    output.mkdir(parents=True)
    write_json(output / "ids.json", listing)
    write_json(output / "run.json", record)
    write_checksums(output)
    print(f"Saved {len(ids)} IDs from {len(rows)} rows to {output}")


def pin(commit):
    commit = git("rev-parse", "--verify", f"{commit}^{{commit}}")
    # The Colab run needs both the code and the committed list at this commit.
    for path in ("ids.json", "run.json", "SHA256SUMS"):
        git("cat-file", "-e", f"{commit}:{(IDS_DIR / path).as_posix()}")
    git("cat-file", "-e", f"{commit}:diversity/followup/encode.py")
    text, count = COMMIT_LINE.subn(f'COMMIT = \\\\"{commit}\\\\"', NOTEBOOK.read_text(encoding="utf-8"))
    if count != 1:
        raise ValueError(f"Expected one COMMIT line in {NOTEBOOK}, found {count}")
    NOTEBOOK.write_text(text, encoding="utf-8")
    print(f"Pinned {NOTEBOOK} to {commit}")


def check_notebook():
    """Check the structure and Python syntax without executing any cell."""
    notebook = read_json(NOTEBOOK)
    if notebook["nbformat"] != 4 or not notebook["cells"]:
        raise ValueError(f"{NOTEBOOK} is not a version 4 notebook")
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for number, cell in enumerate(code, 1):
        ast.parse("".join(cell["source"]), filename=f"{NOTEBOOK} code cell {number}")
        if cell["outputs"] or cell["execution_count"] is not None:
            raise ValueError(f"Code cell {number} contains saved output")
    commits = COMMIT_LINE.findall(NOTEBOOK.read_text(encoding="utf-8"))
    if len(commits) != 1 or not re.fullmatch(r"[0-9a-f]{40}", commits[0]):
        raise ValueError(f"{NOTEBOOK} is not pinned; run python -m diversity.followup.p2 pin")
    return len(code), commits[0]


def verify():
    """Recompute the list in memory. Nothing under outputs/ is written."""
    fixed = load_fixed_ids()
    rows = load_corpus()
    if len(rows) != fixed["corpus_rows"] or select_ids(rows) != fixed["ids"]:
        raise ValueError("The committed ID list does not match the selection rule")
    print(f"ID list: {len(fixed['ids'])} IDs match the rule and checksums")
    cells, commit = check_notebook()
    print(f"Notebook: {cells} code cells parse, pinned to {commit}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ids = commands.add_parser("ids", help="write ids.json, run.json, and SHA256SUMS")
    ids.add_argument("--output", type=Path, default=IDS_DIR)
    pinned = commands.add_parser("pin", help="pin the notebook to the commit holding the list")
    pinned.add_argument("commit", nargs="?", default="HEAD")
    commands.add_parser("verify", help="check the committed list and notebook syntax on a CPU")
    arguments = parser.parse_args()
    if arguments.command == "ids":
        generate(arguments.output)
    elif arguments.command == "pin":
        pin(arguments.commit)
    else:
        verify()


if __name__ == "__main__":
    main()
