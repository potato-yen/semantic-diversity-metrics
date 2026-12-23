"""E8: count the eligible WOS-46985 abstracts and the subdomains that can fill their quota."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import Request, urlopen
from zipfile import ZipFile

from ..data import normalize, read_json, write_json
from ..extension import read_csv
from ..extension_models import peak_rss
from ..vectors import digest
from . import course
from .encode import MODELS, write_checksums

DATA = Path("data/followup/wos")
OUTPUT = Path("outputs/followup/E8")
ARCHIVE = DATA / "WebOfScience.zip"
TOKENIZER = DATA / "tokenizer.json"
MINILM = MODELS["minilm"]
# Mendeley Data version 6 wraps WebOfScience.zip in an outer archive.
ARCHIVE_URL = "https://data.mendeley.com/public-api/zip/9rw3vkcfy4/download/6"
TOKENIZER_URL = (f"https://huggingface.co/{MINILM['model']}/resolve/{MINILM['revision']}"
                 "/tokenizer.json")
CHECKSUMS = {
    ARCHIVE: "b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a",
    TOKENIZER: "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}
SOURCE = {"doi": "10.17632/9rw3vkcfy4.6", "paper_doi": "10.1109/ICMLA.2017.0-134",
          "licence": "CC BY 4.0 in the licence field, MIT-style terms in the description",
          "archive_url": ARCHIVE_URL, "tokenizer_url": TOKENIZER_URL}
MEMBERS = {name: f"WOS46985/{name}.txt" for name in ("X", "Y", "YL1", "YL2")}
ROWS, DOMAINS, SUBDOMAINS = 46_985, 7, 134
MAX_TOKENS = MINILM["max_length"]  # Includes the special tokens.
VALIDATION, CALIBRATION = 60, 10
QUOTA = VALIDATION + CALIBRATION
SUBDOMAINS_PER_DRAW = 2
TOKENIZER_BATCH = 1000
# Exploratory counts from the Hugging Face copy, compared with but never enforced on E8.
HISTORICAL = {"eligible": 20_917, "conflicting_rows": 170, "qualifying_subdomains": 95,
              "min_qualifying_per_domain": 9}
COLUMNS = ("row", "y", "yl1", "yl2", "tokens", "first_row")
REASONS = ("duplicate", "conflicting", "too_long")
TABLE_KEYS = {"exclusions": ("step",), "subdomains": ("y",), "domains": ("yl1",)}
FILES = {"rows.csv", "run.json", *(f"{name}.csv" for name in TABLE_KEYS)}


def label_modes(y, labels):
    """Return the most frequent label of each class, taking the smallest one on ties."""
    counts = defaultdict(Counter)
    for key, label in zip(y, labels, strict=True):
        counts[key][label] += 1
    return {key: min(group, key=lambda label: (-group[label], label))
            for key, group in counts.items()}


def eligible(texts, y, l1, l2, lengths):
    """Return the zero-based rows that pass the duplicate, label, and length rules.

    Only the first row of each normalized text can be kept. When that row fails the label
    or length rule, its later copies stay excluded. Modes are taken over all rows.
    """
    if len({len(values) for values in (texts, y, l1, l2, lengths)}) != 1:
        raise ValueError("Texts, labels, and lengths must have the same number of rows")
    modes1, modes2 = label_modes(y, l1), label_modes(y, l2)
    seen, kept = set(), []
    for i, text in enumerate(texts):
        text = normalize(text)
        if text in seen:
            continue
        seen.add(text)
        if l1[i] == modes1[y[i]] and l2[i] == modes2[y[i]] and lengths[i] <= MAX_TOKENS:
            kept.append(i)
    return kept


def download(url):
    print(f"Downloading {url}", flush=True)
    # Mendeley answers 403 to the default Python user agent.
    request = Request(url, headers={"User-Agent": "python-client/1.0"})
    with urlopen(request, timeout=300) as response:
        return response.read()


def official_archive():
    """Take WebOfScience.zip out of the outer Mendeley archive."""
    with ZipFile(BytesIO(download(ARCHIVE_URL))) as outer:
        names = [name for name in outer.namelist() if name.split("/")[-1] == ARCHIVE.name]
        if len(names) != 1:
            raise ValueError(f"Expected one {ARCHIVE.name} in the Mendeley archive, got {names}")
        return outer.read(names[0])


def fetch():
    """Download whichever inputs are missing and check both against their pinned hashes."""
    DATA.mkdir(parents=True, exist_ok=True)
    for path, expected in CHECKSUMS.items():
        if not path.exists():
            content = official_archive() if path == ARCHIVE else download(TOKENIZER_URL)
            if sha256(content).hexdigest() != expected:
                raise ValueError(f"The downloaded {path.name} does not match its pinned checksum")
            temporary = path.with_suffix(".download")
            temporary.write_bytes(content)
            temporary.chmod(0o444)
            temporary.replace(path)
        elif digest(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}")


def load_source():
    """Return normalized texts, the three label lists, and the hash of each source file."""
    with ZipFile(ARCHIVE) as archive:
        content = {name: archive.read(member) for name, member in MEMBERS.items()}
    lines = {name: value.decode("utf-8").removesuffix("\r\n").split("\r\n")
             for name, value in content.items()}
    for name, values in lines.items():
        if len(values) != ROWS:
            raise ValueError(f"{MEMBERS[name]} has {len(values)} rows, expected {ROWS}")
    texts = [normalize(text) for text in lines["X"]]
    if not all(texts):
        raise ValueError(f"{MEMBERS['X']} has {texts.count('')} blank texts")
    labels = [[int(value) for value in lines[name]] for name in ("Y", "YL1", "YL2")]
    return texts, labels, {MEMBERS[name]: sha256(value).hexdigest()
                           for name, value in content.items()}


def token_lengths(texts):
    """Count MiniLM tokens, including special tokens, without truncation or padding."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return [len(encoding.ids) for start in range(0, len(texts), TOKENIZER_BATCH)
            for encoding in tokenizer.encode_batch(texts[start:start + TOKENIZER_BATCH])]


def build_rows(texts, labels, lengths):
    """Replace every text with the first row holding the same normalized text."""
    first = {}
    return [dict(zip(COLUMNS, (i, y, l1, l2, tokens, first.setdefault(text, i))))
            for i, (text, y, l1, l2, tokens)
            in enumerate(zip(texts, *labels, lengths, strict=True))]


def check_rows(rows):
    """Convert the text-free rows to integers and check their structure."""
    rows = [{key: int(value) for key, value in row.items()} for row in rows]
    if len(rows) != ROWS or any(tuple(row) != COLUMNS for row in rows):
        raise ValueError(f"Expected {ROWS} rows with columns {', '.join(COLUMNS)}")
    for i, row in enumerate(rows):
        if row["row"] != i or not 0 <= row["first_row"] <= i or row["tokens"] < 1:
            raise ValueError(f"Invalid row: {row}")
        first = rows[row["first_row"]]
        if first["first_row"] != first["row"] or first["tokens"] != row["tokens"]:
            raise ValueError(f"Row {i} does not match its first occurrence")
    found = len({row["yl1"] for row in rows}), len({row["y"] for row in rows})
    if found != (DOMAINS, SUBDOMAINS):
        raise ValueError(f"Expected {DOMAINS} domains and {SUBDOMAINS} subdomains, got {found}")
    return rows


def build_tables(rows):
    columns = {key: [row[key] for row in rows] for key in COLUMNS}
    y = columns["y"]
    # first_row identifies each distinct text, so its string stands in for the text itself.
    kept = eligible([str(value) for value in columns["first_row"]],
                    y, columns["yl1"], columns["yl2"], columns["tokens"])
    modes1, modes2 = label_modes(y, columns["yl1"]), label_modes(y, columns["yl2"])
    flags = {"duplicate": [row["first_row"] != row["row"] for row in rows],
             "conflicting": [(row["yl1"], row["yl2"]) != (modes1[row["y"]], modes2[row["y"]])
                             for row in rows],
             "too_long": [row["tokens"] > MAX_TOKENS for row in rows]}

    # "matching" counts every row with the problem, "removed" only those left by earlier steps.
    exclusions, remaining = [], list(range(len(rows)))
    for step in REASONS:
        passed = [i for i in remaining if not flags[step][i]]
        exclusions.append({"step": step, "matching": sum(flags[step]),
                           "removed": len(remaining) - len(passed), "remaining": len(passed)})
        remaining = passed
    if remaining != kept:
        raise ValueError("The stepwise exclusions disagree with eligible()")

    totals, counts = Counter(y), Counter(y[i] for i in kept)
    problems = {step: Counter(key for key, flag in zip(y, flags[step]) if flag) for step in REASONS}
    subdomains = [{"y": key, "yl1": modes1[key], "yl2": modes2[key], "rows": totals[key],
                   **{step: problems[step][key] for step in REASONS},
                   "eligible": counts[key], "qualifies": counts[key] >= QUOTA}
                  for key in sorted(totals)]
    domains = []
    for domain in sorted(set(modes1.values())):
        group = [row for row in subdomains if row["yl1"] == domain]
        qualifying = [row["eligible"] for row in group if row["qualifies"]]
        domains.append({"yl1": domain, "subdomains": len(group),
                        "eligible": sum(row["eligible"] for row in group),
                        "qualifying_subdomains": len(qualifying),
                        "eligible_in_qualifying": sum(qualifying),
                        "enough_subdomains": len(qualifying) >= SUBDOMAINS_PER_DRAW})
    return {"exclusions": exclusions, "subdomains": subdomains, "domains": domains}


def summarize(tables):
    """Collect the headline counts and compare them with the exploratory ones."""
    counts = {
        "eligible": tables["exclusions"][-1]["remaining"],
        "conflicting_rows": sum(row["conflicting"] for row in tables["subdomains"]),
        "qualifying_subdomains": sum(row["qualifies"] for row in tables["subdomains"]),
        "min_qualifying_per_domain": min(row["qualifying_subdomains"] for row in tables["domains"])}
    return {"rows": ROWS, **counts,
            "domains_with_enough_subdomains": sum(row["enough_subdomains"]
                                                  for row in tables["domains"]),
            "historical": HISTORICAL, "matches_historical": counts == HISTORICAL}


def settings():
    return {"normalization": "Python str.split(), join with one space, then str.lower()",
            "duplicates": "keep the first row of each normalized text over the whole corpus",
            "labels": "YL1 and YL2 must each equal the mode for their Y over all rows, "
                      "smallest label on ties",
            "tokenizer": {"model": MINILM["model"], "revision": MINILM["revision"]},
            "max_tokens_with_special": MAX_TOKENS, "validation": VALIDATION,
            "calibration": CALIBRATION, "quota": QUOTA,
            "subdomains_per_domain": SUBDOMAINS_PER_DRAW}


def report(tables, summary):
    print(f"Rows: {summary['rows']}")
    for row in tables["exclusions"]:
        print(f"  {row['step']:<11} {row['matching']:>6} matching, {row['removed']:>6} removed, "
              f"{row['remaining']:>6} remaining")
    print(f"Subdomains with at least {QUOTA} eligible texts: {summary['qualifying_subdomains']}")
    for row in tables["domains"]:
        print(f"  domain {row['yl1']}: {row['qualifying_subdomains']} of {row['subdomains']} "
              f"subdomains, {row['eligible']} eligible texts")
    print("Counts match the exploratory ones" if summary["matches_historical"]
          else f"WARNING: counts differ from the exploratory ones {HISTORICAL}")
    if summary["domains_with_enough_subdomains"] < DOMAINS:
        print(f"WARNING: some domains have fewer than {SUBDOMAINS_PER_DRAW} qualifying subdomains")


def run():
    record = course.start_run("wos")
    record["seed_note"] = "No random numbers are used. Rows are only filtered and counted."
    record["environment"]["packages"]["tokenizers"] = version("tokenizers")
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists and will not be overwritten")
    started = perf_counter()
    fetch()
    seconds = {"fetch": perf_counter() - started}
    before = perf_counter()
    texts, labels, members = load_source()
    seconds["load"] = perf_counter() - before
    before = perf_counter()
    lengths = token_lengths(texts)
    seconds["tokenize"] = perf_counter() - before
    direct = eligible(texts, *labels, lengths)
    rows = build_rows(texts, labels, lengths)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".E8-", dir=OUTPUT.parent) as directory:
        staging = Path(directory)
        course.write_csv(staging / "rows.csv", rows)
        tables = build_tables(check_rows(read_csv(staging / "rows.csv")))
        summary = summarize(tables)
        if len(direct) != summary["eligible"]:
            raise ValueError("The text-free rows give a different result from the source texts")
        for name, table in tables.items():
            course.write_csv(staging / f"{name}.csv", table)
        seconds["total"] = perf_counter() - started
        write_json(staging / "run.json", {
            "stage": "E8 WOS-46985 eligibility and subdomain quota", **record,
            "source": SOURCE,
            "input_sha256": {**{path.as_posix(): value for path, value in CHECKSUMS.items()},
                             "uv.lock": digest(Path("uv.lock"))},
            "member_sha256": members, "settings": settings(), "summary": summary,
            "seconds": seconds, "peak_rss_bytes": peak_rss()})
        write_checksums(staging)
        staging.rename(OUTPUT)
    report(tables, summary)
    print(f"Saved {len(rows)} text-free rows and {len(tables)} tables to {OUTPUT}")


def verify():
    """Rebuild every table from the text-free rows. No source text is read or downloaded."""
    course.check_directory(OUTPUT, FILES)
    record = read_json(OUTPUT / "run.json")
    for path, expected in CHECKSUMS.items():
        if record["input_sha256"].get(path.as_posix()) != expected:
            raise ValueError(f"E8 was built from a different {path.name}")
    if record["settings"] != settings():
        raise ValueError("E8 was built with different settings")
    rows = check_rows(read_csv(OUTPUT / "rows.csv"))
    tables = build_tables(rows)
    for name, table in tables.items():
        course.check_table(name, table, read_csv(OUTPUT / f"{name}.csv"), TABLE_KEYS[name])
    summary = summarize(tables)
    if record["summary"] != summary:
        raise ValueError("The summary in run.json differs from the rebuilt tables")
    report(tables, summary)
    print(f"Verified {len(rows)} text-free rows and {len(tables)} tables")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="rebuild the tables from the text-free rows without the source texts")
    if parser.parse_args().verify:
        verify()
    else:
        run()


if __name__ == "__main__":
    main()
