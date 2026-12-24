"""Read committed research files strictly: checksums, headers, keys, and finite numbers."""

import csv
from hashlib import sha256
import json
import math
from pathlib import Path

PAIR_ATOL, PAIR_RTOL = 1e-10, 1e-8  # diversity/settings.py


class DataError(ValueError):
    """A committed source does not satisfy the published contract."""


def close(first, second):
    return abs(first - second) <= PAIR_ATOL + PAIR_RTOL * abs(second)


def require(condition, message):
    if not condition:
        raise DataError(message)


def require_close(first, second, message):
    require(math.isfinite(first) and math.isfinite(second) and close(first, second),
            f"{message}: {first!r} does not match {second!r}")


def direction(reference, compared):
    """Direction of compared minus reference, with the tolerance set by the reference."""
    delta, tolerance = compared - reference, PAIR_ATOL + PAIR_RTOL * abs(reference)
    return "increase" if delta > tolerance else "decrease" if delta < -tolerance else "tie"


def number(text, where):
    try:
        value = float(text)
    except (TypeError, ValueError):
        raise DataError(f"Not a number in {where}: {text!r}") from None
    require(math.isfinite(value), f"Nonfinite number in {where}: {text!r}")
    return value


def nullable(text, where):
    """Undefined statistics are stored as nan or blank and become JSON null."""
    return None if text in ("", "nan") else number(text, where)


def integer(text, where):
    value = number(text, where)
    require(value == int(value), f"Not an integer in {where}: {text!r}")
    return int(value)


def boolean(text, where):
    require(text in ("True", "False"), f"Not a boolean in {where}: {text!r}")
    return text == "True"


def probability(value, where):
    require(0 <= value <= 1, f"Probability out of range in {where}: {value!r}")
    return value


def keyed(rows, keys, where, expected=None):
    """Index rows by key. Duplicate, missing and unexpected keys are errors."""
    table = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        require(key not in table, f"Duplicate key in {where}: {key}")
        table[key] = row
    if expected is not None:
        expected = set(expected)
        missing, extra = expected - set(table), set(table) - expected
        require(not missing, f"{len(missing)} missing keys in {where}, e.g. {min(missing, default='')}")
        require(not extra, f"{len(extra)} unexpected keys in {where}, e.g. {min(extra, default='')}")
    return table


class Sources:
    """Loads files under the repository root and remembers the hash of everything it read."""

    def __init__(self, root):
        self.root, self.hashes, self._sums = Path(root), {}, {}

    def read(self, path):
        file = self.root / path
        require(file.is_file(), f"Missing source file {path}")
        content = file.read_bytes()
        actual = sha256(content).hexdigest()
        listed = self._listed(Path(path).parent).get(Path(path).name)
        if path.startswith("outputs/"):
            require(listed is not None, f"{path} is not listed in its SHA256SUMS")
        require(listed in (None, actual), f"Checksum mismatch for {path}")
        self.hashes[path] = actual
        return content

    def _listed(self, directory):
        if directory not in self._sums:
            file = self.root / directory / "SHA256SUMS"
            lines = file.read_text().splitlines() if file.is_file() else []
            self._sums[directory] = {name.lstrip("*"): value for value, name in
                                     (line.split(maxsplit=1) for line in lines)}
        return self._sums[directory]

    def csv(self, path, columns):
        rows = csv.DictReader(self.read(path).decode("utf-8").splitlines())
        require(tuple(rows.fieldnames or ()) == tuple(columns),
                f"Unexpected columns in {path}: {rows.fieldnames}")
        rows = list(rows)
        require(all(None not in row and None not in row.values() for row in rows),
                f"Ragged row in {path}")
        return rows

    def json(self, path):
        return json.loads(self.read(path))

    def jsonl(self, path):
        return [json.loads(line) for line in self.read(path).decode("utf-8").splitlines()]
