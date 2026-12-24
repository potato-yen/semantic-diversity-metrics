"""Vocabulary, tables and small statistics shared by the dashboard data builders."""

from statistics import NormalDist, fmean, median, stdev

from sources import DataError, boolean, integer, nullable, number, require, require_close

REPRESENTATIONS = ("tfidf", "minilm", "bge", "qwen", "qwen4b")
COURSE_METRICS = ("pairwise", "nearest_neighbor", "vendi")
METRICS = (*COURSE_METRICS, "q2", "qinf")
PERCENTS = (10, 30, 50)
DIRECTIONS = ("decrease", "tie", "increase")
# Leave-one-family-out sets. Both Qwen models leave together.
FAMILIES = {"none": (), "tfidf": ("tfidf",), "minilm": ("minilm",), "bge": ("bge",),
            "qwen": ("qwen", "qwen4b")}
ID_OFFSETS = {"train": 0, "val": 15000, "test": 18000}  # CLINC150 in-scope split starts.
ID_LIMITS = {"train": 15000, "val": 3000, "test": 4500}
NORMAL = NormalDist()

text = str


def text_or_null(value, where):
    return value or None


def as_text(value, where):
    require(value != "", f"Blank text in {where}")
    return value


INT, NUM, OPT, BOOL, TEXT, REASON = integer, number, nullable, boolean, as_text, text_or_null


def table(rows, spec, where):
    """Pack rows into columns plus arrays. spec maps an output name to (converter, column)."""
    convert = {name: (entry if isinstance(entry, tuple) else (entry, name))
               for name, entry in spec.items()}
    return {"columns": list(convert), "rows": [
        [function(row[column], f"{where}.{column}") for function, column in convert.values()]
        for row in rows]}


def scaled(factor):
    """Unit conversion or sign flip that keeps undefined values undefined."""
    def convert(value, where):
        value = nullable(value, where)
        return None if value is None else value * factor
    return convert


def encode_id(value):
    """Map train:00012 to one integer so long ID lists stay small. The site decodes it."""
    split, _, index = value.partition(":")
    require(split in ID_OFFSETS and len(index) == 5 and index.isdigit()
            and int(index) < ID_LIMITS[split], f"Unknown CLINC150 id {value!r}")
    return ID_OFFSETS[split] + int(index)


def encode_wos(value):
    require(value.startswith("wos-") and value[4:].isdigit(), f"Unknown WOS id {value!r}")
    return int(value[4:])


def blocks(samples, size, key):
    """Split an ordered sample list into equal consecutive classes and return their labels."""
    require(len(samples) % size == 0, "Samples do not divide into equal classes")
    labels = []
    for start in range(0, len(samples), size):
        group = {key(row) for row in samples[start:start + size]}
        require(len(group) == 1, f"Class block at {start} mixes labels {sorted(group)}")
        labels.append(group.pop())
    require(len(set(labels)) == len(labels), "A class appears in two blocks")
    return labels


def predicted_rate(d_w, s_plus, percent, n):
    """Published formula: Phi(-d_w sqrt(r / 2n) / s_plus)."""
    require(s_plus > 0, "s_plus must be positive")
    return NORMAL.cdf(-d_w * (percent / 100 / (2 * n)) ** 0.5 / s_plus)


def scaled_rate(rises, draws, start, target):
    return NORMAL.cdf(NORMAL.inv_cdf((rises + 0.5) / (draws + 1)) * (start / target) ** 0.5)


def error_pp(predicted, actual):
    return abs(predicted - actual) * 100


def cells(representation):
    return REPRESENTATIONS if representation == "all" else (representation,)


def check_error_row(row, predicted, actual, where):
    """Recompute mean, median and signed error of one summary row from the cells."""
    names = cells(row["representation"])
    pairs = [(p, a) for name in names for p, a in zip(flat(predicted[name]), flat(actual[name]),
                                                      strict=True)]
    errors = [error_pp(p, a) for p, a in pairs]
    require_close(fmean(errors), number(row["mean_error"], where), f"mean_error in {where}")
    require_close(median(errors), number(row["median_error"], where), f"median_error in {where}")
    # Signed means can cancel to float dust, which only an absolute tolerance can compare.
    require(abs(fmean((p - a) * 100 for p, a in pairs) - number(row["mean_signed"], where)) < 1e-9,
            f"mean_signed in {where} does not match")


def check_paired(mean, first, second, actual, excluded, where):
    """Recompute mean(|first - actual| - |second - actual|) without one model family."""
    require(excluded in FAMILIES, f"Unknown family {excluded!r} in {where}")
    kept = [name for name in REPRESENTATIONS if name not in FAMILIES[excluded]]
    values = [error_pp(p, a) - error_pp(q, a) for name in kept
              for p, q, a in zip(flat(first[name]), flat(second[name]), flat(actual[name]),
                                 strict=True)]
    require_close(fmean(values), mean, where)
    return len(kept) * len(PERCENTS)


def flat(grid):
    return [value for row in grid for value in row]


def grid(lookup, representations=REPRESENTATIONS, bases=100, percents=PERCENTS):
    """Return {representation: [base][percent]} from a lookup function."""
    return {name: [[lookup(name, t, percent) for percent in percents] for t in range(bases)]
            for name in representations}


__all__ = [name for name in dir() if not name.startswith("_")]
