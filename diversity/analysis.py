"""Descriptive summaries and direction statistics for controlled experiments."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .settings import PAIR_ATOL, PAIR_RTOL


def spearman_trend(levels, means):
    if len(levels) != len(means) or len(levels) < 2:
        raise ValueError("Need at least two matching conditions for Spearman")
    if not np.isfinite(levels).all() or not np.isfinite(means).all():
        raise ValueError("Spearman inputs must be finite")
    if len(set(levels)) == 1:
        return np.nan, "constant_condition_levels"
    if len(set(means)) == 1:
        return np.nan, "constant_mean_scores"
    return float(spearmanr(levels, means).statistic), ""


def cliffs_delta(lower, higher):
    a, b = np.asarray(lower), np.asarray(higher)
    if not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Cliff's delta requires two nonempty, finite score groups")
    return (np.count_nonzero(b[:, None] > a) - np.count_nonzero(b[:, None] < a)) / (a.size * b.size)


def paired_change(clean, polluted):
    if not np.isfinite([clean, polluted]).all():
        raise ValueError("Paired scores must be finite")
    delta = clean - polluted
    if abs(delta) <= PAIR_ATOL + PAIR_RTOL * abs(clean):
        return delta, "tied"
    return delta, "decreased" if delta > 0 else "increased"


def direction_proportions(directions):
    if not len(directions) or not set(directions) <= {"decreased", "tied", "increased"}:
        raise ValueError("Expected a nonempty set of valid pair directions")
    return {direction: float(np.mean(np.asarray(directions) == direction))
            for direction in ("decreased", "tied", "increased")}


def summarize(scores, output):
    frame = pd.DataFrame(scores)
    size = ["sample_size"] if "sample_size" in frame else []
    method = size + ["experiment", "representation", "metric"]
    pair_method = size + ["representation", "metric"]
    if not np.isfinite(frame["score"]).all():
        raise ValueError("Cannot summarize nonfinite scores")
    summary = frame.groupby(method + ["level"])["score"].agg(["count", "mean", "std"]).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    trends, deltas = [], []
    for key, group in summary.groupby(method):
        rho, reason = spearman_trend(group["level"], group["mean"])
        trends.append({**dict(zip(method, key)), "spearman_rho": rho, "reason": reason})
    for key, group in frame[frame["experiment"].isin(["A", "B"])].groupby(method):
        levels = list(group.groupby("level", sort=True))
        for (lower, a), (higher, b) in zip(levels, levels[1:]):
            deltas.append({**dict(zip(method, key)), "lower_level": lower, "higher_level": higher,
                           "cliffs_delta": cliffs_delta(a["score"], b["score"])})
    pd.DataFrame(trends).to_csv(output / "spearman.csv", index=False, na_rep="NaN")
    pd.DataFrame(deltas).to_csv(output / "cliffs_delta.csv", index=False)

    results = frame[frame["experiment"] == "C"]
    baseline = results[results["level"] == 0][["subset_id", *pair_method, "score"]]
    comparisons = results[results["level"] != 0].merge(
        baseline.rename(columns={"subset_id": "baseline_id", "score": "baseline_score"}),
        on=["baseline_id", *pair_method], how="left", validate="many_to_one",
    )
    changes = [paired_change(base, score)
               for base, score in zip(comparisons["baseline_score"], comparisons["score"], strict=True)]
    comparisons["delta"], comparisons["direction"] = zip(*changes)
    comparisons.to_csv(output / "paired_differences.csv", index=False)
    paired_summary = []
    for key, group in comparisons.groupby(pair_method + ["level"]):
        paired_summary.append({
            **dict(zip(pair_method + ["level"], key)),
            "count": len(group), "mean_delta": group["delta"].mean(), "std_delta": group["delta"].std(),
            **direction_proportions(group["direction"]),
        })
    pd.DataFrame(paired_summary).to_csv(output / "paired_summary.csv", index=False)
