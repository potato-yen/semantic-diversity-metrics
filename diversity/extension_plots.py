"""Plots split by subset size, with scale-free summaries across sizes."""

from pathlib import Path

import numpy as np
import pandas as pd

from .plots import (
    EXPERIMENTS, METRICS, REPRESENTATIONS, condition_scores, paired_differences,
    paired_directions, plt, save,
)

METHODS = (*REPRESENTATIONS, ("bge", "BGE"), ("qwen", "Qwen3"))
SHORT_METRICS = ("Pairwise cosine", "Nearest neighbor", "Vendi Score")


def heatmap(ax, values, labels, rows, title):
    graphic = ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set_yticks(range(len(rows)), rows, fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold")
    for (y, x), value in np.ndenumerate(values):
        ax.text(x, y, "NaN" if np.isnan(value) else f"{value:.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.66 else "#222222", fontsize=9)
    return graphic


def rank_comparison(trends, sizes, methods, directory):
    fig, axes = plt.subplots(3, 1, figsize=(3 + 2 * len(methods), 8), layout="constrained")
    fig.suptitle("Spearman rank correlation of condition means", fontweight="bold")
    order = [(n, rep) for n in sizes for rep, _ in methods]
    labels = [f"{label}\nn={n}" for n in sizes for _, label in methods]
    for experiment, ax in zip(EXPERIMENTS, axes, strict=True):
        subset = trends[trends["experiment"] == experiment]
        frame = subset.pivot(index="metric", columns=["sample_size", "representation"], values="spearman_rho")
        values = frame.reindex(index=[metric for metric, _ in METRICS], columns=order).to_numpy()
        graphic = heatmap(ax, values, labels, SHORT_METRICS, f"{experiment} · {EXPERIMENTS[experiment][0]}")
    fig.colorbar(graphic, ax=axes, label="Spearman ρ", shrink=0.8)
    save(fig, directory, "spearman_comparison")


def cliff_comparison(deltas, experiment, sizes, methods, directory):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle(f"Experiment {experiment} · Cliff’s delta between adjacent conditions", fontweight="bold")
    fig.supxlabel(f"{EXPERIMENTS[experiment][1]} (lower → higher)")
    for (metric, _), row, metric_label in zip(METRICS, axes, SHORT_METRICS, strict=True):
        for ax, size in zip(row, sizes, strict=True):
            cell = deltas[(deltas["experiment"] == experiment) & (deltas["metric"] == metric)
                          & (deltas["sample_size"] == size)]
            frame = cell.pivot(index="representation", columns=["lower_level", "higher_level"],
                               values="cliffs_delta").reindex(index=[key for key, _ in methods])
            graphic = heatmap(ax, frame.to_numpy(), [f"{a} → {b}" for a, b in frame.columns],
                              [label for _, label in methods], f"{metric_label} · n={size}")
    fig.colorbar(graphic, ax=axes, label="Cliff’s δ", shrink=0.8)
    save(fig, directory, f"{experiment.lower()}_cliffs_delta")


def plot_extension(output: Path, qwen_label, *, additional_methods=()):
    methods = (*METHODS[:-1], ("qwen", qwen_label), *additional_methods)
    directory = output / "figures"
    directory.mkdir()
    scores = pd.read_csv(output / "scores.csv")
    pairs = pd.read_csv(output / "paired_differences.csv")
    directions = pd.read_csv(output / "paired_summary.csv")
    sizes = (300, 600)
    for n in sizes:
        subdir = directory / f"n{n}"
        subdir.mkdir()
        suffix = f" · n={n}"
        for experiment in EXPERIMENTS:
            condition_scores(scores[scores["sample_size"] == n], experiment, subdir, methods, suffix)
        paired_differences(pairs[pairs["sample_size"] == n], subdir, methods, suffix)
        paired_directions(directions[directions["sample_size"] == n], subdir, methods, suffix)
    rank_comparison(pd.read_csv(output / "spearman.csv"), sizes, methods, directory)
    deltas = pd.read_csv(output / "cliffs_delta.csv")
    for experiment in ("A", "B"):
        cliff_comparison(deltas, experiment, sizes, methods, directory)
