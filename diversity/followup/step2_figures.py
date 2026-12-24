"""Render the Step 2 descriptive figures from two committed CSVs, without vectors."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from ..extension_plots import plt, save
from ..vectors import digest, software
from .encode import git, require_clean_checkout, write_checksums
from .step2 import require_committed
from .step2_score import RESULTS, RESULTS_FILES

OUTPUT = RESULTS.with_name("figures")
TABLES = ("p2", "direction")
DATASETS = {"wos": ("WOS", "#257de0"), "clinc150": ("CLINC150", "#f47230")}
METHODS = {"tfidf": ("TF-IDF", "o"), "minilm": ("MiniLM", "s"), "bge": ("BGE", "^"),
           "qwen": ("Qwen3 0.6B", "D"), "qwen4b": ("Qwen3 4B", "v")}
SCORES = {"nearest_neighbor": "Nearest neighbor", "pairwise": "Pairwise cosine",
          "qinf": "Vendi q=∞", "q2": "Vendi q=2", "vendi": "Vendi q=1"}
OFFSETS = {"wos": -0.19, "clinc150": 0.19}


def style(ax, grid):
    ax.grid(axis=grid, color="#e3e3e3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_concentration(p2, directory):
    raw = p2[p2["kind"] == "raw"]
    fig, (shares, gaps) = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained")
    fig.suptitle("Concentrated minus uniform copies, raw vectors, n=600", fontsize=14, fontweight="bold")
    for dataset, (label, color) in DATASETS.items():
        subset = raw[raw["dataset"] == dataset]
        for i, metric in enumerate(SCORES):
            cells = subset[subset["metric"] == metric]
            share, y = cells["higher"].sum() / cells["count"].sum(), i + OFFSETS[dataset]
            fixed = metric == "nearest_neighbor"
            shares.barh(y, share, 0.34, color="#eeeeee" if fixed else color,
                        edgecolor="#8a8a8a" if fixed else color, hatch="///" if fixed else None)
            if not fixed:
                shares.text(share + 0.012, y, f"{share:.1%}", va="center", fontsize=9)
        gap = subset[(subset["metric"] == "nearest_neighbor") & (subset["variant"] == "1")
                     & (subset["percent"] == 50)].set_index("representation")
        for i, name in enumerate(METHODS):
            row, y = gap.loc[name], i + OFFSETS[dataset] * 0.6
            gaps.hlines(y, 0, row["mean_difference"], color=color, linewidth=1.5, alpha=0.5)
            gaps.plot(row["mean_difference"], y, "o", color=color, markersize=8,
                      label=label if i == 0 else None)
            gaps.text(row["mean_difference"] + 0.008, y, f"{row['mean_difference']:.3f}",
                      va="center", fontsize=9)
    shares.text(0.5, 0, "Never lower by design; strictly higher here\nbecause the vectors differ. Not evidence.",
                ha="center", va="center", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "#8a8a8a", "boxstyle": "round,pad=0.3"})
    shares.set_title("Share of pairs where concentrated copies score higher", fontsize=11)
    shares.set_xlabel("3,000 pairs per bar (5 representations × 3 rates × 2 versions × 100 bases)", fontsize=9)
    shares.set_yticks(range(len(SCORES)), SCORES.values())
    shares.xaxis.set_major_formatter(PercentFormatter(1))
    shares.set_xlim(0, 1.0)
    gaps.set_title("Nearest neighbor gap (never negative by design)", fontsize=11)
    gaps.set_xlabel("Mean cosine distance gap · 1 source per class, 50% duplicates", fontsize=9)
    gaps.set_yticks(range(len(METHODS)), [label for label, _ in METHODS.values()])
    gaps.set_xlim(0, 0.44)
    gaps.legend(frameon=False, loc="lower right")
    for ax in (shares, gaps):
        ax.invert_yaxis()
        style(ax, "x")
    save(fig, directory, "p2_concentration")


def plot_direction(points, directory):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained")
    fig.suptitle("Direction agreement and mean-direction ratio, by dataset and representation",
                 fontsize=14, fontweight="bold")
    for ax in axes:
        for row in points.itertuples():
            color, marker = DATASETS[row.dataset][1], METHODS[row.representation][1]
            ax.vlines(row.ratio_median_clean, row.agreement_low, row.agreement_high,
                      color=color, linewidth=1.4, alpha=0.5)
            ax.plot(row.ratio_median_clean, row.agreement, marker, color=color, markersize=9,
                    markerfacecolor=color if row.dataset == "wos" else "none", markeredgewidth=1.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        style(ax, "y")
    everything, zoom = axes
    everything.set_title("All 10 points", fontsize=11)
    everything.set_ylabel("Pairwise and q=∞ agree on rise vs. no rise\n(300 uniform pairs, 95% interval)")
    zoom.set_title("Ratios above 0.98, enlarged", fontsize=11)
    zoom.set(xlim=(0.98, 1.0), ylim=(0.945, 1.003), xticks=(0.98, 0.985, 0.99, 0.995, 1.0))
    fig.supxlabel(r"Median $\|\bar{x}\|^2/\lambda_{\max}$ over 100 clean bases", fontsize=11)
    handles = [Line2D([], [], color=color, marker="o", linestyle="", markersize=9, markeredgewidth=1.8,
                      markerfacecolor=color if dataset == "wos" else "none", label=label)
               for dataset, (label, color) in DATASETS.items()]
    handles += [Line2D([], [], color="#666666", marker=marker, linestyle="", markersize=8, label=label)
                for label, marker in METHODS.values()]
    everything.legend(handles=handles, frameon=False, loc="lower right", ncols=2)
    save(fig, directory, "direction")


def main():
    commit, started = require_clean_checkout(), perf_counter()
    git("ls-files", "--error-unmatch", "diversity/followup/step2_figures.py")
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} already exists and will not be overwritten")
    require_committed(RESULTS, RESULTS_FILES)
    paths = [RESULTS / f"{name}.csv" for name in TABLES]
    p2, direction = (pd.read_csv(path, dtype={"variant": str}) for path in paths)
    with TemporaryDirectory(prefix=".figures-", dir=OUTPUT.parent) as directory:
        staging = Path(directory) / OUTPUT.name
        staging.mkdir()
        plot_concentration(p2, staging)
        plot_direction(direction, staging)
        (staging / "run.json").write_text(json.dumps({
            "git_commit": commit, "command": "python -m diversity.followup.step2_figures", "seed": None,
            "input_sha256": {path.as_posix(): digest(path) for path in paths},
            "software": software(), "seconds": perf_counter() - started}, indent=2) + "\n", encoding="utf-8")
        write_checksums(staging)
        staging.rename(OUTPUT)
    print(f"Saved two figures to {OUTPUT}")


if __name__ == "__main__":
    main()
