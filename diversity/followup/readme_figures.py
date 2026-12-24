"""Draw the README figures from committed results: python -m diversity.followup.readme_figures."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRAY, PALE, ACCENT = "#181818", "#5a5a5a", "#8a8a8a", "#dedede", "#3155ff"
METRICS = [("pairwise", "Mean pairwise distance"), ("nearest_neighbor", "Mean nearest-neighbor distance"),
           ("vendi", "Vendi Score (q=1)")]
MODELS = {"tfidf": ("TF-IDF", "o"), "minilm": ("MiniLM", "s"), "bge": ("BGE-base", "^"),
          "qwen": ("Qwen3-0.6B", "D"), "qwen4b": ("Qwen3-4B", "v")}
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 12,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white"})


def trend(folder, experiment, name, xlabel):
    """Mean score at n=600 relative to the lowest level, one line per representation."""
    summary = pd.read_csv("outputs/followup/course/summary.csv")
    rows = summary[(summary.experiment == experiment) & (summary.sample_size == 600)]
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
    for axis, (metric, title) in zip(axes, METRICS, strict=True):
        table = rows[rows.metric == metric].pivot(index="level", columns="representation", values="mean").sort_index()
        change = (table / table.iloc[0] - 1) * 100
        axis.axhline(0, color=GRAY, linewidth=1, zorder=1)
        for representation, (label, marker) in MODELS.items():
            axis.plot(change.index, change[representation], color=INK, linewidth=1.3, marker=marker, markersize=6.5,
                      markeredgecolor="white", markeredgewidth=0.8, label=label, zorder=2)
        axis.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12)
        axis.set_xticks(change.index)
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:+.0f}%" if value else "0%")
        axis.grid(axis="y", color=PALE, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
    axes[0].set_ylabel(f"Change from {change.index[0]} {xlabel.split()[-1].rstrip('s')}{'s' if change.index[0] > 1 else ''}")
    axes[1].set_xlabel(xlabel, labelpad=6)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=5, frameon=False, fontsize=10.5,
                  handletextpad=0.4, columnspacing=1.6)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(folder / name, dpi=200)
    plt.close(figure)


def reversals(folder):
    """One dot per clean-duplicated pair, blue where the score rose."""
    pairs = pd.read_csv("outputs/followup/course/paired_differences.csv")
    figure, axes = plt.subplots(1, 3, figsize=(10, 4.3))
    for axis, (metric, title) in zip(axes, METRICS, strict=True):
        direction = pairs.loc[pairs.metric == metric, "direction"]
        total, rose = len(direction), int((direction == "increased").sum())
        assert total == 900 and set(direction) <= {"decreased", "increased"}
        spots = [(i % 30, i // 30) for i in range(total)]
        axis.scatter(*zip(*spots, strict=True), s=16, linewidths=0,
                     c=[ACCENT if i < rose else PALE for i in range(total)])
        axis.set(xlim=(-1, 30), ylim=(30, -1), aspect="equal")
        axis.axis("off")
        axis.text(-0.5, -5.2, title, fontsize=12.5, color=MUTED)
        axis.text(-0.5, -1.9, f"{rose} of {total} rose", fontsize=17, weight="bold")
    figure.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.08, wspace=0.08)
    figure.text(0.027, 0.02, "Each dot is one before/after pair. Blue: the score went up after duplication. "
                "Dots are sorted, so position has no meaning.", fontsize=10.5, color=MUTED)
    figure.savefig(folder / "reversals.png", dpi=200)
    plt.close(figure)


def prediction(folder):
    """Mean predicted and measured reversal rate for each representation and duplicate rate on WOS."""
    errors = pd.read_csv("outputs/followup/step2/results/errors.csv")
    means = errors.groupby(["representation", "percent"])[["predicted", "fixed", "actual"]].mean() * 100
    assert len(errors) == 1500 and len(means) == 15
    figure, axis = plt.subplots(figsize=(7.2, 6.6))
    axis.plot([0, 50], [0, 50], color=GRAY, linewidth=1, zorder=1)
    axis.text(8.5, 5.6, "perfect prediction", color=MUTED, fontsize=10.5, rotation=45, rotation_mode="anchor")
    for name, (label, marker) in MODELS.items():
        cell = means.loc[name]
        axis.scatter(cell.actual, cell.fixed, marker=marker, s=58, facecolors="white", edgecolors=GRAY,
                     linewidths=1.4, zorder=2)
        axis.scatter(cell.actual, cell.predicted, marker=marker, s=58, color=INK, edgecolors="white",
                     linewidths=0.8, zorder=3, label=label)
    axis.set(xlim=(0, 50), ylim=(0, 50), aspect="equal", xlabel="Measured share that rose on WOS (%)",
             ylabel="Predicted share that rose (%)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(length=0)
    axis.text(29.5, 23.2, "Filled: formula,\n100 calibration abstracts", fontsize=11.5, weight="bold", va="top")
    axis.text(5, 36, "Hollow: reuse the\nCLINC150 average", fontsize=11.5, color=MUTED, va="top")
    axis.legend(frameon=False, loc="lower right", fontsize=10.5, handletextpad=0.2, borderaxespad=0)
    figure.tight_layout()
    figure.savefig(folder / "prediction.png", dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
    target.mkdir(parents=True, exist_ok=True)
    trend(target, "A", "intents.png", "Number of intents")
    trend(target, "B", "domains.png", "Number of domains")
    reversals(target)
    prediction(target)
