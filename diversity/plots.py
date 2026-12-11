"""Plot the formal score distributions and paired pollution results."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

REPRESENTATIONS = (("tfidf", "TF-IDF"), ("minilm", "MiniLM"))
METRICS = (("pairwise", "Mean pairwise cosine distance"),
           ("nearest_neighbor", "Mean nearest neighbor distance"),
           ("vendi", "Vendi Score"))
EXPERIMENTS = {
    "A": ("Intent richness", "Number of intents"),
    "B": ("Domain breadth", "Number of domains"),
    "C": ("Data redundancy", "Exact duplicate rate (%)"),
}
ACCENT = "#126674"
DIRECTIONS = (("decreased", "#16735d"), ("tied", "#666666"), ("increased", "#ac472a"))


def panels(title, x_label, representations=REPRESENTATIONS):
    columns = len(representations)
    fig, axes = plt.subplots(3, columns, figsize=(5 * columns, 9), layout="constrained")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.supxlabel(x_label, fontsize=11)
    for row, (_, metric) in zip(axes, METRICS, strict=True):
        for ax, (_, representation) in zip(row, representations, strict=True):
            ax.set_title(f"{representation} · {metric}", fontsize=10)
            ax.grid(axis="y", color="#dddddd", linewidth=0.6)
            ax.set_axisbelow(True)
    return fig, axes


def method_panels(axes, data, representations=REPRESENTATIONS):
    for row, (metric, _) in zip(axes, METRICS, strict=True):
        for ax, (representation, _) in zip(row, representations, strict=True):
            yield ax, data[(data["metric"] == metric) & (data["representation"] == representation)]


def save(fig, directory, stem):
    fig.savefig(directory / f"{stem}.pdf")
    fig.savefig(directory / f"{stem}.png", dpi=150)
    plt.close(fig)


def condition_scores(scores, experiment, directory, representations=REPRESENTATIONS, suffix=""):
    title, x_label = EXPERIMENTS[experiment]
    fig, axes = panels(f"Experiment {experiment} · {title}{suffix}\nBoxes: IQR · Points: raw scores · Teal line: mean",
                       x_label, representations)
    for ax, group in method_panels(axes, scores[scores["experiment"] == experiment], representations):
        levels = sorted(group["level"].unique())
        samples = [group.loc[group["level"] == level, "score"].to_numpy() for level in levels]
        positions = np.arange(len(levels))
        ax.boxplot(samples, positions=positions - 0.11, widths=0.30, showfliers=False,
                   medianprops={"color": "#242424"}, boxprops={"color": "#555555"})
        for pos, values in zip(positions, samples, strict=True):
            offsets = np.linspace(0.07, 0.29, len(values))
            ax.scatter(pos + offsets, values, color="#66788a", alpha=0.65, s=7, linewidths=0)
        ax.plot(positions, [values.mean() for values in samples], ".-", color=ACCENT, linewidth=1.5)
        ax.set_xticks(positions, levels)
        ax.set_xlim(-0.5, len(levels) - 0.5)
        ax.set_ylabel("Score")
    save(fig, directory, f"{experiment.lower()}_scores")


def paired_differences(pairs, directory, representations=REPRESENTATIONS, suffix=""):
    fig, axes = panels(f"Experiment C · Paired score differences{suffix}\n"
                       "Gray lines: 30 baselines · Teal line: mean",
                       EXPERIMENTS["C"][1], representations)
    for ax, group in method_panels(axes, pairs, representations):
        by_pair = group.pivot(index="baseline_id", columns="level", values="delta").sort_index(axis=1)
        levels = by_pair.columns
        ax.axhline(0, color="#444444", linewidth=0.8, linestyle="--")
        ax.plot(levels, by_pair.to_numpy().T, color="#6b7985", alpha=0.36, linewidth=0.7)
        ax.plot(levels, by_pair.mean(), ".-", color=ACCENT, linewidth=2)
        ax.set_xticks(levels)
        ax.set_ylabel("Clean − polluted score")
    save(fig, directory, "c_paired_differences")


def paired_directions(summary, directory, representations=REPRESENTATIONS, suffix=""):
    fig, axes = panels(f"Experiment C · Direction of paired change{suffix}\n"
                       "Green: decreased · Gray: tied · Orange: increased",
                       EXPERIMENTS["C"][1], representations)
    for ax, group in method_panels(axes, summary, representations):
        group = group.sort_values("level")
        positions = np.arange(len(group))
        bottom = np.zeros(len(group))
        for direction, color in DIRECTIONS:
            values = group[direction].to_numpy()
            ax.bar(positions, values, bottom=bottom, color=color, width=0.55)
            for x, base, value in zip(positions, bottom, values, strict=True):
                if value >= 0.08:
                    ax.text(x, base + value / 2, f"{value:.0%}", ha="center", va="center",
                            color="white", fontsize=8)
            bottom += values
        ax.set_xticks(positions, group["level"])
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylabel("Share of 30 pairs")
    save(fig, directory, "c_paired_directions")


def plot_results(output):
    directory = output / "figures"
    directory.mkdir()
    scores = pd.read_csv(output / "scores.csv", float_precision="round_trip")
    for experiment in EXPERIMENTS:
        condition_scores(scores, experiment, directory)
    paired_differences(pd.read_csv(output / "paired_differences.csv", float_precision="round_trip"),
                       directory)
    paired_directions(pd.read_csv(output / "paired_summary.csv"), directory)
