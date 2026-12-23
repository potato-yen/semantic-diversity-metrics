"""Render the FP32 course figures from five committed CSVs, without vector caches."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from ..extension_plots import METHODS, plot_extension, plt, save
from ..vectors import digest, software
from .encode import write_checksums

SOURCE = Path("outputs/followup/course")
OUTPUT = SOURCE.with_name("course-figures")
TABLES = ("scores", "paired_differences", "paired_summary", "spearman", "cliffs_delta")
LABELS = (*METHODS[:-1], ("qwen", "Qwen3 0.6B"), ("qwen4b", "Qwen3 4B"))


def plot_rises(staging):
    summary = pd.read_csv(staging / "paired_summary.csv").query("metric == 'pairwise'")
    pairs = pd.read_csv(staging / "paired_differences.csv").query("metric == 'pairwise'")
    keys = ["sample_size", "representation", "level"]
    expected = pd.MultiIndex.from_product([[300, 600], dict(LABELS), [10, 30, 50]], names=keys)
    rates = summary.set_index(keys).reindex(expected)
    groups = pairs.direction.eq("increased").groupby([pairs[k] for k in keys])
    counts = groups.sum().reindex(expected)
    if (len(summary) != 30 or len(pairs) != 900 or not rates["count"].eq(30).all()
            or not groups.size().reindex(expected).eq(30).all()
            or not np.allclose(rates.increased, counts / 30, atol=1e-12, rtol=0)):
        raise ValueError("Inconsistent pairwise rise rates or missing conditions")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle("Experiment C · Increases in mean pairwise cosine distance (FP32)",
                 fontsize=15, fontweight="bold")
    fig.supxlabel("Exact duplicate rate · Each cell shows increases out of 30 clean–polluted pairs",
                  fontsize=10)
    for ax, n in zip(axes, (300, 600), strict=True):
        values = counts.loc[n].to_numpy().reshape(5, 3)
        graphic = ax.imshow(values / 30, cmap="BuGn", vmin=0, vmax=1, aspect="auto")
        ax.set_title(f"n={n}", fontweight="bold")
        ax.set_xticks(range(3), ["10%", "30%", "50%"])
        ax.set_yticks(range(5), dict(LABELS).values())
        for (i, j), count in np.ndenumerate(values):
            ax.text(j, i, f"{count / 30:.1%}\n{count}/30", ha="center", va="center",
                    color="white" if count >= 19 else "#182526", fontsize=10)
    fig.colorbar(graphic, ax=axes, format=PercentFormatter(1), label="Share of pairs with an increase")
    save(fig, staging / "figures", "c_pairwise_increases")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = perf_counter()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        staging = Path(tmp)
        hashes = {}
        for name in TABLES:
            source = SOURCE / f"{name}.csv"
            path = staging / source.name
            path.write_bytes(subprocess.check_output(["git", "show", f"{commit}:{source.as_posix()}"]))
            hashes[source.as_posix()] = digest(path)
        plot_extension(staging, LABELS[-2][1], additional_methods=LABELS[-1:])
        plot_rises(staging)
        figures = staging / "figures"
        record = {"git_commit": commit, "command": "python -m diversity.followup.course_figures",
                  "seed": None, "input_sha256": hashes, "software": software(),
                  "seconds": perf_counter() - started}
        (figures / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        write_checksums(figures)
        figures.rename(OUTPUT)


if __name__ == "__main__":
    main()
