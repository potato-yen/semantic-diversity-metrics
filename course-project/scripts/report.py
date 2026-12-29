"""Summary tables, figures, and case selection from saved raw results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSIFIERS, FEATURES, GZIP, SEEDS, SPLITS, sample_std

LABELS = {"tfidf": "TF-IDF", "tfidf_svd": "TF-IDF + SVD", "minilm": "MiniLM",
          "dummy": "Dummy (uniform)", "knn": "kNN (k=5, cosine)", "tree": "Decision tree"}
SPLIT_COLORS = {"A": "#257de0", "B": "#f47230"}
SPLIT_NAMES = {"A": "Split A: seen intents", "B": "Split B: unseen intents"}


def summarize(frame, keys, metrics):
    """Mean and sample standard deviation (ddof=1) of each metric over seeds."""
    rows = []
    for key, group in frame.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["runs"] = len(group)
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = sample_std(group[metric])
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(frame, digits=4):
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        cells = [f"{value:.{digits}f}" if isinstance(value, float) else str(value)
                 for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def clustering_summary(runs):
    summary = summarize(runs, ["feature", "k", "label"], ["ari", "nmi"])
    return summary.sort_values(["feature", "k", "label"],
                               key=lambda s: s.map(FEATURES.index) if s.name == "feature" else s)


def classification_summary(runs):
    summary = summarize(runs, ["split", "feature", "classifier"], ["accuracy", "macro_f1"])
    order = {"feature": FEATURES.index, "classifier": CLASSIFIERS.index, "split": SPLITS.index}
    return summary.sort_values(["split", "feature", "classifier"],
                               key=lambda s: s.map(order[s.name])).reset_index(drop=True)


def recall_summary(recall):
    summary = summarize(recall, ["split", "feature", "classifier", "domain"], ["recall"])
    order = {"feature": FEATURES.index, "classifier": CLASSIFIERS.index, "split": SPLITS.index}
    return summary.sort_values(["split", "feature", "classifier", "domain"],
                               key=lambda s: s.map(order[s.name]) if s.name in order else s
                               ).reset_index(drop=True)


def contingency(clusters, domains, domain_names):
    table = pd.crosstab(pd.Series(clusters, name="cluster"), pd.Series(domains, name="domain"))
    return table.reindex(columns=domain_names, fill_value=0)


def summed_confusion(confusion, split, feature, classifier, domains, seeds=SEEDS):
    rows = confusion[(confusion["split"] == split) & (confusion["feature"] == feature)
                     & (confusion["classifier"] == classifier)]
    if sorted(rows["seed"].unique()) != sorted(seeds):
        raise ValueError("Confusion counts must cover every seed")
    table = rows.pivot_table(index="true", columns="predicted", values="count", aggfunc="sum")
    return table.reindex(index=domains, columns=domains, fill_value=0).astype(int)


def row_percent(table):
    return table.div(table.sum(axis=1), axis=0) * 100


def plot_contingency(table, path, title):
    fig, ax = plt.subplots(figsize=(9, 6.2))
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto")
    peak = table.to_numpy().max()
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=8,
                color="white" if value > peak / 2 else "#191919")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=40, ha="right")
    ax.set_yticks(range(table.shape[0]), [f"Cluster {c}" for c in table.index])
    ax.set_xlabel("Domain label (used only for evaluation)")
    ax.set_ylabel("K-means cluster")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Sentences")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def macro_f1_plot_data(summary):
    rows = summary[["split", "feature", "classifier", "macro_f1_mean", "macro_f1_std"]].copy()
    rows = rows[(rows["classifier"] != "dummy") | (rows["feature"] == "tfidf")].copy()
    rows["condition"] = [LABELS[c] if c == "dummy" else f"{LABELS[f]}\n{LABELS[c]}"
                         for f, c in zip(rows["feature"], rows["classifier"])]
    return rows.reset_index(drop=True)


def plot_macro_f1(data, path, runs=len(SEEDS)):
    conditions = list(dict.fromkeys(data["condition"]))
    x = np.arange(len(conditions))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for offset, split in zip((-width / 2, width / 2), SPLITS):
        part = data[data["split"] == split].set_index("condition").loc[conditions]
        bars = ax.bar(x + offset, part["macro_f1_mean"], width - 0.02, yerr=part["macro_f1_std"],
                      capsize=3, color=SPLIT_COLORS[split], label=SPLIT_NAMES[split],
                      error_kw={"elinewidth": 1, "ecolor": "#444444"})
        for bar, value, std in zip(bars, part["macro_f1_mean"], part["macro_f1_std"]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + std + 0.012, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=7.5, color="#191919")
    ax.set_xticks(x, conditions, fontsize=8.5)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(f"Macro-F1 (mean ± SD over {runs} seeds)")
    ax.set_xlabel("Feature representation and classifier")
    ax.set_title("Domain classification: Macro-F1 by condition")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_confusion(percent, path, title):
    fig, ax = plt.subplots(figsize=(8.4, 7))
    image = ax.imshow(percent.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    for (i, j), value in np.ndenumerate(percent.to_numpy()):
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7.5,
                color="white" if value > 50 else "#191919")
    ax.set_xticks(range(len(percent.columns)), percent.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(percent.index)), percent.index)
    ax.set_xlabel("Predicted domain")
    ax.set_ylabel("True domain")
    ax.set_title(title, fontsize=10.5)
    fig.colorbar(image, ax=ax, label="Share of the true domain's test records (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def top_error_pairs(table, n=5):
    pairs = [{"true": t, "predicted": p, "errors": int(table.loc[t, p])}
             for t in table.index for p in table.columns if t != p and table.loc[t, p] > 0]
    return sorted(pairs, key=lambda r: (-r["errors"], r["true"], r["predicted"]))[:n]


def select_cases(errors, pairs, per_pair=2):
    """Pick the first ``per_pair`` distinct texts by (seed, test ID) for each pair."""
    selected, notes = [], []
    for rank, pair in enumerate(pairs, 1):
        rows = errors[(errors["true_domain"] == pair["true"])
                      & (errors["predicted"] == pair["predicted"])].sort_values(["seed", "id"])
        chosen, seen = [], set()
        for _, row in rows.iterrows():
            if row["text"] not in seen:
                seen.add(row["text"])
                chosen.append(row)
            if len(chosen) == per_pair:
                break
        if len(chosen) < per_pair:
            notes.append(f"pair {rank} has only {len(chosen)} distinct sentences")
        selected += [{**row.to_dict(), "pair_rank": rank} for row in chosen]
    return selected, notes


def write_gzip_csv(frame, path):
    frame.to_csv(path, index=False, compression=GZIP)
