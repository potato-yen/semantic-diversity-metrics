"""Supplementary independent checks for numbers quoted in docs/findings.md.

Covers items that independent_knn.py does not: the kNN case selection and
neighbours (TF-IDF + kNN, split B), the MiniLM cache claims, and the A - B
gaps / SD ratios. No code from course-project/scripts/ is imported.

Run from the repository root:
    uv run --frozen python course-project/verification/findings_checks.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "course-project/outputs"

rows = [json.loads(line) for line in open(ROOT / "data/processed/clean.jsonl", encoding="utf-8")]
data = pd.DataFrame(rows).set_index("id")

# 1. MiniLM cache: IDs unique and identical to data IDs, finite, unit norm.
ids = json.load(open(ROOT / "data/followup/clinc150-fp32/minilm/row_ids.json"))
vec = np.load(ROOT / "data/followup/clinc150-fp32/minilm/vectors.npy")
norms = np.linalg.norm(vec, axis=1)
print("minilm ids unique:", len(ids) == len(set(ids)), "same set:", set(ids) == set(data.index),
      "rows:", vec.shape, "finite:", bool(np.isfinite(vec).all()),
      "norm range:", norms.min(), norms.max())

# 2. Case selection rule (design 6.7) applied to the saved split-B predictions
#    (independent_knn.py showed they equal an independent recompute).
labels = sorted(data["domain"].unique())
errs = []
for seed in range(101, 106):
    p = pd.read_csv(OUT / f"results/predictions/B_seed{seed}.csv.gz")
    p = p[p.true_domain != p.tfidf_knn].assign(seed=seed)
    errs.append(p[["seed", "id", "true_domain", "tfidf_knn"]])
errs = pd.concat(errs)
pairs = (errs.groupby(["true_domain", "tfidf_knn"]).size().rename("errors").reset_index()
         .sort_values(["errors", "true_domain", "tfidf_knn"], ascending=[False, True, True]).head(5))
print(pairs.to_string(index=False))
selected = []
for _, pr in pairs.iterrows():
    e = errs[(errs.true_domain == pr.true_domain) & (errs.tfidf_knn == pr.tfidf_knn)].sort_values(["seed", "id"])
    seen = []
    for _, r in e.iterrows():
        if data.loc[r.id, "text"] not in seen:
            seen.append(data.loc[r.id, "text"])
            selected.append((r.seed, r.id))
        if len(seen) == 2:
            break
cases = pd.read_csv(OUT / "cases/knn_B_cases.csv")
saved = list(cases.drop_duplicates("case")[["seed", "test_id"]].itertuples(index=False, name=None))
print("case selection matches saved cases:", [tuple(map(str, s)) for s in selected] == [tuple(map(str, s)) for s in saved])

# 3. Neighbours for the cases (all seed 101), recomputed independently.
split = pd.read_csv(OUT / "splits/B_seed101.csv.gz")
train_ids = split.loc[split.part == "train", "id"].tolist()
v = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), lowercase=True, stop_words=None, norm="l2",
                    token_pattern=r"(?u)\b\w\w+\b", min_df=2, dtype=np.float64)
xtr = v.fit_transform(data.loc[train_ids, "text"])
knn = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="uniform", algorithm="brute")
knn.fit(xtr, data.loc[train_ids, "domain"].to_numpy())
test_case_ids = [t for _, t in saved]
dist, idx = knn.kneighbors(v.transform(data.loc[test_case_ids, "text"]))
ok_ids, max_d = True, 0.0
for i, tid in enumerate(test_case_ids):
    g = cases[cases.test_id == tid].sort_values("neighbor_rank")
    ok_ids &= list(g.neighbor_id) == [train_ids[j] for j in idx[i]]
    max_d = max(max_d, float(np.abs(g.cosine_distance.to_numpy() - dist[i]).max()))
print("case neighbours identical:", ok_ids, "max |distance diff|:", max_d)

test_intents = pd.read_csv(OUT / "tables/split_b_intents.csv")
test_intents = set(";".join(test_intents[test_intents.seed == 101].test_intents).split(";"))
train_intents = set(data.loc[train_ids, "intent"])
ci = set(cases.true_intent)
print("case intents:", sorted(ci), "all in seed-101 test intents:", ci <= test_intents,
      "none in train:", not (ci & train_intents))

# 4. Classification gaps and SD ratios quoted in findings 6.2 / 7.1.
s = pd.read_csv(OUT / "tables/classification_summary.csv")
s = s[~((s.classifier == "dummy") & (s.feature != "tfidf"))]
w = s.pivot_table(index=["feature", "classifier"], columns="split", values=["macro_f1_mean", "macro_f1_std"])
w[("gap", "")] = w[("macro_f1_mean", "A")] - w[("macro_f1_mean", "B")]
w[("sd_ratio", "")] = w[("macro_f1_std", "B")] / w[("macro_f1_std", "A")]
w[("acc_f1_gap", "A")] = (s[s.split == "A"].set_index(["feature", "classifier"]).eval("accuracy_mean - macro_f1_mean")).abs()
w[("acc_f1_gap", "B")] = (s[s.split == "B"].set_index(["feature", "classifier"]).eval("accuracy_mean - macro_f1_mean")).abs()
print(w.round(4).to_string())
