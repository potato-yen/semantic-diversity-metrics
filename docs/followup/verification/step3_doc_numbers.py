"""Check every number written in the Step 3 texts against committed raw outputs.

Values are recomputed from counts, predictions, and parameters, rounded once, and formatted as
they should appear. Each expected text must occur in its document. Numbers that no expected text
covers are listed, so that nothing is skipped silently.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import norm

METHODS = ["tfidf", "minilm", "bge", "qwen", "qwen4b"]
NAMES = {"tfidf": "TF-IDF", "minilm": "MiniLM", "bge": "BGE", "qwen": "Qwen3-0.6B", "qwen4b": "Qwen3-4B"}
FAMILIES = {"tfidf": ["tfidf"], "minilm": ["minilm"], "bge": ["bge"], "qwen": ["qwen", "qwen4b"]}
S2, S3 = Path("outputs/followup/step2"), Path("outputs/followup/step3")


def cube(frame, value):
    """Return (base, representation, rate) values, ordered by base, METHODS, and rate."""
    table = frame.pivot(index="t", columns=["representation", "percent"], values=value)
    return np.stack([table[name][[10, 30, 50]].to_numpy() for name in METHODS], axis=1)


def rate(frame):
    return cube(frame, "increased") / frame["draws"].iloc[0]


def interval(values, seed):
    picks = np.random.default_rng(seed).integers(0, len(values), (10_000, 1, len(values)))[:, 0]
    return np.percentile(values[picks].mean(axis=1), (2.5, 97.5))


def per_base(values, names=METHODS):
    return values[:, [METHODS.index(name) for name in names]].mean(axis=(1, 2))


def num(x, digits=2, sign=False):
    text = f"{x:{'+' if sign else ''}.{digits}f}"
    return text.replace("-", "−")


def with_interval(values, seed, sign=False):
    low, high = interval(values, seed)
    return f"{num(values.mean(), sign=sign)} [{num(low, sign=sign)}, {num(high, sign=sign)}]"


def formula(dw, s, n):
    return norm.cdf(-dw[..., None] * np.sqrt(np.array([0.1, 0.3, 0.5]) / (2 * n)) / s[..., None])


def error(predicted, actual):
    return 100 * np.abs(predicted - actual)


def expected():
    """Return {document: [expected text, ...]}."""
    three, two, over = [], [], []

    # Experiment 1 and 3A use the Step 2 bases.
    actual = rate(pd.read_csv(S2 / "results/simulations.csv"))
    pred = cube(pd.read_csv(S2 / "predictions/predictions.csv"), "predicted")
    counts = pd.read_csv(S3 / "exp1/simulations.csv")
    k, draws = cube(counts, "increased"), counts["draws"].iloc[0]
    fixed = pd.read_csv(S2 / "baseline/baseline.csv")
    fixed = fixed.set_index(["representation", "percent"])["reversal_rate"]
    fixed = np.array([[fixed[name, q] for q in (10, 30, 50)] for name in METHODS])
    methods = {"formula": pred, "A": k / draws,
               "B": norm.cdf(norm.ppf((k + 0.5) / (draws + 1)) * np.sqrt(1 / 6)),
               "C": (actual.sum(0) - actual) / (len(actual) - 1)}
    errs = {name: error(value, actual) for name, value in methods.items()}
    diff = {name: per_base(errs["formula"] - errs[name]) for name in "ABC"}
    seed = 580_000
    three += [f"| 公式 | 100 篇 | {num(errs['formula'].mean())} | |",
              f"| {num(errs['A'].mean())} | {with_interval(diff['A'], seed)} |",
              f"| {num(errs['B'].mean())} | **{with_interval(diff['B'], seed)}** |",
              f"| {num(errs['C'].mean())} | {with_interval(diff['C'], seed, True)} |",
              f"公式減「模擬後縮放」{with_interval(diff['B'], seed)}"]
    others = [name for name in METHODS if name != "tfidf"]
    low, high = interval(per_base(errs["formula"] - errs["B"], others), seed)
    mean = per_base(errs["formula"] - errs["B"], others).mean()
    three += [f"排除 TF-IDF 後差距為 {num(mean)} [{num(low)}, {num(high, sign=True)}]",
              f"會低估約 {num(-100 * (methods['A'] - actual).mean(), 0)} 個百分點",
              f"合併結果是低估 {num(-100 * (methods['B'] - actual).mean())}"]
    wins = [(errs["formula"] - errs["C"])[:, i].mean() < 0 for i in range(len(METHODS))]
    if wins != [name == "minilm" for name in METHODS]:
        raise ValueError("MiniLM is not the only representation that favours the formula over C")
    two += [f"相差 {num(-diff['B'].mean())} 個百分點", f"則略準 {num(diff['C'].mean())}，"]
    over += [f"公式減「模擬後縮放」{with_interval(diff['B'], seed)}", f"差 {num(diff['C'].mean())}，"]

    sizes = pd.read_csv(S3 / "exp3a/predictions.csv")
    seed = 780_000
    small = {c: cube(sizes[sizes["per_class"] == c], "predicted") for c in (2, 3, 5, 7, 10)}
    base = error(small[10], actual)
    for c in (2, 3, 7):
        three.append(f"| {c}（{10 * c}） | {num(error(small[c], actual).mean())} | "
                     f"{with_interval(per_base(error(small[c], actual) - base), seed, True)} | "
                     f"{num(100 * (small[c] - actual).mean())} |")
    half = with_interval(per_base(error(small[5], actual) - base), seed, True)
    three += [f"| **5（50，主要比較）** | {num(error(small[5], actual).mean())} | **{half}** | "
              f"{num(100 * (small[5] - actual).mean())} |",
              f"| 10（100） | {num(base.mean())} | | {num(100 * (small[10] - actual).mean())} |",
              f"50 篇減 100 篇 {half}",
              "70 篇的差距為 " + with_interval(per_base(error(small[7], actual) - base), seed, True)]
    against = per_base(error(np.broadcast_to(fixed, actual.shape), actual) - error(small[2], actual))
    low, high = interval(-against, seed)
    three.append(f"低 {num(against.mean())} [{num(-high)}, {num(-low)}]")
    tfidf = interval(per_base(error(small[2], actual) - error(np.broadcast_to(fixed, actual.shape), actual),
                              ["tfidf"]), seed)
    if not tfidf[0] < 0 < tfidf[1]:
        raise ValueError("TF-IDF alone differs from the fixed baseline at 20 texts")
    over.append(f"50 篇減 100 篇 {half}")
    three.append("n=4,500 時共 750 句，是固定設定的 7.5 倍")  # 75 classes x 10 texts against 100.
    two.append("誤差增加 " + half.replace("+", ""))

    # Experiment 2.
    sims, preds = (pd.read_csv(S3 / name) for name in ("exp2-results/simulations.csv",
                                                       "exp2-predictions/predictions.csv"))
    params, signed, spread = pd.read_csv(S3 / "exp2-results/parameters.csv"), {}, {}
    seeds, table = {"clinc150": 680_000, "wos": 680_001}, {}
    for (dataset, n), group in sims.groupby(["dataset", "n"]):
        real, part = rate(group), preds[(preds["dataset"] == dataset) & (preds["n"] == n)]
        known = params[(params["dataset"] == dataset) & (params["n"] == n)]
        dw, s = (known.pivot(index="t", columns="representation", values=v)[METHODS].to_numpy()
                 for v in ("d_w", "s_plus"))
        spread[dataset, n] = s.mean(0)
        exact = formula(dw, s, n)
        signed[dataset, n] = 100 * (exact - real)
        table[dataset, n] = {
            "actual": real, "fixed": cube(part[part["setting"] == "fixed"], "predicted"),
            "growing": cube(part[part["setting"] == "growing"], "predicted"), "known": exact,
            "fifty": np.full(real.shape, 0.5)}
    noise = []
    for (dataset, n), row in table.items():
        real, carry = row["actual"], table[dataset, 600]["actual"]
        values = [num(error(row[name], real).mean()) for name in ("fixed", "growing", "known", "fifty")]
        last = "—" if n == 600 else num(error(carry, real).mean())
        three.append(f"{n:,} | {num(100 * real.mean(), 1)}% | {' | '.join(values)} | {last} |")
        noise.append(100 * np.sqrt(2 * real * (1 - real) / (np.pi * 10_000)).mean())
    known_error = [error(row["known"], row["actual"]).mean() for row in table.values()]
    three += [f"誤差都只有 {num(min(known_error))} 至 {num(max(known_error))}",
              f"隨機誤差（{num(min(noise))} 至 {num(max(noise))}）"]

    top = table["clinc150", 4500]
    gap = error(top["fixed"], top["actual"]) - error(top["fifty"], top["actual"])
    seed = seeds["clinc150"]
    main = with_interval(per_base(gap), seed)
    three += [f"公式減「一律 50%」{main}", "| **不排除** | **" + main.replace(" [", "** | **[") + "** |"]
    over.append(f"公式減「一律 50%」{main}")
    for family, members in FAMILIES.items():
        rest = with_interval(per_base(gap, [m for m in METHODS if m not in members]), seed)
        label = "Qwen（兩款一起）" if family == "qwen" else NAMES[family]
        three.append(f"| {label} | " + rest.replace(" [", " | [") + " |")
    alone = gap.mean(axis=(0, 2))
    share = 100 * alone[0] / alone.sum()
    three += [f"約六成（{num(share, 0)}%）來自 TF-IDF，排除後縮小為 {num(per_base(gap, others).mean())}",
              f"由 Qwen3-4B 的 {num(alone[4])} 到 TF-IDF 的 {num(alone[0])}",
              f"實際上仍準 {num(-alone[4])} 至 {num(-alone[2])}", f"實際為 {num(-per_base(gap).mean())}"]
    domains = [{c["domain"] for c in pd.read_json(line, typ="series")["classes"]} for line in map(
        __import__("io").StringIO, (S3 / "exp2-samples/clinc150-validation.jsonl").read_text().splitlines())]
    left = [per_base(gap)[[name not in members for members in domains]].mean()
            for name in set.union(*domains)]
    three.append(f"平均差介於 {num(min(left))} 與 {num(max(left))}")

    for dataset, sizes_ in (("clinc150", (600, 1200, 2400, 4500)), ("wos", (600, 1200, 2400))):
        row = " | ".join(with_interval(per_base(signed[dataset, n]), seeds[dataset]) for n in sizes_)
        three.append(f"| {'CLINC150' if dataset == 'clinc150' else 'WOS'} | {row} |")
    means = [per_base(value).mean() for value in signed.values()]
    span = f"{num(-max(means))} 至 {num(-min(means))}"
    three.append(f"平均低估只有 {span}")
    over.append(f"各規模平均仍有很小的低估，{span} 個百分點（探索性）")
    by_method = np.array([value.mean(axis=(0, 2)) for value in signed.values()])
    odd = signed["clinc150", 4500].mean(axis=(0, 2))[3]
    three.append(f"{by_method.size} 格中有 {(by_method < 0).sum()} 格為負，例外是 CLINC150、n=4,500 的 "
                 f"Qwen3-0.6B（{num(odd, sign=True)}）")

    first, last = spread["clinc150", 600], spread["clinc150", 4500]
    change = {"clinc150": 100 * (last / first - 1),
              "wos": 100 * (spread["wos", 2400] / spread["wos", 600] - 1)}
    three += [f"TF-IDF 由 {num(first[0], 4)} 降到 {num(last[0], 4)}（{num(change['clinc150'][0], 0)}%），"
              f"MiniLM 降 {num(-change['clinc150'][1], 0)}%",
              f"WOS 的 MiniLM 降 {num(-change['wos'][1], 0)}%"]
    rest = [*change["clinc150"][2:], *change["wos"][[0, 2, 3, 4]]]
    three.append(f"其餘變化都在 {num(np.ceil(np.abs(rest).max()), 0)}% 以內")

    def one(dataset, n, setting, i):
        row = table[dataset, n]
        return num(error(row[setting], row["actual"])[:, i].mean())
    three += [f"TF-IDF 誤差由 {one('clinc150', 600, 'fixed', 0)} 升到 {one('clinc150', 4500, 'fixed', 0)}",
              f"MiniLM 由 {one('wos', 600, 'fixed', 1)} 升到 {one('wos', 2400, 'fixed', 1)}",
              f"分別降到 {one('clinc150', 4500, 'growing', 0)} 與 {one('wos', 2400, 'growing', 1)}"]

    # Experiment 3B.
    real = rate(pd.read_csv(S3 / "exp3b-results/simulations.csv"))
    preds = pd.read_csv(S3 / "exp3b-predictions/predictions.csv")
    more = {c: error(cube(preds[preds["per_class"] == c], "predicted"), real) for c in (10, 20, 40)}
    three.append(f"| 10（100） | {num(more[10].mean())} | |")
    for c in (20, 40):
        three.append(f"| {c}（{10 * c}） | {num(more[c].mean())} | "
                     f"{with_interval(per_base(more[c] - more[10]), 780_001)} |")
    gain = (more[10] - more[20]).mean() / (more[10] - more[40]).mean()
    if not 0.65 <= gain < 0.75:
        raise ValueError(f"The share gained by 200 texts is {gain}")
    three.append("200 篇已取得約七成的改善")
    exp2 = error(table["wos", 600]["fixed"], table["wos", 600]["actual"]).mean()
    three += [f"出現 {num(errs['formula'].mean())}、{num(exp2)}、{num(more[10].mean())}。",
              f"| {num(errs['formula'].mean())} | 實驗 1、3A |", f"| {num(exp2)} | 實驗 2 |",
              f"| {num(more[10].mean())} | 3B |"]
    overlap = pd.read_csv(S3 / "exp2-samples/overlap.csv").set_index(["dataset", "n"])
    three += [f"平均共用 {num(100 * overlap.loc[('clinc150', 4500), 'share'], 1)}% 的文字",
              f"全部 {overlap.loc[('clinc150', 4500), 'distinct']:,} 句",
              f"WOS 在 n=2,400 為 {num(100 * overlap.loc[('wos', 2400), 'share'], 1)}%"]
    subdomains = pd.read_csv("outputs/followup/E8/subdomains.csv")["eligible"]
    q70, q100 = (int((subdomains >= quota).sum()) for quota in (70, 100))
    three += [f"合格子領域由 {q70} 個減為 {q100} 個", f"種子 400000 起 | {q70} |", f"種子 605000 起 | {q70} |",
              f"種子 700000 起 | {q100}（"]
    return {"docs/followup/step3.md": three, "docs/followup/step2.md": two, "docs/followup/README.md": over}


def new_text(path):
    """Return the part of a document that this check covers."""
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith("step2.md"):
        return re.search(r"^> \*\*補充（2026-12-25.*$", text, re.M).group()
    if path.endswith("followup/README.md"):
        return re.search(r"^### Step 3：.*?(?=^## 目前)", text, re.M | re.S).group()
    if path == "README.md":
        return text[text.index("## 論文 Step 3"):]
    return text


def main():
    failures, texts = 0, expected()
    for path in ("docs/followup/step3.md", "docs/followup/step2.md", "docs/followup/README.md", "README.md"):
        document = new_text(path)
        claims, rest = texts.get(path, []), document
        missing = [claim for claim in claims if claim not in document]
        failures += len(missing)
        for claim in sorted(claims, key=len, reverse=True):
            rest = rest.replace(claim, "")
        rest = re.sub(r"\]\([^)]*\)|`[^`]*`|```.*?```", "", rest, flags=re.S)
        print(f"{path}: {len(claims)} expected texts, {len(missing)} missing")
        for claim in missing:
            print(f"  MISSING {claim}")
        for line in rest.splitlines():
            if re.search(r"\d[\d,.]*\.\d+|\d+%|[−+]\d", line):
                print(f"  not covered: {line.strip()[:170]}")
    print("PASS" if not failures else f"FAIL: {failures}")
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
