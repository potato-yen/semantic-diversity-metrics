"""Independent regression anchors from the published reports.

These numbers are only compared with the generated files. They are never a data source. If one
fails, read the current report and find the cause before touching an anchor.
"""

from sources import require


def records(table):
    return [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]


def one(table, **where):
    found = [row for row in records(table) if all(row[k] == v for k, v in where.items())]
    require(len(found) == 1, f"Expected one row for {where}, found {len(found)}")
    return found[0]


def near(value, expected, tolerance, label):
    require(abs(value - expected) <= tolerance, f"Anchor {label}: {value} is not {expected}")


def equal(value, expected, label):
    require(value == expected, f"Anchor {label}: {value} is not {expected}")


def check(files):
    course = files["course/c.json"]
    equal({m: [c["increase"], c["tie"], c["decrease"]] for m, c in course["totals"].items()},
          {"pairwise": [325, 0, 575], "nearest_neighbor": [0, 0, 900], "vendi": [4, 0, 896]},
          "course C directions")
    ab = files["course/ab.json"]
    rho = [r["rho"] for r in records(ab["spearman"]) if r["experiment"] == "A"]
    require(len(rho) == 30 and min(rho) > 0.999, "Anchor course A: every rho is 1")

    pooled = files["step1/stats.json"]["p1Pooled"]
    for name, rises in zip(("tfidf", "minilm", "bge", "qwen", "qwen4b"), (100, 224, 270, 269, 277)):
        row = one(pooled, representation=name, kind="raw", metric="pairwise")
        equal((row["increase"], row["count"]), (rises, 600), f"step 1 rises {name}")
    p2 = records(files["step1/stats.json"]["p2"])
    for arrangement, count in (("3", 500), ("1", 600)):
        totals = {}
        for row in p2:
            if row["arrangement"] == arrangement:
                key = row["representation"], row["kind"], row["metric"]
                totals[key] = totals.get(key, 0) + row["count"]
        equal((len(totals), set(totals.values())), (50, {count}), f"step 1 P2 {arrangement}")

    primary = one(files["step2/stats.json"]["primary"], excluded="none")
    near(primary["mean"], -7.84321, 5e-6, "step 2 primary")
    near(primary["low"], -8.04132, 5e-6, "step 2 primary low")
    near(primary["high"], -7.64308, 5e-6, "step 2 primary high")

    exp1 = files["step3/exp1.json"]
    for name, value in (("formula", 1.34784), ("A", 16.06024), ("B", 1.41184), ("C", 1.15665)):
        row = one(exp1["summary"], representation="all", predictor=name)
        near(row["meanErrorPp"], value, 5e-6, f"exp1 MAE {name}")
    near(one(exp1["comparisons"], opponent="B", excluded="none")["mean"], -0.06400646, 5e-9,
         "exp1 primary")
    near(one(exp1["comparisons"], opponent="C", excluded="none")["mean"], 0.191, 5e-4, "exp1 C")

    exp2 = files["step3/exp2-stats.json"]
    main = one(exp2["comparisons"], dataset="clinc150", n=4500, setting="fixed", opponent="fifty",
               excluded="none")
    near(main["mean"], -4.29291126, 5e-9, "exp2 primary")
    near(main["low"], -4.38930, 5e-6, "exp2 primary low")
    near(main["high"], -4.19592, 5e-6, "exp2 primary high")
    for name, value in (("fixed", 1.020982), ("fifty", 5.313893)):
        row = one(exp2["bySize"], dataset="clinc150", n=4500, representation="all", predictor=name)
        near(row["meanErrorPp"], value, 5e-7, f"exp2 MAE {name}")
    near(row["meanActual"], 0.44686, 5e-6, "exp2 observed rate")
    equal([len(files[f"step3/exp2-{d}.json"]["sizes"]) for d in ("clinc150", "wos")], [4, 3],
          "exp2 sizes")

    exp3a = files["step3/exp3a.json"]
    for c, value in ((2, 3.70560), (3, 2.67575), (5, 1.91889), (7, 1.57857), (10, 1.34784)):
        near(one(exp3a["summary"], representation="all", perClass=c)["meanErrorPp"], value, 5e-6,
             f"exp3a MAE {c}")
    near(one(exp3a["comparisons"], excluded="none")["mean"], 0.57105437, 5e-9, "exp3a primary")
    exp3b = files["step3/exp3b.json"]
    for c, value in ((10, 1.43181649), (20, 1.02752707), (40, 0.86702822)):
        near(one(exp3b["summary"], representation="all", perClass=c)["meanErrorPp"], value, 5e-9,
             f"exp3b MAE {c}")

    corpus = files["corpus/clinc150.json"]
    equal((corpus["rows"], len(corpus["domains"]), sum(len(d["intents"]) for d in corpus["domains"])),
          (22491, 10, 150), "CLINC150 corpus")
