import { describe, expect, it } from "vitest";
import {
  ARRANGEMENTS, COURSE_METRICS, METRICS, PERCENTS, REPRESENTATIONS, SCHEMAS, type Direction,
} from "../src/data/contracts";
import {
  decodeId, directionOf, errorPp, FAMILY_MEMBERS, filterPairs, identicalToUniform, mean, one, p1Record, p2Record,
  perBaseDifference, predictionCells, rateGrid, rows, tally,
} from "../src/data/select";
import { run, startRun } from "../src/runner/runner";
import { file } from "./files";

const near = (a: number, b: number, digits = 9) => expect(a).toBeCloseTo(b, digits);

describe("files", () => {
  it("declare the schema the site expects", () => {
    const manifest = file("manifest.json");
    for (const path of ["manifest.json", ...Object.keys(manifest.files)]) {
      const data = file(path as "manifest.json");
      expect(SCHEMAS.find(([pattern]) => pattern.test(path))?.[1], path).toBe(data.schema);
    }
  });

  it("mark only the unfinished independent checks as pending", () => {
    const { status } = file("manifest.json");
    expect(Object.values(status).every((entry) => entry.scored)).toBe(true);
    expect(Object.keys(status).filter((key) => status[key]?.independentCheck === "pending")).toEqual(["exp2", "exp3b"]);
  });
});

describe("course", () => {
  const c = file("course/c.json");
  const ab = file("course/ab.json");

  it("stores contaminated minus clean with the study's direction rule", () => {
    for (const pair of c.pairs) {
      const base = c.bases[pair.base]!;
      expect([base.n, base.repeat]).toEqual([pair.n, Number(pair.id.split("-").at(-1))]);
      expect(pair.replacements).toHaveLength((pair.n * pair.percent) / 100);
      pair.scores.forEach((row, r) => row.forEach((score, m) => {
        const clean = base.scores[r]![m]!;
        expect(pair.delta[r]![m]).toBe(score - clean);
        expect(pair.direction[r]![m]).toBe(directionOf(clean, score));
      }));
    }
  });

  it("reaches the formal totals after revealing everything", () => {
    const all = run(startRun(c.pairs.map((pair) => pair.id)), { type: "revealAll" });
    const byId = new Map(c.pairs.map((pair) => [pair.id, pair]));
    COURSE_METRICS.forEach((metric, m) => {
      const found = tally(all.revealed.flatMap((id) => REPRESENTATIONS.map((_, r) => byId.get(id)!.direction[r]![m]!)));
      expect(found).toEqual({ ...c.totals[metric], count: 900 });
    });
    expect(c.totals.pairwise.increase).toBe(325);
  });

  it("treats A and B as independent subsets whose means match the summary", () => {
    expect(ab.subsets).toHaveLength(540);
    for (const row of rows(ab.summary)) {
      const group = ab.subsets.filter((s) => s.experiment === row.experiment && s.level === row.level && s.n === row.n);
      expect(group).toHaveLength(30);
      const r = REPRESENTATIONS.indexOf(row.representation), m = COURSE_METRICS.indexOf(row.metric);
      near(mean(group.map((s) => s.scores[r]![m]!))!, row.mean, 10);
    }
    expect(rows(ab.spearman).filter((r) => r.experiment === "A").every((r) => r.rho! > 0.999)).toBe(true);
    expect("direction" in ab.subsets[0]!).toBe(false);
  });
});

describe("step 1", () => {
  const stats = file("step1/stats.json");
  const letters = { decrease: "decrease", tie: "tie", increase: "increase" } as const;

  it.each(REPRESENTATIONS)("%s pairs rebuild the stored P1 and P2 tables", (name) => {
    for (const kind of ["raw", "centered"] as const) {
      const scores = file(`step1/scores-${name}-${kind}.json`);
      for (const metric of METRICS) for (const arrangement of ARRANGEMENTS) {
        for (const n of [300, 600] as const) for (const percent of PERCENTS) {
          const pairs = filterPairs(n, percent);
          const p1 = pairs.map((pair) => p1Record(scores, pair, arrangement, metric));
          p1.forEach((r) => expect(r.direction).toBe(directionOf(r.reference, r.compared)));
          const row = one(stats.p1, { n, percent, representation: name, kind, metric, arrangement });
          expect(tally(p1.map((r) => letters[r.direction]))).toEqual(
            { decrease: row.decrease, tie: row.tie, increase: row.increase, count: 100 });
          expect(Math.abs(mean(p1.map((r) => r.delta))! - row.meanDelta)).toBeLessThan(1e-9 + 1e-8 * Math.abs(row.meanDelta));
          if (arrangement === "uniform") continue;
          const valid = pairs.filter((pair) => !identicalToUniform(pair, arrangement));
          const p2 = one(stats.p2, { n, percent, representation: name, kind, metric, arrangement });
          expect(p2.count).toBe(valid.length);
          expect(p2.compared).toBe(valid.length > 0);
          const found = tally(valid.map((pair) => p2Record(scores, pair, arrangement, metric).direction));
          expect([found.increase, found.tie, found.decrease]).toEqual([p2.higher, p2.tie, p2.lower]);
        }
      }
    }
  });

  it("pools 600 uniform pairs and refuses comparisons that do not exist", () => {
    const scores = file("step1/scores-minilm-raw.json");
    const all = filterPairs("all", "all");
    const found = tally(all.map((pair) => p1Record(scores, pair, "uniform", "pairwise").direction));
    const row = one(stats.p1Pooled, { representation: "minilm", kind: "raw", metric: "pairwise" });
    expect([found.increase, found.count]).toEqual([row.increase, row.count]);
    expect([found.increase, found.count]).toEqual([224, 600]);
    expect(all.filter((pair) => !identicalToUniform(pair, "3"))).toHaveLength(500);
    expect(() => p2Record(scores, filterPairs(300, 10)[0]!, "3", "pairwise")).toThrow(/No comparison/);
  });

  it("lists replacements that fit each base", () => {
    for (const n of [300, 600] as const) {
      const samples = file(`step1/samples-${n}.json`);
      for (const record of samples.records) record.removed.forEach((removed, c) => {
        expect(removed).toHaveLength((n / 10) * (record.percent / 100));
        expect(removed.some((p) => record.sources[c]!.includes(p))).toBe(false);
      });
      expect(decodeId(samples.bases[0]!.ids[0]!, samples.offsets)).toMatch(/^(train|val|test):\d{5}$/);
    }
    expect(decodeId(18000, { train: 0, val: 15000, test: 18000 })).toBe("test:00000");
  });
});

describe("prediction errors", () => {
  const predictions = file("step2/predictions.json");
  const results = file("step2/results.json");
  const baseline = file("step2/baseline.json");
  const repeat = Object.fromEntries(REPRESENTATIONS.map((r) => [r, Array.from({ length: 100 }, () => baseline.rates[r])])) as typeof predictions.predicted;
  const mae = (guess: typeof repeat, increased: typeof repeat, name: "all" | "tfidf" = "all") =>
    mean(predictionCells(guess, increased, 10_000, name).map((cell) => errorPp(cell.predicted, cell.actual)))!;

  it("rebuilds Step 2 errors and the primary comparison in percentage points", () => {
    near(mae(predictions.predicted, results.increased), 1.34784, 5);
    near(mae(repeat, results.increased), 9.19105, 5);
    const stats = file("step2/stats.json");
    near(mean(perBaseDifference(predictions.predicted, repeat, results.increased, 10_000, "all"))!,
      one(stats.primary, { excluded: "none" }).mean);
    expect(FAMILY_MEMBERS.qwen).toHaveLength(2);
  });

  it("rebuilds Experiment 1, 3A and 3B summaries", () => {
    const exp1 = file("step3/exp1.json");
    const grids = { formula: predictions.predicted, A: rateGrid(exp1.increased, exp1.draws), B: exp1.B, C: exp1.C };
    for (const [key, grid] of Object.entries(grids)) {
      near(mae(grid, results.increased), one(exp1.summary, { representation: "all", predictor: key as "A" }).meanErrorPp);
    }
    const exp3a = file("step3/exp3a.json");
    const exp3b = file("step3/exp3b.json");
    expect(exp3a.sizes.map((s) => s.texts)).toEqual([20, 30, 50, 70, 100]);
    expect(exp3b.sizes.map((s) => s.texts)).toEqual([100, 200, 400]);
    exp3a.sizes.forEach((s) => near(mae(s.predicted, results.increased), one(exp3a.summary, { representation: "all", perClass: s.perClass }).meanErrorPp));
    exp3b.sizes.forEach((s) => near(mae(s.predicted, exp3b.increased), one(exp3b.summary, { representation: "all", perClass: s.perClass }).meanErrorPp));
    // 3A reuses Step 2, 3B is a different split: equal text counts must not share numbers.
    expect(exp3a.sizes.at(-1)!.predicted).toEqual(predictions.predicted);
    expect(exp3b.sizes[0]!.predicted.tfidf).not.toEqual(exp3a.sizes.at(-1)!.predicted.tfidf);
  });

  it("rebuilds Experiment 2 for each dataset and size", () => {
    const stats = file("step3/exp2-stats.json");
    for (const [dataset, sizes] of [["clinc150", [600, 1200, 2400, 4500]], ["wos", [600, 1200, 2400]]] as const) {
      const data = file(`step3/exp2-${dataset}.json`);
      expect(data.sizes.map((s) => s.n)).toEqual(sizes);
      for (const size of data.sizes) {
        expect(size.fixed.texts).toBe(100);
        expect(size.growing.texts).toBe(50 * size.classesPerDomain);
        const start = rateGrid(data.sizes[0]!.increased, data.draws);
        for (const [predictor, grid] of [["fixed", size.fixed.predicted], ["growing", size.growing.predicted],
          ["known", size.known.predicted], ["carry", start], ["scaled_carry", size.scaledCarry]] as const) {
          near(mae(grid, size.increased), one(stats.bySize, { dataset, n: size.n, representation: "all", predictor }).meanErrorPp, 8);
        }
      }
    }
    const primary = one(stats.comparisons, { dataset: "clinc150", n: 4500, setting: "fixed", opponent: "fifty", excluded: "none" });
    near(primary.mean, -4.29291126, 7);
    expect(rows(stats.comparisons).filter((r) => r.dataset === "clinc150" && r.n === 4500 && r.setting === "fixed" && r.opponent === "fifty").every((r) => r.high < 0)).toBe(true);
  });
});

describe("table helpers", () => {
  it("never guess a missing or ambiguous row", () => {
    const table = { columns: ["a", "b"] as ("a" | "b")[], rows: [[1, 2], [1, 3]] };
    expect(() => one<{ a: number; b: number }>(table, { a: 1 })).toThrow(/found 2/);
    expect(() => one<{ a: number; b: number }>(table, { a: 9 })).toThrow(/found 0/);
    expect(() => rows({ columns: ["a"] as "a"[], rows: [[1, 2]] })).toThrow(/differ/);
  });
  it("applies the tolerance at its edge", () => {
    const expected: [number, number, Direction][] = [[0, 1e-10, "tie"], [0, 1.1e-10, "increase"], [1, 1 - 1.02e-8, "decrease"]];
    for (const [a, b, direction] of expected) expect(directionOf(a, b)).toBe(direction);
  });
});
