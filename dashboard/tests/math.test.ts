import { describe, expect, it } from "vitest";
import { cosineDistance, scoreCircle, stacks, vendi } from "../src/math/circle";
import { clampPoint, eigenvalues, scorePlane, singles, type Point } from "../src/math/plane";
import { expectedChange, normalCdf, reversalRate } from "../src/math/formula";
import { REPRESENTATIONS, PERCENTS } from "../src/data/contracts";
import { REVERSAL_AFTER, REVERSAL_BEFORE } from "../src/experiments/reversalExample";
import { file } from "./files";

describe("circle scores", () => {
  it("matches hand-computed orthogonal and opposite vectors", () => {
    const right = scoreCircle([0, 90]);
    expect(right.pairwise).toBeCloseTo(1, 12);
    expect(right.nearest).toBeCloseTo(1, 12);
    expect(right.vendi).toBeCloseTo(2, 12);
    const opposite = scoreCircle([0, 180]);
    expect(opposite.pairwise).toBeCloseTo(2, 12);
    expect(opposite.vendi).toBeCloseTo(1, 12); // x and -x span one direction
  });

  it("gives identical vectors zero distance and one effective item", () => {
    const same = scoreCircle([33, 33, 33]);
    expect([same.pairwise, same.nearest]).toEqual([0, 0]);
    expect(same.vendi).toBeCloseTo(1, 12);
    expect(cosineDistance(12.3, 12.3)).toBe(0);
  });

  it("links a duplicate to its copy, never to itself", () => {
    const { links } = scoreCircle([0, 40, 40, 100]);
    expect(links.map((link) => [link.from, link.to])).toEqual([[0, 1], [1, 2], [2, 1], [3, 1]]);
    expect(links[1]?.distance).toBe(0);
  });

  it("agrees with a general eigenvalue solver on K/n", () => {
    const angles = [-70, -25, -3, 14, 60, 60, 121];
    const n = angles.length;
    const gram = angles.map((a) => angles.map((b) => Math.cos(((a - b) * Math.PI) / 180) / n));
    const values = eigenvalues(gram);
    const scores = scoreCircle(angles);
    expect(scores.spectrum[0]).toBeCloseTo(values[0] as number, 12);
    expect(scores.spectrum[1]).toBeCloseTo(values[1] as number, 12);
    expect(Math.abs(values[2] as number)).toBeLessThan(1e-12);
    expect(scores.vendi).toBeLessThanOrEqual(2);
  });

  it("orders Vendi scores by q and rejects invalid spectra", () => {
    const p = [0.6, 0.3, 0.1];
    expect(vendi([0.25, 0.25, 0.25, 0.25], 1)).toBeCloseTo(4, 12);
    expect(vendi(p, 2)).toBeCloseTo(1 / 0.46, 12);
    expect(vendi(p, Infinity)).toBeCloseTo(1 / 0.6, 12);
    expect(vendi(p, 1)).toBeGreaterThan(vendi(p, 2));
    expect(vendi([1, -1e-12], 1)).toBe(1);
    expect(() => vendi([1, -0.1], 1)).toThrow(RangeError);
    expect(() => scoreCircle([1])).toThrow(RangeError);
  });

  it("stacks copies", () => {
    expect(stacks([5, 9, 5])).toEqual([{ angle: 5, members: [0, 2] }, { angle: 9, members: [1] }]);
  });
});

describe("plane sketch", () => {
  it("finds eigenvalues of known matrices", () => {
    eigenvalues([[2, 1, 0], [1, 2, 0], [0, 0, 5]]).forEach((value, i) => expect(value).toBeCloseTo([5, 3, 1][i]!, 12));
    // An n x n matrix of ones over n has one eigenvalue 1 and the rest 0.
    const ones = eigenvalues(Array.from({ length: 8 }, () => Array<number>(8).fill(1 / 8)));
    expect(ones[0]).toBeCloseTo(1, 12);
    expect(Math.max(...ones.slice(1).map(Math.abs))).toBeLessThan(1e-12);
  });

  it("scores a 3-4-5 triangle by hand", () => {
    const scores = scorePlane([[0, 0], [120, 0], [120, 160]]); // sides 120, 160, 200 in units of 200
    expect(scores.pairwise).toBeCloseTo((0.6 + 0.8 + 1) / 3, 12);
    expect(scores.nearest).toBeCloseTo((0.6 + 0.6 + 0.8) / 3, 12);
    expect(scores.neighbors).toEqual([1, 0, 1]);
    expect(scores.spectrum.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 12);
  });

  it("counts copies as one effective item and far points as distinct", () => {
    const same = scorePlane([[50, 50], [50, 50], [50, 50]]);
    expect([same.pairwise, same.nearest]).toEqual([0, 0]);
    expect(same.vendi).toBeCloseTo(1, 10);
    expect(scorePlane([[0, 0], [1e5, 0], [0, 1e5], [1e5, 1e5]]).vendi).toBeCloseTo(4, 10);
    const pairs: Point[] = [[0, 0], [0, 0], [1e5, 0], [1e5, 0]];
    expect(scorePlane(pairs).vendi).toBeCloseTo(2, 10);
    expect(scorePlane(pairs).nearest).toBe(0);
    expect(singles([[1, 1], [2, 2], [1, 1]])).toEqual([1]);
    expect(clampPoint([-5, 900])).toEqual([22, 398]);
    expect(() => scorePlane([[0, 0]])).toThrow(RangeError);
  });
});

describe("the reversal example", () => {
  it("raises pairwise distance and lowers nearest neighbour distance", () => {
    expect(REVERSAL_BEFORE).toEqual([-25, -15, -5, 5, 15, 65]);
    expect([...REVERSAL_AFTER].sort((a, b) => a - b)).toEqual([-25, -15, 5, 15, 65, 65]);
    const [before, after] = [scoreCircle(REVERSAL_BEFORE), scoreCircle(REVERSAL_AFTER)];
    expect(after.pairwise).toBeGreaterThan(before.pairwise);
    expect(after.nearest).toBeLessThan(before.nearest);
  });
});

describe("formula", () => {
  it("computes the normal CDF", () => {
    expect(normalCdf(0)).toBe(0.5);
    expect(normalCdf(1.959963984540054)).toBeCloseTo(0.975, 14);
    expect(normalCdf(-3)).toBeCloseTo(0.0013498980316300933, 14);
    expect(normalCdf(-6) / 9.865876450376946e-10).toBeCloseTo(1, 10);
    expect(normalCdf(3.9999) - normalCdf(4.0001)).toBeLessThan(0);
    expect([normalCdf(50), normalCdf(-50)]).toEqual([1, 0]);
  });

  it("reproduces every published Step 2 prediction", () => {
    const stored = file("step2/predictions.json");
    for (const name of REPRESENTATIONS) stored.predicted[name].forEach((row, t) => row.forEach((value, j) => {
      const rate = reversalRate({
        n: 600, r: (PERCENTS[j] as number) / 100, dW: stored.dW[name][t] as number, sPlus: stored.sPlus[name][t] as number,
      });
      expect(Math.abs((rate as number) - value)).toBeLessThan(1e-12);
    }));
  });

  it("falls with r, tends to 50% with n, and never calls r = 0 fifty percent", () => {
    const at = (n: number, r: number) => reversalRate({ n, r, dW: 0.42, sPlus: 0.027 }) as number;
    expect(at(600, 0.1)).toBeGreaterThan(at(600, 0.5));
    expect(at(600, 0.1)).toBeLessThan(at(4500, 0.1));
    expect(at(1e12, 0.5)).toBeCloseTo(0.5, 4);
    expect(at(4500, 0.1)).toBeLessThan(0.5);
    expect(reversalRate({ n: 600, r: 0, dW: 0.4, sPlus: 0.02 })).toBeNull();
    expect(expectedChange({ n: 601, r: 0.5, dW: 0.3, sPlus: 0.02 })).toBeCloseTo(-0.0005, 15);
    for (const bad of [{ n: 1 }, { r: 1.2 }, { sPlus: 0 }, { dW: NaN }]) {
      expect(() => reversalRate({ n: 600, r: 0.1, dW: 0.4, sPlus: 0.02, ...bad })).toThrow(RangeError);
    }
  });
});
