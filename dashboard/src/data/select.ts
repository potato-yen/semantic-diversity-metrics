/** Pure selectors. Pages never compute statistics inline. */
import {
  COURSE_METRICS, METRICS, PERCENTS, REPRESENTATIONS,
  type Arrangement, type CourseMetric, type Direction, type Exp2, type Family, type Grid, type Metric,
  type Percent, type Representation, type RepresentationOrAll, type ScalePredictor, type Step1Scores, type Table,
} from "./contracts";

const decoded = new WeakMap<object, unknown[]>();

/** Decode a packed table into objects once. */
export function rows<Row>(table: Table<Row>): Row[] {
  let result = decoded.get(table) as Row[] | undefined;
  if (!result) {
    result = table.rows.map((row) => {
      if (row.length !== table.columns.length) throw new Error("Table row and columns differ in length");
      return Object.fromEntries(table.columns.map((name, i) => [name, row[i]])) as Row;
    });
    decoded.set(table, result);
  }
  return result;
}

/** The single row that matches, or an error. A silent miss would hide a wrong join. */
export function one<Row extends object>(table: Table<Row>, where: Partial<Row>): Row {
  const found = rows(table).filter((row) =>
    Object.entries(where).every(([key, value]) => row[key as keyof Row] === value));
  if (found.length !== 1) throw new Error(`Expected one row for ${JSON.stringify(where)}, found ${found.length}`);
  return found[0] as Row;
}

export const PAIR_ATOL = 1e-10;
export const PAIR_RTOL = 1e-8;

/** Study rule: the tolerance follows the reference score. */
export function directionOf(reference: number, compared: number): Direction {
  const tolerance = PAIR_ATOL + PAIR_RTOL * Math.abs(reference);
  const delta = compared - reference;
  return delta > tolerance ? "increase" : delta < -tolerance ? "decrease" : "tie";
}

export const repIndex = (name: Representation) => REPRESENTATIONS.indexOf(name);
export const courseMetricIndex = (name: CourseMetric) => COURSE_METRICS.indexOf(name);
export const metricIndex = (name: Metric) => METRICS.indexOf(name);
export const percentIndex = (percent: Percent) => PERCENTS.indexOf(percent);

export type Tally = Record<Direction, number> & { count: number };
export function tally(directions: Iterable<Direction>): Tally {
  const result: Tally = { increase: 0, tie: 0, decrease: 0, count: 0 };
  for (const direction of directions) {
    result[direction] += 1;
    result.count += 1;
  }
  return result;
}

export function mean(values: readonly number[]): number | null {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

/** Integer CLINC150 IDs are the split offset plus the row index. */
export function decodeId(value: number, offsets: Record<string, number>): string {
  const split = Object.entries(offsets).sort((a, b) => b[1] - a[1]).find(([, start]) => value >= start);
  if (!split || !Number.isInteger(value)) throw new Error(`Unknown sentence ID ${value}`);
  return `${split[0]}:${String(value - split[1]).padStart(5, "0")}`;
}
export const wosId = (value: number) => `wos-${String(value).padStart(5, "0")}`;

/* Step 1 pairs. t runs over 200 bases: 0-99 have n=300 and 100-199 have n=600. */
export const STEP1_SIZES = [300, 600] as const;
export type SizeFilter = "all" | (typeof STEP1_SIZES)[number];
export type PercentFilter = "all" | Percent;
export interface PairKey { id: string; t: number; n: number; base: number; percent: Percent; index: number }

export const STEP1_PAIRS: PairKey[] = Array.from({ length: 600 }, (_, index) => {
  const t = Math.floor(index / 3);
  const percent = PERCENTS[index % 3] as Percent;
  const n = t < 100 ? 300 : 600;
  return { id: `t${t}/${percent}`, t, n, base: t % 100, percent, index };
});

export function filterPairs(n: SizeFilter, percent: PercentFilter): PairKey[] {
  return STEP1_PAIRS.filter((pair) => (n === "all" || pair.n === n) && (percent === "all" || pair.percent === percent));
}

/** At n=300 and 10% there are only three replacements per intent, so three sources is the uniform list. */
export const identicalToUniform = (pair: PairKey, arrangement: Arrangement) =>
  arrangement === "3" && pair.n === 300 && pair.percent === 10;

const LETTERS: Record<string, Direction> = { d: "decrease", t: "tie", u: "increase" };
export interface PairRecord extends PairKey { reference: number; compared: number; delta: number; direction: Direction }

function stored(letter: string | undefined, pair: PairKey): Direction {
  const direction = letter === undefined ? undefined : LETTERS[letter];
  if (!direction) throw new Error(`No comparison is stored for ${pair.id}`);
  return direction;
}
/** P1: contaminated minus clean. */
export function p1Record(scores: Step1Scores, pair: PairKey, arrangement: Arrangement, metric: Metric): PairRecord {
  const m = metricIndex(metric);
  const reference = scores.clean[pair.t]?.[m] as number;
  const compared = scores.contaminated[arrangement][pair.index]?.[m] as number;
  const direction = stored(scores.p1Directions[arrangement][m]?.[pair.index], pair);
  return { ...pair, reference, compared, delta: compared - reference, direction };
}
/** P2: concentrated minus uniform. */
export function p2Record(scores: Step1Scores, pair: PairKey, arrangement: "3" | "1", metric: Metric): PairRecord {
  const m = metricIndex(metric);
  const reference = scores.contaminated.uniform[pair.index]?.[m] as number;
  const compared = scores.contaminated[arrangement][pair.index]?.[m] as number;
  const direction = stored(scores.p2Directions[arrangement][m]?.[pair.index], pair);
  return { ...pair, reference, compared, delta: compared - reference, direction };
}

/* Prediction errors. Inputs are probabilities, results are percentage points. */
export const errorPp = (predicted: number, actual: number) => Math.abs(predicted - actual) * 100;
export const FAMILY_MEMBERS: Record<Family, readonly Representation[]> = {
  none: [], tfidf: ["tfidf"], minilm: ["minilm"], bge: ["bge"], qwen: ["qwen", "qwen4b"],
};
export const FAMILIES = Object.keys(FAMILY_MEMBERS) as Family[];
export const members = (name: RepresentationOrAll): readonly Representation[] => (name === "all" ? REPRESENTATIONS : [name]);

export interface PredictionCell { representation: Representation; t: number; percent: Percent; predicted: number; actual: number }
export function predictionCells(
  predicted: Record<Representation, Grid>, increased: Record<Representation, Grid>, draws: number, name: RepresentationOrAll,
): PredictionCell[] {
  return members(name).flatMap((representation) => predicted[representation].flatMap((row, t) =>
    row.map((value, j) => ({
      representation, t, percent: PERCENTS[j] as Percent, predicted: value,
      actual: (increased[representation][t]?.[j] as number) / draws,
    }))));
}

/** Mean paired error difference (first minus second) of each base, over ratios and representations. */
export function perBaseDifference(
  first: Record<Representation, Grid>, second: Record<Representation, Grid>,
  increased: Record<Representation, Grid>, draws: number, name: RepresentationOrAll,
): number[] {
  return Array.from({ length: 100 }, (_, t) => mean(members(name).flatMap((rep) => PERCENTS.map((_p, j) => {
    const actual = (increased[rep][t]?.[j] as number) / draws;
    return errorPp(first[rep][t]?.[j] as number, actual) - errorPp(second[rep][t]?.[j] as number, actual);
  }))) as number);
}
/** Turn simulation counts into a rate grid. */
export function rateGrid(increased: Record<Representation, Grid>, draws: number): Record<Representation, Grid> {
  return Object.fromEntries(REPRESENTATIONS.map((name) => [name, increased[name].map((row) => row.map((k) => k / draws))])) as Record<Representation, Grid>;
}

export const averageGrid = (grid: Record<Representation, Grid>, name: RepresentationOrAll, percent: PercentFilter): number =>
  mean(members(name).flatMap((rep) => grid[rep].flatMap((row) => (percent === "all" ? row : [row[percentIndex(percent)] as number])))) as number;

/** Share of values at or below each value, for a cumulative curve. */
export function cumulative(values: readonly number[]): { x: number; y: number }[] {
  const sorted = [...values].sort((a, b) => a - b);
  return [{ x: 0, y: 0 }, ...sorted.map((x, i) => ({ x, y: (i + 1) / sorted.length }))];
}

/* Experiment 2 */
export interface ScaleFilter { representation: RepresentationOrAll; percent: PercentFilter; t: number | "all" }
export interface ScalePoint { n: number; predicted: number; actual: number; errorPp: number }
/** Mean prediction, observation and absolute error at every size for one predictor. */
export function scalePoints(data: Exp2, predictor: ScalePredictor, { representation, percent, t }: ScaleFilter): ScalePoint[] {
  const first = data.sizes[0];
  if (!first) throw new Error("Experiment 2 has no sizes");
  return data.sizes.map((size) => {
    const guess = (rep: Representation, base: number, j: number): number => {
      switch (predictor) {
        case "fifty": return 0.5;
        case "carry": return (first.increased[rep][base]?.[j] as number) / data.draws;
        case "scaled_carry": return size.scaledCarry[rep][base]?.[j] as number;
        default: return size[predictor].predicted[rep][base]?.[j] as number;
      }
    };
    const cells = members(representation).flatMap((rep) =>
      (t === "all" ? data.bases.map((base) => base.t) : [t]).flatMap((base) =>
        (percent === "all" ? PERCENTS.map((_, j) => j) : [percentIndex(percent)]).map((j) => ({
          predicted: guess(rep, base, j), actual: (size.increased[rep][base]?.[j] as number) / data.draws,
        }))));
    return {
      n: size.n, predicted: mean(cells.map((c) => c.predicted)) as number, actual: mean(cells.map((c) => c.actual)) as number,
      errorPp: mean(cells.map((c) => errorPp(c.predicted, c.actual))) as number,
    };
  });
}
