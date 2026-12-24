/** Types of the JSON written by scripts/generate_data.py. Rates are 0-1, names ending in Pp are percentage points. */
export const REPRESENTATIONS = ["tfidf", "minilm", "bge", "qwen", "qwen4b"] as const;
export const COURSE_METRICS = ["pairwise", "nearest_neighbor", "vendi"] as const;
export const METRICS = [...COURSE_METRICS, "q2", "qinf"] as const;
export const PERCENTS = [10, 30, 50] as const;
export const ARRANGEMENTS = ["uniform", "3", "1"] as const;

export type Representation = (typeof REPRESENTATIONS)[number];
export type CourseMetric = (typeof COURSE_METRICS)[number];
export type Metric = (typeof METRICS)[number];
export type Percent = (typeof PERCENTS)[number];
export type Arrangement = (typeof ARRANGEMENTS)[number];
export type Kind = "raw" | "centered";
export type Direction = "increase" | "decrease" | "tie";
export type DatasetName = "clinc150" | "wos";
export type RepresentationOrAll = Representation | "all";
export type Family = "none" | "tfidf" | "minilm" | "bge" | "qwen";

/** Column-packed table. Decode with rows(). */
export interface Table<Row> { columns: (keyof Row & string)[]; rows: unknown[][] }
type By<T> = Record<Representation, T>;
/** [base][ratio] */
export type Grid = number[][];

export interface Interval { mean: number; low: number; high: number }
export interface Comparison extends Interval {
  excluded: Family; cells: number; verdict?: string; equivalent?: boolean;
}

export interface Manifest {
  schema: string;
  repository: string;
  sourceRevision: string;
  status: Record<string, { scored: boolean; independentCheck: "verified" | "pending"; record: string }>;
  runs: Record<string, { path: string; commit: string; startedUtc: string; stageCommits: Record<string, string> }>;
  datasets: Record<DatasetName, { rows: number; domains: number; classes: number }>;
  sources: Record<string, string>;
  files: Record<string, { bytes: number; sha256: string }>;
}

export interface Corpus {
  schema: string; rows: number; rowsInScope: number; source: string; revision: string;
  licence: { name: string; url: string; file: string; attribution: string; paper: string; changes: string };
  exampleRule: string;
  domains: { name: string; intents: { name: string; count: number; examples: { id: string; text: string }[] }[] }[];
}

export interface LevelSubset {
  id: string; experiment: "A" | "B"; level: number; n: number; repeat: number; seed: number;
  perIntent: number; intents: number[]; scores: number[][];
}
interface CourseKey { n: number; experiment: "A" | "B"; representation: Representation; metric: CourseMetric }
export interface LevelSummary extends CourseKey { level: number; count: number; mean: number; sd: number }
export interface CourseAB {
  schema: string; subsets: LevelSubset[]; summary: Table<LevelSummary>;
  spearman: Table<CourseKey & { rho: number | null; reason: string | null }>;
  cliffs: Table<CourseKey & { lower: number; higher: number; delta: number }>;
}
export interface CourseBase {
  id: string; n: number; repeat: number; seed: number; perIntent: number; intents: number[]; scores: number[][];
}
export interface CoursePair {
  id: string; base: number; n: number; percent: Percent; seed: number;
  /** [removed position, source position], both zero-based in the clean list. */
  replacements: [number, number][];
  /** [representation][metric]. delta is contaminated minus clean. */
  scores: number[][]; delta: number[][]; direction: Direction[][];
}
export interface CourseC {
  schema: string; bases: CourseBase[]; pairs: CoursePair[];
  totals: Record<CourseMetric, Record<Direction, number>>;
  summary: Table<{
    n: number; representation: Representation; metric: CourseMetric; percent: Percent; count: number;
    meanDelta: number; sdDelta: number; decrease: number; tie: number; increase: number;
  }>;
}
export interface IdLists { schema: string; offsets: Record<string, number>; ids: number[][] }

export interface Step1Scores {
  schema: string; representation: Representation; kind: Kind; metrics: Metric[]; percents: Percent[];
  /** clean[t][metric]; contaminated[arrangement][3t + ratio index][metric]. */
  clean: number[][]; contaminated: Record<Arrangement, number[][]>;
  /** One letter per pair (d, t, u), per metric. x marks a list identical to uniform. */
  p1Directions: Record<Arrangement, string[]>;
  p2Directions: Record<"3" | "1", string[]>;
}
export interface Step1Samples {
  schema: string; n: number; offsets: Record<string, number>;
  bases: { t: number; base: number; seed: number; intents: number[]; ids: number[] }[];
  records: { t: number; percent: Percent; seed: number; removed: number[][]; sources: number[][] }[];
}
interface Rated { count: number; rate: number | null; rateLow: number | null; rateHigh: number | null }
export interface P1Row extends Rated {
  n: number; percent: Percent; representation: Representation; kind: Kind; metric: Metric;
  arrangement: Arrangement; decrease: number; tie: number; increase: number;
  meanDelta: number; meanDeltaLow: number; meanDeltaHigh: number;
  meanRelativeChange: number; meanRelativeChangeLow: number; meanRelativeChangeHigh: number;
}
export interface P2Row extends Rated {
  n: number; percent: Percent; representation: Representation; kind: Kind; metric: Metric;
  arrangement: "3" | "1"; lower: number; tie: number; higher: number;
  meanDelta: number | null; meanDeltaLow: number | null; meanDeltaHigh: number | null;
}
export interface E4Row {
  percent: Percent; representation: Representation; kind: Kind; arrangement: Arrangement;
  count: number; increasePairwise: number; increaseQinf: number; increaseBoth: number;
  agreement: number; agreementLow: number; agreementHigh: number; chance: number;
  kappa: number | null; kappaReason: string | null; rho: number | null; rhoReason: string | null;
  ratioClean: number; ratioContaminated: number;
}
export interface Step1Stats {
  schema: string; p1: Table<P1Row>; p1Pooled: Table<Omit<P1Row, "n" | "percent">>;
  p2: Table<P2Row & { compared: boolean; reason: string | null; identicalPairs: number }>;
  e4: Table<E4Row & { n: number }>;
}

export interface Step2Bases {
  schema: string; validationPerClass: number; calibrationPerClass: number;
  bases: { t: number; seed: number; classes: [number, number][]; calibrationIds: number[] }[];
}
export interface Step2Predictions {
  schema: string; targetN: number; calibrationTexts: number; percents: Percent[];
  dW: By<number[]>; sPlus: By<number[]>; predicted: By<Grid>;
}
export interface Step2Baseline { schema: string; percents: Percent[]; bases: number; rates: By<number[]> }
export interface Step2Results { schema: string; percents: Percent[]; draws: number; increased: By<Grid>; tied: By<Grid> }
export interface ErrorSummary {
  representation: Representation; predictor: "formula" | "fixed"; count: number;
  q25: number; median: number; q75: number; p90: number; medianLow: number; medianHigh: number;
}
export interface Step2Stats {
  schema: string; primary: Table<Comparison>; errorSummary: Table<ErrorSummary>;
  rateDifference: Table<{
    representation: Representation; percent: string; wos: number; fixed: number;
    differencePp: number; lowPp: number; highPp: number;
  }>;
  p2: Table<Omit<P2Row, "n"> & { dataset: DatasetName }>;
  e4: Table<E4Row & { dataset: DatasetName }>;
  direction: Table<{
    dataset: DatasetName; representation: Representation; bases: number; ratio: number; pairs: number;
    agreement: number; agreementLow: number; agreementHigh: number;
  }>;
}

export type Method = "formula" | "A" | "B" | "C";
interface MethodSummary { representation: RepresentationOrAll; meanErrorPp: number; medianErrorPp: number; meanSignedPp: number; lowPp: number; highPp: number }
export interface Exp1 {
  schema: string; draws: number; percents: Percent[]; increased: By<Grid>; B: By<Grid>; C: By<Grid>;
  comparisons: Table<Comparison & { opponent: "A" | "B" | "C" }>;
  summary: Table<MethodSummary & { predictor: Method; formulaMinusPp: number }>;
}
export type ScalePredictor = "fixed" | "growing" | "known" | "fifty" | "carry" | "scaled_carry";
export interface Parameters { dW: By<number[]>; sPlus: By<number[]>; predicted: By<Grid> }
export interface ScaleSize {
  n: number; classesPerDomain: number; increased: By<Grid>; tied: By<Grid>;
  fixed: Parameters & { texts: number }; growing: Parameters & { texts: number };
  known: Parameters; scaledCarry: By<Grid>;
}
export interface Exp2 {
  schema: string; dataset: DatasetName; draws: number; percents: Percent[];
  bases: { t: number; seed: number; domains: (string | number)[]; classes: number[][] }[];
  sizes: ScaleSize[];
}
interface Overlap { dataset: DatasetName; n: number; mean: number; maximum: number; share: number; distinct: number; meanSharedDomains: number }
export interface ScaleSummary extends MethodSummary {
  dataset: DatasetName; n: number; predictor: ScalePredictor; meanPredicted: number; meanActual: number;
  fixedMinusPp: number; dW: number | null; dWRatio: number | null; sPlus: number | null; sPlusRatio: number | null;
}
export interface Exp2Stats {
  schema: string; bySize: Table<ScaleSummary>;
  comparisons: Table<Comparison & { dataset: DatasetName; n: number; setting: "fixed" | "growing"; opponent: "fifty" | "carry" | "scaled_carry" }>;
  domains: Table<{ domain: string; bases: number; mean: number }>;
  overlap: Table<Overlap>;
}
export interface CalibrationSummary extends MethodSummary { perClass: number; texts: number; minusReferencePp: number }
export interface CalibrationSize extends Parameters { perClass: number; texts: number }
export interface Exp3a {
  schema: string; sizes: CalibrationSize[]; comparisons: Table<Comparison>;
  summary: Table<CalibrationSummary & { minusBaselinePp: number; minusBaselineLowPp: number; minusBaselineHighPp: number }>;
}
export interface Exp3b {
  schema: string; draws: number; bases: { t: number; seed: number; classes: [number, number][] }[];
  /** WOS subdomains with at least 70 (Step 2) and 100 (3B) eligible abstracts. */
  eligibleSubdomains: { needs70: number; needs100: number };
  increased: By<Grid>; tied: By<Grid>; sizes: CalibrationSize[];
  overlap: Table<Overlap>; summary: Table<CalibrationSummary>;
}
export interface Explore {
  schema: string;
  e1: Table<{ kind: Kind; metric: Metric; count: number; increase: number; tie: number; decrease: number }>;
  e2: Table<{ n: number; representation: Representation; percent: Percent; identityGap: number; expectedDrop: number; simulatedDrop: number; maxAbsZ: number }>;
  e3: Table<{ formula: string; cells: number; meanErrorPp: number; maxErrorPp: number }>;
  e4: Table<{ kind: Kind; representation: RepresentationOrAll; count: number; agreement: number; agreementLow: number; agreementHigh: number; kappa: number | null; rho: number | null }>;
  e5: Table<{ reference: string; arrangement: string; metric: Metric; count: number; increase: number; tie: number; decrease: number }>;
  e5Selection: Table<{ method: string; representation: string; count: number; mean: number; min: number; max: number }>;
  e6: Table<{ representation: RepresentationOrAll; predictor: string; count: number; medianPp: number; p90Pp: number }>;
  e7: Table<{ kind: string; draws: number; pairs: number; observed: number; mean: number; low: number; high: number }>;
  e8: Table<{ domain: number; subdomains: number; eligible: number; qualifying: number }>;
  e9: Table<{ representation: Representation; dimension: number; count: number; increaseFrozen: number; increaseFp32: number; same: number }>;
}

/** Every published file with its type and the schema version the site understands. */
export interface Files {
  "manifest.json": Manifest;
  "corpus/clinc150.json": Corpus;
  "course/ab.json": CourseAB;
  "course/c.json": CourseC;
  "step1/stats.json": Step1Stats;
  "step2/bases.json": Step2Bases;
  "step2/predictions.json": Step2Predictions;
  "step2/baseline.json": Step2Baseline;
  "step2/results.json": Step2Results;
  "step2/stats.json": Step2Stats;
  "step3/exp1.json": Exp1;
  "step3/exp2-stats.json": Exp2Stats;
  "step3/exp3a.json": Exp3a;
  "step3/exp3b.json": Exp3b;
  "explore.json": Explore;
  [ids: `course/c-ids-${number}.json`]: IdLists;
  [samples: `step1/samples-${number}.json`]: Step1Samples;
  [scores: `step1/scores-${string}.json`]: Step1Scores;
  "step3/exp2-clinc150.json": Exp2;
  "step3/exp2-wos.json": Exp2;
}

export const SCHEMAS: [RegExp, string][] = [
  [/^manifest/, "manifest@1"], [/^corpus/, "corpus@1"], [/^course\/ab/, "course-ab@1"],
  [/^course\/c-ids/, "clinc-ids@1"], [/^course\/c\./, "course-c@1"],
  [/^step1\/stats/, "step1-stats@1"], [/^step1\/samples/, "step1-samples@1"],
  [/^step1\/scores/, "step1-scores@1"], [/^step2\/bases/, "step2-bases@1"],
  [/^step2\/predictions/, "step2-predictions@1"], [/^step2\/baseline/, "step2-baseline@1"],
  [/^step2\/results/, "step2-results@1"], [/^step2\/stats/, "step2-stats@1"],
  [/^step3\/exp1/, "step3-exp1@1"], [/^step3\/exp2-stats/, "step3-exp2-stats@1"],
  [/^step3\/exp2-/, "step3-exp2@1"], [/^step3\/exp3a/, "step3-exp3a@1"],
  [/^step3\/exp3b/, "step3-exp3b@1"], [/^explore/, "explore@1"],
];
