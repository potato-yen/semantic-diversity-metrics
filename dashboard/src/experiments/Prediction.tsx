import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Legend, linear, markPath, Plot, XAxis } from "../components/chart";
import { Load, Segmented, Select } from "../components/controls";
import { DotBlock } from "../components/DotBlock";
import { count, fixed, interval, percent as pct, pp, signedPp } from "../components/format";
import { Dw, Inline, ReversalFormula, Splus } from "../components/Math";
import { CheckStatus, Commit, DataTable, Details, Figure, Note, PageHead, Section, Sources } from "../components/page";
import { DirectionBar, Forest, LineChart, RateTable, Scatter } from "../components/plots";
import { METRICS, PERCENTS, REPRESENTATIONS, type DatasetName, type Percent, type Representation, type RepresentationOrAll, type Step2Baseline, type Step2Bases, type Step2Predictions, type Step2Results, type Step2Stats } from "../data/contracts";
import { useData } from "../data/load";
import { averageGrid, cumulative, errorPp, mean, one, percentIndex, predictionCells, rateGrid, rows, wosId } from "../data/select";
import { datasetName, excludedName, metricShort, REPRESENTATION_NAMES, representationName } from "../i18n/labels";
import { useT } from "../i18n/locale";

/** Prediction, observation and baseline on one 0-50% line, added as they are revealed. */
function RateLine({ predicted, actual, baseline }: { predicted?: number | undefined; actual?: number | undefined; baseline?: number | undefined }) {
  const t = useT();
  const marks = [
    { name: t("formula", "公式"), value: predicted, shape: "diamond" as const, tone: "ink", y: 26 },
    { name: t("observed", "實測"), value: actual, shape: "dot" as const, tone: "ink", y: 56 },
    { name: t("CLINC150 baseline", "CLINC150 基準"), value: baseline, shape: "ring" as const, tone: "gray", y: 86 },
  ].filter((mark) => mark.value !== undefined);
  return (
    <Plot label={marks.map((mark) => `${mark.name}: ${pct(mark.value as number)}`).join("; ") || t("Nothing revealed yet", "尚未揭曉")} height={146} margin={{ left: 10, right: 10, top: 6, bottom: 40 }}>
      {(box) => {
        const x = linear([0, 0.5], [box.left, box.right]);
        return (
          <>
            <XAxis box={box} scale={x} format={(v) => pct(v, 0)} title={t("reversals in 10,000 replacements", "10,000 次替換的反轉率")} />
            {marks.map((mark) => {
              const at = x(mark.value as number), flip = at > box.width * 0.55;
              return (
                <g key={mark.name} className={`tone-${mark.tone}`}>
                  <line className="stroke thin" x1={at} x2={at} y1={mark.y} y2={box.bottom} />
                  <path className={mark.shape === "ring" ? "stroke open" : "fill"} d={markPath(mark.shape, at, mark.y, 5)} />
                  <text className="over" x={at + (flip ? -11 : 11)} y={mark.y} dy="0.34em" textAnchor={flip ? "end" : "start"}>{mark.name} {pct(mark.value as number)}</text>
                </g>
              );
            })}
          </>
        );
      }}
    </Plot>
  );
}

type Stage = 0 | 1 | 2;
function PredictionDesk({ bases, predictions }: { bases: Step2Bases; predictions: Step2Predictions }) {
  const t = useT();
  const [base, setBase] = useState(0);
  const [representation, setRepresentation] = useState<Representation>("minilm");
  const [percent, setPercent] = useState<Percent>(30);
  const key = `${base}/${representation}/${percent}`;
  const [progress, setProgress] = useState<{ key: string; stage: Stage }>({ key, stage: 0 });
  // Any other selection starts covered again, so an old answer can never sit under a new question.
  const stage: Stage = progress.key === key ? progress.stage : 0;
  // The desk receives the observed counts only when the reader asks for them. The full results below read
  // the same file on their own; nothing observed ever enters the prediction shown here.
  const results = useData(stage === 2 ? "step2/results.json" : null);
  const baseline = useData(stage === 2 ? "step2/baseline.json" : null);
  const manifest = useData("manifest.json");
  const j = percentIndex(percent);
  const info = bases.bases[base];
  if (!info) throw new Error(`Unknown base ${base}`);
  const dW = predictions.dW[representation][base] as number, sPlus = predictions.sPlus[representation][base] as number;
  const predicted = predictions.predicted[representation][base]?.[j] as number;
  const observed = results.status === "ready" ? results.data : null;
  const increased = observed?.increased[representation][base]?.[j], tied = observed?.tied[representation][base]?.[j];
  const actual = observed && increased !== undefined ? increased / observed.draws : undefined;
  const fixedRate = baseline.status === "ready" ? baseline.data.rates[representation][j] : undefined;
  return (
    <>
      <div className="controls">
        <Select label={t("WOS base", "WOS 基底")} value={base} onChange={setBase} options={bases.bases.map((b) => ({ value: b.t, label: `t = ${b.t}` }))} />
        <Select label={t("Representation", "文字表示")} value={representation} onChange={setRepresentation} options={REPRESENTATIONS.map((value) => ({ value, label: REPRESENTATION_NAMES[value] }))} />
        <Segmented label={t("Replaced", "替換比例")} value={percent} onChange={setPercent} options={PERCENTS.map((value) => ({ value, label: `${value}%` }))} />
      </div>
      <div className="stages" data-testid="prediction-desk">
        <div>
          <h3>{t("1. Look at 100 abstracts", "1. 只看 100 篇摘要")}</h3>
          <DotBlock count={100} columns={10} state="solid" label={t("100 calibration abstracts", "100 篇校準摘要")} />
          <Note>{t("Ten from each of ten subdomains. Dots count abstracts; they are not coordinates.", "十個子領域各 10 篇。點只表示篇數，不是座標。")}</Note>
          <Details summary={t("Classes and IDs of this base", "這個基底的類別與 ID")}>
            <DataTable caption={t(`Base t = ${base}, seed ${info.seed}`, `基底 t = ${base}，種子 ${info.seed}`)} rows={info.classes.map((c, i) => ({ c, ids: info.calibrationIds.slice(i * 10, i * 10 + 10) }))} columns={[
              { head: t("Domain", "領域"), cell: (r) => r.c[1], numeric: true }, { head: t("Subdomain", "子領域"), cell: (r) => r.c[0], numeric: true }, { head: t("Calibration IDs", "校準 ID"), cell: (r) => <code className="wrap">{r.ids.map(wosId).join(" ")}</code> }]} />
          </Details>
        </div>
        <div>
          <h3>{t("2. Commit to a prediction", "2. 先提交預測")}</h3>
          <button type="button" className="primary" disabled={stage > 0} onClick={() => setProgress({ key, stage: 1 })}>{t("Predict", "顯示預測")}</button>
          {stage > 0 ? (
            <div aria-live="polite">
              <dl><dt><Inline><Dw /></Inline> {t("within-class distance", "類內平均距離")}</dt><dd data-testid="d-w">{fixed(dW, 4)}</dd><dt><Inline><Splus /></Inline> {t("spread", "離散程度")}</dt><dd data-testid="s-plus">{fixed(sPlus, 5)}</dd></dl>
              <p className="answer" data-testid="predicted">{pct(predicted, 2)}</p>
              <p className="muted">{t("of replacements should raise pairwise distance", "的替換預計會使平均成對距離上升")}</p>
            </div>
          ) : <Note>{t("Two numbers from the 100 abstracts go into the formula. The result was saved before any validation score existed.", "由 100 篇摘要求出兩個數字，代入公式。結果在任何驗證分數出現之前就已存檔。")}</Note>}
        </div>
        <div>
          <h3>{t("3. Uncover the other 600", "3. 揭開另外 600 篇")}</h3>
          <button type="button" className={stage === 1 ? "primary" : ""} disabled={stage !== 1} onClick={() => setProgress({ key, stage: 2 })}>{t("Reveal empirical", "揭曉實測")}</button>
          <div style={{ marginTop: 14 }}><DotBlock count={600} columns={30} state={actual === undefined ? "covered" : "solid"} label={actual === undefined ? t("600 validation abstracts, still covered", "600 篇驗證摘要，尚未揭曉") : t("600 validation abstracts, scored", "600 篇驗證摘要，已計分")} /></div>
          {stage === 2 && (
            <Load files={[results, baseline]} height={120}>{(data, fixedRates) => (
              <div aria-live="polite">
                <p className="answer" data-testid="actual">{pct(actual as number, 2)}</p>
                <DirectionBar increase={increased as number} tie={tied as number} decrease={data.draws - (increased as number) - (tied as number)} note={t(`of ${count(data.draws)} simulated replacements`, `（共 ${count(data.draws)} 次模擬替換）`)} />
                <dl><dt>{t("Formula error", "公式誤差")}</dt><dd data-testid="formula-error">{pp(errorPp(predicted, actual as number))}</dd><dt>{t("Baseline error", "固定基準誤差")}</dt><dd data-testid="baseline-error">{pp(errorPp(fixedRates.rates[representation][j] as number, actual as number))}</dd></dl>
              </div>
            )}</Load>
          )}
        </div>
      </div>
      <RateLine predicted={stage > 0 ? predicted : undefined} actual={actual} baseline={stage === 2 ? fixedRate : undefined} />
      <Note>
        {t("The 10,000 simulations were run once by the study; this page only reads their stored counts. ", "10,000 次模擬由研究執行一次，本頁只讀取已存的次數。")}
        {manifest.status === "ready" && (() => {
          const scoring = manifest.data.runs.step2, predicting = manifest.data.runs.step2Predictions;
          if (!scoring || !predicting) return null;
          const utc = (value: string) => `${value.slice(0, 16).replace("T", " ")} UTC`;
          return <>{t("Predictions were computed ", "預測於 ")}{utc(predicting.startedUtc)}{t(" and committed as ", " 計算，提交為 ")}<Commit hash={scoring.stageCommits.predictions as string} />{t(". Scoring started later, at ", "。正式計分在其後的 ")}{utc(scoring.startedUtc)}{t(".", " 才開始。")}</>;
        })()}
      </Note>
    </>
  );
}

function Results({ predictions, results, baseline, stats }: { predictions: Step2Predictions; results: Step2Results; baseline: Step2Baseline; stats: Step2Stats }) {
  const t = useT();
  const [name, setName] = useState<RepresentationOrAll>("all");
  const [predictor, setPredictor] = useState<"formula" | "fixed">("formula");
  const actual = useMemo(() => rateGrid(results.increased, results.draws), [results]);
  const repeated = useMemo(() => Object.fromEntries(REPRESENTATIONS.map((rep) => [rep, Array.from({ length: 100 }, () => baseline.rates[rep])])) as Step2Predictions["predicted"], [baseline]);
  const cells = useMemo(() => ({
    formula: predictionCells(predictions.predicted, results.increased, results.draws, name),
    fixed: predictionCells(repeated, results.increased, results.draws, name),
  }), [predictions, repeated, results, name]);
  const errors = { formula: cells.formula.map((c) => errorPp(c.predicted, c.actual)), fixed: cells.fixed.map((c) => errorPp(c.predicted, c.actual)) };
  const primary = rows(stats.primary);
  const main = one(stats.primary, { excluded: "none" });
  const lines: { formula: string; fixed: string } = { formula: t("Formula, from 100 WOS abstracts", "公式，使用 100 篇 WOS 摘要"), fixed: t("CLINC150 baseline, no WOS seen", "CLINC150 固定基準，未看過 WOS") };
  const points = useMemo(() => cells[predictor].map((c) => ({
    key: `${c.representation}/${c.t}/${c.percent}`, x: c.predicted, y: c.actual, shape: predictor === "formula" ? "dot" as const : "ring" as const, tone: predictor === "formula" ? "ink" as const : "gray" as const,
    tip: { title: `${REPRESENTATION_NAMES[c.representation]}, t = ${c.t}, ${c.percent}%`, rows: [{ label: t("Predicted", "預測"), value: pct(c.predicted, 2) }, { label: t("Observed", "實測"), value: pct(c.actual, 2) }, { label: t("Error", "誤差"), value: pp(errorPp(c.predicted, c.actual)) }] },
  })), [cells, predictor, t]);
  const limit = Math.ceil(Math.max(...errors.fixed, ...errors.formula) / 5) * 5;
  const ticks = Array.from({ length: limit / 5 + 1 }, (_, i) => i * 5);
  return (
    <>
      <p className="claim">{t(
        `Averaged over all cells, the formula missed by ${pp(mean(predictionCells(predictions.predicted, results.increased, results.draws, "all").map((c) => errorPp(c.predicted, c.actual))) as number)} and the baseline by ${pp(mean(predictionCells(repeated, results.increased, results.draws, "all").map((c) => errorPp(c.predicted, c.actual))) as number)}. The one comparison fixed in advance, the paired difference, is ${signedPp(main.mean)}, 95% interval ${interval(main.low, main.high)}.`,
        `全部格子平均後，公式誤差為 ${pp(mean(predictionCells(predictions.predicted, results.increased, results.draws, "all").map((c) => errorPp(c.predicted, c.actual))) as number)}，固定基準為 ${pp(mean(predictionCells(repeated, results.increased, results.draws, "all").map((c) => errorPp(c.predicted, c.actual))) as number)}。事前指定的配對差值為 ${signedPp(main.mean)}，95% 區間 ${interval(main.low, main.high)}。`)}</p>
      <Note>{t("The two are not on equal terms. The formula saw 100 WOS abstracts and the baseline saw none. The result supports a little target data plus the formula over reusing an old number. It does not show that the formula beats every method.", "兩者的條件不對等：公式看過 100 篇 WOS 摘要，基準完全沒有。結果支持「少量目標資料加公式」勝過直接沿用舊數字，不表示公式勝過任何方法。")}</Note>
      <Figure title={t("Mean reversal rate in each of the 15 cells", "15 格的平均反轉率")}>
        <Legend items={[{ label: t("Observed", "實測"), shape: "dot" }, { label: lines.formula, line: "solid" }, { label: lines.fixed, line: "dashed", tone: "gray" }]} />
        <div className="panels five">
          {REPRESENTATIONS.map((rep) => (
            <div key={rep}><h3>{REPRESENTATION_NAMES[rep]}</h3>
              <LineChart label={t(`Reversal rates for ${REPRESENTATION_NAMES[rep]}`, `${REPRESENTATION_NAMES[rep]} 的反轉率`)} height={220} yDomain={[0, 0.52]} xTicks={[10, 30, 50]} xFormat={(v) => `${v}%`} yFormat={(v) => pct(v, 0)} xTitle={t("replaced", "替換比例")}
                series={[
                  { key: "fixed", label: t("Baseline", "固定基準"), line: "dashed", tone: "gray", points: PERCENTS.map((p, i) => ({ x: p, y: baseline.rates[rep][i] as number })) },
                  { key: "formula", label: t("Formula", "公式"), line: "solid", points: PERCENTS.map((p) => ({ x: p, y: averageGrid(predictions.predicted, rep, p) })) },
                  { key: "observed", label: t("Observed", "實測"), line: "none", shape: "dot", points: PERCENTS.map((p) => ({ x: p, y: averageGrid(actual, rep, p) })) }]} />
            </div>
          ))}
        </div>
      </Figure>
      <div className="controls" style={{ marginTop: 40 }}>
        <Select label={t("Representation", "文字表示")} value={name} onChange={setName} options={(["all", ...REPRESENTATIONS] as const).map((value) => ({ value, label: representationName(t, value) }))} />
      </div>
      <div className="panels two">
        <Figure title={t("Every base, predicted against observed", "逐基底：預測與實測")} note={t("Points on the dashed line are exact. One point per base and ratio.", "落在虛線上表示完全準確。每點是一個基底與一個比例。")}>
          <Segmented label={t("Predictor", "預測方法")} value={predictor} onChange={setPredictor} options={[{ value: "formula", label: t("Formula", "公式") }, { value: "fixed", label: t("Baseline", "固定基準") }]} />
          <Scatter label={t(`${points.length} cells, predicted against observed`, `${points.length} 格的預測與實測`)} points={points} max={0.55} format={(v) => pct(v, 0)} xTitle={t("predicted rate", "預測反轉率")} yTitle={t("observed rate", "實測反轉率")} />
        </Figure>
        <Figure title={t("How large are the errors?", "誤差有多大？")} note={t("Read across: at 5 pp, the curve gives the share of cells that missed by no more than 5 points.", "讀法：在 5 pp 處，曲線高度是誤差不超過 5 個百分點的格子占比。")}>
          <Legend items={[{ label: lines.formula, line: "solid" }, { label: lines.fixed, line: "dashed", tone: "gray" }]} />
          <LineChart label={t("Cumulative share of cells by absolute error", "絕對誤差的累積占比")} height={330} yDomain={[0, 1]} xTicks={ticks} xDomain={[0, limit]} xFormat={(v) => fixed(v, v % 1 ? 1 : 0)} yFormat={(v) => pct(v, 0)} xTitle={t("absolute error (pp)", "絕對誤差（pp）")}
            series={[{ key: "fixed", label: t("Baseline", "固定基準"), line: "dashed", tone: "gray", points: cumulative(errors.fixed) }, { key: "formula", label: t("Formula", "公式"), line: "solid", points: cumulative(errors.formula) }]} />
        </Figure>
      </div>
      <Figure title={t("Formula error minus baseline error", "公式誤差減固定基準誤差")} note={t("The first row is the only comparison fixed in advance. The others leave out one model family at a time.", "第一列是唯一事前指定的比較，其餘各排除一個模型家族。")}>
        <Forest label={t("Paired error difference", "配對誤差差值")} lowSide={t("formula closer", "公式較準")} highSide={t("baseline closer", "基準較準")}
          rows={primary.map((row) => ({ key: row.excluded, label: excludedName(t, row.excluded), mean: row.mean, low: row.low, high: row.high, strong: row.excluded === "none" }))} />
      </Figure>
      <Note>{t("Most pairs of bases have at least one article in common, so 100 bases are not 100 independent confirmations.", "基底之間多半共用文章，100 個基底不是 100 次獨立驗證。")}</Note>
      <Details summary={t("Table: error quantiles by representation", "表格：各表示的誤差分位數")}>
        <DataTable caption={t("Absolute error in percentage points over 300 cells", "300 格的絕對誤差，單位為百分點")} rows={rows(stats.errorSummary)} columns={[
          { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: t("Predictor", "預測方法"), cell: (r) => (r.predictor === "formula" ? t("Formula", "公式") : t("Baseline", "固定基準")) },
          { head: "25%", cell: (r) => fixed(r.q25, 2), numeric: true }, { head: t("Median, 95% interval", "中位數與 95% 區間"), cell: (r) => `${fixed(r.median, 2)} [${fixed(r.medianLow, 2)}, ${fixed(r.medianHigh, 2)}]`, numeric: true }, { head: "75%", cell: (r) => fixed(r.q75, 2), numeric: true }, { head: "90%", cell: (r) => fixed(r.p90, 2), numeric: true }]} />
      </Details>
    </>
  );
}

function CrossDataset({ stats }: { stats: Step2Stats }) {
  const t = useT();
  const direction = rows(stats.direction);
  const p2 = rows(stats.p2).filter((row) => row.kind === "raw");
  const series = (dataset: DatasetName) => direction.filter((row) => row.dataset === dataset).map((row) => ({ x: row.ratio, y: row.agreement, low: row.agreementLow, high: row.agreementHigh }));
  return (
    <>
      <Figure title={t("Concentrated copies that scored higher than uniform ones", "集中複製的分數高於均勻複製的比例")} note={t("Nearest neighbor distance is higher by design, as shown under Robustness, so its share is not evidence.", "平均最近鄰距離由設計保證較高（證明見「穩健性」），比例不是證據。")}>
        <RateTable caption={t("Raw vectors, all representations, ratios and both concentrated versions, 3,000 pairs per cell", "原始向量，合併五種表示、三個比例與兩種集中版，每格 3,000 組")} columns={METRICS.map((metric) => metricShort(t, metric))}
          rows={(["wos", "clinc150"] as const).map((dataset) => ({ label: datasetName(dataset), cells: METRICS.map((metric) => {
            const group = p2.filter((row) => row.dataset === dataset && row.metric === metric), higher = group.reduce((s, r) => s + r.higher, 0), total = group.reduce((s, r) => s + r.count, 0);
            return metric === "nearest_neighbor" ? { rate: null, text: t("by design", "由設計保證"), detail: `${count(higher)}/${count(total)}` } : { rate: higher / total, text: pct(higher / total), detail: `${count(higher)}/${count(total)}` };
          }) }))} />
      </Figure>
      <Figure title={t("Shared direction and agreement between pairwise distance and Vendi q = ∞", "共同方向，以及平均成對距離與 Vendi q = ∞ 的一致率")} note={t("Ten points, no test. The pattern is consistent with a shared direction driving both scores and nothing stronger.", "只有十個點，沒有做檢定。趨勢與「共同方向主導兩個分數」相符，不能說得更強。")}>
        <Legend items={[{ label: "WOS", shape: "dot" }, { label: "CLINC150", shape: "ring", tone: "gray" }]} />
        <LineChart label={t("Agreement against the shared direction ratio", "一致率與共同方向比值")} height={280} xTicks={[0.7, 0.8, 0.9, 1]} xDomain={[0.64, 1.01]} yDomain={[0.7, 1.01]} xFormat={(v) => fixed(v, v * 10 % 1 ? 3 : 1)} yFormat={(v) => pct(v, 0)} xTitle="‖x̄‖² / λ_max"
          series={[{ key: "wos", label: "WOS", line: "none", shape: "dot", points: series("wos") }, { key: "clinc150", label: "CLINC150", line: "none", shape: "ring", tone: "gray", points: series("clinc150") }]} />
        <DataTable caption={t("300 uniform pairs per row", "每列 300 組均勻配對")} rows={direction} columns={[{ head: t("Dataset", "資料集"), cell: (r) => datasetName(r.dataset) }, { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: "‖x̄‖² / λ_max", cell: (r) => fixed(r.ratio, 3), numeric: true }, { head: t("Same direction, 95% interval", "方向一致率與 95% 區間"), cell: (r) => `${pct(r.agreement)} [${pct(r.agreementLow)}, ${pct(r.agreementHigh)}]`, numeric: true }]} />
      </Figure>
    </>
  );
}

export default function Prediction() {
  const t = useT();
  const bases = useData("step2/bases.json"), predictions = useData("step2/predictions.json");
  const results = useData("step2/results.json"), baseline = useData("step2/baseline.json"), stats = useData("step2/stats.json");
  return (
    <div className="page">
      <PageHead kicker={t("Follow-up, Step 2", "後續研究 · Step 2")} title={t("Predict first, look afterwards", "先預測，再看答案")}
        apparatus={t("Prediction desk", "預測裝置")} jumps={[{ id: "results", label: t("All 1,500 predictions", "全部 1,500 個預測") }, { id: "formula", label: t("The formula", "公式") }, { id: "cross", label: t("Other scores across datasets", "其他分數的跨資料集結果") }]}>
        <p>{t("Can 100 abstracts tell how often duplication will raise the score of 600 others? The dataset is new: WOS, academic abstracts instead of short requests. Predictions were committed before the 600 were scored.", "只看 100 篇摘要，能不能知道另外 600 篇加入重複後，分數有多常上升？這次換成 WOS 學術摘要。所有預測都在 600 篇計分之前提交。")}</p>
      </PageHead>
      <Load files={[bases, predictions]} height={420}>{(b, p) => <PredictionDesk bases={b} predictions={p} />}</Load>
      <Section id="results" title={t("All 1,500 predictions", "全部 1,500 個預測")}>
        <CheckStatus experiment="step2" />
        <Load files={[predictions, results, baseline, stats]} height={600}>{(p, r, b, s) => <Results predictions={p} results={r} baseline={b} stats={s} />}</Load>
      </Section>
      <Section id="formula" title={t("The formula", "公式")}>
        <div className="prose">
          <ReversalFormula />
          <p>{t("Δ is the change in mean pairwise distance, contaminated minus clean. d_w is the average distance between two texts of the same class, r the replaced share and n the size of the set being predicted, here 600. s⁺ is how much the texts of a class differ in their mean distance to the whole calibration set, each text included with distance 0.",
            "Δ 是平均成對距離的變化（污染減乾淨）。d_w 是同類兩篇的平均距離，r 是替換比例，n 是要預測的篇數，這裡為 600。s⁺ 是同類各篇「到整個校準集的平均距離」的離散程度，計算時每篇包含自己，距離為 0。")}</p>
          <p>{t("It is a normal approximation that ignores fluctuation in the second-order term, and it covers uniform replacement within equal classes only. ", "這是忽略二次項波動的常態近似，只適用於等大類別內的均勻替換。")}<Link to="/formula">{t("Try the formula and its limits", "操作公式並查看邊界")}</Link></p>
        </div>
      </Section>
      <Section id="cross" title={t("Other scores across datasets", "其他分數的跨資料集結果")} intro={<p>{t("These descriptive scores use only the first of the 10,000 replacements in each cell. They are not the reversal rates above.", "這些描述性分數每格只用 10,000 次替換中的第一次，與上面的反轉率不同。")}</p>}>
        <Load files={[stats]}>{(s) => <CrossDataset stats={s} />}</Load>
        <Note>{t("WOS abstracts are not shown on this site, only class codes, counts and row IDs.", "本站不刊登 WOS 摘要原文，只列類別代碼、數量與列號。")}</Note>
        <Sources items={[["outputs/followup/step2/results/errors.csv", t("Prediction errors", "預測誤差")], ["outputs/followup/step2/predictions/predictions.csv", t("Frozen predictions", "事前預測")], ["docs/followup/step2.md", t("Step 2 report", "Step 2 報告")]]} />
      </Section>
    </div>
  );
}
