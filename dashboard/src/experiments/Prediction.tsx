import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Legend, linear, markPath, Plot, useWidth, XAxis } from "../components/chart";
import { Load, Segmented, Select } from "../components/controls";
import { count, fixed, interval, percent as pct, pp, signedPp } from "../components/format";
import { Dw, Inline, Mi, ReversalFormula, Splus } from "../components/Math";
import { Block, CheckStatus, Commit, DataTable, Details, Note, PageHead, Section, Sources, Values } from "../components/page";
import { Forest, LineChart, RateTable, Scatter } from "../components/plots";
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

/** 100 abstracts the formula may read and 600 it may not. Dots count abstracts; positions carry no meaning. */
function SplitMatrix({ revealed }: { revealed: boolean }) {
  const t = useT();
  const [ref, width] = useWidth<HTMLDivElement>();
  const top = 26, wide = width >= 560, gap = wide ? 40 : 20;
  // Columns fill the width; rows stay close enough for the readings below to share the screen.
  const cell = Math.max(0, (width - gap) / 35), line = Math.min(cell, 15.5);
  const marks = (count: number, columns: number, from: number, r: number) =>
    Array.from({ length: count }, (_, i) => markPath("dot", from + cell * ((i % columns) + 0.5), top + line * (Math.floor(i / columns) + 0.5), line * r)).join("");
  const state = revealed ? t("scored", "已計分") : t("covered", "尚未揭曉");
  return (
    <div ref={ref} className="split" style={{ minHeight: top + line * 20 }}>
      {width > 0 && (
        <svg width={width} height={top + line * 20} role="img" aria-label={t(`100 calibration abstracts and 600 validation abstracts, ${state}`, `100 篇校準摘要與 600 篇驗證摘要，${state}`)}>
          <text className="row-label" x={0} y={12}>{wide ? t("100 abstracts the formula reads", "公式讀得到的 100 篇") : t("100 read", "100 篇")}</text>
          <text className="row-label" x={cell * 35 + gap} y={12} textAnchor="end">{wide ? t(`600 other abstracts, ${state}`, `另外 600 篇，${state}`) : `600, ${state}`}</text>
          <path className="tone-ink fill" d={marks(100, 5, 0, 0.32)} />
          <path className={revealed ? "tone-ink fill" : "tone-pale stroke open"} d={marks(600, 30, cell * 5 + gap, revealed ? 0.32 : 0.26)} />
        </svg>
      )}
    </div>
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
  const seen = results.status === "ready" && baseline.status === "ready"
    ? { draws: results.data.draws, increased: results.data.increased[representation][base]?.[j] as number, tied: results.data.tied[representation][base]?.[j] as number, fixed: baseline.data.rates[representation][j] as number } : null;
  const actual = seen ? seen.increased / seen.draws : undefined;
  const empty = "–";
  const failed = [results, baseline].find((file) => file.status === "error");
  return (
    <Block testId="prediction-desk"
      figure={<><SplitMatrix revealed={actual !== undefined} /><RateLine predicted={stage > 0 ? predicted : undefined} actual={actual} baseline={seen?.fixed} /></>}
      below={(
        <>
          <Note>
            {t("The 10,000 simulations were run once by the study; this page only reads their stored counts. ", "10,000 次模擬由研究執行一次，本頁只讀取已存的次數。")}
            {manifest.status === "ready" && (() => {
              const scoring = manifest.data.runs.step2, predicting = manifest.data.runs.step2Predictions;
              if (!scoring || !predicting) return null;
              const utc = (value: string) => `${value.slice(0, 16).replace("T", " ")} UTC`;
              return <>{t("Predictions were computed ", "預測於 ")}{utc(predicting.startedUtc)}{t(" and committed as ", " 計算，提交為 ")}<Commit hash={scoring.stageCommits.predictions as string} />{t(". Scoring started later, at ", "。正式計分在其後的 ")}{utc(scoring.startedUtc)}{t(".", " 才開始。")}</>;
            })()}
          </Note>
          <Details summary={t("Classes and IDs of this base", "這個基底的類別與 ID")}>
            <DataTable caption={t(`Base t = ${base}, seed ${info.seed}`, `基底 t = ${base}，種子 ${info.seed}`)} rows={info.classes.map((c, i) => ({ c, ids: info.calibrationIds.slice(i * 10, i * 10 + 10) }))} columns={[
              { head: t("Domain", "領域"), cell: (r) => r.c[1], numeric: true }, { head: t("Subdomain", "子領域"), cell: (r) => r.c[0], numeric: true }, { head: t("Calibration IDs", "校準 ID"), cell: (r) => <code className="wrap">{r.ids.map(wosId).join(" ")}</code> }]} />
          </Details>
        </>
      )}>
      <div className="side-controls">
        <Select label={t("WOS base", "WOS 基底")} value={base} onChange={setBase} options={bases.bases.map((b) => ({ value: b.t, label: `t = ${b.t}` }))} />
        <Select label={t("Representation", "文字表示")} value={representation} onChange={setRepresentation} options={REPRESENTATIONS.map((value) => ({ value, label: REPRESENTATION_NAMES[value] }))} />
        <Segmented label={t("Replaced", "替換比例")} value={percent} onChange={setPercent} options={PERCENTS.map((value) => ({ value, label: `${value}%` }))} />
      </div>
      <div className="buttons">
        <button type="button" className={stage === 0 ? "primary" : ""} disabled={stage > 0} onClick={() => setProgress({ key, stage: 1 })}>{t("Predict", "顯示預測")}</button>
        <button type="button" className={stage === 1 ? "primary" : ""} disabled={stage !== 1} onClick={() => setProgress({ key, stage: 2 })}>{t("Reveal empirical", "揭曉實測")}</button>
      </div>
      {failed?.status === "error" && <p role="alert">{failed.error} <button type="button" onClick={failed.retry}>{t("Try again", "重試")}</button></p>}
      <div aria-live="polite">
        <Values rows={[
          { label: t("Formula predicts", "公式預測"), value: stage > 0 ? pct(predicted, 2) : empty, big: true, testId: "predicted" },
          { label: t("Observed", "實測"), value: actual === undefined ? empty : pct(actual, 2), big: true, testId: "actual",
            detail: seen ? t(`${count(seen.increased)} rose, ${count(seen.tied)} tied, ${count(seen.draws - seen.increased - seen.tied)} fell`, `上升 ${count(seen.increased)}、持平 ${count(seen.tied)}、下降 ${count(seen.draws - seen.increased - seen.tied)}`) : t("share of 10,000 replacements that raised the score", "10,000 次替換中分數上升的比例") },
          { label: t("Formula error", "公式誤差"), value: actual === undefined ? empty : pp(errorPp(predicted, actual)), testId: "formula-error" },
          { label: t("CLINC150 baseline error", "CLINC150 基準誤差"), value: actual === undefined || !seen ? empty : pp(errorPp(seen.fixed, actual)), testId: "baseline-error" },
          { label: <><Inline><Dw /></Inline> {t("within-class distance", "類內平均距離")}</>, value: stage > 0 ? fixed(dW, 4) : empty, testId: "d-w" },
          { label: <><Inline><Splus /></Inline> {t("spread", "離散程度")}</>, value: stage > 0 ? fixed(sPlus, 5) : empty, testId: "s-plus" }]} />
      </div>
    </Block>
  );
}

function Results({ predictions, results, baseline, stats }: { predictions: Step2Predictions; results: Step2Results; baseline: Step2Baseline; stats: Step2Stats }) {
  const t = useT();
  const [name, setName] = useState<RepresentationOrAll>("all");
  const [predictor, setPredictor] = useState<"formula" | "fixed">("formula");
  const actual = useMemo(() => rateGrid(results.increased, results.draws), [results]);
  const errorsOf = useMemo(() => {
    const repeated = Object.fromEntries(REPRESENTATIONS.map((rep) => [rep, Array.from({ length: 100 }, () => baseline.rates[rep])])) as Step2Predictions["predicted"];
    return (which: "formula" | "fixed", rep: RepresentationOrAll) => predictionCells(which === "formula" ? predictions.predicted : repeated, results.increased, results.draws, rep);
  }, [predictions, results, baseline]);
  const cells = useMemo(() => ({ formula: errorsOf("formula", name), fixed: errorsOf("fixed", name) }), [errorsOf, name]);
  const list = (which: "formula" | "fixed") => cells[which].map((c) => errorPp(c.predicted, c.actual));
  const errors = { formula: list("formula"), fixed: list("fixed") };
  const overall = (which: "formula" | "fixed") => mean(errorsOf(which, "all").map((c) => errorPp(c.predicted, c.actual))) as number;
  const within = (which: "formula" | "fixed") => errors[which].filter((value) => value <= 5).length / errors[which].length;
  const primary = rows(stats.primary);
  const main = one(stats.primary, { excluded: "none" });
  const legend = [{ label: t("Formula, from 100 WOS abstracts", "公式，使用 100 篇 WOS 摘要"), line: "solid" as const }, { label: t("CLINC150 baseline, no WOS seen", "CLINC150 固定基準，未看過 WOS"), line: "dashed" as const, tone: "gray" as const }];
  const points = useMemo(() => cells[predictor].map((c) => ({
    key: `${c.representation}/${c.t}/${c.percent}`, x: c.predicted, y: c.actual, shape: predictor === "formula" ? "dot" as const : "ring" as const, tone: predictor === "formula" ? "ink" as const : "gray" as const,
    tip: { title: `${REPRESENTATION_NAMES[c.representation]}, t = ${c.t}, ${c.percent}%`, rows: [{ label: t("Predicted", "預測"), value: pct(c.predicted, 2) }, { label: t("Observed", "實測"), value: pct(c.actual, 2) }, { label: t("Error", "誤差"), value: pp(errorPp(c.predicted, c.actual)) }] },
  })), [cells, predictor, t]);
  const limit = Math.ceil(Math.max(...errors.fixed, ...errors.formula) / 5) * 5;
  const ticks = Array.from({ length: limit / 5 + 1 }, (_, i) => i * 5);
  const select = <Select label={t("Representation", "文字表示")} value={name} onChange={setName} options={(["all", ...REPRESENTATIONS] as const).map((value) => ({ value, label: representationName(t, value) }))} />;
  return (
    <>
      <Block title={t("Mean reversal rate in each of the 15 cells", "15 格的平均反轉率")}
        figure={(
          <div className="multiples">
            {REPRESENTATIONS.map((rep) => (
              <div key={rep}><h4>{REPRESENTATION_NAMES[rep]}</h4>
                <LineChart label={t(`Reversal rates for ${REPRESENTATION_NAMES[rep]}`, `${REPRESENTATION_NAMES[rep]} 的反轉率`)} height={200} yDomain={[0, 0.52]} xTicks={[10, 30, 50]} xFormat={(v) => `${v}%`} yFormat={(v) => pct(v, 0)} xTitle={t("replaced", "替換比例")}
                  series={[
                    { key: "fixed", label: t("Baseline", "固定基準"), line: "dashed", tone: "gray", points: PERCENTS.map((p, i) => ({ x: p, y: baseline.rates[rep][i] as number })) },
                    { key: "formula", label: t("Formula", "公式"), line: "solid", points: PERCENTS.map((p) => ({ x: p, y: averageGrid(predictions.predicted, rep, p) })) },
                    { key: "observed", label: t("Observed", "實測"), line: "none", shape: "dot", points: PERCENTS.map((p) => ({ x: p, y: averageGrid(actual, rep, p) })) }]} />
              </div>
            ))}
            <div className="multiples-legend"><Legend items={[{ label: t("Observed", "實測"), shape: "dot" }, ...legend]} /></div>
          </div>
        )}>
        <Values rows={[
          { label: t("Mean formula error", "公式平均誤差"), value: pp(overall("formula")), big: true }, { label: t("Mean baseline error", "固定基準平均誤差"), value: pp(overall("fixed")), big: true },
          { label: t("Paired difference", "配對差值"), value: signedPp(main.mean), detail: `${t("95% interval", "95% 區間")} ${interval(main.low, main.high)}` }]} />
        <Note>{t("The paired difference is the one comparison fixed in advance. The two are not on equal terms: the formula saw 100 WOS abstracts and the baseline saw none. The result supports a little target data plus the formula over reusing an old number. It does not show that the formula beats every method.", "配對差值是唯一事前指定的比較。兩者的條件不對等：公式看過 100 篇 WOS 摘要，基準完全沒有。結果支持「少量目標資料加公式」勝過直接沿用舊數字，不表示公式勝過任何方法。")}</Note>
      </Block>
      <Block title={t("Every base, predicted against observed", "逐基底：預測與實測")}
        figure={<Scatter label={t(`${points.length} cells, predicted against observed`, `${points.length} 格的預測與實測`)} points={points} max={0.55} format={(v) => pct(v, 0)} xTitle={t("predicted rate", "預測反轉率")} yTitle={t("observed rate", "實測反轉率")} />}>
        <div className="side-controls">
          {select}
          <Segmented label={t("Predictor", "預測方法")} value={predictor} onChange={setPredictor} options={[{ value: "formula", label: t("Formula", "公式") }, { value: "fixed", label: t("Baseline", "固定基準") }]} />
        </div>
        <Values rows={[{ label: t("Mean error of this selection", "目前選擇的平均誤差"), value: pp(mean(errors[predictor]) as number), big: true }, { label: t("Points shown", "顯示點數"), value: count(points.length) }]} />
        <Note>{t("Points on the dashed line are exact. One point per base and ratio.", "落在虛線上表示完全準確。每點是一個基底與一個比例。")}</Note>
      </Block>
      <Block title={t("How large are the errors?", "誤差有多大？")}
        figure={<LineChart label={t("Cumulative share of cells by absolute error", "絕對誤差的累積占比")} height={330} yDomain={[0, 1]} xTicks={ticks} xDomain={[0, limit]} xFormat={(v) => fixed(v, v % 1 ? 1 : 0)} yFormat={(v) => pct(v, 0)} xTitle={t("absolute error (pp)", "絕對誤差（pp）")}
          series={[{ key: "fixed", label: t("Baseline", "固定基準"), line: "dashed", tone: "gray", points: cumulative(errors.fixed) }, { key: "formula", label: t("Formula", "公式"), line: "solid", points: cumulative(errors.formula) }]} />}>
        <div className="side-controls">{select}</div>
        <Legend items={legend} />
        <Values rows={[{ label: t("Formula within 5 pp", "公式誤差在 5 pp 內"), value: pct(within("formula")), big: true }, { label: t("Baseline within 5 pp", "固定基準誤差在 5 pp 內"), value: pct(within("fixed")), big: true }]} />
        <Note>{t("The curve gives the share of cells that missed by no more than the value on the axis.", "曲線高度是誤差不超過橫軸數值的格子占比。")}</Note>
      </Block>
      <Block title={t("Formula error minus baseline error", "公式誤差減固定基準誤差")}
        figure={<Forest label={t("Paired error difference", "配對誤差差值")} lowSide={t("formula closer", "公式較準")} highSide={t("baseline closer", "基準較準")}
          rows={primary.map((row) => ({ key: row.excluded, label: excludedName(t, row.excluded), mean: row.mean, low: row.low, high: row.high, strong: row.excluded === "none" }))} />}
        below={(
          <Details summary={t("Table: error quantiles by representation", "表格：各表示的誤差分位數")}>
            <DataTable caption={t("Absolute error in percentage points over 300 cells", "300 格的絕對誤差，單位為百分點")} rows={rows(stats.errorSummary)} columns={[
              { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: t("Predictor", "預測方法"), cell: (r) => (r.predictor === "formula" ? t("Formula", "公式") : t("Baseline", "固定基準")) },
              { head: "25%", cell: (r) => fixed(r.q25, 2), numeric: true }, { head: t("Median, 95% interval", "中位數與 95% 區間"), cell: (r) => `${fixed(r.median, 2)} [${fixed(r.medianLow, 2)}, ${fixed(r.medianHigh, 2)}]`, numeric: true }, { head: "75%", cell: (r) => fixed(r.q75, 2), numeric: true }, { head: "90%", cell: (r) => fixed(r.p90, 2), numeric: true }]} />
          </Details>
        )}>
        <Note>{t("The first row is the only comparison fixed in advance. The others leave out one model family at a time. The formula stays closer in all of them.", "第一列是唯一事前指定的比較，其餘各排除一個模型家族，公式都較準。")}</Note>
        <Note>{t("Most pairs of bases have at least one article in common, so 100 bases are not 100 independent confirmations.", "基底之間多半共用文章，100 個基底不是 100 次獨立驗證。")}</Note>
      </Block>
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
      <Block title={t("Concentrated copies that scored higher than uniform ones", "集中複製的分數高於均勻複製的比例")}
        figure={<RateTable caption={t("Raw vectors, 3,000 pairs per cell", "原始向量，每格 3,000 組")} columns={METRICS.map((metric) => metricShort(t, metric))}
          rows={(["wos", "clinc150"] as const).map((dataset) => ({ label: datasetName(dataset), cells: METRICS.map((metric) => {
            const group = p2.filter((row) => row.dataset === dataset && row.metric === metric), higher = group.reduce((s, r) => s + r.higher, 0), total = group.reduce((s, r) => s + r.count, 0);
            return metric === "nearest_neighbor" ? { rate: null, text: t("by design", "由設計保證"), detail: `${count(higher)}/${count(total)}` } : { rate: higher / total, text: pct(higher / total), detail: `${count(higher)}/${count(total)}` };
          }) }))} />}>
        <Note>{t("Each cell combines five representations, three ratios and both concentrated versions.", "每格合併五種表示、三個比例與兩種集中版。")}</Note>
        <Note>{t("Nearest neighbor distance is higher by design, as shown under Robustness, so its share is not evidence.", "平均最近鄰距離由設計保證較高（證明見「穩健性」），比例不是證據。")}</Note>
      </Block>
      <Block title={t("Shared direction and agreement between pairwise distance and Vendi q = ∞", "共同方向，以及平均成對距離與 Vendi q = ∞ 的一致率")}
        figure={<LineChart label={t("Agreement against the shared direction ratio", "一致率與共同方向比值")} height={300} xTicks={[0.7, 0.8, 0.9, 1]} xDomain={[0.64, 1.01]} yDomain={[0.7, 1.01]} xFormat={(v) => fixed(v, v * 10 % 1 ? 3 : 1)} yFormat={(v) => pct(v, 0)} xTitle="‖x̄‖² / λ_max"
          series={[{ key: "wos", label: "WOS", line: "none", shape: "dot", points: series("wos") }, { key: "clinc150", label: "CLINC150", line: "none", shape: "ring", tone: "gray", points: series("clinc150") }]} />}
        below={<DataTable caption={t("300 uniform pairs per row", "每列 300 組均勻配對")} rows={direction} columns={[{ head: t("Dataset", "資料集"), cell: (r) => datasetName(r.dataset) }, { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: "‖x̄‖² / λ_max", cell: (r) => fixed(r.ratio, 3), numeric: true }, { head: t("Same direction, 95% interval", "方向一致率與 95% 區間"), cell: (r) => `${pct(r.agreement)} [${pct(r.agreementLow)}, ${pct(r.agreementHigh)}]`, numeric: true }]} />}>
        <Legend items={[{ label: "WOS", shape: "dot" }, { label: "CLINC150", shape: "ring", tone: "gray" }]} />
        <Note>{t("Across: how strongly one shared direction dominates the vectors. Up: how often the two scores moved the same way.", "橫軸是向量受同一個共同方向主導的程度，縱軸是兩個分數同方向變動的比例。")}</Note>
        <Note>{t("Ten points, no test. The pattern is consistent with a shared direction driving both scores and nothing stronger.", "只有十個點，沒有做檢定。趨勢與「共同方向主導兩個分數」相符，不能說得更強。")}</Note>
      </Block>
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
        <Block figure={(
          <>
            <ReversalFormula />
            <Values rows={[
              { label: <Inline><mi mathvariant="normal">Δ</mi></Inline>, value: t("change in mean pairwise distance, contaminated minus clean", "平均成對距離的變化，污染減乾淨") },
              { label: <Inline><Dw /></Inline>, value: t("average distance between two texts of the same class", "同類兩篇的平均距離") },
              { label: <Inline><Splus /></Inline>, value: t("how much the texts of a class differ in their mean distance to the whole calibration set, each text included with distance 0", "同類各篇「到整個校準集的平均距離」的離散程度，每篇包含自己，距離為 0") },
              { label: <Inline><Mi>r</Mi></Inline>, value: t("replaced share", "替換比例") },
              { label: <Inline><Mi>n</Mi></Inline>, value: t("size of the set being predicted, here 600", "要預測的篇數，這裡為 600") }]} />
          </>
        )}>
          <Note>{t("A normal approximation that ignores fluctuation in the second-order term. It covers uniform replacement within equal classes only.", "這是忽略二次項波動的常態近似，只適用於等大類別內的均勻替換。")}</Note>
          <Note>{t("The 100 abstracts are what d_w and s⁺ are estimated from, with their subdomain labels, because the formula needs the class grouping. The four neural models are fixed pretrained encoders. TF-IDF is not: its vocabulary and IDF weights were fitted once on all eligible WOS abstracts, without labels but including the 600 validation abstracts.", "100 篇是估計 d_w 與 s⁺ 的篇數，並使用它們的子領域標籤，因為公式需要類別分組。四個神經模型是固定的預訓練表示。TF-IDF 不同：它的詞彙與 IDF 權重在全部合格的 WOS 摘要上擬合一次，沒有用標籤，但包含 600 篇驗證摘要。")}</Note>
          <p><Link to="/formula">{t("Try the formula and its limits", "操作公式並查看邊界")} →</Link></p>
        </Block>
      </Section>
      <Section id="cross" title={t("Other scores across datasets", "其他分數的跨資料集結果")} intro={<p>{t("These descriptive scores use only the first of the 10,000 replacements in each cell. They are not the reversal rates above.", "這些描述性分數每格只用 10,000 次替換中的第一次，與上面的反轉率不同。")}</p>}>
        <Load files={[stats]}>{(s) => <CrossDataset stats={s} />}</Load>
        <Note>{t("WOS abstracts are not shown on this site, only class codes, counts and row IDs.", "本站不刊登 WOS 摘要原文，只列類別代碼、數量與列號。")}</Note>
        <Sources items={[["outputs/followup/step2/results/errors.csv", t("Prediction errors", "預測誤差")], ["outputs/followup/step2/predictions/predictions.csv", t("Frozen predictions", "事前預測")], ["docs/followup/step2.md", t("Step 2 report", "Step 2 報告")]]} />
      </Section>
    </div>
  );
}
