import { useCallback, useMemo, useState } from "react";
import { Legend } from "../components/chart";
import { Load, Segmented, Select, Slider } from "../components/controls";
import { DotField, type Dot, type FieldLayout } from "../components/DotField";
import { count, delta, fixed, interval, percent as pct, pp, signed, signedPp } from "../components/format";
import { intentAt } from "../components/IntentGrid";
import { Dw, ExpectedFormula, Inline, Mi, ReversalFormula, Splus } from "../components/Math";
import { Block, CheckStatus, DataTable, Details, Note, PageHead, Section, Sources, Values } from "../components/page";
import { DeltaStrip, Forest, LineChart, Lollipop, type Series } from "../components/plots";
import { PERCENTS, REPRESENTATIONS, type Corpus, type DatasetName, type Exp1, type Exp2, type Exp2Stats, type Exp3a, type Exp3b, type Method, type Percent, type RepresentationOrAll, type ScalePredictor, type Step2Baseline, type Step2Predictions, type Step2Results } from "../data/contracts";
import { useData } from "../data/load";
import { directionOf, errorPp, FAMILIES, mean, one, perBaseDifference, predictionCells, rateGrid, rows, scalePoints, type PercentFilter } from "../data/select";
import { datasetName, domainName, excludedName, methodName, predictorName, REPRESENTATION_NAMES, representationName } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { expectedChange, reversalRate } from "../math/formula";

function RepresentationSelect({ value, onChange }: { value: RepresentationOrAll; onChange: (value: RepresentationOrAll) => void }) {
  const t = useT();
  return <Select label={t("Representation", "文字表示")} value={value} onChange={onChange} options={(["all", ...REPRESENTATIONS] as const).map((name) => ({ value: name, label: representationName(t, name) }))} />;
}

/* ---------- I. Comparison methods ---------- */
function Methods({ exp1, predictions, results, baseline }: { exp1: Exp1; predictions: Step2Predictions; results: Step2Results; baseline: Step2Baseline }) {
  const t = useT();
  const [name, setName] = useState<RepresentationOrAll>("all");
  const [opponent, setOpponent] = useState<"A" | "B" | "C">("B");
  const fixedError = useMemo(() => {
    const repeated = Object.fromEntries(REPRESENTATIONS.map((rep) => [rep, Array.from({ length: 100 }, () => baseline.rates[rep])])) as Step2Predictions["predicted"];
    return mean(predictionCells(repeated, results.increased, results.draws, name).map((c) => errorPp(c.predicted, c.actual))) as number;
  }, [baseline, results, name]);
  const seen: Record<Method | "fixed", string> = {
    formula: t("100 WOS texts of this base, no simulation", "本基底 100 篇 WOS，不需模擬"),
    A: t("the same 100 texts, simulated at N = 100", "相同 100 篇，在 N = 100 模擬"),
    B: t("same 100 texts, simulated, scaled to n = 600", "相同 100 篇，模擬後換算到 n = 600"),
    C: t("observed rates of 99 other WOS bases", "其他 99 個 WOS 基底的實測反轉率"),
    fixed: t("no WOS text, average rates from CLINC150", "未看過 WOS，取 CLINC150 平均反轉率"),
  };
  const error = (method: Method) => one(exp1.summary, { representation: name, predictor: method }).meanErrorPp;
  const comparison = rows(exp1.comparisons).filter((row) => row.opponent === opponent);
  const main = one(exp1.comparisons, { opponent: "B", excluded: "none" });
  const withoutTfidf = one(exp1.comparisons, { opponent: "B", excluded: "tfidf" });
  const against = one(exp1.comparisons, { opponent: "C", excluded: "none" });
  const few = REPRESENTATIONS.reduce((sum, rep) => sum + exp1.increased[rep].flat().filter((k) => k < 10).length, 0);
  const grid = useMemo(() => (opponent === "A" ? rateGrid(exp1.increased, exp1.draws) : exp1[opponent]), [exp1, opponent]);
  const perBase = useMemo(() => perBaseDifference(predictions.predicted, grid, results.increased, results.draws, name), [predictions, grid, results, name]);
  return (
    <>
      <Block title={t(`Mean absolute error when predicting n = 600, ${representationName(t, name)}`, `預測 n = 600 的平均絕對誤差，${representationName(t, name)}`)}
        figure={<Lollipop label={t("Mean absolute error by method", "各方法的平均絕對誤差")} format={(v) => fixed(v, 2)} title={t("mean absolute error (pp)", "平均絕對誤差（pp）")} rows={[
          { key: "formula", label: methodName(t, "formula"), detail: seen.formula, value: error("formula"), shape: "diamond", tone: "ink", strong: true },
          { key: "B", label: methodName(t, "B"), detail: seen.B, value: error("B"), shape: "dot", tone: "ink" },
          { key: "C", label: methodName(t, "C"), detail: seen.C, value: error("C"), shape: "dot", tone: "gray" },
          { key: "fixed", label: methodName(t, "fixed"), detail: seen.fixed, value: fixedError, shape: "ring", tone: "gray" },
          { key: "A", label: methodName(t, "A"), detail: seen.A, value: error("A"), shape: "dot", tone: "gray" }]} />}>
        <RepresentationSelect value={name} onChange={setName} />
        <Note>{t("Only A and B use exactly the information the formula uses. B is the main opponent; it borrows the formula's √n relation to reach n = 600, so it is not fully independent of it. C needs many observed rates from the same dataset, and its bases share articles with the target. Its result was already known when the comparison was specified.", "只有 A 與 B 使用和公式完全相同的資訊，主要對手是 B。B 縮放到 n = 600 時借用了公式的 √n 關係，因此不是完全獨立的方法。C 需要大量同資料集的實測，而且基底之間共用文章；規格訂定時，它的結果已經知道。")}</Note>
        <Note>{t("So accuracy is not the reason to use the formula. It needs no simulation and it explains why reversals happen. Where many observed rates from the same dataset exist, averaging them is slightly closer.", "因此準確度不是採用公式的理由。它的價值在於不需模擬，並能解釋反轉為何發生。已有大量同資料集實測時，直接取平均略準。")}</Note>
      </Block>
      <Block title={t("Formula error minus opponent error", "公式誤差減對手誤差")}
        figure={<Forest label={t(`Formula minus ${methodName(t, opponent)}`, `公式減 ${methodName(t, opponent)}`)} digits={3} band={0.5} lowSide={t("formula closer", "公式較準")} highSide={t("opponent closer", "對手較準")}
          rows={comparison.map((row) => ({ key: row.excluded, label: excludedName(t, row.excluded), mean: row.mean, low: row.low, high: row.high, strong: row.excluded === "none" }))} />}
        below={(
          <Details summary={t("Per-base results", "逐基底結果")}>
            <Block title={t(`Formula minus ${methodName(t, opponent)}, one dot per base, ${representationName(t, name)}`, `公式減 ${methodName(t, opponent)}，每點一個基底，${representationName(t, name)}`)}
              figure={<DeltaStrip plain label={t("Per-base error difference", "逐基底誤差差值")} format={(v) => signed(v, 1)} title={t("pp, left of zero the formula is closer", "pp，零線左側表示公式較準")}
            points={perBase.map((value, i) => ({ id: `t${i}`, delta: value, direction: directionOf(0, value), tip: { title: `t = ${i}`, rows: [{ label: t("Difference", "差值"), value: signedPp(value, 3) }] } }))} />}>
              <Note>{t(`${few} of the 1,500 calibration simulations saw fewer than 10 rises in a million. B is least stable there.`, `1,500 格校準模擬中，有 ${few} 格在一百萬次裡上升不到 10 次，這些格子的 B 最不穩定。`)}</Note>
            </Block>
            <DataTable caption={t("Errors by representation, percentage points", "各表示的誤差，單位為百分點")} rows={rows(exp1.summary)} columns={[
          { head: t("Representation", "文字表示"), cell: (r) => representationName(t, r.representation) }, { head: t("Method", "方法"), cell: (r) => methodName(t, r.predictor) }, { head: t("Mean", "平均"), cell: (r) => fixed(r.meanErrorPp, 3), numeric: true }, { head: t("Median", "中位數"), cell: (r) => fixed(r.medianErrorPp, 3), numeric: true }, { head: t("Signed", "帶正負號"), cell: (r) => signed(r.meanSignedPp, 3), numeric: true }]} />
          </Details>
        )}>
        <Segmented label={t("Opponent", "對手")} value={opponent} onChange={setOpponent} options={[{ value: "B", label: t("B, main", "B，主要") }, { value: "C", label: "C" }, { value: "A", label: "A" }]} />
        <div data-testid="exp1-main"><Note>{t(`Against B the difference is ${signedPp(main.mean, 3)} ${interval(main.low, main.high, 3)}: practically equal, with a slight edge that comes mainly from TF-IDF. Without TF-IDF it is ${signedPp(withoutTfidf.mean, 3)} ${interval(withoutTfidf.low, withoutTfidf.high, 3)} and no difference is visible. C is closer than the formula by ${pp(against.mean, 3)} ${interval(against.low, against.high, 3)}, also inside the band.`,
          `對 B 的差值為 ${signedPp(main.mean, 3)} ${interval(main.low, main.high, 3)}：實務上相當，微小優勢主要來自 TF-IDF。排除 TF-IDF 後為 ${signedPp(withoutTfidf.mean, 3)} ${interval(withoutTfidf.low, withoutTfidf.high, 3)}，看不出差別。C 比公式準 ${pp(against.mean, 3)} ${interval(against.low, against.high, 3)}，差距同樣在 ±0.5 內。`)}</Note></div>
        <Note>{t("The shaded band is ±0.5 pp, chosen in advance as practically equal. A difference counts as equal only when its whole interval lies inside. One method's own error being small says nothing about that.", "灰底為 ±0.5 個百分點，是事前選定的實務相當範圍。要整段區間都落在其中才算相當，單一方法的誤差大小不能這樣判讀。")}</Note>
      </Block>
    </>
  );
}

/* ---------- II. Formula lab ---------- */
const LAB_TICKS = [100, 1000, 10000, 100000];
function FormulaLab({ stats }: { stats: Exp2Stats }) {
  const t = useT();
  const presets = useMemo(() => REPRESENTATIONS.map((representation) => {
    const row = one(stats.bySize, { dataset: "clinc150", n: 600, representation, predictor: "known" });
    return { representation, dW: Number((row.dW as number).toFixed(3)), sPlus: Number((row.sPlus as number).toFixed(4)) };
  }), [stats]);
  const start = presets[1] ?? { dW: 0.4, sPlus: 0.02 };
  const [exponent, setExponent] = useState(Math.log10(600));
  const [r, setR] = useState<Percent>(30);
  const [dW, setDw] = useState(start.dW);
  const [sPlus, setSplus] = useState(start.sPlus);
  const n = Math.round(10 ** exponent);
  const rate = (size: number, percent: number) => reversalRate({ n: size, r: percent / 100, dW, sPlus }) as number;
  const sizes = Array.from({ length: 61 }, (_, i) => Math.round(10 ** (2 + i / 20)));
  const series: Series[] = PERCENTS.map((percent) => ({
    key: String(percent), label: `r = ${percent}%`, line: percent === r ? "solid" as const : "dotted" as const, tone: percent === r ? "ink" as const : "gray" as const,
    points: sizes.map((size) => ({ x: size, y: rate(size, percent) })),
  }));
  const preset = presets.find((p) => p.dW === dW && p.sPlus === sPlus)?.representation ?? "custom";
  return (
    <Block testId="formula-lab" figure={(
      <>
        <Legend items={[{ label: t(`current ratio, r = ${r}%`, `目前比例 r = ${r}%`), line: "solid" }, { label: t("the other two ratios", "另外兩個比例"), line: "dotted", tone: "gray" }]} />
        <LineChart label={t(`Approximate reversal rate against n. At n = ${n}: ${pct(rate(n, r))}`, `反轉率近似值與 n 的關係，n = ${n} 時為 ${pct(rate(n, r))}`)} height={430} scale="log" xTicks={LAB_TICKS} xDomain={[100, 100000]} yDomain={[0, 0.55]} xFormat={count} yFormat={(v) => pct(v, 0)} xTitle={t("texts in the set, n (log scale)", "集合篇數 n（對數刻度）")}
          rules={[{ y: 0.5, label: "50%" }]} series={series}>
          {(x, y) => <g className="tone-ink"><line className="stroke thin" x1={x(n)} x2={x(n)} y1={y(0)} y2={y(rate(n, r))} /><circle className="fill ringed" cx={x(n)} cy={y(rate(n, r))} r={7} /></g>}
        </LineChart>
      </>
    )} below={<Note>{t("Parameters held fixed, every curve of the approximation climbs toward 50% as n grows: the drop shrinks like 1/n while the random swing shrinks like 1/√n. This is a limit of the approximation, not of the true rate, which can stay far below 50% in constructed examples. Real parameters may also change with n, so this is not a claim about any dataset.", "參數固定時，n 越大，近似式的曲線越接近 50%：期望降幅約隨 1/n 縮小，隨機波動約隨 1/√n 縮小。這是近似式的極限，不是實際反轉率的性質；可以構造出實際反轉率一直遠低於 50% 的例子。真實資料的參數也可能隨 n 改變，因此這不是對任何資料集的主張。")}</Note>}>
        <div className="sliders">
          <Select label={t("Start from a representation (mean over CLINC150 bases)", "以某種表示的數值起始（CLINC150 基底平均）")} value={preset} onChange={(value) => { const p = presets.find((item) => item.representation === value); if (p) { setDw(p.dW); setSplus(p.sPlus); } }}
            options={[...presets.map((p) => ({ value: p.representation as string, label: REPRESENTATION_NAMES[p.representation] })), ...(preset === "custom" ? [{ value: "custom", label: t("Your own values", "自訂數值") }] : [])]} />
          <Slider label={<><Inline><Mi>n</Mi></Inline> {t("texts", "篇")}</>} min={2} max={5} step={0.01} value={exponent} format={() => count(n)} onChange={setExponent} />
          <Slider label={<><Inline><Dw /></Inline> {t("within-class distance", "類內平均距離")}</>} min={0.05} max={1} step={0.001} value={dW} format={(v) => fixed(v, 3)} onChange={setDw} />
          <Slider label={<><Inline><Splus /></Inline> {t("spread of mean distances", "平均距離的離散程度")}</>} min={0.005} max={0.08} step={0.0001} value={sPlus} format={(v) => fixed(v, 4)} onChange={setSplus} />
          <Segmented label={t("Replaced share r", "替換比例 r")} value={r} onChange={setR} options={PERCENTS.map((value) => ({ value, label: `${value}%` }))} />
        </div>
        <div aria-live="polite">
          <Values rows={[
            { label: t("Reversal rate, approximate", "反轉率（近似）"), value: pct(rate(n, r), 2), big: true, testId: "lab-rate" },
            { label: t("Expected change, exact", "期望變化（精確）"), value: delta(expectedChange({ n, r: r / 100, dW, sPlus })), big: true, testId: "lab-change" }]} />
        </div>
    </Block>
  );
}

/* ---------- II. Experiment 2 ---------- */
function NestedClasses({ data, base, n, corpus }: { data: Exp2; base: number; n: number; corpus: Corpus }) {
  const t = useT();
  const info = data.bases[base];
  const k = data.sizes.find((size) => size.n === n)?.classesPerDomain;
  if (!info || !k) throw new Error(`Unknown base ${base} or size ${n}`);
  const layout = useCallback((width: number): FieldLayout => {
    const most = info.classes[0]?.length ?? 0, side = width >= 460 ? 150 : 0;
    const cell = Math.min(38, (width - side) / most), row = side ? 50 : 44;
    const names = info.domains.map((domain) => (typeof domain === "string" ? domainName(t, domain) : t(`Domain ${domain}`, `領域 ${domain}`)));
    const dots = info.classes.flatMap((classes, d) => classes.map((id, i): Dot => {
      const inside = i < k, calibrated = i < 2;
      return {
        key: `${d}/${i}`, x: side + cell * (i + 0.5), y: row * d + (side ? 25 : 30), r: inside ? Math.min(9, cell * 0.3) : 2.5,
        shape: calibrated ? "square" : "dot", tone: inside ? (calibrated ? "ink" : "gray") : "pale",
        tip: { title: data.dataset === "clinc150" ? intentAt(corpus, id).name : t(`Subdomain ${id}`, `子領域 ${id}`), rows: [{ label: t("Domain", "領域"), value: names[d] as string }, { label: t("Validation texts", "驗證篇數"), value: inside ? "60" : t("not in this size", "不在此規模") }, { label: t("Fixed calibration", "固定校準"), value: calibrated ? t("10 texts", "10 篇") : t("none", "無") }] },
      };
    }));
    return { height: row * 5, dots, decoration: names.map((label, d) => <text key={label} className="row-label" x={0} y={row * d + (side ? 25 : 12)} dy="0.35em">{label}</text>) };
  }, [corpus, data.dataset, info, k, t]);
  return (
    <>
      <Legend items={[{ label: t("class with calibration texts", "有校準篇目的類別"), shape: "square" }, { label: t("class not used by fixed calibration", "固定校準未使用的類別"), shape: "dot", tone: "gray" }, { label: t("enters at a larger n", "較大規模才加入"), shape: "dot", tone: "pale", small: true }]} />
      <DotField label={t(`Classes of base ${base} at n = ${n}`, `基底 ${base} 在 n = ${n} 的類別`)} layout={layout} />
    </>
  );
}

const STYLE: Record<ScalePredictor, Pick<Series, "line" | "shape" | "tone">> = {
  fixed: { line: "solid", shape: "diamond", tone: "ink" }, growing: { line: "dashed", shape: "ring", tone: "ink" }, known: { line: "dotted", shape: "cross", tone: "gray" },
  fifty: { line: "dashed", tone: "gray" }, carry: { line: "solid", shape: "square", tone: "gray" }, scaled_carry: { line: "dotted", shape: "square", tone: "gray" },
};
const EXTRA: ScalePredictor[] = ["fifty", "carry", "scaled_carry", "known"];

function ScaleStudy({ stats, corpus }: { stats: Exp2Stats; corpus: Corpus }) {
  const t = useT();
  const [dataset, setDataset] = useState<DatasetName>("clinc150");
  const [n, setN] = useState(600);
  const [representation, setRepresentation] = useState<RepresentationOrAll>("all");
  const [percent, setPercent] = useState<PercentFilter>("all");
  const [base, setBase] = useState(0);
  const [scope, setScope] = useState<"mean" | "base">("mean");
  const [shown, setShown] = useState<ScalePredictor[]>(["fifty"]);
  const file = useData(`step3/exp2-${dataset}.json`);
  const sizes = dataset === "clinc150" ? [600, 1200, 2400, 4500] : [600, 1200, 2400];
  const change = (next: DatasetName) => { setDataset(next); if (next === "wos" && n === 4500) setN(2400); };
  return (
    <>
      <div className="controls">
        <Segmented label={t("Dataset", "資料集")} value={dataset} onChange={change} options={(["clinc150", "wos"] as const).map((value) => ({ value, label: datasetName(value) }))} />
        <Segmented label={t("Texts, n", "篇數 n")} value={n} onChange={setN} options={sizes.map((value) => ({ value, label: count(value) }))} />
        <RepresentationSelect value={representation} onChange={setRepresentation} />
        <Segmented label={t("Replaced", "替換比例")} value={percent} onChange={setPercent} options={[{ value: "all" as PercentFilter, label: t("All", "全部") }, ...PERCENTS.map((value) => ({ value: value as PercentFilter, label: `${value}%` }))]} />
      </div>
      <Load files={[file]} height={620}>{(data) => {
        const filter = { representation, percent, t: scope === "mean" ? "all" as const : base };
        const predictors: ScalePredictor[] = ["fixed", "growing", ...shown];
        const points = Object.fromEntries(predictors.map((name) => [name, scalePoints(data, name, filter)])) as Record<ScalePredictor, ReturnType<typeof scalePoints>>;
        // Carrying the n = 600 rate is exact at n = 600 by definition, so its line starts at the next size.
        const usable = (name: ScalePredictor) => points[name].filter((p) => p.n > 600 || (name !== "carry" && name !== "scaled_carry"));
        const now = points.fixed.find((p) => p.n === n), growing = points.growing.find((p) => p.n === n), size = data.sizes.find((s) => s.n === n);
        if (!now || !growing || !size) throw new Error(`No size ${n}`);
        return (
          <>
            <Block title={t("Which classes each size contains", "各規模包含哪些類別")} below={<Note>{t(`Base t = ${base}: 5 domains × ${size.classesPerDomain} classes × 60 texts = ${count(n)}. Every smaller size is contained in the larger one. Fixed calibration uses 10 texts from each of the first two classes per domain. Growing calibration uses 10 texts from every selected class.`, `基底 t = ${base}：5 個領域 × ${size.classesPerDomain} 類 × 60 篇 = ${count(n)}。較小規模都包含在較大規模內，固定校準從每個領域的前兩個類別各取 10 篇；增量校準則從所有選中的類別各取 10 篇。`)}</Note>} figure={<NestedClasses data={data} base={base} n={n} corpus={corpus} />}>
              <div className="side-controls">
              <Select label={t("Base", "基底")} value={base} onChange={setBase} options={Array.from({ length: 100 }, (_, value) => ({ value, label: `t = ${value}` }))} />
              <Segmented label={t("Numbers and charts show", "數值與圖表顯示")} value={scope} onChange={setScope} options={[{ value: "mean", label: t("Mean of 100 bases", "100 個基底平均") }, { value: "base", label: t("This base only", "僅此基底") }]} />
              </div>
              <div className="readout" data-testid="scale-readout">
                <h3>{scope === "mean" ? t(`Mean of 100 bases, n = ${count(n)}`, `100 個基底平均，n = ${count(n)}`) : t(`Base t = ${base} only, n = ${count(n)}`, `僅基底 t = ${base}，n = ${count(n)}`)}</h3>
                <div><span>{predictorName(t, "empirical")}</span><span className="big">{pct(now.actual, 2)}</span><span /></div>
                <div><span>{predictorName(t, "fixed")}</span><span className="big">{pct(now.predicted, 2)}</span><span className="change muted">{t("error", "誤差")} {pp(now.errorPp)}</span></div>
                <div><span>{t(`Growing, ${size.growing.texts} texts`, `增量校準，${size.growing.texts} 篇`)}</span><span className="big">{pct(growing.predicted, 2)}</span><span className="change muted">{t("error", "誤差")} {pp(growing.errorPp)}</span></div>
              </div>
            </Block>
            <Block title={t("Reversal rate and error as classes are added", "類別增加時的反轉率與誤差")} figure={(
              <div className="panels two">
                <div><h4>{t("Reversal rate", "反轉率")}</h4><LineChart label={t("Reversal rate by n", "各規模的反轉率")} scale="log" height={300} xTicks={sizes} xFormat={count} yFormat={(v) => pct(v, 0)} xTitle={t("n (log scale)", "n（對數刻度）")} yDomain={[0, 0.55]}
                  series={[...predictors.map((name) => ({ key: name, label: predictorName(t, name), ...STYLE[name], points: (name === "carry" || name === "scaled_carry" ? usable(name) : points[name]).map((p) => ({ x: p.n, y: p.predicted })) })), { key: "actual", label: predictorName(t, "empirical"), line: "none", shape: "dot", points: points.fixed.map((p) => ({ x: p.n, y: p.actual })) }]} /></div>
                <div><h4>{t("Mean absolute error", "平均絕對誤差")}</h4><LineChart label={t("Mean absolute error by n", "各規模的平均絕對誤差")} scale="log" height={300} xTicks={sizes} xFormat={count} yFormat={(v) => fixed(v, v % 1 ? 1 : 0)} xTitle={t("n (log scale), error in pp", "n（對數刻度），誤差單位 pp")}
                  series={predictors.map((name) => ({ key: name, label: predictorName(t, name), ...STYLE[name], points: usable(name).map((p) => ({ x: p.n, y: p.errorPp })) }))} /></div>
              </div>
            )}>
            <Legend items={[{ label: predictorName(t, "empirical"), shape: "dot" }, ...predictors.map((name) => ({ label: predictorName(t, name), ...STYLE[name] })).map(({ line, ...rest }) => ({ ...rest, line: line as "solid" }))]} />
            <fieldset className="checks"><legend>{t("Also show", "另外顯示")}</legend>
              {EXTRA.map((name) => <label key={name}><input type="checkbox" checked={shown.includes(name)} onChange={(event) => setShown(event.target.checked ? [...shown, name] : shown.filter((item) => item !== name))} /> {predictorName(t, name)}</label>)}
            </fieldset>
            <Note>{t("Known parameters use the validation texts themselves. They locate the source of error and cannot be used to predict. In an exploratory check their small, steady error is close to the noise of 10,000 simulations, so in these conditions most error comes from calibration. Both carry methods use the 600 observed texts of the same base, far more than 100, and are exact at n = 600 by definition, so their lines start at 1,200.", "「參數已知」直接使用驗證文字，只用來找出誤差來源，不能拿來預測。探索性檢查顯示，它的誤差小而穩定，接近 10,000 次模擬本身的雜訊；在測過的條件下，誤差主要來自校準。兩種沿用法都用到同基底 600 篇的實測，遠多於 100 篇；它們在 n = 600 依定義零誤差，因此線從 1,200 開始。")}
              {dataset === "wos" && <> {t("WOS is descriptive: it has no main comparison and no size above 2,400.", "WOS 只供描述：沒有主要比較，也沒有大於 2,400 的規模。")}</>}</Note>
            </Block>
          </>
        );
      }}</Load>
      <ScaleResults stats={stats} dataset={dataset} representation={representation} />
    </>
  );
}

function ScaleResults({ stats, dataset, representation }: { stats: Exp2Stats; dataset: DatasetName; representation: RepresentationOrAll }) {
  const t = useT();
  const key = { dataset: "clinc150" as const, n: 4500, setting: "fixed" as const, opponent: "fifty" as const };
  const main = one(stats.comparisons, { ...key, excluded: "none" });
  const at = (predictor: ScalePredictor) => one(stats.bySize, { dataset: "clinc150", n: 4500, representation: "all", predictor });
  // Share of the mean advantage that comes from TF-IDF, one of five equally weighted representations.
  const tfidfShare = one(stats.bySize, { dataset: "clinc150", n: 4500, representation: "tfidf", predictor: "fifty" }).fixedMinusPp / 5 / main.mean;
  const domains = rows(stats.domains), means = domains.map((row) => row.mean);
  const sizes = dataset === "clinc150" ? [600, 1200, 2400, 4500] : [600, 1200, 2400];
  const ratio = (predictor: "fixed" | "growing", field: "dWRatio" | "sPlusRatio") => sizes.map((n) => ({ x: n, y: one(stats.bySize, { dataset, n, representation, predictor })[field] as number }));
  return (
    <Block title={t("Main comparison: CLINC150, n = 4,500, 100 fixed calibration texts against always 50%", "主要比較：CLINC150、n = 4,500、固定 100 篇校準，對「一律 50%」")}
      figure={<Forest label={t("Fixed calibration minus always 50%", "固定校準減一律 50%")} lowSide={t("formula closer", "公式較準")} highSide={t("50% closer", "50% 較準")}
          rows={FAMILIES.map((excluded) => { const row = one(stats.comparisons, { ...key, excluded }); return { key: excluded, label: excludedName(t, excluded), mean: row.mean, low: row.low, high: row.high, strong: excluded === "none" }; })} />}
      below={(
        <>
          <Details summary={t("Where the error comes from: estimated against true parameters", "誤差從哪裡來：估計參數與真值")}>
            <Legend items={[{ label: t("Fixed 100 texts", "固定 100 篇"), ...STYLE.fixed as { line: "solid" }, shape: "diamond" }, { label: t("Growing", "增量校準"), line: "dashed", shape: "ring" }]} />
            <div className="panels two">
              {(["dWRatio", "sPlusRatio"] as const).map((field) => (
                <div key={field}><h4><>{field === "dWRatio" ? <Inline><Dw /></Inline> : <Inline><Splus /></Inline>} {t(": estimate ÷ true value", "：估計值 ÷ 真值")} <span className="muted">{datasetName(dataset)}, {representationName(t, representation)}</span></></h4>
                  <LineChart label={t("Ratio of estimated to true parameter by n", "各規模的估計值與真值比")} height={240} scale="log" xTicks={sizes} xFormat={count} yFormat={(v) => fixed(v, 2)} xTitle="n" yDomain={[0.85, 1.25]} rules={[{ y: 1, label: t("equal", "相等") }]}
                    series={(["fixed", "growing"] as const).map((name) => ({ key: name, label: predictorName(t, name), ...STYLE[name], points: ratio(name, field) }))} />
                </div>
              ))}
            </div>
            <Note>{t("d_w hardly changes as classes are added. The true s⁺ falls for TF-IDF and MiniLM, so an estimate from ten classes ends up too high. Calibrating every class removes most of the gap, but it also uses more texts, and this experiment cannot separate the two effects.", "類別增加時，d_w 幾乎不變；TF-IDF 與 MiniLM 的真實 s⁺ 會下降，只看 10 類的估計因此偏高。每類都校準後，偏離大多消失，但總篇數也同時增加，本實驗無法分開兩種影響。")}</Note>
          </Details>
          <Details summary={t("Tables: all comparisons, domains and overlap", "表格：全部比較、領域與重疊")}>
            <DataTable caption={t("Paired error differences, calibration setting minus opponent, pp", "配對誤差差值，校準設定減對手，單位 pp")} rows={rows(stats.comparisons).filter((r) => r.dataset === dataset)} columns={[
              { head: "n", cell: (r) => count(r.n), numeric: true }, { head: t("Setting", "設定"), cell: (r) => predictorName(t, r.setting) }, { head: t("Opponent", "對手"), cell: (r) => predictorName(t, r.opponent) }, { head: t("Families", "模型家族"), cell: (r) => excludedName(t, r.excluded) }, { head: t("Difference, 95% interval", "差值與 95% 區間"), cell: (r) => `${signed(r.mean, 3)} ${interval(r.low, r.high, 3)}`, numeric: true }]} />
            <DataTable caption={t("Main comparison without the bases that contain a domain", "排除含有某領域的基底後的主要比較")} rows={domains} columns={[{ head: t("Domain left out", "排除的領域"), cell: (r) => domainName(t, r.domain) }, { head: t("Bases kept", "保留基底"), cell: (r) => r.bases, numeric: true }, { head: t("Difference", "差值"), cell: (r) => signedPp(r.mean, 3), numeric: true }]} />
            <DataTable caption={t("Validation texts shared by two bases", "兩個基底共有的驗證篇數")} rows={rows(stats.overlap)} columns={[{ head: t("Dataset", "資料集"), cell: (r) => datasetName(r.dataset) }, { head: "n", cell: (r) => count(r.n), numeric: true }, { head: t("Mean", "平均"), cell: (r) => fixed(r.mean, 1), numeric: true }, { head: t("Share", "占比"), cell: (r) => pct(r.share), numeric: true }, { head: t("Maximum", "最大"), cell: (r) => count(r.maximum), numeric: true }, { head: t("Distinct texts", "不同篇數"), cell: (r) => count(r.distinct), numeric: true }]} />
            <Note>{t("Larger sizes overlap more, so their intervals understate uncertainty.", "規模越大重疊越多，區間會低估不確定性。")}</Note>
          </Details>
        </>
      )}>
      <div data-testid="exp2-primary">
        <Values rows={[
          { label: t("Paired difference", "配對差值"), value: signedPp(main.mean), big: true, detail: `${t("95% interval", "95% 區間")} ${interval(main.low, main.high)}` },
          { label: t("Observed rate", "實測反轉率"), value: pct(at("fixed").meanActual) }, { label: t("Formula predicts", "公式預測"), value: pct(at("fixed").meanPredicted) },
          { label: t("Mean formula error", "公式平均誤差"), value: pp(at("fixed").meanErrorPp) }, { label: t("Error of always 50%", "一律 50% 的誤差"), value: pp(at("fifty").meanErrorPp) }]} />
      </div>
      <Note>{t(`About ${pct(tfidfShare, 0)} of the average advantage comes from TF-IDF. Without it the difference is smaller and still below zero.`, `平均優勢約 ${pct(tfidfShare, 0)} 來自 TF-IDF。排除後差距縮小，但仍低於零。`)}</Note>
      <Note>{t(`Leaving out all bases that contain any one domain gives ${fixed(Math.min(...means), 2)} to ${fixed(Math.max(...means), 2)} pp. The conclusion covers this design and these data. The measured rates rose with n at the sizes tested, but sizes above 4,500 were not measured, and the true rate need not approach 50%.`,
        `逐一排除含有某領域的基底，結果為 ${fixed(Math.min(...means), 2)} 至 ${fixed(Math.max(...means), 2)} pp。結論限於這個設計與資料。測過的規模中，實測反轉率隨 n 上升；大於 4,500 的規模沒有實測，實際反轉率也不一定會接近 50%。`)}</Note>
    </Block>
  );
}

/* ---------- III. Calibration cost ---------- */
function CalibrationCost({ part, data, primary }: { part: "3a" | "3b"; data: Exp3a | Exp3b; primary?: Exp3a["comparisons"] }) {
  const t = useT();
  const [name, setName] = useState<RepresentationOrAll>("all");
  const [measure, setMeasure] = useState<"error" | "bias">("error");
  const sizes = data.sizes.map((size) => size.texts);
  const [texts, setTexts] = useState(part === "3a" ? 50 : 200);
  const summary = rows(data.summary as Exp3b["summary"]).filter((row) => row.representation === name).sort((a, b) => a.texts - b.texts);
  const value = (row: (typeof summary)[number]) => (measure === "error" ? row.meanErrorPp : row.meanSignedPp);
  const index = summary.findIndex((row) => row.texts === texts), row = summary[index], before = summary[index - 1];
  if (!row) throw new Error(`No calibration size ${texts}`);
  const main = primary && one(primary, { excluded: "none" });
  return (
    <div data-testid={`exp${part}`}>
      <div className="controls">
        <Segmented label={t("Calibration texts", "校準篇數")} value={texts} onChange={setTexts} options={sizes.map((size) => ({ value: size, label: size }))} />
        <RepresentationSelect value={name} onChange={setName} />
        <Segmented label={t("Measure", "量度")} value={measure} onChange={setMeasure} options={[{ value: "error", label: t("Absolute error", "絕對誤差") }, { value: "bias", label: t("Signed error", "帶正負號") }]} />
      </div>
      <Block title={measure === "error" ? t("Mean absolute error by calibration size", "各校準篇數的平均絕對誤差") : t("Mean signed error by calibration size", "各校準篇數的平均帶號誤差")}
        figure={<LineChart label={summary.map((r) => t(`${r.texts} texts: ${fixed(value(r), 2)} pp`, `${r.texts} 篇：${fixed(value(r), 2)} pp`)).join("; ")} height={280} xTicks={sizes} xDomain={part === "3a" ? [10, 110] : [60, 440]} xFormat={(v) => String(v)} yFormat={(v) => fixed(v, v % 1 ? 1 : 0)} xTitle={t("calibration texts per base, error in pp", "每個基底的校準篇數，誤差單位 pp")}
          {...(measure === "bias" ? { rules: [{ y: 0, label: t("no bias", "無偏差") }] } : {})} series={[{ key: part, label: measure === "error" ? t("Mean absolute error", "平均絕對誤差") : t("Mean signed error", "平均帶號誤差"), line: "solid", shape: "dot", points: summary.map((r) => ({ x: r.texts, y: value(r) })) }]}>
          {(x, y) => <circle className="selected" cx={x(row.texts)} cy={y(value(row))} r={10} />}
        </LineChart>}>
        <div className="readout" aria-live="polite">
          <div><span>{t("Calibration", "校準")}</span><span className="big">{texts} {t("texts", "篇")}</span><span className="change muted">{t(`${row.perClass} per class`, `每類 ${row.perClass} 篇`)}</span></div>
          <div><span>{t("Mean absolute error", "平均絕對誤差")}</span><span className="big">{pp(row.meanErrorPp)}</span><span className="change muted">{t("signed ", "帶號 ")}{signedPp(row.meanSignedPp)}</span></div>
          <div><span>{before ? t(`Gain from ${before.texts} to ${texts} texts`, `由 ${before.texts} 增至 ${texts} 篇的改善`) : t("Smallest size in this part", "本部分的最小規模")}</span><span className="big">{before ? pp(before.meanErrorPp - row.meanErrorPp) : "–"}</span><span className="change muted">{before ? t(`${fixed((before.meanErrorPp - row.meanErrorPp) / (texts - before.texts) * 10, 2)} pp per 10 texts`, `每 10 篇 ${fixed((before.meanErrorPp - row.meanErrorPp) / (texts - before.texts) * 10, 2)} pp`) : ""}</span></div>
        </div>
      </Block>
      <Block title={t("Error minus the error with 100 texts of this part", "誤差減去本部分 100 篇的誤差")}
        figure={<Forest label={t("Paired difference from 100 texts", "與 100 篇的配對差值")} {...(part === "3a" ? { band: 0.5 } : {})} lowSide={t("closer than 100", "比 100 篇準")} highSide={t("worse than 100", "比 100 篇差")}
          rows={summary.filter((r) => r.texts !== 100).map((r) => ({ key: String(r.texts), label: t(`${r.texts} texts`, `${r.texts} 篇`), mean: r.minusReferencePp, low: r.lowPp, high: r.highPp, strong: part === "3a" && r.texts === 50 && name === "all" }))} />} below={primary && <Details summary={t("Main comparison without one model family", "逐一排除模型家族的主要比較")}><Forest label={t("50 minus 100 texts", "50 篇減 100 篇")} band={0.5} rows={rows(primary).map((r) => ({ key: r.excluded, label: excludedName(t, r.excluded), mean: r.mean, low: r.low, high: r.high, strong: r.excluded === "none" }))} /></Details>}>
        {main && <Note>{t(
        `Main comparison, 50 against 100 texts: ${signedPp(main.mean)}, 95% interval ${interval(main.low, main.high)}. The upper end is ${main.high < 0.5 ? "below" : "above"} the 0.5 pp margin, so half the calibration ${main.high < 0.5 ? "meets" : "does not meet"} the non-inferiority rule. That is not proof that at least 100 texts are needed.`,
        `主要比較，50 篇對 100 篇：${signedPp(main.mean)}，95% 區間 ${interval(main.low, main.high)}。上限${main.high < 0.5 ? "低於" : "高於"} 0.5 pp 的界線，因此校準減半${main.high < 0.5 ? "符合" : "不符合"}非劣性條件。這不等於證明至少需要 100 篇。`)}</Note>}
        {!main && <Note>{t("Descriptive only. The differences compare sizes inside this part, on the same bases.", "只供描述。差值是在本部分的同一批基底內比較不同篇數。")}</Note>}
      </Block>
    </div>
  );
}

export default function Formula() {
  const t = useT();
  const exp1 = useData("step3/exp1.json"), predictions = useData("step2/predictions.json"), results = useData("step2/results.json"), baseline = useData("step2/baseline.json");
  const exp2 = useData("step3/exp2-stats.json"), corpus = useData("corpus/clinc150.json"), exp3a = useData("step3/exp3a.json"), exp3b = useData("step3/exp3b.json");
  return (
    <div className="page">
      <PageHead kicker={t("Follow-up, Step 3", "後續研究 · Step 3")} title={t("Where does the formula earn its keep?", "公式在哪裡真正有用？")}
        jumps={[{ id: "methods", label: t("I. Against other methods", "I. 與其他方法比較") }, { id: "lab", label: t("II. Formula lab", "II. 公式實驗室") }, { id: "scale", label: t("II. Larger sets", "II. 規模外推") }, { id: "cost", label: t("III. Calibration cost", "III. 校準成本") }]}>
        <p>{t("Three tests designed after seeing the Step 2 results, each with rules committed before it ran. They ask whether simulation does as well, whether 100 texts still work for 4,500, and how few would do.", "三項檢驗都在看過 Step 2 結果後設計，規則在執行前提交。它們分別問：直接模擬是否一樣好、100 篇能否用於 4,500 篇，以及最少需要幾篇。")}</p>
      </PageHead>
      <Section id="methods" title={t("I. The same 100 texts, used differently", "I. 同樣 100 篇，不同用法")}>
        <CheckStatus experiment="exp1" />
        <Load files={[exp1, predictions, results, baseline]} height={620}>{(e, p, r, b) => <Methods exp1={e} predictions={p} results={r} baseline={b} />}</Load>
      </Section>
      <Section id="lab" title={t("II. Formula lab", "II. 公式實驗室")} intro={<p>{t("A sandbox. The sliders feed the formula alone, and nothing here is an experimental result.", "這是沙盒。滑桿只輸入公式，這裡的數字都不是實驗結果。")}</p>}>
        <Load files={[exp2]} height={420}>{(stats) => <FormulaLab stats={stats} />}</Load>
        <Block title={t("The two formulas behind it", "背後的兩條公式")} figure={<><ExpectedFormula /><ReversalFormula /></>}>
          <Note>{t("The first, the expected change, is exact for the uniform replacement design.", "第一條是期望變化，在均勻替換設計下精確成立。")}</Note>
          <Note>{t("The second is a normal approximation without the second-order fluctuation. At r = 0 the expression tends to 50%, but nothing is replaced and the true rate is 0, so that case is not offered.", "第二條是忽略二次項波動的常態近似。r = 0 時式子趨近 50%，但沒有任何替換，真實反轉率是 0，因此不提供這個選項。")}</Note>
        </Block>
      </Section>
      <Section id="scale" title={t("II. From 600 texts to 4,500", "II. 從 600 篇到 4,500 篇")} intro={<p>{t("Real results. Each base keeps five domains and 60 texts per class and gains classes. Can 100 texts from the first ten classes still predict the reversal rate?", "真實結果。每個基底固定 5 個領域、每類 60 篇，只增加類別數。只看最先 10 類的 100 篇，還能預測反轉率嗎？")}</p>}>
        <CheckStatus experiment="exp2" />
        <Load files={[exp2, corpus]} height={620}>{(stats, words) => <ScaleStudy stats={stats} corpus={words} />}</Load>
      </Section>
      <Section id="cost" title={t("III. How much calibration is enough?", "III. 需要多少校準？")} intro={<p>{t("Two separate experiments. They use different splits and different eligible subdomains, so their error levels must not be compared or joined into one curve.", "這是兩個獨立實驗。兩者的切分與合格子領域都不同，誤差高低不能互比，也不能接成一條曲線。")}</p>}>
        <h3 className="part">{t("3A. Fewer than 100, on the Step 2 split", "3A. 少於 100 篇，沿用 Step 2 切分")}</h3>
        <CheckStatus experiment="exp3a" />
        <Load files={[exp3a]} height={420}>{(data) => <CalibrationCost part="3a" data={data} primary={data.comparisons} />}</Load>
        <h3 className="part">{t("3B. More than 100, on a new split", "3B. 多於 100 篇，使用新切分")}</h3>
        <CheckStatus experiment="exp3b" />
        <Load files={[exp3b]} height={420}>{(data) => (
          <>
            <CalibrationCost part="3b" data={data} />
            <Note>{t(`3B was run after 3A was seen. It is descriptive, has no main comparison, and does not say how many texts are enough or best. Only the ${data.eligibleSubdomains.needs100} subdomains with at least 100 usable abstracts qualify, against ${data.eligibleSubdomains.needs70} in Step 2.`, `3B 是看過 3A 後才決定執行，只供描述，沒有主要比較，也不說明幾篇才夠或最好。只有 ${data.eligibleSubdomains.needs100} 個可用摘要達 100 篇的子領域合格，Step 2 則為 ${data.eligibleSubdomains.needs70} 個。`)}</Note>
          </>
        )}</Load>
        <Load files={[exp3a, exp2, exp3b]} height={60}>{(a, scale, b) => {
          const first = one(a.summary, { representation: "all", texts: 100 }).meanErrorPp, second = one(scale.bySize, { dataset: "wos", n: 600, representation: "all", predictor: "fixed" }).meanErrorPp, third = one(b.summary, { representation: "all", texts: 100 }).meanErrorPp;
          return <Note>{t(`Why 100 WOS texts give three numbers on this page: ${fixed(first, 2)} on the Step 2 bases (Experiments 1 and 3A), ${fixed(second, 2)} on the new bases of Experiment 2, and ${fixed(third, 2)} on the bases of 3B, whose classes must hold more texts. The formula is the same; the sampled bases differ.`, `同樣是 100 篇 WOS，本頁有三個誤差數字：Step 2 的基底為 ${fixed(first, 2)}（實驗 1、3A），實驗 2 重新抽樣的基底為 ${fixed(second, 2)}，3B 的基底為 ${fixed(third, 2)}，它的類別需要更多篇數。公式相同，差別在抽到的基底。`)}</Note>;
        }}</Load>
        <Sources items={[["docs/followup/step3.md", t("Step 3 report", "Step 3 報告")], ["outputs/followup/step3/exp1/comparisons.csv", t("Experiment 1 comparisons", "實驗 1 比較")], ["outputs/followup/step3/exp2-results/comparisons.csv", t("Experiment 2 comparisons", "實驗 2 比較")], ["outputs/followup/step3/exp3a/by_size.csv", t("Experiment 3A errors", "實驗 3A 誤差")], ["outputs/followup/step3/exp3b-results/by_size.csv", t("Experiment 3B errors", "實驗 3B 誤差")], ["docs/followup/protocol-step3.md", t("Step 3 protocol", "Step 3 規格")]]} />
      </Section>
    </div>
  );
}
