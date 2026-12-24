import { useMemo, useState } from "react";
import { DrawNote, RunnerControls } from "../components/RunnerControls";
import { Load, Segmented, Select } from "../components/controls";
import { fixed, score } from "../components/format";
import { IntentGrid } from "../components/IntentGrid";
import { Block, CheckStatus, DataTable, Details, Note, PageHead, Section, Sources, Values } from "../components/page";
import { LevelPlot } from "../components/plots";
import { extent, Legend } from "../components/chart";
import { COURSE_METRICS, REPRESENTATIONS, type Corpus, type CourseAB, type CourseMetric, type LevelSubset, type Representation } from "../data/contracts";
import { useData } from "../data/load";
import { courseMetricIndex, mean, one, repIndex, rows } from "../data/select";
import { metricName, metricShort, REPRESENTATION_NAMES } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { useRunner } from "../runner/useRunner";

type Experiment = "A" | "B";
const LEVELS: Record<Experiment, number[]> = { A: [10, 30, 50, 100, 150], B: [1, 2, 5, 10] };
const SIZES = [300, 600];

function valueOf(subset: LevelSubset, representation: Representation, metric: CourseMetric) {
  return subset.scores[repIndex(representation)]?.[courseMetricIndex(metric)] as number;
}

function Sampler({ experiment, data, corpus }: { experiment: Experiment; data: CourseAB; corpus: Corpus }) {
  const t = useT();
  const levels = LEVELS[experiment];
  const [n, setN] = useState(300);
  const [level, setLevel] = useState(experiment === "A" ? 30 : 1);
  const [representation, setRepresentation] = useState<Representation>("minilm");
  const pool = useMemo(() => data.subsets.filter((s) => s.experiment === experiment && s.n === n), [data, experiment, n]);
  const ids = useMemo(() => pool.filter((s) => s.level === level).map((s) => s.id), [pool, level]);
  // The representation is not in the key: all five score the same drawn subset, so a switch rescores it.
  const runner = useRunner(`${experiment}/n${n}/level${level}`, ids);
  const byId = useMemo(() => new Map(pool.map((s) => [s.id, s])), [pool]);
  const current = runner.state.selected ? byId.get(runner.state.selected) : undefined;
  const lit = useMemo(() => new Set(current?.intents), [current]);
  const order = useMemo(() => new Map(current?.intents.map((intent, i) => [intent, i])), [current]);
  const drawn = levels.flatMap((value) => runner.store[`${experiment}/n${n}/level${value}`]?.revealed.map((id) => byId.get(id) as LevelSubset) ?? []);
  const what = experiment === "A" ? t("Intents", "意圖數") : t("Domains", "領域數");

  return (
    <>
      <div className="controls">
        <Segmented label={what} value={level} onChange={setLevel} options={levels.map((value) => ({ value, label: value }))} />
        <Segmented label={t("Sentences in the subset", "子集句數")} value={n} onChange={setN} options={SIZES.map((value) => ({ value, label: value }))} />
        <Select label={t("Representation", "文字表示")} value={representation} onChange={setRepresentation} options={REPRESENTATIONS.map((value) => ({ value, label: REPRESENTATION_NAMES[value] }))} />
      </div>
      <Block testId="runner" below={<DrawNote />} figure={(
        <IntentGrid key={`${n}-${level}-${current?.id ?? "none"}`} corpus={corpus} lit={lit} order={order} {...(current ? { perIntent: current.perIntent } : {})}
          label={current ? t(`Intents in subset ${current.id}`, `子集 ${current.id} 的意圖`) : t("No subset drawn. All 150 intents are unlit.", "尚未抽出子集，150 個意圖都未亮起。")} />
      )}>
        <RunnerControls runner={runner} unit={["subsets at this level", "份此條件的子集"]} describe={(id) => id} />
        <div className="readout" data-testid="readout">
          {COURSE_METRICS.map((metric) => {
            const seen = runner.state.revealed.map((id) => valueOf(byId.get(id) as LevelSubset, representation, metric));
            return (
              <div key={metric}>
                <span>{metricName(t, metric)}</span>
                <span className="big">{current ? score(valueOf(current, representation, metric)) : "–"}</span>
                <span className="change muted">{seen.length ? t(`mean ${score(mean(seen) as number)}`, `平均 ${score(mean(seen) as number)}`) : ""}</span>
              </div>
            );
          })}
        </div>
        <Note>{current
          ? t(`Subset ${current.id}, seed ${current.seed}: ${current.intents.length} intents × ${current.perIntent} sentences = ${current.n}. Each lit dot is an intent, not a sentence.`,
            `子集 ${current.id}，種子 ${current.seed}：${current.intents.length} 個意圖 × ${current.perIntent} 句 = ${current.n} 句。每個亮點是一個意圖，不是一句話。`)
          : t("Draw a subset to light up the intents it used.", "抽出一份子集，看它用了哪些意圖。")}</Note>
      </Block>
      <Block title={t(`What you have drawn so far, n = ${n}, ${REPRESENTATION_NAMES[representation]}`, `目前抽到的子集，n = ${n}，${REPRESENTATION_NAMES[representation]}`)}
        figure={(
          <div className="multiples roomy">
            {COURSE_METRICS.map((metric) => (
              <div key={metric}>
                <h4>{metricShort(t, metric)}</h4>
                <LevelPlot label={t(`${metricName(t, metric)} of ${drawn.length} drawn subsets by level`, `已抽出 ${drawn.length} 份子集的${metricName(t, metric)}`)}
                  levels={levels} xTitle={what} highlight={current?.id ?? null}
                  domain={extent(pool.map((s) => valueOf(s, representation, metric)))}
                  points={drawn.map((s) => ({ id: s.id, level: s.level, value: valueOf(s, representation, metric) }))}
                  means={levels.flatMap((value) => { const m = mean(drawn.filter((s) => s.level === value).map((s) => valueOf(s, representation, metric))); return m === null ? [] : [{ level: value, mean: m }]; })} />
              </div>
            ))}
          </div>
        )}>
        <Values rows={levels.map((value) => ({ label: `${what} ${value}`, value: t(`${drawn.filter((s) => s.level === value).length} / 30 drawn`, `已抽 ${drawn.filter((s) => s.level === value).length} / 30`) }))} />
        <Note>{t("Change the level and keep drawing to fill the other columns. Each level is drawn on its own; nobody added intents to one growing subset.", "切換條件後繼續抽，就能填滿其他欄。每個條件各自獨立抽樣，不是在同一份子集上逐步增加。")}</Note>
      </Block>
    </>
  );
}

function Results({ experiment, data }: { experiment: Experiment; data: CourseAB }) {
  const t = useT();
  const levels = LEVELS[experiment];
  const [n, setN] = useState(300);
  const [metric, setMetric] = useState<CourseMetric>(experiment === "A" ? "pairwise" : "nearest_neighbor");
  const what = experiment === "A" ? t("Intents", "意圖數") : t("Domains", "領域數");
  const key = { n, experiment, metric };
  return (
    <Block title={t(`${metricName(t, metric)} by condition, n = ${n}`, `各條件的${metricName(t, metric)}，n = ${n}`)}
      figure={(
        <div className="multiples roomy">
          {REPRESENTATIONS.map((representation) => {
            const points = data.subsets.filter((s) => s.experiment === experiment && s.n === n).map((s) => ({ id: s.id, level: s.level, value: valueOf(s, representation, metric) }));
            const means = rows(data.summary).filter((r) => r.experiment === experiment && r.n === n && r.metric === metric && r.representation === representation);
            return (
              <div key={representation}><h4>{REPRESENTATION_NAMES[representation]}</h4>
                <LevelPlot label={t(`${REPRESENTATION_NAMES[representation]}: ${means.map((m) => `${m.level}: ${score(m.mean)}`).join(", ")}`, `${REPRESENTATION_NAMES[representation]}：${means.map((m) => `${m.level}：${score(m.mean)}`).join("，")}`)}
                  levels={levels} xTitle={what} points={points} means={means}
                  domain={extent([...points.map((p) => p.value), ...means.flatMap((m) => [m.mean - m.sd, m.mean + m.sd])])} height={210} />
              </div>
            );
          })}
          <div className="multiples-legend"><Legend items={[{ label: t("one subset", "一份子集"), shape: "dot", tone: "gray", small: true }, { label: t("mean ± 1 sample SD", "平均 ± 1 個樣本標準差"), shape: "dot", line: "solid" }]} /></div>
        </div>
      )}
      below={(
      <Details summary={t("Table: means, standard deviations and adjacent Cliff's δ", "表格：平均、標準差與相鄰條件的 Cliff's δ")}>
          <DataTable caption={`${metricName(t, metric)}, n = ${n}`}
            rows={rows(data.summary).filter((r) => r.experiment === experiment && r.n === n && r.metric === metric).sort((a, b) => repIndex(a.representation) - repIndex(b.representation) || a.level - b.level)}
            columns={[
              { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] },
              { head: what, cell: (r) => r.level, numeric: true }, { head: t("Subsets", "子集數"), cell: (r) => r.count, numeric: true },
              { head: t("Mean", "平均"), cell: (r) => score(r.mean), numeric: true }, { head: t("Sample SD", "樣本標準差"), cell: (r) => score(r.sd), numeric: true },
              { head: t("Cliff's δ against the level below", "與前一條件的 Cliff's δ"), numeric: true, cell: (r) => { const lower = levels[levels.indexOf(r.level) - 1]; return lower === undefined ? "–" : fixed(one(data.cliffs, { ...key, representation: r.representation, lower, higher: r.level }).delta, 3); } },
            ]} />
        </Details>
      )}>
      <div className="side-controls">
        <Segmented label={t("Metric", "指標")} value={metric} onChange={setMetric} options={COURSE_METRICS.map((value) => ({ value, label: metricShort(t, value) }))} />
        <Segmented label={t("Sentences in the subset", "子集句數")} value={n} onChange={setN} options={SIZES.map((value) => ({ value, label: value }))} />
      </div>
      <Values rows={REPRESENTATIONS.map((representation) => { const rho = one(data.spearman, { ...key, representation }).rho; return { label: `ρ, ${REPRESENTATION_NAMES[representation]}`, value: rho === null ? "–" : fixed(rho, 2) }; })} />
      <Note>{t("ρ is Spearman's correlation between the level and the mean. The bars are standard deviations, not confidence intervals. Each panel has its own scale, because raw scores cannot be compared across representations.",
        "ρ 是條件與平均分數的 Spearman 相關。線段是標準差，不是信賴區間。不同表示的原始分數不能互相比較，因此每張圖各有刻度。")}</Note>
    </Block>
  );
}

export default function LevelStudy({ experiment }: { experiment: Experiment }) {
  const t = useT();
  const data = useData("course/ab.json");
  const corpus = useData("corpus/clinc150.json");
  const isA = experiment === "A";
  return (
    <div className="page">
      <PageHead kicker={isA ? t("Course study, Experiment A", "課程研究 · 實驗 A") : t("Course study, Experiment B", "課程研究 · 實驗 B")}
        title={isA ? t("More intents, higher scores?", "意圖越多，分數越高嗎？") : t("The same ten intents, spread wider", "同樣十個意圖，分散到更多領域")}
        apparatus={t("Draw scored subsets", "抽取已計分的子集")} jumps={[{ id: "results", label: t("Full results", "完整結果") }, { id: "reading", label: t("How to read them", "如何解讀") }]}>
        <p>{isA
          ? t("Ten domains stay fixed while the number of intents grows from 10 to 150. Choose a level and draw the subsets the study scored.", "固定 10 個領域，意圖數由 10 增加到 150。選一個條件，抽出研究實際計分過的子集。")
          : t("Every subset has ten intents. Only the number of domains they come from changes, from 1 to 10. Watch the ten lit dots spread over more rows.", "每份子集都有 10 個意圖，只改變它們來自幾個領域，由 1 到 10。留意十個亮點如何分散到更多列。")}</p>
      </PageHead>
      <Load files={[data, corpus]} height={600}>{(ab, words) => (
        <>
          <Sampler experiment={experiment} data={ab} corpus={words} />
          <Section id="results" title={t("Full results", "完整結果")} intro={
            <p>{isA
              ? t(`Condition means rise with the number of intents in all ${rows(ab.spearman).filter((r) => r.experiment === "A").length} combinations of representation, metric and size (ρ = 1). Single subsets still overlap.`,
                `「表示 × 指標 × 規模」共 ${rows(ab.spearman).filter((r) => r.experiment === "A").length} 組，條件平均都隨意圖數上升（ρ = 1）。單一子集的分數仍可能重疊。`)
              : t("Mean pairwise distance and Vendi Score (q = 1) rise with domain breadth in every case. Nearest neighbor distance does not: its trend changes with the representation and the subset size.",
                "平均成對距離與 Vendi Score（q = 1）的條件平均都隨領域數上升。平均最近鄰距離則不然，趨勢隨文字表示與句數改變。")}</p>}>
            <CheckStatus experiment="course" />
            <Results experiment={experiment} data={ab} />
          </Section>
          <Section id="reading" title={t("How to read them", "如何解讀")}>
            <ul className="points">
              <li>{t("Levels are compared through independent subsets. There is no before and after for a single subset, so no rise or fall is counted per draw.", "各條件以獨立子集比較。單一子集沒有前後對照，因此不逐筆計算上升或下降。")}</li>
              {isA
                ? <li>{t("With n fixed, more intents also means fewer sentences per intent: from 30 down to 2 at n = 300. The two effects cannot be separated here.", "固定句數時，意圖越多，每個意圖的句數就越少：n = 300 時由 30 句降到 2 句。這裡無法分開兩種影響。")}</li>
                : <li>{t("The two sizes use different samples, so a difference between them cannot be credited to n alone.", "兩種規模使用不同樣本，差異不能只歸因於句數。")}</li>}
              <li>{t("Intent and domain labels are proxies for diversity in this corpus, not a measure of meaning.", "意圖與領域標籤是這份語料中多樣性的代理，不是語意的量尺。")}</li>
            </ul>
            <Sources items={[["outputs/followup/course/summary.csv", t("Means and SDs", "平均與標準差")], ["outputs/followup/course/spearman.csv", t("Spearman correlations", "Spearman 相關")], ["outputs/followup/course/cliffs_delta.csv", t("Cliff's δ", "Cliff's δ")], ["docs/followup/course.md", t("Course report", "課程報告")]]} />
          </Section>
        </>
      )}</Load>
    </div>
  );
}
