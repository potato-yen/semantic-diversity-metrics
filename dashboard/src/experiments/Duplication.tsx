import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Circle, place } from "../components/Circle";
import { Load, Segmented, Select } from "../components/controls";
import { delta, fixed, percent as pct, score, signed } from "../components/format";
import { Block, CheckStatus, DataTable, Details, Note, PageHead, Section, Sources } from "../components/page";
import { PairReadout, pairTip } from "../components/pairs";
import { DeltaStrip, DirectionBar, RateTable } from "../components/plots";
import { ReplacementMap } from "../components/ReplacementMap";
import { DrawNote, RunnerControls } from "../components/RunnerControls";
import { Legend } from "../components/chart";
import { COURSE_METRICS, PERCENTS, REPRESENTATIONS, type Corpus, type CourseC, type CourseMetric, type CoursePair, type Direction, type Percent, type Representation } from "../data/contracts";
import { easeInOut, useTween } from "../components/useTween";
import { useData } from "../data/load";
import { courseMetricIndex, decodeId, repIndex, rows, tally } from "../data/select";
import { ARROWS, metricName, metricShort, REPRESENTATION_NAMES } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { cosineDistance, scoreCircle } from "../math/circle";
import { useRunner } from "../runner/useRunner";
import { REMOVED_INDEX, REVERSAL_AFTER, REVERSAL_BEFORE, SOURCE_INDEX } from "./reversalExample";

function ReversalDemo() {
  const t = useT();
  // 0 is the start and 1 the finished replacement. In between, the vector is on its way from -5° to 65°.
  const [progress, setProgress] = useState(0);
  const { moving, start } = useTween();
  const replaced = progress === 1;
  const from = REVERSAL_BEFORE[REMOVED_INDEX] as number, to = REVERSAL_BEFORE[SOURCE_INDEX] as number;
  const angles = useMemo(() => (progress === 1 ? REVERSAL_AFTER : REVERSAL_BEFORE.map((angle, i) => (i === REMOVED_INDEX ? angle + (to - from) * progress : angle))), [progress, from, to]);
  const before = useMemo(() => scoreCircle(REVERSAL_BEFORE), []);
  const now = useMemo(() => scoreCircle(angles), [angles]);
  const slide = (target: 0 | 1) => start(900, (share) => setProgress(share === 1 ? target : target ? easeInOut(share) : 1 - easeInOut(share)));
  const removed = place(from), source = place(to), traveller = place(angles[REMOVED_INDEX] as number);
  const others = REVERSAL_BEFORE.filter((_, i) => i !== REMOVED_INDEX && i !== SOURCE_INDEX);
  const average = (index: number) => {
    const rest = REVERSAL_BEFORE.filter((_, i) => i !== index);
    return rest.reduce((sum, angle) => sum + cosineDistance(angle, REVERSAL_BEFORE[index] as number), 0) / rest.length;
  };
  const direction = (a: number, b: number): Direction => (b > a ? "increase" : b < a ? "decrease" : "tie");
  const line = (metric: CourseMetric, a: number, b: number) => {
    const found = direction(a, b);
    return (
      <div key={metric}>
        <span>{metricName(t, metric)}<br /><span className="muted">{t("before ", "替換前 ")}{fixed(a, 4)}</span></span>
        <span className="big" data-testid={`demo-${metric}`}>{fixed(b, 4)}</span>
        <span className={`change ${found === "increase" ? "accent" : ""}`}>{progress > 0 ? `${ARROWS[found]} ${signed(b - a, 4)}` : ""}</span>
      </div>
    );
  };
  return (
    <Block testId="reversal" figure={(
      <>
        <Circle angles={angles} moving={moving ? REMOVED_INDEX : null}
          label={replaced ? t("The vector at −5° is gone. The vector at 65° now counts twice.", "−5° 的向量已移除，65° 的向量現在計算兩次。") : t("Six vectors at −25, −15, −5, 5, 15 and 65 degrees", "六個向量，角度為 −25、−15、−5、5、15、65 度")}>
          {others.map((angle) => {
            const p = place(angle);
            return (
              <g key={angle}>
                <line className="chord" x1={p.x} y1={p.y} x2={source.x} y2={source.y} />
                {progress > 0 && <line className="loss" x1={p.x} y1={p.y} x2={removed.x} y2={removed.y} />}
                <line className={progress > 0 ? "gain" : "chord"} x1={p.x} y1={p.y} x2={traveller.x} y2={traveller.y} />
              </g>
            );
          })}
          {progress > 0 && <circle className="ghost" cx={removed.x} cy={removed.y} r={8} />}
        </Circle>
        <Legend items={progress > 0
          ? [{ label: t("distances lost with the removed vector", "隨移除點消失的距離"), line: "dotted", tone: "gray" }, { label: replaced ? t("distances counted twice", "計算兩次的距離") : t("distances of the moving vector", "移動中向量的距離"), line: "solid", tone: "accent" }]
          : [{ label: t("distances from −5° and 65° to the rest", "−5° 與 65° 到其他點的距離"), line: "solid", tone: "pale" }]} />
      </>
    )}>
        <div className="buttons">
          <button type="button" className="primary" disabled={moving || replaced} onClick={() => slide(1)}>{t("Replace −5° with a copy of 65°", "把 −5° 換成 65° 的複本")}</button>
          <button type="button" disabled={moving || !replaced} onClick={() => slide(0)}>{t("Reset", "重設")}</button>
        </div>
        <div className="readout" aria-live={moving ? "off" : "polite"}>
          {line("pairwise", before.pairwise, now.pairwise)}
          {line("nearest_neighbor", before.nearest, now.nearest)}
          {line("vendi", before.vendi, now.vendi)}
        </div>
        <p className="claim">{replaced
          ? t(`One distinct vector fewer, yet the average distance grew. The vector at −5° sat ${fixed(average(REMOVED_INDEX), 3)} from the others on average; its replacement sits ${fixed(average(SOURCE_INDEX), 3)} away.`,
            `相異向量少了一個，平均距離卻變大。−5° 的向量到其他點平均為 ${fixed(average(REMOVED_INDEX), 3)}，取代它的複本則為 ${fixed(average(SOURCE_INDEX), 3)}。`)
          : t("Five vectors huddle together and one stands apart. Remove one from the huddle and copy the one that stands apart.", "五個向量聚在一起，一個離群。從群中移除一個，再複製離群的那個。")}</p>
        <Note>{t("A synthetic example in two dimensions that shows the mechanism. It is not a real same-intent replacement.", "這是說明機制的二維人工示例，不是真實的同意圖替換。")}</Note>
    </Block>
  );
}

type SizeOption = "all" | 300 | 600;
type RatioOption = "all" | Percent;

function Sampler({ data, corpus }: { data: CourseC; corpus: Corpus }) {
  const t = useT();
  const [n, setN] = useState<SizeOption>(300);
  const [ratio, setRatio] = useState<RatioOption>(30);
  const [representation, setRepresentation] = useState<Representation>("qwen4b");
  const [metric, setMetric] = useState<CourseMetric>("pairwise");
  const pairs = useMemo(() => data.pairs.filter((p) => (n === "all" || p.n === n) && (ratio === "all" || p.percent === ratio)), [data, n, ratio]);
  const ids = useMemo(() => pairs.map((p) => p.id), [pairs]);
  const byId = useMemo(() => new Map(data.pairs.map((p) => [p.id, p])), [data]);
  // Representation and metric rescore the same pairs, so they are not part of the key.
  const runner = useRunner(`C/n${n}/r${ratio}`, ids);
  const current = runner.state.selected ? byId.get(runner.state.selected) : undefined;
  const base = current ? data.bases[current.base] : undefined;
  const lists = useData(current ? `course/c-ids-${current.n}.json` as const : null);
  const names: [string, string] = [t("clean", "乾淨"), t("contaminated", "污染")];
  const r = repIndex(representation);
  const record = (pair: CoursePair, m: number) => ({
    reference: data.bases[pair.base]?.scores[r]?.[m] as number, compared: pair.scores[r]?.[m] as number,
    delta: pair.delta[r]?.[m] as number, direction: pair.direction[r]?.[m] as Direction,
  });
  const revealed = runner.state.revealed.map((id) => byId.get(id) as CoursePair);
  const m = courseMetricIndex(metric);
  const idAt = useMemo(() => {
    if (lists.status !== "ready" || !base) return undefined;
    const list = lists.data.ids[base.repeat - 1];
    return (position: number) => decodeId(list?.[position] as number, lists.data.offsets);
  }, [lists, base]);
  const waiting = data.bases[(pairs[0] as CoursePair).base] as CourseC["bases"][number];
  const describe = (id: string) => { const p = byId.get(id) as CoursePair; return `${id.split("/")[1]} · n=${p.n} · ${p.percent}%`; };
  const domainPoints = useMemo(() => pairs.map((p) => p.delta[r]?.[m] as number), [pairs, r, m]);

  return (
    <>
      <div className="controls">
        <Segmented label={t("Sentences", "句數")} value={n} onChange={setN} options={[{ value: 300 as SizeOption, label: "300" }, { value: 600, label: "600" }, { value: "all", label: t("Both", "合併") }]} />
        <Segmented label={t("Replaced", "替換比例")} value={ratio} onChange={setRatio} options={[...PERCENTS.map((value) => ({ value: value as RatioOption, label: `${value}%` })), { value: "all" as RatioOption, label: t("All", "全部") }]} />
        <Select label={t("Representation", "文字表示")} value={representation} onChange={setRepresentation} options={REPRESENTATIONS.map((value) => ({ value, label: REPRESENTATION_NAMES[value] }))} />
      </div>
      <Block testId="runner" below={<DrawNote />} figure={base && current
        ? <ReplacementMap key={current.id} corpus={corpus} intents={base.intents} perIntent={base.perIntent} replacements={current.replacements} idAt={idAt}
            title={t(`Sentence positions of ${current.id}, built from ${base.id}`, `${current.id} 的句子位置，基底為 ${base.id}`)} />
        : <ReplacementMap corpus={corpus} intents={waiting.intents} perIntent={waiting.perIntent} replacements={[]}
            title={t("A clean base before any pair is drawn", "尚未抽出配對時的乾淨基底")} />}>
        <RunnerControls runner={runner} unit={["pairs", "組配對"]} describe={describe} />
        {current && <PairReadout names={names} rows={COURSE_METRICS.map((name, i) => ({ label: metricName(t, name), ...record(current, i) }))} />}
        <Note>{current ? "" : t("Draw a pair to see which sentences were removed and which were copied in their place. ", "抽出一組配對，看哪些句子被移除、又由哪些句子的複本取代。")}
          {t("Each mark is a position in the stored sentence list, grouped by intent. Position is not an embedding coordinate.", "每個標記是句子清單中的一個位置，依意圖分列。位置不是向量座標。")}</Note>
      </Block>
      <Block title={t("Change caused by duplication, one mark per revealed pair", "重複造成的變化，每個標記是一組已揭曉的配對")}
        figure={<DeltaStrip label={t(`Paired differences in ${metricName(t, metric)}`, `${metricName(t, metric)}的配對差值`)} format={delta} title={t("contaminated − clean", "污染 − 乾淨")}
          domainPoints={domainPoints} selected={runner.state.selected} onSelect={runner.select}
          points={revealed.map((pair) => { const row = record(pair, m); return { id: pair.id, delta: row.delta, direction: row.direction, tip: pairTip(t, describe(pair.id), names, row) }; })} />}>
        <Segmented label={t("Metric", "指標")} value={metric} onChange={setMetric} options={COURSE_METRICS.map((value) => ({ value, label: metricShort(t, value) }))} />
        <div className="tallies" data-testid="tally">
          {COURSE_METRICS.map((name, i) => {
            const found = tally(revealed.map((pair) => record(pair, i).direction));
            return <div key={name}><h4>{metricName(t, name)}</h4><DirectionBar {...found} note={t("reversed", "反轉")} /></div>;
          })}
        </div>
        <Note>{t("Right of the zero line, the score rose although 10% to 50% of the distinct sentences were lost.", "零線右側表示分數上升，儘管相異句子少了 10% 至 50%。")}</Note>
      </Block>
    </>
  );
}

function Results({ data }: { data: CourseC }) {
  const t = useT();
  const [metric, setMetric] = useState<CourseMetric>("pairwise");
  const [representation, setRepresentation] = useState<Representation>("qwen4b");
  const summary = rows(data.summary).filter((row) => row.metric === metric);
  const cells = [300, 600].flatMap((n) => PERCENTS.map((percent) => ({ n, percent })));
  const r = repIndex(representation), m = courseMetricIndex(metric);
  const names: [string, string] = [t("clean", "乾淨"), t("contaminated", "污染")];
  const totals = COURSE_METRICS.map((name) => ({ name, ...data.totals[name] }));
  const strip = data.pairs.map((pair) => ({
    id: pair.id, reference: data.bases[pair.base]?.scores[r]?.[m] as number, compared: pair.scores[r]?.[m] as number, delta: pair.delta[r]?.[m] as number, direction: pair.direction[r]?.[m] as Direction,
  }));
  const seen = tally(strip.map((row) => row.direction));
  return (
    <>
      <Block title={t("Reversal rate by representation, size and replaced share", "依表示、句數與替換比例的反轉率")}
        figure={<RateTable caption={t(`${metricName(t, metric)}: share of 30 bases whose score rose`, `${metricName(t, metric)}：30 個基底中分數上升的比例`)}
          columns={cells.map((c) => `n=${c.n}, ${c.percent}%`)}
          rows={REPRESENTATIONS.map((name) => ({
            label: REPRESENTATION_NAMES[name],
            cells: cells.map((cell) => { const row = summary.find((s) => s.representation === name && s.n === cell.n && s.percent === cell.percent); if (!row) throw new Error("Missing summary cell"); return { rate: row.increase / row.count, text: pct(row.increase / row.count, 0), detail: `${row.increase}/${row.count}` }; }),
          }))} />}>
        <Segmented label={t("Metric", "指標")} value={metric} onChange={setMetric} options={COURSE_METRICS.map((value) => ({ value, label: metricShort(t, value) }))} />
        <div className="tallies" data-testid="totals">
          {totals.map((row) => <div key={row.name}><h4>{metricName(t, row.name)}</h4><DirectionBar {...row} note={t("of 900", "，共 900 組")} /></div>)}
        </div>
        <Note>{t("900 pairs per metric: 2 sizes × 30 bases × 3 ratios × 5 representations. Comparisons built on the same base are correlated, so 900 is not a count of independent trials.",
          "每個指標 900 組：2 種規模 × 30 個基底 × 3 個比例 × 5 種表示。同一基底衍生的比較彼此相關，900 不是獨立試驗的次數。")}</Note>
      </Block>
      <Block title={t(`All paired differences for one representation, ${metricName(t, metric)}`, `單一表示的全部配對差值，${metricName(t, metric)}`)}
        figure={<DeltaStrip label={t(`180 paired differences, ${REPRESENTATION_NAMES[representation]}, ${metricName(t, metric)}`, `180 組配對差值，${REPRESENTATION_NAMES[representation]}，${metricName(t, metric)}`)} format={delta} title={t("contaminated − clean", "污染 − 乾淨")}
          points={strip.map((row) => ({ id: row.id, delta: row.delta, direction: row.direction, tip: pairTip(t, row.id, names, row) }))} />}
        below={(
      <Details summary={t("Table: every condition", "表格：所有條件")}>
            <DataTable caption={metricName(t, metric)} rows={summary} columns={[
              { head: t("Representation", "文字表示"), cell: (s) => REPRESENTATION_NAMES[s.representation] }, { head: "n", cell: (s) => s.n, numeric: true }, { head: t("Replaced", "替換"), cell: (s) => `${s.percent}%`, numeric: true },
              { head: "↑", cell: (s) => s.increase, numeric: true }, { head: "＝", cell: (s) => s.tie, numeric: true }, { head: "↓", cell: (s) => s.decrease, numeric: true },
              { head: t("Mean change", "平均變化"), cell: (s) => delta(s.meanDelta), numeric: true }, { head: t("SD of changes", "變化的標準差"), cell: (s) => score(s.sdDelta), numeric: true }]} />
          </Details>
        )}>
        <Select label={t("Representation", "文字表示")} value={representation} onChange={setRepresentation} options={REPRESENTATIONS.map((value) => ({ value, label: REPRESENTATION_NAMES[value] }))} />
        <DirectionBar {...seen} note={t("of 180", "，共 180 組")} />
        <Note>{t("Every mark is one base at one size and one ratio. Blue marks rose although distinct sentences were lost.", "每個標記是一個基底在一種句數與比例下的結果。藍色表示相異句子變少，分數卻上升。")}</Note>
      </Block>
    </>
  );
}

export default function Duplication() {
  const t = useT();
  const data = useData("course/c.json");
  const corpus = useData("corpus/clinc150.json");
  return (
    <div className="page">
      <PageHead kicker={t("Course study, Experiment C", "課程研究 · 實驗 C")} title={t("Copies remove diversity. Some scores rise.", "複本減少多樣性，有些分數卻上升")}
        apparatus={t("Six synthetic vectors", "六個人工向量")} jumps={[{ id: "draw", label: t("Draw real pairs", "抽取真實配對") }, { id: "results", label: t("Full results", "完整結果") }, { id: "why", label: t("Why it happens", "為什麼會這樣") }]}>
        <p>{t("Replace a sentence with a copy of another and the set holds one distinct sentence fewer. A diversity score should drop. Start with six vectors where it does not.", "把一句換成另一句的複本，集合就少了一句相異的句子，多樣性分數應該下降。先看六個向量，它在這裡沒有下降。")}</p>
      </PageHead>
      <ReversalDemo />
      <Load files={[data, corpus]} height={600}>{(c, words) => (
        <>
          <Section id="draw" title={t("Now with real sentences", "換成真實句子")} intro={
            <p>{t("Thirty clean bases at each size. In each, 10, 30 or 50% of the sentences of every intent were replaced by copies from the same intent, each source used once. Draw a pair and see what its scores did.",
              "每種規模有 30 個乾淨基底。每個基底中，各意圖有 10%、30% 或 50% 的句子換成同意圖句子的複本，每個來源只多複製一次。抽一組配對，看它的分數如何變化。")}</p>}>
            <Sampler data={c} corpus={words} />
          </Section>
          <Section id="results" title={t("Full results", "完整結果")} intro={
            <p>{t(`Mean pairwise distance rose in ${c.totals.pairwise.increase} of 900 pairs, Vendi Score (q = 1) in ${c.totals.vendi.increase}, and nearest neighbor distance in ${c.totals.nearest_neighbor.increase}.`,
              `900 組配對中，平均成對距離上升 ${c.totals.pairwise.increase} 組，Vendi Score（q = 1）上升 ${c.totals.vendi.increase} 組，平均最近鄰距離上升 ${c.totals.nearest_neighbor.increase} 組。`)}</p>}>
            <CheckStatus experiment="course" />
            <Results data={c} />
          </Section>
          <Section id="why" title={t("Why it happens", "為什麼會這樣")}>
            <div className="prose">
              <p>{t("Swapping out a sentence that sits close to the others and copying one that sits far from them can raise the average distance. The copy adds one distance of zero, but all its other distances count again.",
                "移除一句離整體較近的句子，複製一句離整體較遠的句子，平均距離就可能變大。複本只帶來一個零距離，它到其他句子的距離卻全部再算一次。")}</p>
              <p>{t("On average duplication still lowers pairwise distance. The expected drop is tiny next to the random swing of a single replacement, so many individual sets move the other way. Both statements hold at once, and pairwise distance is not systematically inverted.",
                "平均而言，重複仍會降低平均成對距離。只是期望降幅相對於單次替換的隨機波動很小，許多個別子集因此往反方向走。兩件事同時成立，不能說平均成對距離系統性反向。")}</p>
              <p>{t("A nearest neighbor distance of zero is assigned to both copies, which pushes that score down in every one of these pairs. This covers exact copies spread evenly, not every kind of redundancy.",
                "兩份複本的最近鄰距離都是零，因此這些配對的平均最近鄰距離全部下降。這只涵蓋均勻分散的完全重複，不代表任何冗餘都能偵測。")}</p>
              <p><Link to="/robustness">{t("Does it survive new samples?", "換一批抽樣還在嗎？")}</Link> · <Link to="/formula">{t("What does the formula say?", "公式怎麼說？")}</Link></p>
            </div>
            <Sources items={[["outputs/followup/course/paired_differences.csv", t("Paired differences", "配對差值")], ["outputs/extension-4b/samples.jsonl", t("Subsets and replacements", "子集與替換清單")], ["docs/followup/course.md", t("Course report", "課程報告")]]} />
          </Section>
        </>
      )}</Load>
    </div>
  );
}
