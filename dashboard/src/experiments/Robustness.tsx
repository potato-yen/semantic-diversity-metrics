import { useCallback, useMemo, useState } from "react";
import { Legend } from "../components/chart";
import { Load, Segmented, Select } from "../components/controls";
import { DotField, type Dot, type FieldLayout } from "../components/DotField";
import { delta, fixed, interval, percent as pct } from "../components/format";
import { intentAt } from "../components/IntentGrid";
import { NearestFormula } from "../components/Math";
import { Block, CheckStatus, DataTable, Details, Note, PageHead, Section, Sources } from "../components/page";
import { PairReadout, pairTip } from "../components/pairs";
import { DeltaStrip, DirectionBar, Forest, RateTable } from "../components/plots";
import { ReplacementMap } from "../components/ReplacementMap";
import { DrawNote, RunnerControls } from "../components/RunnerControls";
import { ARRANGEMENTS, METRICS, PERCENTS, REPRESENTATIONS, type Arrangement, type Corpus, type Kind, type Metric, type Representation, type Step1Scores, type Step1Stats } from "../data/contracts";
import { useData } from "../data/load";
import { decodeId, filterPairs, identicalToUniform, one, p1Record, p2Record, rows, STEP1_PAIRS, tally, type PairKey, type PairRecord, type PercentFilter, type SizeFilter } from "../data/select";
import { arrangementName, kindName, metricName, metricShort, REPRESENTATION_NAMES } from "../i18n/labels";
import { useT, type Translate } from "../i18n/locale";
import { useRunner } from "../runner/useRunner";

const PAIRS = new Map(STEP1_PAIRS.map((pair) => [pair.id, pair]));
const pairOf = (id: string) => PAIRS.get(id) as PairKey;
const describeIn = (t: Translate) => (id: string) => { const p = pairOf(id); return `n=${p.n} · ${p.percent}% · ${t("base", "基底")} ${p.base}`; };

interface Lens { representation: Representation; metric: Metric; kind: Kind }
function LensControls({ lens, setLens }: { lens: Lens; setLens: (lens: Lens) => void }) {
  const t = useT();
  return (
    <>
      <Select label={t("Representation", "文字表示")} value={lens.representation} onChange={(representation) => setLens({ ...lens, representation })} options={REPRESENTATIONS.map((value) => ({ value, label: REPRESENTATION_NAMES[value] }))} />
      <Select label={t("Metric", "指標")} value={lens.metric} onChange={(metric) => setLens({ ...lens, metric })} options={METRICS.map((value) => ({ value, label: metricName(t, value) }))} />
      <Segmented label={t("Vectors", "向量")} value={lens.kind} onChange={(kind) => setLens({ ...lens, kind })} options={(["raw", "centered"] as const).map((value) => ({ value, label: kindName(t, value) }))} />
    </>
  );
}
function PoolControls({ n, setN, ratio, setRatio }: { n: SizeFilter; setN: (n: SizeFilter) => void; ratio: PercentFilter; setRatio: (ratio: PercentFilter) => void }) {
  const t = useT();
  return (
    <>
      <Segmented label={t("Sentences", "句數")} value={n} onChange={setN} options={[{ value: "all" as SizeFilter, label: t("Both", "合併") }, { value: 300, label: "300" }, { value: 600, label: "600" }]} />
      <Segmented label={t("Replaced", "替換比例")} value={ratio} onChange={setRatio} options={[{ value: "all" as PercentFilter, label: t("All", "全部") }, ...PERCENTS.map((value) => ({ value: value as PercentFilter, label: `${value}%` }))]} />
    </>
  );
}

/** One mark per stored pair. The position of a mark belongs to its base, ratio and size, never to its result. */
function Wall({ pairs, records, selected, onSelect, sorted }: {
  pairs: PairKey[]; records: Map<string, PairRecord>; selected: string | null; onSelect: (id: string) => void; sorted: boolean;
}) {
  const t = useT();
  const describe = useMemo(() => describeIn(t), [t]);
  const layout = useCallback((width: number): FieldLayout => {
    const groups = new Map<string, PairKey[]>();
    for (const pair of pairs) groups.set(`${pair.n}/${pair.percent}`, [...(groups.get(`${pair.n}/${pair.percent}`) ?? []), pair]);
    const columns = Math.min(groups.size, width >= 520 ? 3 : 2);
    const gap = 22, cell = Math.min(24, (width - gap * (columns - 1)) / columns / 10), block = cell * 10;
    const dots: Dot[] = [], titles: { x: number; y: number; text: string; count: string }[] = [];
    [...groups.values()].forEach((group, g) => {
      const x = (g % columns) * (block + gap), y = Math.floor(g / columns) * (block + 46);
      const seen = group.filter((pair) => records.has(pair.id));
      const rises = seen.filter((pair) => records.get(pair.id)?.direction === "increase").length;
      const first = group[0] as PairKey;
      titles.push({ x, y: y + 12, text: `n=${first.n}, ${first.percent}%`, count: seen.length ? `↑ ${rises}/${seen.length}` : "" });
      const value = (pair: PairKey) => records.get(pair.id)?.delta ?? -Infinity;
      const list = sorted ? [...group].sort((a, b) => value(b) - value(a) || a.base - b.base) : group;
      list.forEach((pair, i) => {
        const record = records.get(pair.id);
        dots.push({
          key: pair.id, x: x + cell * ((i % 10) + 0.5), y: y + 24 + cell * (Math.floor(i / 10) + 0.5),
          r: record ? cell * (record.direction === "increase" ? 0.36 : 0.29) : Math.max(1.8, cell * 0.13),
          shape: !record ? "dot" : record.direction === "increase" ? "up" : record.direction === "tie" ? "ring" : "dot",
          tone: !record ? "pale" : record.direction === "increase" ? "accent" : "gray",
          tip: record ? pairTip(t, describe(pair.id), [t("clean", "乾淨"), t("contaminated", "污染")], record) : { title: describe(pair.id), rows: [{ label: t("Result", "結果"), value: t("not revealed", "尚未揭曉") }] },
        });
      });
    });
    return {
      height: Math.ceil(groups.size / columns) * (block + 46) - 14, dots,
      decoration: titles.map((title) => <g key={title.text}><text className="row-label" x={title.x} y={title.y}>{title.text}</text><text x={title.x + block} y={title.y} textAnchor="end">{title.count}</text></g>),
    };
  }, [describe, pairs, records, sorted, t]);
  return <DotField label={t(`${pairs.length} stored pairs, ${records.size} revealed`, `${pairs.length} 組已存配對，已揭曉 ${records.size} 組`)} layout={layout} selected={selected} onSelect={onSelect} reach={14} />;
}

/** The interval stored for exactly this selection. None is invented for other combinations. */
function StoredResult({ stats, lens, arrangement, n, ratio }: { stats: Step1Stats; lens: Lens; arrangement: Arrangement; n: SizeFilter; ratio: PercentFilter }) {
  const t = useT();
  const row = n !== "all" && ratio !== "all" ? one(stats.p1, { ...lens, arrangement, n, percent: ratio })
    : n === "all" && ratio === "all" && arrangement === "uniform" ? one(stats.p1Pooled, { ...lens, arrangement }) : null;
  if (!row || row.rate === null) return <Note>{t("The study stored no interval for this combination.", "研究沒有為這個組合儲存區間。")}</Note>;
  return (
    <p className="claim" data-testid="stored-result">
      {t("Formal result: ", "正式結果：")}<b>{row.increase}/{row.count}</b> {t("reversed, ", "反轉，")}<b>{pct(row.rate)}</b> [{pct(row.rateLow as number)}, {pct(row.rateHigh as number)}].
      {" "}{t("Mean relative change ", "平均相對變化 ")}<b>{relative(row.meanRelativeChange)}</b> [{relative(row.meanRelativeChangeLow)}, {relative(row.meanRelativeChangeHigh)}].
      <br /><span className="muted">{t("95% bootstrap intervals that resample clean bases.", "95% 區間以乾淨基底為重抽單位。")}</span>
    </p>
  );
}
const relative = (value: number) => `${value > 0 ? "+" : ""}${fixed(value * 100, Math.abs(value) < 0.01 ? 3 : 1)}%`;

function MemoryWall({ stats, corpus }: { stats: Step1Stats; corpus: Corpus }) {
  const t = useT();
  const describe = useMemo(() => describeIn(t), [t]);
  const [lens, setLens] = useState<Lens>({ representation: "qwen4b", metric: "pairwise", kind: "raw" });
  const [arrangement, setArrangement] = useState<Arrangement>("uniform");
  const [n, setN] = useState<SizeFilter>("all");
  const [ratio, setRatio] = useState<PercentFilter>("all");
  const [sorted, setSorted] = useState(false);
  const pairs = useMemo(() => filterPairs(n, ratio), [n, ratio]);
  const ids = useMemo(() => pairs.map((pair) => pair.id), [pairs]);
  // Same pairs, different scorer: the lens rescores the revealed set instead of redrawing it.
  const runner = useRunner(`P1/${arrangement}/n${n}/r${ratio}`, ids);
  const scores = useData(`step1/scores-${lens.representation}-${lens.kind}.json`);
  const current = runner.state.selected ? pairOf(runner.state.selected) : null;
  const names: [string, string] = [t("clean", "乾淨"), t("contaminated", "污染")];
  return (
    <>
      <div className="controls">
        <LensControls lens={lens} setLens={setLens} />
        <PoolControls n={n} setN={setN} ratio={ratio} setRatio={setRatio} />
      </div>
      <Load files={[scores]} height={560}>{(data) => {
        const records = new Map(runner.state.revealed.map((id) => [id, p1Record(data, pairOf(id), arrangement, lens.metric)]));
        const found = tally([...records.values()].map((record) => record.direction));
        const chosen = current ? records.get(current.id) : undefined;
        return (
          <Block testId="runner"
            figure={(
              <>
                <Legend items={[{ label: t("not revealed", "尚未揭曉"), shape: "dot", tone: "pale", small: true }, { label: t("score fell", "分數下降"), shape: "dot", tone: "gray" }, { label: t("tied", "持平"), shape: "ring", tone: "gray" }, { label: t("reversed: score rose", "反轉：分數上升"), shape: "up", tone: "accent" }]} />
                <Wall pairs={pairs} records={records} selected={runner.state.selected} onSelect={runner.select} sorted={sorted} />
              </>
            )}
            below={(
              <>
                <Note>{t("Changing the representation, metric or vectors rescores the pairs you revealed. Changing size, ratio or copies starts another set with its own history.", "切換表示、指標或向量時，已揭曉的配對會換用新的分數。切換句數、比例或複本分配則是另一組配對，歷程分開保存。")}</Note>
                <DrawNote />
              </>
            )}>
            <div className="side-controls">
              <Segmented label={t("Copies", "複本分配")} value={arrangement} onChange={setArrangement} options={ARRANGEMENTS.map((value) => ({ value, label: arrangementName(t, value) }))} />
              <Segmented label={t("Order inside blocks", "區塊內排序")} value={sorted ? "change" : "base"} onChange={(value) => setSorted(value === "change")} options={[{ value: "base", label: t("By base", "依基底") }, { value: "change", label: t("By change", "依變化") }]} />
            </div>
            <RunnerControls runner={runner} unit={["pairs", "組配對"]} describe={describe} />
            <DirectionBar {...found} note={t("reversed", "反轉")} />
            {chosen && <PairReadout names={names} rows={[{ label: metricName(t, lens.metric), ...chosen }]} />}
            {found.count > 0 && found.count === ids.length && <StoredResult stats={stats} lens={lens} arrangement={arrangement} n={n} ratio={ratio} />}
          </Block>
        );
      }}</Load>
      {current && <Details summary={t(`Replaced positions in ${describe(current.id)}`, `${describe(current.id)} 的替換位置`)}><PairMap pair={current} arrangement={arrangement} corpus={corpus} /></Details>}
    </>
  );
}

function useSample(pair: PairKey) {
  const samples = useData(`step1/samples-${pair.n}.json`);
  return samples;
}
function PairMap({ pair, arrangement, corpus }: { pair: PairKey; arrangement: Arrangement; corpus: Corpus }) {
  const t = useT();
  const describe = useMemo(() => describeIn(t), [t]);
  const samples = useSample(pair);
  return (
    <Load files={[samples]}>{(data) => {
      const base = data.bases[pair.base], record = data.records.find((r) => r.t === pair.t && r.percent === pair.percent);
      if (!base || !record) throw new Error(`No sample for ${pair.id}`);
      const b = pair.n / 10;
      const replacements = record.removed.flatMap((removed, c) => {
        const k = arrangement === "uniform" ? removed.length : Number(arrangement);
        return removed.map((position, i) => [c * b + position, c * b + (record.sources[c]?.[i % k] as number)] as const);
      });
      return <ReplacementMap corpus={corpus} intents={base.intents} perIntent={b} replacements={replacements} idAt={(p) => decodeId(base.ids[p] as number, data.offsets)}
        title={t(`Sentence positions, ${describe(pair.id)}, ${arrangementName(t, arrangement)}`, `句子位置，${describe(pair.id)}，${arrangementName(t, arrangement)}`)} />;
    }}</Load>
  );
}

function P1Results({ stats }: { stats: Step1Stats }) {
  const t = useT();
  const [kind, setKind] = useState<Kind>("raw");
  const [metric, setMetric] = useState<Metric>("pairwise");
  const pooled = rows(stats.p1Pooled).filter((row) => row.kind === kind);
  const at = (representation: Representation, name: Metric) => one(stats.p1Pooled, { representation, metric: name, kind });
  return (
    <>
      <Block title={t("Reversal rate over 600 uniform pairs per cell", "均勻複製的反轉率，每格 600 組")}
        figure={<RateTable caption={t("Share of pairs whose score rose, with 95% intervals", "分數上升的配對比例與 95% 區間")} columns={METRICS.map((name) => metricShort(t, name))}
          rows={REPRESENTATIONS.map((name) => ({ label: REPRESENTATION_NAMES[name], cells: METRICS.map((m) => { const row = at(name, m); return { rate: row.rate, text: pct(row.rate as number), detail: `[${pct(row.rateLow as number)}, ${pct(row.rateHigh as number)}]` }; }) }))} />}>
        <Segmented label={t("Vectors", "向量")} value={kind} onChange={setKind} options={(["raw", "centered"] as const).map((value) => ({ value, label: kindName(t, value) }))} />
        <Note>{t("Intervals resample the 200 bases, not the 600 pairs, because the three ratios of a base are linked. Bases also share sentences from one corpus, so the intervals describe this corpus only.", "區間重抽的是 200 個基底，而不是 600 組配對，因為同一基底的三個比例彼此相關。基底也共用同一份語料的句子，區間只描述這份語料。")}</Note>
      </Block>
      <Block title={t("How far did the scores move on average?", "分數平均移動了多少？")}
        figure={<Forest label={t(`Mean relative change, ${metricName(t, metric)}`, `平均相對變化，${metricName(t, metric)}`)} unit="%" digits={Math.max(...pooled.filter((r) => r.metric === metric).map((r) => Math.abs(r.meanRelativeChange))) < 0.01 ? 3 : 1}
          lowSide={t("fell", "下降")} highSide={t("rose", "上升")}
          rows={REPRESENTATIONS.map((name) => { const row = at(name, metric); return { key: name, label: REPRESENTATION_NAMES[name], mean: row.meanRelativeChange * 100, low: row.meanRelativeChangeLow * 100, high: row.meanRelativeChangeHigh * 100 }; })} />}
        below={(
      <Details summary={t("Table: every size, ratio and arrangement", "表格：所有句數、比例與複本分配")}>
            <DataTable caption={`${metricName(t, metric)}, ${kindName(t, kind)}`} rows={rows(stats.p1).filter((row) => row.metric === metric && row.kind === kind)} columns={[
              { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: t("Copies", "複本"), cell: (r) => arrangementName(t, r.arrangement) },
              { head: "n", cell: (r) => r.n, numeric: true }, { head: t("Replaced", "替換"), cell: (r) => `${r.percent}%`, numeric: true }, { head: "↑ / ＝ / ↓", cell: (r) => `${r.increase} / ${r.tie} / ${r.decrease}`, numeric: true },
              { head: t("Rate, 95% interval", "反轉率與 95% 區間"), cell: (r) => `${pct(r.rate as number, 0)} [${pct(r.rateLow as number, 0)}, ${pct(r.rateHigh as number, 0)}]`, numeric: true },
              { head: t("Mean change", "平均差值"), cell: (r) => delta(r.meanDelta), numeric: true }]} />
          </Details>
        )}>
        <Select label={t("Metric", "指標")} value={metric} onChange={setMetric} options={METRICS.map((value) => ({ value, label: metricName(t, value) }))} />
        <Note>{t("A score can fall on average by a few hundredths of a percent and still rise in almost half of the pairs. That is what pairwise distance does. The two readings answer different questions.", "分數平均只降萬分之幾，個別配對卻有近半上升，平均成對距離就是如此。兩種讀法回答不同的問題。")}</Note>
      </Block>
    </>
  );
}

/** The three lists of one intent: same removals, same distinct sentences, different copy counts. */
function ArrangementStrips({ pair, corpus }: { pair: PairKey; corpus: Corpus }) {
  const t = useT();
  const describe = useMemo(() => describeIn(t), [t]);
  const samples = useSample(pair);
  const [c, setC] = useState(0);
  const record = samples.status === "ready" ? samples.data.records.find((r) => r.t === pair.t && r.percent === pair.percent) : undefined;
  const b = pair.n / 10;
  const layout = useCallback((width: number): FieldLayout => {
    const removed = record?.removed[c] ?? [], donors = record?.sources[c] ?? [];
    const side = width >= 620 ? 184 : 0, columns = width < 560 && b > 30 ? 30 : b, lines = b / columns;
    const cell = Math.min(26, (width - side) / columns), row = lines * 24 + (side ? 14 : 44);
    const dots: Dot[] = ARRANGEMENTS.flatMap((name, a) => {
      const k = name === "uniform" ? removed.length : Number(name);
      const copies = new Map<number, number>();
      removed.forEach((_, i) => copies.set(donors[i % k] as number, (copies.get(donors[i % k] as number) ?? 1) + 1));
      return Array.from({ length: b }, (_, i): Dot => {
        const gone = removed.includes(i), many = copies.get(i);
        return {
          key: `${name}/${i}`, x: side + cell * ((i % columns) + 0.5), y: a * row + (side ? 22 : 42) + Math.floor(i / columns) * 24,
          r: gone ? 3 : many ? Math.min(3 + many * 0.5, cell * 0.42) : Math.min(2.8, cell * 0.25), shape: gone ? "cross" : "dot", tone: gone ? "gray" : many ? "ink" : "pale",
          tip: { title: `${arrangementName(t, name)}, ${t("position", "位置")} ${i}`, rows: [{ label: t("Copies in the set", "集合中的份數"), value: gone ? t("removed", "已移除") : `×${many ?? 1}` }] },
        };
      });
    });
    return { height: row * 3 + (side ? 8 : 0), dots, decoration: ARRANGEMENTS.map((name, a) => {
      // Replacements per intent are always a multiple of three, so every source in a row has the same count.
      const each = removed.length ? 1 + removed.length / (name === "uniform" ? removed.length : Number(name)) : 1;
      return <text key={name} className="row-label" x={0} y={a * row + (side ? 22 : 14)} dy="0.35em">{arrangementName(t, name)} {name === "1" ? `· ×${each}` : t(`· ×${each} each`, `· 各 ×${each}`)}</text>;
    }) };
  }, [record, b, c, t]);
  return (
    <Load files={[samples]}>{(data) => (
      <Block title={t(`The same removals, copied three ways: ${describe(pair.id)}`, `相同的移除位置，三種複本分配：${describe(pair.id)}`)}
        figure={<DotField label={t("Copies per position in three arrangements", "三種分配下每個位置的份數")} layout={layout} />}>
        <Select label={t("Intent", "意圖")} value={c} onChange={setC} options={(data.bases[pair.base]?.intents ?? []).map((intent, value) => ({ value, label: intentAt(corpus, intent).name }))} />
        <Note>{t("Crosses mark removed positions. They are identical in all three lists, and so is the set of distinct sentences that remains. Only the number of copies per source differs.", "叉號是被移除的位置，三份清單完全相同，保留的相異句子集合也相同，只有每個來源的份數不同。")}</Note>
      </Block>
    )}</Load>
  );
}

function Concentration({ stats, corpus }: { stats: Step1Stats; corpus: Corpus }) {
  const t = useT();
  const describe = useMemo(() => describeIn(t), [t]);
  const [lens, setLens] = useState<Lens>({ representation: "qwen4b", metric: "pairwise", kind: "raw" });
  const [arrangement, setArrangement] = useState<"3" | "1">("1");
  const [n, setN] = useState<SizeFilter>("all");
  const [ratio, setRatio] = useState<PercentFilter>(30);
  const all = useMemo(() => filterPairs(n, ratio), [n, ratio]);
  const pairs = useMemo(() => all.filter((pair) => !identicalToUniform(pair, arrangement)), [all, arrangement]);
  const excluded = all.length - pairs.length;
  const ids = useMemo(() => pairs.map((pair) => pair.id), [pairs]);
  const runner = useRunner(`P2/${arrangement}/n${n}/r${ratio}`, ids);
  const scores = useData(`step1/scores-${lens.representation}-${lens.kind}.json`);
  const shown = runner.state.selected ? pairOf(runner.state.selected) : pairs[0] ?? all[0];
  const names: [string, string] = [t("uniform", "均勻"), t("concentrated", "集中")];
  const design = lens.metric === "nearest_neighbor";
  return (
    <>
      <div className="controls">
        <LensControls lens={lens} setLens={setLens} />
        <PoolControls n={n} setN={setN} ratio={ratio} setRatio={setRatio} />
      </div>
      {shown && <ArrangementStrips pair={shown} corpus={corpus} />}
      <Load files={[scores]} height={300}>{(data: Step1Scores) => {
        const records = runner.state.revealed.map((id) => p2Record(data, pairOf(id), arrangement, lens.metric));
        const found = tally(records.map((record) => record.direction));
        const chosen = records.find((record) => record.id === runner.state.selected);
        return (
          <Block testId="runner-p2" title={t("Concentrated minus uniform, one mark per pair", "集中減均勻，每個標記是一組配對")}
            figure={<DeltaStrip label={t("Differences between concentrated and uniform copies", "集中與均勻複本的差值")} format={delta} title={t("concentrated − uniform", "集中 − 均勻")} selected={runner.state.selected} onSelect={runner.select}
              domainPoints={pairs.map((pair) => p2Record(data, pair, arrangement, lens.metric).delta)}
              points={records.map((record) => ({ id: record.id, delta: record.delta, direction: record.direction, tip: pairTip(t, describe(record.id), names, record) }))} />}>
            <Segmented label={t("Compared with uniform", "與均勻版比較")} value={arrangement} onChange={setArrangement} options={(["3", "1"] as const).map((value) => ({ value, label: arrangementName(t, value) }))} />
            <RunnerControls runner={runner} unit={["pairs", "組配對"]} describe={describe} />
            <DirectionBar {...found} note={design ? t("higher, by design", "較高，由設計保證") : t("higher when concentrated", "集中版較高")} />
            {chosen && <PairReadout names={names} rows={[{ label: metricName(t, lens.metric), ...chosen }]} />}
            {design && <Note>{t("For nearest neighbor distance the direction follows from the design, so the count is not evidence. Read the size of the gap instead.", "平均最近鄰距離的方向由設計決定，組數不是證據，請看差距大小。")}</Note>}
            {excluded > 0 && <Note>{t(`${excluded} pairs are left out. At n = 300 and 10% only three sentences per intent are replaced, so "three sources" is the uniform list itself. Their difference is exactly zero and they are not a comparison.`,
              `已排除 ${excluded} 組。n = 300、10% 時每個意圖只替換 3 句，「三個來源」就是均勻清單本身，差值必為零，不算有效比較。`)}</Note>}
          </Block>
        );
      }}</Load>
      <P2Results stats={stats} kind={lens.kind} />
    </>
  );
}

function P2Results({ stats, kind }: { stats: Step1Stats; kind: Kind }) {
  const t = useT();
  const table = rows(stats.p2).filter((row) => row.kind === kind && row.compared);
  const sum = (representation: Representation, arrangement: "3" | "1", metric: Metric) => {
    const group = table.filter((row) => row.representation === representation && row.arrangement === arrangement && row.metric === metric);
    return { higher: group.reduce((s, row) => s + row.higher, 0), count: group.reduce((s, row) => s + row.count, 0) };
  };
  const gaps = table.filter((row) => row.metric === "nearest_neighbor");
  return (
    <Block title={t(`How often did the concentrated version score higher? ${kindName(t, kind)}`, `集中版有多常得到較高分數？${kindName(t, kind)}`)}
      figure={<RateTable caption={t(`Pairs where the concentrated version scored higher than the uniform one, ${kindName(t, kind)}`, `集中版分數高於均勻版的組數，${kindName(t, kind)}`)}
        columns={METRICS.map((metric) => metricShort(t, metric))}
        rows={REPRESENTATIONS.flatMap((name) => (["1", "3"] as const).map((arrangement) => ({
          label: `${REPRESENTATION_NAMES[name]}, ${arrangementName(t, arrangement)}`,
          cells: METRICS.map((metric) => { const { higher, count } = sum(name, arrangement, metric); return metric === "nearest_neighbor" ? { rate: null, text: t("by design", "由設計保證"), detail: `${higher}/${count}` } : { rate: higher / count, text: pct(higher / count), detail: `${higher}/${count}` }; }),
        })))} />}
      below={(
        <Details summary={t("Table: size of the nearest neighbor gap", "表格：平均最近鄰距離的差距")}>
        <DataTable caption={t("Size of the nearest neighbor gap", "平均最近鄰距離的差距")} rows={gaps} columns={[
          { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: t("Copies", "複本"), cell: (r) => arrangementName(t, r.arrangement) }, { head: "n", cell: (r) => r.n, numeric: true }, { head: t("Replaced", "替換"), cell: (r) => `${r.percent}%`, numeric: true },
          { head: t("Mean gap, 95% interval", "平均差距與 95% 區間"), cell: (r) => `${fixed(r.meanDelta as number, 4)} ${interval(r.meanDeltaLow as number, r.meanDeltaHigh as number, 4)}`, numeric: true }]} />
        </Details>
      )}>
      <h4>{t("Why nearest neighbor distance is higher by design", "為什麼平均最近鄰距離由設計保證較高")}</h4>
      <div className="side-text">
          <p>{t("Both versions remove the same positions and keep the same distinct sentences R. Let S_u be the sentences with copies in the uniform list and S_c ⊆ S_u those in the concentrated list. A sentence with a copy has nearest neighbor distance 0. A sentence without one has δ_i, its distance to the closest other sentence in R, which is the same in both lists. Subtracting the two averages leaves:",
            "兩版移除相同位置，保留的相異句子集合 R 也相同。令 S_u 為均勻版中有複本的句子，S_c ⊆ S_u 為集中版中有複本的句子。有複本的句子，最近鄰距離為 0；沒有複本的句子為 δ_i，也就是到 R 中其他句子的最近距離，兩版相同。兩個平均相減後得到：")}</p>
          <NearestFormula />
          <p>{t("The gap is strictly positive only if some sentence that lost its copies has δ_i > 0. Under the balance criterion, which treats every distinct sentence as its own class, concentrated copies should score lower, so this metric always ranks them the wrong way. Without that premise the word failure does not apply.",
            "只有在至少一個失去複本的句子 δ_i > 0 時，差距才嚴格為正。均衡度判準把每句相異文字視為一類，要求集中版分數較低，因此這個指標的排序必然相反。不採用這個前提，就不能稱為失效。")}</p>
      </div>
    </Block>
  );
}

function Diagnostics({ stats }: { stats: Step1Stats }) {
  const t = useT();
  const [metric, setMetric] = useState<"pairwise" | "qinf">("pairwise");
  const e4 = rows(stats.e4);
  const undefinedKappa = e4.filter((row) => row.kappa === null).length;
  const range = (values: (number | null)[], digits = 2) => { const v = values.filter((x) => x !== null); return `${fixed(Math.min(...v), digits)}–${fixed(Math.max(...v), digits)}`; };
  return (
    <>
      <Block title={t("Does removing the mean direction help?", "去掉平均方向有幫助嗎？")}
        figure={<RateTable caption={t("Reversal rate over 600 uniform pairs", "600 組均勻配對的反轉率")} columns={[kindName(t, "raw"), kindName(t, "centered")]}
          rows={REPRESENTATIONS.map((representation) => ({ label: REPRESENTATION_NAMES[representation], cells: (["raw", "centered"] as const).map((kind) => { const row = one(stats.p1Pooled, { representation, metric, kind }); return { rate: row.rate, text: pct(row.rate as number), detail: `${row.increase}/600` }; }) }))} />}>
        <Segmented label={t("Metric", "指標")} value={metric} onChange={setMetric} options={(["pairwise", "qinf"] as const).map((value) => ({ value, label: metricShort(t, value) }))} />
        <Note>{t("Centering subtracts the corpus mean from every vector. Reversals become rarer for pairwise distance but do not vanish, and for q = ∞ with TF-IDF they become more common. This is a diagnostic, not a repair.", "去均值是把每個向量減去全語料平均。平均成對距離的反轉變少但沒有消失，TF-IDF 的 q = ∞ 反而變多。這是診斷，不是修正方法。")}</Note>
      </Block>
      <Block title={t("Do pairwise distance and Vendi q = ∞ move together?", "平均成對距離與 Vendi q = ∞ 會同方向變動嗎？")}
        figure={<DataTable caption={t("Uniform copies, raw vectors, six cells of 100 pairs each", "均勻複製、原始向量，六格各 100 組")} rows={REPRESENTATIONS.map((name) => ({ name, cells: e4.filter((row) => row.representation === name && row.kind === "raw" && row.arrangement === "uniform") }))} columns={[
          { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.name] },
          { head: t("Same direction", "方向一致"), cell: (r) => pct(r.cells.reduce((s, c) => s + c.agreement * c.count, 0) / 600), numeric: true },
          { head: t("Per cell", "各格"), cell: (r) => `${pct(Math.min(...r.cells.map((c) => c.agreement)), 0)}–${pct(Math.max(...r.cells.map((c) => c.agreement)), 0)}`, numeric: true }, { head: "κ", cell: (r) => range(r.cells.map((c) => c.kappa)), numeric: true },
          { head: t("Spearman ρ of changes", "變化的 Spearman ρ"), cell: (r) => range(r.cells.map((c) => c.rho)), numeric: true }, { head: "‖x̄‖² / λ_max", cell: (r) => range(r.cells.map((c) => c.ratioClean), 3), numeric: true }]} />}
        below={(
      <Details summary={t(`Table: all ${e4.length} cells, ${undefinedKappa} with undefined κ`, `表格：全部 ${e4.length} 格，其中 ${undefinedKappa} 格的 κ 無定義`)}>
            <DataTable caption={t("κ is undefined where neither score ever rose, because chance agreement is then 1", "兩個分數都沒有上升時，隨機一致率為 1，κ 無定義")} rows={e4} columns={[
              { head: t("Representation", "文字表示"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: t("Vectors", "向量"), cell: (r) => kindName(t, r.kind) }, { head: t("Copies", "複本"), cell: (r) => arrangementName(t, r.arrangement) }, { head: "n", cell: (r) => r.n, numeric: true }, { head: t("Replaced", "替換"), cell: (r) => `${r.percent}%`, numeric: true },
              { head: t("Agreement, 95% interval", "一致率與 95% 區間"), cell: (r) => `${pct(r.agreement, 0)} [${pct(r.agreementLow, 0)}, ${pct(r.agreementHigh, 0)}]`, numeric: true },
              { head: "κ", cell: (r) => (r.kappa === null ? t("undefined", "無定義") : fixed(r.kappa, 2)), numeric: true }, { head: "ρ", cell: (r) => (r.rho === null ? t("undefined", "無定義") : fixed(r.rho, 2)), numeric: true }]} />
          </Details>
        )}>
        <Note>{t("The ratio compares the squared length of the mean vector with the largest eigenvalue of K/n. Near 1, one shared direction dominates both scores. Five points are consistent with that reading but cannot test it. Agreement also depends on how often each score rises, and a high value does not make the two metrics equivalent.", "比值是平均向量長度平方除以 K/n 的最大特徵值，接近 1 表示兩個分數都由同一個共同方向主導。五個點與此說法相符，但不足以檢定。一致率也受兩者各自上升率影響，數值高不代表兩個指標等價。")}</Note>
      </Block>
    </>
  );
}

export default function Robustness() {
  const t = useT();
  const stats = useData("step1/stats.json");
  const corpus = useData("corpus/clinc150.json");
  return (
    <div className="page">
      <PageHead kicker={t("Follow-up, Step 1", "後續研究 · Step 1")} title={t("Two hundred new bases, the same reversal", "兩百個新基底，反轉仍在")}
        apparatus={t("Memory wall", "記憶牆")} jumps={[{ id: "results", label: t("Full results", "完整結果") }, { id: "balance", label: t("Concentrated copies", "集中複製") }, { id: "diagnostics", label: t("Diagnostics", "診斷") }]}>
        <p>{t("Every mark below is one stored comparison: a clean subset and the same subset after duplication. Reveal them and watch the reversals accumulate.", "下面每個標記是一組已存的比較：一份乾淨子集，與它加入重複後的版本。逐一揭曉，看反轉如何累積。")}</p>
      </PageHead>
      <Load files={[stats, corpus]} height={700}>{(data, words) => (
        <>
          <MemoryWall stats={data} corpus={words} />
          <Section id="results" title={t("Reversals are common, average changes are tiny", "反轉很常見，平均變化卻很小")} intro={
            <p>{t("These bases are new, the corpus is not. The result rules out one lucky draw. It is not evidence from a second dataset.", "基底是新的，語料不是。這個結果排除了「剛好抽到」的疑慮，但不是第二份資料集的證據。")}</p>}>
            <CheckStatus experiment="step1" />
            <P1Results stats={data} />
          </Section>
          <Section id="balance" title={t("What if the copies pile up on few sentences?", "如果複本集中在少數句子？")} intro={
            <p>{t("A second criterion asks about balance. With the same total and the same distinct sentences, copies concentrated on fewer sources should score lower. It assumes that every distinct sentence is its own class. Its counts are never mixed with the reversals above.", "第二個判準看均衡度。總數與相異句子都相同時，複本越集中，分數應該越低。它假設每句相異文字自成一類。這裡的組數與上面的反轉分開計算。")}</p>}>
            <Concentration stats={data} corpus={words} />
          </Section>
          <Section id="diagnostics" title={t("Diagnostics", "診斷")}>
            <Diagnostics stats={data} />
            <Sources items={[["outputs/followup/step1/results/scores.csv", t("Scores", "分數")], ["outputs/followup/step1/samples/variants.jsonl", t("Replacement lists", "替換清單")], ["docs/followup/step1.md", t("Step 1 report", "Step 1 報告")]]} />
          </Section>
        </>
      )}</Load>
    </div>
  );
}
