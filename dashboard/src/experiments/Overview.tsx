import { useMemo, useState } from "react";
import { Circle, place } from "../components/Circle";
import { Load } from "../components/controls";
import { count, fixed, signed } from "../components/format";
import { intentAt, IntentGrid } from "../components/IntentGrid";
import { VendiFormula } from "../components/Math";
import { DataTable, Details, Note, PageHead, Section, Source } from "../components/page";
import type { Corpus } from "../data/contracts";
import { useData } from "../data/load";
import { domainName, metricName } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { scoreCircle, stacks } from "../math/circle";

const START = [-62, -37, -13, 9, 31, 55, 82, 121];
/** Which point each click replaces, and which one it copies. Fixed, so the demo can be repeated.
 * After four clicks every point has a twin: nearest neighbor distance is 0 while pairwise distance is above its start. */
const REPLACEMENTS: [number, number][] = [[3, 7], [4, 1], [2, 6], [5, 0]];

function Change({ now, start }: { now: number; start: number }) {
  const t = useT();
  const change = now - start;
  if (Math.abs(change) < 5e-4) return <span>{t("same as start", "與初始相同")}</span>;
  return <span>{change > 0 ? "↑" : "↓"} {signed(change, 3)} {t("from start", "相對初始")}</span>;
}

export function MetricBench() {
  const t = useT();
  const [angles, setAngles] = useState(START);
  const [selected, setSelected] = useState<number | null>(null);
  const [step, setStep] = useState(0);
  const [message, setMessage] = useState<[number, number] | null>(null);
  const start = useMemo(() => scoreCircle(START), []);
  const now = useMemo(() => scoreCircle(angles), [angles]);
  const move = (index: number, angle: number) => { setMessage(null); setAngles((list) => list.map((value, i) => (i === index ? angle : value))); };
  const replace = () => {
    const [removed, source] = REPLACEMENTS[step % REPLACEMENTS.length] as [number, number];
    setAngles((list) => list.map((value, i) => (i === removed ? (list[source] as number) : value)));
    setStep(step + 1);
    setSelected(removed);
    setMessage([removed, source]);
  };
  const reset = () => { setAngles(START); setStep(0); setSelected(null); setMessage(null); };
  const chords = angles.flatMap((a, i) => angles.slice(i + 1).map((b, j) => {
    const p = place(a), q = place(b);
    return <line key={`${i}-${j}`} className="chord" x1={p.x} y1={p.y} x2={q.x} y2={q.y} />;
  }));
  const handles = { angles, selected, onMove: move, onSelect: setSelected };
  const copies = stacks(angles).filter((stack) => stack.members.length > 1).length;
  return (
    <div className="bench">
      <div className="bench-actions">
        <button type="button" className="primary" onClick={replace} disabled={step >= REPLACEMENTS.length}>{t("Replace one with a copy", "把一點換成複本")}</button>
        <button type="button" onClick={reset}>{t("Reset", "重設")}</button>
        <span className="muted" role="status">
          {message
            ? t(`Point ${message[0] + 1} became a copy of point ${message[1] + 1}.`, `點 ${message[0] + 1} 已換成點 ${message[1] + 1} 的複本。`)
            : t("Drag a point around the circle, or focus it and use the arrow keys.", "沿圓周拖動任一點，或選取後用方向鍵移動。")}
        </span>
      </div>
      <div className="panels" data-testid="bench">
        <div className="metric-panel">
          <h3>{metricName(t, "pairwise")}</h3>
          <div className="metric-value"><b data-testid="bench-pairwise">{fixed(now.pairwise, 3)}</b><Change now={now.pairwise} start={start.pairwise} /></div>
          <Circle {...handles} label={t("Eight vectors with a line between every pair", "八個向量，每一對之間都有連線")}>{chords}</Circle>
          <Note>{t("The average over every pair. Each line counts once.", "所有點對距離的平均，每條線算一次。")}</Note>
        </div>
        <div className="metric-panel">
          <h3>{metricName(t, "nearest_neighbor")}</h3>
          <div className="metric-value"><b data-testid="bench-nearest">{fixed(now.nearest, 3)}</b><Change now={now.nearest} start={start.nearest} /></div>
          <Circle {...handles} label={t("Eight vectors, each linked to its nearest neighbor", "八個向量，各自連到最近的鄰居")}>
            {now.links.map((link) => { const p = place(angles[link.from] as number), q = place(angles[link.to] as number); return <line key={link.from} className="near" x1={p.x} y1={p.y} x2={q.x} y2={q.y} />; })}
          </Circle>
          <Note>{copies
            ? t("Each point keeps only its closest neighbor. A copy sits on its source, so both contribute 0.", "每點只看最近的鄰居。複本與來源重疊，兩者的距離都是 0。")
            : t("Each point keeps only its closest neighbor.", "每點只看最近的鄰居。")}</Note>
        </div>
        <div className="metric-panel">
          <h3>{metricName(t, "vendi")}</h3>
          <div className="metric-value"><b data-testid="bench-vendi">{fixed(now.vendi, 3)}</b><Change now={now.vendi} start={start.vendi} /></div>
          <svg viewBox="0 0 300 300" className="spectrum" role="img"
            aria-label={t(`Two eigenvalue shares: ${fixed(now.spectrum[0], 3)} and ${fixed(now.spectrum[1], 3)}`, `兩個特徵值占比：${fixed(now.spectrum[0], 3)} 與 ${fixed(now.spectrum[1], 3)}`)}>
            <line x1="40" x2="270" y1="250" y2="250" stroke="var(--mid)" />
            <line x1="40" x2="270" y1="145" y2="145" stroke="var(--gray)" strokeDasharray="4 4" />
            <text x="262" y="138" textAnchor="start" dx="-6">0.5</text>
            {now.spectrum.map((value, i) => (
              <g key={i}>
                <rect className={i ? "low" : ""} x={62 + i * 96} width={56} y={250 - value * 210} height={value * 210} />
                <text x={90 + i * 96} y={242 - value * 210} textAnchor="middle">{fixed(value, 3)}</text>
                <text x={90 + i * 96} y={270} textAnchor="middle">λ{"₁₂"[i]}</text>
              </g>
            ))}
          </svg>
          <Note>{t("How evenly the eigenvalues of the similarity matrix are spread, read as an effective number of distinct items. Two equal bars of 0.5 give the maximum.", "相似度矩陣特徵值分布得多平均，可讀成「有效的相異項目數」。兩條都是 0.5 時最高。")}</Note>
        </div>
      </div>
      <Note>{t(
        "These eight points are synthetic unit vectors scored with the study's cosine distance. In two dimensions the similarity matrix has rank 2 at most, so no Vendi Score here can exceed 2. The study uses 384 to 2,560 dimensions, or TF-IDF.",
        "這八個點是人工單位向量，用與研究相同的餘弦距離計分。二維向量的相似度矩陣秩最多為 2，因此這裡的 Vendi Score 不會超過 2。正式研究使用 384 至 2,560 維向量或 TF-IDF。")}</Note>
      <Details summary={t("Vendi Score at q = 1, 2 and ∞", "q = 1、2、∞ 的 Vendi Score")}>
        <div className="prose"><VendiFormula />
          <p>{t("The orders share one spectrum λ and differ in how much the largest eigenvalue counts. q = 1 is the exponential of the entropy, q = 2 is one over the sum of squares, and q = ∞ is one over the largest eigenvalue.",
            "各階數使用同一組特徵值 λ，差別在於最大特徵值的權重。q = 1 是熵的指數，q = 2 是平方和的倒數，q = ∞ 是最大特徵值的倒數。")}</p></div>
        <DataTable caption={t("Current synthetic points", "目前的人工資料點")} rows={[["q = 1", now.vendi, start.vendi], ["q = 2", now.q2, start.q2], ["q = ∞", now.qinf, start.qinf]] as [string, number, number][]}
          columns={[{ head: t("Order", "階數"), cell: (r) => r[0] }, { head: t("Now", "目前"), cell: (r) => fixed(r[1], 4), numeric: true }, { head: t("Start", "初始"), cell: (r) => fixed(r[2], 4), numeric: true }]} />
      </Details>
    </div>
  );
}

function CorpusExplorer({ corpus }: { corpus: Corpus }) {
  const t = useT();
  const [selected, setSelected] = useState(0);
  const intent = intentAt(corpus, selected);
  return (
    <div className="device">
      <IntentGrid corpus={corpus} selected={selected} onSelect={setSelected}
        label={t("150 intents in 10 domains. Use the arrow keys to move and Enter to open one.", "10 個領域共 150 個意圖。用方向鍵移動，按 Enter 開啟。")} />
      <div className="intent-card" aria-live="polite">
        <h3 className="mono">{intent.name}</h3>
        <dl><dt>{t("Domain", "領域")}</dt><dd>{domainName(t, intent.domain)}</dd><dt>{t("Sentences after cleaning", "清洗後句數")}</dt><dd>{intent.count}</dd></dl>
        {intent.examples.map((example) => <blockquote key={example.id} lang="en">{example.text}<br /><code className="muted">{example.id}</code></blockquote>)}
        <Note>{t("Unedited crowdsourced sentences from ", "未經修改的群眾外包原句，取自 ")}
          <a href={corpus.licence.paper} target="_blank" rel="noreferrer">CLINC150</a>, <a href={corpus.licence.file} target="_blank" rel="noreferrer">{corpus.licence.name}</a>.</Note>
      </div>
    </div>
  );
}

export default function Overview() {
  const t = useT();
  const corpus = useData("corpus/clinc150.json");
  const manifest = useData("manifest.json");
  return (
    <div className="page">
      <PageHead title={t("Three ways to score diversity", "三種計算多樣性的方式")} apparatus={t("Metric workbench", "指標工作台")}
        jumps={[{ id: "corpus", label: t("The corpus", "語料") }, { id: "route", label: t("How the study proceeds", "研究如何推進") }]}>
        <p>{t("The same points, three different answers. Move one, or replace it with a copy, and watch which scores notice.", "同一批點，三種答案。移動其中一點，或把它換成複本，看看哪些分數會察覺。")}</p>
      </PageHead>
      <MetricBench />
      <Section id="corpus" title={t("What the scores are applied to", "這些分數用在什麼資料上")} intro={
        <p>{t("CLINC150 holds short requests to a voice assistant. Each row is a domain and each dot an intent. The study uses these labels to control how diverse a subset is. They stand in for diversity and are never given to the metrics.",
          "CLINC150 是對語音助理說的短句。每列是一個領域，每點是一個意圖。研究用這些標籤控制子集有多多樣。標籤只是多樣性的代理，不會提供給任何指標。")}</p>}>
        <Load files={[corpus, manifest]}>{(data, info) => (
          <>
            <CorpusExplorer corpus={data} />
            <Note>{t(
              `CLINC150 has ${count(data.rows)} sentences after cleaning, in ${data.domains.length} domains and 150 intents. Step 2 adds ${count(info.datasets.wos.rows)} WOS abstracts. These are whole-corpus totals; each experiment draws from the classes that can fill its quota.`,
              `CLINC150 清洗後有 ${count(data.rows)} 句，涵蓋 ${data.domains.length} 個領域、150 個意圖。Step 2 另加入 ${count(info.datasets.wos.rows)} 篇 WOS 摘要。這些是整份語料的總數，各實驗只從名額足夠的類別抽樣。`)}</Note>
          </>
        )}</Load>
      </Section>
      <Section id="route" title={t("How the study proceeds", "研究如何推進")}>
        <ol className="points">
          <li><a href="#/intent-richness">{t("Add intents", "增加意圖")}</a>{t(", then ", "，再")}<a href="#/domain-breadth">{t("spread them over domains", "擴大領域")}</a>{t(". Average scores mostly rise, as they should.", "。平均分數大多如預期上升。")}</li>
          <li><a href="#/duplication">{t("Swap sentences for copies", "把句子換成複本")}</a>{t(". Diversity falls, yet pairwise distance often rises.", "。多樣性下降，平均成對距離卻經常上升。")}</li>
          <li><a href="#/robustness">{t("Draw 200 new bases", "重抽 200 個新基底")}</a>{t(" to see whether the reversal survives.", "，檢查反轉是否仍在。")}</li>
          <li><a href="#/prediction">{t("Predict reversals on another dataset", "在另一份資料上預測反轉")}</a>{t(" before scoring it.", "，預測先於計分。")}</li>
          <li><a href="#/formula">{t("Test where the formula stops being useful", "檢驗公式的優勢與邊界")}</a>{t(".", "。")}</li>
        </ol>
        <Note>{t("Full rules: ", "完整規格：")}<Source path="docs/followup/protocol.md" /></Note>
      </Section>
    </div>
  );
}
