import { useState } from "react";
import { Link } from "react-router-dom";
import { Load } from "../components/controls";
import { count } from "../components/format";
import { intentAt, IntentGrid } from "../components/IntentGrid";
import { PageHead, Section } from "../components/page";
import type { Corpus } from "../data/contracts";
import { useData } from "../data/load";
import { domainName } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { MetricBench } from "./MetricBench";

const readable = (name: string) => (name.charAt(0).toUpperCase() + name.slice(1)).replaceAll("_", " ");

function CorpusExplorer({ corpus }: { corpus: Corpus }) {
  const t = useT();
  // Opens on "roll dice", a short example in the middle of the grid.
  const [selected, setSelected] = useState(() => {
    const index = corpus.domains.flatMap((domain) => domain.intents).findIndex((intent) => intent.name === "roll_dice");
    return Math.max(0, index);
  });
  const intent = intentAt(corpus, selected);
  return (
    <div className="lab">
      <IntentGrid corpus={corpus} selected={selected} onSelect={setSelected}
        label={t("150 intents in 10 domains. Arrow keys move between them.", "10 個領域共 150 個意圖，可用方向鍵移動。")} />
      <div className="intent-card" aria-live="polite">
        <p className="muted">{domainName(t, intent.domain)}</p>
        <h3>{readable(intent.name)}</h3>
        <q lang="en">{intent.examples[0]?.text}</q>
        <p className="muted">{intent.count} {t("sentences", "句")}</p>
        <p className="note">{t("Example from ", "例句取自 ")}<a href={corpus.licence.paper} target="_blank" rel="noreferrer">CLINC150</a>, <a href={corpus.licence.file} target="_blank" rel="noreferrer">{corpus.licence.name}</a></p>
      </div>
    </div>
  );
}

export default function Overview() {
  const t = useT();
  const corpus = useData("corpus/clinc150.json");
  return (
    <div className="page">
      <PageHead title={t("What is diversity?", "什麼是多樣性？")} apparatus={t("Metric workbench", "指標工作台")}>
        <p>{t("Three scores look at the same sentences and answer three different questions.", "同一批句子，三種分數回答的是三個不同的問題。")}</p>
      </PageHead>
      <MetricBench />
      <Load files={[corpus]}>{(data) => (
        <Section id="corpus" title={t("Labels let us control it", "有標籤，才能控制多樣性")} intro={
          <p>{t(`CLINC150 has ${count(data.rows)} sentences after cleaning, sorted into ${data.domains.length} domains and ${data.domains.reduce((sum, d) => sum + d.intents.length, 0)} intents. Each dot is one intent. We use these labels as a stand-in for diversity, not as its true value.`,
            `CLINC150 清洗後有 ${count(data.rows)} 句，分成 ${data.domains.length} 個領域、${data.domains.reduce((sum, d) => sum + d.intents.length, 0)} 種意圖。一個點是一種意圖。我們用這些標籤代表多樣性，它們不是多樣性的絕對真值。`)}</p>}>
          <CorpusExplorer corpus={data} />
        </Section>
      )}</Load>
      <Link className="next" to="/intent-richness">{t("Next: Intent richness", "下一頁：意圖豐富度")} →</Link>
    </div>
  );
}
