import { useCallback } from "react";
import type { Corpus } from "../data/contracts";
import { domainName } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { DotField, type Dot, type FieldLayout } from "./DotField";

/** Position of an intent in the sorted 10 × 15 list. */
export function intentAt(corpus: Corpus, index: number) {
  const domain = corpus.domains[Math.floor(index / 15)];
  const intent = domain?.intents[index % 15];
  if (!domain || !intent) throw new Error(`Unknown intent ${index}`);
  return { domain: domain.name, ...intent };
}

/** One row per domain, one dot per intent. Position inside a row is alphabetical and carries no meaning. */
export function IntentGrid({ corpus, label, lit, perIntent, order, selected, onSelect }: {
  corpus: Corpus; label: string; lit?: ReadonlySet<number>; perIntent?: number;
  /** Reveal order of lit intents, for the staggered display. */
  order?: ReadonlyMap<number, number>; selected?: number | null; onSelect?: (index: number) => void;
}) {
  const t = useT();
  const layout = useCallback((width: number): FieldLayout => {
    const side = width >= 460;
    const start = side ? 142 : 0;
    const cell = Math.min(38, (width - start) / 15);
    const row = side ? Math.min(36, Math.max(26, cell)) : 40;
    const dots: Dot[] = [];
    // Without a sample to light up, the grid is a browser: it marks the chosen intent and its domain.
    const row0 = lit || selected == null ? -1 : Math.floor(selected / 15);
    corpus.domains.forEach((domain, d) => domain.intents.forEach((intent, i) => {
      const index = d * 15 + i;
      const on = lit ? lit.has(index) : true;
      dots.push({
        key: String(index), x: start + cell * (i + 0.5), y: side ? row * (d + 0.5) : row * d + 28,
        r: !lit ? (index === selected ? Math.min(8.5, cell * 0.4) : Math.min(4.5, cell * 0.24)) : on ? Math.min(8, cell * 0.32) : 2.5, shape: "dot",
        tone: lit ? (on ? "ink" : "pale") : index === selected ? "ink" : d === row0 ? "gray" : "pale",
        ...(on && order ? { delay: Math.min(600, (order.get(index) ?? 0) * 14) } : {}),
        tip: { title: intent.name, rows: [
          { label: t("Domain", "領域"), value: domainName(t, domain.name) },
          lit ? { label: t("In this subset", "本子集"), value: on ? `${perIntent ?? 0} ${t("sentences", "句")}` : t("not drawn", "未抽中") }
            : { label: t("Sentences after cleaning", "清洗後句數"), value: String(intent.count) }] },
      });
    }));
    return {
      height: Math.ceil(row * 10), dots,
      decoration: corpus.domains.map((domain, d) => (
        <text key={domain.name} className={d === row0 ? "row-label on" : "row-label"} x={0} y={side ? row * (d + 0.5) : row * d + 13} dy={side ? "0.32em" : 0}>{domainName(t, domain.name)}</text>
      )),
    };
  }, [corpus, lit, order, perIntent, selected, t]);
  return <DotField live={!lit} label={label} layout={layout} selected={selected == null ? null : String(selected)} onSelect={onSelect && ((key) => onSelect(Number(key)))} />;
}
