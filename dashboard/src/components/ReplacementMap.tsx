import { useCallback, useState } from "react";
import type { Corpus } from "../data/contracts";
import { useT } from "../i18n/locale";
import { DotField, type Dot, type FieldLayout } from "./DotField";
import { intentAt } from "./IntentGrid";
import { Legend } from "./chart";
import { DataTable, Details } from "./page";

/**
 * The real replacement list of one contaminated subset. Rows are intents and columns are positions
 * in the stored sentence list. Nothing here is an embedding coordinate.
 */
export function ReplacementMap({ corpus, intents, perIntent, replacements, idAt, title }: {
  corpus: Corpus; intents: readonly number[]; perIntent: number; replacements: readonly (readonly [number, number])[];
  idAt?: ((position: number) => string) | undefined; title: string;
}) {
  const t = useT();
  const [selected, setSelected] = useState<string | null>(null);
  const layout = useCallback((width: number): FieldLayout => {
    const source = new Map(replacements.map(([removed, from]) => [removed, from]));
    const copies = new Map<number, number>();
    for (const [, from] of replacements) copies.set(from, (copies.get(from) ?? 0) + 1);
    const side = width >= 620 ? 168 : 0;
    const columns = perIntent > 30 && width < 900 ? 30 : perIntent;
    const lines = Math.ceil(perIntent / columns);
    const cell = Math.min(22, (width - side) / columns);
    const gap = side ? 10 : 24, line = Math.max(cell, 13), row = lines * line + gap;
    const dots: Dot[] = [];
    intents.forEach((intent, c) => {
      for (let i = 0; i < perIntent; i += 1) {
        const position = c * perIntent + i;
        const from = source.get(position), extra = copies.get(position) ?? 0;
        const id = idAt?.(position);
        const rows = [{ label: t("Intent", "意圖"), value: intentAt(corpus, intent).name }, ...(id ? [{ label: "ID", value: id }] : [])];
        dots.push({
          key: String(position), x: side + cell * ((i % columns) + 0.5),
          y: c * row + (side ? 8 : 26) + line * (Math.floor(i / columns) + 0.1),
          r: from !== undefined ? Math.min(3.4, cell * 0.3) : extra ? Math.min(5.5, cell * 0.44) : Math.min(3, cell * 0.28),
          shape: from !== undefined ? "cross" : "dot", tone: from !== undefined ? "gray" : extra ? "ink" : "pale",
          tip: { title: from !== undefined ? t(`Position ${position}: removed, now a copy of ${from}`, `位置 ${position}：已移除，改為位置 ${from} 的複本`)
            : extra ? t(`Position ${position}: copied, now ×${extra + 1}`, `位置 ${position}：被複製，現在 ×${extra + 1}`) : t(`Position ${position}: unchanged`, `位置 ${position}：未變動`), rows },
        });
      }
    });
    return {
      height: Math.ceil(intents.length * row), dots,
      decoration: intents.map((intent, c) => <text key={intent} className="row-label" x={0} y={c * row + (side ? 9 : 10)} dy="0.35em">{intentAt(corpus, intent).name.replaceAll("_", " ")}</text>),
    };
  }, [corpus, idAt, intents, perIntent, replacements, t]);
  // Copies per source, stated once in the legend: labels on neighboring marks would collide.
  const uses = new Map<number, number>();
  for (const [, from] of replacements) uses.set(from, (uses.get(from) ?? 1) + 1);
  const counts = [...new Set(uses.values())].sort((a, b) => a - b).map((value) => `×${value}`).join(", ");
  return (
    <div>
      <Legend items={[
        { label: t("unchanged", "未變動"), shape: "dot", tone: "pale" }, { label: t("removed", "已移除"), shape: "cross", tone: "gray" },
        { label: counts ? t(`source, now ${counts}`, `來源，現在 ${counts}`) : t("source", "來源"), shape: "dot", tone: "ink" }]} />
      <DotField label={title} layout={layout} selected={selected} onSelect={setSelected} />
      {idAt && replacements.length > 0 && (
        <Details summary={t(`All ${replacements.length} replacements`, `全部 ${replacements.length} 筆替換`)}>
          <DataTable caption={title} rows={replacements} columns={[
            { head: t("Removed position", "移除位置"), cell: (r) => r[0], numeric: true }, { head: t("Removed ID", "移除的 ID"), cell: (r) => <code>{idAt(r[0])}</code> },
            { head: t("Source position", "來源位置"), cell: (r) => r[1], numeric: true }, { head: t("Source ID", "來源 ID"), cell: (r) => <code>{idAt(r[1])}</code> }]} />
        </Details>
      )}
    </div>
  );
}
