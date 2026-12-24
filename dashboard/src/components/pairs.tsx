import type { Direction } from "../data/contracts";
import { ARROWS, directionName } from "../i18n/labels";
import type { Translate } from "../i18n/locale";
import { useT } from "../i18n/locale";
import { delta as formatDelta, score } from "./format";
import type { Tip } from "./Tooltip";

/** Reference, compared score and signed change of one stored pair. */
export function PairReadout({ rows, names }: { rows: { label: string; reference: number; compared: number; delta: number; direction: Direction }[]; names: [string, string] }) {
  const t = useT();
  return (
    <div className="readout" data-testid="pair-readout">
      {rows.map((row) => (
        <div key={row.label}>
          <span>{row.label}<br /><span className="muted">{names[0]} {score(row.reference)}</span></span>
          <span className="big" title={names[1]}><span className="visually-hidden">{names[1]} </span>{score(row.compared)}</span>
          <span className={`change ${row.direction === "increase" ? "accent" : ""}`}>{ARROWS[row.direction]} {formatDelta(row.delta)}<br /><span className="muted">{directionName(t, row.direction)}</span></span>
        </div>
      ))}
    </div>
  );
}
export function pairTip(t: Translate, title: string, names: [string, string], row: { reference: number; compared: number; delta: number; direction: Direction }): Tip {
  return { title, rows: [{ label: names[0], value: score(row.reference) }, { label: names[1], value: score(row.compared) }, { label: t("Change", "差值"), value: `${ARROWS[row.direction]} ${formatDelta(row.delta)}` }] };
}
