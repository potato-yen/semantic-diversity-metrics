import { useMemo, type PointerEvent, type ReactNode } from "react";
import type { Direction } from "../data/contracts";
import { ARROWS } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { extent, inside, linear, log, markPath, Plot, textWidth, XAxis, YAxis, type Scale, type Shape } from "./chart";
import { TableScroll } from "./TableScroll";
import { DotField, type Dot, type FieldLayout } from "./DotField";
import { fixed, interval, signed, tickFormat } from "./format";
import { useTooltip, type Tip } from "./Tooltip";

type Tone = "ink" | "gray" | "pale" | "accent";

/* ---------- Estimates with intervals ---------- */
export interface ForestRow { key: string; label: string; mean: number; low: number; high: number; strong?: boolean; accent?: boolean }
/** Paired differences with 95% intervals, a zero line and an optional equivalence band. */
export function Forest({ label, rows, band, unit = "pp", digits = 2, lowSide, highSide, domain }: {
  label: string; rows: ForestRow[]; band?: number; unit?: string; digits?: number;
  lowSide?: string; highSide?: string; domain?: [number, number];
}) {
  const t = useT();
  const tooltip = useTooltip();
  const range = domain ?? extent([0, ...(band ? [-band, band] : []), ...rows.flatMap((row) => [row.low, row.high])], 0.08);
  return (
    <Plot label={`${label}. ${rows.map((row) => `${row.label}: ${signed(row.mean, digits)} ${unit}, ${interval(row.low, row.high, digits)}`).join("; ")}`}
      height={(width) => rows.length * (width < 560 ? 46 : 32) + 62} margin={{ left: 0, right: 0, top: 22, bottom: 38 }}>
      {(box) => {
        const wide = box.width >= 560;
        const left = wide ? 210 : 8, right = box.width - (wide ? 190 : 8);
        const x = linear(range, [left, right], wide ? 6 : 4);
        const step = wide ? 32 : 46;
        const y = (i: number) => box.top + step * (i + 0.5) + (wide ? 0 : 8);
        const inner = { ...box, left, right };
        return (
          <>
            {band && <rect className="band" x={x(-band)} width={x(band) - x(-band)} y={box.top} height={box.bottom - box.top} />}
            {/* On narrow screens the numbers sit above each row, so the zero line skips them. */}
            <path className="zero" d={wide ? `M${x(0)} ${box.top - 4}V${box.bottom}` : rows.map((_, i) => `M${x(0)} ${y(i) - 5}v14`).join("")} />
            {lowSide && x(0) > textWidth(lowSide) + 24 && <text className="hint" x={x(0) - 8} y={box.top - 10} textAnchor="end">← {lowSide}</text>}
            {highSide && box.width - x(0) > textWidth(highSide) + 24 && <text className="hint" x={x(0) + 8} y={box.top - 10}>{highSide} →</text>}
            {rows.map((row, i) => (
              <g key={row.key} className={`estimate ${row.strong ? "strong" : ""} tone-${row.accent ? "accent" : "ink"}`}
                onPointerMove={(event) => tooltip.show({ title: row.label, rows: [{ label: t("Mean", "平均"), value: `${signed(row.mean, digits)} ${unit}` }, { label: t("95% interval", "95% 區間"), value: interval(row.low, row.high, digits) }] }, event.clientX, event.clientY)}
                onPointerLeave={tooltip.hide}>
                <rect className="hit" x={0} width={box.width} y={y(i) - step / 2} height={step} />
                <text className="over" x={0} y={wide ? y(i) : y(i) - 14} dy="0.32em">{row.label}</text>
                <text className="value over" x={box.width} y={wide ? y(i) : y(i) - 14} dy="0.32em" textAnchor="end">{signed(row.mean, digits)} {interval(row.low, row.high, digits)}</text>
                <line className="stroke" x1={x(row.low)} x2={x(row.high)} y1={y(i)} y2={y(i)} />
                <path className="stroke" d={`M${x(row.low)} ${y(i) - 4}v8M${x(row.high)} ${y(i) - 4}v8`} />
                <path className="fill" d={markPath("dot", x(row.mean), y(i), row.strong ? 5 : 4)} />
              </g>
            ))}
            <XAxis box={inner} scale={x} format={tickFormat(x.ticks, true)} title={unit === "pp" ? t("percentage points", "百分點（pp）") : unit} />
          </>
        );
      }}
    </Plot>
  );
}

/* ---------- Single magnitudes ---------- */
export interface LollipopRow { key: string; label: string; detail?: string; value: number; shape: Shape; tone: Tone; strong?: boolean }
/** Values from zero on one shared scale, with the inputs of each row spelled out. */
export function Lollipop({ label, rows, format, title }: { label: string; rows: LollipopRow[]; format: (value: number) => string; title: string }) {
  const max = Math.max(...rows.map((row) => row.value)) * 1.06;
  return (
    <Plot label={`${label}. ${rows.map((row) => `${row.label}: ${format(row.value)}`).join("; ")}`} height={(width) => rows.length * (width < 700 ? 64 : 46) + 48} margin={{ left: 0, right: 0, top: 4, bottom: 40 }}>
      {(box) => {
        const wide = box.width >= 700, left = wide ? 330 : 8, right = box.width - (wide ? 84 : 60), step = wide ? 46 : 64;
        const x = linear([0, max], [left, right]);
        return (
          <>
            {rows.map((row, i) => {
              const top = box.top + step * i, y = top + (wide ? step / 2 : 48);
              return (
                <g key={row.key} className={`estimate ${row.strong ? "strong" : ""} tone-${row.tone}`}>
                  <text x={0} y={wide ? y - 8 : top + 14} dy="0.32em">{row.label}</text>
                  {row.detail && <text className="hint" x={0} y={wide ? y + 9 : top + 30} dy="0.32em">{row.detail}</text>}
                  <line className="stroke thin" x1={x(0)} x2={x(row.value)} y1={y} y2={y} />
                  <path className={row.shape === "ring" ? "stroke open filled" : "fill"} d={markPath(row.shape, x(row.value), y, 5)} />
                  <text className="value" x={x(row.value) + 12} y={y} dy="0.32em">{format(row.value)}</text>
                </g>
              );
            })}
            <XAxis box={{ ...box, left, right }} scale={x} format={tickFormat(x.ticks)} title={title} />
          </>
        );
      }}
    </Plot>
  );
}

/* ---------- Lines over an ordered axis ---------- */
export interface Series {
  key: string; label: string; line?: "solid" | "dashed" | "dotted" | "none"; shape?: Shape; tone?: Tone;
  points: { x: number; y: number; low?: number; high?: number }[];
}
export function LineChart({ label, series, height = 300, xFormat, yFormat, xTitle, xTicks, yDomain, scale = "linear", rules = [], children, xDomain }: {
  label: string; series: Series[]; height?: number; xFormat: (value: number) => string; yFormat: (value: number) => string;
  xTitle: string; xTicks: number[]; yDomain?: [number, number]; xDomain?: [number, number]; scale?: "linear" | "log";
  rules?: { y: number; label: string }[]; children?: (x: Scale, y: Scale) => ReactNode;
}) {
  const tooltip = useTooltip();
  const all = series.flatMap((item) => item.points);
  const yRange = yDomain ?? extent([0, ...all.flatMap((p) => [p.y, p.low ?? p.y, p.high ?? p.y])], 0.05);
  const low = Math.min(...xTicks), high = Math.max(...xTicks);
  const xs = [...new Set(all.map((p) => p.x))].sort((a, b) => a - b);
  return (
    <Plot label={label} height={height} margin={{ left: 50, right: 16, top: 14, bottom: 44 }}>
      {(box) => {
        const room = scale === "log" ? Math.pow(high / low, 0.05) : (high - low) * 0.05;
        const domain: [number, number] = xDomain ?? (scale === "log" ? [low / room, high * room] : [low - room, high + room]);
        const x = scale === "log" ? log(domain, [box.left, box.right], xTicks) : linear(domain, [box.left, box.right]);
        const y = linear(yRange, [box.bottom, box.top]);
        const hover = (event: PointerEvent<SVGRectElement>) => {
          const left = event.clientX - (event.currentTarget.ownerSVGElement?.getBoundingClientRect().left ?? 0);
          const at = xs.reduce((best, value) => (Math.abs(x(value) - left) < Math.abs(x(best) - left) ? value : best), xs[0] ?? 0);
          tooltip.show({ title: xFormat(at), rows: series.flatMap((item) => item.points.filter((p) => p.x === at).map((p) => ({ label: item.label, value: yFormat(p.y) }))) }, event.clientX, event.clientY);
        };
        return (
          <>
            <YAxis box={box} scale={y} format={yFormat} />
            <XAxis box={box} scale={x} ticks={xTicks} format={xFormat} title={xTitle} />
            {rules.map((rule) => (
              <g key={rule.label}><line className="rule" x1={box.left} x2={box.right} y1={y(rule.y)} y2={y(rule.y)} />
                <text className="hint" x={box.right} y={y(rule.y) - 5} textAnchor="end">{rule.label}</text></g>
            ))}
            {series.map((item) => (
              <g key={item.key} className={`series tone-${item.tone ?? "ink"}`}>
                {item.line !== "none" && <path className={`stroke ${item.line ?? "solid"}`} d={item.points.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)} ${y(p.y).toFixed(1)}`).join("")} />}
                {item.points.filter((p) => p.low !== undefined).map((p) => <line key={p.x} className="stroke" x1={x(p.x)} x2={x(p.x)} y1={y(p.low as number)} y2={y(p.high as number)} />)}
                {item.shape && <path className={["ring", "cross", "dash"].includes(item.shape) ? "stroke open" : "fill ringed"} d={item.points.map((p) => markPath(item.shape as Shape, x(p.x), y(p.y), 4.5)).join("")} />}
              </g>
            ))}
            {children?.(x, y)}
            {xs.length > 0 && <rect className="hit" x={box.left} y={box.top} width={Math.max(0, box.right - box.left)} height={box.bottom - box.top} onPointerMove={hover} onPointerLeave={tooltip.hide} />}
          </>
        );
      }}
    </Plot>
  );
}

/* ---------- Scores of independent subsets by level ---------- */
export interface LevelPoint { id: string; level: number; value: number }
export function LevelPlot({ label, levels, points, means, highlight, domain, height = 230, xTitle }: {
  label: string; levels: readonly number[]; points: LevelPoint[]; means: { level: number; mean: number; sd?: number }[];
  highlight?: string | null; domain: [number, number]; height?: number; xTitle: string;
}) {
  return (
    <Plot label={label} height={height} margin={{ left: 50, right: 8, top: 10, bottom: 42 }}>
      {(box) => {
        const slot = (box.right - box.left) / levels.length;
        const center = (level: number) => box.left + slot * (levels.indexOf(level) + 0.5);
        const y = linear(domain, [box.bottom, box.top], 4);
        // Horizontal offset only separates overlapping subsets; it carries no value.
        const spread = (id: string) => (((Number(id.split("-").at(-1)) * 7) % 30) / 29 - 0.5) * slot * 0.5;
        const rest = points.filter((point) => point.id !== highlight);
        const active = points.find((point) => point.id === highlight);
        return (
          <>
            <YAxis box={box} scale={y} format={tickFormat(y.ticks)} />
            <g className="axis">
              <line x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} />
              {levels.map((level) => <text key={level} x={center(level)} y={box.bottom + 17} textAnchor="middle">{level}</text>)}
              <text className="axis-title" x={(box.left + box.right) / 2} y={box.bottom + 35} textAnchor="middle">{xTitle}</text>
            </g>
            <path className="tone-gray fill soft" d={rest.map((p) => markPath("dot", center(p.level) + spread(p.id), y(p.value), 2.6)).join("")} />
            <g className="tone-ink">
              {means.length > 1 && <path className="stroke" d={means.map((m, i) => `${i ? "L" : "M"}${center(m.level)} ${y(m.mean)}`).join("")} />}
              {means.map((m) => (
                <g key={m.level}>
                  {m.sd !== undefined && <line className="stroke" x1={center(m.level)} x2={center(m.level)} y1={y(m.mean - m.sd)} y2={y(m.mean + m.sd)} />}
                  <path className="fill ringed" d={markPath("dot", center(m.level), y(m.mean), 4.5)} />
                </g>
              ))}
              {active && <path className="stroke open" d={markPath("ring", center(active.level) + spread(active.id), y(active.value), 5.5)} />}
            </g>
          </>
        );
      }}
    </Plot>
  );
}

/* ---------- Paired differences around zero ---------- */
export interface DeltaPoint { id: string; delta: number; direction: Direction; tip: Tip }
/** Stacked dots around a zero line. Rises are blue triangles, falls gray dots, ties open rings. */
export function DeltaStrip({ label, points, selected, onSelect, format, title, domainPoints, plain = false }: {
  label: string; points: DeltaPoint[]; selected?: string | null; onSelect?: (id: string) => void;
  format: (value: number) => string; title: string;
  /** Every value the axis must cover, so it does not move while records are revealed. */
  domainPoints?: readonly number[];
  /** Use neutral dots when a positive difference is not a reversal. */
  plain?: boolean;
}) {
  const range = useMemo(() => extent([0, ...(domainPoints ?? points.map((p) => p.delta))], 0.05), [domainPoints, points]);
  const layout = useMemo(() => (width: number): FieldLayout => {
    const x = linear(range, [6, width - 6], width < 420 ? 3 : 5);
    const bin = 9;
    const bins = new Map<number, DeltaPoint[]>();
    for (const point of points) {
      const key = Math.round(x(point.delta) / bin);
      bins.set(key, [...(bins.get(key) ?? []), point]);
    }
    const tallest = Math.max(1, ...[...bins.values()].map((group) => group.length));
    const plot = 215, step = Math.min(9, plot / tallest), base = plot + 14;
    const dots: Dot[] = [...bins].sort((a, b) => a[0] - b[0]).flatMap(([key, group]) =>
      [...group].sort((a, b) => a.delta - b.delta).map((point, i): Dot => ({
        key: point.id, x: key * bin, y: base - step * (i + 0.5), r: Math.min(3.8, Math.max(1.6, step * 0.42)),
        shape: point.direction === "increase" && !plain ? "up" : point.direction === "tie" ? "ring" : "dot",
        tone: point.direction === "increase" && !plain ? "accent" : plain ? "ink" : "gray", tip: point.tip,
      })));
    return {
      height: base + 40, dots,
      decoration: (
        <>
          <line className="zero" x1={x(0)} x2={x(0)} y1={4} y2={base + 4} />
          <g className="axis"><line x1={6} x2={width - 6} y1={base} y2={base} />
            {x.ticks.map((tick) => <text key={tick} x={inside(x(tick), width, format(tick))} y={base + 17} textAnchor="middle">{tick === 0 ? "0" : format(tick)}</text>)}
            <text className="axis-title" x={width / 2} y={base + 35} textAnchor="middle">{title}</text></g>
        </>
      ),
    };
  }, [points, range, format, title, plain]);
  return <DotField label={label} layout={layout} selected={selected ?? null} {...(onSelect ? { onSelect } : {})} reach={12} />;
}

/* ---------- Predicted against observed ---------- */
export interface ScatterPoint { key: string; x: number; y: number; shape: Shape; tone: Tone; tip: Tip }
export function Scatter({ label, points, max, xTitle, yTitle, format, selected }: {
  label: string; points: ScatterPoint[]; max: number; xTitle: string; yTitle: string; format: (value: number) => string; selected?: string | null;
}) {
  const layout = useMemo(() => (width: number): FieldLayout => {
    const size = width - 60, tall = Math.min(size, 400), left = 50, top = 26, bottom = top + tall;
    const x = linear([0, max], [left, left + size]), y = linear([0, max], [bottom, top]);
    return {
      height: bottom + 46,
      dots: points.map((p) => ({ key: p.key, x: x(p.x), y: y(p.y), r: points.length > 400 ? 2 : 2.8, shape: p.shape, tone: p.tone, tip: p.tip })),
      decoration: (
        <g className="axis">
          <text className="axis-title" x={0} y={12}>{yTitle}</text>
          {y.ticks.map((tick) => <g key={tick}><line className="grid" x1={left} x2={left + size} y1={y(tick)} y2={y(tick)} /><text x={left - 8} y={y(tick)} dy="0.32em" textAnchor="end">{format(tick)}</text></g>)}
          {x.ticks.map((tick) => <text key={tick} x={x(tick)} y={bottom + 17} textAnchor="middle">{format(tick)}</text>)}
          <line x1={left} x2={left + size} y1={bottom} y2={bottom} />
          <line className="rule" x1={x(0)} y1={y(0)} x2={x(max)} y2={y(max)} />
          <text className="hint" x={x(max) - 6} y={y(max) + 20} textAnchor="end">y = x</text>
          <text className="axis-title" x={left + size / 2} y={bottom + 37} textAnchor="middle">{xTitle}</text>
        </g>
      ),
    };
  }, [points, max, xTitle, yTitle, format]);
  return <DotField label={label} layout={layout} selected={selected ?? null} reach={14} />;
}

/* ---------- Reversal counts ---------- */
/** Horizontal share bar. Order and text repeat what the tones say. */
export function DirectionBar({ increase, tie, decrease, note }: { increase: number; tie: number; decrease: number; note?: string }) {
  const t = useT();
  const total = increase + tie + decrease;
  const share = (value: number) => `${total ? (value / total) * 100 : 0}%`;
  return (
    <div className="direction-bar">
      <div className="bar" aria-hidden="true"><i className="up" style={{ width: share(increase) }} /><i className="tie" style={{ width: share(tie) }} /><i className="down" style={{ width: share(decrease) }} /></div>
      <p>
        <span className={increase ? "accent" : ""}>{ARROWS.increase} {increase} {t("rose", "上升")}</span>
        <span>{ARROWS.tie} {tie} {t("tied", "持平")}</span><span>{ARROWS.decrease} {decrease} {t("fell", "下降")}</span>
        {total > 0 && <span className="muted">{fixed((increase / total) * 100, 1)}%{note ? ` ${note}` : ""}</span>}
      </p>
    </div>
  );
}

/** Shaded table. One hue, light to strong, and the number is always printed. */
export function RateTable({ caption, columns, rows, max = 0.5 }: {
  caption: string; columns: string[]; rows: { label: string; cells: { rate: number | null; text: string; detail?: string }[] }[]; max?: number;
}) {
  return (
    <TableScroll label={caption}>
      <table className="rates">
        <caption><span>{caption}</span></caption>
        <thead><tr><td />{columns.map((column) => <th key={column} scope="col">{column}</th>)}</tr></thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}><th scope="row">{row.label}</th>
              {row.cells.map((cell, i) => (
                <td key={i} style={{ "--level": cell.rate === null ? 0 : Math.min(1, cell.rate / max) } as React.CSSProperties}>
                  <b>{cell.text}</b>{cell.detail && <small>{cell.detail}</small>}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </TableScroll>
  );
}
