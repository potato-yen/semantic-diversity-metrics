import { useLayoutEffect, useRef, useState, type ReactNode } from "react";

/** Width of a container in CSS pixels, so text in every figure keeps its real size. */
export function useWidth<E extends HTMLElement>() {
  const ref = useRef<E>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    setWidth(Math.floor(node.getBoundingClientRect().width));
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(([entry]) => { if (entry) setWidth(Math.floor(entry.contentRect.width)); });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

export type Scale = ((value: number) => number) & { ticks: number[]; domain: [number, number] };

export function niceTicks(low: number, high: number, target = 5): number[] {
  if (!(high > low)) return [low];
  const rough = (high - low) / target;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough) ?? rough;
  const result: number[] = [];
  for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i += 1) result.push(Number((i * step).toPrecision(12)));
  return result;
}
export function linear(domain: [number, number], range: [number, number], target = 5): Scale {
  const [a, b] = domain;
  const span = b - a || 1;
  return Object.assign((value: number) => range[0] + ((value - a) / span) * (range[1] - range[0]),
    { ticks: niceTicks(a, b, target), domain });
}
export function log(domain: [number, number], range: [number, number], ticks: number[]): Scale {
  const inner = linear([Math.log(domain[0]), Math.log(domain[1])], range);
  return Object.assign((value: number) => inner(Math.log(value)), { ticks, domain });
}
/** Extent with a little room, so marks never sit on the frame. */
export function extent(values: Iterable<number>, room = 0.06): [number, number] {
  let low = Infinity, high = -Infinity;
  for (const value of values) { low = Math.min(low, value); high = Math.max(high, value); }
  if (!Number.isFinite(low)) return [0, 1];
  const pad = (high - low || Math.abs(high) || 1) * room;
  return [low - pad, high + pad];
}

export interface Box { left: number; right: number; top: number; bottom: number; width: number; height: number }

/** Responsive SVG frame. The label must state what the figure shows; numbers live in a table next to it. */
export function Plot({ label, height, margin = {}, children, className }: {
  label: string; height: number | ((width: number) => number); className?: string;
  margin?: Partial<Record<"left" | "right" | "top" | "bottom", number>>; children: (box: Box) => ReactNode;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const tall = typeof height === "function" ? height(width) : height;
  const { left = 52, right = 12, top = 12, bottom = 36 } = margin;
  return (
    <div ref={ref} className={`plot ${className ?? ""}`} style={{ minHeight: tall }}>
      {width > 0 && (
        <svg width={width} height={tall} role="img" aria-label={label}>
          {children({ left, right: width - right, top, bottom: tall - bottom, width, height: tall })}
        </svg>
      )}
    </div>
  );
}

/** Rough width of a 12px label. Chinese characters are about twice as wide as Latin ones. */
export const textWidth = (text: string) => [...text].reduce((sum, c) => sum + (c > "\u2e7f" || c === "%" ? 12.5 : 7.2), 0);
/** Shift a centred label just enough to stay inside the drawing. */
export function inside(x: number, width: number, text: string): number {
  const half = textWidth(text) / 2;
  return Math.max(half, Math.min(width - half, x));
}

export function XAxis({ box, scale, format, title, ticks = scale.ticks }: {
  box: Box; scale: Scale; format: (value: number) => string; title?: string; ticks?: number[];
}) {
  return (
    <g className="axis">
      <line x1={box.left} x2={box.right} y1={box.bottom} y2={box.bottom} />
      {ticks.map((tick) => (
        <g key={tick} transform={`translate(${scale(tick)},${box.bottom})`}>
          <line y2={4} /><text x={inside(scale(tick), box.width, format(tick)) - scale(tick)} y={17} textAnchor="middle">{format(tick)}</text>
        </g>
      ))}
      {title && <text className="axis-title" x={inside((box.left + box.right) / 2, box.width, title)} y={box.bottom + 33} textAnchor="middle">{title}</text>}
    </g>
  );
}
export function YAxis({ box, scale, format, ticks = scale.ticks }: { box: Box; scale: Scale; format: (value: number) => string; ticks?: number[] }) {
  return (
    <g className="axis">
      {ticks.map((tick) => (
        <g key={tick} transform={`translate(0,${scale(tick)})`}>
          <line className="grid" x1={box.left} x2={box.right} />
          <text x={box.left - 8} dy="0.32em" textAnchor="end">{format(tick)}</text>
        </g>
      ))}
    </g>
  );
}

export type Shape = "dot" | "ring" | "square" | "up" | "cross" | "diamond" | "dash";
/** Path of one mark, so many marks can share a single element. */
export function markPath(shape: Shape, x: number, y: number, r: number): string {
  switch (shape) {
    case "dot": case "ring":
      return `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
    case "square": return `M${x - r} ${y - r}h${2 * r}v${2 * r}h${-2 * r}Z`;
    case "up": return `M${x} ${y - 1.15 * r}L${x + 1.1 * r} ${y + 0.85 * r}H${x - 1.1 * r}Z`;
    case "diamond": return `M${x} ${y - 1.3 * r}L${x + 1.3 * r} ${y}L${x} ${y + 1.3 * r}L${x - 1.3 * r} ${y}Z`;
    case "cross": return `M${x - r} ${y - r}L${x + r} ${y + r}M${x + r} ${y - r}L${x - r} ${y + r}`;
    case "dash": return `M${x - r} ${y}H${x + r}`;
  }
}

export interface LegendItem { label: string; shape?: Shape; line?: "solid" | "dashed" | "dotted"; tone?: "ink" | "gray" | "pale" | "accent"; small?: boolean }
export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <ul className="legend">
      {items.map((item) => (
        <li key={item.label}>
          <svg width="22" height="12" aria-hidden="true" className={`tone-${item.tone ?? "ink"}`}>
            {item.line && <line x1="1" x2="21" y1="6" y2="6" className={`stroke ${item.line}`} />}
            {item.shape && <path d={markPath(item.shape, 11, 6, item.small ? 2 : 4)} className={item.shape === "ring" || item.shape === "cross" || item.shape === "dash" ? "stroke open" : "fill"} />}
          </svg>
          {item.label}
        </li>
      ))}
    </ul>
  );
}
