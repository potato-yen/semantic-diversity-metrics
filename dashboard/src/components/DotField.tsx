import { useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { inside, markPath, useWidth, type Shape } from "./chart";
import { useTooltip, type Tip } from "./Tooltip";

export interface Dot {
  key: string; x: number; y: number; r: number; shape: Shape;
  /** Visual state. Shape or label always repeats what the tone says. */
  tone: "ink" | "gray" | "pale" | "accent" | "ghost";
  /** Spoken and hover description. */
  tip: Tip;
  /** Small text drawn on the mark, such as ×2. */
  badge?: string;
  /** Milliseconds before a newly drawn mark lights up. Display only. */
  delay?: number;
}
export interface FieldLayout { height: number; dots: Dot[]; decoration?: ReactNode }

/**
 * A field of marks with one tab stop. Arrow keys move between marks, Enter selects, and hover or tap
 * finds the nearest mark, so 600 marks never fill the tab order.
 */
export function DotField({ label, layout, selected, onSelect, reach = 16, live = false }: {
  label: string; layout: (width: number) => FieldLayout; selected?: string | null;
  onSelect?: (key: string) => void; reach?: number;
  /** Hovering or moving with the keys selects at once. The page then shows the details, so no tooltip or ring is drawn. */
  live?: boolean;
}) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const { height, dots, decoration } = useMemo(() => (width > 0 ? layout(width) : { height: 0, dots: [], decoration: null }), [layout, width]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [focused, setFocused] = useState(false);
  const tooltip = useTooltip();
  const svg = useRef<SVGSVGElement>(null);
  const id = useId();
  const active = dots.find((dot) => dot.key === (cursor ?? selected)) ?? dots[0];

  const nearest = (event: PointerEvent | React.MouseEvent) => {
    const frame = svg.current?.getBoundingClientRect();
    if (!frame) return undefined;
    const x = event.clientX - frame.left, y = event.clientY - frame.top;
    let best: Dot | undefined, distance = reach * reach;
    for (const dot of dots) {
      const d = (dot.x - x) ** 2 + (dot.y - y) ** 2;
      if (d < distance) { best = dot; distance = d; }
    }
    return best;
  };
  const showAt = (dot: Dot) => {
    const frame = svg.current?.getBoundingClientRect();
    if (frame) tooltip.show(dot.tip, frame.left + dot.x, frame.top + dot.y);
  };
  const move = (event: KeyboardEvent) => {
    if (!active) return;
    const index = dots.indexOf(active);
    let next: Dot | undefined;
    if (event.key === "ArrowRight") next = dots[index + 1];
    else if (event.key === "ArrowLeft") next = dots[index - 1];
    else if (event.key === "Home") next = dots[0];
    else if (event.key === "End") next = dots.at(-1);
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      const sign = event.key === "ArrowDown" ? 1 : -1;
      let cost = Infinity;
      for (const dot of dots) {
        const dy = (dot.y - active.y) * sign;
        if (dy > 2 && dy + Math.abs(dot.x - active.x) * 3 < cost) { cost = dy + Math.abs(dot.x - active.x) * 3; next = dot; }
      }
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      onSelect?.(active.key);
      return;
    } else return;
    event.preventDefault();
    if (!next) return;
    setCursor(next.key);
    if (live) onSelect?.(next.key); else showAt(next);
  };

  return (
    <div ref={ref} className="field" style={{ minHeight: height || undefined }}>
      <div role="listbox" aria-label={label} aria-activedescendant={active ? `${id}-active` : undefined} tabIndex={0}
        onKeyDown={move} onFocus={() => setFocused(true)}
        onBlur={() => { setFocused(false); setCursor(null); tooltip.hide(); }}>
        {active && (
          <div role="option" id={`${id}-active`} className="visually-hidden" aria-selected={active.key === selected}>
            {[active.tip.title, ...(active.tip.rows ?? []).map((row) => `${row.label} ${row.value}`)].join(", ")}
          </div>
        )}
        <svg ref={svg} width={width} height={height} aria-hidden="true"
          onPointerMove={(event) => { const dot = nearest(event); if (live) { if (dot && dot.key !== selected && event.pointerType === "mouse") onSelect?.(dot.key); } else if (dot) tooltip.show(dot.tip, event.clientX, event.clientY); else tooltip.hide(); }}
          onPointerLeave={() => tooltip.hide()}
          onClick={(event) => { const dot = nearest(event); if (dot) { setCursor(dot.key); onSelect?.(dot.key); if (!live) showAt(dot); } }}>
          {decoration}
          {dots.map((dot) => (
            <path key={dot.key} d={markPath(dot.shape, dot.x, dot.y, dot.r)}
              className={`dot tone-${dot.tone} ${["ring", "cross", "dash"].includes(dot.shape) ? "open" : "solid"} ${dot.delay === undefined ? "" : "appear"}`}
              style={dot.delay ? { animationDelay: `${dot.delay}ms` } : undefined} />
          ))}
          {dots.filter((dot) => dot.badge).map((dot) => <text key={dot.key} className="badge" x={inside(dot.x, width, dot.badge ?? "")} y={dot.y - dot.r - 4} textAnchor="middle">{dot.badge}</text>)}
          {!live && dots.filter((dot) => dot.key === selected).map((dot) => <circle key="selected" className="selected" cx={dot.x} cy={dot.y} r={dot.r + 4} />)}
          {focused && active && <circle className="cursor" cx={active.x} cy={active.y} r={active.r + 5} />}
        </svg>
      </div>
    </div>
  );
}
