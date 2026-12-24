import { useRef, type ReactNode } from "react";
import { normaliseAngle, stacks } from "../math/circle";
import { fixed } from "./format";
import { useT } from "../i18n/locale";

const RADIUS = 118, CENTER = 150;
export const place = (angle: number, radius = RADIUS) => {
  const radians = (angle * Math.PI) / 180;
  return { x: CENTER + radius * Math.cos(radians), y: CENTER - radius * Math.sin(radians) };
};

/** Unit circle with movable vectors. Only the angle can change, so every point stays a unit vector. */
export function Circle({ angles, label, children, selected, onMove, onSelect }: {
  angles: readonly number[]; label: string; children?: ReactNode; selected?: number | null;
  onMove?: (index: number, angle: number) => void; onSelect?: (index: number) => void;
}) {
  const t = useT();
  const svg = useRef<SVGSVGElement>(null);
  const angleAt = (clientX: number, clientY: number) => {
    const frame = svg.current?.getBoundingClientRect();
    if (!frame) return 0;
    const unit = 300 / frame.width;
    const x = (clientX - frame.left) * unit - CENTER, y = CENTER - (clientY - frame.top) * unit;
    return Math.round((Math.atan2(y, x) * 180) / Math.PI);
  };
  return (
    <svg ref={svg} viewBox="0 0 300 300" className="circle" role="group" aria-label={label}>
      <circle className="ring" cx={CENTER} cy={CENTER} r={RADIUS} />
      {stacks(angles).map(({ angle }) => { const p = place(angle); return <line key={angle} className="ray" x1={CENTER} y1={CENTER} x2={p.x} y2={p.y} />; })}
      {children}
      {stacks(angles).map(({ angle, members }) => {
        const p = place(angle), text = place(angle, RADIUS + (members.includes(selected ?? -1) ? 27 : 19));
        const top = members.includes(selected ?? -1) ? (selected as number) : (members.at(-1) as number);
        const name = members.map((i) => i + 1).join("+");
        const dot = (
          <>
            <circle className="halo" cx={p.x} cy={p.y} r={16} />
            <circle className="point" cx={p.x} cy={p.y} r={members.length > 1 ? 9 : 7} />
            <text x={text.x} y={text.y} dy="0.35em" textAnchor="middle">{members.length > 1 ? `×${members.length}` : name}</text>
          </>
        );
        if (!onMove) return <g key={members[0]}>{dot}</g>;
        return (
          <g key={members[0]} className="handle" role="slider" tabIndex={0} aria-current={top === selected}
            aria-label={members.length > 1 ? t(`Points ${name}, ${members.length} copies`, `點 ${name}，共 ${members.length} 份`) : t(`Point ${name}`, `點 ${name}`)}
            aria-valuemin={-180} aria-valuemax={180} aria-valuenow={angle} aria-valuetext={`${fixed(angle, 0)}°`}
            onFocus={() => onSelect?.(top)}
            onPointerDown={(event) => { event.currentTarget.setPointerCapture(event.pointerId); onSelect?.(top); }}
            onPointerMove={(event) => { if (event.currentTarget.hasPointerCapture(event.pointerId)) onMove(top, angleAt(event.clientX, event.clientY)); }}
            onKeyDown={(event) => {
              const step = event.shiftKey ? 15 : 3;
              const turn = { ArrowRight: -step, ArrowDown: -step, ArrowLeft: step, ArrowUp: step }[event.key];
              if (turn === undefined) return;
              event.preventDefault();
              onMove(top, normaliseAngle(angle + turn));
            }}>
            {dot}
          </g>
        );
      })}
    </svg>
  );
}
