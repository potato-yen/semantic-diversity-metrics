import type { ReactNode } from "react";
import { stacks } from "../math/circle";

const RADIUS = 118, CENTER = 150;
export const place = (angle: number, radius = RADIUS) => {
  const radians = (angle * Math.PI) / 180;
  return { x: CENTER + radius * Math.cos(radians), y: CENTER - radius * Math.sin(radians) };
};

/** Unit vectors on a circle. Copies share one mark with a count. */
export function Circle({ angles, label, children, moving = null }: {
  angles: readonly number[]; label: string; children?: ReactNode;
  /** Index of a vector in motion. It is drawn last and without its number, which would run over the others. */
  moving?: number | null;
}) {
  const groups = stacks(angles);
  const inMotion = (members: number[]) => moving !== null && members.length === 1 && members[0] === moving;
  if (moving !== null) groups.sort((a, b) => Number(inMotion(a.members)) - Number(inMotion(b.members)));
  return (
    <svg viewBox="0 0 300 300" className="circle" role="img" aria-label={label}>
      <circle className="ring" cx={CENTER} cy={CENTER} r={RADIUS} />
      {groups.map(({ angle }) => { const p = place(angle); return <line key={angle} className="ray" x1={CENTER} y1={CENTER} x2={p.x} y2={p.y} />; })}
      {children}
      {groups.map(({ angle, members }) => {
        const p = place(angle), text = place(angle, RADIUS + 19);
        return (
          <g key={members[0]}>
            <circle className="point" cx={p.x} cy={p.y} r={members.length > 1 ? 9 : 7} />
            {!inMotion(members) && <text x={text.x} y={text.y} dy="0.35em" textAnchor="middle">{members.length > 1 ? `×${members.length}` : (members[0] as number) + 1}</text>}
          </g>
        );
      })}
    </svg>
  );
}
