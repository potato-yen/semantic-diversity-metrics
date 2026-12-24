import { markPath, useWidth } from "./chart";

/** A counted block of marks. It shows how many, not where: positions carry no meaning. */
export function DotBlock({ count, columns, state, label }: { count: number; columns: number; state: "solid" | "covered"; label: string }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  const cell = Math.min(16, width / columns);
  const path = Array.from({ length: count }, (_, i) => markPath("dot", cell * ((i % columns) + 0.5), cell * (Math.floor(i / columns) + 0.5), cell * (state === "solid" ? 0.3 : 0.24))).join("");
  return (
    <div ref={ref} className="dot-block">
      <svg width={width} height={cell * Math.ceil(count / columns)} role="img" aria-label={label}><path d={path} className={state === "solid" ? "tone-ink fill" : "tone-pale stroke open"} /></svg>
    </div>
  );
}
