import { createContext, use, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";

export interface TipRow { label: string; value: string }
export interface Tip { title: string; rows?: TipRow[] }
interface TipApi { show: (tip: Tip, x: number, y: number) => void; hide: () => void }
const Context = createContext<TipApi>({ show: () => undefined, hide: () => undefined });
export const useTooltip = () => use(Context);

/** One tooltip for the whole site, kept inside the viewport. Everything it says is also reachable without hovering. */
export function TooltipLayer({ children }: { children: ReactNode }) {
  const [current, setCurrent] = useState<{ tip: Tip; x: number; y: number } | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const api = useMemo<TipApi>(() => ({ show: (tip, x, y) => setCurrent({ tip, x, y }), hide: () => setCurrent(null) }), []);
  useEffect(() => {
    const hide = () => setCurrent(null);
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") hide(); };
    window.addEventListener("scroll", hide, { passive: true, capture: true });
    window.addEventListener("hashchange", hide);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("scroll", hide, { capture: true });
      window.removeEventListener("hashchange", hide);
      window.removeEventListener("keydown", key);
    };
  }, []);
  useLayoutEffect(() => {
    const node = box.current;
    if (!node || !current) return;
    const { width, height } = node.getBoundingClientRect();
    const view = document.documentElement.clientWidth;
    const left = Math.max(8, Math.min(current.x + 14, view - width - 8));
    const above = current.y - height - 12;
    node.style.transform = `translate(${left}px, ${above > 8 ? above : current.y + 18}px)`;
  }, [current]);
  return (
    <Context value={api}>
      {children}
      {current && (
        <div className="tooltip" ref={box} aria-hidden="true">
          <strong>{current.tip.title}</strong>
          {current.tip.rows?.map((row) => <div key={row.label}><span>{row.label}</span><b>{row.value}</b></div>)}
        </div>
      )}
    </Context>
  );
}
