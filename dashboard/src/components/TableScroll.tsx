import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { useT } from "../i18n/locale";

/** Wide tables keep readable columns and scroll by themselves. A hint appears only when there is more to see. */
export function TableScroll({ label, children }: { label: string; children: ReactNode }) {
  const t = useT();
  const ref = useRef<HTMLDivElement>(null);
  const [wide, setWide] = useState(false);
  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    const measure = () => setWide(node.scrollWidth > node.clientWidth + 1);
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    for (const child of node.children) observer.observe(child);
    return () => observer.disconnect();
  }, []);
  return (
    <div className="table-block">
      {wide && <p className="scroll-hint">{t("Scroll the table sideways to see every column", "左右捲動表格可看到所有欄位")} <span aria-hidden="true">↔</span></p>}
      <div ref={ref} className="table-scroll" role="region" aria-label={label} tabIndex={0}>{children}</div>
    </div>
  );
}
