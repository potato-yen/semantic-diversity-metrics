import type { ReactNode } from "react";
import { useData } from "../data/load";
import { usePreferences, useT } from "../i18n/locale";
import { REPOSITORY } from "../app/nav";
import { TableScroll } from "./TableScroll";

/** Page header. The jump links let a reader skip the device and go straight to full results. */
export function PageHead({ title, kicker, children, jumps = [], apparatus }: {
  title: string; /** Spoken heading of the device that follows, for pages that open with one. */ apparatus?: string; kicker?: string; children: ReactNode; jumps?: { id: string; label: string }[];
}) {
  const t = useT();
  return (
    <header className="page-head">
      {kicker && <p className="kicker">{kicker}</p>}
      <h1>{title}</h1>
      <div className="lede">{children}</div>
      {jumps.length > 0 && (
        <nav className="jumps" aria-label={t("On this page", "本頁內容")}>
          {jumps.map((jump) => <JumpLink key={jump.id} {...jump} />)}
        </nav>
      )}
      {apparatus && <h2 className="visually-hidden">{apparatus}</h2>}
    </header>
  );
}
/** The hash belongs to the router, so in-page links scroll and move focus themselves. */
export function JumpLink({ id, label }: { id: string; label: string }) {
  return (
    <button type="button" className="link" onClick={() => {
      const target = document.getElementById(id);
      target?.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      target?.focus({ preventScroll: true });
    }}>{label}</button>
  );
}

export function Section({ id, title, intro, children }: { id: string; title: string; intro?: ReactNode; children: ReactNode }) {
  return (
    <section className="section" id={id} tabIndex={-1} aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>{title}</h2>
      {intro && <div className="intro">{intro}</div>}
      {children}
    </section>
  );
}

export function Figure({ title, children, note }: { title: ReactNode; children: ReactNode; note?: ReactNode }) {
  return <figure className="figure"><figcaption>{title}</figcaption>{children}{note && <div className="note">{note}</div>}</figure>;
}
/**
 * One idea per block: a title, the figure on the left, and its controls, numbers and notes on the
 * right. The column edges are the same in every block. Only wide tables go below, at full width.
 */
export function Block({ title, figure, children, below, testId }: { title?: string; figure: ReactNode; children: ReactNode; below?: ReactNode; testId?: string }) {
  return (
    <div className="block" data-testid={testId}>
      {title && <h3>{title}</h3>}
      <div className="block-row"><div className="block-figure">{figure}</div><div className="block-side">{children}</div></div>
      {below}
    </div>
  );
}
/** Label and value rows for the side column. */
export function Values({ rows }: { rows: { label: ReactNode; value: ReactNode; detail?: ReactNode; big?: boolean; testId?: string }[] }) {
  return (
    <dl className="values">
      {rows.map((row, i) => (
        <div key={i}><dt>{row.label}</dt><dd className={row.big ? "big" : undefined} data-testid={row.testId}>{row.value}</dd>{row.detail && <dd className="detail">{row.detail}</dd>}</div>
      ))}
    </dl>
  );
}
export const Note = ({ children }: { children: ReactNode }) => <p className="note">{children}</p>;

export interface Column<Row> { head: string; cell: (row: Row) => ReactNode; numeric?: boolean }
/** Every figure with numbers has one of these. Wide tables scroll inside a labelled region. */
export function DataTable<Row>({ caption, columns, rows, limit = 400 }: { caption: string; columns: Column<Row>[]; rows: readonly Row[]; limit?: number }) {
  const t = useT();
  return (
    <TableScroll label={caption}>
      <table>
        <caption>{caption}</caption>
        <thead><tr>{columns.map((column) => <th key={column.head} scope="col" className={column.numeric ? "numeric" : undefined}>{column.head}</th>)}</tr></thead>
        <tbody>
          {rows.slice(0, limit).map((row, i) => (
            <tr key={i}>{columns.map((column, c) => (c === 0
              ? <th key={column.head} scope="row" className={column.numeric ? "numeric" : undefined}>{column.cell(row)}</th>
              : <td key={column.head} className={column.numeric ? "numeric" : undefined}>{column.cell(row)}</td>))}</tr>
          ))}
        </tbody>
      </table>
      {rows.length > limit && <p className="note">{t(`First ${limit} of ${rows.length} rows. The JSON and source CSV hold all of them.`, `顯示 ${rows.length} 列中的前 ${limit} 列，完整內容見 JSON 與原始 CSV。`)}</p>}
    </TableScroll>
  );
}
export function Details({ summary, children }: { summary: string; children: ReactNode }) {
  return <details><summary>{summary}</summary><div>{children}</div></details>;
}

/** Link to a repository file at the commit the data came from. */
export function Source({ path, children }: { path: string; children: ReactNode }) {
  const manifest = useData("manifest.json");
  const revision = manifest.status === "ready" ? manifest.data.sourceRevision : "main";
  return <a href={`${REPOSITORY}/blob/${revision}/${path}`} target="_blank" rel="noreferrer">{children}</a>;
}
/** Source line under a section. Links say what they open; the path is only in the address. */
export function Sources({ items }: { items: [path: string, label: string][] }) {
  const t = useT();
  return <p className="note sources"><span>{t("Sources", "來源")}</span>{items.map(([path, label]) => <Source key={path} path={path}>{label}</Source>)}</p>;
}
export function Commit({ hash }: { hash: string }) {
  return <a href={`${REPOSITORY}/commit/${hash}`} target="_blank" rel="noreferrer"><code>{hash.slice(0, 7)}</code></a>;
}

/** Scoring and independent checking are separate facts and are always stated separately. */
export function CheckStatus({ experiment }: { experiment: string }) {
  const { t } = usePreferences();
  const manifest = useData("manifest.json");
  if (manifest.status !== "ready") return null;
  const status = manifest.data.status[experiment];
  const run = manifest.data.runs[experiment];
  if (!status || !run) throw new Error(`No status for ${experiment}`);
  const pending = status.independentCheck === "pending";
  return (
    <p className="check" data-state={status.independentCheck}>
      <span aria-hidden="true">{pending ? "◐" : "●"}</span>{" "}
      {pending
        ? t("Formal scoring complete; independent check in progress.", "正式計分已完成；獨立核對進行中。")
        : t("Formal scoring complete and independently checked.", "正式計分已完成，並已獨立核對。")}{" "}
      {t("Data ", "資料 ")}<Commit hash={manifest.data.sourceRevision} />
      {" · "}<Source path={status.record}>{t("check record", "核對紀錄")}</Source>
    </p>
  );
}
