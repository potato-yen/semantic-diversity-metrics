import { useId, type ReactNode } from "react";
import type { Loaded } from "../data/load";
import { useT } from "../i18n/locale";

export function Segmented<V extends string | number>({ label, value, options, onChange }: {
  label: string; value: V; options: { value: V; label: ReactNode; disabled?: boolean }[]; onChange: (value: V) => void;
}) {
  const name = useId();
  return (
    <fieldset className="segmented">
      <legend>{label}</legend>
      <div>
        {options.map((option) => (
          <label key={String(option.value)}>
            <input type="radio" name={name} checked={option.value === value} disabled={option.disabled} onChange={() => onChange(option.value)} />
            <span>{option.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function Select<V extends string | number>({ label, value, options, onChange }: {
  label: string; value: V; options: { value: V; label: string }[]; onChange: (value: V) => void;
}) {
  return (
    <label className="select">
      <span>{label}</span>
      <select value={String(value)} onChange={(event) => {
        const next = options.find((option) => String(option.value) === event.target.value);
        if (next) onChange(next.value);
      }}>
        {options.map((option) => <option key={String(option.value)} value={String(option.value)}>{option.label}</option>)}
      </select>
    </label>
  );
}

export function Slider({ label, value, min, max, step, format, onChange }: {
  label: ReactNode; value: number; min: number; max: number; step: number; format: (value: number) => string; onChange: (value: number) => void;
}) {
  const id = useId();
  return (
    <div className="slider">
      <label htmlFor={id}>{label}</label><output htmlFor={id}>{format(value)}</output>
      <input id={id} type="range" min={min} max={max} step={step} value={value} aria-valuetext={format(value)}
        onChange={(event) => onChange(Number(event.target.value))} />
    </div>
  );
}

/** Show children only when every file is ready. A failure is shown as a failure, never as sample data. */
export function Load<T extends unknown[]>({ files, children, height = 240 }: {
  files: readonly [...{ [K in keyof T]: Loaded<T[K]> }]; children: (...data: T) => ReactNode; height?: number;
}) {
  const t = useT();
  const list = files as readonly Loaded<unknown>[];
  const failed = list.find((file) => file.status === "error");
  if (failed?.status === "error") {
    return (
      <div className="load-error" role="alert">
        <p>{t("The published data could not be loaded, so nothing is shown here.", "無法載入已發布的資料，因此這裡不顯示任何內容。")}</p>
        <p className="mono">{failed.error}</p>
        <button type="button" onClick={failed.retry}>{t("Try again", "重試")}</button>
      </div>
    );
  }
  if (list.some((file) => file.status !== "ready")) {
    return <div className="loading" style={{ minHeight: height }} role="status">{t("Loading data…", "載入資料中…")}</div>;
  }
  return children(...(list.map((file) => (file.status === "ready" ? file.data : null)) as T));
}
