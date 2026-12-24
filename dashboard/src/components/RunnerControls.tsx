import type { Runner } from "../runner/useRunner";
import { useT } from "../i18n/locale";

/** Buttons, progress and history for the shared sampler. */
export function RunnerControls({ runner, unit, describe }: { runner: Runner; unit: [string, string]; describe: (id: string) => string }) {
  const t = useT();
  const { ids, revealed, selected } = runner.state;
  const left = ids.length - revealed.length;
  const position = selected ? revealed.indexOf(selected) : -1;
  return (
    <div className="runner">
      <div className="buttons">
        <button type="button" className="primary" disabled={!left} onClick={() => runner.draw(1)}>{t("Draw one", "抽一筆")}</button>
        <button type="button" disabled={!left} onClick={() => runner.draw(10)}>{t("Draw ten", "抽十筆")}</button>
        <button type="button" disabled={!left} onClick={runner.revealAll}>{t("Reveal all", "全部揭曉")}</button>
        <button type="button" disabled={!revealed.length} onClick={runner.reset}>{t("Reset", "重設")}</button>
      </div>
      <p className="progress" role="status">
        {ids.length === 0
          ? t("No comparison exists for this selection.", "這個條件沒有可比較的紀錄。")
          : <><b>{revealed.length}</b> / {ids.length} {t(`${unit[0]} revealed`, `${unit[1]}已揭曉`)}</>}
      </p>
      <div className="history">
        <button type="button" disabled={position <= 0} onClick={() => runner.select(revealed[position - 1] as string)} aria-label={t("Previous record", "上一筆")}>←</button>
        <label>
          <span className="visually-hidden">{t("Revealed record", "已揭曉的紀錄")}</span>
          <select value={selected ?? ""} disabled={!revealed.length} onChange={(event) => runner.select(event.target.value)}>
            {!revealed.length && <option value="">{t("No record yet", "尚無紀錄")}</option>}
            {revealed.map((id, i) => <option key={id} value={id}>{`${i + 1}. ${describe(id)}`}</option>)}
          </select>
        </label>
        <button type="button" disabled={position < 0 || position >= revealed.length - 1} onClick={() => runner.select(revealed[position + 1] as string)} aria-label={t("Next record", "下一筆")}>→</button>
      </div>
    </div>
  );
}

export function DrawNote() {
  const t = useT();
  return <p className="note">{t(
    "Draw picks from formal results that are already published. Nothing is sampled from the corpus, embedded or simulated in your browser.",
    "「抽」是從已發布的正式結果中取出一筆，瀏覽器不會重新抽樣語料、編碼或模擬。")}</p>;
}
