# 核對紀錄

本目錄保存各步驟的獨立核對紀錄、腳本與原始輸出。核對由不同的 AI Agent 在同一台機器完成，不等同外部複現。紀錄與 `*-raw.*` 檔是當時的執行證據，不改寫。

## 驗證的四個層級

| 層級 | 檢查什麼 | 需要什麼 | 在哪裡執行 |
|---|---|---|---|
| 雜湊驗證 | 已發布的檔案與 `SHA256SUMS` 相符 | 只要 repo | CI |
| 表格重建 | 從已提交的次數、分數、預測與清單重建統計表，重播抽樣與替換陣列的雜湊 | repo，部分需要公開的 CLINC150 原始檔 | CI |
| 向量層級重算 | 從向量快取重算距離、參數與模擬次數 | 本機的 CLINC150 與 WOS 向量快取，未公開 | 本目錄的獨立腳本，只在本機 |
| 模型編碼重現 | 從模型權重重新編碼，核對向量雜湊 | GPU 與模型權重 | 見[編碼流程](../full.md)，沒有在另一個環境重做 |

各模組的 `verify` 都屬於表格重建，不讀向量，也不重跑蒙地卡羅模擬。通過只表示已發布的表格與已提交的次數、預測一致，不表示次數本身已從向量重算。

## CI 涵蓋範圍

[`research.yml`](../../../.github/workflows/research.yml) 在每次 push 與 pull request 執行：

| 指令 | 對象 |
|---|---|
| `python -m unittest discover -s tests` | 全部單元測試，含合成資料的負向測試 |
| `core`、`e9`、`wos`、`explore E1/E4/E5`、`simulation` 的 `--verify` | 核心實驗與 Step 0 |
| `p2`、`step1`、`step2`、`step2_predict`、`step2_score`、`step3`、`step3_scale`、`q2` 的 `verify` | 後續研究各步驟，平行執行 |

全新環境要先執行 `python -c "from diversity.data import fetch; fetch()"`，下載公開的 CLINC150 檔案並核對雜湊。`step3_scale verify` 需要它。

## 要在研究快照執行的歷史腳本

下列獨立腳本在核對當時會檢查 Git 歷史或目錄內容，後來新增的程式與合併會讓它們在最新分支上失敗。這是腳本的設計條件，不代表結果改變。要重跑時，先切到對應的快照，再依各紀錄的指令執行。不要為了在新版通過而修改腳本的條件。

部分腳本也依賴當時的 Python 模組名稱。`diversity.followup.course` 已改名為 `core`，匯入舊名稱的腳本同樣要在對應的快照執行。

| 腳本 | 快照 | 在新版失敗的原因 |
|---|---|---|
| `step2_independent.py` | 0ddcacd | 只接受當時 `outputs/followup/step2/` 的兩個子目錄 |
| `step2_scoring_independent.py compare` | 5a8ec69 | 要求 d71c9d7 之後 `diversity/` 與 `tests/` 沒有改動，且結果目錄只有一個提交。之後新增了 `step2_figures.py`，合併也會算成結果目錄的提交 |
| `step3_independent.py compare` | b6af075 | 依程式歷史與合併的祖先關係判定 |
| `q2_pipeline_audit.py` | c285894 | 匯入 `diversity.followup.course`，改名後無法匯入 |
| `q2_predictions_independent.py` | c285894 | 匯入 `diversity.followup.course`，改名後無法匯入 |

快照與原因依 2026-12-26 審計時的本機重播整理。本次維護沒有重跑，三個 commit 都在 `main` 的歷史中。

```bash
git worktree add --detach ../snapshot-5a8ec69 5a8ec69
```

q2 兩支腳本的快照 c285894 是改名前最後一個 commit。2026-12-31 只確認兩支腳本在該快照的匯入正常，沒有重跑審計。兩支腳本以 `--repo` 指定要匯入與核對的 checkout，`--data-root` 指定向量快取所在的 `data/`，其餘指令見 [q2.md](q2.md#重新核對)：

```bash
MAIN=$PWD
git worktree add --detach ../snapshot-c285894 c285894
cd ../snapshot-c285894
source "$MAIN/.venv/bin/activate"
V=docs/followup/verification
AUDIT=$(mktemp -d)
python -B $V/q2_pipeline_audit.py --output "$AUDIT/pipeline.json"
python -B $V/q2_predictions_independent.py --data-root "$MAIN/data" --output "$AUDIT/predictions.json"
```

q=2 的 `q2_predictions_independent.py` 與 `q2_scoring_blind.py` 沿用研究程式的向量載入函式，見 [q2.md](q2.md#未涵蓋)。它們與主程式共用同一套語料篩選與 TF-IDF 擬合，不能排除兩者共同的上游錯誤。
