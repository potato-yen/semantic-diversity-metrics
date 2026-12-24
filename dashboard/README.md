# Dashboard

研究結果的互動網站。純靜態，沒有後端。所有研究數字都由已提交的 `outputs/` 產生，瀏覽器不會重跑實驗。

## 開始

需要 Node 26（見 `.nvmrc`，最低 22.12）與 Python 3.12 以上。不需要 GPU、向量檔或 WOS 原文。以下都在 `dashboard/` 執行。

```sh
npm ci
npm run dev       # 開發伺服器
npm run build     # 型別檢查並輸出至 dist/
npm run preview   # 開啟 http://localhost:4173/semantic-diversity-metrics/
```

## 檢查

```sh
npm run data:check   # 重新核對全部來源，並與已提交的 JSON 逐位元比對
npm run test:data    # 生成器測試，含 15 種故意弄壞的來源，約 1 分鐘
npm run lint
npm run typecheck
npm test             # 數學、抽樣狀態與資料核對
npx playwright install chromium webkit && npm run test:e2e
```

測試會跑 Chromium 與 Safari 的引擎 WebKit。本機已有 Chrome 時，可用 `PW_CHANNEL=chrome npm run test:e2e -- --project=chromium` 只跑 Chrome，免下載。需要截圖時先執行 `npm run preview`，再執行 `node scripts/screenshots.mjs --full`，圖片存於不進版控的 `screenshots/`。

## 資料

| 路徑 | 內容 |
|---|---|
| `scripts/generate_data.py` | 讀取 `outputs/`，核對後寫入 `public/data/`。只用標準函式庫 |
| `scripts/anchors.py` | 由報告抄錄的檢查點，只用來比對，不是資料來源 |
| `source/clinc150-corpus.json` | 意圖、清洗後句數與每個意圖三句例句 |
| `src/data/contracts.ts` | 每個 JSON 的型別與單位 |

- 目前對應研究版本 `2b050bc`。各來源的 SHA-256 列於 `public/data/manifest.json`。
- 機率一律為 0–1，名稱以 `Pp` 結尾者為百分點。`delta` 一律為污染減乾淨，或集中減均勻。
- 缺列、重複、錯誤配對、單位或正負號不符時，生成器會停止，不會更動已有的 JSON。

**更新研究資料。** 修改 `generate_data.py` 的 `REVISION`，執行 `npm run data:generate`，再提交 JSON。若 `docs/followup/verification/` 的核對紀錄有變，程式會停止。請先讀過新紀錄，再更新 `VERIFICATION` 與 `RECORD_HASHES`。

**目前狀態。** 所有實驗都已完成正式計分與獨立核對。核對由另一個 AI Agent 在同一台機器完成，不等於外部複現。

**例句。** 取自 [CLINC150](https://github.com/clinc/oos-eval)，授權為 CC BY 3.0，未經修改。只有重建例句檔時才需要原始資料：`python3 scripts/extract_corpus.py --raw <含 data_full.json 的資料夾>`。網站不含 WOS 摘要原文。

## 互動規則

- 「抽」是從已發布的結果中無放回取出。每種條件各有自己的歷程，分母不會混用。
- 切換文字表示、指標或去均值時，保留已抽出的配對並換用新的分數，因為它們共用同一批子集。
- 藍色只表示違反判準的上升。形狀與文字會重複同樣的資訊。

## 部署

`.github/workflows/dashboard-pages.yml` 只在推送到 `main` 時執行。首次部署前，須在 GitHub 的 Settings → Pages 將 Source 設為 GitHub Actions。
