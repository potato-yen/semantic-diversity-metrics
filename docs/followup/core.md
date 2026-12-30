# CLINC150 控制實驗 · FP32 重算

主要結果採用[統一編碼流程](full.md)產生的四種神經向量與從清洗語料重建的 TF-IDF。每種樣本規模各有 13 個條件，每個條件 30 份子集，五種表示與三個指標合計 11,700 筆分數。標籤用於控制抽樣和核對結果，計分只用向量。

## 如何讀 A、B、C

**A · 意圖豐富度。** 固定 10 個領域，依序涵蓋 10、30、50、100、150 個意圖。30 組「表示 × 指標 × 規模」的條件平均與意圖數之間，Spearman ρ 都是 1。這描述平均值的排序，單次抽樣的分數仍可能重疊。固定總句數時，每個意圖的句數也隨之減少。

**B · 領域廣度。** 固定 10 個意圖，比較 1、2、5、10 個領域。平均成對距離及 Vendi q=1 的 ρ 都是 1。平均最近鄰距離的方向會改變，例如 MiniLM 在 300 句時為 −0.80，在 600 句時為 +0.40。兩種規模使用不同樣本，無法把差異單獨歸因於句數。

**C · 完全重複。** 每種規模有 30 個乾淨基底，每個基底含 10 個領域、各一個意圖。從同一基底獨立產生 10%、30%、50% 三個版本。每個來源最多額外複製一次。每個指標有 2 × 30 × 3 × 5 = 900 組配對。同一基底衍生的比較彼此相關。

| 指標 | 下降 | 持平 | 上升 |
|---|---:|---:|---:|
| 平均成對餘弦距離 | 575 | 0 | 325 |
| 平均最近鄰距離 | 900 | 0 | 0 |
| Vendi Score（q=1） | 896 | 0 | 4 |

同一句出現兩次時，這兩筆都能找到距離為零的最近鄰。平均成對距離還計入它們與其他句子的距離，因此可能上升。這些觀察不能直接推廣到大量複本集中在少數句子的情形。

[條件平均與樣本標準差](../../outputs/followup/core/summary.csv) · [Spearman](../../outputs/followup/core/spearman.csv) · [相鄰條件 Cliff’s delta](../../outputs/followup/core/cliffs_delta.csv) · [C 配對摘要](../../outputs/followup/core/paired_summary.csv)

> **補充（2026-12-26，審計後加入）。** 以上為原文，數字沒有更動。
>
> - **Spearman ρ 只描述排序。** 它以每個水準 30 次的平均計算，A 有 5 個水準，B、C 各 4 個。只有 4 個水準時，即使 ρ=1，雙尾精確 p 值最小也只有 2/24 ≈ 0.083，因此 ρ 不作為顯著性檢定。變化幅度要看相鄰水準的 Cliff’s delta：210 個相鄰比較中有 41 個 |δ| < 0.147，其中 18 個落在 ρ=1 的組別（A 6 個、B 12 個）。
> - **Cliff’s delta 不是 900 個獨立觀測。** 它是兩個水準各 30 份子集、全部 30 × 30 對的符號平均。C 的 900 組配對也共用 60 個乾淨基底，五種表示共用同一批替換。
> - **C 的最近鄰結果是觀察。** 平均最近鄰距離在這 900 組均勻替換配對中都下降，這是本實驗的結果，不是任意資料或替換方式下的性質。可以構造出單次替換後最近鄰距離上升的例子，例如被移除的句子原本是其他句子的最近鄰。集中複製不低於均勻複製，則是保留句子固定、來源巢狀時才成立的代數性質，見 [Step 2](step2.md#p2--集中複製時平均最近鄰距離不會較低)。

## 與舊版的關係

為統一原先混用的裝置與精度，四模型改用同一型號 L4 與 FP32。相較 [v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16)，8,032 個原始分數差異超過容差，但 90 個 Spearman 係數和 2,700 組配對方向一致。210 個相鄰 Cliff’s delta 有 9 個變動，最大絕對差約 0.00222，沒有變號。

## E9 核心實驗延伸探索

這是看過結果後的探索，使用兩套向量，與 A、B、C 的完整維度結果分開報告。

表中為平均成對距離上升的組數，每格分母 180。只有發生差異的格子用「凍結版 → FP32」表示。凍結版各格換算至小數一位百分率，均符合歷史探索表。

| 模型 | 128 | 256 | 512 | 1,024 | 2,048 | 2,560 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 83 | 84 | 84 | 82 | — | — |
| Qwen3-4B | 95 | 89 | 88 | 84 → 86 | 85 | 90 |

[兩流程共 1,800 個方向比較](../../outputs/followup/E9/flow_comparison.csv)有 1,798 個一致。4B 截至 1,024 維時，反轉率由 46.7% 變為 47.8%。兩個改變均在 n=300，以下列出[乾淨減污染分數](../../outputs/followup/E9/paired_differences.csv)，負值代表污染後上升。

| 子集 | 凍結版 | FP32 |
|---|---:|---:|
| C-10-6 | +8.868 × 10⁻⁷ | −6.443 × 10⁻⁶ |
| C-50-7 | +2.819 × 10⁻⁶ | −1.314 × 10⁻⁵ |

兩個流程都沒有呈現維度越高、反轉率就單調上升的模式。這項診斷無法排除維度影響，也無法分離裝置、精度與批次的個別作用。

## 不需向量的驗證

在專案根目錄執行，只需 CPU 與已提交的檔案。

```sh
uv run --frozen python -m diversity.followup.core --verify
uv run --frozen python -m diversity.followup.e9 --verify
```

成功時最後一行如下，狀態碼為 0。任何不符都會報錯並以非 0 狀態碼結束。

```text
Verified 11700 scores and 12 tables from 780 subsets
Verified 4800 scores and 4 tables, 1680 full-dimension rows match both flows
```

兩個指令從 `scores.csv` 重算全部統計表，與已提交的表比對。文字須完全相同，數值容差為絕對 1e−10 加相對 1e−8。它們也核對各資料夾的 `SHA256SUMS`、凍結版雜湊、C 的逐條替換紀錄，以及向量雜湊是否與 `outputs/followup/full/run.json` 一致。過程只寫入系統暫存資料夾。

TF-IDF 不需要 GPU，可從原始資料完整重算。

```sh
uv run --frozen python -m diversity.followup.core --tfidf-only
```

此指令重建語料與 TF-IDF，重算 2,340 個分數和五張統計表，再與凍結版及已提交的重算結果比對，不寫入 `outputs/`。缺少 CLINC150 原始檔時會下載到 `data/raw/`。

## 重新計算

需要下列輸入。向量不在 Git 中。

- `data/followup/clinc150-fp32/` 的 `minilm`、`bge`、`qwen06b`、`qwen4b`，各含 `row_ids.json`、`vectors.npy`、`run.json`。
- 已提交的 `outputs/followup/full/run.json`，`runs` 之下以上述四個名稱保存各模型原始的 `run.json`。
- E9 另需凍結快取 `data/extension-vectors/qwen06b-mps`、`data/extension-vectors/qwen4b-cuda`，以及 `data/vectors/eligible.jsonl`。

請另取乾淨 clone，放置上述快取後切到已有全量紀錄、尚未產生核心實驗分數的版本。該版本的模組仍名為 `course`，只重算 A、B、C 時執行至 `course` 即可。已有結果目錄時程式會停止。

```sh
git checkout --detach f95ff63
uv run --frozen python -m diversity.followup.course
uv run --frozen python -m diversity.followup.e9
```

## 方法

- 表示名稱沿用凍結版，`qwen` 指 Qwen3-0.6B，`qwen4b` 指 Qwen3-4B。
- 三種分數、配對方向、樣本標準差、Spearman 與 Cliff’s delta 均使用原模組。五種表示共用同一有序清單。
- 重算的 TF-IDF 分數必須在容差內與凍結版相同，否則停止。
- 比較表的 `frozen` 是凍結流程，`fp32` 是全量編碼流程，`change` 為後者減前者。
- 差值 `delta` 是乾淨分數減污染分數，`increased` 表示污染後分數上升。
- E9 截取前 128、256、512、1024 維，4B 另取 2048、2560 維，每列重新 L2 正規化。平均成對距離以列向量總和的平方長度計算，與原指標等價。
- 完整維度的分數與方向必須分別符合凍結版與重算結果，否則停止。

兩個流程的裝置、精度與批次等條件不同，差異只能解釋為編碼流程差異，不能歸因於單一因素。E9 是看過結果後的探索，結論限於這兩個模型與這 180 對。

## 檔案

兩個資料夾都有 `scores.csv`（逐組分數）、`run.json`（commit、指令、種子、輸入雜湊、環境、耗時）與 `SHA256SUMS`。

早期實驗及驗證紀錄中的 `course` 指目前的核心實驗（Core Experiments），`run.json` 保留當時的指令與路徑。此次命名調整未改變實驗方法與結果。

`outputs/followup/core/`

| 檔案 | 內容 |
| --- | --- |
| `summary.csv`、`spearman.csv`、`cliffs_delta.csv` | 各條件平均與樣本標準差、趨勢、相鄰條件效果量 |
| `paired_differences.csv`、`paired_summary.csv` | C 的逐對差值與方向、各比例摘要 |
| `summary_comparison.csv`、`paired_summary_comparison.csv` | 兩個流程的條件平均與配對摘要 |
| `spearman_comparison.csv`、`cliffs_delta_comparison.csv` | 兩個流程各規模的趨勢與效果量，含正負號是否相同 |
| `score_changes.csv` | 各規模、表示、指標的分數變化幅度 |
| `direction_comparison.csv`、`direction_summary.csv` | 2,700 個逐對方向比較及其彙整 |

`outputs/followup/E9/`

| 檔案 | 內容 |
| --- | --- |
| `paired_differences.csv` | 兩個流程、各模型與維度的逐對差值與方向 |
| `summary.csv` | 每個流程、模型與維度合併 180 對的反轉數與比例 |
| `summary_by_condition.csv` | 上表再依規模與污染比例分列，每格 30 對 |
| `flow_comparison.csv` | 兩個流程在各維度的反轉率差與逐對方向一致率 |
