# 凍結 780 份子集重算與 E9

依[研究規格](protocol.md)的「凍結 780 份子集重算與 E9」，用全量 FP32 向量重算凍結整合版的分數，並比較兩個編碼流程。兩項都不抽樣，不使用新的亂數種子。

| 項目 | 指令模組 | 結果資料夾 |
| --- | --- | --- |
| 780 份子集重算 | `diversity.followup.course` | `outputs/followup/course/` |
| E9 截取 Qwen 前綴維度 | `diversity.followup.e9` | `outputs/followup/E9/` |

## 新舊結果

同一批 CLINC150 子集上，課程版的主要觀察維持。11,700 個分數中，8,032 個新舊差值超過既有容差，不能把兩份分數逐值互換。以下比較以趨勢、效果量及配對方向為準。

- A 的 30 組趨勢仍全為正完全等級相關。B 的平均成對距離和 Vendi 仍為正完全等級相關，最近鄰的趨勢仍依表示與規模而異。A、B、C 合計 [90 個 Spearman 係數](../../outputs/followup/course/spearman_comparison.csv)均未改變。A、B 的 [210 個相鄰 Cliff’s delta](../../outputs/followup/course/cliffs_delta_comparison.csv) 有 9 個變動，最大絕對差 0.00223 以內，沒有變號。
- C 的 [2,700 個方向](../../outputs/followup/course/direction_comparison.csv)逐對一致。平均成對距離上升 325/900，Vendi q=1 上升 4/900，平均最近鄰距離 900/900 下降，無持平。這裡每個來源至多額外複製一次。

### E9 課程延伸探索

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
uv run --frozen python -m diversity.followup.course --verify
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
uv run --frozen python -m diversity.followup.course --tfidf-only
```

此指令重建語料與 TF-IDF，重算 2,340 個分數和五張統計表，再與凍結版及已提交的重算結果比對，不寫入 `outputs/`。缺少 CLINC150 原始檔時會下載到 `data/raw/`。

## 重新計算

需要下列輸入。向量不在 Git 中。

- `data/followup/clinc150-fp32/` 的 `minilm`、`bge`、`qwen06b`、`qwen4b`，各含 `row_ids.json`、`vectors.npy`、`run.json`。
- 已提交的 `outputs/followup/full/run.json`，`runs` 之下以上述四個名稱保存各模型原始的 `run.json`。
- E9 另需凍結快取 `data/extension-vectors/qwen06b-mps`、`data/extension-vectors/qwen4b-cuda`，以及 `data/vectors/eligible.jsonl`。

程式須先提交，已追蹤的檔案不得有未提交的變更。結果資料夾已存在時會停止，不覆寫。E9 須在重算完成後執行。

```sh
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

`outputs/followup/course/`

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
