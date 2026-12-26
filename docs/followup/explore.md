# E1、E4、E5 探索重現

依[研究規格](protocol.md)的步驟 0，用 v1-fp16 的五種凍結向量重現看過結果後的探索。三項都不重新編碼，也不讀取後續的全量 FP32 向量。

| 項目 | 內容 | 結果資料夾 |
| --- | --- | --- |
| E1 | 五分數 × 五表示，原始與去均值的方向及反轉率 | `outputs/followup/E1/` |
| E4 | 平均成對距離與 Vendi q=∞ 的一致程度 | `outputs/followup/E4/` |
| E5 | 複本集中程度，以及最大化距離和的挑選 | `outputs/followup/E5/` |

## 不需向量的驗證

在專案根目錄執行，只需 CPU 與已提交的檔案。

```sh
for e in E1 E4 E5; do uv run --frozen python -m diversity.followup.explore $e --verify; done
```

各指令從已提交的分數與位置重算全部表格，與已提交的表比對，成功時最後一行如下。任何不符都會報錯，並以非 0 狀態碼結束。

```text
Verified 2400 score rows and 4 tables in outputs/followup/E1
Verified 7800 score rows and 3 tables in outputs/followup/E4
Verified 1200 score rows and 6 tables in outputs/followup/E5
```

文字須完全相同，數值容差為絕對 1e−10 加相對 1e−8。指令也核對 `SHA256SUMS`、凍結版雜湊、已記錄的向量雜湊，並將原始分數與凍結版 `scores.csv` 的三種分數比對。E5 另從凍結清單與亂數流重建集中實驗的全部複製位置。挑選實驗只檢查已存位置的結構，並重算多餘複本數。

TF-IDF 可從原始資料重算，不需要任何向量檔。

```sh
for e in E1 E4 E5; do uv run --frozen python -m diversity.followup.explore $e --tfidf-only; done
```

此模式重建語料與 TF-IDF，重算分數、去均值與表格中的 TF-IDF 列，再與已提交結果比對，不寫入 `outputs/`。E5 也重抽 60 個候選池，逐一核對挑選位置。合併五種表示的列無法只靠 TF-IDF 重算，由 `--verify` 負責。缺少 CLINC150 原始檔時會下載到 `data/raw/`。

## 重新計算

需要 `data/vectors/`、`data/extension-vectors/` 的凍結快取，以及 `data/raw/` 的原始檔。程式須先提交，已追蹤的檔案不得有未提交的變更。結果資料夾已存在時會停止，不覆寫。三項互不依賴。

```sh
for e in E1 E4 E5; do uv run --frozen python -m diversity.followup.explore $e; done
```

## 方法

分數、容差與方向判定沿用原模組。表示名稱沿用凍結版，`qwen` 指 Qwen3-0.6B，`qwen4b` 指 Qwen3-4B。`vendi` 是 q=1，`q2` 是 q=2，`qinf` 是 q=∞。

去均值（`centered`）先減去該表示全部 22,491 句單位向量的平均，再逐列 L2 正規化。減去平均後長度不超過 1e−10 的列視為零向量並報錯。

**E1** 沿用 240 份 C 清單。每種表示與分數各 180 對。

**E4** 計算全部 780 份清單，方向只用 C 的 180 對。
- 兩分數同為上升或同為未上升算一致，持平歸未上升。
- 一致率區間按規模分層，以乾淨基底為單位重抽 10,000 次，種子 180000，各列共用同一組抽樣。原始亂數流未留存，屬於統計重算。
- Spearman 比較兩分數的相對變化（污染／乾淨 − 1）。`all` 列合併五種表示，不計 Spearman。
- 比值為 `‖x̄‖²／λ_max`，中位數取每種表示的全部 780 份清單。

**E5** 含兩個部分，皆用歷史種子。
- 集中程度：60 個乾淨基底各替換 30%，種子 `[8, t]`。每類取排列的前 m 個位置替換，再由其後 m、3、1 個來源循環複製，稱為 `even`、`three`、`one`。三者的總數、獨特句集合與各類替換數相同。只計原始向量，不計去均值。
- 挑選：60 次，種子 `[9, t]`。每次從 10 個意圖各抽 48 句並複製前 12 句，共 600 句，從隨機起點逐次加入距離和最大的句子，取 60 句。同分取第一位置。複本共用同一份距離，因此恰好同分。對照去均值與隨機挑選。

## 檔案

每個資料夾都有 `run.json`（commit、指令、種子、環境、輸入雜湊、耗時）、`SHA256SUMS` 與 `scores.csv`。`delta` 是參照分數減比較分數，負值代表上升，方向欄用 `increased` 表示。

| 資料夾 | 檔案 | 內容 |
| --- | --- | --- |
| E1、E4 | `scores.csv` | 逐份清單的五分數、`λ_max` 與 `‖x̄‖²`，也是重算表格的依據 |
| E1 | `paired_differences.csv` | 逐對差值與方向 |
| E1 | `summary.csv`、`summary_by_condition.csv` | 每種表示的反轉數與幅度，後者再依規模與重複率分列 |
| E1 | `totals.csv` | 五種表示合計的反轉數，分母 900 |
| E4 | `pairs.csv` | 兩分數的逐對差值、相對變化與是否一致 |
| E4 | `agreement.csv` | 一致率與區間、巧合一致率、kappa、Spearman |
| E4 | `ratio.csv` | 比值的最小值、中位數與最大值 |
| E5 | `concentration.jsonl` | 每個基底的句子 ID、各類排列與三種來源位置 |
| E5 | `scores.csv` | 乾淨與三種排法的五分數 |
| E5 | `concentration_pairs.csv` | 對乾淨及對均勻的逐對差值與方向 |
| E5 | `concentration_summary.csv`、`concentration_by_size.csv` | 比較分數較高的組數、比例，以及比較減參照的平均差 |
| E5 | `concentration_totals.csv` | 五種表示合計，分母 300 |
| E5 | `selection.jsonl` | 候選池 ID、起點、隨機與各表示的挑選位置（依挑選順序） |
| E5 | `selection.csv`、`selection_summary.csv` | 每次的多餘複本數與彙整 |

無定義的統計量記為 `nan`，並在原因欄說明。

## 限制

- 三項都是看過結果後的探索，結論限於 CLINC150、這五種表示與這些清單。
- 歷史腳本的部分比較使用嚴格正值、相對 1e−12 或 Float32，這裡統一用 Float64 與既有容差，邊界上的組數可能不同。
- 挑選依賴浮點數比較。在不同平台或線性代數函式庫上，近乎同分的句子可能換序，使 `E5 --tfidf-only` 報出不符。

> **補充（2026-12-26，審計後加入）。** 上一點的換序已有具體例子。審計以另一種矩陣算法重算 E5 的貪婪挑選，TF-IDF 去均值版的 trial 4 在第 32 步有兩個候選的距離和相差 3.55 × 10⁻¹⁵，另一種算法視為同分，第 32 與 49 位因此對調。600 份清單只有這一份換序，最後挑出的 60 個 ID 與多餘複本數相同。本次維護沒有重算。已發布的順序保留不變；跨平台比較逐步軌跡時，要另外說明浮點運算與同分規則。
