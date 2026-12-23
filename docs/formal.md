# CLINC150 正式實驗結果

> 本頁保留 [v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16) 的歷史紀錄。主要結果請見 [FP32 重算](followup/course.md)。

正式實驗依[研究企劃書](proposal.md)執行。以下整理原始結果、描述統計、數值驗證及運算成本，供後續探索性分析。

## 執行設定與保存

- 執行程式版本為 `e6aae93ba75d9364c6e8833e78ead90f2efc90d3`，當時 Git 工作區乾淨。CLINC150 版本為 `828f8093932c8fe6ca7936c3d2e52903b1c523de`。MiniLM 版本為 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`。
- 使用 Pilot 審查通過的同一份共同抽樣母體及向量快取。清洗規則、向量快取檔案雜湊、模型、抽樣條件及數值容差均與 Pilot 設定相符。正式實驗種子為 2000–2389，Pilot 種子為 1000–1038。
- 執行環境為 Apple M1、16 GiB 記憶體、macOS arm64、Python 3.12.13。鎖檔雜湊、完整套件版本、資料及向量雜湊與設定可在 [run.json](../outputs/formal/run.json) 查閱。
- 原始 Pilot 輸出保存在本機 `outputs/pilot/`，並以該資料夾的 `SHA256SUMS` 校驗。當時的企劃書、Pilot 報告與環境鎖檔見 commit `cde8fc4`。

| 實驗 | 條件數 | 子集數 | 原始分數 |
| --- | ---: | ---: | ---: |
| A · 意圖豐富度 | 5 | 150 | 900 |
| B · 領域廣度 | 4 | 120 | 720 |
| C · 資料冗餘 | 4 | 120 | 720 |
| **合計** | **13** | **390** | **2,340** |

## 描述性結果

- **A · 意圖豐富度**。兩種表示的三項指標，條件平均值均隨意圖數增加，六個 Spearman ρ 都是 1.00。24 個相鄰條件的 Cliff’s delta 介於 0.222 與 1.000。
- **B · 領域廣度**。六種組合中，五種的條件平均值 Spearman ρ 為 1.00。MiniLM 最近鄰距離為 −0.80，其平均值依 1、2、5、10 個領域順序為 0.231638、0.228224、0.225208、0.228193。18 個相鄰條件的 Cliff’s delta 介於 −0.102 與 0.684。
- **C · 資料冗餘**。六種組合中，五種的條件平均值 Spearman ρ 為 −1.00，MiniLM 平均成對距離為 −0.80。兩種表示的最近鄰距離在各污染比例均為 30/30 組分數下降。MiniLM 平均成對距離在 10% 污染下為 15 組下降、15 組上升，平均配對差值為 −0.000322。MiniLM Vendi Score 在 10% 污染下有 1 組上升。全部 540 筆配對均依企劃書容差判定方向，無持平配對。

| 表格 | 內容 |
| --- | --- |
| [描述統計](../outputs/formal/summary.csv) | 78 列，各條件的樣本數、平均值與樣本標準差 |
| [Spearman](../outputs/formal/spearman.csv) | 18 列，按各條件平均值計算 |
| [Cliff’s delta](../outputs/formal/cliffs_delta.csv) | 42 列，A、B 相鄰條件的排序優勢 |
| [C 原始配對差值](../outputs/formal/paired_differences.csv) | 540 列，乾淨分數、污染分數、差值及方向 |
| [C 配對摘要](../outputs/formal/paired_summary.csv) | 18 列，平均差值、樣本標準差、下降、持平及上升比例 |

## 圖表索引

| 圖表 | 內容 | 檔案 |
| --- | --- | --- |
| A · 意圖豐富度 | 箱型圖、30 筆原始分數與平均趨勢 | [PDF](../outputs/formal/figures/a_scores.pdf) · [PNG](../outputs/formal/figures/a_scores.png) |
| B · 領域廣度 | 箱型圖、30 筆原始分數與平均趨勢 | [PDF](../outputs/formal/figures/b_scores.pdf) · [PNG](../outputs/formal/figures/b_scores.png) |
| C · 資料冗餘 | 箱型圖、30 筆原始分數與平均趨勢 | [PDF](../outputs/formal/figures/c_scores.pdf) · [PNG](../outputs/formal/figures/c_scores.png) |
| C · 配對差值 | 每份基底的配對差值及平均值 | [PDF](../outputs/formal/figures/c_paired_differences.pdf) · [PNG](../outputs/formal/figures/c_paired_differences.png) |
| C · 配對方向 | 下降、持平、上升比例 | [PDF](../outputs/formal/figures/c_paired_directions.pdf) · [PNG](../outputs/formal/figures/c_paired_directions.png) |

依表示與指標分圖，各面板使用原始分數尺度，配對方向圖使用統一的百分比尺度。

## 驗證與實測成本

14 項單元測試通過。正式執行及獨立核對皆確認所有 390 個子集符合 300 筆樣本、領域及意圖配額、C 的 0%、10%、30%、50% 重複率與每個來源最多額外複製一次的規則。C 的替換紀錄均能逐位置重建污染版本。全部 2,340 筆原始分數為有限值，18 個 Spearman 係數均可定義，沒有條件失敗或分數排除。

獨立檢查全部 780 個 Gram 矩陣時，`K/n` 的最小特徵值為 −4.33 × 10⁻¹⁷，屬容差內的浮點誤差。對角線與 1 的最大誤差為 1.33 × 10⁻¹⁵，對稱誤差為 0。原始分數及完整抽樣清單保存在 [scores.csv](../outputs/formal/scores.csv) 與 [samples.jsonl](../outputs/formal/samples.jsonl)，另有[驗證紀錄](../outputs/formal/verification.json)和[檔案校驗清單](../outputs/formal/SHA256SUMS)。

| 工作 | 實測牆鐘時間 |
| --- | ---: |
| 全程序，含啟動及首次 Matplotlib 字型快取 | 24.13 秒 |
| 程式內計時合計 | 7.05 秒 |
| 其中抽樣與指標評估 | 3.78 秒 |
| 其中輸出 PDF 與 PNG 圖表 | 2.97 秒 |
| 另行獨立驗證 | 3.53 秒 |

全程序尖峰常駐記憶體為 360 MiB，正式輸出約 10 MiB。本次使用已建立的向量快取。量測細節見[程序計時紀錄](../outputs/formal/process-time.txt)。
