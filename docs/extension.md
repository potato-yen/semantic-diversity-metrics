# CLINC150 補充實驗 · 跨模型穩健性與樣本規模

> 本頁保留 [v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16) 的歷史紀錄。主要結果請見 [FP32 重算](followup/course.md)。

本研究在[原始正式實驗](formal.md)完成後，依 Su 等人對嵌入式多樣性衡量的比較，追加跨文字表示及樣本規模的描述性實驗。原始研究的設定見[企劃書](proposal.md)。[Su et al.（EMNLP 2026）](https://aclanthology.org/2026.emnlp-main.489/)

研究範圍已凍結。[最終整合結果](../outputs/extension-4b/)收錄五種文字表示，包括 Qwen3-0.6B 及 Qwen3-4B。

## 設計與資料

- 原有 CLINC150 共同抽樣母體含 22,491 筆正規化語句。TF-IDF 與 MiniLM 沿用正式實驗的快取。BGE 和 Qwen3 使用同一母體的語句，依樣本 ID 對齊。
- n=300 直接讀取原始正式實驗的 390 個子集，沿用樣本 ID、順序、意圖、領域、基底及污染替換紀錄，並直接整合既有的 2,340 筆 TF-IDF 和 MiniLM 分數。新增兩種表示的評估也使用同一清單。
- n=600 在相同的 13 個條件各獨立抽樣 30 次，種子為 3000–3389。A 每意圖配額依 10、30、50、100、150 個意圖為 60、20、12、6、4 筆。B 為 10 個意圖，每意圖 60 筆。C 每意圖替換 0、6、18、30 筆，全子集唯一文本分別為 600、540、420、300 筆。各污染比例從同次基底獨立衍生，來源與目標互斥，每個來源最多額外複製一次。
- n=300 與 n=600 使用各自的樣本，統計及配對鍵包含樣本規模。C 只在同一規模內配對。原始 3 項指標、配對判定容差與統計量沿用正式設定。

## 新增模型與編碼

兩種模型對所有語句使用相同的空 instruction、prompt、prefix。此設定對應語句間對稱比較的用途。BGE 的官方範例使用 CLS pooling，Qwen3 使用最後一個有效 token pooling。本次 Qwen3 採左側補齊，最後一個位置即有效 token。兩種模型完成推論後使用 Float64 做 L2 正規化，交由既有 Float64 Gram 矩陣及指標流程處理。[BGE 官方 Model Card](https://huggingface.co/BAAI/bge-base-en-v1.5) · [Qwen3-Embedding-4B 官方 Model Card](https://huggingface.co/Qwen/Qwen3-Embedding-4B) · [Qwen3-Embedding-0.6B 官方 Model Card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

正式向量化前，把文本依空白分詞數、字元數和 ID 排序，取均勻分布在長度排序上的 500 筆固定文本。先用其中 63 筆逐級試 batch size，再以入選設定跑完整 500 筆，檢查維度、非有限值及零向量。模型獨立存於 `data/extension-vectors/`，每 512 筆保存已驗證的區塊，完成後釋放模型、組裝並校驗快取。

原訂 2,560 維 Qwen3-Embedding-4B 在 Apple M1 的 MPS FP16 載入階段觸發 Swap 保護。兩次連續檢查都超過起始值 1,024 MiB，停止時較起始值高約 2.8 GiB。依核准的備援方案改用 1,024 維 Qwen3-Embedding-0.6B。首輪補充實驗使用 0.6B 模型。後續整合版將 0.6B 與 homelab 完成的 4B 分別列為兩種表示。4B 的 MPS 執行紀錄與模型嘗試清單保存在本機的 `outputs/extension/qwen4b-mps.log` 和 `outputs/extension/model_attempts.json`，屬未發布的歷史紀錄。

| 表示 | 固定版本 | Pooling、最大長度 | 推論設定 |
| --- | --- | --- | --- |
| `BAAI/bge-base-en-v1.5` | `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a` | CLS，512 tokens，右側補齊 | CPU FP32，4 執行緒，batch 32，768 維 |
| `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` | 最後有效 token，32,768 tokens，左側補齊 | MPS FP16，batch 32，1,024 維 |

兩個模型全數保存 22,491 筆合格向量。套件版本、設定、快取 SHA-256 與逐塊成本見[整合版執行設定](../outputs/extension-4b/run.json)。

## 模型量測

| 模型 | 500 筆試跑 | 速率 | 試跑推估全語料 | 全語料實測含分塊校驗 | 模型工作程序 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE | 1.89 秒 | 264.88 筆／秒 | 84.91 秒 | 81.18 秒 | 90.95 秒 |
| Qwen3-0.6B | 6.32 秒 | 79.16 筆／秒 | 284.14 秒 | 255.62 秒 | 339.74 秒 |

BGE 程序尖峰常駐記憶體為 892 MiB。Qwen3-0.6B 程序尖峰為 2,796 MiB，觀察到的 MPS driver 配置峰值為 2,265 MiB。0.6B 工作期間的 Swap 未超過該次工作啟動時的值。4B 的嘗試耗時 175.77 秒，其中包含等待仍在進行的權重下載。BGE 與 4B 的預先下載各耗時 61.89 秒與 386.80 秒，兩者曾並行。0.6B 的下載和載入在模型工作程序內合計 65.82 秒。

## Homelab · Qwen3-Embedding-4B 向量補跑

後續在 homelab 完成原訂的 4B 向量化，使用與 0.6B 執行相同的 22,491 筆正規化語句、樣本順序與 500 筆試跑清單。模型固定為 `Qwen/Qwen3-Embedding-4B` 的 `5cf2132abc99cad020ac570b19d031efec650f2b`。以 RTX 3050 執行 CUDA FP16 推論，使用 Accelerate 1.16.0 將部分權重暫存於 CPU RAM，batch size 為 64。所有語句使用空 instruction、prompt 與 prefix，序列上限為 32,768 tokens，左側補齊並取最後一個有效 token，最後以 Float64 做 L2 正規化。

| 項目 | 實測 |
| --- | ---: |
| 500 筆試跑 | 6.87 秒，72.77 筆／秒 |
| 全語料向量化與分塊校驗 | 289.87 秒 |
| 工作程序，含載入、試跑及快取組裝 | 390.59 秒 |
| GPU 記憶體取樣峰值 | 6,673 MiB |

輸出為 **22,491 × 2,560** 的 Float64 矩陣，無非有限值或零向量，L2 範數與 1 的最大誤差為 `2.22e-16`。使用正式實驗的 `C-50-1` 子集檢查指標相容性，平均最近鄰距離為 `8.81e-17`，符合此條件每筆語句都有完全相同複本的設計。快取已同步回本機，SHA-256 為 `e658de89aef3d0ab9457ea831ace43c16014168611bbd56f5b87b4f390c3712b`。[Homelab 驗證報告](../outputs/extension-4b/homelab/verification.json) · [套件環境](../outputs/extension-4b/homelab/environment.freeze.txt) · [GPU 取樣紀錄](../outputs/extension-4b/homelab/gpu.csv) · [執行時程式版本](../outputs/extension-4b/homelab/source-commit.txt)。向量快取與完整推論日誌保存在本機的 `data/extension-vectors/qwen4b-cuda/` 和 `outputs/homelab-qwen4b/`。

## 描述性結果 · 0.6B 與 4B 整合版

整合版沿用既有 n=300、n=600 各 390 個子集。對 4B 逐子集計算既有三項指標，新增 2,340 筆分數。五種表示共 3,900 個表示與子集組合、11,700 筆分數。CSV 中 `qwen` 為 Qwen3-0.6B，`qwen4b` 為 Qwen3-4B。初版結果及執行紀錄保存在本機 `outputs/extension/`。整合版已發布於 [`outputs/extension-4b/`](../outputs/extension-4b/)。

| 實驗 | 觀察 |
| --- | --- |
| A · 意圖豐富度 | 五種表示、三個指標、兩種規模共 30 組 Spearman ρ 均為 1.00。相鄰條件 Cliff’s delta 全為正，n=300 介於 0.024–1.000，n=600 介於 0.062–1.000。 |
| B · 領域廣度 | 平均成對距離及 Vendi Score 在所有表示與規模的 Spearman ρ 均為 1.00。最近鄰距離的趨勢見下表。最近鄰距離的 n=600 相鄰 Cliff’s delta 在四個嵌入模型中涵蓋正負值。 |
| C · 資料冗餘 | 最近鄰距離和 Vendi Score 的 Spearman ρ 在所有表示與規模均為 −1.00。最近鄰距離 900／900 組配對下降。Vendi Score 896／900 組下降，4 組上升皆出現在 10% 污染，其中 MiniLM 和 BGE 各有 1 組（n=300），4B 在兩種規模各有 1 組。平均成對距離的 Spearman ρ 介於 −1.00 與 +0.20，30 個表示、規模與非零污染比例的組合中有 29 個同時出現下降和上升。所有配對均按企劃書容差分類，持平為 0。 |

### B · 最近鄰距離的 Spearman ρ

| 表示 | n=300 | n=600 |
| --- | ---: | ---: |
| TF-IDF | 1.00 | 0.40 |
| MiniLM | −0.80 | 0.40 |
| BGE | −0.80 | 0.40 |
| Qwen3-0.6B | −0.20 | 0.40 |
| Qwen3-4B | −0.40 | −0.20 |

n=300 的四個嵌入模型均呈負相關。n=600 的 MiniLM、BGE 和 Qwen3-0.6B 得到 +0.40，Qwen3-4B 得到 −0.20。兩種規模採獨立抽樣，這裡比較各規模下的條件趨勢。

### C · 平均成對距離上升的配對數

每格分母為 30，三個數字依序對應 10%、30%、50% 重複率。

| 表示 | n=300 | n=600 |
| --- | --- | --- |
| TF-IDF | 6、1、0 | 13、3、2 |
| MiniLM | 15、3、4 | 13、13、10 |
| BGE | 15、8、9 | 12、16、10 |
| Qwen3-0.6B | 17、12、11 | 16、13、13 |
| Qwen3-4B | 16、18、8 | 18、15、15 |

4B 平均成對距離在 C 的 Spearman ρ 為 n=300 的 −0.80、n=600 的 +0.20。兩種規模的各污染比例均同時出現上升和下降配對。

方向、排序與效果量作為跨規模和表示的比較依據。各方法的原始分數及差值保留各自尺度，可在對應的詳細表格查閱。

## 表格與圖檔

| 內容 | 檔案 |
| --- | --- |
| 分數與抽樣紀錄 | [11,700 筆分數](../outputs/extension-4b/scores.csv) · [780 份樣本紀錄](../outputs/extension-4b/samples.jsonl) |
| 條件統計 | [平均值與樣本標準差](../outputs/extension-4b/summary.csv) · [Spearman](../outputs/extension-4b/spearman.csv) · [Cliff’s delta](../outputs/extension-4b/cliffs_delta.csv) |
| C 配對 | [2,700 筆配對差值](../outputs/extension-4b/paired_differences.csv) · [方向與差值摘要](../outputs/extension-4b/paired_summary.csv) |

圖表以 PDF 與 PNG 保存。各規模的圖使用分面呈現各方法的原始尺度。

| 圖表 | n=300 | n=600 |
| --- | --- | --- |
| A · 分數分布及平均趨勢 | [PDF](../outputs/extension-4b/figures/n300/a_scores.pdf) | [PDF](../outputs/extension-4b/figures/n600/a_scores.pdf) |
| B · 分數分布及平均趨勢 | [PDF](../outputs/extension-4b/figures/n300/b_scores.pdf) | [PDF](../outputs/extension-4b/figures/n600/b_scores.pdf) |
| C · 分數分布及平均趨勢 | [PDF](../outputs/extension-4b/figures/n300/c_scores.pdf) | [PDF](../outputs/extension-4b/figures/n600/c_scores.pdf) |
| C · 配對差值 | [PDF](../outputs/extension-4b/figures/n300/c_paired_differences.pdf) | [PDF](../outputs/extension-4b/figures/n600/c_paired_differences.pdf) |
| C · 配對方向 | [PDF](../outputs/extension-4b/figures/n300/c_paired_directions.pdf) | [PDF](../outputs/extension-4b/figures/n600/c_paired_directions.pdf) |

跨規模比較圖另有 [Spearman](../outputs/extension-4b/figures/spearman_comparison.pdf)、[A 的 Cliff’s delta](../outputs/extension-4b/figures/a_cliffs_delta.pdf)及 [B 的 Cliff’s delta](../outputs/extension-4b/figures/b_cliffs_delta.pdf)。

## 整合版驗證與實測成本

17 項單元測試通過。整合輸出的抽樣清單與原檔逐位元一致，既有 9,360 筆分數保留在原始 CSV 前綴，五份統計表中的既有模型列亦逐欄一致。整合版核對原始正式實驗 20 個檔案及先前補充實驗 44 個檔案的 SHA-256。780 個新增 4B Gram 矩陣均通過原有數值檢查，新增分數全部為有限值。

整合表包含 390 筆描述統計、90 筆 Spearman、210 筆 Cliff’s delta、2,700 筆配對差值與 90 筆配對摘要。以 SciPy 餘弦距離及 NumPy 特徵值獨立核對兩種規模各一個 A 子集和一個 C 50% 子集的 12 筆分數，另獨立重算全部新增 4B 統計列。[驗證紀錄](../outputs/extension-4b/verification.json) · [獨立核對](../outputs/extension-4b/independent_verification.json) · [整合版 SHA-256](../outputs/extension-4b/SHA256SUMS)

使用已驗證的 4B 快取，新增分數計算耗時 13.39 秒，繪圖及檔案複核耗時 12.61 秒，完整程序耗時 28.27 秒，尖峰常駐記憶體約 949 MiB。[執行設定](../outputs/extension-4b/run.json) · [程序計時](../outputs/extension-4b/process-time.txt)

在原始補充輸出及 homelab 向量快取均就緒後，可用 `python -m diversity.extension_4b` 產生整合版。

## 0.6B 初版驗證與評估成本

17 項單元測試通過。輸出含 780 個子集、3,120 個表示與子集組合及 9,360 筆分數，其中新增 7,020 筆。逐一比較原始 390 份抽樣紀錄與 2,340 筆分數字串，均一致。重新產生的 390 份 n=600 清單與輸出完全一致。原始正式實驗的 20 個檔案仍符合既有 SHA-256。

獨立核對 312 筆描述統計、72 筆 Spearman、168 筆 Cliff’s delta、2,160 筆配對差值及 72 筆配對摘要。全部原始分數為有限值，72 個 Spearman 係數均有定義。新增計算的 2,340 個 Gram 矩陣均通過原有數值檢查。兩種規模的 C 50% 污染子集通過最近鄰距離接近零的試跑檢查。初版驗證紀錄、獨立核對及校驗清單皆保存在本機 `outputs/extension/`。

| 使用已建向量快取的評估流程 | 實測時間 |
| --- | ---: |
| 300 筆子集的兩種新增表示，共 780 次指標計算 | 3.73 秒 |
| 600 筆子集的四種表示，共 1,560 次指標計算 | 36.82 秒 |
| 含載入、試跑、評估、統計與圖表的完整程序 | 54.20 秒 |
| 其中輸出 13 張圖的 PDF 與 PNG | 10.30 秒 |
| 另行核對結果 | 0.88 秒 |

評估程序尖峰常駐記憶體約 933 MiB。執行程式為 `c307013`，執行當時唯一已追蹤的工作區差異為 README 的指令說明。初版執行設定與計時紀錄保存在本機 `outputs/extension/run.json` 與 `outputs/extension/process-time.txt`。
