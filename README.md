# Semantic Diversity Metrics

把一批句子中的部分句子換成複本，多樣性分數一定會下降嗎？在 CLINC150 的 900 組配對中，**平均成對餘弦距離有 325 組反而上升**，平均最近鄰距離則在 900 組中都下降。這裡每個來源最多額外複製一次。

實驗 C 的後續延伸見 [followup 說明](docs/followup/README.md)。

## 主要結果 · CLINC150 FP32 重算

研究語料含 22,491 句英文語句。沿用[原抽樣與替換紀錄](outputs/extension-4b/samples.jsonl)的 780 份子集，每份 300 或 600 句，每個條件重複 30 次。MiniLM、BGE-base、Qwen3-0.6B 和 Qwen3-4B 統一在 NVIDIA L4 上以 FP32 推論，另以 TF-IDF 作為詞彙表示。五種表示共用相同樣本，三個指標均以 Float64 計分。

| 實驗 | 控制方式 | 觀察 |
|---|---|---|
| A · 意圖豐富度 | 固定 10 個領域，意圖從 10 增至 150 個 | 五種表示的三個指標在兩種規模下，條件平均都隨意圖數增加而上升。 |
| B · 領域廣度 | 固定 10 個意圖，涵蓋 1、2、5 或 10 個領域 | 平均成對距離與 Vendi Score 的條件平均都隨領域數上升。最近鄰距離的趨勢依表示和規模而異。 |
| C · 完全重複 | 同一意圖內替換 10%、30% 或 50% 的句子，維持總數和類別分布 | 各指標的 900 組配對中，平均成對距離上升 325 組，Vendi Score（q=1）上升 4 組，平均最近鄰距離上升 0 組。 |

意圖數和領域數是語意多樣性的代理指標。上述結果限於這批子集、表示方法與替換規則。

[方法與解讀](docs/followup/course.md) · [11,700 筆分數](outputs/followup/course/scores.csv) · [條件摘要](outputs/followup/course/summary.csv) · [配對結果](outputs/followup/course/paired_differences.csv) · [獨立核對](docs/followup/verification/course.md)

## 在本機驗算

需要 Python 3.12 和 uv。在專案根目錄執行以下指令，從已提交分數重建統計表，無需 GPU 或向量檔。

~~~sh
uv sync --locked
source .venv/bin/activate
python -m diversity.followup.course --verify
~~~

預期核對 780 份子集、11,700 個分數及 12 張表。若要從原始 CLINC150 重建 TF-IDF 並核對 2,340 個分數，執行以下指令。首次會下載原始資料。

~~~sh
python -m diversity.followup.course --tfidf-only
~~~

神經向量未放入 Git。完整重跑所需的模型版本、硬體與指令見[全量編碼](docs/followup/full.md)及[子集重算](docs/followup/course.md#重新計算)。

## 互動網站

[dashboard/](dashboard/README.md) 以已提交的結果呈現全部實驗，不需要 GPU 或向量檔。需要 Node 26 與 Python 3.12。

~~~sh
cd dashboard
npm ci
npm run build && npm run preview
~~~

## 看過結果後的探索 · E1–E9

[E1–E8 的重現對照](docs/followup/reproduction.md)沿用舊版流程。E1–E7 使用舊向量，E8 只用舊版 MiniLM 斷詞器核對 WOS 篇數與名額，沒有建立向量或計分。[E9](docs/followup/course.md#e9-課程延伸探索) 比較新舊兩套 Qwen 向量截短後的結果。

在 CLINC150 內部，公式和直接採用其他基底平均值的絕對誤差中位數都約為 0.7 個百分點。這批探索不足以證明公式明顯優於固定平均。跨資料集的檢驗見下方 Step 2。

## 版本沿革

[舊版 v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16) 混用不同裝置與推論精度。為減少這些差異對模型比較的影響，新版統一四個神經模型的編碼環境，保留原樣本及替換位置。這次重算沒有增加獨立樣本。

## 論文 Step 1

[CLINC150 新基底實驗與重現方式](docs/followup/step1.md)使用獨立抽樣清單。備妥 CLINC150 原始檔後，執行 `python -m diversity.followup.step1 verify` 重播抽樣並從已發布分數重建統計表。

## 論文 Step 2

每份 WOS 基底以 100 篇摘要校準公式，預測另外 600 篇在完全重複後，平均成對距離反而上升的比例。相較直接沿用 CLINC150 的平均值，絕對誤差平均少 7.84 個百分點，95% 區間為 7.64 至 8.04。預測在計分前已提交並公開。結論限於這兩份資料與五種表示。[結果、限制與重現方式](docs/followup/step2.md)

## 論文 Step 3

檢查公式的主張能延伸到哪裡。同樣 100 篇，公式和直接模擬的準確度在實務上相當。公式的價值在於不需模擬、能說明反轉從何而來，不在於比模擬更準。校準減到 50 篇時誤差明顯增加。在 CLINC150 增加類別、n 擴大到 4,500 時，公式仍優於一律猜 50%。[結果、限制與重現方式](docs/followup/step3.md)
