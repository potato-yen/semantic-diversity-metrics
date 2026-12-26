# Semantic Diversity Metrics

[English](README.md) · **繁體中文**

**多樣性分數到底量到了什麼？**

我用三個控制實驗檢查三種常見的語意多樣性指標，每次只改變資料的一個面向，看分數有沒有跟著走。前兩個實驗大致符合預期，第三個卻出現意外：**把部分句子換成重複的複本，平均成對距離有超過三分之一的時候反而上升。**

[![互動網站首頁](docs/images/site.png)](https://potato-yen.github.io/semantic-diversity-metrics/)

**[開啟互動網站 →](https://potato-yen.github.io/semantic-diversity-metrics/)** 可以自己拖動資料點、抽出真實的實驗結果，不需要安裝任何東西。

## 怎麼檢查一個分數

CLINC150 的每句話都標了意圖和領域，例如「查餘額」是一種意圖，屬於「銀行」領域。利用這些標籤，我可以抽出多樣性高低已知的句子，再看分數是否反映出來。

| 指標 | 它在問什麼 |
|---|---|
| 平均成對距離 | 任兩句平均差多遠？ |
| 平均最近鄰距離 | 每一句和最像它的那句差多遠？ |
| Vendi Score（q=1） | 這批句子相當於有幾種不同的內容？ |

- **資料**：[CLINC150](https://github.com/clinc/oos-eval) 的 22,491 句英文語句，涵蓋 10 個領域、150 種意圖。
- **文字表示**：TF-IDF、MiniLM、BGE-base、Qwen3-0.6B、Qwen3-4B。距離都是餘弦距離。
- **規模**：每份 300 或 600 句，每個條件重複 30 次。

## 三個實驗

### A · 意圖變多，分數會上升嗎？

領域固定 10 個，意圖由 10 種增加到 150 種。

![實驗 A：意圖數增加時三個指標的變化](docs/images/intents.png)

**會。** 五種文字表示、三個指標的平均都一路上升。不過平均成對距離只增加 2% 到 4%，另外兩個指標增加約 60% 到 103%。

### B · 領域變廣，分數會上升嗎？

意圖固定 10 種，讓它們分散在 1、2、5 或 10 個領域。

![實驗 B：領域數增加時三個指標的變化](docs/images/domains.png)

**看指標。** 平均成對距離和 Vendi Score 都上升，平均最近鄰距離則沒有一致的方向。它只看最像的那一句，而那句多半來自同一種意圖，所以可能不太受領域影響。

<sub>A、B 兩張圖都是 600 句的平均，以最左邊的條件為基準。三個指標的單位不同，增幅大小不代表指標好壞。300 句的結論相同。</sub>

### C · 混入重複的句子，分數會下降嗎？

把 10%、30% 或 50% 的句子換成同一意圖裡其他句子的複本。總句數不變，獨特的句子變少，分數理應下降。

![實驗 C：三個指標在 900 組配對中上升的次數](docs/images/reversals.png)

**平均成對距離不一定。** 900 組配對中，它有 325 組不降反升，Vendi Score 有 4 組，平均最近鄰距離則一組都沒有。

### 合起來看

| | A · 意圖變多 | B · 領域變廣 | C · 混入複本 |
|---|---|---|---|
| 預期的反應 | 上升 | 上升 | 下降 |
| 平均成對距離 | 上升 | 上升 | **常常反而上升** |
| 平均最近鄰距離 | 上升 | 方向不一 | 在 900 組均勻替換配對中皆下降 |
| Vendi Score（q=1） | 上升 | 上升 | 900 組中 896 組下降 |

<sub>C 欄是實驗 C 的實測結果，每個來源句只在同意圖內多複製一次。它不保證其他資料或其他加入複本的方式也會如此。</sub>

沒有一個指標能單獨回答「這批資料有多多樣」，選指標之前要先決定在意哪一種多樣性。[完整結果與數據](docs/followup/course.md)

## 後續研究：分數為什麼會反過來

實驗 C 的意外讓我繼續追下去。這種上升不是新發現：[Mironov 與 Prokhorenkova（2025）](https://proceedings.mlr.press/v267/mironov25a.html)已對平均成對距離與 Vendi Score 舉出反例，[Ban 等人（2026）](https://arxiv.org/abs/2610.19570)也在影像向量上量過單筆複製使多種分數上升的比例。後續研究看的是在實驗 C 的替換設計下多常發生，以及能不能預測這個比例。

如果被換掉的句子原本就和大家很像，複製的卻是一句離群的話，任兩句的平均距離就可能變大，即使資料其實變得更重複。

對隨機替換來說，期望變化可以精確推導，分數平均會下降。但降幅很小，常被替換時的隨機波動蓋過。上升的機率可以用常態近似估計：

```math
P(\Delta>0)\approx\Phi\!\left(-\frac{d}{s}\sqrt{\frac{r}{2n}}\right)
```

$n$ 是總句數， $r$ 是換成複本的比例， $d$ 是同一意圖的句子平均相距多遠， $s$ 是同一意圖裡各句「到全體的平均距離」有多分散。 $d$、 $s$、 $r$ 固定時，近似值隨 $n$ 增加而接近 50%。在本研究測過的資料、表示與規模內，實測反轉率也隨 $n$ 上升。實際機率不一定如此：可以構造出不論 $n$ 多大，反轉率都等於 $r$ 的反例。[推導、精確定義與限制](docs/followup/README.md#為什麼平均成對距離會上升)

接著我換到 [WOS](https://doi.org/10.17632/9rw3vkcfy4.6) 學術摘要檢驗它。每次用 100 篇已知子領域標籤的摘要估計公式的參數，預測另外 600 篇的上升比例，而且先公開預測，才計算答案。四個神經模型是固定的預訓練表示。TF-IDF 的詞彙與 IDF 權重則在全部合格的 WOS 摘要上擬合一次，沒有用標籤，但包含那 600 篇。因此 100 篇是估計參數用的篇數，不代表 TF-IDF 沒看過其他文章。

<img src="docs/images/prediction.png" alt="公式預測與實測上升比例的比較" width="520">

每個點是 100 次抽樣的平均。實心點是公式，幾乎落在對角線上。空心點直接沿用 CLINC150 的比例，全部偏高。

公式的價值在於不需要模擬，還能說明上升從何而來，不在於比較準：用同樣 100 篇模擬，再縮放到 600 篇，準確度在實務上相當，平均誤差分別為 1.41 與 1.35 個百分點。不縮放的直接模擬誤差很大（16.06）。縮放借用了公式的平方根關係，所以這項比較不能獨立證明這個關係。直接取其他 99 個 WOS 基底的實測平均略準（1.16），但需要同一語料的大量實測。[Step 3](docs/followup/step3.md)

| 後續步驟 | 問題 |
|---|---|
| [Step 1](docs/followup/step1.md) | 換一批新抽的句子，現象還在嗎？ |
| [Step 2](docs/followup/step2.md) | 換一個資料集，公式能預測嗎？ |
| [Step 3](docs/followup/step3.md) | 公式在什麼條件下還能用？ |
| [Vendi q=2](docs/followup/q2.md) | 同一個公式能用在另一個指標嗎？ |

## 自己重現

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)，不需要 GPU。

```sh
git clone https://github.com/potato-yen/semantic-diversity-metrics.git
cd semantic-diversity-metrics
uv sync --locked
source .venv/bin/activate

# 從已公開的分數重建 A、B、C 的統計表
python -m diversity.followup.course --verify

# 下載 CLINC150，從原始文字重算 TF-IDF 的 2,340 個分數
python -m diversity.followup.course --tfidf-only
```

第一個指令最後應顯示 `Verified 11700 scores and 12 tables from 780 subsets`。

| 想重現 | 說明 |
|---|---|
| 新抽樣、跨資料集預測、公式的適用範圍 | [Step 1](docs/followup/step1.md) · [Step 2](docs/followup/step2.md#核對) · [Step 3](docs/followup/step3.md#重現) |
| 用 GPU 重新編碼四個神經模型 | [編碼流程](docs/followup/full.md) |
| 在本機執行互動網站 | [dashboard/](dashboard/README.md) |

## 限制

- A、B、C 只用了 CLINC150，後續研究加上 WOS。兩者都是英文，文字表示也只有五種。
- 只測了完全相同的複本，沒有測改寫或近似重複的句子。
- 公式只適用於均勻的隨機替換，每句最多多複製一次。
- 意圖數和領域數只是語意多樣性的代理，也沒有測對下游模型的影響。
- 信賴區間是在既定抽樣設計下重抽這兩份語料的基底，不涵蓋其他語料、領域或模型。Step 2 的主要比較把 CLINC150 基準的反轉率當成固定值。
- 基底之間共用文字、替換與模型，配對數或模擬次數都不是獨立觀測數。A、B 的 Spearman 相關只用 4 或 5 個條件平均，只描述排序。Cliff's delta 比較兩個條件的全部 30 × 30 對。

## 深入閱讀

- [後續研究總覽](docs/followup/README.md)：每一步為什麼做、能說與不能說的結論
- [最初的企劃書](docs/proposal.md)：研究動機與實驗設計
- [原始分數與統計表](outputs/followup/)
- [核對紀錄](docs/followup/verification/)：由另一個 AI Agent 獨立重算，不等同外部複現
- [舊版 v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16)：統一編碼環境之前的結果

## 參考文獻

- Larson et al. (2019). [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://arxiv.org/abs/1909.02027). CLINC150 資料集。
- Kowsari et al. (2017). [HDLTex: Hierarchical Deep Learning for Text Classification](https://doi.org/10.1109/ICMLA.2017.0-134). WOS 資料集。
- Friedman & Dieng (2023). [The Vendi Score: A Diversity Evaluation Metric for Machine Learning](https://arxiv.org/abs/2210.02410).
- Mironov & Prokhorenkova (2025). [Measuring Diversity: Axioms and Challenges](https://proceedings.mlr.press/v267/mironov25a.html).
- Su et al. (2026). [Measuring Data Diversity with Embeddings: A Taxonomy and Benchmark for Diversity Measures](https://aclanthology.org/2026.emnlp-main.489/).
- Ban et al. (2026). [Geometric Kernel Diversity: An Axiomatic Diversity Measure in Euclidean Space](https://arxiv.org/abs/2610.19570).

## 生成式 AI 使用聲明

本研究採用人類主導、生成式 AI 深度協作的研究方式。

### 研究者貢獻

- 提出初始研究構想與實驗方向。
- 從實驗結果中辨識異常現象及其規律，確立後續研究主軸。
- 主導研究方向、實驗方案取捨及關鍵研究決策。
- 主導 Dashboard 的資訊架構、視覺化表現形式與互動設計。

### 生成式 AI 貢獻

- **研究設計**：協助完善初始實驗構想、控制變因及後續驗證方法。
- **文獻探索**：大範圍搜尋、整理與分析相關研究。
- **評估方法**：協助選用 Spearman 等級相關係數、Cliff’s delta 等統計方法，定義反轉率，並擴充 Vendi Score 的 q=2 與 q=∞ 評估。
- **理論探索**：針對研究者發現的現象，探索數學機制、推導公式及建立解釋。
- **實驗實作**：程式撰寫、測試、資料處理、實驗執行及統計計算。
- **成果呈現**：數據報告、研究文件、README 撰寫及 Dashboard 技術實作。

### 交叉驗證與研究責任

本研究使用不同生成式 AI 進行交叉審查與獨立程式實作，以核對指定實驗結果及數學推導。相關[驗證紀錄](docs/followup/verification/)公開於研究儲存庫。此流程不等同於外部同儕審查。

使用工具：GPT（OpenAI）、Claude（Anthropic）、Gemini（Google）。

研究者保有最終研究決策權，並對研究方法、證據的採納、研究結論及最終公開內容承擔責任。

---

> **I’m not ashamed of using generative AI. I can defend my research on my own.**
