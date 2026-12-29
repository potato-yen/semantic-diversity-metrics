# 實驗設計（凍結版）：CLINC150 領域辨識與特徵分析

本文件於正式實驗前凍結（Stage 0）。正式結果產生後，若因實作錯誤必須修改，只能在文末「修訂紀錄」追加條目，保留原規格並記錄原因、受影響範圍、修正前後差異，並重跑所有受影響的實驗。

## 0. 先前探索的揭露

設計凍結前，曾使用原始 CLINC150 的 train 部分及種子 0、1 進行小規模試跑，並已觀察過近似結果。正式實驗統一使用種子 101 至 105。因此本實驗並非完全未曾觀察資料的確認性研究。Stage 1 的技術性試跑只用於確認程式能執行，不用於選擇參數或比較條件。

## 1. 研究問題

1. 不同特徵表示與資料探勘方法，在辨識 CLINC150 領域（domain）時有何差異？
2. 當分類器遇到訓練時未曾見過的意圖（intent），是否仍具有有效的領域分類能力？

本研究不嘗試完全解耦 intent 與 domain 的影響：CLINC150 中每個 intent 只屬於一個 domain，資料集不支援固定 intent 而獨立改變 domain 的控制實驗。

## 2. 範圍與工作規則

- 分支 `course/domain-mining`；本專題所有新增檔案皆在 `course-project/`，不修改任何既有追蹤檔案，不混用原語意多樣性研究的結果。
- 以 `uv run --frozen` 執行，不新增套件、不修改依賴、不下載或重新編碼神經模型。
- 不增加模型、資料集、分類器、評估指標或延伸實驗；不做超參數搜尋。
- 不 push、不 merge、不部署；每階段完成後 commit。

## 3. 資料

- 來源：`diversity.data` 產生的 `data/processed/clean.jsonl`（若不存在，執行 `uv run --frozen python -m diversity.data`）。
- 預期：22,491 句英文短句、10 個 domain、150 個 intent、每個 domain 15 個 intent、已去除重複文字。
- 合併原始 train、val、test，不沿用原始切分；資料以 `id` 字串遞增排序作為固定順序。
- 驗證項目（失敗即報錯，不自動修正）：
  - 無空白句子（`text` 去除空白後非空）、無重複 `text`、無重複 `id`、`intent` 與 `domain` 皆非空。
  - 每個 intent 只對應一個 domain，且與 `data/raw/domains.json`（若存在）一致；每個 domain 恰有 15 個 intent。
  - 實際筆數與預期規格核對；若有實質差異，先調查原因，不刪改資料。
- 輸出每個 domain 與每個 intent 的句數統計表。
- 文字欄位使用 `clean.jsonl` 的 `text`（已正規化空白並轉小寫）。

## 4. 特徵表示

### 4.1 TF-IDF

`TfidfVectorizer(analyzer="word", ngram_range=(1, 1), lowercase=True, stop_words=None, norm="l2", token_pattern=r"(?u)\b\w\w+\b", min_df=2, dtype=float64)`；除 `min_df=2` 外沿用 `diversity/vectors.py` 的 TF-IDF 規格（`use_idf`、`smooth_idf`、`sublinear_tf` 為 sklearn 預設值）。以 scipy 稀疏矩陣保存與使用。

詞彙全部低於 `min_df` 或只含單字元 token 的句子會成為零向量；不刪除這些句子，只記錄其數量。

### 4.2 TF-IDF + TruncatedSVD

以 4.1 的 TF-IDF 特徵為輸入，`TruncatedSVD(n_components=100, algorithm="randomized", n_iter=5, random_state=101)`，降維後以 `sklearn.preprocessing.normalize`（L2）正規化（零向量維持為零）。記錄累積解釋變異量 `explained_variance_ratio_.sum()`。SVD 的 `random_state` 在所有實驗中固定為 101，使種子只改變 K-means 初始化或資料切分。

### 4.3 MiniLM

現成的神經文字特徵對照組，使用既有快取：

- `data/followup/clinc150-fp32/minilm/vectors.npy`
- `data/followup/clinc150-fp32/minilm/row_ids.json`

快取列順序與 `clean.jsonl` 不同，依資料 ID 重新對齊。檢查 ID 唯一、與資料 ID 集合完全相同、列數一致、無 NaN/Inf；記錄維度與 L2 範數（快取規格為 float64 L2 正規化），依快取原樣使用，不再轉換。任一檢查失敗則略過 MiniLM 並記錄原因，不得重新編碼。

### 4.4 前處理與資料洩漏控制

- 分群：不涉及訓練與測試，TF-IDF 與 SVD 以完整資料集 fit。
- 分類：每個切法與種子下，TF-IDF vocabulary／IDF 與 SVD 只以該次訓練資料 fit，測試資料只做 transform。同一切分的 TF-IDF 與 TF-IDF + SVD 共用同一份 TF-IDF 轉換結果。不使用 repository 中以完整資料 fit 的既有 TF-IDF 快取。
- MiniLM 為預先訓練、逐句獨立編碼的現成特徵，不在本研究資料上 fit。

## 5. 實驗一：分群

- 目的：不提供標籤，觀察各特徵表示能否形成與既有語意標籤相符的自然群集。
- `KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, tol=1e-4, algorithm="lloyd", random_state=seed)`；k ∈ {10, 150}；seed ∈ {101, 102, 103, 104, 105}；特徵 ∈ {TF-IDF, TF-IDF+SVD, MiniLM}。MiniLM 可用時共 30 次 K-means。
- 標籤只用於分群完成後的外部評估，不參與分群。
- 評估：每次分群分別對 domain 與 intent 計算 ARI（`adjusted_rand_score`）與 NMI（`normalized_mutual_info_score`，`average_method="arithmetic"`）。
- 參考值：以真實 intent 標籤作為「完美 intent 分群」，計算其與 domain 標籤的 ARI（預期約 0.11，以實際值為準）；同時記錄同一對標籤的 NMI，作為階層粒度差異的參考。
- 報告五個種子的平均值與標準差，並保存每次執行的完整結果（含 K-means inertia 與實際迭代次數）及每次的群集指派。
- 解讀注意事項：k=10 主要觀察領域層級結構，k=150 主要觀察意圖層級結構；NMI 受群集數與標籤粒度影響，不以不同 k 的 NMI 高低判斷優劣；即使完全符合 150 個 intent，與 domain 的 ARI 也不會等於 1；與 domain 一致程度低不代表特徵不含領域資訊。
- 圖表：TF-IDF、k=10、種子 101 的 cluster × domain contingency heatmap（標示計數），並保存原始計數表。

## 6. 實驗二：領域分類

分類目標統一為 domain。

### 6.1 分類器（參數事先固定）

- `DummyClassifier(strategy="uniform", random_state=seed)`：隨機猜測基準；不依賴特徵，同一切法與種子只執行一次，結果表中對三種特徵各列一列（數值相同）。
- `KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="uniform", algorithm="brute")`：投票平手時依 sklearn 行為取類別名稱排序最前者。
- `DecisionTreeClassifier(criterion="gini", min_samples_leaf=5, max_depth=None, random_state=seed)`，其餘為 sklearn 預設值。

### 6.2 切法 A：一般隨機切分

`rng = numpy.random.default_rng(seed)`；依 intent 名稱排序逐一處理，每個 intent 的句子依 `id` 排序後以 `rng.permutation` 打亂，前 `floor(2n/3)` 句為訓練、其餘為測試。驗證所有 intent 同時出現在訓練與測試集。評估對已見意圖的新句子的領域辨識能力。

### 6.3 切法 B：未見意圖切分

`rng = numpy.random.default_rng(seed)`；依 domain 名稱排序逐一處理，每個 domain 的 15 個 intent 依名稱排序後以 `rng.choice(15, 10, replace=False)` 選出 10 個訓練 intent，其餘 5 個為測試 intent。總計 100 個訓練 intent、50 個測試 intent。程式明確驗證訓練與測試 intent 無交集，且所有 domain 皆出現在訓練與測試集。評估對未曾見過意圖的領域辨識能力。

### 6.4 重複與公平比較

- 兩種切法皆使用種子 101–105，每種切法與種子產生一份固定切分，保存訓練／測試 ID 及 intent、domain。
- 同一切法與種子下，所有特徵與分類器使用完全相同的切分。
- 列出實際訓練與測試筆數（預期訓練約 15,000 句）；驗證訓練與測試的 ID 與文字均不重疊。
- 資料排序與隨機狀態固定以確保可重現。
- MiniLM 可用時：3 特徵 × 3 分類器 × 2 切法 × 5 種子 = 90 筆評估（Dummy 重用，實際訓練 70 次）。

### 6.5 評估指標

- Accuracy、Macro-F1（10 個 domain 等權平均，`labels` 固定為排序後的 10 個 domain）、每個 domain 的 Recall。不增加其他分類指標。
- 保存每次實驗的數值，報告五次的平均值與標準差。
- 標準差定義：五次實驗數值的樣本標準差（`ddof=1`），所有比較條件統一。

### 6.6 圖表

- 圖一：Macro-F1 比較圖，涵蓋全部特徵與分類器，對照切法 A 與 B，呈現平均值與標準差（誤差線）。
- 圖二：切法 A、TF-IDF + kNN，加總五次 confusion matrix 原始計數，每列除以該真實 domain 的總筆數轉為百分比。
- 圖三：切法 B，同圖二的計算與呈現。
- 圖二、圖三使用相同的 domain 排列（名稱排序）與色彩範圍（0–100%）。
- 註明：同一句子可能在不同種子的測試集中重複出現，混淆矩陣加總的是五次實驗的分類紀錄，並非互不重複的測試樣本。

### 6.7 具體案例分析

案例一：決策樹的特徵探索（TF-IDF、Decision Tree、種子 101、切法 A，不重新選擇）。列出 depth 0、1、2 的有效分裂節點（非葉節點），每個節點記錄：單字特徵、分裂門檻（`TF-IDF 權重 <= threshold` 走左子節點）、節點樣本數、節點及左右子節點的主要 domain 分布（前三名計數）。

案例二：kNN 領域混淆分析（TF-IDF + kNN、切法 B、五個種子）。

1. 加總五次的 confusion matrix，排除對角線，依錯誤次數遞減排名；平手時依（真實 domain 名稱、預測 domain 名稱）字母順序。取前五組。
2. 每組的錯誤紀錄依（種子、測試資料 ID）排序，選最前面兩個文字不同的句子；不足兩句時列出實際數量並註明。
3. 每個案例列出：測試句原文、真實 intent 與 domain、預測 domain、種子、實際參與分類的五個最近訓練句子（依距離排序）及各自的 intent、domain 與 cosine 距離。
4. 近鄰取自該種子實際執行分類的同一個 kNN 模型（`kneighbors`），並以程式驗證五個近鄰的多數決與該模型的預測一致；若不一致（如距離完全相同造成的平手），如實記錄。

## 7. 結果解讀原則

- 區分實驗直接支持的結論、根據圖表或案例提出的可能原因、尚未驗證的推測。
- 切法 B 較差只能說明在未見 intent 上較難泛化，不能斷言分類器沒有學到 domain 資訊。
- 分群與分類衡量不同問題；自然群集與 domain 不一致，不排除監督式分類器能建立有效的決策邊界。
- SVD 的解釋變異量不等於保留相同比例的分類資訊。
- MiniLM 若優於 TF-IDF，不能直接證明其所有特徵皆具有更好的語意表達能力。
- 不需要讓結果符合預期；負面與無法清楚辨識的結果都如實報告。

## 8. 輸出與文件

- `course-project/outputs/`：`splits/`（切分）、`results/`（每次執行的原始結果、設定與環境紀錄、預測）、`tables/`（彙整表）、`figures/`（圖，英文標示）、`cases/`（案例）。大型逐筆檔以 gzip（`mtime=0`）保存。
- `course-project/README.md`、`course-project/docs/findings.md`（繁體中文，依課程書面報告結構）。
- 研究限制至少包含：單一英文短句資料集；domain 與 intent 為人工定義標籤；每個 intent 只屬於一個 domain，兩者影響無法完全解耦；切法 B 評估的是未見意圖下的領域分類能力，並非完全獨立於 intent 的領域語意辨識；無跨資料集泛化證據；固定參數不代表各分類器最佳化後的上限；正式設計前曾進行小規模探索性試跑。

## 9. 測試與驗證

1. 資料 ID、文字、標籤完整性。
2. 切法 A 所有 intent 皆在訓練與測試集。
3. 切法 B 訓練與測試 intent 無交集。
4. 所有 domain 皆在各次訓練與測試集。
5. MiniLM 向量與資料 ID 正確對齊。
6. 分類實驗的 TF-IDF 與 SVD 未以測試資料 fit。
7. 同一切法與種子下各模型使用相同切分。
8. 以相同種子重跑代表性實驗，切分與預測需完全一致；分數容差為絕對誤差 1e-12。
9. 圖表與結果表數值一致。
10. findings.md 的數字與方向性敘述與實驗輸出一致。

另以獨立撰寫、不匯入主要程式的腳本，在不修改主要程式與原始結果的前提下，依保存的切分與本規格獨立重算切法 A、B 的 TF-IDF + kNN（五個種子），核對 Accuracy、Macro-F1 與彙整數值，以及 findings.md 的數字，並保存重算結果。

## 10. 執行階段

- Stage 0：設計凍結（本文件）。
- Stage 1：資料驗證、特徵、切分與實驗程式、測試、技術性試跑。
- Stage 2：正式分群與分類實驗、彙整表、圖表、案例。
- Stage 3：README、findings、測試、獨立重算與文件核對。

## 修訂紀錄

（尚無修訂。）
