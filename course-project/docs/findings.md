# CLINC150 領域辨識與特徵分析：結果報告

本報告的數字皆來自 `course-project/outputs/`，括號內標示對應檔案（路徑省略 `course-project/outputs/` 前綴）。平均值與標準差（SD）都是五個種子（101–105）的結果，SD 為樣本標準差（ddof=1）。

## 1. 探究問題

1. 不同特徵表示與資料探勘方法，在辨識 CLINC150 的領域（domain）時有何差異？
2. 分類器遇到訓練時沒見過的意圖（intent）時，是否仍能有效分辨領域？

CLINC150 是語音助理指令資料集：每句話標有一個 intent（例如 `timer`、`transfer`），150 個 intent 分屬 10 個 domain（例如 `utility`、`banking`），每個 domain 15 個 intent。因為每個 intent 只屬於一個 domain，本研究無法把 intent 與 domain 的影響完全分開（見第 8 節）。

## 2. 資料處理與方法

### 2.1 資料

- 使用 repository 既有清洗結果 `data/processed/clean.jsonl`，合併原始 train、val、test，不沿用原始切分。清洗規則已去除重複文字（同一文字跨 intent 出現者整組排除）。
- 檢查結果：22,491 句、10 個 domain、150 個 intent、每個 domain 15 個 intent，無空白句、無重複文字、無重複 ID、無缺失標籤，intent 與 domain 的對應與原始 `domains.json` 一致，與預期規格完全相符（`results/data_checks.json`）。
- 每個 intent 有 149 或 150 句；9 個 intent 為 149 句，各 domain 2,246–2,250 句（`tables/intent_counts.csv`、`tables/domain_counts.csv`）。

### 2.2 特徵表示

| 名稱 | 做法 | 維度 |
|---|---|---|
| TF-IDF | 每個單字一欄，權重為「詞頻 × 逆文件頻率」，每句向量長度正規化為 1；只保留至少出現在 2 句的單字（min_df=2），不刪停用詞（the、you、can 這類到處出現、本身不帶主題的功能字） | 全資料 3,411 欄（`results/clustering_features.json`）；分類時依訓練集為 2,694–2,849 欄（`tables/split_summary.csv`） |
| TF-IDF + SVD | 對 TF-IDF 做 TruncatedSVD 降到 100 維（概念類似 PCA：找出 100 個「單字的線性組合」方向，但不先把資料置中，適合稀疏矩陣），再把每句向量長度正規化為 1 | 100 |
| MiniLM | 現成的預訓練文字轉數值工具，把一句話轉成 384 個數字；本研究直接讀取既有快取，不重新計算 | 384 |

- SVD 保留的累積解釋變異量：全資料 0.391（`results/clustering_features.json`）；分類各切分 0.399–0.424（`tables/split_summary.csv`）。
- 全資料 TF-IDF 中有 28 句成為零向量（所有單字都太罕見或只有一個字母），未刪除。分類時以訓練集詞彙轉換，每次測試集有 11–38 句零向量（`tables/split_summary.csv` 的 `zero_tfidf_test`），影響見第 8 節。
- MiniLM 快取依資料 ID 重新對齊。程式檢查 ID 唯一且與資料完全一致、無 NaN/Inf，任一失敗即略過 MiniLM 並記錄原因；本次 `results/data_checks.json` 記錄為可用，每句向量長度在 1 ± 3×10⁻¹⁶ 以內。

### 2.3 資料洩漏控制

分群不涉及訓練/測試，TF-IDF 與 SVD 以全資料 fit。分類時，每個切分的 TF-IDF 詞彙、IDF 與 SVD 都只用訓練資料 fit，測試資料只做 transform；`verify.py` 以訓練資料重新 fit 後比對詞彙與 IDF 的雜湊，確認與正式實驗記錄的雜湊一致（`tables/split_summary.csv` 的 `vocabulary_sha256`），且與用全資料 fit 的結果不同（`scripts/verify.py` 檢查 6，結果在 `results/verification.json`）。

### 2.4 實驗一：K-means 分群

- K-means（k-means++ 初始化、n_init=10），k=10 與 k=150，三種特徵 × 兩種 k × 五個種子 = 30 次。
- 分群時不使用任何標籤；完成後才分別以 domain 與 intent 標籤計算 ARI 與 NMI。

### 2.5 實驗二：domain 分類

- 分類器：DummyClassifier（均勻隨機猜，作為基準）、kNN（k=5、cosine 距離）、Decision Tree（min_samples_leaf=5）。參數事先固定，不調參。
- 切法 A（已見意圖）：每個 intent 內隨機取 floor(2n/3) 句訓練、其餘測試。每次 14,991 句訓練、7,500 句測試，150 個 intent 同時出現在訓練與測試。
- 切法 B（未見意圖）：每個 domain 隨機選 10 個 intent 的所有句子訓練、其餘 5 個 intent 測試。每次 14,993–14,995 句訓練、7,496–7,498 句測試，100 個訓練 intent 與 50 個測試 intent 沒有交集（`tables/split_summary.csv`、`tables/split_b_intents.csv`）。
- 3 特徵 × 3 分類器 × 2 切法 × 5 種子 = 90 筆評估。Dummy 不使用特徵，同一切分只跑一次，在三種特徵下重複列出。

## 3. 程式環境與執行方式

- Python 3.12.13（macOS arm64）、scikit-learn 1.10.0、numpy 2.5.5、scipy 1.18.1、pandas 3.1.2、matplotlib 3.11.2，以 uv 鎖定版本（`results/run.json`）。
- 重跑全部實驗：`uv run --frozen python course-project/scripts/run_all.py`（正式執行約 299 秒，見 `results/run.json` 的 `seconds`）。測試與驗證指令見 `course-project/README.md`。

## 4. 比較條件及其理由

| 比較 | 理由 |
|---|---|
| TF-IDF vs. TF-IDF + SVD | 原始高維稀疏特徵與低維密集特徵的差異：降維是否去除雜訊，或丟失有用的單字資訊 |
| TF-IDF vs. MiniLM | 傳統單字計數特徵與現成神經文字特徵的對照 |
| k=10 vs. k=150 | 分別對應 domain 數與 intent 數，觀察兩種粒度的自然群集 |
| Dummy / kNN / Decision Tree | 隨機基準、以「相似樣本」投票的方法、以「單一特徵門檻」切分的方法 |
| 切法 A vs. 切法 B | 測試句的 intent 在訓練時看過或沒看過，衡量對未見 intent 的泛化 |

## 5. 評估方式

- 分群：ARI（調整後蘭德指數，隨機分群期望值約 0，完全一致為 1）與 NMI（標準化互資訊，0–1）。分別以 domain 與 intent 標籤計算。
- 參考值：把真實 intent 標籤當成「完美的 150 群分群」，與 domain 標籤的 ARI 為 0.113、NMI 為 0.630（`results/clustering_reference.csv`）。也就是說，即使分群與 intent 完全一致，與 domain 的 ARI 也只有約 0.11。
- NMI 會隨群集數與標籤粒度改變，因此不以 k=10 與 k=150 的 NMI 高低判斷哪個分群設定較好。例如 TF-IDF 對 domain 的 NMI 從 k=10 的 0.159 升到 k=150 的 0.431，但 ARI 幾乎不變（0.067 → 0.072）。
- 分類：Accuracy、Macro-F1（10 個 domain 的 F1 等權平均）、各 domain 的 Recall。
- 混淆矩陣為五次實驗計數加總後，每列除以該真實 domain 的總筆數。同一句子可能在不同種子的測試集中重複出現，因此加總的是五次實驗的分類紀錄，並非互不重複的樣本。

## 6. 實驗結果

### 6.1 分群（`tables/clustering_summary.csv`）

ARI，平均 ± SD：

| 特徵 | k=10 vs domain | k=10 vs intent | k=150 vs domain | k=150 vs intent |
|---|---|---|---|---|
| TF-IDF | 0.067 ± 0.018 | 0.020 ± 0.002 | 0.072 ± 0.002 | 0.248 ± 0.048 |
| TF-IDF + SVD | 0.078 ± 0.027 | 0.020 ± 0.003 | 0.065 ± 0.002 | 0.292 ± 0.005 |
| MiniLM | 0.374 ± 0.028 | 0.075 ± 0.001 | 0.114 ± 0.001 | 0.707 ± 0.005 |

NMI，平均 ± SD：

| 特徵 | k=10 vs domain | k=10 vs intent | k=150 vs domain | k=150 vs intent |
|---|---|---|---|---|
| TF-IDF | 0.159 ± 0.035 | 0.231 ± 0.014 | 0.431 ± 0.009 | 0.694 ± 0.017 |
| TF-IDF + SVD | 0.155 ± 0.049 | 0.217 ± 0.027 | 0.361 ± 0.005 | 0.618 ± 0.004 |
| MiniLM | 0.529 ± 0.019 | 0.513 ± 0.003 | 0.587 ± 0.001 | 0.898 ± 0.001 |

觀察：

- k=10 時，TF-IDF 與 TF-IDF + SVD 與 domain 的 ARI 只有 0.07–0.08，兩者差距小於一個 SD；MiniLM 為 0.374。
- k=150 時，三種特徵與 intent 的 ARI 都明顯高於 k=10 與 domain 的 ARI；MiniLM 達 0.707。MiniLM 在 k=150 與 domain 的 ARI 為 0.114，與第 5 節的階層參考值 0.113 接近。
- SVD 在 k=150 對 intent 的 ARI 較高（0.292 vs. 0.248），但 NMI 較低（0.618 vs. 0.694），兩個指標的方向不一致。

**圖：TF-IDF、k=10、種子 101 的群集組成**（`figures/contingency_tfidf_k10_seed101.png`，計數表 `tables/contingency_tfidf_k10_seed101.csv`）

![contingency](../outputs/figures/contingency_tfidf_k10_seed101.png)

此次分群中有三個群集幾乎只含單一 domain：群集 3 的 1,751 句中有 1,645 句是 `credit_cards`、群集 8 的 833 句中有 800 句是 `banking`、群集 2 的 720 句中有 694 句是 `home`。另一方面，群集 0 有 6,730 句，涵蓋全部 10 個 domain，最多的 `meta` 也只有 1,243 句。也就是說，TF-IDF 的 K-means 找到少數用字很集中的主題，其餘大部分句子被併入幾個混雜的大群集。

### 6.2 分類（`tables/classification_summary.csv`）

Macro-F1，平均 ± SD（各條件 Accuracy 與 Macro-F1 的五次平均相差都在 0.01 以內，見同一檔案；單次執行最大相差 0.015，見 `results/classification_runs.csv`）：

| 特徵 | 分類器 | 切法 A（已見意圖） | 切法 B（未見意圖） | A − B |
|---|---|---|---|---|
| — | Dummy | 0.098 ± 0.004 | 0.102 ± 0.003 | −0.004 |
| TF-IDF | kNN | 0.942 ± 0.001 | 0.485 ± 0.043 | 0.457 |
| TF-IDF | Tree | 0.792 ± 0.004 | 0.454 ± 0.035 | 0.338 |
| TF-IDF + SVD | kNN | 0.841 ± 0.003 | 0.434 ± 0.030 | 0.407 |
| TF-IDF + SVD | Tree | 0.637 ± 0.006 | 0.353 ± 0.031 | 0.284 |
| MiniLM | kNN | 0.972 ± 0.001 | 0.619 ± 0.036 | 0.353 |
| MiniLM | Tree | 0.655 ± 0.006 | 0.346 ± 0.035 | 0.309 |

**圖一：Macro-F1 比較**（`figures/macro_f1.png`，繪圖數值 `figures/macro_f1_data.csv`）

![macro-f1](../outputs/figures/macro_f1.png)

觀察：

- 所有非 Dummy 條件在兩種切法下都高於 Dummy（約 0.10，即 10 類隨機猜的水準）。切法 B 最低的條件（MiniLM + Tree，0.346）仍約為 Dummy 的 3.4 倍。
- 每個非 Dummy 的「特徵 × 分類器」組合在切法 B 都比切法 A 低 0.28–0.46。
- 非 Dummy 條件中，切法 B 的 SD（0.030–0.043）約為同條件切法 A（0.001–0.006）的 5–40 倍；以 TF-IDF + kNN 為例，五個種子的切法 B Macro-F1 介於 0.435–0.550，切法 A 介於 0.940–0.943（`results/classification_runs.csv`）。
- 在兩種切法中，kNN 都優於同特徵的 Decision Tree；SVD 降維在 kNN 與 Tree、兩種切法下都低於原始 TF-IDF。
- MiniLM + kNN 在兩種切法都最高；但 MiniLM + Tree 在切法 A（0.655）低於 TF-IDF + Tree（0.792），在切法 B 也較低（0.346 vs. 0.454）。

**各 domain 的 Recall**（`tables/recall_summary.csv`）。切法 A 的 TF-IDF + kNN 各 domain 都在 0.909（`meta`）到 0.981（`credit_cards`）之間。切法 B 差異很大，以 TF-IDF + kNN 為例：

| domain | 切法 A | 切法 B |
|---|---|---|
| banking | 0.944 | 0.609 |
| kitchen_and_dining | 0.935 | 0.573 |
| credit_cards | 0.981 | 0.569 |
| home | 0.945 | 0.566 |
| auto_and_commute | 0.976 | 0.549 |
| meta | 0.909 | 0.515 |
| small_talk | 0.928 | 0.490 |
| travel | 0.925 | 0.469 |
| work | 0.951 | 0.322 |
| utility | 0.926 | 0.226 |

在切法 B，`utility` 是全部六個非 Dummy 條件中 Recall 最低的 domain（0.153–0.273），`work` 與 `travel` 也普遍偏低。`credit_cards` 在 TF-IDF + Tree 的切法 B Recall 高達 0.890，比同特徵 kNN 的 0.569 高。

**圖二、圖三：TF-IDF + kNN 混淆矩陣**（`figures/confusion_A_tfidf_knn.png`、`figures/confusion_B_tfidf_knn.png`；計數與百分比表在 `tables/confusion_{A,B}_tfidf_knn_{counts,percent}.csv`）

![confusion A](../outputs/figures/confusion_A_tfidf_knn.png)
![confusion B](../outputs/figures/confusion_B_tfidf_knn.png)

切法 A 的對角線為 90.9%–98.1%，最大的非對角格是 `meta` → `small_talk` 的 3.5%。切法 B 的對角線降到 22.6%（`utility`）至 60.9%（`banking`），錯誤集中在幾組配對：`meta` → `small_talk` 18.2%、`utility` → `meta` 17.4%、`travel` → `utility` 16.1%、`small_talk` → `meta` 16.0%、`work` → `banking` 15.6%、`banking` → `credit_cards` 15.5%。

### 6.3 案例一：決策樹使用的單字（TF-IDF、Tree、切法 A、種子 101）

`cases/tree_tfidf_A_seed101_top_nodes.csv` 列出 depth 0–2 的 6 個有效分裂節點。depth 2 只有 3 個，因為 `activity` 右側的 23 句全為 `banking`，已是葉節點，不再分裂。每個分裂是「該單字的 TF-IDF 權重 ≤ 門檻走左側，> 門檻走右側」；權重大於門檻基本上代表句子中出現這個字。

| 深度 | 單字 | 門檻 | 節點樣本 | 右側（含此字）主要 domain | 左側（不含此字）主要 domain |
|---|---|---|---|---|---|
| 0 | card | 0.137 | 14,991 | 1,147 句：credit_cards 1,057、banking 88 | 13,844 句：前三名 auto_and_commute、kitchen_and_dining、travel 各 1,500；credit_cards 剩 443 句（1,500 − 1,057） |
| 1 | account | 0.088 | 13,844 | 576 句：banking 535、work 35 | 13,268 句 |
| 1 | activity | 0.184 | 1,147 | 23 句：全為 banking | 1,124 句：credit_cards 1,057 |
| 2 | list | 0.098 | 13,268 | 507 句：home 468 | 12,761 句 |
| 2 | direct | 0.136 | 576 | 28 句：全為 work | 548 句：banking 535 |
| 2 | fraud | 0.203 | 1,124 | 11 句：全為 banking | 1,113 句：credit_cards 1,057 |

樹的第一刀用 `card` 把大部分 `credit_cards` 句子分出來，接著用 `account` 分出 `banking`、用 `list` 分出 `home`。在含 `card` 的分支，`activity` 與 `fraud` 把含這些字的 `banking` 句子從 `credit_cards` 分開；在含 `account` 的分支，`direct` 把 28 句 `work` 分出。這些都是單一、具體的單字。上層節點主要分出的是用字集中的 domain（`credit_cards`、`banking`、`home`），與 6.1 節 K-means 找到的三個純群集是同樣的三個 domain。

### 6.4 案例二：kNN 的領域混淆（TF-IDF + kNN、切法 B）

加總五個種子後，最常見的五組錯誤配對（`cases/knn_B_top_error_pairs.csv`）：

| 排名 | 真實 → 預測 | 錯誤次數 |
|---|---|---|
| 1 | meta → small_talk | 680 |
| 2 | utility → meta | 652 |
| 3 | travel → utility | 602 |
| 4 | small_talk → meta | 597 |
| 5 | work → banking | 585 |

每組依（種子、測試 ID）取前兩個不同句子，共 10 個案例，全部來自種子 101。下表為摘要，部分近鄰原文有縮寫，完整原文與 cosine 距離見 `cases/knn_B_cases.csv`。在種子 101 中，這 10 句的真實 intent（`repeat`、`timer`、`travel_notification`、`what_can_i_ask_you`、`rollover_401k`）都屬於切法 B 的測試 intent，訓練集中沒有這些 intent（`tables/split_b_intents.csv`）。每個案例的五個近鄰多數決都與模型預測一致；程式也檢查了全部 30 次 kNN 執行（共 224,949 筆預測），`kneighbors` 多數決與 `predict` 的不一致數為 0（`tables/split_summary.csv`）。

| # | 測試句（真實 intent / domain → 預測） | 五個近鄰（intent / domain） |
|---|---|---|
| 1 | "may you say that again"（repeat / meta → small_talk） | what may i call you（what_is_your_name / small_talk）；thanks again ×2（thank_you / small_talk）；see you again soon（goodbye / small_talk）；…pto request for may 1 to may 5（pto_request / work） |
| 2 | "may you please say that again"（repeat / meta → small_talk） | remind me again please（reminder_update / home）；what may i call you；thanks again ×2；see you again soon（後四句皆 small_talk） |
| 3 | "could you set a timer"（timer / utility → meta） | could be（maybe / meta）；could you tell me my name（user_name / meta）；can you set me a reminder（reminder_update / home）；could you stop please（cancel / meta）；could you be a person（are_you_a_bot / small_talk） |
| 4 | "please begin a timer"（timer / utility → meta） | begin the coin flip now（flip_coin / utility）；please begin using the whisper voice setting（whisper_mode / meta）；兩句含 flight、boarding、begin 的航班查詢（flight_status / travel）；immediately begin using whisper mode（whisper_mode / meta） |
| 5 | "please inform my bank i'll be vacationing in the bahamas in a couple of days"（travel_notification / travel → utility） | what will the date be in 64 days（date / utility）；please inform me of the minimum payment…（min_payment / banking）；tell me what the date will be in 5 days（date / utility）；inform eric of my current location（share_location / utility）；inform me of the routing number…（routing / banking） |
| 6 | "alert my bank i'm checking out seattle for the next month"（travel_notification / travel → utility） | 三句 weather … seattle（weather / utility）；pto … next month（pto_request / work）；add my birthday to my calendar for next month…（calendar_update / home） |
| 7 | "can you tell me what you can help with"（what_can_i_ask_you / small_talk → meta） | can you tell me what a septuagenarian is（definition / utility）；can you help me with a rental car（car_rental / travel）；can you tell me what you call me（user_name / meta）；can you help me with my pin number（pin_change / banking）；can you tell me what name you have for me（user_name / meta） |
| 8 | "i would like to know what you can help with"（what_can_i_ask_you / small_talk → meta） | what would you like me to call you（what_is_your_name / small_talk）；i would like to know what my income is（income / work）；what would you like to call me（user_name / meta）；i'd like to know what to call you（what_is_your_name / small_talk）；i would like to know the name you have for me（user_name / meta） |
| 9 | "i need some help with transferring my 401k, can you help"（rollover_401k / work → banking） | i need you to help me with some math if you can（calculator / utility）；can you help me with my pin number（pin_change / banking）；can you help me with a rental car（car_rental / travel）；can you help me with some fraudulent charges on my card（report_fraud / banking）；i apprecaite the help from you（thank_you / small_talk） |
| 10 | "i want to transfer my 401k"（rollover_401k / work → banking） | how come a hold was placed on my 401k account（account_blocked / banking）；i'm afraid i've forgotten the pin for my 401k account（pin_change / banking）；三句 transfer …（transfer / banking） |

案例 4 的近鄰中 meta 與 travel 各 2 票、utility 1 票，平手時 kNN 依類別名稱排序取 `meta`。案例 8 的近鄰中 meta 與 small_talk 也各 2 票，同樣因平手規則預測為 `meta`。

## 7. 討論與可能原因

以下分為三類：**實驗直接支持**、**根據圖表或案例提出的可能原因**、**尚未驗證的推測**。

### 7.1 實驗直接支持的結論

1. 在本研究設定下，分類器在未見 intent 上的領域分類明顯較難：所有非 Dummy 組合在切法 B 的 Macro-F1 都比切法 A 低 0.28–0.46，且種子間的 SD 為切法 A 的約 5–40 倍。
2. 即使在切法 B，所有非 Dummy 組合仍明顯高於隨機猜測（0.346–0.619 vs. 約 0.10）。因此不能說分類器對未見 intent 完全沒有領域分類能力；但它在已見 intent 上的高分（0.637–0.972）大幅高估了對新 intent 的表現。
3. 在 TF-IDF 上做 100 維 SVD，在本研究的所有分類條件下都降低了 Macro-F1（kNN：A 0.942 → 0.841、B 0.485 → 0.434；Tree：A 0.792 → 0.637、B 0.454 → 0.353）。分群方面，k=10 時兩者與 domain 的 ARI 差距小於一個 SD。
4. kNN 在所有特徵與兩種切法下都優於同特徵的 Decision Tree。
5. 自然群集與 domain 的一致程度不能代表分類能力：TF-IDF 的 K-means（k=10）與 domain 的 ARI 只有 0.067，但同樣的 TF-IDF 特徵在切法 A 上以 kNN 分類可達 0.942 的 Macro-F1。

### 7.2 根據圖表或案例提出的可能原因

- **單字重疊可能是 TF-IDF kNN 錯誤的重要來源**：10 個案例（全部來自種子 101，樣本很小）中，多數近鄰與測試句共用的是常見字或句型而非主題，例如 "again"、"may"（案例 1、2）、"could you"（案例 3）、"begin"（案例 4）、"inform"、"days"（案例 5）、"can you tell me what"、"would like to know"（案例 7、8）。TF-IDF 不刪停用詞，而切法 B 的測試 intent 在訓練集中沒有同主題的句子，最相似的訓練句往往只是句型相近。不過案例 6（seattle、month）與案例 10（401k、transfer）的近鄰共用的是內容字，這 10 個案例不足以推論全部錯誤的成因。
- **具體單字能分出部分 domain**：決策樹的上層用 `card`、`account`、`list` 等字就分出 `credit_cards`、`banking`、`home`，K-means 的純群集也正好是這三個 domain。這三個 domain 的用字可能較集中，因此在分群與分類中較容易辨識；這與切法 B 中 `credit_cards` 在 TF-IDF + Tree 的 Recall 0.890 一致（`card` 在未見的 credit_cards intent 中可能仍常出現）。
- **domain 邊界本身模糊**：`meta`（操作助理本身，如 repeat、cancel）與 `small_talk`（閒聊）的句子都以「對助理說話」的形式出現，兩者在切法 A 也是最大的混淆來源（3.5%），在切法 B 互相誤判達 16–18%。`work` → `banking` 的案例（401k、transfer）顯示「薪資/退休金」與「銀行」本來就共用金融詞彙。
- **`utility` 涵蓋多種不同功能的工具型 intent**（如 timer、weather、calculator、flip_coin），切法 B 中未見的 utility intent 不容易與已見的 utility intent 共用字詞，這可能是 `utility` 在切法 B 所有條件中 Recall 最低的原因（本研究未量化 intent 間的用字相似度，見 7.3）。
- **切法 B 的大變異可能主要來自**「哪些 intent 被留作測試」：不同種子留下的測試 intent 與訓練 intent 的相似程度可能不同（本研究未量化，見 7.3）。Decision Tree 的 random_state 也隨種子改變，但切法 A 的 Tree SD 只有 0.004–0.006，kNN 則只受切分影響。
- **SVD 降分**：100 維 SVD 只保留約 40% 的變異量，且解釋變異量不等於分類資訊；決策樹在 SVD 後必須以多個單字的線性組合切分，可能失去 `card`、`account` 這種單一關鍵字的明確門檻。
- **MiniLM**：MiniLM + kNN 兩種切法都最高，MiniLM 的 K-means 也最接近 intent 與 domain 結構，可能表示其向量中的「距離」較能反映句子的意思相近；但 MiniLM + Tree 低於 TF-IDF + Tree，可能是因為 MiniLM 的單一維度不像單字那樣有明確意義，軸平行的門檻切分不易利用。

### 7.3 尚未驗證的推測

- 刪除停用詞或改用其他權重，可能減少 TF-IDF kNN 在切法 B 的句型式錯誤；本研究未測試。
- `utility`、`work` 在切法 B 表現差，可能與各 intent 的用字差異大小有關；本研究未量化 intent 間的用字相似度。
- MiniLM 優於 TF-IDF 並不代表其每個維度都具有更好的語意表達能力，本研究只觀察到在 kNN 與 K-means 上的整體效果。
- 若各分類器經過調參，相對排序可能改變。

## 8. 研究限制

- 只使用一份英文短句資料集（CLINC150），不具跨資料集泛化的直接證據。
- domain 與 intent 為資料集作者人工定義的標籤，domain 的劃分方式（例如 `meta` 與 `small_talk`）本身會影響結果。
- 每個 intent 只屬於一個 domain，intent 與 domain 的影響無法完全解耦。
- 切法 B 評估的是「未見意圖下的領域分類能力」，並非完全獨立於 intent 的領域語意辨識能力；測試 intent 與訓練 intent 的相似程度也隨種子而異。
- 分類器參數固定、未調參，比較結果不代表各分類器最佳化後的效能上限。
- 每個條件只有五個種子；本研究報告平均與 SD，未做統計檢定。
- kNN 中有部分測試句的第 5 與第 6 近鄰距離完全相同（例如 thanks again 與 thanks again! 的 TF-IDF 向量相同），此時取哪一個近鄰取決於訓練資料順序與 sklearn 實作。本研究在同一環境下重跑結果完全一致，但改變資料順序或套件版本可能改變少數預測（`verification/independent_knn_results.json` 的 `boundary_distance_ties`）。極端情況是測試句在訓練詞彙下為零向量：它與所有訓練句的 cosine 距離都是 1，五個近鄰由排序決定，因此同一次實驗中這些句子（全部 10 次共 220 句）都被 TF-IDF 與 TF-IDF + SVD 的 kNN 預測成同一個 domain（`results/verification.json` 的 `zero_tfidf_test_diagnostics`）。這些句子占測試紀錄不到 0.3%。
- MiniLM 僅作為現成特徵對照，結論不推論至其他神經模型。
- 正式設計凍結前，曾使用原始 train 部分及種子 0、1 做過小規模探索性試跑並看過近似結果；正式實驗改用種子 101–105，但本研究並非完全未看過資料的確認性研究。
