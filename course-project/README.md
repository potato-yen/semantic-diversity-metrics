# CLINC150 領域辨識與特徵分析（資料探勘期末專題）

以 CLINC150 的 22,491 句英文短句，比較三種特徵表示（TF-IDF、TF-IDF + TruncatedSVD、現成 MiniLM 向量）在 K-means 分群與 domain 分類（Dummy、kNN、Decision Tree）上的效果，並以「一般隨機切分」與「未見意圖切分」觀察分類器對未見 intent 的泛化。設計見 [docs/design.md](docs/design.md)，結果與討論見 [docs/findings.md](docs/findings.md)。

## 環境

- Python 3.12，依賴由 repository 根目錄的 `pyproject.toml` 與 `uv.lock` 鎖定（numpy、scipy、scikit-learn、pandas、matplotlib）；本專題不新增套件。
- 所有指令都在 repository 根目錄以 `uv run --frozen` 執行（第一次執行前可先 `uv sync --frozen`）。

## 資料與特徵快取

- `data/processed/clean.jsonl`：清洗後的 CLINC150。若不存在，執行 `uv run --frozen python -m diversity.data`（會下載並以 SHA-256 核對官方檔案）。
- `data/followup/clinc150-fp32/minilm/vectors.npy` 與 `row_ids.json`：既有的 MiniLM 向量快取（22,491 × 384）。本專題只讀取，不重新編碼；若快取缺失或核對失敗，程式會略過 MiniLM 並在 `outputs/results/data_checks.json` 記錄原因。

## 重跑全部實驗

```bash
uv run --frozen python course-project/scripts/run_all.py
```

約 5 分鐘（8 核心 CPU）。會覆寫 `course-project/outputs/`。

## 測試與驗證

```bash
uv run --frozen python -m unittest discover -s course-project/tests      # 單元測試
uv run --frozen python course-project/scripts/verify.py                  # 檢查正式輸出（含重跑代表性實驗）
uv run --frozen python course-project/verification/independent_knn.py    # 獨立重算 TF-IDF + kNN
uv run --frozen python course-project/verification/findings_checks.py    # 獨立核對案例與報告數字（只輸出到終端）
```

`verify.py` 會覆寫 `outputs/results/verification.json`（約 10–15 分鐘），`independent_knn.py` 會覆寫 `verification/independent_knn_results.json`；兩者內容不含時間戳記，重跑結果應與提交版本相同。

## 目錄

```
course-project/
├── scripts/          common.py（設定、資料檢查、MiniLM 對齊）、features.py、splits.py、
│                     experiments.py（K-means、分類、決策樹節點）、report.py（彙整、圖、案例）、
│                     run_all.py（一行重跑）、verify.py（輸出檢查）
├── tests/            單元測試（合成資料）
├── verification/     獨立重算 TF-IDF + kNN 與核對報告數字的程式及結果
├── docs/             design.md（凍結設計）、findings.md（書面報告）
└── outputs/
    ├── splits/       {A,B}_seed{101..105}.csv.gz：每列 id、intent、domain、part（train/test）
    ├── results/      run.json（設定、版本、資料雜湊）、data_checks.json、verification.json、
    │                 clustering_runs.csv、cluster_assignments.csv.gz、clustering_reference.csv、
    │                 clustering_features.json（全資料 TF-IDF 維度、零向量數、SVD 解釋變異量）、
    │                 classification_runs.csv、classification_recall.csv、confusion_counts.csv、
    │                 predictions/（每次測試預測）、neighbors/（TF-IDF + kNN 的五個近鄰）
    ├── tables/       資料統計、切分摘要、分群與分類彙整（平均與樣本標準差）、混淆矩陣、contingency
    ├── figures/      contingency heatmap、Macro-F1 比較圖、切法 A/B 混淆矩陣（含繪圖資料 CSV）
    └── cases/        決策樹前三層節點、kNN 最常見錯誤配對與案例
```
