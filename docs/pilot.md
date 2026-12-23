# CLINC150 Pilot 紀錄

> 本頁保留 [v1-fp16](https://github.com/potato-yen/semantic-diversity-metrics/tree/v1-fp16) 的歷史紀錄。主要結果請見 [FP32 重算](followup/course.md)。

依[研究企劃書](proposal.md)執行 A、B、C 共 13 個條件，每個條件重複 3 次，共 39 個 300 筆子集及 234 筆指標分數。Pilot 使用種子 1000–1038，正式實驗預留自 2000 起的種子範圍，待研究者確認設定後才執行。

## 資料可用性

- CLINC150 原始專案的固定版本為 `828f8093932c8fe6ca7936c3d2e52903b1c523de`。範圍內原始語句共 22,500 筆，來自訓練、驗證及測試切分的 15,000、3,000、4,500 筆。另有 1,200 筆範圍外資料排除。
- 10 個領域原各 2,250 筆，150 個意圖原各 150 筆。缺失及空白語句均為 0。正規化後以空白切分的長度為 1–28 詞，中位數 8 詞。
- 全域去重移除 4 組跨意圖衝突的 8 筆資料，另移除 1 筆同意圖複本。保留規則依訓練、驗證、測試及各切分內的原始列序取第一筆。
- TF-IDF 和 MiniLM 資格檢查額外排除 0 筆。共同母體有 22,491 筆，每個意圖 149–150 筆，全部達到 30 筆門檻。TF-IDF 為 6,192 維，沿用 scikit-learn 預設的 word token pattern，排除單字元 token。MiniLM 為 384 維，以 CPU、4 個 PyTorch 執行緒和 batch size 64 進行推論，並以 Float64 完成 L2 正規化。

## 驗證

- 13 項單元測試通過，涵蓋清洗與來源追溯、共同向量資格、已知答案的人工向量、Vendi 特徵值及配對方向容差、Spearman、Cliff’s delta 和抽樣與污染條件。
- 另以原始資料獨立核對 22,500 筆清洗決策，以及全部 39 份子集的樣本資格與領域及意圖分布。C 的重複率為 0%、10%、30%、50%，獨立語句數分別為 300、270、210、150。每份污染清單均可從配對基底和替換紀錄重建，每個來源最多額外複製一次。
- 核對兩種表示的全部 78 個 Gram 矩陣。`K/n` 的最小特徵值為 −2.54 × 10⁻¹⁷，對角線與 1 的最大誤差為 1.33 × 10⁻¹⁵，對稱誤差為 0。以 SciPy 餘弦距離及 NumPy 特徵值另行重算一個 A 子集與一個 C 50% 子集的兩種表示、三種指標，12 筆分數均在數值容差內一致。
- 使用相同向量快取重跑 Pilot，抽樣清單、原始分數及五份衍生統計 CSV 均逐位元一致。核對 54 筆 C 原始配對差值。 使用已下載模型離線重建向量快取，五個快取檔案的 SHA-256 全數一致。

## 運算成本

在 Apple M1、16 GiB 記憶體、Python 3.12.13 上量測。

| 步驟 | 實測牆鐘時間 | 尖峰常駐記憶體 |
| --- | ---: | ---: |
| 首次向量化及建立快取，含程序啟動及取得模型 | 98.50 秒 | 829 MiB |
| MiniLM 推論，已載入模型 | 14.34 秒 | |
| 使用已下載模型離線重建向量快取 | 16.82 秒 | |
| 有向量快取的 Pilot，含程序啟動 | 1.57 秒 | 247 MiB |
| Pilot 純子集抽樣及評估 | 0.414 秒 | |

向量快取約 72 MiB，模型快取約 103 MiB，Pilot 輸出約 960 KiB。以相同硬體、子集大小和快取估算，正式實驗的 390 個子集約需 4 秒純抽樣及評估，另有程式啟動、讀取、寫檔和統計成本。正式實驗用時仍待實測。

## Pilot 觀察

C 實驗中，兩種表示的 Mean Nearest Neighbor Distance 和 Vendi Score 各在 9 組污染配對全數下降。Mean Pairwise Cosine Distance 的 TF-IDF 有 7 組下降、2 組上升，MiniLM 有 6 組下降、3 組上升。這些觀察來自每個條件 3 次重複，保留供正式實驗對照。

## 重現

依 [README](../README.md) 建立環境後執行下列指令。預期 13 項測試通過，兩次 Pilot 均輸出 39 個子集及 234 筆原始分數，`cmp` 無輸出並回傳 0。

```sh
python -m unittest discover -s tests -v
python -m diversity.pilot --output outputs/pilot-check
cmp outputs/pilot/samples.jsonl outputs/pilot-check/samples.jsonl
cmp outputs/pilot/scores.csv outputs/pilot-check/scores.csv
```

來源版本、向量快取雜湊、環境與計時見 `outputs/pilot/run.json`。清洗與樣本資格紀錄見 `data/processed/eda.json`、`data/processed/cleaning_audit.jsonl` 和 `data/vectors/manifest.json`。分數、污染配對和統計表均位於 `outputs/pilot/`。
