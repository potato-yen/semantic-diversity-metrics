# CLINC150 新基底實驗

設計與種子見[事前規格](protocol.md)。本步描述同一份 CLINC150 語料內，完全重複如何影響五種分數。沒有跨資料集預測，也沒有事先設定的成敗門檻。

## 配對與分母

兩個規模各 100 個乾淨基底。每個基底有三個比例，各有均勻、三來源與單來源三版。合計 200 個乾淨子集與 1,800 個污染子集。五種表示各自保留原始與去均值版本，每版五個分數，預期共 100,000 個分數。四個神經模型沿用[全量 FP32 編碼](full.md)，以 ID 對齊。TF-IDF 在全部 22,491 句上擬合一次，詞頻包含受評文字。去均值只用於診斷。

- P1 比較污染版與乾淨版。每種表示、處理方式與分數有 1,800 對，其中均勻版 600 對。降幅為乾淨減污染，負且超過容差才算反轉。
- P2 固定總數、獨特句集合、意圖分布與移除位置。每種表示、處理方式與分數有 600 對單來源比較、500 對有效三來源比較。另 100 對三來源在 n=300、10% 時與均勻版完全相同，保留作零差核對。集中減均勻為正且超過以均勻版為準的容差，表示集中版分數較高。判準將每句不同文字視為一類。
- E4 比較平均成對距離與 Vendi q=∞ 的上升指示，持平算未上升。一致率受兩者各自的上升率影響，並列 κ 和相對變化的 Spearman 相關。共同方向比值只供描述。

95% 區間以乾淨基底為重抽單位，保留同一基底的配對。不同基底可能含有相同句子。區間只描述在這份語料內重抽的不確定性。既有清單的新舊編碼對照見[課程附錄](course.md)，兩條流程裝置與批次等條件也有差異。

## 重現

在專案根目錄啟用鎖定環境，備妥[課程流程](course.md)所用的 CLINC150 原始檔。已發布結果可直接核對，不需要 GPU 或向量快取。

```sh
uv sync --locked
source .venv/bin/activate
python -m unittest discover -s tests -p test_step1.py
python -m diversity.followup.step1 verify
```

完整重跑請用兩份乾淨的本機 clone，各自將 data 指向唯讀輸入，沿用同一鎖定環境。第一份切到抽樣程式提交，執行 `python -m diversity.followup.step1 sample`，比對兩份 JSONL 的 SHA-256。第二份切到清單提交，備妥四份全量快取後執行 `python -m diversity.followup.step1 score`，再執行 `python -m diversity.followup.step1 verify`。已有輸出的階段拒絕覆寫。逐檔對照發布版，時間與記憶體另列，浮點依規格容差核對。

[基底清單](../../outputs/followup/step1/samples/bases.jsonl)依 t 排列。[替換清單](../../outputs/followup/step1/samples/variants.jsonl)每行記一個基底與比例，sources 的第 i 項指向乾淨基底的來源位置，從 0 起算。與 i 不同即為替換。[分數表](../../outputs/followup/step1/results/scores.csv)以表示、處理方式、t、比例與版本定位，乾淨版比例為 0。
