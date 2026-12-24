# Step 1 獨立核對

Claude Opus 5.6 實作抽樣與計分。GPT-6.3 Astra 統籌規格、整合、提交清單並執行正式計分，之後由 Claude Opus 5.6 接手統籌，負責結果提交、分析與文件。GPT-6.2 Sol 隔離撰寫七項單元測試，並另寫一套算法重算。Gemini 4 Neon 獨立重現。接手的統籌與實作者是同一型號，因此獨立性以 Sol 和 Gemini 的核對為準。

2026-12-24 使用 macOS 27.3 arm64、Python 3.12.13、uv 0.14.0、NumPy 2.5.5。規格 59c6670、程式 06a4c77、清單 33682e2、結果 5219e1c 依序提交，計分在清單提交後才開始。

## 乾淨副本重現

重現者用 git clone --no-local 建立三份副本，依[實驗文件](../step1.md)執行。

- **5219e1c**，沒有任何向量快取。發布檔雜湊、62 項測試與 verify 全部通過。
- **06a4c77**，執行 sample。兩份 JSONL 逐位元相同。
- **33682e2**，只連結四份 FP32 快取，重新下載語料後執行 score 與 verify。五份 CSV 逐位元相同，12 個快取檔執行前後雜湊未變。

run.json 只有開始時間、耗時與記憶體峰值不同，抽樣版 3 欄、計分版 10 欄，連帶影響各自 SHA256SUMS 的 run.json 一行。重現者指出原步驟未寫 commit、快取路徑、下載需求與預期差異，已補入實驗文件。

[原始命令、環境、輸出與退出碼](step1-raw.txt) SHA-256 為 `091a5988225783e22eb5be6f837bc95371f61b53aed6ba4b04ec082835d8eaca`。其中兩段逐欄比對的內嵌 Python 命令只記代稱，未保留程式全文。同一結論另有紀錄中的 cmp 與 SHA-256 佐證。

## 獨立算法

Sol 只讀規格、實驗文件、清單、語料與向量，沒有匯入或閱讀 diversity 與 tests。自己的分數和統計表全部算完並存檔後，才讀取已提交的結果。特徵值改由合併複本後的矩陣求得，與原實作路徑不同。

| 項目 | 比對範圍 | 結果 |
|---|---|---|
| 替換清單 | 270,000 個排列位置、810,000 個來源位置 | 全部相同，結構條件成立 |
| 分數 | 20,000 列、七欄共 140,000 個值 | 全部在容差內，最大絕對差 3.0 × 10⁻¹² |
| 方向 | P1 90,000 對、P2 60,000 對 | 全部相同 |
| 統計表 | p1、p1_pooled、p2、e4 | 計數相同，其餘數值全部在容差內 |

統計表以 Sol 自算的分數和已提交的分數各算一次，兩次都吻合。沒有任何配對落在容差界線的 ±1% 內。

原始報告列出三種欄位寫法差異，不影響數值。p1 的 identical_to_uniform 在發布版是布林值，Sol 記為 100 對，因此報告顯示 50 列不符，對應的格子完全相同。p2 的 reason 有 50 列、e4 的 kappa_reason 有 14 列，只差空格與底線。

```sh
python docs/followup/verification/step1_independent.py \
  --corpus data/processed/clean.jsonl \
  --cache data/followup/clinc150-fp32 \
  --step1 outputs/followup/step1
```

語料檔由 `python -m diversity.data` 產生，腳本會核對雜湊。[腳本](step1_independent.py) SHA-256 為 `3dfcd2d2b742f1c2795e14d72ab54f904a1ca4c25b61d99f1fafcd2f06d9b895`，[原始報告](step1-independent-raw.txt)為 `9ff3cb69afd4b3600e11c2e11d780a1d26ebd82fe275cea567ee30e6abf95e29`。

## 未涵蓋

- Sol 核對基底的配額、標籤與種子欄位，沒有另寫基底抽樣。抽樣重現依賴 sample 與 verify 重播原模組。
- 全部核對在同一台機器、同一套件版本進行，沒有測試其他平台。
- 四份向量沿用已核對的全量快取，本步沒有重新編碼。
