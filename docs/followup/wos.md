# E8 WOS-46985 可用篇數與子領域名額

依[研究規格](protocol.md)的 E8，從官方檔核對步驟 2 可用的摘要篇數與子領域名額。只過濾與計數，不抽樣、不計分，也不使用亂數。

## 來源

- 資料：[Mendeley Data 第 6 版](https://doi.org/10.17632/9rw3vkcfy4.6)。下載的外層壓縮檔內含 `WebOfScience.zip`，使用其中 `WOS46985/` 的 `X.txt`、`Y.txt`、`YL1.txt`、`YL2.txt`。
- 授權：Licence 欄為 CC BY 4.0，Description 另附 MIT 式條款。引用 [HDLTex](https://doi.org/10.1109/ICMLA.2017.0-134)。
- Tokenizer：`sentence-transformers/all-MiniLM-L6-v2` 固定版本 `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` 的 `tokenizer.json`。

| `data/followup/wos/` 的檔案 | SHA-256 |
| --- | --- |
| `WebOfScience.zip` | `b787d484bff88b0dcdb3fa291d06ec9d2f025dc2a67ce1045d0c688cd96ccf8a` |
| `tokenizer.json` | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |

缺檔時自動下載。不論是否剛下載，雜湊不符即停止。摘要原文只留在 `data/`，不寫入結果。

## 過濾規則

1. **重複：** 統一空白、轉小寫後，全體依原順序只保留首次出現的列。首次出現的列若因標籤或長度被排除，後面的複本也不遞補。
2. **標籤矛盾：** `YL1`、`YL2` 須各自等於該 `Y` 在全部 46,985 列中的眾數，同票取較小值。只排除少數標籤的列，不排除整個子領域。
3. **長度：** 正規化文字以 MiniLM tokenizer 計算，不截斷，含特殊符號不超過 256 tokens。

子領域的可用篇數達 70 篇（60 驗證、10 校準）才算合格。步驟 2 每個領域抽兩個子領域，因此也核對各領域是否至少有兩個合格。

## 執行

在專案根目錄執行，只需 CPU。程式須先提交，已追蹤的檔案不得有未提交的變更。結果資料夾已存在時會停止，不覆寫。

```sh
uv run --frozen python -m diversity.followup.wos
```

## 不需原文的驗證

```sh
uv run --frozen python -m diversity.followup.wos --verify
```

此指令只讀 `outputs/followup/E8/`，核對 `SHA256SUMS`、輸入雜湊與設定，再從 `rows.csv` 重算全部表格與摘要。成功時最後一行如下，狀態碼為 0，任何不符都會報錯並以非 0 狀態碼結束。

```text
Verified 46985 text-free rows and 3 tables
```

它無法檢查 `rows.csv` 的 token 數與重複關係是否忠於原文，這需要重新執行完整計算。

## 檔案

| `outputs/followup/E8/` 的檔案 | 內容 |
| --- | --- |
| `rows.csv` | 每篇的零起始列號、三種標籤、token 數，以及相同正規化文字首次出現的列號 `first_row` |
| `exclusions.csv` | 依上述順序的排除統計。`matching` 是符合該原因的全部列數，可重疊；`removed` 是前面步驟後才移除的列數 |
| `subdomains.csv` | 134 個子領域的總列數、各排除原因列數（可重疊）、可用篇數與是否合格 |
| `domains.csv` | 7 個領域的子領域數、可用篇數、合格子領域數，以及是否至少有兩個合格 |
| `run.json` | commit、指令、種子、環境、輸入雜湊、設定、摘要、耗時與峰值記憶體 |
| `SHA256SUMS` | 以上檔案的雜湊 |

各表的領域與子領域標籤取該 `Y` 的眾數。

## 與探索結果的比較

探索時使用 Hugging Face 副本，得到 20,917 篇可用、170 列標籤矛盾、95 個合格子領域，每個領域至少 9 個合格。程式把這四個數字與官方檔的結果並列於 `run.json` 的 `summary`，不一致時印出警告並照實保存，不調整規則。

> **補充（2026-12-26，審計後加入）。** 去重只比對空白正規化並轉小寫後完全相同的文字，這是規格的定義。合格的 20,917 篇中，`wos-17676` 與 `wos-17677` 只差兩處括號前的空格（`questionnaire(af-5)` 與 `questionnaire (af-5)`，以及 `difficulties(soc)` 與 `difficulties (soc)`），因此兩篇都保留。審計報告這兩篇在 TF-IDF 與 BGE 的距離為 0，Qwen 模型因斷詞不同而有極小距離。兩篇同時被抽進同一基底的機率很小，本研究不重新清洗，也不改動既有清單與輸出。它說明真實語料中存在這種近似重複，而本研究只測完全相同的複本。
