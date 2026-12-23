# full 獨立核對

Claude Opus 5.6 實作編碼與計分，GPT-6.2 Sol 依規格編寫獨立測試，GPT-6.3 Astra 統籌、彙整全量紀錄並將課程測試改為 unittest，Gemini 4 Neon 獨立重現。

2026-12-23 使用 macOS 27.3 arm64、Python 3.12.13、uv 0.14.0、NumPy 2.5.5。重現者用 git clone --no-local 建立兩份乾淨副本。第一份在 3e175d4 核對發布檔和 42 項測試。第二份在 ffbc7df 連結唯讀快取、重新下載語料，按 full_summary、course、e9 的順序執行至本工作包。兩版本的 diversity 與 tests 沒有差異。

```sh
uv run --frozen python -m diversity.followup.full_summary
(cd outputs/followup/full && shasum -a 256 -c SHA256SUMS)
```

四個模型各 22,491 句、703 塊，共 2,812 塊。逐塊核對後，摘要、執行紀錄及校驗清單均與提交版逐位元相同。無向量核對也從各塊紀錄算出相同摘要。此次沿用下載的 L4 快取，未重新執行 GPU 推論。

[原始命令、環境、輸出、退出碼及逐檔差異](full-course-E9-raw.txt)由三包共用。SHA-256 為 `f796a64f0438a914d2c7d60c52865a03a360686235bda8d7aa7af6746a193572`。
