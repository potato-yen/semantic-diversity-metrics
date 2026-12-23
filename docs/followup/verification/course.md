# course 獨立核對

Claude Opus 5.6 實作編碼與計分，GPT-6.2 Sol 依規格編寫獨立測試，GPT-6.3 Astra 統籌、彙整全量紀錄並將課程測試改為 unittest，Gemini 4 Neon 獨立重現。

2026-12-23 使用 macOS 27.3 arm64、Python 3.12.13、uv 0.14.0、NumPy 2.5.5。重現者用 git clone --no-local 建立兩份乾淨副本。第一份在 3e175d4 核對發布檔和 42 項測試。第二份在 ffbc7df 連結唯讀快取、重新下載語料，按 full_summary、course、e9 的順序執行至本工作包。兩版本的 diversity 與 tests 沒有差異。

```sh
uv run --frozen python -m diversity.followup.course
(cd outputs/followup/course && shasum -a 256 -c SHA256SUMS)
```

780 份子集共 11,700 個分數，13 份 CSV 逐位元相同。未提供快取時，--verify 重建 12 張表。--tfidf-only 另從原始資料重建 2,340 個分數及五張表，與凍結及 FP32 兩版相符。執行版本、開始時間、耗時和記憶體峰值不同，只有 run.json 與其校驗值受影響。

[原始命令、環境、輸出、退出碼及逐檔差異](full-course-E9-raw.txt)由三包共用。SHA-256 為 `f796a64f0438a914d2c7d60c52865a03a360686235bda8d7aa7af6746a193572`。
