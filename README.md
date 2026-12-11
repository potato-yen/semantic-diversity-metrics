# Semantic Diversity Metrics

使用 CLINC150 的控制子集，比較文字表示與三種多樣性指標對意圖豐富度、領域廣度與完全重複的反應。所有實驗均已完成，研究範圍已凍結。研究條件見[企劃書](docs/proposal.md)。

## 最終整合結果

[`outputs/extension-4b/`](outputs/extension-4b/) 收錄 **TF-IDF、MiniLM、BGE、Qwen3-0.6B、Qwen3-4B** 五種文字表示在 n=300 及 n=600 的完整結果。每種規模有 13 個條件，各重複 30 次，共 780 份子集與 11,700 筆原始分數。

依企劃書完成的[原始正式實驗](docs/formal.md)包含 n=300 的 TF-IDF 與 MiniLM。後續[補充實驗](docs/extension.md)沿用這 390 份子集及其原始分數，另以獨立種子抽取 n=600 的 390 份子集，再加入 BGE 和兩個 Qwen3 版本。原始正式結果保存在 [`outputs/formal/`](outputs/formal/)。

| 內容 | GitHub 檔案 |
| --- | --- |
| 原始分數與完整抽樣紀錄 | [scores.csv](outputs/extension-4b/scores.csv) · [samples.jsonl](outputs/extension-4b/samples.jsonl) |
| 條件統計 | [平均值與樣本標準差](outputs/extension-4b/summary.csv) · [Spearman](outputs/extension-4b/spearman.csv) · [Cliff’s delta](outputs/extension-4b/cliffs_delta.csv) |
| C 實驗的配對結果 | [配對差值](outputs/extension-4b/paired_differences.csv) · [配對摘要](outputs/extension-4b/paired_summary.csv) |
| 圖表 | [完整圖表索引](docs/extension.md#表格與圖檔) · [n=300](outputs/extension-4b/figures/n300/) · [n=600](outputs/extension-4b/figures/n600/) · [Spearman 比較圖](outputs/extension-4b/figures/spearman_comparison.pdf) |
| 執行環境與驗證 | [執行設定](outputs/extension-4b/run.json) · [Homelab 環境紀錄](outputs/extension-4b/homelab/) · [驗證報告](outputs/extension-4b/verification.json) · [獨立驗證](outputs/extension-4b/independent_verification.json) · [SHA-256 校驗清單](outputs/extension-4b/SHA256SUMS) |

可從 checkout 驗證發布檔案。

```sh
(cd outputs/extension-4b && shasum -a 256 -c SHA256SUMS)
```

## 歷史實驗重現指令

以下指令供本機重現各階段。查閱或驗證上方的發布結果可直接使用 Git checkout。

### 環境與 Pilot

```sh
uv sync --locked
source .venv/bin/activate
python -m diversity.data
python -m diversity.vectors
python -m unittest discover -s tests -v
python -m diversity.pilot
```

第一次執行會下載 CLINC150 與 MiniLM。資料來源、清洗紀錄及抽樣母體分別存於 `data/raw/`、`data/processed/` 與 `data/vectors/`。Pilot 輸出位於 `outputs/pilot/`。向量快取可供重跑直接使用。

```sh
python -m diversity.pilot --output outputs/pilot-repeat
```

### 正式實驗

完成上述環境與向量快取後執行下列指令。正式設定為每個條件 30 次，結果、抽樣紀錄、統計表和圖表會存至 `outputs/formal/`。重跑可加上 `--output outputs/formal-repeat` 指定另一個輸出路徑。

```sh
python -m diversity.formal
```

### 模型與樣本規模補充實驗

補充實驗沿用正式的 300 筆子集及其既有分數，另抽樣 600 筆子集。依上方指令完成環境、資料取得與原始向量快取後，執行下列指令。

```sh
python -m diversity.extension
```

第一次執行會取得 BGE 與 Qwen3 權重、試跑後分模型建立可續跑的向量快取。此指令對應補充實驗初版，結果保存在本機 `outputs/extension/`。最終整合程序使用這份初版輸出與本機保存的 Homelab 4B 快取，詳見[補充實驗紀錄](docs/extension.md)。
