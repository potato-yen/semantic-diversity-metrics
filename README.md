# Semantic Diversity Metrics

使用 CLINC150 的控制子集，比較 TF-IDF、MiniLM 及三種多樣性指標對意圖豐富度、領域廣度與完全重複的反應。研究條件見[企劃書](docs/proposal.md)。

## 環境與重現 Pilot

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
