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

## 重現正式實驗

完成上述環境與向量快取後執行下列指令。正式設定為每個條件 30 次，結果、抽樣紀錄、統計表和圖表會存至 `outputs/formal/`。重跑可加上 `--output outputs/formal-repeat` 指定另一個輸出路徑。

```sh
python -m diversity.formal
```

## 模型與樣本規模補充實驗

補充實驗沿用正式的 300 筆子集及其既有分數，另抽樣 600 筆子集。依上方指令完成環境、資料取得與原始向量快取後，執行下列指令。

```sh
python -m diversity.extension
```

第一次執行會取得 BGE 與 Qwen3 權重、試跑後分模型建立可續跑的向量快取。進度、結果與比較圖表在 `outputs/extension/`，模型向量快取在 `data/extension-vectors/`。設定與實測結果見[補充實驗紀錄](docs/extension.md)。
