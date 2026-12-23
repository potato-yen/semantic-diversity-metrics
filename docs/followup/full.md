# CLINC150 全量 FP32 編碼

使用 [P2 試跑](p2.md) 的 NVIDIA L4 和鎖定環境，依 [研究規格](protocol.md) 的順序處理 22,491 句。此次用 Colab CLI 上傳 commit `2c6f454` 的 Git 快照，未傳輸本機資料。從已發布版本重跑時，在同一型號 Colab GPU 的乾淨 checkout 根目錄執行以下命令。需有 uv 0.14.0 和與試跑相同的 Python 3.12.3。若環境不同程式將停止。

```sh
(
  set -e
  git checkout --detach 2c6f454
  uv sync --frozen --python 3.12.3
  for model in minilm bge qwen06b qwen4b; do
    .venv/bin/python -m diversity.followup.full --model "$model" --output /content/full
  done
)
```

同一執行階段中斷後可重跑同一命令。每模型每塊 32 句，最後一塊 27 句。已完成的塊有雜湊紀錄，組裝後逐塊對照。每模型下載 row_ids.json、vectors.npy 和 run.json 至本機 data/followup/clinc150-fp32 下的同名目錄，使用相同 ID 順序。保留遠端執行紀錄並在下載核對後釋放 GPU。原始語料、模型權重、向量與 CLI 工作階段日誌不提交。

## 本機核對

從含結果的 checkout 執行。未持有向量也能查驗已提交紀錄。

```sh
(cd outputs/followup/full && shasum -a 256 -c SHA256SUMS && cat summary.csv)
```

持有原快取可再執行下列命令，依照固定來源重建 ID，並用提交的雜湊驗證下載檔。重做推論的執行時間和環境紀錄另存，不能覆蓋本次下載檔。

```sh
uv run --frozen python - <<'PY'
from pathlib import Path
from diversity.data import read_json
from diversity.followup.full import MODELS, load_corpus, ordered_ids, verify_model
ids = ordered_ids(load_corpus())
runs = read_json(Path("outputs/followup/full/run.json"))["runs"]
for key, config in MODELS.items():
    directory = Path("data/followup/clinc150-fp32") / key
    assert read_json(directory / "run.json") == runs[key]
    values = verify_model(directory, ids, config["dimension"])
    print(key, values.shape, runs[key]["vectors_sha256"])
PY
```

## 核對公開摘要

將四份下載的 run.json 依模型鍵彙入公開 run.json 的 runs 欄。下列命令從已提交的每塊時間和每次程序的記憶體紀錄核對摘要，無需向量。

```sh
uv run --frozen python - <<'PY'
import csv, json
from pathlib import Path
root = Path('outputs/followup/full')
runs = json.loads((root/'run.json').read_text())['runs']
rows = list(csv.DictReader((root/'summary.csv').open()))
assert [row['model'] for row in rows] == list(runs)
for row in rows:
    r = runs[row['model']]
    blocks = list(r['blocks'].values())
    n = sum(b['rows'] for b in blocks)
    seconds = sum(b['inference_seconds'] for b in blocks)
    peak = max(s['gpu_peak_allocated_bytes'] for s in r['sessions'])
    assert len(blocks) == 703 and n == 22491
    assert row['vectors_sha256'] == r['vectors_sha256']
    assert row['inference_seconds'] == f'{seconds:.3f}'
    assert row['rows_per_second'] == f'{n/seconds:.2f}'
    assert row['peak_GiB'] == f'{peak/2**30:.3f}'
    print(row)
PY
```

在產生全量紀錄的程式版本、尚無輸出目錄且已放置下載快取時，執行 `uv run --frozen python -m diversity.followup.full_summary` 重新核對每塊並產生摘要。
