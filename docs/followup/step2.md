# WOS 跨資料集預測

設計、種子與公式見[事前規格](protocol.md#step-2-執行定案2026-12-24)。本步只用每份基底的 100 篇校準摘要，預測另外 600 篇在完全重複後的反轉率，再與事先固定的 CLINC150 平均比較。

> **目前完成到預測（第 1 至 5 階段）。** 預測只用校準摘要，於 07cf074 提交。沒有計算任何驗證距離或分數，還不能對公式的準確度下任何結論。計分程式自 d71c9d7 起凍結。[核對紀錄](verification/step2.md)

## 階段

每一階段提交後才進下一階段。程式會核對前一階段的檔案已提交且未變更，已有輸出時拒絕覆寫。

| 順序 | 內容 | 指令 | 輸出 |
|---:|---|---|---|
| 1 | CLINC150 固定基準 | `step2 baseline` | `baseline/` |
| 2 | WOS 清單與切分 | `step2 sample` | `wos-samples/` |
| 3 | 在 L4 編碼 20,917 篇 | `wos_encode run` | 只存本機 |
| 4 | 核對快取並發布編碼紀錄 | `wos_encode summary` | `encoding/` |
| 5 | 預測 | `step2_predict predict` | `predictions/` |
| 6 | 研究者 push 並確認預測 | | |
| 7 | 驗證計分與主要比較 | `step2_score score --confirmed` | `results/` |

指令都以 `python -m diversity.followup.` 開頭，輸出在 `outputs/followup/step2/`。第 7 階段須在研究者 push 並確認預測後另行授權。

## 固定基準與清單

- **固定基準。** 從 CLINC150 另抽 100 份基底，每份 5 個領域、各 2 個意圖、每意圖 60 句。每份基底在 10、30、50% 各模擬 10,000 次均勻替換，取五種表示的平均成對距離反轉率。[`baseline.csv`](../../outputs/followup/step2/baseline/baseline.csv) 的 15 個平均值提交後不再更動。
- **WOS 清單。** 100 份基底，每份 5 個領域、各 2 個子領域，每個子領域 60 篇驗證、10 篇校準。母體是 [E8](wos.md) 篩選後的 20,917 篇，子領域以 `Y` 識別。抽樣只讀 E8 的無原文列表，保存 ID、標籤與 token 數，不含原文。
- **重疊。** 同一份基底的驗證與校準不重複。不同基底可以抽到同一篇，因此某份基底的校準文字可能是另一份的驗證文字，隔離以單一基底為單位。

## 隔離

預測程式只核對並開啟 `calibration.jsonl` 與 `run.json`，不開啟 `validation.jsonl`。執行前另以 git 確認整個清單目錄已提交且未變更，這一步只看檔案狀態，不解析內容。向量快取仍會整份載入以核對雜湊與單位長度，但公式只收到該基底的 100 列校準向量。TF-IDF 在 20,917 篇上擬合一次，因此詞頻涵蓋驗證文字，標籤則沒有使用。

## 核對

以下指令不需要 GPU、向量或 WOS 原文。缺少 CLINC150 原始檔時會自動下載。

```bash
uv sync --locked
source .venv/bin/activate
python -m unittest discover -s tests -p 'test_step2*.py'
python -m diversity.followup.step2 verify
for stage in baseline wos-samples; do
  (cd "outputs/followup/step2/$stage" && shasum -a 256 -c SHA256SUMS) || break
done
```

`verify` 重播兩份抽樣清單與 300 個替換陣列的雜湊，並由逐基底計數重建 15 個基準值。它不能檢查計數本身是否由向量正確算出，這需要備妥四份 [CLINC150 快取](full.md)後重跑 `baseline`。

## 重現基準與清單

需要 macOS 或 Linux、Python 3.12、uv 與網路（下載套件與 CLINC150）。`CACHE` 指向備妥的四份 CLINC150 FP32 快取，產生方式見[全量編碼](full.md)。以下在全新副本重跑程式版本 1d935da，不更動原專案。

```bash
set -e
REPO=/path/to/semantic-diversity-metrics
CACHE=$REPO/data/followup/clinc150-fp32
WORK=$(mktemp -d)
git clone --no-local --branch step2-wos "$REPO" "$WORK/repo"
cd "$WORK/repo"
PUBLISHED=$WORK/published
cp -R outputs/followup/step2 "$PUBLISHED"
git checkout --detach 1d935da
mkdir -p data/followup
ln -s "$CACHE" data/followup/clinc150-fp32
uv sync --locked
source .venv/bin/activate
python -m diversity.followup.step2 baseline
git add outputs/followup/step2/baseline
git -c user.name=replay -c user.email=replay@example.invalid commit -qm "replay baseline"
python -m diversity.followup.step2 sample
for file in baseline/bases.jsonl baseline/simulations.csv baseline/replay.csv baseline/baseline.csv \
            wos-samples/validation.jsonl wos-samples/calibration.jsonl; do
  cmp "outputs/followup/step2/$file" "$PUBLISHED/$file" && echo "identical $file"
done
```

預期六個檔案都相同。`run.json` 的時間、記憶體、commit 與環境欄位會不同，連帶影響 `SHA256SUMS` 與清單所記的基準雜湊。其他平台的浮點捨入可能使 `clean_pairwise` 的末位不同，這時改以絕對 1e−10 加相對 1e−8 的容差比較，計數仍應相同。

## 編碼

2026-12-24 在一台 Colab NVIDIA L4 上，四個模型都從 7e37e37 編碼 20,917 篇，各一次完成，沒有中斷續跑。GPU、驅動、CUDA、Python 與全部套件都和 P2-L4 紀錄相同。沒有任何摘要被截斷。

| 模型 | 維度 | 最長 token 數 | 推論秒數 | 每秒篇數 | GPU 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| MiniLM | 384 | 256 | 26.3 | 795.98 | 0.12 |
| BGE-base | 768 | 256 | 114.6 | 182.46 | 0.48 |
| Qwen3-0.6B | 1,024 | 299 | 647.2 | 32.32 | 2.34 |
| Qwen3-4B | 2,560 | 299 | 4,380.7 | 4.77 | 15.44 |

256 tokens 的篩選以 MiniLM 計算。Qwen 使用不同斷詞器，因此最長為 299，仍遠低於其上限。向量雜湊見 [`summary.csv`](../../outputs/followup/step2/encoding/summary.csv)。

### 重新編碼


在 7e37e37 的乾淨 checkout、與 [P2-L4 紀錄](p2.md)相同的環境執行，GPU 型號、驅動、CUDA 或套件不同就會停止。程式先核對所有摘要都不會被模型截斷，再以 FP32、batch 8、每塊 32 篇編碼，中斷後以相同指令接續。

```bash
for model in minilm bge qwen06b qwen4b; do
  python -m diversity.followup.wos_encode run --model "$model" --output data/followup/wos-fp32 || break
done
```

把四個模型的 `run.json`、`row_ids.json`、`vectors.npy` 放回本機 `data/followup/wos-fp32/<模型>/`，再依序執行。每個輸出目錄提交後才能執行下一行，兩個指令都沒有其他參數。

```bash
python -m diversity.followup.wos_encode summary      # already published in outputs/followup/step2/encoding
python -m diversity.followup.step2_predict predict   # already published in outputs/followup/step2/predictions
python -m diversity.followup.step2_predict verify    # recomputes predictions from d_w and s_plus
```

提交預測後即停止，等研究者 push 並確認。

## 驗證計分（尚未執行）

程式已寫好，只用合成資料與 CLINC150 測試。啟動前會依序檢查以下條件，缺一就停止，此時還沒有載入向量或擬合 TF-IDF。

- 指令帶有 `--confirmed`，表示研究者已確認預測。
- 基準、清單、編碼紀錄、預測四個目錄都已提交且未變更。
- 提交預測的 commit 已存在於遠端追蹤分支。
- `results/` 不存在，WOS 與 CLINC150 的快取檔都在。

```bash
python -m diversity.followup.step2_score score --confirmed   # then commit outputs/followup/step2/results
python -m diversity.followup.step2_score verify              # no vectors or texts
```

計分先完成 WOS 的替換模擬，再計算兩份資料的 E4 與 P2 描述分數。所有統計表都由已存檔的計數、預測、基準與分數導出，`verify` 以相同檔案重建各表，並重播 300 個替換陣列。計數與描述分數本身是否由向量正確算出，需要備妥快取重跑才能檢查。

| `results/` 的檔案 | 內容 |
|---|---|
| `simulations.csv`、`replay.csv` | WOS 每格的上升、持平、下降次數與替換雜湊 |
| `errors.csv` | 每格的預測、基準、實測，以及兩個絕對誤差與其差 |
| `primary.csv` | 主要比較與逐一排除四個家族 |
| `error_summary.csv` | 各表示的誤差四分位數、第 90 百分位與區間 |
| `rate_difference.csv` | WOS 反轉率減固定基準與區間 |
| `descriptive_scores.csv` | 兩份資料的五個分數，乾淨版與三種來源版 |
| `p2.csv`、`e4.csv`、`direction.csv` | 集中比較、方向一致率、共同方向的 10 個點 |

## 檔案

| 檔案 | 內容 |
|---|---|
| `baseline/bases.jsonl` | 100 份 CLINC150 基底的 ID、意圖與領域 |
| `baseline/simulations.csv` | 每份基底、比例、表示的上升、持平、下降次數 |
| `baseline/replay.csv` | 每份基底、比例的替換種子與陣列雜湊 |
| `baseline/baseline.csv` | 15 個固定反轉率 |
| `wos-samples/validation.jsonl` | 每份基底 600 篇驗證摘要的 ID、`Y`、`YL1`、token 數 |
| `wos-samples/calibration.jsonl` | 每份基底 100 篇校準摘要，欄位相同 |
| `encoding/run.json` | 四個模型的設定、環境、輸入雜湊、實測型別與每塊雜湊 |
| `predictions/predictions.csv` | 每份基底、表示、比例的 d_w、s⁺ 與預測機率，共 1,500 列 |
| `encoding/summary.csv` | 列數、維度、最長 token 數、耗時、記憶體與向量雜湊 |

各目錄另有 `run.json` 與 `SHA256SUMS`，記錄 commit、種子、環境與輸入雜湊。

## 限制

- 固定基準視為定值，之後的區間只反映 WOS 內部重抽，不含基準自身的抽樣誤差。
- 基底之間共用文字，不是獨立樣本。
- 只保留不超過 256 tokens 的摘要，結論不涵蓋更長的文字。
- 官方標籤的 170 列矛盾已排除，其餘標籤未另行驗證。
