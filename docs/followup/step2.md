# WOS 跨資料集預測

設計、種子與公式見[事前規格](protocol.md#step-2-執行定案2026-12-24)。本步只用每份基底的 100 篇校準摘要，預測另外 600 篇在完全重複後，平均成對距離反而上升的比例（反轉率），再與事先固定的 CLINC150 平均比較。

> **七個階段全部完成。** 預測於 07cf074 提交並 push 後，才執行唯一一次正式計分（5a8ec69）。計分程式自 d71c9d7 起沒有更動。[核對紀錄](verification/step2.md)

## 結果

### 主要比較 · 公式的誤差比固定基準小

每份 WOS 基底先算「公式的絕對誤差減固定基準的絕對誤差」，對 5 種表示 × 3 個比例等權平均，再平均 100 份基底。這是事前唯一指定的比較，負值代表公式較準。

| 排除的家族 | 格數 | 平均差（百分點） | 95% 區間 |
|---|---:|---:|---|
| **不排除（主要比較）** | 15 | **−7.84** | **[−8.04, −7.64]** |
| TF-IDF | 12 | −8.93 | [−9.12, −8.74] |
| MiniLM | 12 | −7.43 | [−7.58, −7.27] |
| BGE | 12 | −8.99 | [−9.23, −8.75] |
| Qwen（兩款一起） | 9 | −5.41 | [−5.71, −5.13] |

區間整段低於零，符合事前規定的主張條件：**在這兩份資料之間，公式比直接沿用 CLINC150 的平均反轉率準。** 逐一排除家族後，區間仍都低於零。

| 表示 | WOS 反轉率 10／30／50% | 固定基準 10／30／50% | 公式誤差中位數 | 基準誤差中位數 | 公式減實測的平均 |
|---|---|---|---:|---:|---:|
| TF-IDF | 25.1／12.2／6.6 | 29.9／18.0／11.9 | 1.58 | 5.18 | −0.55 |
| MiniLM | 34.9／25.0／19.3 | 42.3／36.9／33.4 | 1.37 | 10.93 | −0.07 |
| BGE-base | 43.8／39.4／36.4 | 46.3／43.6／41.8 | 0.70 | 4.12 | −0.26 |
| Qwen3-0.6B | 39.1／31.5／26.6 | 46.8／44.5／43.0 | 0.97 | 13.09 | −0.03 |
| Qwen3-4B | 39.3／31.8／27.1 | 47.5／45.5／44.3 | 1.17 | 13.79 | −0.16 |

反轉率為 %，誤差為百分點。誤差中位數取 100 份基底 × 3 個比例的 300 個絕對誤差。

- **兩者看到的資料不同。** 公式用了同一批子領域的 100 篇 WOS 校準摘要，固定基準只來自 CLINC150。WOS 的平均反轉率在 15 格都低於基準，沿用舊數字平均而言都偏高。結果支持「少量目標資料加公式勝過直接沿用舊數字」，不表示不看新資料也能預測。
- **公式平均略為低估**，依表示為 0.03 至 0.55 個百分點，TF-IDF 最明顯。
- **事後觀察。** 100 份基底的平均差全部為負。這不是事前指定的檢查，而且基底共用文章：60,000 個驗證位置只有 17,355 篇不同的摘要，72% 的基底兩兩之間至少共用一篇。因此不能當成 100 次獨立的成功。

> **補充（2026-12-25，Step 3 完成後加入）。** 以上為原文，數字沒有更動。後續以同樣 100 篇直接模擬並縮放到 n=600，誤差和公式在實務上相當，相差 0.06 個百分點。同資料集其他 99 個基底的平均則略準 0.19，也在 ±0.5 的實用界線內。因此公式的優勢在於**不需模擬、能說明反轉從何而來**，不在於比這些方法準確。本節的主要比較不受影響，它比較的是沒有目標資料實測時，沿用另一份資料的數字。減到 50 篇時誤差增加 0.57 [0.44, 0.71]，區間上限超過 0.5 的實用界線。「限制」一節提到沒有和「用同樣 100 篇直接模擬」比較，這項比較已由 Step 3 補做。詳見 [Step 3](step3.md)。

### P2 · 集中複製時，平均最近鄰距離不會較低

P2 要求總數與獨特句集合相同時，複本越集中，分數應越低。平均最近鄰距離在本設計下**不可能較低**。這是可以證明的性質，不是實測發現。設計只保證差距不為負，嚴格較高另需下述的向量條件。

**設定。** 集合共 $n$ 句。兩個版本移除相同的位置，保留的獨特文字集合同為 $R$，且 $|R|\ge 2$。令 $S_u\subseteq R$ 為均勻版中份數大於 1 的文字，也就是全部來源，$S_c\subseteq S_u$ 為集中版的對應集合，其餘保留文字都恰有一份。兩個版本使用同一張固定的距離表，由保留文字決定，距離有限且 $D_{ij}\ge 0$，同一文字的複本之間為 0。令 $\delta_i=\min_{j\in R,\,j\ne i}D_{ij}$，即文字 $i$ 到其他保留文字的最近距離。

**證明。** 有複本的文字，每一份的最近鄰距離都是 0。沒有複本的文字只有一份，最近鄰距離為 $\delta_i$。$\delta_i$ 只取決於 $R$，因此兩個版本相同。兩版的平均最近鄰距離為

```math
\mathrm{NN}_u=\frac1n\sum_{i\in R\setminus S_u}\delta_i,\qquad
\mathrm{NN}_c=\frac1n\sum_{i\in R\setminus S_c}\delta_i .
```

由 $S_c\subseteq S_u$ 相減得到

```math
\mathrm{NN}_c-\mathrm{NN}_u=\frac1n\sum_{i\in S_u\setminus S_c}\delta_i\;\ge\;0 .\qquad\blacksquare
```

**嚴格不等式的條件。** 若且唯若至少有一個失去複本的來源 $i\in S_u\setminus S_c$ 滿足 $\delta_i>0$，集中版才嚴格較高。對單位向量的餘弦距離而言，精確計算時 $\delta_i>0$ 就是它的向量和其他保留文字都不相同。兩種情況會相等：來源集合相同，例如 [Step 1](step1.md) 在 n=300、10% 的三來源版；或失去複本的來源都另有向量相同的保留文字。文字不同不保證向量不同。本步的 100 份驗證集中，有一對不同的摘要在 TF-IDF、MiniLM 與 BGE 下向量相同。

本步的來源集合都符合 $S_c\subsetneq S_u$，失去複本的來源共 $10(m-k)$ 篇，$k$ 為每類的來源數 3 或 1。逐格檢查原始向量，兩份資料、五種表示的 6,000 格都有至少 27 篇的 $\delta_i>0$，因此這批資料的每一格都必然嚴格較高。逐格重算時，等式兩邊最多相差 5.0 × 10⁻¹⁶，最小的差距為 0.0032。方向沒有提供統計證據，實測能回答的只有差距多大。

| 原始向量的平均差，五種表示的範圍 | 10% | 30% | 50% |
|---|---|---|---|
| WOS · 單一來源 | 0.019–0.064 | 0.067–0.219 | 0.118–0.379 |
| WOS · 三個來源 | 0.012–0.038 | 0.059–0.193 | 0.110–0.353 |
| CLINC150 · 單一來源 | 0.009–0.030 | 0.032–0.108 | 0.060–0.199 |
| CLINC150 · 三個來源 | 0.005–0.018 | 0.029–0.095 | 0.056–0.185 |

其他分數沒有這種保證。集中版分數較高的組數如下，每格 3,000 對，合併五種表示、三個比例與兩種集中版本。同一基底的配對彼此相關。

| 資料 | 平均成對距離 | Vendi q=∞ | Vendi q=2 | Vendi q=1 |
|---|---:|---:|---:|---:|
| WOS | 563（18.8%） | 556（18.5%） | 221（7.4%） | 2（0.1%） |
| CLINC150 | 904（30.1%） | 920（30.7%） | 615（20.5%） | 45（1.5%） |

![集中複製與均勻複製的比較](../../outputs/followup/step2/figures/p2_concentration.png)

斜線長條不是證據。設計保證差距不為負，而這批向量又滿足嚴格較高的條件，所以必然是 100%。右圖只比較差距大小。

### 只供描述 · 平均成對距離與 q=∞ 的方向一致率

均勻複製、原始向量，每種表示 300 對，方括號為 95% 區間。比值為 100 份乾淨基底 ‖x̄‖²／λ_max 的中位數。每格只用第 0 次模擬。

| 表示 | WOS 一致率 | WOS 比值 | CLINC150 一致率 | CLINC150 比值 |
|---|---|---:|---|---:|
| TF-IDF | 96.0% [93.7, 98.0] | 0.936 | 86.3% [82.0, 90.3] | 0.827 |
| MiniLM | 78.3% [73.7, 83.0] | 0.669 | 89.0% [85.3, 92.3] | 0.896 |
| BGE-base | 99.7% [99.0, 100] | 0.998 | 97.7% [96.0, 99.0] | 0.994 |
| Qwen3-0.6B | 97.7% [96.0, 99.0] | 0.988 | 98.7% [97.3, 99.7] | 0.990 |
| Qwen3-4B | 97.7% [95.7, 99.3] | 0.994 | 97.3% [95.0, 99.0] | 0.982 |

- 一致率依表示與資料而異，MiniLM 在 WOS 只有 78.3%。在這些條件下，不能用 q=∞ 代替平均成對距離來判定是否反轉。
- 比值較高的表示，一致率大致也較高，這個關係**與共同方向假說相符**。全部只有 10 個點，沒有做檢定。CLINC150 的 TF-IDF 與 MiniLM 一致率區間重疊，比值高於 0.98 的六個點也彼此接近，不能據此排序。

![各資料與表示的比值與方向一致率](../../outputs/followup/step2/figures/direction.png)

去均值只作診斷。均勻版的平均成對距離反轉率，WOS 由 16.3–40.0% 變為 0–23.3%，CLINC150 由 23.0–47.0% 變為 10.3–30.3%。q=∞ 不一定改善，CLINC150 的 TF-IDF 由 29.3% 變為 30.7%。這裡同樣每格只用一次替換，因此與上方 10,000 次模擬的反轉率略有不同。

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

指令都以 `python -m diversity.followup.` 開頭，輸出在 `outputs/followup/step2/`。第 7 階段在研究者 push 並確認預測後執行。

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

預測提交後先停止，研究者 push 並確認後才計分。

## 驗證計分

2026-12-24 執行一次，沒有重跑。啟動前會依序檢查以下條件，缺一就停止，此時還沒有載入向量或擬合 TF-IDF。

- 指令帶有 `--confirmed`，表示研究者已確認預測。
- 基準、清單、編碼紀錄、預測四個目錄都已提交且未變更。
- 提交預測的 commit 已存在於遠端追蹤分支。
- `results/` 不存在，WOS 與 CLINC150 的快取檔都在。

```bash
python -m diversity.followup.step2_score score --confirmed   # already published in outputs/followup/step2/results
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

兩張圖由 `python -m diversity.followup.step2_figures` 從已提交的 `p2.csv` 與 `direction.csv` 產生，存於 `figures/`。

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

- 主要比較只涵蓋 CLINC150 到 WOS 這一個方向、五種表示、n=600 的均勻複製，不推論至其他資料集。
- 沒有和「用同樣 100 篇直接模擬」或其他使用目標資料的方法比較，不能說公式是這 100 篇的最佳用法。
- 固定基準視為定值，區間只反映 WOS 內部重抽，不含基準自身的抽樣誤差。
- 基底之間共用文字，不是獨立樣本，區間因此不代表新文章的不確定性。
- P2 另外假設每句不同文字自成一類。不接受這個前提，就不能據此判定分數有問題。
- 只保留不超過 256 tokens 的摘要，結論不涵蓋更長的文字。
- 官方標籤的 170 列矛盾已排除，其餘標籤未另行驗證。

> **補充（2026-12-26，審計後加入）。** 以上為原文。區間的推論範圍是固定的 WOS 語料、既定的抽樣設計與固定的 CLINC150 基準，以 100 個 WOS 基底為重抽單位。「基底之間共用文字」一點要先指明外推對象：若對象是同一語料中的新基底，共用文字本身不一定使區間偏窄；若對象是新語料、新領域或其他模型，區間不涵蓋那部分的不確定性。同一基底的 15 格共用替換，千萬次模擬判定不是千萬個獨立觀測。公式需要校準文字的子領域分組，TF-IDF 的詞彙與 IDF 在全部合格摘要上擬合，含驗證文字。
