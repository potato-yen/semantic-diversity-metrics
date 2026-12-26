# CLINC150 新基底實驗

設計與種子見[事前規格](protocol.md)。本步描述同一份 CLINC150 語料內，完全重複如何影響五種分數。沒有跨資料集預測，也沒有事先設定的成敗門檻。

## 配對與分母

兩個規模各 100 個乾淨基底。每個基底有三個比例，各有均勻、三來源與單來源三版。合計 200 個乾淨子集與 1,800 個污染子集。五種表示各自保留原始與去均值版本，每版五個分數，預期共 100,000 個分數。四個神經模型沿用[全量 FP32 編碼](full.md)，以 ID 對齊。TF-IDF 在全部 22,491 句上擬合一次，詞頻包含受評文字。去均值只用於診斷。

- P1 比較污染版與乾淨版。每種表示、處理方式與分數有 1,800 對，其中均勻版 600 對。降幅為乾淨減污染，負且超過容差才算反轉。
- P2 固定總數、獨特句集合、意圖分布與移除位置。每種表示、處理方式與分數有 600 對單來源比較、500 對有效三來源比較。另 100 對三來源在 n=300、10% 時與均勻版完全相同，保留作零差核對。集中減均勻為正且超過以均勻版為準的容差，表示集中版分數較高。判準將每句不同文字視為一類。
- E4 比較平均成對距離與 Vendi q=∞ 的上升指示，持平算未上升。一致率受兩者各自的上升率影響，並列 κ 和相對變化的 Spearman 相關。共同方向比值只供描述。

95% 區間以乾淨基底為重抽單位，保留同一基底的配對。不同基底可能含有相同句子。區間只描述在這份語料內重抽的不確定性。既有清單的新舊編碼對照見[課程附錄](course.md)，兩條流程裝置與批次等條件也有差異。

## 結果

以下數字都來自已提交的統計表。每格百分率附 95% 區間。各表示、分數和比例共用同一批基底，結果彼此相關，不能當成獨立證據逐格累加。

### P1 · 均勻複製後，平均型分數常常上升

下表是均勻版跨兩個規模與三個比例合併的反轉率，每格 600 對（200 個基底 × 3 個比例），使用原始向量。

| 表示 | 平均成對距離 | Vendi q=∞ | Vendi q=2 | Vendi q=1 | 平均最近鄰距離 |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 16.7% [14.0, 19.5] | 24.2% [21.2, 27.2] | 0.5% | 0 | 0 |
| MiniLM | 37.3% [33.3, 41.3] | 37.5% [33.7, 41.3] | 9.3% | 0 | 0 |
| BGE-base | 45.0% [41.2, 48.8] | 46.0% [42.2, 49.8] | 39.0% | 0 | 0 |
| Qwen3-0.6B | 44.8% [40.8, 48.8] | 45.2% [41.2, 49.2] | 39.7% | 2 對 | 0 |
| Qwen3-4B | 46.2% [42.5, 50.0] | 46.5% [42.8, 50.3] | 41.5% | 2 對 | 0 |

- 平均成對距離的**平均**方向仍是下降，五種表示的平均相對變化介於 −0.04% 與 −0.11%，區間都低於零。變化很小，個別子集因此常往反方向走。同樣條件下，平均最近鄰距離約降 58%，Vendi q=1 依表示降 5% 至 18%。
- Qwen3-4B 的 q=∞ 平均相對變化為 −0.04% [−0.08, 0.01]，區間包含零，看不出平均方向。
- 均勻版的平均成對距離在 10、30、50% 分別有 430、335、375 組上升（各 1,000 對），反轉率沒有隨重複率單調變化。
- 合計來看，複本集中時反轉較少，但個別格子未必如此。50% 時三來源為 246 組，單來源為 135 組。10% 時差距較小，依序為 423 與 366 組，前者含與均勻版相同的 500 對。
- 原始向量的平均最近鄰距離在全部 9,000 對都下降，來源集中時也一樣。這只涵蓋本實驗的替換方式。
- 去均值後，平均成對距離的反轉率為 6.5% 至 24.0%，q=∞ 為 27.8% 至 31.2%。反轉沒有消失，TF-IDF 的 q=∞ 還由 24.2% 升至 29.2%。這是診斷對照，不是修正方法。

### P2 · 集中複製時，平均最近鄰距離較高

以下是集中版分數高於均勻版的組數，合併兩個規模與三個比例，使用原始向量。每格分母為單來源 600、三來源 500。

| 表示 | 來源 | 平均成對距離 | Vendi q=∞ | Vendi q=2 | Vendi q=1 | 平均最近鄰距離 |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF | 1 | 38 | 43 | 0 | 0 | 600 |
| TF-IDF | 3 | 52 | 66 | 6 | 1 | 500 |
| MiniLM | 1 | 117 | 107 | 24 | 0 | 600 |
| MiniLM | 3 | 153 | 153 | 34 | 3 | 500 |
| BGE-base | 1 | 200 | 201 | 140 | 8 | 600 |
| BGE-base | 3 | 201 | 198 | 166 | 9 | 500 |
| Qwen3-0.6B | 1 | 214 | 216 | 149 | 7 | 600 |
| Qwen3-0.6B | 3 | 219 | 219 | 171 | 8 | 500 |
| Qwen3-4B | 1 | 194 | 202 | 151 | 14 | 600 |
| Qwen3-4B | 3 | 197 | 205 | 167 | 12 | 500 |

在「每句不同文字自成一類，且重視均衡」的前提下，P2 要求集中版分數較低。平均最近鄰距離在全部 5,500 對的排序都相反，各格平均差為 0.005 至 0.226，去均值後也是 5,500 對全數相反。主要原因可由計數看出。每類替換 m 句時，均勻版有 2m 句的最近鄰距離變成零，單來源只有 m+1 句。不採用這個前提時，不能稱為失效。

> **補充（2026-12-24，Step 2 完成後加入）。** 上段為原文，數字沒有更動。後來證明，集中版的平均最近鄰距離不會較低是設計下的性質，嚴格較高則取決於向量條件。因此 5,500 對的一致方向不應當成統計證據，實測只回答差距有多大。見 [Step 2 的證明與條件](step2.md#p2--集中複製時平均最近鄰距離不會較低)。

n=300、10% 的 100 個基底，三來源與均勻版清單完全相同，全部表示與分數的差都是零，已依規格排除於上表分母。MiniLM 三來源的平均成對距離另有 1 對持平。

### E4 · 平均成對距離與 q=∞ 的方向一致率依表示而異

均勻版、原始向量，合併六格各 100 對。範圍為六格的最小與最大值。比值為 ‖x̄‖²／λ_max 在乾淨子集的中位數，列出兩個規模。

| 表示 | 方向一致 | 各格一致率 | 各格 κ | 各格 Spearman | 比值（300、600） |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 513/600（85.5%） | 80–89% | 0.43–0.66 | 0.74–0.82 | 0.833、0.834 |
| MiniLM | 527/600（87.8%） | 84–94% | 0.65–0.87 | 0.88–0.92 | 0.902、0.896 |
| BGE-base | 590/600（98.3%） | 97–100% | 0.94–1.00 | 0.99–1.00 | 0.994、0.994 |
| Qwen3-0.6B | 584/600（97.3%） | 96–98% | 0.92–0.96 | 0.99–1.00 | 0.990、0.990 |
| Qwen3-4B | 578/600（96.3%） | 94–99% | 0.88–0.98 | 0.98–0.99 | 0.985、0.982 |

比值接近 1 的三種表示，兩個分數的漲跌幾乎同步。TF-IDF 與 MiniLM 合併後仍有 14.5% 與 12.2% 的配對方向不同，因此不能說 q=∞ 等同平均成對距離。五種表示依比值與依一致率的排序相同，但只有五個點，僅供描述。去均值後合併一致率為 67.8% 至 74.0%。

全部 180 格中有 14 格的 κ 無定義，因為兩個分數都沒有任何上升，隨機一致率為 1。這些格的一致率 100% 不代表兩個分數等價。

### 與先前探索的關係

[課程版](course.md)的同類比較每種表示 180 對（60 個基底），平均成對距離反轉率依序為 13.9%、32.2%、38.9%、45.6%、50.0%。新基底為 16.7%、37.3%、45.0%、44.8%、46.2%。TF-IDF 都最低，神經表示都在三成以上，但 Qwen3-0.6B 與 BGE-base 的先後在新基底對調，區間也大幅重疊，不能據此排列模型優劣。

新基底只排除「某一次抽樣造成」的疑慮。兩批基底來自同一份語料，句子可能重複，不能視為跨資料集證據。

## 重現

在專案根目錄啟用鎖定環境。已發布結果可直接核對，不需要 GPU 或向量快取。`data/raw/` 缺少 CLINC150 原始檔時，程式會從固定網址下載並核對雜湊，此步需要連網。

```sh
uv sync --locked
source .venv/bin/activate
python -m unittest discover -s tests -p test_step1.py
python -m diversity.followup.step1 verify
```

完整重跑需要四份[全量快取](full.md)，不在 Git 內。以下指令在含有快取的專案根目錄執行，於暫存目錄建立兩份乾淨副本。`published` 是發布版 `e783c7f`，`replay` 從抽樣程式 `98a9817` 開始，依原順序抽樣、提交清單、計分。`score` 要求清單先提交，所以副本內會建立一個只供重跑使用的 commit，不影響原專案。

兩份副本各自安裝同一份 `uv.lock`，不共用 `.venv`。程式會下載 CLINC150 原始檔，需要連網。計分只用 CPU，在 Apple 晶片 8 核心機器約 10 分鐘。已有輸出的階段拒絕覆寫。

```sh
(
  set -e
  repo=$PWD
  cache=$repo/data/followup/clinc150-fp32  # minilm, bge, qwen06b, qwen4b
  work=$(mktemp -d)
  out=outputs/followup/step1
  git clone --quiet --no-local "$repo" "$work/published"
  git -C "$work/published" checkout --quiet --detach e783c7f
  git clone --quiet --no-local "$repo" "$work/replay"
  cd "$work/replay"
  git checkout --quiet --detach 98a9817
  uv sync --quiet --locked

  # Draw the bases and replacement maps, then commit them as the score command requires.
  uv run --frozen python -m diversity.followup.step1 sample
  git add "$out/samples"
  git -c user.name=replay -c user.email=replay@example.invalid commit --quiet -m "replay samples"

  # Link only the cache, since data/raw must stay writable.
  mkdir -p data/followup
  ln -s "$cache" data/followup/clinc150-fp32
  uv run --frozen python -m diversity.followup.step1 score
  uv run --frozen python -m diversity.followup.step1 verify

  # Compare with the published files.
  cd "$work"
  for name in samples/bases.jsonl samples/variants.jsonl \
      results/scores.csv results/p1.csv results/p1_pooled.csv results/p2.csv results/e4.csv; do
    cmp "published/$out/$name" "replay/$out/$name" && echo "same $name"
  done
  for name in samples/run.json results/run.json; do
    diff "published/$out/$name" "replay/$out/$name" || true
  done
  echo "Copies kept in $work"
)
```

成功時會列出七行 `same`。兩份 JSONL 必須逐位元相同。CSV 實測也逐位元相同，在其他平台若有浮點差異，以規格容差判定。檔案不同時 `cmp` 會指出第一個差異，該檔不會列出 `same`，其餘比對照常進行。

兩份 `run.json` 必然不同的欄位有時間、記憶體與 commit。`results/run.json` 還記錄清單目錄中 `run.json` 與 `SHA256SUMS` 的雜湊，也會跟著改變。Python 修訂版、作業系統或處理器數不同時，`environment` 也會不同。其他欄位應一致。各目錄的 `SHA256SUMS` 只有 `run.json` 一行改變。

分支曾重定基底，已發布的 `run.json` 保留執行當時的 commit，新舊對照見[核對紀錄](verification/step1.md#commit-對照)。

[基底清單](../../outputs/followup/step1/samples/bases.jsonl)依 t 排列。[替換清單](../../outputs/followup/step1/samples/variants.jsonl)每行記一個基底與比例，sources 的第 i 項指向乾淨基底的來源位置，從 0 起算。與 i 不同即為替換。[分數表](../../outputs/followup/step1/results/scores.csv)以表示、處理方式、t、比例與版本定位，乾淨版比例為 0。

統計表為 [P1 各格](../../outputs/followup/step1/results/p1.csv)、[P1 均勻版合併](../../outputs/followup/step1/results/p1_pooled.csv)、[P2 集中比較](../../outputs/followup/step1/results/p2.csv)、[E4 方向一致率](../../outputs/followup/step1/results/e4.csv)。輸入雜湊、種子、環境與耗時見 [run.json](../../outputs/followup/step1/results/run.json)。獨立核對見[核對紀錄](verification/step1.md)。

### 2026-12-26 補充：執行當時的 commit 如何取得

已發布的兩份 `run.json` 記錄的是重定基底前的 commit：清單為 `06a4c773850e50a7b76fa55715d8165aeca862ef`，結果為 `33682e2acd47afdc3cca71f2ce5b06cee5ecdb29`。重定基底後，這兩個 commit 不在 `main` 的歷史中，也不在任何已推送的分支上，全新 clone 無法用 `git merge-base --is-ancestor` 找到。

tag `step1-pre-rebase`（f1e7848）保留了重定基底前的整條歷史，上述兩個 commit 都是它的祖先。這個 tag 已於 2026-12-26 推送到 GitHub，可用 `git fetch origin tag step1-pre-rebase` 取得。新舊對照見[核對紀錄](verification/step1.md#commit-對照)。

在本機核對過五組新舊 commit：規格、程式與測試、清單、結果，以及文件實測所用版本。每組只有 `README.md` 與 `docs/followup/README.md` 不同，`diversity/`、`tests/`、`outputs/` 與 `docs/followup/protocol.md` 完全相同。`run.json` 的 commit 欄位不改寫。取得 tag 後可用以下指令核對：

```bash
git merge-base --is-ancestor 06a4c773850e50a7b76fa55715d8165aeca862ef step1-pre-rebase && echo reachable
git diff --stat 33682e2 cc8226a -- diversity tests outputs docs/followup/protocol.md   # 應無輸出
```
