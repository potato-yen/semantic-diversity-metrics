# 步驟 0 探索重現對照

E1–E9 都是看過結果後的探索。E1–E7 只使用 v1-fp16 舊向量，E8 沿用舊版斷詞器核對 WOS 名額，不使用向量。[E9](core.md#e9-核心實驗延伸探索) 另比較新舊向量。引用 E3、E4、E7 請使用本次重算值，舊值只供追溯。E6 在 CLINC150 內的比較未確立公式明顯優於固定平均，跨資料集預測尚未驗證。表內百分比依歷史顯示精度比較，原始數值與方向判定仍依[規格](protocol.md)。表示順序為 TF-IDF、MiniLM、BGE、Qwen3-0.6B、Qwen3-4B。

> **補充（2026-12-25）。** 上段「跨資料集預測尚未驗證」為當時的狀態。之後在 [Step 2](step2.md) 檢驗，公式與其他方法的比較見 [Step 3](step3.md)。

> **補充（2026-12-31）。** 早期實驗及驗證紀錄中的 `course` 指目前的[核心實驗](core.md)（Core Experiments）。此次命名調整未改變實驗方法與結果。

| 包與結果版本 | 歷史數字 | 本次觀察 | 歷史核對 |
|---|---|---|---|
| [E1](../../outputs/followup/E1/totals.csv) 3eef422 | 最近鄰、q=1、q=2、平均成對、q=∞ 各 0、4、236、325、338 組上升，去均值後 0、0、62、190、259 | 原始 0、4、236、325、338，去均值 0、0、62、190、259，每項 900 對 | 相同 |
| [E2](../../outputs/followup/E2/summary.csv) dfadec7 | 恆等式應只差浮點誤差，期望降幅 2r d_w/(n−1) | 900 對最大絕對差 3.54×10⁻¹⁶，模擬均值距期望最遠 3.11 個蒙地卡羅標準誤 | 恆等式成立，期望另以小例完整枚舉核對 |
| [E3](../../outputs/followup/E3/formula_summary.csv) 16bc4d6 | 全子集公式平均／最大誤差 0.14／0.29 個百分點 | 0.13673／0.29087，另有 3 格模擬表整數不符 | 公式相同，表格部分不符 |
| [E4](../../outputs/followup/E4/agreement.csv) 89aea1d | 一致率 85.0、90.0、97.8、97.2、97.2%，合計 93.4% | 85.0、90.0、97.8、97.2、97.2%，合計 93.4%，去均值後合計 70.1% | 點估計相同，原區間無法完整重播 |
| [E5](../../outputs/followup/E5/concentration_totals.csv) 60be48e | 集中高於均勻的組數依 E1 指標順序為 300、0、45、71、77（歷史同種子版本） | 300、0、45、71、77，各 300 對 | 相同 |
| [E6](../../outputs/followup/E6/summary.csv) 4914bab | 公式絕對誤差中位數／第 90 百分位 0.7／2.4，其他基底平均 0.7／2.8 個百分點 | 0.662／2.403、0.719／2.810 | 分表示及合計均符合原表精度 |
| [E7](../../outputs/followup/E7/confidence_intervals.csv) 7d19172 | 信賴區間 32.2–39.9%，固定基底預測區間 288–364 組 | 32.3–39.9%，288–364 組，另重抽基底為 289–365 組 | 信賴下限不符，預測區間相同 |
| [E8](../../outputs/followup/E8/domains.csv) 123bfd6 | 20,917 篇，95 個子領域 | 官方第 6 版 20,917 篇，95 個子領域，七領域各 15、14、19、9、11、18、9 | 相同 |

### 差異與限制

- E3 的[模擬表](../../outputs/followup/E3/summary.csv)使用凍結基底、每格 2,000 次。Qwen 4B（300、30%）44% → 43.475%，MiniLM（300、50%）27% → 26.4917%，Qwen 4B（600、10%）47% → 47.5333%。三格均與歷史同種子逐基底紀錄重新平均的值相符，差異在筆記整數表，無法僅從筆記確定其取整或彙整過程。公式誤差另用每格 10,000 次，兩表不可互換。
- E4 的 κ 依次為 0.50、0.77、0.95、0.94、0.94，變化量等級相關為 0.78、0.89、1.00、0.99、0.99。[比值中位數](../../outputs/followup/E4/ratio.csv)為 0.83、0.89、0.99、0.99、0.98。歷史一致率區間的亂數流未留存，按事先固定的 180000 重算，TF-IDF 上限 90.6% → 90.0%，其餘四個區間與歷史顯示值相同。TF-IDF 的 q=∞ 上升 40 對，其中 21 對平均成對距離未上升。
- E5 的[挑選實驗](../../outputs/followup/E5/selection_summary.csv)中，四種嵌入平均挑到 3.93–8.42 個多餘複本，去均值後 1.27–1.63，TF-IDF 為 0，隨機為 1.05，落在歷史多種種子所報範圍。均衡判準以每句獨特文字自成一類為前提。
- E7 的兩支歷史腳本分別以清單順序與基底 ID 字典序組成重抽母體。同一亂數索引會指向不同基底。發布版沿用後者，和該腳本的 32.33% 一致。以下僅診斷差異，未替換發布值。區間只涵蓋資料集內的重抽不確定性。

```sh
uv run --frozen python - <<'PY'
import numpy as np
import pandas as pd
from diversity.settings import PAIR_ATOL, PAIR_RTOL
p = pd.read_csv("outputs/followup/E2/pairs.csv", float_precision="round_trip")
p["up"] = p.pairwise_polluted - p.pairwise_clean > PAIR_ATOL + PAIR_RTOL * p.pairwise_clean.abs()
for sort in (False, True):
    strata = p.groupby(["sample_size", "baseline_id"], sort=sort).up.sum().values.reshape(2, 30)
    rng = np.random.default_rng(1)
    counts = [sum(a[rng.integers(0, 30, 30)].sum() for a in strata) for _ in range(10000)]
    print(sort, np.percentile(counts, [2.5, 97.5]) * 100 / 900)
PY
```

## 從乾淨 checkout 驗算

在含結果的 checkout 執行下列命令，不需要神經向量。首次會下載鎖定套件及 CLINC150，模擬驗證會重播亂數。固定輸入依 SHA-256 核對，時間及記憶體不要求完全相同。

```sh
(
  set -e
  for e in E1 E4 E5; do uv run --frozen python -m diversity.followup.explore "$e" --verify; done
  uv run --frozen python -m diversity.followup.simulation --verify
  uv run --frozen python -m diversity.followup.wos --verify
)
```

E1、E4、E5 依序使用 explore E1、E4、E5。E2、E3、E6、E7 共用 simulation。同一 checkout 把前兩類命令的 --verify 改成 --tfidf-only 可從原始語料重建 TF-IDF。完整計算另取乾淨 clone，放入雜湊相符的舊 data/vectors 與 data/extension-vectors，執行下列命令。E8 可單獨於 1c733aa 從零重跑。

```sh
(
  set -e
  git checkout --detach e95f75b
  uv run --frozen python -m diversity.data
  for e in E1 E4 E5; do uv run --frozen python -m diversity.followup.explore "$e"; done
  uv run --frozen python -m diversity.followup.simulation
  git checkout --detach 1c733aa
  uv run --frozen python -m diversity.followup.wos
)
```

各工作包方法與檔案說明見[分數與集中度](explore.md)、[模擬與區間](simulation.md)、[官方名額](wos.md)。完整重播需要本機凍結快取，公開統計驗算不會重新推論。
