import { Load } from "../components/controls";
import { count, fixed, percent as pct, pp } from "../components/format";
import { ExpectedFormula, IdentityFormula, NearestFormula, ReversalFormula, VendiFormula } from "../components/Math";
import { Commit, DataTable, Details, Note, PageHead, Section, Source } from "../components/page";
import type { Explore, Manifest } from "../data/contracts";
import { useData } from "../data/load";
import { one, rows } from "../data/select";
import { kindName, metricShort, REPRESENTATION_NAMES, representationName } from "../i18n/labels";
import { useT } from "../i18n/locale";
import { REPOSITORY } from "../app/nav";

const MODELS: { name: string; model: string; dimension: string; pooling: [string, string] }[] = [
  { name: "TF-IDF", model: "word unigrams", dimension: "–", pooling: ["fitted once per corpus", "每份語料擬合一次"] },
  { name: "MiniLM", model: "sentence-transformers/all-MiniLM-L6-v2", dimension: "384", pooling: ["mean", "平均"] },
  { name: "BGE-base", model: "BAAI/bge-base-en-v1.5", dimension: "768", pooling: ["CLS token", "CLS token"] },
  { name: "Qwen3-0.6B", model: "Qwen/Qwen3-Embedding-0.6B", dimension: "1,024", pooling: ["last token", "最後一個 token"] },
  { name: "Qwen3-4B", model: "Qwen/Qwen3-Embedding-4B", dimension: "2,560", pooling: ["last token", "最後一個 token"] },
];

function Explorations({ data }: { data: Explore }) {
  const t = useT();
  const e1 = (metric: "pairwise" | "qinf", kind: "raw" | "centered") => one(data.e1, { metric, kind }).increase;
  const e2 = rows(data.e2), e3 = one(data.e3, { formula: "full" }), e4 = rows(data.e4).filter((r) => r.kind === "raw" && r.representation !== "all");
  const e5 = one(data.e5, { reference: "even", arrangement: "one", metric: "pairwise" });
  const e6 = (predictor: string) => rows(data.e6).find((r) => r.representation === "all" && r.predictor === predictor)?.medianPp ?? NaN;
  const e7 = one(data.e7, { kind: "fixed_bases" });
  const e8 = rows(data.e8), e9 = rows(data.e9);
  const list: [string, string, string, string][] = [
    ["E1", t("Raw and mean-centered vectors", "原始與去均值向量"), t(`Of 900 pairs, pairwise rose in ${e1("pairwise", "raw")} raw and ${e1("pairwise", "centered")} centered; q = ∞ in ${e1("qinf", "raw")} and ${e1("qinf", "centered")}.`, `900 組中，平均成對距離在原始向量上升 ${e1("pairwise", "raw")} 組，去均值後 ${e1("pairwise", "centered")} 組；q = ∞ 為 ${e1("qinf", "raw")} 與 ${e1("qinf", "centered")} 組。`), "E1/totals.csv"],
    ["E2", t("Replacement identity and expected drop", "替換恆等式與期望降幅"), t(`Largest gap between identity and direct scoring: ${Math.max(...e2.map((r) => r.identityGap)).toExponential(1)}.`, `恆等式與直接計分的最大差距為 ${Math.max(...e2.map((r) => r.identityGap)).toExponential(1)}。`), "E2/summary.csv"],
    ["E3", t("Formula against simulation on CLINC150", "公式與模擬，CLINC150"), t(`Mean gap ${pp(e3.meanErrorPp)} over ${e3.cells} cell averages, largest ${pp(e3.maxErrorPp)}. These are averages over bases, not single-base errors.`, `${e3.cells} 格平均後的差距平均 ${pp(e3.meanErrorPp)}，最大 ${pp(e3.maxErrorPp)}。這是跨基底平均，不是單一基底的誤差。`), "E3/formula_summary.csv"],
    ["E4", t("Pairwise distance and q = ∞", "平均成對距離與 q = ∞"), t(`Directions agreed in ${pct(Math.min(...e4.map((r) => r.agreement)))} to ${pct(Math.max(...e4.map((r) => r.agreement)))} of 180 pairs, by representation.`, `依表示，180 組中方向一致的比例為 ${pct(Math.min(...e4.map((r) => r.agreement)))} 至 ${pct(Math.max(...e4.map((r) => r.agreement)))}。`), "E4/agreement.csv"],
    ["E5", t("Concentrated copies and selection by distance", "集中複製與依距離挑選"), t(`With one source instead of many, pairwise scored higher in ${e5.increase} of ${e5.count} pairs.`, `改用單一來源後，平均成對距離在 ${e5.count} 組中有 ${e5.increase} 組較高。`), "E5/concentration_totals.csv"],
    ["E6", t("100-sentence calibration inside CLINC150", "CLINC150 內以 100 句校準"), t(`Median error ${pp(e6("calibrated"))} with the formula, ${pp(e6("constant"))} with the mean of other bases: no clear advantage.`, `公式的誤差中位數為 ${pp(e6("calibrated"))}，其他基底平均為 ${pp(e6("constant"))}，沒有明顯優勢。`), "E6/summary.csv"],
    ["E7", t("Confidence and prediction intervals", "信賴區間與預測區間"), t(`${e7.observed} observed reversals against a predicted ${fixed(e7.low, 0)} to ${fixed(e7.high, 0)} for the same bases.`, `觀察到 ${e7.observed} 組反轉，同一批基底的預測區間為 ${fixed(e7.low, 0)} 至 ${fixed(e7.high, 0)} 組。`), "E7/prediction_intervals.csv"],
    ["E8", t("Which WOS abstracts qualify", "可用的 WOS 摘要"), t(`${count(e8.reduce((s, r) => s + r.eligible, 0))} abstracts and ${e8.reduce((s, r) => s + r.qualifying, 0)} subdomains. A feasibility count without scores.`, `${count(e8.reduce((s, r) => s + r.eligible, 0))} 篇、${e8.reduce((s, r) => s + r.qualifying, 0)} 個子領域。這是資料可行性計數，沒有計分。`), "E8/domains.csv"],
    ["E9", t("Truncated Qwen dimensions, old and new encoding", "Qwen 截短維度，新舊編碼"), t(`${e9.reduce((s, r) => s + r.same, 0)} of ${count(e9.reduce((s, r) => s + r.count, 0))} directions agree between the two encodings. Reversals do not rise steadily with dimension.`, `兩套編碼的 ${count(e9.reduce((s, r) => s + r.count, 0))} 個方向中有 ${e9.reduce((s, r) => s + r.same, 0)} 個一致。反轉率沒有隨維度單調上升。`), "E9/flow_comparison.csv"],
  ];
  return (
    <>
      <DataTable caption={t("Explorations after the core experiment results were known", "看過核心實驗結果後的探索")} rows={list} columns={[
        { head: "ID", cell: (r) => r[0] }, { head: t("Question", "問題"), cell: (r) => r[1] }, { head: t("Published result", "已發布結果"), cell: (r) => r[2] }, { head: t("Source", "來源"), cell: (r) => <Source path={`outputs/followup/${r[3]}`}>CSV</Source> }]} />
      <Note>{t("E1 to E7 use the first, FP16-era vectors. They are never joined with the FP32 results elsewhere on this site. E9 compares both encodings. ", "E1 至 E7 使用最初 FP16 時期的向量，不與本站其他 FP32 結果併成同一系列。E9 比較兩套編碼。")}<Source path="docs/followup/reproduction.md">{t("Reproduction record", "重現對照")}</Source></Note>
      <Details summary={t("Tables for E1, E4 and E9", "E1、E4、E9 的表格")}>
        <DataTable caption={t("E1, 900 pairs per row, FP16-era vectors", "E1，每列 900 組，FP16 時期向量")} rows={rows(data.e1)} columns={[{ head: t("Vectors", "向量"), cell: (r) => kindName(t, r.kind) }, { head: t("Metric", "指標"), cell: (r) => metricShort(t, r.metric) }, { head: "↑", cell: (r) => r.increase, numeric: true }, { head: "＝", cell: (r) => r.tie, numeric: true }, { head: "↓", cell: (r) => r.decrease, numeric: true }]} />
        <DataTable caption={t("E4, agreement between pairwise distance and q = ∞", "E4，平均成對距離與 q = ∞ 的一致率")} rows={rows(data.e4)} columns={[{ head: t("Representation", "文字表示"), cell: (r) => representationName(t, r.representation) }, { head: t("Vectors", "向量"), cell: (r) => kindName(t, r.kind) }, { head: t("Agreement", "一致率"), cell: (r) => pct(r.agreement), numeric: true }, { head: "κ", cell: (r) => (r.kappa === null ? t("not computed", "未計算") : fixed(r.kappa, 2)), numeric: true }]} />
        <DataTable caption={t("E9, pairs that rose out of 180", "E9，180 組中上升的組數")} rows={rows(data.e9)} columns={[{ head: t("Model", "模型"), cell: (r) => REPRESENTATION_NAMES[r.representation] }, { head: t("Dimensions", "維度"), cell: (r) => count(r.dimension), numeric: true }, { head: t("Old encoding", "舊編碼"), cell: (r) => r.increaseFrozen, numeric: true }, { head: "FP32", cell: (r) => r.increaseFp32, numeric: true }]} />
      </Details>
    </>
  );
}

/** Names the parts on each side, so one unfinished check is not read as all of them. */
function CheckSummary({ manifest }: { manifest: Manifest }) {
  const t = useT();
  const names: Record<string, string> = { core: t("the core experiments", "核心實驗"), step1: "Step 1", step2: "Step 2", exp1: t("Step 3 Experiment 1", "Step 3 實驗 1"), exp2: t("Step 3 Experiment 2", "Step 3 實驗 2"), exp3a: t("Step 3 Experiment 3A", "Step 3 實驗 3A"), exp3b: t("Step 3 Experiment 3B", "Step 3 實驗 3B") };
  const list = (state: "verified" | "pending") => Object.keys(manifest.status).filter((key) => manifest.status[key]?.independentCheck === state).map((key) => names[key] ?? key).join(t(", ", "、"));
  const pending = list("pending");
  return (
    <p className="claim" data-testid="check-summary">
      {t("Formal scoring is complete for every experiment. Independently checked: ", "所有實驗的正式計分都已完成。已獨立核對：")}{list("verified")}{t(".", "。")}
      {pending && <>{" "}{t("Independent check in progress: ", "獨立核對進行中：")}<b>{pending}</b>{t(".", "。")}</>}
    </p>
  );
}

function Provenance({ manifest }: { manifest: Manifest }) {
  const t = useT();
  const names: Record<string, string> = {
    core: t("Core A, B, C (FP32 rescoring)", "核心實驗 A、B、C（FP32 重算）"), step1: t("Step 1 scores", "Step 1 計分"), step2Predictions: t("Step 2 predictions", "Step 2 預測"), step2: t("Step 2 scoring", "Step 2 計分"),
    exp1: t("Step 3, Experiment 1", "Step 3 實驗 1"), exp2Predictions: t("Step 3, Experiment 2 predictions", "Step 3 實驗 2 預測"), exp2: t("Step 3, Experiment 2 scoring", "Step 3 實驗 2 計分"), exp3a: t("Step 3, Experiment 3A", "Step 3 實驗 3A"), exp3bPredictions: t("Step 3, Experiment 3B predictions", "Step 3 實驗 3B 預測"), exp3b: t("Step 3, Experiment 3B scoring", "Step 3 實驗 3B 計分"),
  };
  return (
    <>
      <DataTable caption={t("Each formal run, once, with the commit of the code it ran", "每次正式執行與當時程式的 commit，各只執行一次")} rows={Object.entries(manifest.runs)} columns={[
        { head: t("Run", "執行"), cell: ([name]) => names[name] ?? name }, { head: t("Started (UTC)", "開始時間（UTC）"), cell: ([, run]) => run.startedUtc.slice(0, 16).replace("T", " ") }, { head: t("Code", "程式"), cell: ([, run]) => <code>{run.commit.slice(0, 7)}</code> },
        { head: t("Record", "紀錄"), cell: ([, run]) => <Source path={run.path}>run.json</Source> }, { head: t("Independent check", "獨立核對"), cell: ([name]) => { const status = manifest.status[name]; return status ? (status.independentCheck === "verified" ? t("done", "完成") : t("in progress", "進行中")) : t("covered by the prediction check", "已由預測核對涵蓋"); } }]} />
      <Note>{t("Some branches were rebased after a run, so a recorded code commit may not exist on GitHub. The check records list the matching commits.", "部分分支在執行後曾重定基底，紀錄中的程式 commit 不一定存在於 GitHub，對照見各核對紀錄。")}</Note>
      <Note>{t("This site describes research commit ", "本站描述的研究版本為 ")}<Commit hash={manifest.sourceRevision} />{t(". Its JSON is generated from the committed CSV and JSONL files, with every value checked against them: ", "。網站 JSON 由已提交的 CSV 與 JSONL 產生，每個數值都與來源核對：")}
        <a href={`${import.meta.env.BASE_URL}data/manifest.json`}>manifest.json</a>{t(" lists all ", " 列出全部 ")}{Object.keys(manifest.sources).length}{t(" sources with their SHA-256.", " 個來源與 SHA-256。")}</Note>
    </>
  );
}

export default function Methods() {
  const t = useT();
  const explore = useData("explore.json"), manifest = useData("manifest.json"), corpus = useData("corpus/clinc150.json");
  return (
    <div className="page">
      <PageHead title={t("Methods & limits", "方法與限制")} jumps={[
        { id: "claims", label: t("What can be said", "能說與不能說") }, { id: "criteria", label: t("Criteria", "判準") }, { id: "measures", label: t("Data and metrics", "資料與指標") }, { id: "derivation", label: t("Derivation", "推導") }, { id: "evidence", label: t("Kinds of evidence", "證據類型") }, { id: "explorations", label: "E1–E9" }, { id: "sources", label: t("Sources", "來源") }]}>
        <p>{t("The rules behind every number on this site, and the claims those numbers do not support.", "本站每個數字背後的規則，以及這些數字不支持的說法。")}</p>
      </PageHead>
      <Section id="claims" title={t("What can and cannot be said", "能說與不能說的")}>
        <div className="panels two">
          <div><h3>{t("Supported here", "這裡支持的說法")}</h3><ul className="points">
            <li>{t("In CLINC150 and WOS, with these five representations and evenly spread exact copies, mean pairwise distance and Vendi q = ∞ often rise although distinct texts are lost.", "在 CLINC150 與 WOS、這五種表示與均勻分散的完全重複下，相異文字減少時，平均成對距離與 Vendi q = ∞ 仍經常上升。")}</li>
            <li>{t("The expected change of pairwise distance is negative and can be derived exactly for this design.", "在此設計下，平均成對距離的期望變化為負，可以精確推導。")}</li>
            <li>{t("From CLINC150 to WOS, 100 target texts plus the formula predict reversal rates better than reusing the old rates.", "由 CLINC150 到 WOS，100 篇目標資料加公式，比直接沿用舊反轉率準。")}</li>
            <li>{t("The formula performs practically the same as simulating with the same 100 texts and rescaling.", "公式與「用相同 100 篇模擬再縮放」實務上相當。")}</li>
            <li>{t("In CLINC150, 100 texts from ten classes still beat always guessing 50% at n = 4,500, mostly thanks to TF-IDF.", "在 CLINC150，10 類的 100 篇用到 n = 4,500 時，仍優於一律猜 50%，優勢多半來自 TF-IDF。")}</li>
          </ul></div>
          <div><h3>{t("Not supported", "不支持的說法")}</h3><ul className="points">
            <li>{t("That these rises were first found or first measured here. Mironov and Prokhorenkova (2025) gave counterexamples for pairwise distance and Vendi Score, and Ban et al. (2026, GKD) measured reversal rates under single duplications on image embeddings.", "首次發現或首次量測這種上升。Mironov 與 Prokhorenkova（2025）已對平均成對距離與 Vendi Score 舉出反例，Ban 等人（2026，GKD）也已在影像向量上量過單筆複製的反轉率。")}</li>
            <li>{t("That the true reversal rate must approach 50% as n grows. Only the approximation does, with its parameters held fixed.", "n 變大時實際反轉率必然接近 50%。只有參數固定時的近似式如此。")}</li>
            <li>{t("That pairwise distance is systematically inverted, or that larger models are worse.", "平均成對距離系統性反向，或模型越大越糟。")}</li>
            <li>{t("That nearest neighbor distance reliably detects any redundancy, or that Vendi q = ∞ equals pairwise distance. Its fall in all 900 uniform pairs of experiment C is an observation, not a property of every dataset or replacement design.", "平均最近鄰距離能可靠偵測任何冗餘，或 Vendi q = ∞ 等同平均成對距離。它在實驗 C 的 900 組均勻配對中都下降，這是觀察結果，不是任何資料或替換方式下的性質。")}</li>
            <li>{t("That mean-centering repairs a metric.", "去均值能修正指標。")}</li>
            <li>{t("That the formula beats direct simulation, has no error of its own, or works with only 50 texts.", "公式比直接模擬準、公式本身沒有誤差，或校準可以減到 50 篇。")}</li>
            <li>{t("Anything about paraphrases, near duplicates, other languages, or training language models.", "任何關於改寫、近重複、其他語言或語言模型訓練成效的結論。")}</li>
          </ul></div>
        </div>
      </Section>
      <Section id="criteria" title={t("Two criteria, two assumptions", "兩個判準，兩個假設")}>
        <ul className="points">
          <li><b>{t("Uniqueness (P1).", "唯一性（P1）。")}</b> {t("Replace a distinct text by a copy of one already in the set, and the score should fall. A rise beyond the numerical tolerance is a reversal. Ties stay in the denominator and do not count as reversals.", "把一筆相異文字換成集合中已有文字的複本，分數應下降。上升超過數值容差稱為反轉。持平計入分母，但不算反轉。")}</li>
          <li><b>{t("Balance (P2).", "均衡度（P2）。")}</b> {t("With the total and the distinct texts fixed, more concentrated copies should score lower. This assumes that every distinct text is its own class. Without that assumption, a higher score is not an error.", "總數與相異文字都固定時，複本越集中，分數應越低。這假設每筆相異文字自成一類。不接受這個假設，較高的分數就不是錯誤。")}</li>
          <li>{t("Tolerance: 10⁻¹⁰ + 10⁻⁸ × |reference score|. The reference is the clean set for P1 and the uniform version for P2. Directions are decided on full precision, never on rounded numbers.", "容差為 10⁻¹⁰ + 10⁻⁸ × |參照分數|。P1 以乾淨集合為參照，P2 以均勻版為參照。方向以完整精度判定，不用四捨五入後的數字。")}</li>
        </ul>
      </Section>
      <Section id="measures" title={t("Data, representations and metrics", "資料、文字表示與指標")}>
        <Load files={[corpus, manifest]}>{(c, m) => (
          <DataTable caption={t("Corpora after cleaning", "清洗後的語料")} rows={[
            { name: "CLINC150", texts: m.datasets.clinc150.rows, classes: t("150 intents in 10 domains", "10 個領域、150 個意圖"), rule: t("Duplicates removed. Texts that appear under two intents dropped.", "移除重複，跨意圖重複的文字全部排除。"), licence: <a href={c.licence.file} target="_blank" rel="noreferrer">{c.licence.name}</a> },
            { name: "WOS-46985", texts: m.datasets.wos.rows, classes: t("134 subdomains in 7 domains", "7 個領域、134 個子領域"), rule: t("Duplicates, conflicting labels and abstracts above 256 tokens dropped.", "移除重複、標籤矛盾與超過 256 tokens 的摘要。"), licence: <a href="https://doi.org/10.17632/9rw3vkcfy4.6" target="_blank" rel="noreferrer">CC BY 4.0</a> }]} columns={[
              { head: t("Corpus", "語料"), cell: (r) => r.name }, { head: t("Texts", "篇數"), cell: (r) => count(r.texts), numeric: true }, { head: t("Labels", "標籤"), cell: (r) => r.classes }, { head: t("Cleaning", "清洗"), cell: (r) => r.rule }, { head: t("Licence", "授權"), cell: (r) => r.licence }]} />
        )}</Load>
        <DataTable caption={t("Representations. Neural models ran once on one NVIDIA L4 in FP32; scores use Float64.", "文字表示。神經模型在同一張 NVIDIA L4 以 FP32 各執行一次，計分使用 Float64。")} rows={MODELS} columns={[
          { head: t("Name here", "本站名稱"), cell: (r) => r.name }, { head: t("Model", "模型"), cell: (r) => <code>{r.model}</code> }, { head: t("Dimensions", "維度"), cell: (r) => r.dimension, numeric: true }, { head: t("Pooling", "Pooling"), cell: (r) => t(...r.pooling) }]} />
        <div className="prose" style={{ marginTop: 24 }}>
          <p>{t("Every text becomes a unit vector. Distance is one minus cosine similarity, clipped to the valid range, with the distance to itself set to 0.", "每筆文字轉為單位向量。距離為 1 減餘弦相似度，相似度截至有效範圍，自身距離設為 0。")}</p>
          <ul>
            <li><b>{t("Mean pairwise distance", "平均成對距離")}</b>{t(": the average over all pairs.", "：所有點對的平均。")}</li>
            <li><b>{t("Mean nearest neighbor distance", "平均最近鄰距離")}</b>{t(": each text's distance to the closest other text, averaged.", "：每筆到最近另一筆的距離，再取平均。")}</li>
            <li><b>Vendi Score</b>{t(": λ are the eigenvalues of the similarity matrix divided by n. The core experiments use q = 1; the follow-up adds q = 2 and q = ∞.", "：λ 是相似度矩陣除以 n 的特徵值。核心實驗使用 q = 1，後續研究加入 q = 2 與 q = ∞。")}<VendiFormula /></li>
          </ul>
          <p>{t("Mean-centered vectors subtract the corpus mean and are normalized again. They serve as a diagnostic only.", "去均值向量是減去全語料平均後重新正規化，只作診斷。")}</p>
        </div>
      </Section>
      <Section id="derivation" title={t("Derivation", "推導")} intro={<p>{t("Everything below assumes uniform replacement within classes of equal size, each source copied once. It does not cover concentrated copies.", "以下假設各類等大、類內均勻替換、每個來源只多複製一次，不適用於集中複製。")}</p>}>
        <Details summary={t("1. An exact identity for one replacement", "1. 單次替換的精確恆等式")}><div className="prose"><p>{t("Let D hold the distances of the clean set and let e record how many copies each position gains or loses: −1 if removed, +1 if copied, 0 otherwise. Contaminated minus clean is then exactly", "令 D 為乾淨集合的距離矩陣，e 記錄每個位置增減的份數：移除為 −1，被複製為 +1，其餘為 0。污染減乾淨恰為")}</p><IdentityFormula /></div></Details>
        <Details summary={t("2. The expected change is negative", "2. 期望變化為負")}><div className="prose"><p>{t("Within a class of b texts, e averages to 0, has variance 2r, and two positions have covariance −2r/(b − 1). Classes are independent. The linear term vanishes on average and the quadratic term leaves", "在 b 篇的類別內，e 的平均為 0，變異數為 2r，兩個位置的共變異為 −2r/(b − 1)，各類彼此獨立。線性項平均為零，二次項留下")}</p><ExpectedFormula /></div></Details>
        <Details summary={t("3. How often a single replacement goes up", "3. 單次替換有多常上升")}><div className="prose"><p>{t("The linear term has standard deviation 2√(2rn) s⁺/(n − 1). Keeping the mean above, ignoring the fluctuation of the quadratic term and treating the rest as normal gives", "線性項的標準差為 2√(2rn) s⁺/(n − 1)。保留上面的平均，忽略二次項的波動，並將其餘視為常態，得到")}</p><ReversalFormula /><p>{t("s⁺ divides by the number of calibration texts N and counts each text's zero distance to itself, so s⁺ = (N − 1)/N × s⁻, where s⁻ leaves itself out. The approximation is undefined when s⁺ = 0.", "s⁺ 以校準篇數 N 為分母，並計入每篇到自己的零距離，因此 s⁺ = (N − 1)/N × s⁻，其中 s⁻ 排除自身。s⁺ = 0 時近似無定義。")}</p></div></Details>
        <Details summary={t("4. Nearest neighbor distance under concentrated copies", "4. 集中複製下的平均最近鄰距離")}><div className="prose"><NearestFormula /><p>{t("S_u and S_c are the texts that have copies in the uniform and the concentrated version, and S_c lies inside S_u. The direction follows from the design; strictness needs at least one text that lost its copies to be at a positive distance from every other text.", "S_u 與 S_c 分別是均勻版與集中版中有複本的文字，且 S_c 包含於 S_u。方向由設計決定；要嚴格較高，至少要有一筆失去複本的文字，與其他所有文字的距離都大於零。")}</p></div></Details>
        <Note><Source path="docs/followup/protocol.md">{t("Full derivation and definitions", "完整推導與定義")}</Source></Note>
      </Section>
      <Section id="evidence" title={t("Kinds of evidence", "證據類型")}>
        <DataTable caption={t("How each part came about", "各部分如何產生")} rows={[
          [t("Core A, B, C", "核心實驗 A、B、C"), t("Formal, 780 subsets", "正式實驗，780 份子集"), t("Rescored in FP32 on the same subsets. The rescoring adds no independent samples.", "以相同子集重算 FP32，沒有增加獨立樣本。")],
          ["Step 0, E1–E9", t("Exploratory", "事後探索"), t("Run after the core experiment results were known.", "看過核心實驗結果後才進行。")],
          ["Step 1", t("Formal, descriptive", "正式、描述性"), t("New bases, same corpus, no pass or fail threshold.", "新基底、同一語料，沒有成敗門檻。")],
          ["Step 2", t("One comparison fixed in advance", "一項事前指定的比較"), t("Predictions committed before scoring. All other tables are descriptive.", "預測在計分前提交，其餘表格都是描述。")],
          [t("Step 3, 1 and 3A", "Step 3 實驗 1、3A"), t("Rules fixed before computing", "計算前先定規則"), t("Designed after Step 2; the observed rates were already public.", "在 Step 2 之後設計，實測當時已公開。")],
          [t("Step 3, 2", "Step 3 實驗 2"), t("One comparison fixed in advance", "一項事前指定的比較"), t("CLINC150 at n = 4,500. WOS is descriptive.", "CLINC150，n = 4,500。WOS 只供描述。")],
          [t("Step 3, 3B", "Step 3 實驗 3B"), t("Descriptive", "描述性"), t("Decided after seeing 3A.", "看過 3A 後才決定執行。")],
          [t("Nearest neighbor, balance", "最近鄰距離與均衡度"), t("Property of the design", "設計性質"), t("Proved, so counts are not statistical evidence.", "可由證明得到，組數不是統計證據。")]] as [string, string, string][]} columns={[
            { head: t("Part", "部分"), cell: (r) => r[0] }, { head: t("Kind", "類型"), cell: (r) => r[1] }, { head: t("Note", "說明"), cell: (r) => r[2] }]} />
        <ul className="points" style={{ marginTop: 24 }}>
          <li>{t("Several comparisons come from one base, and bases share texts. Counts of pairs are not counts of independent trials.", "同一基底衍生多個比較，基底之間也共用文字，配對數不等於獨立試驗次數。")}</li>
          <li>{t("Bootstrap intervals resample bases (10,000 draws, 2.5 and 97.5 percentiles). They describe resampling within these data and this sampling design, not new corpora, domains or models. The main Step 2 comparison treats the CLINC150 baseline rates as fixed.", "區間以基底為單位重抽 10,000 次，取 2.5 與 97.5 百分位，只描述這些資料與這個抽樣設計內的重抽，不涵蓋新語料、領域或模型。Step 2 的主要比較把 CLINC150 基準的反轉率當成固定值。")}</li>
          <li>{t("Spearman correlations in the core experiments use 4 or 5 condition means and describe order only. Cliff's delta averages the signs of all 30 × 30 pairs of two conditions; those pairs are not independent observations.", "核心實驗的 Spearman 相關只用 4 或 5 個條件平均，只描述排序。Cliff's delta 是兩個條件全部 30 × 30 對的符號平均，這些配對不是獨立觀測。")}</li>
          <li>{t("Intent and domain labels are proxies for diversity.", "意圖與領域標籤是多樣性的代理。")}</li>
          <li>{t("Independent checks were done by a different AI agent with its own code on the same machine. That is not external replication.", "獨立核對由另一個 AI Agent 在同一台機器上另寫程式完成，不等於外部複現。")}</li>
        </ul>
      </Section>
      <Section id="explorations" title={t("Explorations E1–E9", "探索 E1–E9")}><Load files={[explore]}>{(data) => <Explorations data={data} />}</Load></Section>
      <Section id="sources" title={t("Sources and status", "來源與狀態")}>
        <Load files={[manifest]}>{(data) => <><CheckSummary manifest={data} /><Provenance manifest={data} /></>}</Load>
        <ul className="points" style={{ marginTop: 24 }}>
          <li>{t("CLINC150 example sentences: ", "CLINC150 例句：")}Larson et al. (2019), <a href="https://www.aclweb.org/anthology/D19-1131" target="_blank" rel="noreferrer">An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction</a>, CC BY 3.0{t(", unmodified.", "，未經修改。")}</li>
          <li>WOS-46985: Kowsari et al. (2017), <a href="https://doi.org/10.1109/ICMLA.2017.0-134" target="_blank" rel="noreferrer">HDLTex</a>, CC BY 4.0. {t("No abstract text is published here.", "本站不刊登摘要原文。")}</li>
          <li>{t("Uniqueness axiom: ", "唯一性公理：")}<a href="https://proceedings.mlr.press/v267/mironov25a.html" target="_blank" rel="noreferrer">Mironov &amp; Prokhorenkova (2025)</a>{t(". Balance comes from the variety, balance and disparity framework, as used by ", "。均衡度取自 variety、balance、disparity 的分類，參考 ")}<a href="https://aclanthology.org/2026.emnlp-main.489/" target="_blank" rel="noreferrer">Su et al. (2026)</a>{t("; treating every distinct text as its own class is this study's choice.", "；把每筆相異文字視為一類是本研究的選擇。")}</li>
          <li>{t("Measured reversal rates under single duplications: ", "單筆複製的反轉率量測：")}<a href="https://arxiv.org/abs/2610.19570" target="_blank" rel="noreferrer">Ban et al. (2026), Geometric Kernel Diversity</a></li>
          <li>{t("Coverage: this site shows the core experiments and follow-up Steps 0 to 3. The Vendi q = 2 test of the formula, run after Step 3, is complete but not shown here: ", "涵蓋範圍：本站呈現核心實驗與後續研究 Step 0 至 Step 3。Step 3 之後的 Vendi q = 2 公式檢驗已完成，但不在本站呈現：")}<a href={`${REPOSITORY}/blob/main/docs/followup/q2.md`} target="_blank" rel="noreferrer">{t("q = 2 report", "q = 2 報告")}</a>, <a href={`${REPOSITORY}/blob/main/docs/followup/protocol-q2.md`} target="_blank" rel="noreferrer">{t("protocol", "規格")}</a>, <a href={`${REPOSITORY}/blob/main/docs/followup/verification/q2.md`} target="_blank" rel="noreferrer">{t("checks", "核對")}</a></li>
          <li>{t("Study documents: ", "研究文件：")}<Source path="docs/followup/README.md">{t("overview", "總覽")}</Source>, <Source path="docs/followup/protocol.md">{t("protocol", "規格")}</Source>, <Source path="docs/followup/step3.md">{t("Step 3 report", "Step 3 報告")}</Source>, <Source path="docs/followup/protocol-step3.md">{t("Step 3 protocol", "Step 3 規格")}</Source>, <Source path="docs/followup/verification/step3.md">{t("Step 3 checks", "Step 3 核對")}</Source></li>
          <li>{t("Interface type: IBM Plex, SIL Open Font License 1.1.", "介面字體：IBM Plex，SIL Open Font License 1.1。")}</li>
        </ul>
      </Section>
    </div>
  );
}
