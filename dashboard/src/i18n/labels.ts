import type { Arrangement, DatasetName, Direction, Family, Kind, Method, Metric, RepresentationOrAll, ScalePredictor } from "../data/contracts";
import type { Translate } from "./locale";

/** Model names are proper nouns and stay the same in both languages. */
export const REPRESENTATION_NAMES: Record<Exclude<RepresentationOrAll, "all">, string> = {
  tfidf: "TF-IDF", minilm: "MiniLM", bge: "BGE-base", qwen: "Qwen3-0.6B", qwen4b: "Qwen3-4B",
};
export const representationName = (t: Translate, name: RepresentationOrAll) =>
  name === "all" ? t("All five", "五種合併") : REPRESENTATION_NAMES[name];

export const metricName = (t: Translate, metric: Metric) => ({
  pairwise: t("Pairwise distance", "平均成對距離"),
  nearest_neighbor: t("Nearest neighbor distance", "平均最近鄰距離"),
  vendi: t("Vendi Score, q = 1", "Vendi Score，q = 1"),
  q2: t("Vendi Score, q = 2", "Vendi Score，q = 2"),
  qinf: t("Vendi Score, q = ∞", "Vendi Score，q = ∞"),
})[metric];
export const metricShort = (t: Translate, metric: Metric) => ({
  pairwise: t("Pairwise", "成對距離"), nearest_neighbor: t("Nearest neighbor", "最近鄰距離"),
  vendi: "Vendi q=1", q2: "Vendi q=2", qinf: "Vendi q=∞",
})[metric];

export const directionName = (t: Translate, direction: Direction) => ({
  increase: t("rose", "上升"), tie: t("tied", "持平"), decrease: t("fell", "下降"),
})[direction];
export const ARROWS: Record<Direction, string> = { increase: "↑", tie: "＝", decrease: "↓" };

export const kindName = (t: Translate, kind: Kind) => (kind === "raw" ? t("Raw", "原始向量") : t("Mean-centered", "去均值"));
export const arrangementName = (t: Translate, arrangement: Arrangement) => ({
  uniform: t("Uniform copies", "均勻複製"), 3: t("Three sources", "三個來源"), 1: t("One source", "單一來源"),
})[arrangement];
export const datasetName = (name: DatasetName) => (name === "clinc150" ? "CLINC150" : "WOS");

export const excludedName = (t: Translate, family: Family) => (family === "none"
  ? t("All five representations", "五種表示")
  : t("Without ", "排除 ") + { tfidf: "TF-IDF", minilm: "MiniLM", bge: "BGE", qwen: t("both Qwen", "兩款 Qwen") }[family]);

export const methodName = (t: Translate, method: Method | "fixed") => ({
  formula: t("Formula", "解析公式"),
  A: t("A · Simulate, unscaled", "A · 直接模擬，不縮放"),
  B: t("B · Simulate, rescaled by √n", "B · 直接模擬，√n 縮放"),
  C: t("C · Mean of the other 99 bases", "C · 其他 99 個基底平均"),
  fixed: t("CLINC150 baseline", "CLINC150 固定基準"),
})[method];

export const predictorName = (t: Translate, name: ScalePredictor | "empirical") => ({
  empirical: t("Observed", "實測"),
  fixed: t("Fixed 100 texts", "固定 100 篇"),
  growing: t("Growing calibration", "校準隨類別增加"),
  known: t("Known parameters (diagnostic)", "參數已知（僅供診斷）"),
  fifty: t("Always 50%", "一律 50%"),
  carry: t("Carry the n = 600 rate", "沿用 n = 600 實測"),
  scaled_carry: t("Carry, rescaled by √n", "沿用並以 √n 縮放"),
})[name];

const DOMAINS_ZH: Record<string, string> = {
  auto_and_commute: "汽車與通勤", banking: "銀行", credit_cards: "信用卡", home: "居家",
  kitchen_and_dining: "廚房與餐飲", meta: "助理設定", small_talk: "閒聊", travel: "旅遊",
  utility: "實用工具", work: "工作",
};
export const domainName = (t: Translate, name: string) => t(
  (name.charAt(0).toUpperCase() + name.slice(1)).replaceAll("_", " "), DOMAINS_ZH[name] ?? name);
