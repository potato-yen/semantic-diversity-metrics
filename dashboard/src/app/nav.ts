import type { Translate } from "../i18n/locale";

export interface NavItem { path: string; en: string; zh: string; note?: [string, string] }
export interface NavGroup { title?: [string, string]; items: NavItem[] }

export const NAVIGATION: NavGroup[] = [
  { items: [{ path: "/overview", en: "Overview", zh: "總覽" }] },
  {
    title: ["Core experiments", "核心實驗"],
    items: [
      { path: "/intent-richness", en: "Intent richness", zh: "意圖豐富度", note: ["Experiment A", "實驗 A"] },
      { path: "/domain-breadth", en: "Domain breadth", zh: "領域廣度", note: ["Experiment B", "實驗 B"] },
      { path: "/duplication", en: "Duplication", zh: "完全重複", note: ["Experiment C", "實驗 C"] },
    ],
  },
  {
    title: ["Follow-up", "後續研究"],
    items: [
      { path: "/robustness", en: "Robustness", zh: "穩健性", note: ["Step 1", "Step 1"] },
      { path: "/prediction", en: "Prediction", zh: "事前預測", note: ["Step 2", "Step 2"] },
      { path: "/formula", en: "Formula evaluation", zh: "公式檢驗", note: ["Step 3", "Step 3"] },
    ],
  },
  { items: [{ path: "/methods", en: "Methods & limits", zh: "方法與限制" }] },
];
export const label = (t: Translate, item: NavItem) => t(item.en, item.zh);
export const PAGES = NAVIGATION.flatMap((group) => group.items);
export const REPOSITORY = "https://github.com/potato-yen/semantic-diversity-metrics";
