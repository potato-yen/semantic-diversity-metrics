import { readFileSync } from "node:fs";
import { expect, test as base, type Locator, type Page } from "@playwright/test";
import type { Files } from "../src/data/contracts";

export const PAGES = ["overview", "intent-richness", "domain-breadth", "duplication", "robustness", "prediction", "formula", "methods"];
export const data = <P extends keyof Files>(path: P): Files[P] => JSON.parse(readFileSync(`public/data/${String(path)}`, "utf8")) as Files[P];

/** Every test fails on an uncaught error or a console error. */
export const test = base.extend<{ quiet: string[] }>({
  quiet: [async ({ page }, use) => {
    const problems: string[] = [];
    page.on("pageerror", (error) => problems.push(error.message));
    page.on("console", (message) => { if (message.type() === "error") problems.push(message.text()); });
    await use(problems);
    expect(problems).toEqual([]);
  }, { auto: true }],
});
export { expect };

export async function open(page: Page, path: string, options: { locale?: string; theme?: string } = {}) {
  await page.addInitScript(({ locale, theme }) => {
    if (sessionStorage.getItem("seeded")) return;
    sessionStorage.setItem("seeded", "1");
    if (locale) localStorage.setItem("sdm-locale", locale);
    if (theme) localStorage.setItem("sdm-theme", theme);
  }, options);
  await page.goto(`./#/${path}`);
  if (path) await expect(page.locator("h1")).toBeVisible();
  await expect(page.locator(".loading")).toHaveCount(0);
}
/** Labels that leave their drawing or cover each other, for every figure inside a scope. */
export const labelProblems = (page: Page, scope = "body") => page.locator(scope).locator(".plot svg, .field svg, .circle").evaluateAll((nodes) => nodes.flatMap((svg) => {
  const frame = svg.getBoundingClientRect();
  const boxes = [...svg.querySelectorAll("text")].map((text) => ({ text: text.textContent, box: text.getBoundingClientRect() })).filter((item) => item.box.width > 0);
  const outside = svg.classList.contains("circle") ? [] : boxes.filter(({ box }) => box.left < frame.left - 1 || box.right > frame.right + 1).map(({ text }) => `outside: ${text}`);
  const covered = boxes.flatMap((a, i) => boxes.slice(i + 1).filter((b) =>
    Math.min(a.box.right, b.box.right) - Math.max(a.box.left, b.box.left) > 2 && Math.min(a.box.bottom, b.box.bottom) - Math.max(a.box.top, b.box.top) > 5).map((b) => `overlap: ${a.text} | ${b.text}`));
  return [...outside, ...covered];
}));

/** Open a dropdown and pick an option by its text or position. */
export async function pick(scope: Page | Locator, label: string, option: string | number) {
  const button = scope.getByRole("combobox", { name: label, exact: true }).first();
  await button.click();
  const items = scope.getByRole("listbox", { name: label, exact: true }).getByRole("option");
  await (typeof option === "number" ? items.nth(option) : items.getByText(option, { exact: true })).click();
  await expect(button).toHaveAttribute("aria-expanded", "false");
}
export const current = (scope: Locator) => scope.getByRole("combobox", { name: "Revealed record" }).getAttribute("data-value");

export const choose = (page: Page, legend: string, option: string, scope = "body") =>
  page.locator(scope).locator("fieldset.segmented", { hasText: legend }).first().locator("label", { hasText: new RegExp(`^${option}$`) }).click();
