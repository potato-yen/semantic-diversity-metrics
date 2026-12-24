// Save review screenshots of a running preview: node scripts/screenshots.mjs [filter] [--full]
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's Chromium.
import { mkdirSync } from "node:fs";
import { chromium } from "@playwright/test";

const url = process.env.BASE_URL ?? "http://localhost:4173/semantic-diversity-metrics/";
const pages = ["", "overview", "intent-richness", "domain-breadth", "duplication", "robustness", "prediction", "formula", "methods"];
const variants = [
  ["desktop", 1360, 850, "en", "light"], ["mobile", 390, 844, "en", "light"],
  ["desktop-dark-zh", 1360, 850, "zh", "dark"], ["mobile-dark-zh", 390, 844, "zh", "dark"],
];
const filter = process.argv.slice(2).filter((value) => !value.startsWith("--"));
const fullPage = process.argv.includes("--full");
mkdirSync("screenshots", { recursive: true });
const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
for (const [name, width, height, locale, theme] of variants) {
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
  await context.addInitScript(([l, t]) => { localStorage.setItem("sdm-locale", l); localStorage.setItem("sdm-theme", t); }, [locale, theme]);
  for (const path of pages) {
    const id = `${path || "landing"}-${name}`;
    if (filter.length && !filter.every((part) => id.includes(part))) continue;
    const page = await context.newPage();
    page.on("console", (message) => { if (message.type() === "error") console.log(id, message.text()); });
    page.on("pageerror", (error) => console.log(id, error.message));
    await page.goto(`${url}#/${path}`);
    await page.waitForLoadState("networkidle");
    for (const button of await page.locator("[data-testid=runner] button.primary").all()) if (await button.isEnabled()) await button.click();
    await page.evaluate(() => scrollTo(0, 0));
    await page.waitForTimeout(900);
    await page.screenshot({ path: `screenshots/${id}.png`, fullPage: fullPage && path !== "" });
    await page.close();
  }
  await context.close();
}
await browser.close();
