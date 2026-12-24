import AxeBuilder from "@axe-core/playwright";
import { expect, open, PAGES, test } from "./helpers";

test("reads from the landing page through every page", async ({ page }) => {
  await open(page, "");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Semantic Diversity Metrics");
  await page.getByRole("link", { name: "Explore the research" }).click();
  await expect(page).toHaveURL(/#\/overview$/);
  const links = page.locator(".sidebar nav a");
  await expect(links).toHaveCount(PAGES.length);
  for (let i = 0; i < PAGES.length; i += 1) {
    await links.nth(i).click();
    await expect(page).toHaveURL(new RegExp(`#/${PAGES[i]}$`));
    await expect(links.nth(i)).toHaveAttribute("aria-current", "page");
    await expect(page.locator(".loading")).toHaveCount(0);
    if (i > 0) await expect(page.locator("main")).toBeFocused();
  }
  await page.goBack();
  await expect(page).toHaveURL(/#\/formula$/);
  await page.reload();
  await expect(page.locator("h1")).toHaveText("Where does the formula earn its keep?");
});

for (const locale of ["en", "zh"]) for (const width of [320, 390, 768, 1360]) {
  test(`has no horizontal overflow at ${width}px in ${locale}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 });
    for (const path of ["", ...PAGES]) {
      await open(page, path, { locale });
      // Open every disclosure, because hidden tables and charts must fit as well.
      await page.locator("details").evaluateAll((nodes) => nodes.forEach((node) => { (node as HTMLDetailsElement).open = true; }));
      const result = await page.evaluate(() => ({
        overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        hidden: [document.documentElement, document.body, document.querySelector("main")].some((node) => node && getComputedStyle(node).overflowX === "hidden"),
      }));
      expect(result, path).toEqual({ overflow: 0, hidden: false });
      // Text of every figure must stay inside its own drawing.
      const outside = await page.locator(".plot svg, .field svg").evaluateAll((nodes) => nodes.flatMap((svg) => {
        const frame = svg.getBoundingClientRect();
        return [...svg.querySelectorAll("text")].filter((text) => { const box = text.getBoundingClientRect(); return box.left < frame.left - 1 || box.right > frame.right + 1; }).map((text) => text.textContent);
      }));
      expect(outside, path).toEqual([]);
      const overlapping = await page.locator(".plot svg, .field svg, .circle").evaluateAll((nodes) => nodes.flatMap((svg) => {
        const boxes = [...svg.querySelectorAll("text")].map((text) => ({ text: text.textContent, box: text.getBoundingClientRect() })).filter((item) => item.box.width > 0);
        return boxes.flatMap((a, i) => boxes.slice(i + 1).filter((b) =>
          Math.min(a.box.right, b.box.right) - Math.max(a.box.left, b.box.left) > 2 && Math.min(a.box.bottom, b.box.bottom) - Math.max(a.box.top, b.box.top) > 5).map((b) => `${a.text} | ${b.text}`));
      }));
      expect(overlapping, path).toEqual([]);
    }
  });
}

for (const theme of ["light", "dark"]) {
  test(`passes automated accessibility checks in ${theme}`, async ({ page }) => {
    test.setTimeout(120_000);
    for (const path of ["", ...PAGES]) {
      await open(page, path, { theme, locale: theme === "dark" ? "zh" : "en" });
      const { violations } = await new AxeBuilder({ page }).analyze();
      expect(violations.map((v) => `${path}: ${v.id} ${v.nodes.slice(0, 2).map((n) => n.target).join(" ")}`)).toEqual([]);
    }
  });
}

test("remembers language and theme and sets the document language", async ({ page }) => {
  await open(page, "overview");
  await page.getByRole("button", { name: /切換為繁體中文/ }).click();
  await page.getByRole("button", { name: "切換為深色主題" }).click();
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("lang", "zh-Hant");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await expect(page.locator("h1")).toHaveText("三種計算多樣性的方式");
});

test("opens the same navigation in a drawer on phones", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  await open(page, "overview");
  const menu = page.getByRole("button", { name: "Menu" });
  await menu.click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(menu).toBeFocused();
  await menu.click();
  await page.getByRole("dialog").getByRole("link", { name: /Prediction/ }).click();
  await expect(page.getByRole("dialog")).toBeHidden();
  await expect(page).toHaveURL(/#\/prediction$/);
});

test("stops the vector field when reduced motion is requested", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await open(page, "");
  const frame = () => page.locator("canvas").evaluate((node) => (node as HTMLCanvasElement).toDataURL());
  await page.waitForTimeout(300);
  const first = await frame();
  await page.waitForTimeout(500);
  expect(await frame()).toBe(first);
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.waitForTimeout(800);
  expect(await frame()).not.toBe(first);
});

test("reports a missing data file instead of showing numbers", async ({ page, quiet }) => {
  await page.route("**/data/course/c.json", (route) => route.fulfill({ status: 500, body: "" }));
  await open(page, "duplication");
  await expect(page.getByRole("alert")).toContainText("course/c.json: HTTP 500");
  await expect(page.getByTestId("totals")).toHaveCount(0);
  await page.unroute("**/data/course/c.json");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByTestId("totals")).toContainText("325");
  quiet.splice(0, quiet.length, ...quiet.filter((text) => !text.includes("500")));
});

test("jumps straight to results without breaking the route", async ({ page }) => {
  await open(page, "duplication");
  await page.locator(".jumps").getByRole("button", { name: "Full results" }).click();
  await expect(page.locator("#results")).toBeFocused();
  await expect(page).toHaveURL(/#\/duplication$/);
});
