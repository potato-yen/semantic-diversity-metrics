import { tally } from "../src/data/select";
import { choose, current, data, expect, labelProblems, open, pick, test } from "./helpers";

test("the workbench reacts to dragging, keys, copies, lenses and reset", async ({ page }) => {
  await open(page, "overview");
  const names = ["pairwise", "nearest_neighbor", "vendi"];
  const read = () => Promise.all(names.map((name) => page.getByTestId(`bench-${name}`).textContent()));
  const bench = page.getByTestId("bench"), reset = page.getByRole("button", { name: "Reset" });
  const start = await read();
  expect(start).toEqual(["0.97", "0.58", "5.46"]);
  await expect(bench).toContainText("= unchanged");
  const point = page.getByRole("button", { name: "Sentence 8" });
  await point.focus();
  for (let i = 0; i < 5; i += 1) await page.keyboard.press("ArrowLeft");
  expect((await read())[0]).not.toBe(start[0]);
  await reset.click();
  const box = (await point.locator(".spot").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x - 150, box.y + 120, { steps: 4 });
  await page.mouse.up();
  await expect(bench.locator(".lens").first()).toContainText("↓ lower");
  await reset.click();
  expect(await read()).toEqual(start);

  await expect(bench.locator(".question")).toHaveText("How different are any two sentences, on average?");
  await expect(bench.locator(".canvas line")).toHaveCount(28);
  await bench.getByRole("button", { name: /nearest neighbor/ }).click();
  await expect(bench.locator(".canvas line")).toHaveCount(8);
  await expect(bench.locator(".question")).toContainText("closest one");
  await bench.getByRole("button", { name: /Vendi/ }).click();
  await expect(bench.locator(".canvas line")).toHaveCount(0);
  expect(await read()).toEqual(start);

  const replace = page.getByRole("button", { name: "Replace one with a copy" });
  for (let i = 0; i < 4; i += 1) { await expect(replace).toBeEnabled(); await replace.click(); await expect(bench.locator(".canvas text")).toHaveCount(i + 1); }
  await expect(replace).toBeDisabled();
  await expect(page.getByTestId("bench-nearest_neighbor")).toHaveText("0.00");
  await expect(bench).toContainText("straight-line distance and an RBF kernel");
});

test("the workbench fits the first screen of a laptop window", async ({ page }) => {
  for (const [width, height] of [[1530, 680], [1360, 640], [1280, 600]] as const) {
    await page.setViewportSize({ width, height });
    await open(page, "overview");
    const reset = (await page.getByRole("button", { name: "Reset" }).boundingBox())!;
    expect(reset.y + reset.height, `${width} x ${height}`).toBeLessThanOrEqual(height - 8);
  }
  // Dragging still follows the pointer when the canvas is lower than the drawing's own shape.
  const spot = page.getByRole("button", { name: "Sentence 8" }).locator(".spot"), box = (await spot.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 - 80, box.y + box.height / 2 + 60, { steps: 3 });
  await page.mouse.up();
  const after = (await spot.boundingBox())!;
  // WebKit counts the focus outline of the dot in its box, so allow that much.
  expect(Math.abs(after.x - box.x + 80)).toBeLessThan(5);
  expect(Math.abs(after.y - box.y - 60)).toBeLessThan(5);
});

test("the corpus explorer works with the keyboard and mouse and shows licensed sentences", async ({ page }) => {
  await open(page, "overview");
  const corpus = data("corpus/clinc150.json"), card = page.locator(".intent-card");
  await expect(card.locator("h3")).toHaveText("Roll dice");
  await page.getByRole("listbox", { name: /150 intents/ }).focus();
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowRight");
  const intent = corpus.domains[1]!.intents[1]!;
  await expect(card.locator("h3")).toHaveText(intent.name.charAt(0).toUpperCase() + intent.name.slice(1).replaceAll("_", " "));
  await expect(card).toContainText(intent.examples[0]!.text);
  await expect(card).toContainText("CC BY 3.0");
  await page.locator(".lab .dot").first().hover();
  await expect(card).toContainText(corpus.domains[0]!.intents[0]!.examples[0]!.text);
});

test("experiment A draws real subsets and keeps levels apart", async ({ page }) => {
  await open(page, "intent-richness");
  const { subsets } = data("course/ab.json");
  const runner = page.getByTestId("runner");
  await runner.getByRole("button", { name: "Draw one" }).click();
  const id = await current(runner);
  const subset = subsets.find((s) => s.id === id)!;
  await expect(page.getByTestId("readout")).toContainText(subset.scores[1]![0]!.toFixed(4));
  await expect(page.locator(".field .dot.appear")).toHaveCount(subset.intents.length);
  for (const seen of [11, 21, 30]) {
    await runner.getByRole("button", { name: "Draw ten" }).click();
    await expect(runner.locator(".progress")).toHaveText(`${seen} / 30 subsets at this level revealed`);
  }
  await expect(runner.getByRole("button", { name: "Draw one" })).toBeDisabled();
  await choose(page, "Intents", "100");
  await expect(runner.locator(".progress")).toHaveText("0 / 30 subsets at this level revealed");
  await expect(page.getByTestId("runner")).not.toContainText(/rose|fell/);
  await choose(page, "Intents", "30");
  await expect(runner.locator(".progress")).toHaveText("30 / 30 subsets at this level revealed");
  await runner.getByRole("button", { name: "Reset" }).click();
  await expect(runner.locator(".progress")).toHaveText("0 / 30 subsets at this level revealed");
});

test("dropdowns open below their button and work from the keyboard", async ({ page }) => {
  await page.setViewportSize({ width: 1360, height: 760 });
  await open(page, "intent-richness");
  const runner = page.getByTestId("runner"), record = runner.getByRole("combobox", { name: "Revealed record" });
  await expect(record).toBeDisabled();
  await runner.getByRole("button", { name: "Reveal all" }).click();
  await expect(record).toContainText("30. ");
  const scrolled = await page.evaluate(() => scrollY);
  await record.click();
  const list = runner.getByRole("listbox", { name: "Revealed record" });
  const button = (await record.boundingBox())!, box = (await list.boundingBox())!;
  expect(box.y).toBeGreaterThanOrEqual(button.y + button.height);
  await expect(list.getByRole("option").nth(29)).toBeInViewport();
  await page.keyboard.press("Home");
  await expect(list.getByRole("option").first()).toBeInViewport();
  expect(await page.evaluate(() => scrollY)).toBe(scrolled);
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(list).toHaveCount(0);
  await expect(record).toContainText("2. ");
  await expect(record).toBeFocused();

  const representation = page.getByRole("combobox", { name: "Representation" });
  await representation.focus();
  await page.keyboard.type("bge");
  await page.keyboard.press("Enter");
  await expect(representation).toHaveText("BGE-base");
  await representation.click();
  await page.keyboard.press("Home");
  await page.keyboard.press("Escape");
  await expect(representation).toHaveText("BGE-base");
  await representation.click();
  await page.locator("h1").click();
  await expect(page.getByRole("listbox", { name: "Representation" })).toHaveCount(0);

  await page.setViewportSize({ width: 320, height: 700 });
  for (const path of ["robustness", "formula"]) {
    await open(page, path);
    for (const item of await page.locator(".dropdown > button:not(:disabled)").all()) {
      await item.click();
      const shown = (await page.locator(".dropdown ul").boundingBox())!;
      expect(shown.x).toBeGreaterThanOrEqual(0);
      expect(shown.x + shown.width).toBeLessThanOrEqual(320);
      await page.keyboard.press("Escape");
    }
  }
});

test("the duplication demo slides the vector and reverses on the first click", async ({ page }) => {
  await open(page, "duplication");
  const demo = page.getByTestId("reversal"), reset = demo.getByRole("button", { name: "Reset" });
  const value = async (name: string) => Number(await page.getByTestId(`demo-${name}`).textContent());
  const before = [await value("pairwise"), await value("nearest_neighbor")];
  // Collect every pairwise value painted while the vector is on its way.
  await page.evaluate(() => {
    const seen = new Set<string>(), node = document.querySelector("[data-testid=demo-pairwise]")!;
    (window as unknown as { seen: Set<string> }).seen = seen;
    new MutationObserver(() => seen.add(node.textContent ?? "")).observe(node, { characterData: true, subtree: true, childList: true });
  });
  await page.getByRole("button", { name: /Replace −5°/ }).click();
  await expect(demo).toContainText("×2");
  await expect(reset).toBeEnabled();
  expect(await page.evaluate(() => (window as unknown as { seen: Set<string> }).seen.size)).toBeGreaterThan(5);
  expect(await value("pairwise")).toBe(0.3973);
  expect(await value("nearest_neighbor")).toBeLessThan(before[1]!);
  await reset.click();
  await expect(demo.getByRole("button", { name: /Replace −5°/ })).toBeEnabled();
  expect([await value("pairwise"), await value("nearest_neighbor")]).toEqual(before);

  await page.emulateMedia({ reducedMotion: "reduce" });
  await demo.getByRole("button", { name: /Replace −5°/ }).click();
  await expect(reset).toBeEnabled({ timeout: 300 });
});

test("experiment C reaches the formal counts and shows the stored replacements", async ({ page }) => {
  await open(page, "duplication");
  const c = data("course/c.json");
  await choose(page, "Sentences", "Both");
  await choose(page, "Replaced", "All");
  const runner = page.getByTestId("runner");
  await runner.getByRole("button", { name: "Reveal all" }).click();
  await expect(runner.locator(".progress")).toHaveText("180 / 180 pairs revealed");
  for (let m = 0; m < 3; m += 1) {
    const found = tally(c.pairs.map((pair) => pair.direction[4]![m]!));
    await expect(page.getByTestId("tally").locator(".direction-bar").nth(m)).toContainText(`↑ ${found.increase} rose`);
  }
  const id = await current(runner);
  const pair = c.pairs.find((p) => p.id === id)!;
  await page.getByText(`All ${pair.replacements.length} replacements`).click();
  const cells = page.locator("details[open] tbody tr").first();
  await expect(cells).toContainText(String(pair.replacements[0]![0]));
  await expect(cells).toContainText(/(train|val|test):\d{5}/);
  await expect(page.getByTestId("totals")).toContainText("325");
});

test("the memory wall fills to the formal rate and rescoring keeps the pairs", async ({ page }) => {
  await open(page, "robustness");
  const runner = page.getByTestId("runner");
  await runner.getByRole("button", { name: "Draw ten" }).click();
  await expect(page.locator("[data-testid=runner] .field .dot")).toHaveCount(600);
  await runner.getByRole("button", { name: "Reveal all" }).click();
  await expect(runner.locator(".direction-bar")).toContainText("↑ 277 rose");
  await expect(page.getByTestId("stored-result")).toContainText("277/600");
  await expect(runner.locator(".dot.tone-accent")).toHaveCount(277);
  await pick(page, "Metric", "Nearest neighbor distance");
  await expect(runner.locator(".progress")).toHaveText("600 / 600 pairs revealed");
  await expect(runner.locator(".direction-bar")).toContainText("↑ 0 rose");
  await choose(page, "Sentences", "300");
  await expect(runner.locator(".progress")).toHaveText("0 / 300 pairs revealed");
});

test("identical lists are never compared as concentrated copies", async ({ page }) => {
  await open(page, "robustness");
  const section = "#balance", runner = page.getByTestId("runner-p2");
  await choose(page, "Compared with uniform", "Three sources", section);
  await choose(page, "Replaced", "All", section);
  await expect(runner.locator(".progress")).toHaveText("0 / 500 pairs revealed");
  await expect(page.locator(section)).toContainText("100 pairs are left out");
  await choose(page, "Sentences", "300", section);
  await choose(page, "Replaced", "10%", section);
  await expect(runner.locator(".progress")).toHaveText("No comparison exists for this selection.");
  await expect(runner.getByRole("button", { name: "Draw one" })).toBeDisabled();
});

for (const width of [320, 390, 768, 1360]) {
  test(`copy counts stay readable for every intent at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await open(page, "robustness");
    const section = "#balance";
    for (const [n, ratio] of [["300", "30%"], ["300", "50%"], ["600", "10%"], ["600", "50%"]] as const) {
      await choose(page, "Sentences", n, section);
      await choose(page, "Replaced", ratio, section);
      const each = (Number(n) / 10) * (parseInt(ratio) / 100);
      await expect(page.locator(section)).toContainText(`Three sources · ×${1 + each / 3} each`);
      await expect(page.locator(section)).toContainText(`One source · ×${1 + each}`);
      for (let i = 0; i < 10; i += 1) {
        await pick(page.locator(section), "Intent", i);
        expect(await labelProblems(page, section), `${n} ${ratio} intent ${i}`).toEqual([]);
      }
    }
  });
}

test("figures stay readable after everything is revealed on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 800 });
  for (const path of ["intent-richness", "duplication", "robustness", "prediction", "formula"]) {
    await open(page, path);
    for (const name of ["Reveal all", "Predict", "Reveal empirical"]) for (const button of await page.getByRole("button", { name, exact: true }).all()) if (await button.isEnabled()) await button.click();
    for (const box of await page.locator(".checks input").all()) await box.check();
    await page.locator("details").evaluateAll((nodes) => nodes.forEach((node) => { (node as HTMLDetailsElement).open = true; }));
    await expect(page.locator(".loading")).toHaveCount(0);
    expect(await labelProblems(page), path).toEqual([]);
  }
});

test("values stay inside their rows on a phone after they change", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const outside = () => page.locator(".values > div, .readout > div, .slider").evaluateAll((rows) => rows.flatMap((row) =>
    [...row.children].filter((cell) => cell.getBoundingClientRect().right > row.getBoundingClientRect().right + 1 || cell.scrollWidth > cell.clientWidth + 1).map((cell) => cell.textContent)));
  await open(page, "prediction");
  await choose(page, "Replaced", "50%");
  for (const name of ["Predict", "Reveal empirical"]) { await page.getByRole("button", { name, exact: true }).click(); await expect(page.getByTestId("predicted")).toHaveText("17.22%"); expect(await outside()).toEqual([]); }
  await open(page, "intent-richness");
  await page.getByRole("button", { name: "Draw one" }).click();
  expect(await outside()).toEqual([]);
  await open(page, "formula");
  await page.getByTestId("formula-lab").getByRole("slider").first().fill("5");
  expect(await outside()).toEqual([]);
});

test("predictions come first and never outlive their question", async ({ page }) => {
  await open(page, "prediction");
  const p = data("step2/predictions.json"), r = data("step2/results.json"), b = data("step2/baseline.json");
  const desk = page.getByTestId("prediction-desk");
  await pick(page, "WOS base", "t = 17");
  await expect(desk.getByRole("button", { name: "Reveal empirical" })).toBeDisabled();
  await expect(page.getByTestId("predicted")).toHaveText("–");
  await desk.getByRole("button", { name: "Predict" }).click();
  const predicted = p.predicted.minilm[17]![1]!, actual = r.increased.minilm[17]![1]! / r.draws;
  await expect(page.getByTestId("predicted")).toHaveText(`${(predicted * 100).toFixed(2)}%`);
  await expect(page.getByTestId("d-w")).toHaveText(p.dW.minilm[17]!.toFixed(4));
  await expect(page.getByTestId("actual")).toHaveText("–");
  await desk.getByRole("button", { name: "Reveal empirical" }).click();
  await expect(page.getByTestId("actual")).toHaveText(`${(actual * 100).toFixed(2)}%`);
  await expect(page.getByTestId("formula-error")).toHaveText(`${(Math.abs(predicted - actual) * 100).toFixed(2)} pp`);
  await expect(page.getByTestId("baseline-error")).toHaveText(`${(Math.abs(b.rates.minilm[1]! - actual) * 100).toFixed(2)} pp`);
  await choose(page, "Replaced", "50%");
  await expect(page.getByTestId("predicted")).toHaveText("–");
  await expect(page.getByTestId("actual")).toHaveText("–");
});

test("step 3 separates datasets and parts", async ({ page }) => {
  await open(page, "formula");
  await expect(page.getByTestId("exp2-primary")).toContainText("−4.29 pp95% interval [−4.39, −4.20]");
  await choose(page, "Texts, n", "4,500", "#scale");
  await expect(page.getByTestId("scale-readout")).toContainText("44.69%");
  await choose(page, "Dataset", "WOS", "#scale");
  await expect(page.locator("#scale fieldset.segmented", { hasText: "Texts, n" }).locator("label")).toHaveText(["600", "1,200", "2,400"]);
  await expect(page.locator("#scale")).toContainText("WOS is descriptive");
  await expect(page.locator("#scale .check").first()).toHaveAttribute("data-state", "verified");
  await expect(page.locator("#methods .check")).toHaveAttribute("data-state", "verified");
  await expect(page.locator("#cost .check").nth(0)).toHaveAttribute("data-state", "verified");
  await expect(page.locator("#cost .check").nth(1)).toHaveAttribute("data-state", "verified");
  await choose(page, "Calibration texts", "100", "[data-testid=exp3a]");
  await expect(page.getByTestId("exp3a")).toContainText("1.35 pp");
  await choose(page, "Calibration texts", "100", "[data-testid=exp3b]");
  await expect(page.getByTestId("exp3b")).toContainText("1.43 pp");
});

test("the methods page names every checked experiment", async ({ page }) => {
  await open(page, "methods");
  await expect(page.getByTestId("check-summary")).toContainText("Step 3 Experiment 2, Step 3 Experiment 3A, Step 3 Experiment 3B.");
  await expect(page.getByTestId("check-summary")).not.toContainText("in progress");
});

test("the formula lab recomputes from its sliders", async ({ page }) => {
  await open(page, "formula");
  const rate = page.getByTestId("lab-rate"), before = parseFloat((await rate.textContent()) as string);
  await page.getByTestId("formula-lab").getByRole("slider").first().fill("4.5");
  expect(parseFloat((await rate.textContent()) as string)).toBeGreaterThan(before);
  await choose(page, "Replaced share", "50%", "[data-testid=formula-lab]");
  await expect(page.getByTestId("lab-change")).toContainText("−");
});

test("experiments respond to touch", async ({ browser }) => {
  const context = await browser.newContext({ viewport: { width: 390, height: 800 }, hasTouch: true, isMobile: true, baseURL: "http://localhost:4173/semantic-diversity-metrics/" });
  const page = await context.newPage();
  await open(page, "robustness");
  await page.getByTestId("runner").getByRole("button", { name: "Reveal all" }).tap();
  const wall = page.getByTestId("runner").getByRole("listbox");
  const box = await wall.boundingBox();
  if (!box) throw new Error("No wall");
  await wall.tap({ position: { x: 40, y: 60 } });
  await expect(page.locator(".tooltip")).toBeVisible();
  const tip = await page.locator(".tooltip").boundingBox();
  expect(tip!.x).toBeGreaterThanOrEqual(0);
  expect(tip!.x + tip!.width).toBeLessThanOrEqual(390);
  await context.close();
});
