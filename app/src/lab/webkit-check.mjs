// Run on the parallel GPU lane from the project root. Builds only the requested entry into scratch.
import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { build, preview } from "vite";
import { quietBrowser } from "../../../tools/browser.mjs";

const { webkit } = await quietBrowser();

const root = fileURLToPath(new URL("../../", import.meta.url));
const stills = fileURLToPath(new URL("../../../review/lab/", import.meta.url));
const outDir = await mkdtemp(join(tmpdir(), "de-kat-lab-"));
let server, browser;
try {
  await mkdir(stills, { recursive: true });
  await build({ root, configFile: false, publicDir: false, base: "./", logLevel: "warn",
    build: { outDir, emptyOutDir: true, target: "es2022", rolldownOptions: { input: join(root, "lab.html") } } });
  server = await preview({ root, configFile: false, build: { outDir }, preview: { host: "127.0.0.1", port: 0 }, logLevel: "warn" });
  browser = await webkit.launch();
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
  const page = await ctx.newPage(), errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.setDefaultTimeout(15_000);
  const seen = async (id, value) => page.waitForFunction(([id, value]) => document.getElementById(id).textContent.includes(value), [id, value]);
  const shot = async name => {
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "horizontal overflow in " + name);
    await page.screenshot({ path: join(stills, name + ".png") });
  };
  await page.goto("http://127.0.0.1:" + server.httpServer.address().port + "/lab.html");
  await page.waitForFunction(() => !document.getElementById("pause").disabled);
  const initialSource = await page.locator("#source").innerText();
  await page.getByRole("link", { name: "Mill controls" }).click();
  await page.selectOption("#weather", "replay-2026-11-30"); await seen("source", "replay");
  await seen("weather-detail", "11:00");
  await page.selectOption("#weather", "manual"); await seen("source", "Manual");
  // Face the current cap with a working wind; test turning the heading command through the real input.
  const heading = Number(await page.inputValue("#heading"));
  async function range(id, value) {
    await page.locator("#" + id).evaluate((e, value) => {
      e.value = String(value); e.dispatchEvent(new Event("input")); e.dispatchEvent(new Event("change"));
    }, value);
  }
  await range("bearing", heading); await range("speed", 7.4); await seen("speed-out", "7.4");
  await range("heading", (heading + 1) % 360);
  await page.check("#south"); await page.check("#chop");
  await page.waitForFunction(() => document.getElementById("north").checked && document.getElementById("south").checked && document.getElementById("chop").checked);
  await page.getByRole("link", { name: "Material", exact: true }).click();
  await page.selectOption("#feed-target", "s"); await page.fill("#mass", "4.5"); await page.click("#feed");
  await seen("charge", "4.50"); await seen("sample-name", "Red ochre");
  await seen("colour", "#");
  await page.click("#sieve"); await seen("notice", "Collected");
  await page.selectOption("#feed-target", "tub"); await page.click("#feed"); await seen("charge", "4.50 kg in tub");
  await page.selectOption("#feed-target", "n"); await page.selectOption("#bed", "n"); await seen("sample-name", "Champagne chalk");
  await page.getByRole("link", { name: "Mill controls" }).click();
  await page.uncheck("#south"); await page.uncheck("#chop"); await page.uncheck("#north");
  await page.click("#brake"); await seen("brake", "Release brake");
  await page.waitForFunction(() => !document.getElementById("next-sail").disabled);
  await page.click("#next-sail"); await seen("next-sail", "Cancel");
  await page.waitForFunction(() => [...document.querySelectorAll("#cloth select")].some(e => !e.disabled), { }, { timeout: 50_000 });
  const reachable = page.locator("#cloth select:not(:disabled)");
  await reachable.selectOption("halve");
  await page.waitForFunction(() => [...document.querySelectorAll("#cloth select")].some(e => !e.disabled && e.value === "halve"));
  await shot("controls");
  await range("speed", 9); await seen("speed-out", "9.0"); await page.check("#north");
  await page.click("#brake"); await seen("brake", "Apply brake");
  await page.getByRole("link", { name: "Readings" }).click();
  await page.waitForFunction(() =>
    Number(document.getElementById("value-rpm").textContent) > 1 &&
    Number(document.getElementById("value-output").textContent) > 1, null, { timeout: 55_000 });
  await page.click("#pause"); await seen("pause", "Resume");
  const clock = await page.locator("#clock").textContent();
  await shot("readings");
  assert.equal(await page.locator("#clock").textContent(), clock);
  const kgH = await page.locator("#value-output").innerText();
  await page.getByRole("link", { name: "Material", exact: true }).click();
  await page.locator("#passing").scrollIntoViewIfNeeded(); await shot("material");
  await page.click("#pause"); await seen("pause", "Pause");
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ webkit: browser.version(), viewport: "390x844", initialSource,
    clock, kgH, stills, checks: ["replay", "manual", "cap", "brake", "cloth", "indexing", "both pairs", "tub feed", "sieve", "plots", "pause/resume"] }));
} finally {
  try { await browser?.close(); }
  finally { try { await server?.close(); } finally { await rm(outDir, { recursive: true, force: true }); } }
}
