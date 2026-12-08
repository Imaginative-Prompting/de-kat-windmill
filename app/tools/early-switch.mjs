// node tools/early-switch.mjs <dist> <out-dir> [--openings water,runners-open,drive-loop]
// Release 9, B (the review, 2 Dec): before the reveal only the bake areas the opening track can light load; the rest
// head phase 2. The acceptance, in quiet WebKit at the phone profile (390x844 @3x):
// (2) for each opening, phase 2 held (?hold=phase2): a switch to a track whose areas aren't in yet shows "Loading
//     <track>…" and stays on its track; released, it moves only once the target's every area is in, and every frame from
//     the move on is lit by a prepared area (never an unlit or half-lit frame);
// (3) after every area is in, the first light of each area the opening didn't load: the frames after switching to a track
//     lit by it (the release-8 warm pass compiled those behind the screen; now they compile on first light): p95 and max
//     frame time, against the perf gate's p95 budget (20 ms).
// Writes <out>/report.json and the panel's screenshots. Exit 1 when any check fails.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const args = process.argv.slice(2);
const [distArg, outArg] = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--openings");
if (!distArg || !outArg) { console.error("usage: node tools/early-switch.mjs <dist> <out-dir> [--openings a,b]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg);
const openings = (args.includes("--openings") ? args[args.indexOf("--openings") + 1] : "water,runners-open,drive-loop").split(",");
const P95_BUDGET_MS = JSON.parse(readFileSync(new URL("../../tools/perf/budget.json", import.meta.url), "utf8")).limits?.trackP95RafMs ?? 20;
mkdirSync(out, { recursive: true });
const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const srv = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
const report = { dist, p95BudgetMs: P95_BUDGET_MS, openings: [] };
const fails = [];

for (const opening of openings) {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off&hold=phase2&track=${opening}`);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready", null, { timeout: 300000 });
  await page.waitForTimeout(2000);
  // Every frame from now on: the track shown, whether it's fading, the lit area, and whether every area its view can
  // light is in.
  const pick = await page.evaluate(() => {
    const W = window.__windmill, B = W.baked(), was = W.tour.track.id;
    const loaded = B.areas.filter((a) => B.isPrepared(a.id)).map((a) => a.id);
    const target = W.tracks.map((t) => t.id).find((id) => id !== was && W.loading.areas(id).some((a) => !B.isPrepared(a))) ?? null;
    window.__frames = [];
    const tick = () => {
      const T = W.tour, id = T.track.id;
      const areas = W.loading.areas(id);
      window.__frames.push({ t: performance.now(), track: id, fade: T.fade, lit: B.status.active, litReady: B.status.active !== null ? B.isPrepared(B.status.active) : areas.length === 0,
        areasIn: areas.every((a) => B.isPrepared(a)) });
      if (window.__frames.length < 20000) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
    if (target) W.loading.go(target);
    return { was, target, loadedAtReveal: loaded, targetAreas: target ? W.loading.areas(target) : [], openingAreas: W.loading.areas(was) };
  });
  const row = { opening, ...pick, errors };
  if (!pick.target) { fails.push(`${opening}: every track's areas were in with phase 2 held (nothing to switch early to)`); report.openings.push(row); await ctx.close(); continue; }
  await page.waitForTimeout(800);
  row.mid = await page.evaluate(() => ({ shown: !document.getElementById("switch-load").hidden, line: document.getElementById("switch-line").textContent, track: window.__windmill.tour.track.id }));
  await page.screenshot({ path: join(out, `${opening}-panel.png`) });
  await page.evaluate(() => window.__windmill.loading.release());
  row.moved = await page.waitForFunction((id) => window.__windmill.tour.track.id === id && document.getElementById("switch-load").hidden, pick.target, { timeout: 180000 }).then(() => true, () => false);
  await page.waitForTimeout(1500);
  const frames = await page.evaluate(() => window.__frames);
  // From the first frame on the target: lit by a prepared area, every area of its view in.
  const on = frames.filter((f) => f.track === pick.target);
  row.framesOnTarget = on.length;
  row.badFrames = on.filter((f) => !f.litReady || !f.areasIn).length;
  row.litOnArrival = on[0]?.lit ?? null;
  const ok2 = row.mid.shown && row.mid.track === pick.was && /Loading|geladen/.test(row.mid.line) && row.moved && on.length > 0 && row.badFrames === 0;
  if (!ok2) fails.push(`${opening}: early switch to ${pick.target}: panel ${row.mid.shown ? "shown" : "NOT shown"} ("${row.mid.line}"), stayed on ${row.mid.track}, moved ${row.moved}, ${row.badFrames} of ${on.length} frames on it lit by an area not in`);
  // (3) Every area in; each area the opening didn't load, lit for the first time: the 90 frames after switching to a track
  // whose start lights it.
  await page.waitForFunction(() => window.__windmill.loading.allReady(), null, { timeout: 180000 });
  row.planningLeftAtAllReady = await page.evaluate(() => window.__windmill.timing.planAll === undefined);
  // --after-plan: measure first light once every track is planned too (tells planning's share of a slow first light).
  if (args.includes("--after-plan")) await page.waitForFunction(() => window.__windmill.timing.planAll !== undefined, null, { timeout: 300000 });
  const deferred = (await page.evaluate(() => window.__windmill.baked().areas.map((a) => a.id))).filter((a) => !pick.loadedAtReveal.includes(a) && a !== row.litOnArrival);
  row.firstLight = [];
  for (const area of deferred) {
    const r = await page.evaluate(async (area) => {
      const W = window.__windmill, B = W.baked();
      // A track whose designed start lights this area.
      const id = W.tracks.map((t) => t.id).find((tid) => W.loading.areas(tid)[0] === area || (W.loading.areas(tid).includes(area) && W.loading.areas(tid).length === 1)) ?? W.tracks.map((t) => t.id).find((tid) => W.loading.areas(tid).includes(area));
      if (!id) return { area, track: null };
      const times = [], lit = [];
      await new Promise((ok) => {
        let last = null, n = 0;
        const step = (t) => { if (last !== null) { times.push(t - last); lit.push(B.status.active); } last = t; if (++n < 91) requestAnimationFrame(step); else ok(); };
        W.loading.go(id);
        requestAnimationFrame(step);
      });
      const s = [...times].sort((a, b) => a - b);
      return { area, track: id, litThen: [...new Set(lit)], p95: +s[Math.min(s.length - 1, Math.ceil(0.95 * s.length) - 1)].toFixed(1), max: +s[s.length - 1].toFixed(1) };
    }, area);
    row.firstLight.push(r);
    if (r.track && r.p95 > P95_BUDGET_MS) fails.push(`${opening}: first light of ${area} (switching to ${r.track}): p95 ${r.p95} ms over ${P95_BUDGET_MS} (max ${r.max} ms)`);
  }
  if (errors.length) fails.push(`${opening}: page errors: ${errors.slice(0, 2).join("; ")}`);
  report.openings.push(row);
  console.log(`${opening}: areas at reveal ${pick.loadedAtReveal.join(", ")}; early switch to ${pick.target} (areas ${pick.targetAreas.join(", ")}): panel ${row.mid.shown ? `"${row.mid.line}"` : "NOT shown"}, moved ${row.moved}, lit on arrival ${row.litOnArrival}, ${row.badFrames}/${row.framesOnTarget} frames lit by an area not in; first light: ${row.firstLight.map((f) => `${f.area} via ${f.track} p95 ${f.p95} max ${f.max} ms`).join("; ")}`);
  await ctx.close();
}
report.fails = fails;
writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 1) + "\n");
console.log(fails.length ? `FAIL (${fails.length}):\n  ${fails.join("\n  ")}` : "PASS: every early switch waited under its panel and arrived lit; every first light inside the p95 budget");
await browser.close();
srv.close();
process.exit(fails.length ? 1 : 0);
