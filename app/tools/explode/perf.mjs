// What the exploded view costs on a phone, in muted browsers (tools/browser.mjs), no sound:
//   node tools/explode/perf.mjs <dist> [--browser chromium|webkit] [--throttle 4] [--list 0,0.15] [--out file.json]
//   (from app/, through
// A phone held upright (390×844 @3, the budget's device), the CPU slowed --throttle times (Chrome only).
//  1. Draws of the main pass at every amount 0..1 in steps of 0.01, at the view the Exploded view button gives and at a
//     fixed held view; the peak of each. The budget is 150 (tools/perf/budget.json): exit 1 above it.
//  2. Frame intervals held at 0, .05, .15, .25 and 1, and through a whole opening and closing as the button plays it.
//  --list: also every draw of one frame at those amounts, by pass, mesh and material.

import { createServer } from "node:http";
import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../../tools/channel.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const dist = resolve(argv[0]);
const which = opt("browser", "chromium");
const throttle = Number(opt("throttle", which === "chromium" ? 4 : 1));
const list = opt("list", "") ? opt("list", "").split(",").map(Number) : [];
const BUDGET = JSON.parse(readFileSync(new URL("../../../tools/perf/budget.json", import.meta.url), "utf8"));
const DRAWS = 150;

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const url = `http://127.0.0.1:${server.address().port}/?sim=off&sound=off&track=water`;

const browsers = await quietBrowser();
const browser = await browsers[which].launch();
const report = { browser: which, throttle, device: BUDGET.device.viewport, errors: [] };
let over = false;
try {
  const { viewport, deviceScaleFactor, isMobile, hasTouch } = BUDGET.device;
  const ctx = await browser.newContext({ viewport, deviceScaleFactor, isMobile, hasTouch });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => report.errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) report.errors.push(m.text().slice(0, 300)); });
  await page.goto(url);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
  report.gpu = await page.evaluate(() => {
    const gl = window.__windmill.view.renderer.getContext(), e = gl.getExtension("WEBGL_debug_renderer_info");
    return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  });
  // The load's caption comes up 7.6 s in and pulses its parts: measure once that has been and gone.
  await page.waitForTimeout(9500);
  if (which === "chromium" && throttle > 1) await (await ctx.newCDPSession(page)).send("Emulation.setCPUThrottlingRate", { rate: throttle });

  // Every draw goes through renderBufferDirect: counted per frame, the main pass apart (the one into the canvas).
  await page.evaluate(() => {
    const r = window.__windmill.view.renderer, draw = r.renderBufferDirect;
    const log = (window.__draws = { now: [], keep: false });
    r.renderBufferDirect = function (camera, scene, geometry, material, object, group) {
      const target = r.getRenderTarget();
      log.now.push(log.keep
        ? { pass: target ? `target ${target.width}x${target.height}` : "main", mesh: object.name || object.type, material: material.name || material.type, id: material.id, blend: material.transparent ? Number((material.blending === 5 ? material.blendAlpha : material.opacity).toFixed(3)) : null }
        : target === null);
      return draw.apply(this, arguments);
    };
  });
  const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  /** One whole frame's draws, from one animation frame to the next. */
  const oneFrame = (keep) => page.evaluate((keep) => new Promise((ok) => {
    const log = window.__draws;
    requestAnimationFrame(() => { log.keep = keep; log.now = []; requestAnimationFrame(() => ok(keep ? log.now : log.now.filter(Boolean).length)); });
  }), keep);
  const set = (a) => page.evaluate((a) => window.__windmill.explode.set(a), a);

  const sweep = async () => {
    const draws = [];
    for (let i = 0; i <= 100; i++) {
      await set(i / 100);
      await frames(2);
      draws.push(await oneFrame(false));
    }
    const peak = Math.max(...draws);
    return { peak, at: draws.indexOf(peak) / 100, draws };
  };
  const pace = () => page.evaluate(() => new Promise((done) => {
    const g = [];
    let last = 0;
    const f = (now) => {
      if (last) g.push(now - last);
      last = now;
      if (g.length < 90) { requestAnimationFrame(f); return; }
      g.sort((a, b) => a - b);
      done({ median: Number(g[45].toFixed(1)), p95: Number(g[85].toFixed(1)) });
    };
    requestAnimationFrame(f);
  }));
  /** The main-thread time of one render, the GPU not waited on: what the CPU pays to issue the frame. */
  const issue = () => page.evaluate(() => {
    const W = window.__windmill, t = [];
    for (let i = 0; i < 60; i++) { const t0 = performance.now(); W.view.renderer.render(W.view.scene, W.view.camera); t.push(performance.now() - t0); }
    t.sort((a, b) => a - b);
    return Number(t[30].toFixed(2));
  });

  // The button's own view: open it as a visitor does, once, then sweep with its camera.
  await page.tap("#explode-btn");
  await page.waitForFunction(() => window.__windmill.explode.get() === 1, null, { timeout: 120000 });
  report.button = await sweep();
  report.held = {};
  for (const a of [0, 0.05, 0.15, 0.25, 1]) {
    await set(a);
    await frames(30);
    report.held[a] = { draws: await oneFrame(false), ...(await pace()), issueMs: await issue() };
  }
  report.list = {};
  for (const a of list) {
    await set(a);
    await frames(10);
    report.list[a] = await oneFrame(true);
    await page.evaluate(() => { window.__draws.keep = false; });
  }
  // A whole opening and closing as the dock plays them: every frame's gap and draws, by the amount shown.
  const play = (to) => page.evaluate((to) => new Promise((done) => {
    const W = window.__windmill, log = window.__draws, g = [], draws = [];
    let last = 0;
    log.keep = false;
    log.now = [];
    const f = (now) => {
      const n = log.now.filter(Boolean).length;
      log.now = [];
      if (last) { g.push(now - last); draws.push(n); }
      last = now;
      if (W.explode.get() !== to) { requestAnimationFrame(f); return; }
      const s = g.slice().sort((a, b) => a - b);
      done({ frames: g.length, median: Number(s[s.length >> 1].toFixed(1)), p95: Number(s[Math.ceil(0.95 * s.length) - 1].toFixed(1)), worst: Number(s.at(-1).toFixed(1)), peakDraws: Math.max(...draws) });
    };
    document.getElementById("explode-play").click();
    requestAnimationFrame(f);
  }), to);
  await set(0.0001);
  await frames(10);
  report.opening = await play(1);
  report.closing = await play(0);

  // The fixed view the UI check holds (tools/explode/ui.mjs), the interface hidden and the machine frozen.
  await page.evaluate(() => {
    const W = window.__windmill;
    document.getElementById("explode-close").click();
    document.body.classList.add("clean");
    W.freeze(true);
    W.pose({ sailDeg: 20, capYawDeg: -101 });
  });
  await page.waitForFunction(() => document.getElementById("explode-bar").hidden, null, { timeout: 60000 });
  await page.evaluate(() => window.__windmill.holdCamera({ pos: [-26, -30, 9], ypr: [41, 8, 0], f_mm: 26, aspect: window.innerWidth / window.innerHeight }));
  await frames(30);
  report.fixed = await sweep();
  over = report.button.peak > DRAWS || report.fixed.peak > DRAWS || report.opening.peakDraws > DRAWS || report.closing.peakDraws > DRAWS;
} finally {
  await browser.close();
  server.close();
}

console.log(`${which}, ${report.device.width}×${report.device.height} @${BUDGET.device.deviceScaleFactor}, CPU ×${throttle}, ${report.gpu}`);
for (const [name, s] of [["the button's view", report.button], ["the held view", report.fixed]]) {
  console.log(`  draws, ${name}: closed ${s.draws[0]}, .05 ${s.draws[5]}, .15 ${s.draws[15]}, .25 ${s.draws[25]}, open ${s.draws[100]}; peak ${s.peak} at ${s.at}`);
}
for (const [a, h] of Object.entries(report.held)) console.log(`  held a = ${a}: ${h.draws} draws, frames median ${h.median} ms, 95th ${h.p95} ms; issuing a render ${h.issueMs} ms`);
for (const k of ["opening", "closing"]) {
  const p = report[k];
  console.log(`  ${k}: ${p.frames} frames, median ${p.median} ms, 95th ${p.p95} ms, worst ${p.worst} ms; peak ${p.peakDraws} draws`);
}
for (const [a, draws] of Object.entries(report.list)) {
  const passes = {};
  for (const d of draws) (passes[d.pass] ??= []).push(d);
  console.log(`  a = ${a}, one frame: ${Object.entries(passes).map(([p, l]) => `${p} ${l.length}`).join(", ")}`);
}
if (report.errors.length) console.log(`  page errors:\n    ${[...new Set(report.errors)].slice(0, 6).join("\n    ")}`);
if (opt("out", "")) writeFileSync(resolve(opt("out", "")), JSON.stringify(report));
console.log(over ? `OVER the ${DRAWS}-draw budget` : `within the ${DRAWS}-draw budget`);
process.exit(over || report.errors.length ? 1 : 0);
