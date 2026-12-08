// The city's cost on a phone-sized screen, in quiet WebKit (390×844 at 3×, touch), no sound: each view with the city and
// with ?city=off, back to back on the same page size. Draws and triangles are whole frames (every pass), averaged; frame
// times are the intervals between animation frames, so a figure at the display's own 16.7 ms only says "within budget".
//   node tools/city/phone-perf.mjs <dist> [--frames 240]          (from app/, through

import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../../tools/browser.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const dist = resolve(argv[0]);
const FRAMES = Number(opt("frames", 240));
// water: the tour's own opening view. across: held over the Zaan, with the most city in a portrait frame.
const VIEWS = { water: null, across: { pos: [-48.18, -53.51, 8], ypr: [42, 4, 0], f_mm: 32 } };

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".png": "image/png" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
try {
  for (const [label, query] of [["city", ""], ["city off", "&city=off"]]) {
    const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
    const page = await ctx.newPage();
    // WebKit's touch emulation leaves the pointer "fine", and the app picks its phone path by it: say coarse.
    await page.addInitScript(() => {
      const real = window.matchMedia.bind(window);
      window.matchMedia = (q) => q === "(pointer: coarse)"
        ? { matches: true, media: q, onchange: null, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {}, dispatchEvent: () => false }
        : real(q);
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    const t0 = Date.now();
    await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&track=water${query}`);
    await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
    const ready = (Date.now() - t0) / 1000;
    const city = await page.evaluate(() => window.__windmill.city);
    console.log(`${label}: ready in ${ready.toFixed(1)} s${city?.ms ? ` (city itself ${city.ms} ms, ${city.counts.houses} houses)` : ""}`);
    await page.waitForTimeout(6000);
    for (const [view, camera] of Object.entries(VIEWS)) {
      await page.evaluate((c) => window.__windmill.holdCamera(c && { ...c, aspect: 390 / 844 }), camera);
      await page.waitForTimeout(1500);
      const m = await page.evaluate((n) => new Promise((ok) => {
        const info = window.__windmill.view.renderer.info;
        const gaps = [];
        let last = 0, k = -5;
        const tick = (t) => {
          if (k === 0) { info.autoReset = false; info.reset(); }
          if (k > 0) gaps.push(t - last);
          last = t;
          if (k++ < n) return requestAnimationFrame(tick);
          const out = { calls: info.render.calls / n, triangles: info.render.triangles / n, gaps };
          info.autoReset = true;
          ok(out);
        };
        requestAnimationFrame(tick);
      }), FRAMES);
      const s = m.gaps.slice().sort((a, b) => a - b), at = (p) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
      console.log(`  ${view}: ${Math.round(m.calls)} draws, ${(m.triangles / 1e6).toFixed(2)} M triangles, frame p50 ${at(0.5).toFixed(1)} ms, p95 ${at(0.95).toFixed(1)} ms`);
    }
    if (errors.length) console.log(`  page errors: ${[...new Set(errors)].slice(0, 5).join(" | ")}`);
    await ctx.close();
  }
} finally {
  await browser.close();
  server.close();
}
