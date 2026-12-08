// node tools/chromium-pacing.mjs <dist>
// The water track's ride in quiet Chrome for Testing, phone profile, as the perf gate rides it: rAF intervals with the
// default launch and with Chromium's backgrounding/occlusion throttling off; plus an empty page's rAF for the baseline.
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";
const dist = resolve(process.argv[2]);
const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const srv = createServer((q, r) => { const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html")); if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); } r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" }); r.end(readFileSync(f)); });
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const { chromium } = await quietBrowser();
const stats = (xs) => { const s = [...xs].sort((a, b) => a - b), q = (p) => s[Math.min(s.length - 1, Math.ceil(p * s.length) - 1)]; return { n: s.length, p50: +q(0.5).toFixed(1), p95: +q(0.95).toFixed(1), max: +s[s.length - 1].toFixed(1) }; };
for (const [label, args] of [["default", []], ["no throttling", ["--disable-renderer-backgrounding", "--disable-background-timer-throttling", "--disable-backgrounding-occluded-windows"]]]) {
  const b = await chromium.launch({ args });
  const ctx = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
  const blank = await ctx.newPage();
  await blank.setContent("<html><body>x</body></html>");
  const empty = await blank.evaluate(() => new Promise((ok) => { const t = []; let last = null; const f = (now) => { if (last !== null) t.push(now - last); last = now; if (t.length < 120) requestAnimationFrame(f); else ok(t); }; requestAnimationFrame(f); }));
  await blank.close();
  const page = await ctx.newPage();
  await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off&track=water`);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
  await page.waitForTimeout(2000);
  const ride = await page.evaluate(() => new Promise((ok) => {
    const W = window.__windmill, T = W.tour, t = []; let last = null, i = 0;
    const f = (now) => { if (last !== null) t.push(now - last); last = now; T.s.set(T.s.min + (i++ / 120) * (T.s.max - T.s.min)); if (t.length < 120) requestAnimationFrame(f); else ok({ t, cpu: W.stats.cpu.slice(-120) }); };
    requestAnimationFrame(f);
  }));
  console.log(`${label}: empty page rAF ${JSON.stringify(stats(empty))}; water ride rAF ${JSON.stringify(stats(ride.t))}; the app's own CPU per frame ${JSON.stringify(stats(ride.cpu))}`);
  await b.close();
}
srv.close();
