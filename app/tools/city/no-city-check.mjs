// The sky when the city never comes: city.json is failed on purpose, and the sky must still be there in the tour, the
// overview and the exploded view, as filmed and worked out. "fast" fails the file at once; "late" is a slow link,
// failing it after the sky is up, when the filmed dome has already been grown for the city. Quiet WebKit at a phone's
// size, no sound. Exits 1 if any view has a dome past its far plane or black where the sky should be.
//   node tools/city/no-city-check.mjs <dist> [outDir]          (from app/, through

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../../tools/channel.mjs";

const dist = resolve(process.argv[2]);
const out = process.argv[3] ? resolve(process.argv[3]) : null;
if (out) mkdirSync(out, { recursive: true });
const CLEAR = "&sky=clear&date=2026-11-30&time=12:00";
const CASES = [
  { name: "filmed-fast", query: "", fail: "fast" },
  { name: "filmed-late", query: "", fail: "late" },
  { name: "clear-fast", query: CLEAR, fail: "fast" },
  { name: "clear-late", query: CLEAR, fail: "late" },
  { name: "city-loads", query: "", fail: null },
];

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
const bad = [];
try {
  for (const c of CASES) {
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
    let release, asked = 0;
    const released = new Promise((ok) => (release = ok));
    if (c.fail) {
      await page.route("**/city/city.json", async (route) => {
        asked++;
        if (c.fail === "late") await released;
        await route.fulfill({ status: 404, body: "" });
      });
    }
    await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&track=water${c.query}`);
    await page.waitForFunction(() => window.__windmill?.view.scene.getObjectByName("sky"), null, { timeout: 300000 });
    release();
    const want = c.fail ? "failed" : "ready";
    await page.waitForFunction((s) => window.__windmill.city.state === s && window.__windmill.loading.phase === "ready" && window.__windmill.loading.allReady(), want, { timeout: 300000 });
    if (c.fail && !asked) bad.push(`${c.name}: city.json was never asked for, so nothing was failed`);
    await page.waitForTimeout(4000);

    const look = async (view) => {
      const png = await page.screenshot();
      if (out) writeFileSync(join(out, `${c.name}-${view}.png`), png);
      const domes = await page.evaluate(() => {
        const w = window.__windmill, far = Math.round(w.view.camera.far);
        return ["sky", "sky-open"].map((name) => w.view.scene.getObjectByName(name)).filter((m) => m?.visible)
          .map((m) => ({ name: m.name, radius: Math.round(400 * m.scale.x), far }));
      });
      // The share of the frame's upper 40 % that is plain black: the clear colour, where a clipped dome leaves nothing.
      const black = await page.evaluate(async (b64) => {
        const img = new Image();
        img.src = `data:image/png;base64,${b64}`;
        await img.decode();
        const cv = document.createElement("canvas");
        cv.width = img.width / 3;
        cv.height = img.height / 3;
        const g = cv.getContext("2d");
        g.drawImage(img, 0, 0, cv.width, cv.height);
        const d = g.getImageData(0, 0, cv.width, Math.round(cv.height * 0.4)).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4) if (d[i] < 4 && d[i + 1] < 4 && d[i + 2] < 4) n++;
        return n / (d.length / 4);
      }, png.toString("base64"));
      const over = domes.filter((d) => d.radius >= d.far);
      const ok = domes.length > 0 && !over.length && black < 0.1;
      console.log(`${ok ? "ok  " : "FAIL"} ${c.name.padEnd(11)} ${view.padEnd(8)} ${domes.map((d) => `${d.name} ${d.radius} m / far ${d.far} m`).join(", ") || "no dome"}; black ${(100 * black).toFixed(1)} %`);
      if (!ok) bad.push(`${c.name} ${view}`);
    };

    await look("tour");
    await page.click("#overview-btn");
    await page.waitForTimeout(5000);
    await look("overview");
    await page.click("#overview-btn");
    await page.waitForTimeout(2500);
    await page.click("#explode-btn");
    await page.waitForTimeout(7000);
    await look("exploded");
    if (errors.length) bad.push(`${c.name}: page errors: ${[...new Set(errors)].slice(0, 3).join(" | ")}`);
    await ctx.close();
  }
} finally {
  await browser.close();
  server.close();
}
console.log(bad.length ? `${bad.length} failed:\n  ${bad.join("\n  ")}` : "the sky is there in every view, with the city and without it");
process.exit(bad.length ? 1 : 0);
