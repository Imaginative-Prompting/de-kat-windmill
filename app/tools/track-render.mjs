// node app/tools/track-render.mjs <dist> <clip> <out-dir> <frame,frame,...> [--query "k=v"]
// The app rendered from the source solved cameras along a walk (local/track/<clip>/cameras.json, the track solve's
// compass yaw / elevation / roll, the same convention holdCamera takes), one still per frame, the same steps as
// tools/proof.mjs: the machine frozen, the camera held, the interface hidden, the baked light settled. Writes
// <out-dir>/<clip>-f<frame>-app.png (1920 x 1080 for the 3840 x 2160 frames) and renders.json. The dist is only read.
//

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { createHash } from "node:crypto";
import { quietBrowser } from "../../tools/browser.mjs";

const args = process.argv.slice(2);
const pos = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--query");
const [distArg, clip, outArg, framesArg] = pos;
if (!distArg || !clip || !outArg || !framesArg) {
  console.error("usage: node app/tools/track-render.mjs <dist> <clip> <out-dir> <frame,frame,...> [--query k=v]");
  process.exit(2);
}
const repo = resolve(import.meta.dirname, "../..");
const dist = resolve(distArg), out = resolve(outArg);
const extra = args.includes("--query") ? `&${args[args.indexOf("--query") + 1]}` : "";
const cams = JSON.parse(readFileSync(join(repo, "local/track", clip, "cameras.json"), "utf8")).frames;
const byFrame = new Map(cams.map((c) => [c.frame, c]));
const wanted = framesArg.split(",").map(Number);
for (const n of wanted) if (!byFrame.get(n)?.pos) throw new Error(`frame ${n} has no solved camera in ${clip}`);
const glb = join(dist, "models/mill-grey.glb");
const glbSha = existsSync(glb) ? createHash("sha256").update(readFileSync(glb)).digest("hex") : null;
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
const rows = [];
try {
  for (const n of wanted) {
    const c = byFrame.get(n), aspect = c.width / c.height, h = 540, w = Math.round(h * aspect);
    const ctx = await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
    const page = await ctx.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off&sound=off${extra}`);
    await page.waitForFunction(() => /^textures/.test(window.__windmill?.looks?.library ?? "") && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
    await page.evaluate((cam) => {
      const W = window.__windmill;
      W.tour.idleSeconds = 1e9; W.tour.idle = 0;
      if (W.highlighter) { W.highlighter.pulse = () => {}; W.highlighter.set = () => {}; W.highlighter.clear(); }
      W.freeze(true);
      W.wind.time.value = 0;
      W.pose({ sailDeg: 0, capYawDeg: 0 });
      W.holdCamera(cam);
      document.body.classList.add("clean");
      W.caption.hide?.();
    }, { pos: c.pos, ypr: c.ypr, f_mm: c.f_mm, aspect });
    await page.waitForFunction(() => { const B = window.__windmill.baked(); return !B || B.status.active; }, null, { timeout: 30000 }).catch(() => {});
    await page.waitForTimeout(2500);
    const file = `${clip}-f${String(n).padStart(6, "0")}-app.png`;
    await page.evaluate(() => { document.body.classList.add("clean"); window.__windmill.caption.hide?.(); });
    await page.screenshot({ path: join(out, file) });
    rows.push({ frame: n, time_s: c.time_s, reliable: c.reliable, status: c.status, pos: c.pos, ypr: c.ypr, f_mm: c.f_mm, file, errors });
    console.log(`f${n} t=${c.time_s.toFixed(2)} s ${c.reliable ? "reliable" : "UNRELIABLE"} -> ${file}${errors.length ? ` (${errors.length} page errors)` : ""}`);
    await ctx.close();
  }
} finally {
  await browser.close();
  srv.close();
}
writeFileSync(join(out, "renders.json"), JSON.stringify({ dist, glbSha, clip, query: extra, rows }, null, 2) + "\n");
