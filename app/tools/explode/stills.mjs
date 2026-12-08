// Stills of the exploded view from a held camera, in the quiet Chrome for Testing, no sound.
//   node tools/explode/stills.mjs <dist> <outDir> [--a 0,0.25,0.5,0.75,1] [--size 3840x2160] [--cam film|x,y,z,yaw,pitch,mm]
//        [--phone] [--sail 0] [--heading 191] [--query "&bake=off"] [--name sheet]        (from app/, through
// The machine is posed and held, so two runs of the same amounts give the same picture. --phone: 390×844 at 3×, with the
// interface showing. The amounts are set in the order given; one lower than the one before is named "-back" (the way
// closed), so a list that goes out and comes back keeps both.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../../tools/channel.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const flag = (k) => argv.includes(`--${k}`);
const [dist, outDir] = [resolve(argv[0]), resolve(argv[1])];
const amounts = opt("a", "0,0.25,0.5,0.75,1").split(",").map(Number);
const phone = flag("phone");
const [W, H] = opt("size", "3840x2160").split("x").map(Number);
// The film's camera on the opened mill (the film capture, 7 Dec): over the Zaan, in the model's frame (z up); it drifts on
// to pos [-33.8, -63.57, 8], yaw 28. Theirs was pitch 8 at 32 mm; this keeps the sails in the frame at every turn.
const FILM = { pos: [-48.18, -53.51, 8], ypr: [42, 10.5, 0], f_mm: 30 };
const camArg = opt("cam", "film");
const cam = camArg === "film" ? FILM : (() => { const [x, y, z, yaw, pitch, mm] = camArg.split(",").map(Number); return { pos: [x, y, z], ypr: [yaw, pitch, 0], f_mm: mm }; })();
const sailDeg = Number(opt("sail", 20)), heading = Number(opt("heading", 191));
const name = opt("name", phone ? "phone" : "film");
mkdirSync(outDir, { recursive: true });

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { chromium } = await quietBrowser();
const browser = await chromium.launch();
try {
  const ctx = await browser.newContext(phone
    ? { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true }
    : { viewport: { width: W / 2, height: H / 2 }, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => { if (r.status() >= 400) errors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
  page.on("console", (m) => { if (m.type() === "error" || /THREE\.WebGL|shader/i.test(m.text())) errors.push(m.text().slice(0, 400)); });
  const t0 = Date.now();
  await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&rpm=0&track=water${opt("query", "")}`);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
  console.log(`ready in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  await page.evaluate(({ cam, aspect, sailDeg, heading, clean }) => {
    const W = window.__windmill;
    if (clean) document.body.classList.add("clean");
    W.pose({ sailDeg, capYawDeg: 90 - heading });
    W.holdCamera({ ...cam, aspect });
  }, { cam, aspect: phone ? 390 / 844 : W / H, sailDeg, heading, clean: !phone });
  const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  await page.waitForTimeout(9500); // the load's caption has come and gone (it pulses its parts)
  await frames(90);
  let last = -1;
  for (const a of amounts) {
    await page.evaluate((a) => window.__windmill.explode.set(a), a);
    await frames(a === amounts[0] ? 60 : 12);
    const file = join(outDir, `${name}-a${String(Math.round(a * 100)).padStart(3, "0")}${a < last ? "-back" : ""}.png`);
    last = a;
    await page.screenshot({ path: file });
    const info = await page.evaluate(() => {
      const W = window.__windmill, i = W.view.renderer.info.render;
      return { calls: i.calls, triangles: i.triangles, stats: W.explode.stats };
    });
    console.log(`a ${a}: ${file}  draws ${info.calls}, triangles ${info.triangles}; pieces ${info.stats.pieces}, built in ${info.stats.buildMs} ms`);
  }
  console.log(errors.length ? `page errors:\n  ${[...new Set(errors)].slice(0, 12).join("\n  ")}` : "no page errors");
} finally {
  await browser.close();
  server.close();
}
