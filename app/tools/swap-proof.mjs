// node tools/swap-proof.mjs <dist> <out-dir> [--tracks water,runners-open,drive-loop]
// Release 8's condition (the review, 1 Dec): the opening view loads a material's phone tier where that covers what
// the view needs, and its full tier lands after the loading screen lifts; prove the swap is invisible. For each opening
// track, on a desktop (Chromium 1280×800, the 1K tier: the only session where the phone tier comes first): phase 2 held
// from the first view (?hold=phase2), the scene frozen, the camera at the track's designed start with no drift, frames
// captured at the default field of view and at the track's narrowest (the most magnified a visitor can make it); then
// phase 2 released, every full-tier map landed, the same frames captured again. Reports per track and zoom: the slots
// that swapped, the noise floor (two captures before the swap), and the max and p99 change of any pixel channel (0-255)
// between the lite and the full frame; writes the frames, a diff image (x8) and, where anything changes by more than 8,
// a crop of the largest change, into <out>/<track>/, and report.json / report.md.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const args = process.argv.slice(2);
const [distArg, outArg] = args.filter((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
if (!distArg || !outArg) { console.error("usage: node tools/swap-proof.mjs <dist> <out-dir> [--tracks a,b]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg);
const tracks = (args.includes("--tracks") ? args[args.indexOf("--tracks") + 1] : "water,runners-open,drive-loop").split(",");
mkdirSync(out, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2" };
const srv = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const { chromium } = await quietBrowser();
const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1280, height: 800 } });

/** Max and p99 channel change between two PNGs, a diff image (x8), and crops of the largest change (in the page). */
async function compare(page, a, b) {
  return page.evaluate(async ([a, b]) => {
    const load = async (s) => createImageBitmap(await (await fetch(`data:image/png;base64,${s}`)).blob());
    const ia = await load(a), ib = await load(b), w = ia.width, h = ia.height;
    const c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
    g.drawImage(ia, 0, 0); const da = g.getImageData(0, 0, w, h).data;
    g.drawImage(ib, 0, 0); const db = g.getImageData(0, 0, w, h).data;
    const hist = new Uint32Array(256), img = g.createImageData(w, h);
    let max = 0, mx = 0, my = 0;
    for (let i = 0; i < w * h; i++) {
      const d = Math.max(Math.abs(da[4 * i] - db[4 * i]), Math.abs(da[4 * i + 1] - db[4 * i + 1]), Math.abs(da[4 * i + 2] - db[4 * i + 2]));
      hist[d]++;
      if (d > max) { max = d; mx = i % w; my = Math.floor(i / w); }
      const v = Math.min(255, d * 8);
      img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = v; img.data[4 * i + 3] = 255;
    }
    let acc = 0, p99 = 0, over8 = 0;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= 0.99 * w * h) { p99 = v; break; } }
    for (let v = 9; v < 256; v++) over8 += hist[v];
    const png = async (canvas) => { const r = new FileReader(); const blob = await canvas.convertToBlob(); return new Promise((ok) => { r.onload = () => ok(String(r.result).split(",")[1]); r.readAsDataURL(blob); }); };
    g.putImageData(img, 0, 0);
    const diff = await png(c);
    let crop = null;
    if (max > 8) {
      // The 120 px round the largest change, lite | full, at 3x.
      const S = 120, k = 3, x0 = Math.max(0, Math.min(w - S, mx - S / 2)), y0 = Math.max(0, Math.min(h - S, my - S / 2));
      const cc = new OffscreenCanvas(2 * S * k + 6, S * k), cg = cc.getContext("2d");
      cg.imageSmoothingEnabled = false;
      cg.fillStyle = "#d55e00"; cg.fillRect(0, 0, cc.width, cc.height);
      cg.drawImage(ia, x0, y0, S, S, 0, 0, S * k, S * k);
      cg.drawImage(ib, x0, y0, S, S, S * k + 6, 0, S * k, S * k);
      crop = await png(cc);
    }
    return { max, p99, at: [mx, my], over8: +(over8 / (w * h)).toFixed(5), diff, crop };
  }, [a.toString("base64"), b.toString("base64")]);
}

const report = { dist, browser: "chromium 1280x800 (1K tier)", tracks: [] };
for (const id of tracks) {
  const dir = join(out, id);
  mkdirSync(dir, { recursive: true });
  const page = await ctx.newPage();
  await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off&hold=phase2&track=${id}`);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready", null, { timeout: 300000 });
  const info = await page.evaluate(() => {
    const W = window.__windmill, T = W.tour, t = T.track;
    W.freeze(true);
    T.idleSeconds = 1e9; T.idle = 0;
    document.body.classList.add("clean");
    return { track: t.id, lite: [...W.library.liteKeys], fov: [t.fov[0], t.fovDefault ?? t.fov[1]] };
  });
  const shot = async (fov) => {
    await page.evaluate((f) => { const T = window.__windmill.tour; T.fov.set(f); T.yaw.set(0); T.pitch.set(0); }, fov);
    await page.waitForTimeout(1200); // the frame settles: the soft axes, the room's exposure, the shafts
    return page.screenshot();
  };
  const row = { track: info.track, liteSlots: info.lite.length, lite: info.lite, zooms: [] };
  const before = {};
  for (const [name, fov] of [["default", info.fov[1]], ["zoom", info.fov[0]]]) {
    const a1 = await shot(fov), a2 = await shot(fov);
    before[name] = { a1, a2, fov };
  }
  await page.evaluate(() => window.__windmill.loading.release());
  await page.waitForFunction(() => window.__windmill.loading.allReady(), null, { timeout: 300000 });
  await page.waitForTimeout(1500);
  for (const [name, { a1, a2, fov }] of Object.entries(before)) {
    const b = await shot(fov);
    const noise = await compare(page, a1, a2), swap = await compare(page, a1, b);
    writeFileSync(join(dir, `${name}-lite.png`), a1);
    writeFileSync(join(dir, `${name}-full.png`), b);
    writeFileSync(join(dir, `${name}-diff-x8.png`), Buffer.from(swap.diff, "base64"));
    if (swap.crop) writeFileSync(join(dir, `${name}-crop.png`), Buffer.from(swap.crop, "base64"));
    else rmSync(join(dir, `${name}-crop.png`), { force: true }); // no crop left over from an earlier run
    row.zooms.push({ zoom: name, fov, noiseMax: noise.max, max: swap.max, p99: swap.p99, over8: swap.over8, at: swap.at, crop: !!swap.crop });
  }
  report.tracks.push(row);
  console.log(`${row.track}: ${row.liteSlots} slots swapped from the phone tier; ${row.zooms.map((z) => `${z.zoom} (fov ${z.fov}°): max ${z.max}, p99 ${z.p99}, ${(z.over8 * 100).toFixed(3)}% over 8 (noise floor ${z.noiseMax})`).join("; ")}`);
  await page.close();
}
writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 1) + "\n");
writeFileSync(join(out, "report.md"), [`# The tier swap after the reveal: ${dist}`, "", report.browser, "",
  "| track | slots swapped | zoom | fov | max change | p99 | over 8/255 | noise floor | crop |", "|---|---|---|---|---|---|---|---|---|",
  ...report.tracks.flatMap((t) => t.zooms.map((z) => `| ${t.track} | ${t.liteSlots} | ${z.zoom} | ${z.fov}° | ${z.max} | ${z.p99} | ${(z.over8 * 100).toFixed(3)}% | ${z.noiseMax} | ${z.crop ? `${t.track}/${z.zoom}-crop.png` : "-"} |`)), ""].join("\n"));
await browser.close();
srv.close();
