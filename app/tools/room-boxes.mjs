// node tools/room-boxes.mjs <dist> <out dir> [--step 0.25] [--openings tools/room-boxes.openings.json]
// The room-box gate (release 12; the review, 5 Dec, after ground-floor-rest's box reached over the chalk runners and
// gave them its exposure, 1.91x): the whole-mill bake's interior room_exposures boxes (eye.ts) must
//  1. not overlap: every pair's shared volume is 0 (touching faces are fine);
//  2. not reach outside their room's walls: each box is sampled on a --step grid (cell centres) and every sample where the
//     app's own enclosed() is false (shafts.ts: fewer than 7 of 8 level rays meet a surface within 10 m) FAILS, unless
//     EVERY ray that got out left through a listed opening (--openings: [{ name, min, max, why }], the window or door's
//     aperture box, world metres, glTF Y up, grown 5 cm): a room's own windows fool enclosed() near them (the review's
//     "listed doorway"), while a box reaching out through a wall loses rays that no opening explains.
// Since the eye counts a point in an interior box as indoors whatever enclosed() says (main.ts bakeIndoorsAt), a box that
// reaches outside would turn the yard or the stage indoors. Writes <out>/room-boxes.json and, per room, a plan from above
// (<out>/<room>.png: x across, z down, 40 px/m; a column is orange if any sample in it fails, sky blue if its failures are
// all explained by openings, grey if all pass). Exit 1 on any overlap or unlisted failure.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/room-boxes.mjs <dist> <out dir> [--step 0.25] [--openings openings.json]"); process.exit(2); }
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
const dist = resolve(distArg), out = resolve(outArg), step = Number(opt("step", "0.25"));
const openings = opt("openings", "") ? JSON.parse(readFileSync(resolve(opt("openings", "")), "utf8")) : [];
mkdirSync(out, { recursive: true });
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".png": "image/png", ".hdr": "application/octet-stream", ".wasm": "application/wasm", ".bin": "application/octet-stream" };
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const f = join(dist, p === "/" ? "index.html" : p);
  if (!f.startsWith(dist) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  res.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
let report;
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.error(`page: ${e.message}`));
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  report = await page.evaluate(([step, openings]) => {
    const W = window.__windmill, eye = W.eye?.();
    if (!eye || !W.enclosedAt) return { error: "the build has no eye or no W.enclosedAt (not a release 12 build)" };
    if (!eye.boxesIndoors) return { error: "the bake has no room_exposures (release 11's areas): nothing to gate" };
    const V = W.view.camera.position.constructor, inside = eye.rooms.filter((r) => !r.outdoors);
    const box = (r) => ({ min: r.bounds.min.toArray().map((x) => +x.toFixed(3)), max: r.bounds.max.toArray().map((x) => +x.toFixed(3)) });
    // 1. Overlaps: every pair's shared volume.
    const overlaps = [];
    for (let i = 0; i < inside.length; i++) for (let j = i + 1; j < inside.length; j++) {
      const a = inside[i].bounds, b = inside[j].bounds;
      const s = [0, 1, 2].map((k) => Math.max(0, Math.min(a.max.getComponent(k), b.max.getComponent(k)) - Math.max(a.min.getComponent(k), b.min.getComponent(k))));
      const v = s[0] * s[1] * s[2];
      if (v > 0) overlaps.push({ a: inside[i].id, b: inside[j].id, volume: +v.toFixed(4), size: s.map((x) => +x.toFixed(3)) });
    }
    // 2. Every sample of every box: enclosed() as the app asks it; a failure's escaping rays (of the 8 level ones).
    // Does the ray from p along d pass through an opening's box (grown 5 cm) within 10 m? Slab test.
    const through = (p, d, o) => {
      let t0 = 0, t1 = 10;
      for (let k = 0; k < 3; k++) {
        const pk = p.getComponent(k), dk = d.getComponent(k), lo = o.min[k] - 0.05, hi = o.max[k] + 0.05;
        if (Math.abs(dk) < 1e-9) { if (pk < lo || pk > hi) return false; continue; }
        let a = (lo - pk) / dk, b = (hi - pk) / dk;
        if (a > b) [a, b] = [b, a];
        t0 = Math.max(t0, a); t1 = Math.min(t1, b);
        if (t0 > t1) return false;
      }
      return true;
    };
    const d = new V(), rooms = [];
    for (const r of inside) {
      const lo = r.bounds.min, hi = r.bounds.max, n = [0, 1, 2].map((k) => Math.max(1, Math.round((hi.getComponent(k) - lo.getComponent(k)) / step)));
      let samples = 0, failed = 0, excused = 0;
      const cols = new Map(), fails = [], layers = Array.from({ length: n[1] }, (_, iy) => ({ y: +(lo.y + ((iy + 0.5) * (hi.y - lo.y)) / n[1]).toFixed(3), samples: 0, failed: 0, excused: 0 }));
      for (let ix = 0; ix < n[0]; ix++) for (let iz = 0; iz < n[2]; iz++) for (let iy = 0; iy < n[1]; iy++) {
        const p = new V(lo.x + ((ix + 0.5) * (hi.x - lo.x)) / n[0], lo.y + ((iy + 0.5) * (hi.y - lo.y)) / n[1], lo.z + ((iz + 0.5) * (hi.z - lo.z)) / n[2]);
        samples++; layers[iy].samples++;
        const key = ix + n[0] * iz;
        if (!cols.has(key)) cols.set(key, 0);
        if (W.enclosedAt(p)) continue;
        const escape = [], via = [];
        for (let k = 0; k < 8; k++) {
          const a = (k * Math.PI) / 4;
          if (Number.isFinite(W.probe.hit(p, d.set(Math.cos(a), 0, Math.sin(a)), 10))) continue;
          escape.push(k * 45);
          via.push(openings.find((o) => through(p, d, o))?.name ?? null);
        }
        const door = escape.length > 0 && via.every(Boolean);
        if (door) { excused++; layers[iy].excused++; cols.set(key, Math.max(cols.get(key), 1)); }
        else { failed++; layers[iy].failed++; cols.set(key, 2); if (fails.length < 400) fails.push({ p: p.toArray().map((x) => +x.toFixed(3)), escape, via }); }
      }
      // The plan: x across, z down, 40 px a metre.
      const px = 40, cw = Math.max(1, Math.round(((hi.x - lo.x) * px) / n[0])), ch = Math.max(1, Math.round(((hi.z - lo.z) * px) / n[2]));
      const cv = document.createElement("canvas");
      cv.width = n[0] * cw; cv.height = n[2] * ch;
      const g = cv.getContext("2d");
      for (const [key, v] of cols) {
        g.fillStyle = v === 2 ? "rgb(230,159,0)" : v === 1 ? "rgb(86,180,233)" : "rgb(150,150,150)";
        g.fillRect((key % n[0]) * cw, Math.floor(key / n[0]) * ch, cw - 1, ch - 1);
      }
      rooms.push({ id: r.id, ...box(r), grid: n, samples, failed, excused, layers, fails, png: cv.toDataURL("image/png") });
    }
    return { step, openings, overlaps, rooms };
  }, [step, openings]);
} finally {
  await browser.close();
  server.close();
}
if (report.error) { console.error(`room-boxes: ${report.error}`); process.exit(2); }
for (const r of report.rooms) {
  writeFileSync(join(out, `${r.id}.png`), Buffer.from(r.png.split(",")[1], "base64"));
  delete r.png;
}
writeFileSync(join(out, "room-boxes.json"), JSON.stringify({ dist, ...report }, null, 1) + "\n");
for (const o of report.overlaps) console.log(`OVERLAP ${o.a} x ${o.b}: ${o.volume} m3 (${o.size.join(" x ")} m)`);
for (const r of report.rooms) console.log(`${r.id} [${r.min.join(", ")}]..[${r.max.join(", ")}]: ${r.samples} samples, ${r.failed} outside (enclosed() false), ${r.excused} explained by listed openings; failing by height ${r.layers.filter((l) => l.failed).map((l) => `${l.y}:${l.failed}/${l.samples}`).join(" ") || "none"}${r.fails.length ? `; e.g. ${r.fails.slice(0, 3).map((f) => `[${f.p.join(", ")}] rays out at ${f.escape.join("/")} deg`).join("; ")}` : ""}`);
const bad = report.overlaps.length + report.rooms.reduce((s, r) => s + r.failed, 0);
console.log(`ALL: ${report.overlaps.length} overlapping pairs, ${report.rooms.reduce((s, r) => s + r.failed, 0)} samples outside their room's walls (step ${step} m, ${openings.length} openings listed)`);
process.exit(bad > 0 ? 1 : 0);
