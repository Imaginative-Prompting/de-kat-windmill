// node tools/area-sweep.mjs <dist> <out dir> [--tracks a,b]
// The area sweep (design note, 4 Dec): for every track, 41 points along
// it × 16 headings × 3 pitches, asks the build's own BakedLighting.areaFor which baked area a view there lights (the same
// eye, look point and indoors rule the frame loop uses). Counts the points where turning the head alone changes the lit
// area. Release 12 (one always-lit area): the light is the area AND the room the eye adapts to (W.eye().at, the frame
// loop's rule), so a view's light is counted as "area|room". Computes, renders nothing. Run through
// (sandbox off).
import { createServer } from "node:http";
import { mkdirSync, readFileSync, existsSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/look-around.mjs <dist> <out dir> [--track id] [--u 0..1] [--yaws a,b] [--pitches a,b]"); process.exit(2); }
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
const dist = resolve(distArg), out = resolve(outArg);
const only = opt("tracks", "");
mkdirSync(out, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".png": "image/png", ".jpg": "image/jpeg", ".hdr": "application/octet-stream", ".wasm": "application/wasm", ".bin": "application/octet-stream" };
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  let f = join(dist, p === "/" ? "index.html" : p);
  if (!f.startsWith(dist) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  res.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const port = server.address().port;
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
let report;
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  await page.goto(`http://127.0.0.1:${port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 240000 });
  report = await page.evaluate((only) => {
    const W = window.__windmill, B = W.baked();
    const V = W.view.camera.position.constructor, Q = W.view.camera.quaternion.constructor;
    const up = new V(0, 1, 0), out = {};
    const ids = W.tracks.map((t) => t.id).filter((id) => !only || only.split(",").includes(id));
    for (const id of ids) {
      const rows = [];
      for (let k = 0; k <= 40; k++) {
        const u = k / 40, p = W.tour.designedPose(id, u), eye = p.position.clone(), inside = (W.bakeIndoorsAt ?? W.indoorsAt)(eye); // the build's own rule (release 11: indoorsAt)
        const fwd0 = new V(0, 0, -1).applyQuaternion(p.quaternion);
        const seen = {}, views = {};
        for (let h = 0; h < 16; h++) for (const pitchDeg of [-30, 0, 20]) {
          const dir = fwd0.clone().applyQuaternion(new Q().setFromAxisAngle(up, (h * Math.PI) / 8));
          const right = new V().crossVectors(dir, up).normalize();
          dir.applyQuaternion(new Q().setFromAxisAngle(right, (pitchDeg * Math.PI) / 180)).normalize();
          const hit = W.probe.hit(eye, dir, 30, true);
          const target = eye.clone().addScaledVector(dir, Number.isFinite(hit) ? hit : 30);
          const room = W.eye?.()?.at(eye, inside)?.id;
          const a = (B.areaFor(eye, target, inside)?.id ?? "none") + (room ? `|${room}` : "");
          seen[a] = (seen[a] ?? 0) + 1;
          (views[a] ??= []).push(`${h * 22.5}:${pitchDeg}`);
        }
        rows.push({ u, indoors: inside, areas: seen, views });
        if (k % 10 === 0) rows[rows.length - 1].eye = eye.toArray().map((x) => +x.toFixed(2));
      }
      out[id] = rows;
    }
    return out;
  }, only);
} finally {
  await browser.close();
  server.close();
}
writeFileSync(join(out, "area-sweep.json"), JSON.stringify({ dist, report }, null, 2) + "\n");
let flips = 0, points = 0;
for (const [id, rows] of Object.entries(report)) {
  const bad = rows.filter((r) => Object.keys(r.areas).length > 1);
  points += rows.length; flips += bad.length;
  const used = {};
  for (const r of rows) for (const [a, n] of Object.entries(r.areas)) used[a] = (used[a] ?? 0) + n;
  const inside = rows.filter((r) => r.indoors).length;
  console.log(`${id}: ${bad.length}/${rows.length} points where the head alone changes the light; indoors at ${inside}/${rows.length}; lights ${JSON.stringify(used)}` + (bad.length ? `  e.g. u=${bad[0].u.toFixed(3)} ${JSON.stringify(bad[0].areas)}` : ""));
}
console.log(`ALL: ${flips}/${points} points flip with the heading`);
process.exit(flips > 0 ? 1 : 0);
