// node tools/probe-map.mjs <dist> <out dir> --track <id> --views u:h:p,… [--meshes <regex>]
// Which probe grid lights what (release 12; the review, 5 Dec: the runner stones came out cream in release 12, the
// suspicion a neighbouring room's grid lighting them). For each view, two phone stills (quiet WebKit, 390x844 @3): the
// view as drawn, and library.ts debug 8 (each point coloured by the grid it takes, darker where blended out). Then, for
// every mesh whose name (or a parent's) matches --meshes (default "runner"), the grid the shader's own rule picks at each
// of its vertices (the point pushed 0.4 m along its normal; deepest inside wins, an owning grid wins inside its bounds,
// ties to the earlier grid), counted per grid. Writes <out>/probe-map.json.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
if (!distArg || !outArg || !opt("track") || !opt("views")) { console.error("usage: node tools/probe-map.mjs <dist> <out dir> --track <id> --views u:h:p,… [--meshes <regex>]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg), track = opt("track"), meshes = opt("meshes", "runner");
const views = opt("views").split(",").map((v) => v.split(":").map(Number));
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
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.error(`page: ${e.message}`));
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  await page.waitForFunction(() => window.__windmill?.loading?.allReady?.() === true, null, { timeout: 300000 }).catch(() => {});
  await page.evaluate((id) => { const W = window.__windmill; W.setTrack(id, true); W.freeze(true); }, track);
  const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  for (const [u, h, p] of views) {
    await page.evaluate(([id, u, h, p]) => {
      const W = window.__windmill, V = W.view.camera.position.constructor, Q = W.view.camera.quaternion.constructor;
      const pose = W.tour.designedPose(id, u), up = new V(0, 1, 0);
      const dir = new V(0, 0, -1).applyQuaternion(pose.quaternion).applyQuaternion(new Q().setFromAxisAngle(up, (h * Math.PI) / 180));
      const right = new V().crossVectors(dir, up).normalize();
      dir.applyQuaternion(new Q().setFromAxisAngle(right, (p * Math.PI) / 180)).normalize();
      const B = (g) => [g.x, -g.z, g.y];
      const d = B(dir), aspect = innerWidth / innerHeight, fov = W.tour.effectiveFov(pose.fov);
      W.holdCamera({ pos: B(pose.position), ypr: [(Math.atan2(d[0], d[1]) * 180) / Math.PI, (Math.asin(d[2]) * 180) / Math.PI, 0], f_mm: 36 / aspect / 2 / Math.tan((fov * Math.PI) / 360), aspect });
    }, [track, u, h, p]);
    await frames(30);
    const name = `u${u.toFixed(3)}_h${h}_p${p}`.replace("-", "m");
    await page.screenshot({ path: join(out, `${name}.png`) });
    await page.evaluate(() => { window.__windmill.libraryDebug.value = 8; });
    await frames(4);
    await page.screenshot({ path: join(out, `${name}-grid.png`) });
    await page.evaluate(() => { window.__windmill.libraryDebug.value = 0; });
    console.log(`${track} ${name}: ${name}.png, ${name}-grid.png`);
  }
  report = await page.evaluate((pattern) => {
    const W = window.__windmill, B = W.baked(), re = new RegExp(pattern, "i");
    const area = B.areas.find((a) => a.id === B.status.active) ?? B.areas[0];
    const grids = area.probes.grids;
    const V = W.view.camera.position.constructor;
    const pick = (sp) => {
      let best = -1, score = -1, wBest = 0;
      grids.forEach((g, i) => {
        const outside = Math.max(g.min[0] - sp.x, sp.x - g.max[0], g.min[1] - sp.y, sp.y - g.max[1], g.min[2] - sp.z, sp.z - g.max[2]);
        const t = Math.min(1, Math.max(0, (outside - 0.75) / 0.5)), w = 1 - t * t * (3 - 2 * t);
        const s = w + (outside < 0 ? 1 + Math.min(-outside, 1) : 0) + (outside < 0 && g.owns ? 4 : 0);
        if (w > 0 && s > score) { score = s; best = i; wBest = w; }
      });
      return [best, wBest];
    };
    const rows = [];
    W.view.scene.updateMatrixWorld(true);
    W.view.scene.traverse((o) => {
      if (!o.isMesh || !o.geometry?.attributes?.position) return;
      let named = null;
      for (let q = o; q; q = q.parent) if (re.test(q.name ?? "")) { named = q.name; break; }
      if (!named) return;
      const pos = o.geometry.attributes.position, nor = o.geometry.attributes.normal;
      const nm = new (W.view.camera.normalMatrix.constructor)().getNormalMatrix(o.matrixWorld);
      const count = {}, wSum = {}, lo = new V(Infinity, Infinity, Infinity), hi = new V(-Infinity, -Infinity, -Infinity);
      const step = Math.max(1, Math.floor(pos.count / 4000));
      for (let k = 0; k < pos.count; k += step) {
        const p = new V().fromBufferAttribute(pos, k).applyMatrix4(o.matrixWorld);
        const n = nor ? new V().fromBufferAttribute(nor, k).applyMatrix3(nm).normalize() : new V();
        lo.min(p); hi.max(p);
        const [g, w] = pick(p.clone().addScaledVector(n, 0.4));
        const key = g < 0 ? "none" : grids[g].name;
        count[key] = (count[key] ?? 0) + 1; wSum[key] = (wSum[key] ?? 0) + w;
      }
      const total = Object.values(count).reduce((a, b) => a + b, 0);
      rows.push({ mesh: o.name, under: named, material: [o.material].flat()[0]?.name ?? null, lightmapped: !![o.material].flat()[0]?.lightMap,
        bounds: [lo.toArray().map((x) => +x.toFixed(2)), hi.toArray().map((x) => +x.toFixed(2))],
        grids: Object.fromEntries(Object.entries(count).map(([k, c]) => [k, { share: +(c / total).toFixed(3), meanW: +(wSum[k] / c).toFixed(2) }])) });
    });
    return { area: area.id, grids: grids.map((g, i) => ({ i, name: g.name, min: g.min, max: g.max, owns: g.owns })), meshes: rows };
  }, meshes);
} finally {
  await browser.close();
  server.close();
}
writeFileSync(join(out, "probe-map.json"), JSON.stringify({ dist, track, meshes, ...report }, null, 1) + "\n");
console.log(`area ${report.area}; grids ${report.grids.map((g) => `${g.i}=${g.name}${g.owns ? "*" : ""}`).join(" ")}`);
for (const r of report.meshes) console.log(`${r.mesh} (${r.under}; ${r.material}${r.lightmapped ? ", lightmapped" : ""}) ${JSON.stringify(r.bounds)}: ${Object.entries(r.grids).map(([k, v]) => `${k} ${(v.share * 100).toFixed(0)}% w${v.meanW}`).join(", ")}`);
