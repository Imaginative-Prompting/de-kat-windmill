// node tools/samplers.mjs <dist> <out.json> [--desktop] [--tracks a,b]
// Texture units per material, measured (release 12; the bake, 5 Dec: lib:runner-granite-red at 16 of 16 with six probe
// grids, one sampler each). In quiet WebKit, at phone size (390×844 @3, touch) or --desktop (1440×900 @1): after the
// reveal, every track's start is shown, then every material drawn so far has its linked program read back
// (gl.getActiveUniform: every sampler uniform, arrays by their size) against the device's MAX_TEXTURE_IMAGE_UNITS.
// Exit 1 if any material is over --max (default 12).
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/samplers.mjs <dist> <out.json> [--desktop] [--tracks a,b] [--max 12]"); process.exit(2); }
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
const desktop = rest.includes("--desktop"), max = Number(opt("max", "12"));
const dist = resolve(distArg);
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
  const ctx = await browser.newContext(desktop ? { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 } : { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  await page.waitForFunction(() => window.__windmill?.loading?.allReady?.() === true, null, { timeout: 300000 }).catch(() => {});
  const ids = opt("tracks", "") ? opt("tracks", "").split(",") : await page.evaluate(() => window.__windmill.tracks.map((t) => t.id));
  for (const id of ids) {
    await page.evaluate((id) => window.__windmill.setTrack(id, true), id);
    await page.evaluate(() => new Promise((ok) => { let n = 0; const f = () => (++n >= 45 ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }));
  }
  report = await page.evaluate(() => {
    const W = window.__windmill, r = W.view.renderer, gl = r.getContext();
    const SAMPLERS = new Set([0x8b5e, 0x8b5f, 0x8b60, 0x8b62, 0x8dc1, 0x8dc4, 0x8dc5, 0x8dca, 0x8dcb, 0x8dcc, 0x8dcf, 0x8dd2, 0x8dd3, 0x8dd4, 0x8dd7]);
    const seen = new Map();
    W.view.scene.traverse((o) => {
      for (const m of [o.material].flat()) {
        if (!m || seen.has(m)) continue;
        const prog = r.properties.get(m)?.currentProgram?.program;
        if (!prog) continue;
        const names = [];
        let units = 0;
        const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
        for (let i = 0; i < n; i++) {
          const u = gl.getActiveUniform(prog, i);
          if (u && SAMPLERS.has(u.type)) { units += u.size; names.push(u.size > 1 ? `${u.name}×${u.size}` : u.name); }
        }
        const lib = m.userData?.library;
        seen.set(m, { material: m.name || m.type, pick: lib ? `${lib.material}/${lib.variant}` : null, type: m.type, units, samplers: names, lightmap: !!m.lightMap });
      }
    });
    const rows = [...seen.values()].sort((a, b) => b.units - a.units);
    return { maxUnits: gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS), shadows: r.shadowMap.enabled, programs: r.info.programs?.length ?? null, materials: rows.length, worst: rows.slice(0, 12), histogram: rows.reduce((h, x) => ((h[x.units] = (h[x.units] ?? 0) + 1), h), {}) };
  });
} finally {
  await browser.close();
  server.close();
}
report = { dist, device: desktop ? "desktop 1440x900@1" : "phone 390x844@3", limit: max, ...report };
writeFileSync(resolve(outArg), JSON.stringify(report, null, 2) + "\n");
const w = report.worst[0];
console.log(`${report.device}: ${report.materials} materials drawn, MAX_TEXTURE_IMAGE_UNITS ${report.maxUnits}, shadows ${report.shadows}; units per material ${JSON.stringify(report.histogram)}`);
console.log(`worst: ${w?.material} (${w?.pick}) ${w?.units} units: ${w?.samplers.join(", ")}`);
process.exit(w && w.units > max ? 1 : 0);
