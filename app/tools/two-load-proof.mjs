// node tools/two-load-proof.mjs <dist> <out-dir> --a "<query>" --b "<query>" [--points 0,0.5] [--tracks a,b]
// A change that takes effect at load (batching, merging: release 10's merge across an unread TEXCOORD_2) can't be
// toggled in one page, so its proof compares page loads. Two loads differ on their own: each freezes the machine at its
// own moment and runs its own clocks (2 Dec: two loads of the same build differed by max 237, p99 184). So every page is
// posed identically first: the machine held (W.pose: sails 0°, cap 0°), the sway clock (the reeds, the water) at 0, the
// simulation and the light shafts off, the camera settled at the same track point and field of view. Variant A loads
// twice (the floor: what two identical loads still differ by), B once; per track and point: the pixel change B vs A
// (max, p99, share over 8) against A vs A, and the main pass's draws in each. Quiet WebKit, the phone profile. Writes
// report.json and the frames where B differs beyond the floor. Exit 1 then. --within water: B may differ only on the
// Zaan's surface (the reflection): every changed pixel outside page B's water mask counts against it. Run it through
//
import { openingServer } from "./opening-server.mjs";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const args = process.argv.slice(2);
const opt = (k) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : null);
const [distArg, outArg] = args.filter((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
const reference = opt("reference-dist");
if (!distArg || !outArg || (!reference && (opt("a") === null || opt("b") === null))) { console.error('usage: node tools/two-load-proof.mjs <dist> <out-dir> --a "<query>" --b "<query>" [--points 0,0.5] [--tracks a,b] [--reference-dist DIST]'); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg);
const points = (opt("points") ?? (reference ? "start,0.5" : "0,0.5")).split(",").map((x) => x === "start" ? x : Number(x));
if (!points.every((u) => u === "start" || Number.isFinite(u) && u >= 0 && u <= 1)) throw new Error("Invalid track sample");
mkdirSync(out, { recursive: true });
const hdr = opt("candidate-hdr");
const aliases = {};
if (hdr) {
  const lighting = JSON.parse(readFileSync(join(dist,"env/lighting.json")));
  const preset = lighting.presets.find(p=>p.id===lighting.default_preset) ?? lighting.presets[0];
  aliases["/"+preset.threejs.hdri_url.replace(/^\//,"")] = resolve(hdr);
}
const candidate = await openingServer(dist, aliases);
const control = reference ? await openingServer(resolve(reference)) : candidate;
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
const open = async (server, query) => {
  const p = await ctx.newPage();
  await p.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off${reference ? "&rpm=0" : "&shafts=off&visible=off"}${query ? `&${query}` : ""}`);
  await p.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
  const failures = await p.evaluate(() => {
    const w = window.__windmill;
    return [...w.library.status.failed, ...(w.baked()?.status.failed ?? []), ...(w.looks.lighting === "failed" ? ["lighting"] : [])];
  });
  if (failures.length) throw new Error(`Incomplete reference or candidate: ${failures.join(", ")}`);
  // The part highlight off (interface, not the model: a caption pulses its parts at moments the proof doesn't choose).
  await p.evaluate((heading) => { const W = window.__windmill; W.pose({ sailDeg: 0, capYawDeg: heading }); W.wind.time.value = 0; document.body.classList.add("clean"); W.highlighter.pulse = () => {}; W.highlighter.set = () => {}; W.highlighter.clear(); }, reference ? -101 : 0);
  return p;
};
const a = await open(control, opt("a")), a2 = await open(control, opt("a")), b = await open(candidate, opt("b"));
const place = (p, id, u) => p.evaluate(async ([id, u]) => {
  const W = window.__windmill, T = W.tour;
  W.setTrack(id, true); T.idleSeconds = 1e9; T.idle = 0; T.s.set((u === "start" ? T.track.start ?? 0 : u) * T.length); T.yaw.set(0); T.pitch.set(0);
  T.fov.set(T.track.fovDefault ?? T.track.fov[1]);
  W.wind.time.value = 0;
  const t0 = performance.now(); let still = 0, last = null;
  while (performance.now() - t0 < 8000 && still < 30) {
    await new Promise((ok) => requestAnimationFrame(ok));
    const c = W.view.camera, now = `${c.fov.toFixed(4)} ${c.position.toArray().map((v) => v.toFixed(5))} ${c.quaternion.toArray().map((v) => v.toFixed(6))}`;
    still = now === last && !T.transition && T.fade === 0 ? still + 1 : 0; last = now;
  }
  const c = W.view.camera;
  if (![...c.position.toArray(), ...c.quaternion.toArray(), c.fov].every(Number.isFinite)) throw new Error(`Invalid camera at ${id} ${u}`);
  let n = 0; const r = W.view.renderer, orig = r.renderBufferDirect;
  r.renderBufferDirect = function (cam) { if (cam === W.view.camera) n++; return orig.apply(this, arguments); };
  await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
  r.renderBufferDirect = orig;
  await new Promise((ok) => setTimeout(ok, 400));
  return { draws: n / 2, lit: W.baked()?.status.active ?? null };
}, [id, u]);
const compare = (x, y) => a.evaluate(async ([x, y]) => {
  const load = async (s) => createImageBitmap(await (await fetch(`data:image/png;base64,${s}`)).blob());
  const ia = await load(x), ib = await load(y), w = ia.width, h = ia.height, c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(ia, 0, 0); const da = g.getImageData(0, 0, w, h).data; g.drawImage(ib, 0, 0); const db = g.getImageData(0, 0, w, h).data;
  const hist = new Uint32Array(256); let max = 0;
  for (let i = 0; i < w * h; i++) { const d = Math.max(Math.abs(da[4 * i] - db[4 * i]), Math.abs(da[4 * i + 1] - db[4 * i + 1]), Math.abs(da[4 * i + 2] - db[4 * i + 2])); hist[d]++; if (d > max) max = d; }
  let acc = 0, p99 = 0, over8 = 0; for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= 0.99 * w * h) { p99 = v; break; } } for (let v = 9; v < 256; v++) over8 += hist[v];
  return { max, p99, over8: over8 / (w * h), countOver8: over8 };
}, [x.toString("base64"), y.toString("base64")]);

// Grab the finished main pass at the renderer's actual phone resolution, before the browser
// resamples it to the device screen. This observes the normal camera, mirror and visible-set frame.
const framebuffer = async (p) => Buffer.from(await p.evaluate(() => new Promise((resolve, reject) => {
  const W = window.__windmill, r = W.view.renderer, original = r.render;
  const timer = setTimeout(() => { r.render = original; reject(new Error("No main frame")); }, 5000);
  r.render = function(scene, camera) {
    const result = original.call(this, scene, camera);
    if (camera !== W.view.camera || r.getRenderTarget()) return result;
    clearTimeout(timer); r.render = original;
    const gl = r.getContext(), w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, bytes = new Uint8Array(w*h*4);
    gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
    const c = document.createElement("canvas"); c.width = w; c.height = h;
    const g = c.getContext("2d"), data = g.createImageData(w,h), stride = w*4;
    for (let y=0;y<h;y++) data.data.set(bytes.subarray(y*stride,(y+1)*stride),(h-y-1)*stride);
    g.putImageData(data,0,0);
    resolve(c.toDataURL("image/png").split(",")[1]);
    return result;
  };
})), "base64");

const ids = opt("tracks")?.split(",") ?? await b.evaluate(() => window.__windmill.tracks.map((t) => t.id));
const rows = [], fails = [];
for (const id of ids) for (const u of points) {
  const ra = await place(a, id, u), ra2 = await place(a2, id, u), rb = await place(b, id, u);
  // Every page settled together: the room's exposure eases over frames after a move (main.ts), past the camera's stillness.
  await Promise.all([a, a2, b].map((p) => p.waitForTimeout(2500)));
  const shot = reference ? framebuffer : (p) => p.screenshot();
  const [sa, sa2, sb] = await Promise.all([a, a2, b].map(shot));
  const floor = await compare(sa, sa2), d = await compare(sa, sb), d2 = await compare(sa2, sb);
  // --within water: the change outside the water's surface (page B's own mask: the water white, all else black).
  let outside = null;
  if (args.includes("--within")) {
    const mask = await b.evaluate(async () => {
      const W = window.__windmill, scene = W.view.scene, water = new Set(W.library.waterMeshes().flatMap((m) => [m, m.userData.batchedInto].filter(Boolean)));
      const white = W.makeFlat(0xffffff), black = W.makeFlat(0x000000), saved = [];
      scene.traverse((o) => { if (o.isMesh || o.isPoints) { saved.push([o, o.material, o.visible]); if (o.isPoints) o.visible = false; else o.material = water.has(o) ? white : black; } });
      const bg = scene.background; scene.background = null; window.__restoreMask = () => { scene.background = bg; for (const [o, m, v] of saved) { o.material = m; o.visible = v; } };
      await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    });
    const m = await b.screenshot();
    await b.evaluate(() => { window.__restoreMask(); });
    outside = await a.evaluate(async ([x, y, mk]) => {
      const load = async (s) => createImageBitmap(await (await fetch(`data:image/png;base64,${s}`)).blob());
      const ia = await load(x), ib = await load(y), im = await load(mk), w = ia.width, h = ia.height, c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(ia, 0, 0); const da = g.getImageData(0, 0, w, h).data; g.drawImage(ib, 0, 0); const db = g.getImageData(0, 0, w, h).data; g.drawImage(im, 0, 0); const dm = g.getImageData(0, 0, w, h).data;
      let n = 0, max = 0, inWater = 0;
      for (let i = 0; i < w * h; i++) { if (dm[4 * i] > 128) { inWater++; continue; } const dd = Math.max(Math.abs(da[4 * i] - db[4 * i]), Math.abs(da[4 * i + 1] - db[4 * i + 1]), Math.abs(da[4 * i + 2] - db[4 * i + 2])); if (dd > 8) n++; if (dd > max) max = dd; }
      return { overEightOutside: n, maxOutside: max, waterShare: +(inWater / (w * h)).toFixed(4) };
    }, [sa.toString("base64"), sb.toString("base64"), m.toString("base64")]);
  }
  if (args.includes("--pairs")) console.log(`  pairs at ${id} u${u}: a/a2 ${floor.max}/${floor.p99}/${(floor.over8 * 100).toFixed(3)}%  a/b ${d.max}/${d.p99}/${(d.over8 * 100).toFixed(3)}%  a2/b ${d2.max}/${d2.p99}/${(d2.over8 * 100).toFixed(3)}%`);
  const row = { track: id, u, drawsA: ra.draws, drawsB: rb.draws, lit: [ra.lit, ra2.lit, rb.lit], floor, change: d, changeVsSecondReference: d2, outside };
  rows.push(row);
  const beyond = (delta) => delta.p99 > Math.min(3,floor.p99) || delta.max > floor.max || delta.countOver8 > floor.countOver8;
  const over = reference ? beyond(d) || beyond(d2) || floor.p99 > 3 || ra.draws <= 0 || ra.draws !== rb.draws || ra2.draws !== rb.draws || new Set(row.lit).size !== 1 : outside ? outside.overEightOutside > Math.round(floor.over8 * 2532 * 1170) + 2 || outside.maxOutside > Math.max(8, floor.max)
    : d.max > Math.max(1, floor.max) || d.p99 > floor.p99 || d.over8 > floor.over8 + 0.00005;
  if (over) { fails.push(`${id} u${u}: B vs A max ${d.max} p99 ${d.p99} over8 ${(d.over8 * 100).toFixed(3)}% (A vs A: ${floor.max} / ${floor.p99} / ${(floor.over8 * 100).toFixed(3)}%)`); writeFileSync(join(out, `${id}-u${u}-A.png`), sa); writeFileSync(join(out, `${id}-u${u}-B.png`), sb); }
  console.log(`${id} u${u}: draws A ${ra.draws} B ${rb.draws}; B vs A max ${d.max} p99 ${d.p99} over8 ${(d.over8 * 100).toFixed(3)}%; A vs A max ${floor.max} p99 ${floor.p99} over8 ${(floor.over8 * 100).toFixed(3)}%${outside ? `; outside the water: ${outside.overEightOutside} px over 8, max ${outside.maxOutside} (water ${(outside.waterShare * 100).toFixed(1)}% of the frame)` : ""}${new Set(row.lit).size > 1 ? `; LIT ${row.lit.join("/")}` : ""}`);
}
writeFileSync(join(out, "report.json"), JSON.stringify({ dist, reference, a: opt("a"), b: opt("b"), rows, fails }, null, 1) + "\n");
console.log(fails.length ? `FAIL (${fails.length}):\n  ${fails.join("\n  ")}` : `PASS: ${rows.length} points, ${reference ? "both candidate comparisons within A/A noise and p99 <= 3" : "B within same-build noise"}`);
await browser.close();
candidate.close();
if (control !== candidate) control.close();
process.exit(fails.length ? 1 : 0);
