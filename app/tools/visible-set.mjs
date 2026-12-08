// node tools/visible-set.mjs <dist> --out <file.visible.json> [--tracks water,dyke]
// The visible set (src/render/visible.ts; release 9, the review, 2 Dec), measured and proved on a built release, in
// quiet WebKit at the phone profile (390x844 @3x):
// - measure: from every eye 0.5 m along each listed outdoor track (the tour's own poses), the mill's base rendered at
//   2048x1536 (at least 0.004°/px, finer than the phone at full zoom), each interior-only drawable (visible.ts
//   interiorDrawables) in its own colour behind everything else, glass see-through; whatever shows from any eye stays;
// - prove: the set hidden against shown at 5 points along the track, at the default and the narrowest field of view (the
//   fov let settle first), with a noise floor of two captures: the tier swap's bar, max ≤ 29 and p99 ≤ 3. A point that
//   fails shrinks the set by every drawable covering a pixel that changed (an ID render at that pose), and is proved again;
// - counts each track's main-pass draws with the set hidden and shown.
// Writes the set for the model's sha-256 (the app uses it only for those bytes) with every measure, to --out (an explicit
// target: the release's models/mill-grey.visible.json). Exit 1 when a proof fails even after shrinking (each failing
// point's shown and hidden frames are kept in <out>.fail/). Through gpu.py
// --kind parallel.
import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const args = process.argv.slice(2);
const opt = (k) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : null);
const distArg = args.find((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
const outArg = opt("out");
if (!distArg || !outArg) { console.error("usage: node tools/visible-set.mjs <dist> --out <file.visible.json> [--tracks water,dyke]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg);
const tracks = (opt("tracks") ?? "water,dyke").split(",");
const sha256 = createHash("sha256").update(readFileSync(join(dist, "models/mill-grey.glb"))).digest("hex");
const BAR = { max: 29, p99: 3 };
// A change passes inside the bar, or inside what two captures of the unchanged page differ by (the water's ripples and
// the air move between captures even with the machine frozen): never worse than doing nothing.
const within = (d, noise) => d.max <= Math.max(BAR.max, noise.max) && d.p99 <= Math.max(BAR.p99, noise.p99);
mkdirSync(dirname(out), { recursive: true });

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
const page = await (await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true })).newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off&visible=off`);
await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
// The part highlight off: it's interface, not the model, and a caption (on arriving at a track, or 7.6 s after the
// reveal) pulses its parts' colours for 1.4 s at moments the proof doesn't choose (2 Dec: the zoomed water view's sails
// pulsed between the proof's captures, twice in a row, and read as the set's change).
await page.evaluate(() => { const W = window.__windmill; W.freeze(true); document.body.classList.add("clean"); W.highlighter.pulse = () => {}; W.highlighter.set = () => {}; W.highlighter.clear(); });

/** Max, p99 and share over 8 of the per-pixel channel change between two PNGs, and the changed pixels' mask (> 8). */
const compare = (a, b) => page.evaluate(async ([a, b]) => {
  const load = async (s) => createImageBitmap(await (await fetch(`data:image/png;base64,${s}`)).blob());
  const ia = await load(a), ib = await load(b), w = ia.width, h = ia.height, c = new OffscreenCanvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(ia, 0, 0); const da = g.getImageData(0, 0, w, h).data; g.drawImage(ib, 0, 0); const db = g.getImageData(0, 0, w, h).data;
  const hist = new Uint32Array(256), changed = [];
  let max = 0;
  for (let i = 0; i < w * h; i++) {
    const d = Math.max(Math.abs(da[4 * i] - db[4 * i]), Math.abs(da[4 * i + 1] - db[4 * i + 1]), Math.abs(da[4 * i + 2] - db[4 * i + 2]));
    hist[d]++; if (d > max) max = d; if (d > 8 && changed.length < 200000) changed.push([(i % w) / w, Math.floor(i / w) / h]);
  }
  let acc = 0, p99 = 0, over8 = 0; for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= 0.99 * w * h) { p99 = v; break; } } for (let v = 9; v < 256; v++) over8 += hist[v];
  window.__changed = changed;
  return { max, p99, over8: +(over8 / (w * h)).toFixed(5) };
}, [a.toString("base64"), b.toString("base64")]);

/** Puts the tour at u with the fov settled (default or narrowest). */
const pose = (id, u, zoom) => page.evaluate(async ([id, u, zoom]) => {
  const W = window.__windmill, T = W.tour;
  if (T.track.id !== id) W.setTrack(id, true);
  T.idleSeconds = 1e9; T.idle = 0;
  T.s.set(T.s.min + u * (T.s.max - T.s.min));
  const f = zoom ? T.track.fov[0] : T.track.fovDefault ?? T.track.fov[1];
  T.fov.set(f); T.yaw.set(0); T.pitch.set(0);
  // Settled: the fov and the camera unchanged for 20 frames (at most 6 s).
  const t0 = performance.now(); let still = 0, last = null;
  while (performance.now() - t0 < 6000 && still < 20) {
    await new Promise((ok) => requestAnimationFrame(ok));
    const c = W.view.camera, now = `${c.fov.toFixed(3)} ${c.position.toArray().map((v) => v.toFixed(4)).join(",")} ${c.quaternion.toArray().map((v) => v.toFixed(5)).join(",")}`;
    still = now === last && !T.transition && T.fade === 0 ? still + 1 : 0; last = now;
  }
  // And no full tier still landing or crossfading in (a zoomed view asks for more); at most 60 s.
  const t1 = performance.now();
  while (W.library?.settling && performance.now() - t1 < 60000) await new Promise((ok) => setTimeout(ok, 100));
  await new Promise((ok) => setTimeout(ok, 300));
}, [id, u, zoom]);
const shot = async (enabled) => { await page.evaluate((on) => { window.__windmill.visible.enabled = on; }, enabled); await page.waitForTimeout(400); return page.screenshot(); };

/** The IDs of what shows: interior drawables in their own colour, everything else black, glass hidden; at the given
 * camera or from eyes along the track. Returns the sigs seen. */
const idRender = (list, mode) => page.evaluate(async ([list, mode]) => {
  const W = window.__windmill, scene = W.view.scene, r = W.view.renderer, gl = r.getContext(), V = W.view.camera.position.constructor;
  const want = new Set(list), drawables = [];
  scene.traverse((o) => { if (o.isMesh) { const s = W.visible.sig(o); if (s && want.has(s)) drawables.push(o); } });
  const idOf = new Map(drawables.map((o, i) => [o, i + 1])), sigOfId = new Map(drawables.map((o, i) => [i + 1, W.visible.sig(o)]));
  const Mat = W.makeFlat(0x000000).constructor, glass = new Set(W.mill.glass), saved = [];
  scene.traverse((o) => {
    if (o.isPoints || o.isSprite || o.isLine) { saved.push([o, o.material, o.visible]); o.visible = false; return; }
    if (!o.isMesh) return;
    saved.push([o, o.material, o.visible]);
    if (!o.visible) return;
    const id = idOf.get(o), isGlass = glass.has(o) || /glass/.test(o.material?.name ?? "") || (o.material?.transparent && !id);
    if (id) { const m = new Mat(); m.color.setRGB((id & 255) / 255, ((id >> 8) & 255) / 255, 0.5, "srgb-linear"); m.toneMapped = false; m.fog = false; m.side = o.material.side; o.material = m; }
    else if (isGlass) o.visible = false;
    else { const m = new Mat(); m.color.setRGB(0, 0, 0, "srgb-linear"); m.toneMapped = false; m.fog = false; m.side = o.material?.side ?? 0; o.material = m; }
  });
  const bg = scene.background, fog = scene.fog; scene.background = null; scene.fog = null;
  const was = { size: r.getSize(new V()), ratio: r.getPixelRatio(), out: r.outputColorSpace, tm: r.toneMapping, sh: r.shadowMap.enabled };
  const seen = new Set(), hits = new Map();
  try {
    r.outputColorSpace = "srgb-linear"; r.toneMapping = 0; r.shadowMap.enabled = false; r.setPixelRatio(1);
    const read = (w, h) => { const px = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px); return px; };
    if (mode.eyes) {
      const sh = W.visible.shell(), centre = new V(sh.cx, (sh.top + mode.floorY) / 2, sh.cz), rad = Math.hypot(sh.r, (sh.top - mode.floorY) / 2) + 0.5;
      const cam = new W.view.camera.constructor(10, 2048 / 1536, 0.05, 500);
      r.setSize(2048, 1536, false);
      for (const e of mode.eyes) {
        const at = new V(...e), d = at.distanceTo(centre);
        if (d <= rad * 1.05) { seen.add("*"); continue; } // an eye inside the shell's sphere: not this tool's case
        cam.position.copy(at); cam.lookAt(centre); cam.fov = ((2 * Math.asin(Math.min(1, rad / d)) * 180) / Math.PI) * 1.1; cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
        r.setRenderTarget(null); r.setClearColor(0x000000, 1); r.clear(); r.render(scene, cam);
        const px = read(2048, 1536);
        for (let i = 0; i < px.length; i += 4) if (px[i + 2] > 64) seen.add(sigOfId.get(px[i] | (px[i + 1] << 8)));
      }
    } else {
      // At the camera as it is, the canvas's own size: which sigs cover the changed pixels (window.__changed, 0..1).
      const w = Math.round(was.size.x * was.ratio), h = Math.round(was.size.y * was.ratio);
      r.setSize(w, h, false);
      r.setRenderTarget(null); r.setClearColor(0x000000, 1); r.clear(); r.render(scene, W.view.camera);
      const px = read(w, h);
      for (const [fx, fy] of window.__changed ?? []) {
        // A 5 px neighbourhood (the screenshot's pixel and the buffer's differ by rounding), y flipped (GL's origin).
        const x0 = Math.round(fx * w), y0 = h - 1 - Math.round(fy * h);
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
          const x = x0 + dx, y = y0 + dy; if (x < 0 || y < 0 || x >= w || y >= h) continue;
          const i = 4 * (y * w + x); if (px[i + 2] > 64) { const s = sigOfId.get(px[i] | (px[i + 1] << 8)); seen.add(s); hits.set(s, (hits.get(s) ?? 0) + 1); }
        }
      }
    }
  } finally {
    r.setPixelRatio(was.ratio); r.setSize(was.size.x, was.size.y, false); r.outputColorSpace = was.out; r.toneMapping = was.tm; r.shadowMap.enabled = was.sh;
    scene.background = bg; scene.fog = fog;
    for (const [o, m, v] of saved) { o.material = m; o.visible = v; }
  }
  return [...seen].filter(Boolean);
}, [list, mode]);

const drawsNow = () => page.evaluate(async () => {
  const W = window.__windmill, r = W.view.renderer; let n = 0; const orig = r.renderBufferDirect;
  r.renderBufferDirect = function (cam) { if (cam === W.view.camera) n++; return orig.apply(this, arguments); };
  await new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
  r.renderBufferDirect = orig; return n / 2;
});

const result = { sha256, made: new Date().toISOString(), bar: BAR, tracks: {} };
const fails = [];
for (const id of tracks) {
  await pose(id, 0, false);
  const m = await page.evaluate(async (id) => {
    const W = window.__windmill, T = W.tour, L = T.s.max - T.s.min, eyes = [];
    for (let k = 0; k <= Math.ceil(L / 0.5); k++) {
      T.s.set(T.s.min + Math.min(L, k * 0.5));
      await new Promise((ok) => requestAnimationFrame(ok)); await new Promise((ok) => requestAnimationFrame(ok));
      eyes.push(W.view.camera.position.toArray());
    }
    T.s.set(T.s.min);
    const base = W.mill.parts.get("base"); const V = W.view.camera.position.constructor; let floorY = Infinity;
    base.traverse((o) => { if (o.isMesh) { o.geometry.computeBoundingBox(); floorY = Math.min(floorY, new V().copy(o.geometry.boundingBox.min).applyMatrix4(o.matrixWorld).y); } });
    return { eyes, floorY, candidates: W.visible.interior().map((o) => W.visible.sig(o)), lit: W.baked()?.status.active ?? null };
  }, id);
  const seen = new Set(await idRender(m.candidates, { eyes: m.eyes, floorY: m.floorY }));
  if (seen.has("*")) { fails.push(`${id}: an eye is inside the shell's sphere: not an outdoor track for this tool`); continue; }
  let hidden = m.candidates.filter((s) => !seen.has(s));
  const row = { lit: m.lit, eyes: m.eyes.length, candidates: m.candidates.length, seen: seen.size, shrunk: [], points: [] };
  for (const u of [0, 0.25, 0.5, 0.75, 1]) for (const zoom of [false, true]) {
    for (let round = 0; ; round++) {
      await page.evaluate(([id, hidden, sha]) => window.__windmill.visible.use({ sha256: sha, tracks: { [id]: { hidden } } }), [id, hidden, sha256]);
      await pose(id, u, zoom);
      const a1 = await shot(false), a2 = await shot(false), b = await shot(true);
      const noise = await compare(a1, a2), d = await compare(a1, b);
      const ok = within(d, noise);
      // A failing point keeps its frames beside the output (<out>.fail/), to look at before deciding anything.
      if (!ok) { const dir = `${out}.fail`; mkdirSync(dir, { recursive: true }); const tag = `${id}-u${u}${zoom ? "z" : ""}-r${round}`; writeFileSync(join(dir, `${tag}-shown.png`), a1); writeFileSync(join(dir, `${tag}-hidden.png`), b); }
      if (ok || round >= 4) { row.points.push({ u, zoom, noise: noise.max, noiseP99: noise.p99, max: d.max, p99: d.p99, over8: d.over8, rounds: round, ok }); if (!ok) fails.push(`${id} u${u}${zoom ? " zoomed" : ""}: max ${d.max}, p99 ${d.p99} after ${round} shrinks`); break; }
      // Shrink: what covers the changed pixels, among the hidden, leaves the set.
      const covering = await idRender(hidden, {});
      if (!covering.length) { row.points.push({ u, zoom, noise: noise.max, max: d.max, p99: d.p99, over8: d.over8, rounds: round, ok: false, note: "no hidden drawable covers the change" }); fails.push(`${id} u${u}${zoom ? " zoomed" : ""}: max ${d.max} and nothing hidden covers it`); break; }
      row.shrunk.push(...covering);
      hidden = hidden.filter((s) => !covering.includes(s));
    }
  }
  await page.evaluate(([id, hidden, sha]) => window.__windmill.visible.use({ sha256: sha, tracks: { [id]: { hidden } } }), [id, hidden, sha256]);
  await pose(id, 0, false);
  await page.evaluate(() => { window.__windmill.visible.enabled = false; });
  const shown = await drawsNow();
  await page.evaluate(() => { window.__windmill.visible.enabled = true; });
  const without = await drawsNow();
  row.draws = { shown, hidden: without };
  result.tracks[id] = { hidden, ...row };
  console.log(`${id}: lit ${m.lit}; ${m.candidates.length} interior drawables, ${seen.size} seen from ${m.eyes.length} eyes, ${hidden.length} hidden${row.shrunk.length ? ` (${row.shrunk.length} given back by the proof)` : ""}; draws at the start ${shown} -> ${without}; proof ${row.points.map((p) => `u${p.u}${p.zoom ? "z" : ""} ${p.max}/${p.p99} (noise ${p.noise}/${p.noiseP99})`).join(" ")}`);
}

result.errors = errors;
result.fails = fails;
writeFileSync(out, JSON.stringify(result, null, 1) + "\n");
console.log(fails.length ? `FAIL (${fails.length}):\n  ${fails.join("\n  ")}` : `PASS: wrote ${out}`);
await browser.close();
srv.close();
process.exit(fails.length || errors.length ? 1 : 0);
