// node tools/colour.mjs <dist> <out-dir> [--browser webkit|chromium] [--tone agx|neutral|aces|none] [--query "k=v&…"]
// Measures the colour the app really shows for a few library materials, against the material library's chips (the WP-21b
// sheet's Frame = the footage, Lit = the material lit in Blender). For each target it finds the track that shows the most
// of it, renders the frame, masks exactly that material's meshes (a flat white/black pass), erodes the mask off the edges,
// and averages the displayed pixels in linear light. It reports CIELAB L*, C*, hue and ΔE76 against both chips, writes
// report.json/report.md and one still per target, and dumps how each base-colour texture reached the GPU (format and
// colour space).

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const { chromium, webkit } = await quietBrowser();

const [distArg, outArg] = process.argv.slice(2).filter((a) => !a.startsWith("--"));
if (!distArg || !outArg) { console.error("usage: node tools/colour.mjs <dist> <out-dir> [--browser webkit|chromium]"); process.exit(2); }
const arg = (k, d) => (process.argv.includes(k) ? process.argv[process.argv.indexOf(k) + 1] : d);
const browserName = arg("--browser", "webkit");
// --tone agx|neutral|aces|none: try another tone mapping than the preset's (a comparison, not the app's setting).
const tone = arg("--tone", null);
const TONES = { none: 0, aces: 4, agx: 6, neutral: 7 };
const dist = resolve(distArg), out = resolve(outArg);
mkdirSync(out, { recursive: true });

/** The targets: which meshes (the model's extras.library pick, or for an older GLB its grey material name and part) and the
 * chips they should match. */
const TARGETS = [
  { id: "pantiles", label: "Shed roof pantiles", lib: "ext-shed-cladding/red-pantiles", grey: ["grey-roof"], parts: null, frame: "#c4785c", lit: "#996451", chip: "29b. Weathered Red S-Pantiles" },
  { id: "stage-deck", label: "Stage deck", lib: "ext-stage-deck/chevron-wet", grey: ["grey-wood", "grey-stage-deck"], parts: ["stage"], frame: "#86583a", lit: "#744d35", chip: "26. Wet Chevron Stage Deck" },
  { id: "zaans-green", label: "Zaans green paint", lib: "ext-mill-paint/zaans-green", grey: ["grey-paint"], parts: ["tail", "cap", "crane", "winding-wheel", "stage"], frame: "#006656", lit: "#1f564c", chip: "27a. Zaans Emerald Green Paint" },
  { id: "tarred-boarding", label: "Black tarred shed boarding", lib: "ext-shed-cladding/tarred-boarding", grey: ["grey-shed"], parts: null, frame: "#1a1a1f", lit: "#242528", chip: "29a. Black-Tarred Shed Clapboard" },
  { id: "thatch", label: "Reed thatch", lib: "ext-reed-thatch/mossy", grey: ["grey-thatch"], parts: null, frame: "#3f3a32", lit: "#37352f", chip: "28a. Close-Up Mossy Reed Thatch" },
  { id: "weeg-skirt", label: "Weeg skirt (sage green)", lib: "ext-mill-paint/skirt-green", grey: ["grey-paint-weeg"], parts: null, frame: "#91d49d", lit: "#87a78d", chip: "27b. Zaans Pastel Sage Skirt/Slats" },
];

// ── colour maths (sRGB D65 → CIELAB) ──────────────────────────────────────────────────────────────
const toLin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toSrgb = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
const hexToLin = (h) => [1, 3, 5].map((i) => toLin(parseInt(h.slice(i, i + 2), 16) / 255));
const linToHex = (l) => "#" + l.map((c) => Math.round(Math.min(1, Math.max(0, toSrgb(c))) * 255).toString(16).padStart(2, "0")).join("");
function lab([r, g, b]) {
  const X = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047, Y = 0.2126 * r + 0.7152 * g + 0.0722 * b, Z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
  const f = (t) => (t > 216 / 24389 ? Math.cbrt(t) : (24389 / 27 * t + 16) / 116);
  const L = 116 * f(Y) - 16, A = 500 * (f(X) - f(Y)), B = 200 * (f(Y) - f(Z));
  return { L, a: A, b: B, C: Math.hypot(A, B), h: ((Math.atan2(B, A) * 180) / Math.PI + 360) % 360 };
}
const dE = (p, q) => Math.hypot(p.L - q.L, p.a - q.a, p.b - q.b);
const r1 = (x) => Math.round(x * 10) / 10;

// ── serve the build ───────────────────────────────────────────────────────────────────────────────
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".hdr": "application/octet-stream" };
const srv = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));

const type = browserName === "chromium" ? chromium : webkit;
const browser = await type.launch();
const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 })).newPage();
const logs = [];
page.on("console", (m) => { if (m.type() === "error") logs.push(m.text()); });
page.on("pageerror", (e) => logs.push(e.message));
// --query "k=v&…": more page parameters (e.g. model=<file>.glb).
await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off${arg("--query", null) ? `&${arg("--query", null)}` : ""}`);
await page.waitForFunction(() => { const W = window.__windmill; return W && W.stats.frames > 10 && /^textures/.test(W.looks.library) && W.looks.lighting !== "off" && (window.__windmill?.loading?.phase ?? "ready") === "ready"; }, null, { timeout: 180000 });
await page.evaluate(() => document.body.classList.add("clean"));
if (tone) await page.evaluate((t) => { const r = window.__windmill.view.renderer; r.toneMapping = t; window.__windmill.view.scene.traverse((o) => { if (o.material) for (const m of [o.material].flat()) m.needsUpdate = true; }); }, TONES[tone]);

// In the page: masks and displayed colours for every target, from the current camera.
const measure = (targets) => page.evaluate((targets) => {
  const W = window.__windmill;
  const { view, mill, library } = W;
  const { renderer, scene, camera } = view;
  const gl = renderer.getContext();
  const originals = library.originals ?? new Map();
  const partOf = (o) => { for (let p = o; p; p = p.parent) { const n = p.userData?.name ?? p.name; if (n?.startsWith("part:")) return n.slice(5); } return ""; };
  const meshes = [];
  mill.root.traverse((o) => { if (o.isMesh && o.visible) meshes.push(o); });
  const greyOf = (m) => (originals.get(m) ?? m.material).name;
  const libOf = (m) => { const l = (originals.get(m) ?? m.material).userData?.library; return l ? `${l.material}/${l.variant}` : null; };
  const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
  const read = () => { const px = new Uint8Array(w * h * 4); gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px); return px; };
  // The frame as shown, and the albedo as decoded (the library's debug 2: unlit, untoned).
  renderer.render(scene, camera);
  const shown = read();
  W.libraryDebug.value = 2;
  renderer.render(scene, camera);
  const albedo = read();
  W.libraryDebug.value = 0;
  // Flat masks.
  const saved = new Map(meshes.map((m) => [m, m.material]));
  const fog = scene.fog, bg = scene.background, tm = renderer.toneMapping;
  scene.fog = null; scene.background = null;
  const results = {};
  for (const t of targets) {
    const hit = (m) => { const l = libOf(m); return l ? l === t.lib : t.grey.includes(greyOf(m)) && (!t.parts || t.parts.includes(partOf(m))); };
    for (const m of meshes) m.material = hit(m) ? W.maskWhite : W.maskBlack;
    renderer.render(scene, camera);
    const mask = read();
    // Erode by 2 px: only pixels whose 5×5 neighbourhood is all target.
    const inside = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) inside[i] = mask[i * 4] > 200 ? 1 : 0;
    let n = 0; const sum = [0, 0, 0], sumA = [0, 0, 0];
    const lin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      let ok = 1;
      for (let dy = -2; dy <= 2 && ok; dy++) for (let dx = -2; dx <= 2; dx++) if (!inside[(y + dy) * w + x + dx]) { ok = 0; break; }
      if (!ok) continue;
      const i = (y * w + x) * 4;
      sum[0] += lin(shown[i]); sum[1] += lin(shown[i + 1]); sum[2] += lin(shown[i + 2]); n++;
      sumA[0] += lin(albedo[i]); sumA[1] += lin(albedo[i + 1]); sumA[2] += lin(albedo[i + 2]);
    }
    results[t.id] = { pixels: n, lin: n ? sum.map((s) => s / n) : null, albedo: n ? sumA.map((s) => s / n) : null, slots: [...new Set(meshes.filter(hit).map((m) => saved.get(m).name))] };
  }
  for (const [m, mat] of saved) m.material = mat;
  scene.fog = fog; scene.background = bg; renderer.toneMapping = tm;
  return { results, size: [w, h], toneMapping: renderer.toneMapping, exposure: renderer.toneMappingExposure, outputColorSpace: renderer.outputColorSpace };
}, targets);

// Flat mask materials, made in the page from the app's own three.
const made = await page.evaluate(async () => {
  const W = window.__windmill;
  if (W.makeFlat) { W.maskWhite = W.makeFlat(0xffffff); W.maskBlack = W.makeFlat(0x000000); return true; }
  return false;
});
if (!made) { console.error("colour: this build has no __windmill.makeFlat (needs the app at or after the colour check's commit)"); process.exit(2); }

// After a track change: its caption shows, and the parts it names pulse once; measure the true colours after that.
const settle = async () => {
  await page.waitForTimeout(600);
  await page.waitForFunction(() => !window.__windmill.highlighter?.active, null, { timeout: 10000 });
};
const tracks = await page.evaluate(() => window.__windmill.tracks.map((t) => t.id));
const best = {};
for (const id of tracks) {
  await page.evaluate((id) => window.__windmill.setTrack(id, true), id);
  await settle();
  const m = await measure(TARGETS);
  for (const t of TARGETS) {
    const r = m.results[t.id];
    if (r.pixels > (best[t.id]?.pixels ?? 0)) best[t.id] = { ...r, track: id, render: m };
  }
}

const textures = await page.evaluate(() => {
  const W = window.__windmill;
  const slots = W.library.slots;
  const e = W.view.renderer.extensions;
  const out = { extensions: Object.fromEntries(["WEBGL_compressed_texture_astc", "EXT_texture_compression_bptc", "WEBGL_compressed_texture_s3tc", "WEBGL_compressed_texture_s3tc_srgb", "WEBGL_compressed_texture_etc", "WEBGL_compressed_texture_etc1"].map((x) => [x, e.has(x)])), slots: {} };
  for (const [key, s] of slots) {
    const t = s.material.u.tBase.value;
    out.slots[key] = t ? { format: t.format, colorSpace: t.colorSpace, type: t.type, compressed: !!t.isCompressedTexture, mips: t.mipmaps?.length ?? 0 } : null;
  }
  return out;
});

const rows = [];
for (const t of TARGETS) {
  const b = best[t.id];
  if (!b?.pixels) { rows.push({ ...t, pixels: 0 }); continue; }
  await page.evaluate((id) => window.__windmill.setTrack(id, true), b.track);
  await settle();
  const m = await measure([t]);
  const r = m.results[t.id];
  await page.screenshot({ path: join(out, `${t.id}.png`) });
  const app = lab(r.lin), frame = lab(hexToLin(t.frame)), lit = lab(hexToLin(t.lit));
  const alb = lab(r.albedo);
  rows.push({ id: t.id, label: t.label, chip: t.chip, track: b.track, pixels: r.pixels, slots: r.slots, app: linToHex(r.lin), albedo: linToHex(r.albedo), albedoLab: { L: r1(alb.L), C: r1(alb.C), h: r1(alb.h) }, frame: t.frame, lit: t.lit,
    appLab: { L: r1(app.L), C: r1(app.C), h: r1(app.h) }, frameLab: { L: r1(frame.L), C: r1(frame.C), h: r1(frame.h) }, litLab: { L: r1(lit.L), C: r1(lit.C), h: r1(lit.h) },
    dE_frame: r1(dE(app, frame)), dE_lit: r1(dE(app, lit)), dL_lit: r1(app.L - lit.L), dC_lit: r1(app.C - lit.C) });
}
const meta = await measure([]);
const slotKeys = await page.evaluate(() => [...window.__windmill.library.slots.keys()]);
const report = { dist, browser: browserName, query: arg("--query", null), slotKeys, toneMapping: meta.toneMapping, exposure: meta.exposure, outputColorSpace: meta.outputColorSpace, textures, rows, errors: logs.slice(0, 10) };
writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 1) + "\n");
const md = [`# Colour check: ${dist}`, "", `${browserName}, tone mapping ${meta.toneMapping}${tone ? ` (--tone ${tone})` : ""}, exposure ${meta.exposure}, output ${meta.outputColorSpace}`, "",
  "| target | track | px | slot(s) | decoded albedo | L* C* h | shown | L* C* h | Lit chip | L* C* h | ΔE Lit | ΔL Lit | ΔC Lit | Frame chip | ΔE Frame |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
  ...rows.map((r) => r.pixels ? `| ${r.label} | ${r.track} | ${r.pixels} | ${r.slots.join(", ")} | ${r.albedo} | ${r.albedoLab.L} ${r.albedoLab.C} ${r.albedoLab.h} | ${r.app} | ${r.appLab.L} ${r.appLab.C} ${r.appLab.h} | ${r.lit} | ${r.litLab.L} ${r.litLab.C} ${r.litLab.h} | ${r.dE_lit} | ${r.dL_lit} | ${r.dC_lit} | ${r.frame} | ${r.dE_frame} |` : `| ${r.label} | (not seen from any track) |`),
  "", "Texture upload (base colour per slot):", "", "```", JSON.stringify(textures, null, 1), "```"];
writeFileSync(join(out, "report.md"), md.join("\n") + "\n");
console.log(md.slice(0, 6 + rows.length).join("\n"));
if (logs.length) console.log("page errors:", logs.slice(0, 5).join(" | "));
await browser.close();
srv.close();
