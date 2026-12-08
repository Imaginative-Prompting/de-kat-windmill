// node tools/sky-check.mjs <dist> <out dir> [--target ../assets/env/sky-target.json] [--cameras id,id,…]
//                         [--paint ext-mill-paint/rail-white] [--min-sky 2000] [--min-paint 300] [--settle 150]
//                         [--repo <checkout with local/ and blender/out/>]
// The sky colour gate (release 12). the review, 5 Dec, from the material library's audit of the frames
// (sky-vs-white-paint-audit.jpg), both gates in --target's "gates":
//  (A) "lit WHITE PAINT B/R 1.00 ±0.03 in our render at the views (2051-f195 handrail, 2042-f93, the white stile at
//      2052-t25)": every one of those views;
//  (B) "the visible sky B/R ÷ white-paint B/R = 1.14 ±0.04, measured as in the CLEANLY EXPOSED source frames (2065,
//      2041-brake, 2051-cap, 2042-f93)": the median over those views (more than half of them judged).
// A phone white-balances each shot, so no frame's absolute sky colour is a target; the sky against the paint in the same
// frame is. For each view, the solved camera (by id, from local/bake/cameras_coverage.json, local/bake/cameras_r6.json and
// blender/out/match_cameras.json under --repo; an id in more than one of them STOPS the run: two solves of 2042-f93 and
// 2051-f195 once overwrote each other, 5 Dec) is held in quiet WebKit at phone size, posed as proof.mjs poses it, the eye
// left to settle (--settle frames), and three frames drawn: as drawn; every mesh hidden but the sky dome (sky.ts, the sky
// as drawn, in front of scene.background); and only the white paint's meshes (--paint, the library pick in the material
// name) with the dome. Sky pixels: the drawn frame equals the sky alone. Paint pixels: it equals the paint alone where
// that isn't the sky (occluded or blended paint drops out). LIT paint: the paint pixels at or above their median luma
// (the crops are lit faces; the rails' shaded undersides would pull the colour toward the bounce light). Per-channel
// medians of display sRGB, as on screen. A view under --min-sky sky or --min-paint lit-paint pixels is reported, not
// judged (a paint view needs only paint). Without --target it only measures (the views from --cameras). Writes
// <out>/sky-check.json and per view <id>.png (sky outlined white, lit paint orange, the rest of the paint blue).
// Exit 1 on a fail, 2 on a missing or duplicate camera or a gate with too few judged views.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
if (!distArg || !outArg || (!opt("cameras") && !opt("target"))) { console.error("usage: node tools/sky-check.mjs <dist> <out dir> [--target sky-target.json] [--cameras id,id,…]"); process.exit(2); }
// --repo: where the cameras live (local/ and blender/out/ are in main's checkout, not a lane's; as proof.mjs's placement run).
const dist = resolve(distArg), out = resolve(outArg), repo = resolve(opt("repo", resolve(import.meta.dirname, "../..")));
const gates = opt("target") ? JSON.parse(readFileSync(resolve(opt("target")), "utf8")).gates : null;
if (opt("target") && !(gates?.paint?.views?.length && gates?.sky_over_paint?.views?.length)) { console.error(`sky-check: ${opt("target")} has no gates.paint and gates.sky_over_paint, each { views, BR, tol }`); process.exit(2); }
const paint = opt("paint", "ext-mill-paint/rail-white"), minSky = Number(opt("min-sky", "2000")), minPaint = Number(opt("min-paint", "300"));
const settle = Number(opt("settle", "150"));
// The solved cameras: every source the proofs read, each id from exactly one.
const SOURCES = ["local/bake/cameras_coverage.json", "local/bake/cameras_r6.json", "blender/out/match_cameras.json"];
const found = new Map();
for (const s of SOURCES) {
  const f = join(repo, s);
  if (!existsSync(f)) continue;
  for (const [id, c] of Object.entries(JSON.parse(readFileSync(f, "utf8")))) {
    if (!c || !Array.isArray(c.pos) || !Array.isArray(c.ypr) || typeof c.f_mm !== "number") continue;
    (found.get(id) ?? found.set(id, []).get(id)).push({ source: s, ...c });
  }
}
const cams = [];
const ids = [...new Set([...(opt("cameras")?.split(",") ?? []), ...(gates ? [...gates.paint.views, ...gates.sky_over_paint.views] : [])])];
for (const id of ids) {
  const c = found.get(id) ?? [];
  if (c.length === 0) { console.error(`sky-check: no solved camera "${id}" in ${SOURCES.join(", ")}`); process.exit(2); }
  if (c.length > 1) { console.error(`sky-check: camera "${id}" is solved in more than one file (${c.map((x) => `${x.source}: f ${x.f_mm} mm`).join("; ")}): pick one before gating`); process.exit(2); }
  // The frame's aspect: the solve's size, else match_cameras.json's photos (IMG_2058, IMG_2065: 4032 x 3024, as proof.mjs).
  const aspect = c[0].width && c[0].height ? c[0].width / c[0].height : c[0].source.endsWith("match_cameras.json") ? 4 / 3 : null;
  if (!aspect) { console.error(`sky-check: camera "${id}" has no frame size (width, height)`); process.exit(2); }
  cams.push({ id, ...c[0], aspect });
}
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
const rows = [];
// The white balance that would make this view's lit white paint neutral (gate (A) is its B/R): every draw takes the
// balance in linear light just before Neutral, whose linear stretch maps x to x - 0.04, so the paint's light before the
// tone mapping is its screen value's linear light + 0.04 (valid while every channel's screen value is 0.06..0.70 linear,
// no toe or shoulder: else null). The balance now divided by that light's colour, at unit luminance; one balance for all
// (A) views is their median, for whoever fits the outdoors' calibration.
function balanceForWhite(wb, paint) {
  if (!wb || !paint?.length) return null;
  const lin = paint.map((v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
  if (!lin.every((v) => v >= 0.06 && v <= 0.7)) return null;
  const pre = lin.map((v) => v + 0.04), w = wb.map((x, i) => x * pre[0] / pre[i]);
  const y = 0.2126 * w[0] + 0.7152 * w[1] + 0.0722 * w[2];
  return w.map((x) => +(x / y).toFixed(4));
}
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.error(`page: ${e.message}`));
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  await page.waitForFunction(() => window.__windmill?.loading?.allReady?.() === true, null, { timeout: 300000 }).catch(() => {});
  // The sky as drawn is the dome (main.ts puts it in and clears scene.background); the light is the HDR's environment.
  await page.waitForFunction(() => !!window.__windmill.view.scene.environment?.isTexture, null, { timeout: 120000 }).catch(() => {});
  const ready = await page.evaluate(() => { const s = window.__windmill.view.scene; return { dome: !!s.getObjectByName("sky")?.visible, environment: !!s.environment?.isTexture }; });
  if (!ready.dome || !ready.environment) { console.error(`sky-check: the sky isn't up (dome ${ready.dome}, environment ${ready.environment})`); process.exit(2); }
  // The interface is drawn over the canvas in the page's own layer (the HUD's title, buttons, slider): a screenshot would
  // count it as scene (2052-t25's "sky" was the HUD's orange title, 5 Dec). Everything but the canvas and its ancestors
  // is hidden, by a rule, so anything the app shows later is hidden too.
  await page.addStyleTag({ content: "body *:not(canvas):not(:has(canvas)) { visibility: hidden !important; }" });
  const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  // Show: "all" (as drawn), "none" (the sky alone), "paint" (only meshes whose material name carries the paint's pick).
  const show = (mode, pick) => page.evaluate(([mode, pick]) => {
    const W = window.__windmill;
    if (!window.__skyVis) { window.__skyVis = new Map(); W.view.scene.traverse((o) => { if (o.isMesh || o.isPoints || o.isLine || o.isSprite) window.__skyVis.set(o, o.visible); }); }
    let n = 0;
    for (const [o, was] of window.__skyVis) {
      // The sky as drawn is the dome (sky.ts, "sky") in front of scene.background: it stays in every frame.
      if (o.name === "sky") { o.visible = was; continue; }
      const isPaint = [o.material].flat().some((m) => (m?.name ?? "").includes(pick));
      o.visible = mode === "all" ? was : mode === "paint" ? was && isPaint : false;
      if (o.visible) n++;
    }
    if (mode === "all") window.__skyVis = null;
    return n;
  }, [mode, pick]);
  for (const c of cams) {
    // Posed as proof.mjs poses a frame: attract mode and the part highlight off, the machine held with its cap and sails
    // as the solve has them, the camera at the frame's aspect (the page's portrait shows its middle).
    await page.evaluate((c) => {
      const W = window.__windmill;
      W.tour.idleSeconds = 1e9; W.tour.idle = 0;
      if (W.highlighter) { W.highlighter.pulse = () => {}; W.highlighter.set = () => {}; W.highlighter.clear(); }
      W.freeze(true);
      if (W.wind?.time) W.wind.time.value = 0;
      W.pose({ sailDeg: c.sail_roll_deg ?? 0, capYawDeg: c.cap_yaw_deg ?? 0 });
      W.holdCamera({ pos: c.pos, ypr: c.ypr, f_mm: c.f_mm, aspect: c.aspect });
    }, c);
    await frames(settle);
    // The eye's room and the sky's gain (1 outdoors: the dome exactly as its stops; a room's exposure brightens it).
    const eye = await page.evaluate(() => { const W = window.__windmill, e = W.eye?.(); return { room: e?.room?.id ?? null, skyGain: W.outdoor?.current ?? null, wb: W.whiteBalance?.value.toArray() ?? null }; });
    const drawn = await page.screenshot();
    await show("none", paint); await frames(3);
    const bare = await page.screenshot();
    const paintMeshes = await show("paint", paint); await frames(3);
    const only = await page.screenshot();
    await show("all", paint); await frames(3);
    const r = await page.evaluate(async ([a, b, p]) => {
      const img = async (b64) => { const bm = await createImageBitmap(await (await fetch(`data:image/png;base64,${b64}`)).blob()); const c = new OffscreenCanvas(bm.width, bm.height); const g = c.getContext("2d"); g.drawImage(bm, 0, 0); return { w: bm.width, h: bm.height, d: g.getImageData(0, 0, bm.width, bm.height).data, c, g }; };
      const A = await img(a), S = await img(b), P = await img(p);
      const same = (X, Y, k) => Math.abs(X.d[k] - Y.d[k]) <= 1 && Math.abs(X.d[k + 1] - Y.d[k + 1]) <= 1 && Math.abs(X.d[k + 2] - Y.d[k + 2]) <= 1;
      const sky = [[], [], []], pt = [[], [], []], ptIdx = [], mask = new Uint8Array(A.w * A.h);
      for (let i = 0; i < A.w * A.h; i++) {
        const k = 4 * i;
        if (same(A, S, k)) { mask[i] = 1; for (let c = 0; c < 3; c++) sky[c].push(A.d[k + c]); }
        else if (same(A, P, k) && !same(P, S, k)) { mask[i] = 3; ptIdx.push(i); for (let c = 0; c < 3; c++) pt[c].push(A.d[k + c]); }
      }
      const med = (arr) => { if (!arr.length) return null; const s = Float64Array.from(arr).sort(); return s[s.length >> 1]; };
      // Lit paint: at or above the paint's median luma.
      const lum = ptIdx.map((_, j) => 0.2126 * pt[0][j] + 0.7152 * pt[1][j] + 0.0722 * pt[2][j]), cut = med(lum);
      const lit = [[], [], []];
      ptIdx.forEach((i, j) => { if (lum[j] >= cut) { mask[i] = 2; for (let c = 0; c < 3; c++) lit[c].push(pt[c][j]); } });
      const o = A.g.getImageData(0, 0, A.w, A.h);
      for (let y = 1; y < A.h - 1; y++) for (let x = 1; x < A.w - 1; x++) {
        const i = x + A.w * y, m = mask[i];
        if (m && (mask[i - 1] !== m || mask[i + 1] !== m || mask[i - A.w] !== m || mask[i + A.w] !== m)) {
          const col = m === 1 ? [255, 255, 255] : m === 2 ? [230, 159, 0] : [0, 114, 178];
          o.data[4 * i] = col[0]; o.data[4 * i + 1] = col[1]; o.data[4 * i + 2] = col[2];
        }
      }
      A.g.putImageData(o, 0, 0);
      const png = await new Promise((ok) => { const fr = new FileReader(); A.c.convertToBlob({ type: "image/png" }).then((bl) => { fr.onload = () => ok(fr.result); fr.readAsDataURL(bl); }); });
      return { skyPx: sky[0].length, paintPx: pt[0].length, litPx: lit[0].length, sky: sky.map(med), paintAll: pt.map(med), paint: lit.map(med), png };
    }, [drawn.toString("base64"), bare.toString("base64"), only.toString("base64")]);
    writeFileSync(join(out, `${c.id}.png`), Buffer.from(r.png.split(",")[1], "base64"));
    delete r.png;
    const ratio = (c, i) => (c?.[0] ? c[i] / c[0] : null);
    const paintOk = r.litPx >= minPaint, skyOk = paintOk && r.skyPx >= minSky;
    const row = {
      id: c.id, source: c.source, f_mm: c.f_mm, eye, paintMeshes, ...r,
      skyBR: ratio(r.sky, 2), skyGR: ratio(r.sky, 1), paintBR: paintOk ? ratio(r.paint, 2) : null, paintGR: paintOk ? ratio(r.paint, 1) : null,
      rb: skyOk ? ratio(r.sky, 2) / ratio(r.paint, 2) : null, rg: skyOk ? ratio(r.sky, 1) / ratio(r.paint, 1) : null,
      wForA: paintOk ? balanceForWhite(eye?.wb, r.paint) : null,
    };
    rows.push(row);
    const f3 = (x) => (x == null ? "-" : x.toFixed(3));
    console.log(`${c.id} (${c.source}, f ${c.f_mm} mm, eye ${eye?.room ?? "-"}, sky gain ${eye?.skyGain ?? "-"}): sky ${r.skyPx} px [${r.sky.join(", ")}] B/R ${f3(row.skyBR)} G/R ${f3(row.skyGR)}; lit paint ${r.litPx} of ${r.paintPx} px (${paintMeshes} meshes) [${r.paint.join(", ")}] B/R ${f3(row.paintBR)} G/R ${f3(row.paintGR)} (all paint [${r.paintAll.join(", ")}]); sky/paint B/R ${f3(row.rb)} G/R ${f3(row.rg)}${skyOk ? "" : paintOk ? ` (sky/paint not judged: under ${minSky} sky px)` : ` (not judged: under ${minPaint} lit paint px)`}`);
  }
} finally {
  await browser.close();
  server.close();
}
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s.length ? (s.length % 2 ? s[s.length >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : null; };
const byId = new Map(rows.map((r) => [r.id, r]));
const fails = [], result = {};
if (gates) {
  // (A) every paint view's lit paint.
  const A = gates.paint;
  result.paint = A.views.map((id) => { const r = byId.get(id), v = r?.paintBR ?? null; const pass = v != null && Math.abs(v - A.BR) <= A.tol; if (!pass) fails.push(`(A) ${id}: lit paint B/R ${v == null ? "not judged" : v.toFixed(3)} (target ${A.BR} ±${A.tol})`); return { id, paintBR: v, pass }; });
  // What (A) asks of the balance: per view and the median (not a gate; the gate is the paint).
  const wAs = A.views.map((id) => byId.get(id)?.wForA).filter(Boolean);
  result.balanceForA = { perView: Object.fromEntries(A.views.map((id) => [id, byId.get(id)?.wForA ?? null])), median: wAs.length ? [0, 1, 2].map((i) => +median(wAs.map((w) => w[i])).toFixed(4)) : null, now: byId.get(A.views[0])?.eye?.wb?.map((x) => +x.toFixed(4)) ?? null };
  // (B) the median over the sky views of sky/paint.
  const B = gates.sky_over_paint, judgedB = B.views.map((id) => byId.get(id)).filter((r) => r?.rb != null);
  const m = judgedB.length > B.views.length / 2 ? median(judgedB.map((r) => r.rb)) : null;
  result.sky_over_paint = { views: B.views, judged: judgedB.map((r) => r.id), medianBR: m, medianGR: judgedB.length ? median(judgedB.map((r) => r.rg)) : null, pass: m != null && Math.abs(m - B.BR) <= B.tol };
  if (m == null) fails.push(`(B) only ${judgedB.length} of ${B.views.length} views judged (needs more than half)`);
  else if (!result.sky_over_paint.pass) fails.push(`(B) median sky/paint B/R ${m.toFixed(3)} over ${judgedB.map((r) => r.id).join(", ")} (target ${B.BR} ±${B.tol})`);
}
writeFileSync(join(out, "sky-check.json"), JSON.stringify({ dist, target: opt("target") ? resolve(opt("target")) : null, gates, cameras: cams.map((c) => ({ id: c.id, source: c.source })), paint, result, fails, rows }, null, 1) + "\n");
for (const f of fails) console.log(`FAIL ${f}`);
if (result.balanceForA) console.log(`(A) asks of the white balance (the outdoors' now [${result.balanceForA.now?.join(", ") ?? "-"}]): ${Object.entries(result.balanceForA.perView).map(([id, w]) => `${id} ${w ? `[${w.join(", ")}]` : "-"}`).join(", ")}; median [${result.balanceForA.median?.join(", ") ?? "-"}]`);
if (gates) console.log(`ALL: (A) lit white paint B/R ${result.paint.map((p) => `${p.id} ${p.paintBR == null ? "-" : p.paintBR.toFixed(3)}`).join(", ")} vs ${gates.paint.BR} ±${gates.paint.tol}: ${result.paint.every((p) => p.pass) ? "PASS" : "FAIL"}; (B) median sky/paint B/R ${result.sky_over_paint.medianBR?.toFixed(3) ?? "-"} (G/R ${result.sky_over_paint.medianGR?.toFixed(3) ?? "-"}) vs ${gates.sky_over_paint.BR} ±${gates.sky_over_paint.tol}: ${result.sky_over_paint.pass ? "PASS" : "FAIL"}`);
else console.log(`ALL: measured ${rows.length} views (no --target: nothing judged)`);
process.exit(fails.some((f) => / views judged/.test(f)) ? 2 : fails.length ? 1 : 0);
