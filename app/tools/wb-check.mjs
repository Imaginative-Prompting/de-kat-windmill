// node tools/wb-check.mjs <dist> <out dir> [--repo <checkout with local/ and blender/out/>] [--test 1,1,0.85] [--tol 0.01]
// The white balance taken once by everything drawn (release 12; the review, 5 Dec: "The water mirror not getting W
// twice is a good catch; verify it with a still of the wet deck and the Zaan"). Every draw takes the eye's white balance
// once, before its tone mapping (white-balance.ts); the water's mirror image carries it, so the water divides it out of
// its reflection (library.ts LIB_WATER); the dome takes it in its screen values' linear light, and into the mirror as the
// mirror holds it (sky.ts). At the IMG_2065 camera (across the Zaan: water reflecting the dome and the mill), the eye held,
// the whole scene drawn at balance 1 and at --test (default blue x0.85), with the interface hidden. Pixels: the water
// (where the frame differs from one without the water), the dome (where drawing it white changes the frame, not water),
// the rest (the tone-mapped scene), and, from frames with only the water and the dome shown (so the water reflects the
// dome alone, the path the full scene mostly hides behind the shed's reflection: there the dome's old ~W^0.4 moved the
// water's median by only 0.0099), water-sky. Per pixel and channel, the linear ratio of the two frames against what taking the
// balance ONCE predicts: the dome (untoned) exactly the balance; a tone-mapped pixel through Neutral, whose linear
// stretch maps x to x - 0.04 (every channel's output y in 0.06..0.70: no toe, no shoulder), (W (y + 0.04) - 0.04) / y.
// Taken twice would be W^2 in it, the dome's old ~W^0.4 in the reflection shows too. The median of measured minus
// predicted per channel must be within --tol for every class. Then the stills: at the 2042-f93 camera (the wet deck) and
// 2065 (the Zaan), the whole scene at balance 1 and at the eye's own balance there, PNGs beside wb-check.json. Exit 1 if
// a class is off, 2 if one has under 500 pixels.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
if (!distArg || !outArg) { console.error("usage: node tools/wb-check.mjs <dist> <out dir> [--repo dir] [--test r,g,b] [--tol 0.01]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg), repo = resolve(opt("repo", resolve(import.meta.dirname, "../..")));
const testWB = opt("test", "1,1,0.85").split(",").map(Number), tol = Number(opt("tol", "0.01"));
const cams = {};
for (const s of ["local/bake/cameras_coverage.json", "blender/out/match_cameras.json"]) {
  const f = join(repo, s);
  if (!existsSync(f)) { console.error(`wb-check: no ${f} (run from main's checkout or give --repo)`); process.exit(2); }
  for (const [id, c] of Object.entries(JSON.parse(readFileSync(f, "utf8")))) if (["2042-f93", "2065"].includes(id)) cams[id] = { ...c, aspect: c.width ? c.width / c.height : 4 / 3 };
}
if (!cams["2042-f93"] || !cams["2065"]) { console.error("wb-check: missing the 2042-f93 or 2065 camera"); process.exit(2); }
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
let result;
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.error(`page: ${e.message}`));
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  await page.waitForFunction(() => window.__windmill?.loading?.allReady?.() === true, null, { timeout: 300000 }).catch(() => {});
  if (!(await page.evaluate(() => !!window.__windmill.whiteBalance))) { console.error("wb-check: the build has no W.whiteBalance (not a white-balanced build)"); process.exit(2); }
  // The interface is drawn over the canvas in the page's own layer (the HUD's title, buttons, slider): a screenshot would
  // count it as scene (2052-t25's "sky" was the HUD's orange title, 5 Dec). Everything but the canvas and its ancestors
  // is hidden, by a rule, so anything the app shows later is hidden too.
  await page.addStyleTag({ content: "body *:not(canvas):not(:has(canvas)) { visibility: hidden !important; }" });
  const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  const hold = (c) => page.evaluate((c) => {
    const W = window.__windmill;
    W.tour.idleSeconds = 1e9; W.tour.idle = 0;
    if (W.highlighter) { W.highlighter.pulse = () => {}; W.highlighter.set = () => {}; W.highlighter.clear(); }
    W.freeze(true);
    if (W.wind?.time) W.wind.time.value = 0;
    W.pose({ sailDeg: c.sail_roll_deg ?? 0, capYawDeg: c.cap_yaw_deg ?? 0 });
    W.holdCamera({ pos: c.pos, ypr: c.ypr, f_mm: c.f_mm, aspect: c.aspect });
  }, c);
  // The eye adapts where the camera is, then is held; its balance there is kept for the stills.
  const settleAndHold = async () => { await page.evaluate(() => { window.__windmill.eye().held = false; }); await frames(150); return page.evaluate(() => { const W = window.__windmill; W.eye().held = true; return W.whiteBalance.value.toArray(); }); };
  const setWB = (v) => page.evaluate((v) => window.__windmill.whiteBalance.value.set(...v), v);
  // "all", "nowater" (everything but the Zaan's water), "dome" (the dome alone), "waterdome" (the water and the dome).
  const show = (mode) => page.evaluate((mode) => {
    const W = window.__windmill;
    if (!window.__wbVis) { window.__wbVis = new Map(); W.view.scene.traverse((o) => { if (o.isMesh || o.isPoints || o.isLine || o.isSprite) window.__wbVis.set(o, o.visible); }); }
    let n = 0;
    for (const [o, was] of window.__wbVis) {
      const water = [o.material].flat().some((m) => /env-zaan-water/.test(m?.name ?? ""));
      const sky = o.name === "sky";
      o.visible = mode === "all" ? was : mode === "nowater" ? was && !water : mode === "dome" ? was && sky : was && (sky || water);
      if (was && water) n++;
    }
    if (mode === "all") window.__wbVis = null;
    return n;
  }, mode);
  const shot = async () => (await page.screenshot()).toString("base64");

  // 1. The Zaan: every class of pixel takes the balance once.
  await hold(cams["2065"]);
  const eye2065 = await settleAndHold();
  await setWB([1, 1, 1]);
  const waterMeshes = await show("nowater"); await frames(3);
  const noWater = await shot();
  await show("all"); await frames(3);
  const a1 = await shot();
  await page.evaluate(() => { window.__windmill.skyMask.value = 1; }); await frames(3);
  const masked = await shot();
  await page.evaluate(() => { window.__windmill.skyMask.value = 0; });
  await setWB(testWB); await frames(3);
  const aT = await shot();
  await setWB([1, 1, 1]);
  await show("dome"); await frames(3);
  const domeOnly = await shot();
  await show("waterdome"); await frames(3);
  const wd1 = await shot();
  await setWB(testWB); await frames(3);
  const wdT = await shot();
  await setWB([1, 1, 1]);
  await show("all"); await frames(3);
  const classes = await page.evaluate(async ([nw, a, m, b, W, d, wa, wb]) => {
    const img = async (b64) => { const bm = await createImageBitmap(await (await fetch(`data:image/png;base64,${b64}`)).blob()); const c = new OffscreenCanvas(bm.width, bm.height); const g = c.getContext("2d"); g.drawImage(bm, 0, 0); return g.getImageData(0, 0, bm.width, bm.height).data; };
    const NW = await img(nw), A = await img(a), MK = await img(m), B = await img(b), D = await img(d), WA = await img(wa), WB = await img(wb);
    const lin = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
    const differs = (P, Q, k) => Math.abs(P[k] - Q[k]) + Math.abs(P[k + 1] - Q[k + 1]) + Math.abs(P[k + 2] - Q[k + 2]) > 3;
    const out = {};
    for (const name of ["water", "dome", "rest", "water-sky"]) out[name] = { px: 0, once: [[], [], []], twice: [[], [], []], measured: [[], [], []] };
    for (let k = 0; k < A.length; k += 4) {
      // A pixel is judged in the full scene, and (if it is water there) again with only the water and the dome shown.
      for (const [P, Q, cls0] of [[A, B, null], [WA, WB, "water-sky"]]) {
      if (cls0 && !differs(WA, D, k)) continue;
      const water = !cls0 && differs(A, NW, k), dome = !cls0 && !water && differs(MK, A, k), cls = out[cls0 ?? (water ? "water" : dome ? "dome" : "rest")];
      const y = [lin(P[k]), lin(P[k + 1]), lin(P[k + 2])];
      if (dome) {
        if (![0, 1, 2].every((c) => P[k + c] >= 20 && P[k + c] <= 250)) continue;
      } else if (!y.every((v) => v >= 0.06 && v <= 0.7)) continue; // Neutral's linear stretch only
      cls.px++;
      for (let c = 0; c < 3; c++) {
        const r = lin(Q[k + c]) / y[c];
        const once = dome ? W[c] : (W[c] * (y[c] + 0.04) - 0.04) / y[c];
        const twice = dome ? W[c] * W[c] : (W[c] * W[c] * (y[c] + 0.04) - 0.04) / y[c];
        cls.measured[c].push(r); cls.once[c].push(r - once); cls.twice[c].push(r - twice);
      }
      }
    }
    const med = (xs) => { if (!xs.length) return null; const s = Float64Array.from(xs).sort(); return +s[s.length >> 1].toFixed(4); };
    for (const v of Object.values(out)) for (const key of ["measured", "once", "twice"]) v[key] = v[key].map(med);
    return out;
  }, [noWater, a1, masked, aT, testWB, domeOnly, wd1, wdT]);
  writeFileSync(join(out, "zaan-wb1.png"), Buffer.from(a1, "base64"));
  writeFileSync(join(out, "zaan-wbtest.png"), Buffer.from(aT, "base64"));
  writeFileSync(join(out, "zaan-water-sky-wb1.png"), Buffer.from(wd1, "base64"));

  // 2. The stills: the whole scene at balance 1 and at the eye's own, at the wet deck (2042-f93) and the Zaan (2065).
  const stills = {};
  for (const id of ["2042-f93", "2065"]) {
    await hold(cams[id]);
    const own = await settleAndHold();
    await setWB([1, 1, 1]); await frames(3);
    writeFileSync(join(out, `${id}-wb1.png`), await page.screenshot());
    await setWB(own); await frames(3);
    writeFileSync(join(out, `${id}-wb-eye.png`), await page.screenshot());
    stills[id] = { eyeBalance: own.map((x) => +x.toFixed(4)) };
  }
  await page.evaluate(() => { window.__windmill.eye().held = false; });
  result = { testWB, tol, waterMeshes, eye2065: eye2065.map((x) => +x.toFixed(4)), classes, stills };
} finally {
  await browser.close();
  server.close();
}
const few = Object.entries(result.classes).filter(([, v]) => v.px < 500).map(([k]) => k);
const off = Object.entries(result.classes).filter(([, v]) => v.once.some((x) => x == null || Math.abs(x) > tol)).map(([k]) => k);
const pass = result.waterMeshes > 0 && !few.length && !off.length;
writeFileSync(join(out, "wb-check.json"), JSON.stringify({ dist, ...result, few, off, pass }, null, 1) + "\n");
console.log(`the Zaan (2065), the whole scene at balance ${testWB.join(", ")} over 1 (${result.waterMeshes} water meshes); per channel, the median linear ratio and its difference from taking the balance once (and twice):`);
for (const [k, v] of Object.entries(result.classes)) console.log(`  ${k}: ${v.px} px, ratio [${v.measured.join(", ")}], minus once [${v.once.join(", ")}], minus twice [${v.twice.join(", ")}]`);
for (const [id, s] of Object.entries(result.stills)) console.log(`still ${id}: ${id}-wb1.png (balance 1) and ${id}-wb-eye.png (the eye's balance there, [${s.eyeBalance.join(", ")}])`);
console.log(`ALL: every class within ${tol} of taking the balance once: ${pass ? "PASS" : `FAIL${off.length ? ` (off: ${off.join(", ")})` : ""}${few.length ? ` (under 500 px: ${few.join(", ")})` : ""}`}`);
if (few.length && !off.length) process.exit(2);
process.exit(pass ? 0 : 1);
