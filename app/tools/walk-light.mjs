// node tools/walk-light.mjs <dist> <out.json> [--tracks a,b] [--steps 120] [--points 5] [--limit 0.10] [--frame 0.02] [--cell 0.5] [--min 40] [--dump dir] [--keep-edges] [--res WxH] [--lightmap-lod0]
// The walk test (release 12, design note 4 Dec). Along every track (its
// designed poses, --steps per track) and at --points points of it turning the head (16 headings x 3 pitches), each frame's
// light is compared with the frame before AT THE SAME SURFACE POINTS: every library surface drawn in both is found again by
// its world position (library.ts debug 6, reprojected into the earlier frame, its 4 neighbours on the same surface: within
// 3 pixels' footprint and facing the same way, debug 7's normal within ~25 degrees) and its
// arriving diffuse light compared (debug 5: linear, the eye held still, so the exposure's easing is left out; it is the
// light before the eye's white balance, white-balance.ts, exactly as before that balance existed, 5 Dec, so its numbers
// stay comparable with release 12's earlier runs: debug outputs replace the colour after the balance is applied). A held
// surface's light must not change: the held points are grouped by surface patch (--cell m world cells, --min points or
// more), and a pair FAILS when any patch's light moved by more than --limit: the median over its points of the SIGNED
// change (log now/before). Single points move several % either way with the lightmap's mip level and texel alignment as
// the camera moves (5 Dec, runners-open: speckle on the runner faces and the shaft, the same in release 11); a swap or an
// exposure step moves every point of a surface the same way (release 11's swaps: 84-97%). Measured and rejected: the
// median of |change| (speckle is all positive: 9% patches on the whole-mill) and the patch's total light (a sun spot's
// few bright points dominate, and blur moves light across a cell's edge: 49%).
// The line, 10% (5 Dec, from the data, the review's call): 4 tracks x 85 pairs on each build (runners-open,
// stage-ring, red-room, drive-loop; --steps 40 --points 1). The whole-mill bake's worst patch anywhere shifted 5.7%, and
// never more than 2 patches of a pair passed 2% (the speckle floor). Release 11's area swaps shifted 84% (144 of 145
// patches), 97% (156/160) and 53% (58/67). 10% sits at 1.75x the floor and 5x under the smallest swap. The brief's 2%
// holds for a surface's light as a whole: every pair's frame median on the whole-mill bake is at most 0.58%
// (release 11's: up to 53%). So a pair also FAILS when its frame's shift is over --frame (2%): the median over all its
// points of the SIGNED change (as a patch's), not of |change|, which is the speckle floor again (cap-orbit: 3.6% with
// every patch under 7.5%). Measured (all 12 tracks, 1,725 pairs): the whole-mill's worst frame shift 0.16%; release 11's
// swaps 4.7% to 99.6%. Both lines accepted by the review, 5 Dec.
// Edges (5 Dec): a point counts only if its 4 neighbours in its own frame lie on the same surface (3 pixels' footprint,
// normal within ~25 degrees), so silhouettes, bars and thin edges, where reprojection lands across surfaces, drop out
// (--keep-edges keeps them). Measured before adopting it (the review's condition): on 5 whole-mill tracks it
// cleared red-room's 13.1%/14.7% patches (the bed rim, window bars) and kapperij's 11.0% (the beam lines) and still
// caught the z-fight on obj:guardrail-stage-door's duplicate faces (18.5%, 315 points: a model defect) and all 6 of
// release 11's swap pairs (shift 4.7%-99.6%).
// One surface (5 Dec): two texels are the same surface when their normals' dot is at least --same (default 0.99, ~8
// degrees; it was 0.9). At 0.9 a flat-shaded drum's neighbouring facets (20 degrees apart) counted as one surface, so a
// facet seen edge-on was paired 60% with the next facet's light (1.24 vs 1.67): a false 13.6% on kapperij's walk
// (obj:kapperij-drum-1, 63 points, --probe-cell's dump). Measured at 0.99 on the same builds: that fail gone (the track's
// worst patch 3.5%), the guardrail z-fight still caught (18.5%, 320 points), release 11's 6 swap pairs still caught,
// ~1% fewer points held. --res WxH (default 260x562), --lightmap-lod0 and --probe-cell i,j,k are for diagnosis.
// --dump dir writes each failing pair's map (up to 6 a track): the light, and every held point by its change (blue under
// the limit, orange over; failing patches boxed). Quiet WebKit at phone size (DPR 1: the light doesn't depend on it). Exit 1
// on any failing pair.
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/walk-light.mjs <dist> <out.json> [--tracks a,b] [--steps 120] [--points 5] [--limit 0.10] [--frame 0.02] [--cell 0.5] [--min 40] [--dump dir]"); process.exit(2); }
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
const steps = Number(opt("steps", "120")), points = Number(opt("points", "5")), limit = Number(opt("limit", "0.10")), frameLimit = Number(opt("frame", "0.02")), cell = Number(opt("cell", "0.5")), minPts = Number(opt("min", "40"));
const dist = resolve(distArg), dump = opt("dump", "") ? resolve(opt("dump", "")) : null;
if (dump) mkdirSync(dump, { recursive: true });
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
const out = { dist, steps, points, limit, frameLimit, cell, minPts, tracks: {} };
let failing = 0, pairs = 0;
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.error(`page: ${e.message}`));
  if (opt("res", "")) await page.addInitScript((r) => { window.__walkRes = r; }, opt("res", "").split("x").map(Number));
  // --probe-cell i,j,k (diagnosis): every held point of that cell (the cell's integer key), with what it was paired with.
  if (opt("probe-cell", "")) await page.addInitScript((k) => { window.__probeCell = k; }, opt("probe-cell", ""));
  // --same d: two texels are one surface when their normals' dot is at least d (default 0.99, ~8 degrees).
  if (opt("same", "")) await page.addInitScript((d) => { window.__same = d; }, Number(opt("same", "")));
  if (!rest.includes("--keep-edges")) await page.addInitScript(() => { window.__interior = true; });
  if (rest.includes("--lightmap-lod0")) await page.addInitScript(() => { window.__lod0 = true; });
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  await page.waitForFunction(() => window.__windmill?.loading?.allReady?.() === true, null, { timeout: 300000 }).catch(() => {});
  await page.waitForFunction(() => window.__windmill?.baked?.()?.prepared === true, null, { timeout: 300000 }).catch(() => {});
  // The probe: float targets, the eye held, the machine still, only library surfaces drawn (no sky, dust, shafts, glass).
  await page.evaluate(() => {
    const W = window.__windmill;
    W.freeze(true);
    const eye = W.eye?.();
    if (eye) eye.held = true;
    W.outdoor.value = 1;
    // --lightmap-lod0 (a diagnosis, never the gate): the lightmaps sampled at their top level only (no mips), to tell the
    // lightmap's filtering apart from anything else that moves the light.
    if (window.__lod0) for (const a of W.baked()?.areas ?? []) for (const m of a.lit) if (m.lightMap) { m.lightMap.minFilter = 1006; m.lightMap.needsUpdate = true; }
    const [w, h] = window.__walkRes ?? [260, 562];
    const glass = new Set(W.mill.glass);
    const library = (m) => !!m && typeof m === "object" && "u" in m && m.u?.tBase !== undefined;
    window.__walk = { w, h, glass, library, prev: null, interior: !!window.__interior, same: window.__same ?? 0.99, probeCell: window.__probeCell ?? null };
  });
  // Float targets from the app (W.floatTarget): the bundle doesn't expose three.
  const hasRT = await page.evaluate(() => {
    const W = window.__windmill, S = window.__walk;
    if (!W.floatTarget) return false;
    S.rtL = W.floatTarget(S.w, S.h);
    S.rtP = W.floatTarget(S.w, S.h);
    S.rtN = W.floatTarget(S.w, S.h);
    return true;
  });
  if (!hasRT) throw new Error("the build has no W.floatTarget");
  const ids = opt("tracks", "") ? opt("tracks", "").split(",") : await page.evaluate(() => window.__windmill.tracks.map((t) => t.id));
  for (const id of ids) {
    // The track's poses: the walk (u along it), then at each point the head turning (16 headings, 3 pitches).
    const views = [];
    for (let k = 0; k <= steps; k++) views.push({ kind: "walk", u: k / steps, h: 0, p: 0, cont: k > 0 });
    for (let q = 0; q < points; q++) for (const p of [0, -30, 20]) for (let s = 0; s < 16; s++) views.push({ kind: "look", u: points > 1 ? q / (points - 1) : 0.5, h: s * 22.5, p, cont: s > 0 });
    const rows = [];
    let dumped = 0;
    for (const v of views) {
      const row = await page.evaluate(async ([id, v, limit, cell, minPts, wantDump]) => {
        const W = window.__windmill, S = window.__walk, r = W.view.renderer;
        const V = W.view.camera.position.constructor, Q = W.view.camera.quaternion.constructor;
        const pose = W.tour.designedPose(id, v.u), up = new V(0, 1, 0);
        const dir = new V(0, 0, -1).applyQuaternion(pose.quaternion).applyQuaternion(new Q().setFromAxisAngle(up, (v.h * Math.PI) / 180));
        const right = new V().crossVectors(dir, up).normalize();
        dir.applyQuaternion(new Q().setFromAxisAngle(right, (v.p * Math.PI) / 180)).normalize();
        const B = (g) => [g.x, -g.z, g.y]; // glTF (Y up) -> Blender (Z up), holdCamera's frame
        const d = B(dir), aspect = innerWidth / innerHeight, fov = W.tour.effectiveFov(pose.fov);
        W.holdCamera({ pos: B(pose.position), ypr: [(Math.atan2(d[0], d[1]) * 180) / Math.PI, (Math.asin(d[2]) * 180) / Math.PI, 0], f_mm: 36 / aspect / 2 / Math.tan((fov * Math.PI) / 360), aspect });
        // The app's own frames: its light picks every 10 (baked.update, the eye), a lit area's copies load.
        await new Promise((ok) => { let n = 0; const f = () => (++n >= 12 ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); });
        const cam = W.view.camera;
        cam.updateMatrixWorld(true);
        // Draw debug 5 (light) and 6 (position) into the float targets, library surfaces only.
        const hidden = [];
        W.view.scene.traverse((o) => {
          if (!o.visible) return;
          const ms = [o.material].flat().filter(Boolean);
          if ((o.isMesh || o.isPoints || o.isLine || o.isSprite) && (ms.some((m) => !S.library(m) || m.transparent) || S.glass.has(o))) { hidden.push(o); o.visible = false; }
        });
        const bg = W.view.scene.background; W.view.scene.background = null;
        const read = (mode, rt) => {
          W.libraryDebug.value = mode;
          r.setRenderTarget(rt); r.setClearColor(0x000000, 0); r.clear(); r.render(W.view.scene, cam);
          const buf = new Float32Array(S.w * S.h * 4);
          r.readRenderTargetPixels(rt, 0, 0, S.w, S.h, buf);
          return buf;
        };
        const before = r.getRenderTarget(), clear = r.getClearAlpha();
        const L = read(5, S.rtL), P = read(6, S.rtP), N = read(7, S.rtN);
        W.libraryDebug.value = 0; r.setRenderTarget(before); r.setClearAlpha(clear);
        W.view.scene.background = bg;
        for (const o of hidden) o.visible = true;
        const now = { L, P, N, vp: cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse), pos: cam.position.clone(), fovT: Math.tan((cam.fov * Math.PI) / 360) };
        const prev = S.prev;
        S.prev = now;
        const ctx = { area: W.baked?.()?.status.active ?? null, room: W.eye?.()?.room?.id ?? null };
        if (!v.cont || !prev) return { ...ctx, held: 0 };
        // Each point of this frame found in the last one: bilinear between its 4 neighbours there, all on the same surface.
        const lum = (b, i) => 0.2126 * b[i] + 0.7152 * b[i + 1] + 0.0722 * b[i + 2];
        const probePts = [];
        const rel = [], logs = [], p4 = new V(), cells = new Map(), mark = wantDump ? new Float32Array(S.w * S.h).fill(-1) : null;
        for (let y = 0; y < S.h; y++) for (let x = 0; x < S.w; x++) {
          const i = 4 * (x + S.w * y);
          if (P[i + 3] < 1.5) continue;
          const lc = lum(L, i);
          if (!(lc > 1e-4)) continue;
          p4.set(P[i], P[i + 1], P[i + 2]);
          // Only points whose 4 neighbours in THIS frame lie on the same surface (within 3 pixels' footprint,
          // facing the same way): silhouettes, thin edges and bars drop out, a face's inside stays.
          if (S.interior) {
            const tolNow = Math.max(0.01, 3 * (p4.distanceTo(now.pos) * 2 * now.fovT) / S.h);
            let inner = x > 0 && y > 0 && x + 1 < S.w && y + 1 < S.h;
            for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
              if (!inner) break;
              const j = 4 * (x + dx + S.w * (y + dy));
              if (P[j + 3] < 1.5 || Math.hypot(P[j] - p4.x, P[j + 1] - p4.y, P[j + 2] - p4.z) > tolNow || N[j] * N[i] + N[j + 1] * N[i + 1] + N[j + 2] * N[i + 2] < S.same) inner = false;
            }
            if (!inner) continue;
          }
          const dist = p4.distanceTo(prev.pos), tol = Math.max(0.01, 3 * (dist * 2 * prev.fovT) / S.h);
          const c = p4.clone().applyMatrix4(prev.vp);
          if (Math.abs(c.x) > 1 || Math.abs(c.y) > 1 || c.z > 1 || c.z < -1) continue;
          const fx = ((c.x + 1) / 2) * S.w - 0.5, fy = ((c.y + 1) / 2) * S.h - 0.5;
          const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
          if (x0 < 0 || y0 < 0 || x0 + 1 >= S.w || y0 + 1 >= S.h) continue;
          let ok = true, lp = 0;
          const nb = [];
          for (const [dx, dy, wgt] of [[0, 0, (1 - tx) * (1 - ty)], [1, 0, tx * (1 - ty)], [0, 1, (1 - tx) * ty], [1, 1, tx * ty]]) {
            const j = 4 * (x0 + dx + S.w * (y0 + dy));
            if (prev.P[j + 3] < 1.5 || Math.hypot(prev.P[j] - p4.x, prev.P[j + 1] - p4.y, prev.P[j + 2] - p4.z) > tol) { ok = false; break; }
            if (prev.N[j] * N[i] + prev.N[j + 1] * N[i + 1] + prev.N[j + 2] * N[i + 2] < S.same) { ok = false; break; }
            lp += wgt * lum(prev.L, j);
            if (S.probeCell) nb.push({ p: [prev.P[j], prev.P[j + 1], prev.P[j + 2]].map((v) => +v.toFixed(4)), n: [prev.N[j], prev.N[j + 1], prev.N[j + 2]].map((v) => +v.toFixed(3)), l: +lum(prev.L, j).toFixed(5), w: +wgt.toFixed(3) });
          }
          if (!ok || !(lp > 1e-4)) continue;
          const chg = Math.abs(lc - lp) / Math.max(lc, lp);
          rel.push(chg); logs.push(Math.log(lc / lp));
          if (mark) mark[x + S.w * y] = chg;
          const key = `${Math.floor(p4.x / cell)},${Math.floor(p4.y / cell)},${Math.floor(p4.z / cell)}`;
          if (S.probeCell === key && probePts.length < 400) probePts.push({ px: [x, y], p: [p4.x, p4.y, p4.z].map((v) => +v.toFixed(4)), n: [N[i], N[i + 1], N[i + 2]].map((v) => +v.toFixed(3)), lc: +lc.toFixed(5), lp: +lp.toFixed(5), nb });
          let bucket = cells.get(key);
          if (!bucket) cells.set(key, (bucket = { chg: [], log: [] }));
          bucket.chg.push(chg); bucket.log.push(Math.log(lc / lp));
        }
        rel.sort((a, b) => a - b);
        logs.sort((a, b) => a - b);
        const shift = logs.length ? +(1 - Math.exp(-Math.abs(logs[logs.length >> 1]))).toFixed(4) : null;
        const q = (f) => (rel.length ? +rel[Math.min(rel.length - 1, Math.floor(f * rel.length))].toFixed(4) : null);
        // Each surface patch's shift (the judged change: its points' median signed change), and their median |change|
        // (for the record).
        let patches = 0, overPatches = 0, worst = 0, worstAt = null, worstMedian = 0;
        const badCells = new Set(), overPts = [];
        for (const [key, c] of cells) {
          if (c.chg.length < minPts) continue;
          c.log.sort((a, b) => a - b);
          const m = 1 - Math.exp(-Math.abs(c.log[c.log.length >> 1]));
          c.chg.sort((a, b) => a - b);
          worstMedian = Math.max(worstMedian, c.chg[c.chg.length >> 1]);
          patches++;
          if (m > limit) { overPatches++; badCells.add(key); overPts.push([+m.toFixed(4), c.chg.length]); }
          if (m > worst) { worst = m; worstAt = key.split(",").map((k) => +((+k + 0.5) * cell).toFixed(2)); }
        }
        // The map: left the light (Reinhard, grey), right each held point by its change, failing patches boxed in white.
        let png = null;
        if (mark && overPatches > 0) {
          const cv = document.createElement("canvas");
          cv.width = 2 * S.w; cv.height = S.h;
          const g = cv.getContext("2d"), im = g.createImageData(2 * S.w, S.h);
          let peak = 0;
          for (let i = 0; i < S.w * S.h; i++) peak = Math.max(peak, lum(L, 4 * i));
          const k = 4 / Math.max(peak, 1e-6);
          for (let y = 0; y < S.h; y++) for (let x = 0; x < S.w; x++) {
            const i = x + S.w * y, o = 4 * (x + 2 * S.w * (S.h - 1 - y)), l = lum(L, 4 * i) * k, t = Math.round(255 * Math.pow(l / (1 + l), 1 / 2.2));
            im.data.set([t, t, t, 255], o);
            const m = mark[i], o2 = o + 4 * S.w;
            let rgb = [0, 0, 0];
            if (m >= 0) {
              const key = `${Math.floor(P[4 * i] / cell)},${Math.floor(P[4 * i + 1] / cell)},${Math.floor(P[4 * i + 2] / cell)}`;
              rgb = m > limit ? [230, 159, 0] : [0, 114, 178];
              if (badCells.has(key)) rgb = m > limit ? [255, 200, 60] : [86, 180, 233];
            } else if (P[4 * i + 3] > 1.5) rgb = [40, 40, 40];
            im.data.set([...rgb, 255], o2);
          }
          g.putImageData(im, 0, 0);
          png = cv.toDataURL("image/png");
        }
        return { ...ctx, ...(probePts.length ? { probe: probePts } : {}), held: rel.length, shift, median: q(0.5), p95: q(0.95), over: rel.length ? +(rel.filter((x) => x > limit).length / rel.length).toFixed(4) : null,
          patches, overPatches, worstPatch: +worst.toFixed(4), worstAt, worstMedian: +worstMedian.toFixed(4), overPts, badCells: [...badCells].slice(0, 12), png };
      }, [id, v, limit, cell, minPts, !!dump && dumped < 6]);
      if (row.png) {
        writeFileSync(join(dump, `${id}-${v.kind}-u${v.u.toFixed(3)}-h${v.h}-p${v.p}.png`), Buffer.from(row.png.split(",")[1], "base64"));
        dumped++;
      }
      delete row.png;
      rows.push({ ...v, ...row });
    }
    const judged = rows.filter((r) => r.patches > 0);
    const bad = judged.filter((r) => r.overPatches > 0 || r.shift > frameLimit);
    failing += bad.length; pairs += judged.length;
    const worst = [...judged].sort((a, b) => b.worstPatch - a.worstPatch).slice(0, 5);
    out.tracks[id] = { pairs: judged.length, failing: bad.length, worst, rows };
    console.log(`${id}: ${bad.length}/${judged.length} pairs fail (a ${cell} m patch's light shifted over ${limit * 100}%, or the frame's shift over ${frameLimit * 100}%); worst frame shift ${Math.max(0, ...judged.map((r) => r.shift))} (median |change| ${Math.max(0, ...judged.map((r) => r.median))}); worst ${worst.map((r) => `${r.kind} u=${r.u.toFixed(3)} h${r.h} p${r.p} patch ${r.worstPatch} at ${JSON.stringify(r.worstAt)} (${r.overPatches}/${r.patches} over; frame median ${r.median}) [${r.area}|${r.room}]`).join("; ")}`);
  }
} finally {
  await browser.close();
  server.close();
}
out.failing = failing; out.pairs = pairs;
writeFileSync(resolve(outArg), JSON.stringify(out) + "\n");
console.log(`ALL: ${failing}/${pairs} pairs fail`);
process.exit(failing > 0 ? 1 : 0);
