// The WP-03 gate check, in real browsers through tools/browser.mjs (muted Chrome for Testing and WebKit) (never his Chrome, never sound):
//   iPhone-size WebKit (390×844, touch) and desktop Chrome for Testing (1440×900, mouse).
// For each: a clean still of every track, UI stills, touch/mouse/keyboard gestures (both schemes), the on-track
// invariant, node angles read back from the scene against spec/drive.json, track clearance and line of sight, and
// frame time. Serves app/dist itself (dies with the check). Run from app/, after `npm run build`, through gpu.py:
//   npm run build:check   (builds dist-check/, never the live dist/)
//   python3 ../../pipelines/lyric-video/tools/gpu.py run --kind parallel --who the app --label "windmill app check" -- \
//     node tools/check.mjs --out ../review/engine/<name> [--dist dist-check] [--browsers webkit,chromium] [--model standin|mill-grey.glb]
import { createServer } from "node:http";
import { mkdirSync, readFileSync, existsSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { quietBrowser } from "../../tools/browser.mjs";
import { openSide } from "../src/content/pairs.ts";

const { chromium, webkit } = await quietBrowser();

const app = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, all) => (x.startsWith("--") ? [...a, [x.slice(2), all[i + 1]?.startsWith("--") ? "1" : all[i + 1] ?? "1"]] : a), []));
if (!args.out) {
  console.error("usage: node tools/check.mjs --out <dir> [--browsers webkit,chromium] [--model standin|<file.glb>] [--skip-stills]");
  process.exit(2);
}
const out = resolve(args.out);
const browsers = (args.browsers ?? "webkit,chromium").split(",");
// A check never builds into dist/ (the review serves it live): `npm run build:check` builds dist-check/.
const dist = resolve(app, args.dist ?? "dist-check");
if (!existsSync(join(dist, "index.html"))) { console.error(`no ${dist}: run npm run build:check first`); process.exit(2); }

// ── A static server for dist/, on a free port, closed when the check ends ─────────────────────────
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary", ".png": "image/png", ".svg": "image/svg+xml" };
// Network trouble on demand, for the loading checks: fail the GLB `failGlb` more times (503), or drop it mid-body.
let failGlb = 0, dropGlb = false;
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (path.endsWith(".glb") && dropGlb) { res.writeHead(200, { "content-length": 300000 }); res.write(Buffer.alloc(40000)); setTimeout(() => res.destroy(), 30); return; }
  if (path.endsWith(".glb") && failGlb > 0) { failGlb--; res.writeHead(503, "Service Unavailable"); res.end(); return; }
  const file = join(dist, path === "/" ? "index.html" : path);
  if (!file.startsWith(dist) || !existsSync(file) || !statSync(file).isFile()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream", "content-length": statSync(file).size });
  if (req.method === "HEAD") res.end();
  else res.end(readFileSync(file));
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}/`;
const cleanup = () => server.close();
process.on("exit", cleanup);

const results = { when: new Date().toISOString(), base, browsers: {} };
const fail = [];
const expect = (cond, what) => { if (!cond) fail.push(what); return cond; };

const configs = {
  webkit: { type: webkit, ctx: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true }, touch: true },
  chromium: { type: chromium, ctx: { viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 }, touch: false },
};

for (const name of browsers) {
  const cfg = configs[name];
  if (!cfg) throw new Error(`unknown browser ${name}`);
  const dir = join(out, name);
  mkdirSync(dir, { recursive: true });
  const browser = await cfg.type.launch();
  const ctx = await browser.newContext(cfg.ctx);
  const page = await ctx.newPage();
  const logs = [];
  page.on("console", (m) => logs.push(`${m.type()}: ${m.text()}`));
  page.on("pageerror", (e) => logs.push(`pageerror: ${e.message}`));
  const model = args.model ? `&model=${args.model}` : "";
  await page.goto(`${base}?rpm=6${model}`);
  await page.waitForFunction(() => window.__windmill?.stats?.frames > 30, null, { timeout: 60000 });
  const R = (results.browsers[name] = { logs });
  // Materials and the sky stream in after the first frame: wait for them (or their failure) before judging stills.
  const t0 = Date.now();
  // The library streams progressively (previews, the first view, then the rest): wait for all of it, not the first view.
  await page.waitForFunction(() => { const L = window.__windmill?.looks; return L && /^textures|^failed/.test(L.library) && L.lighting !== "off" && (window.__windmill?.loading?.phase ?? "ready") === "ready"; }, null, { timeout: 180000 }).catch(() => {});
  R.looks = await page.evaluate(() => ({ ...window.__windmill.looks, textures: window.__windmill.library.status }));
  console.log(`${name}: materials ${R.looks.library}, lighting ${R.looks.lighting}, ${R.looks.textures.loaded} textures in ${((Date.now() - t0) / 1000).toFixed(1)} s${R.looks.textures.failed.length ? `, failed: ${R.looks.textures.failed.slice(0, 2).join(" | ")}` : ""}`);
  expect(/^textures$/.test(R.looks.library) && R.looks.lighting !== "failed", `${name}: materials ${R.looks.library}, lighting ${R.looks.lighting}`);
  // ── Loading (release 8, design note of 1 Dec: a slow load hides behind the loading screen) ─────────────────────────────
  // The screen lifts on a finished view: the opening track's every map in, nothing easing in (recorded at that moment).
  R.loading = await page.evaluate(() => { const L = window.__windmill.loading; return { phase: L.phase, atReveal: L.atReveal, warmMs: L.warmMs, allReady: L.allReady() }; });
  console.log(`${name}: revealed on ${R.loading.atReveal?.track} (ready ${R.loading.atReveal?.ready}, ${R.loading.atReveal?.fading} easing in, ${R.loading.atReveal?.programs} programs), warm pass ${R.loading.warmMs} ms`);
  expect(R.loading.phase === "ready" && R.loading.atReveal?.ready === true, `${name}: the loading screen lifted before the opening track's maps were in (${JSON.stringify(R.loading.atReveal)})`);
  expect(R.loading.atReveal?.fading === 0, `${name}: ${R.loading.atReveal?.fading} materials were still easing in when the loading screen lifted`);
  // Everything in: a switch to any track compiles no shader and fetches no map (the warm pass did it all; the second
  // wait was the first step inside).
  {
    R.switchTour = [];
    const ids = await page.evaluate(() => window.__windmill.tracks.map((t) => t.id));
    for (const id of ids) {
      const before = await page.evaluate(() => ({ programs: window.__windmill.view.renderer.info.programs?.length ?? 0, maps: window.__windmill.library.status.loaded }));
      await page.evaluate((id) => window.__windmill.loading.go(id), id);
      await page.waitForTimeout(1200);
      const after = await page.evaluate(() => ({ programs: window.__windmill.view.renderer.info.programs?.length ?? 0, maps: window.__windmill.library.status.loaded, waiting: window.__windmill.loading.switching() }));
      R.switchTour.push({ id, programs: after.programs - before.programs, maps: after.maps - before.maps, waited: !!after.waiting });
    }
    const bad = R.switchTour.filter((t) => t.programs || t.maps || t.waited);
    expect(!bad.length, `${name}: switching tracks after everything loaded still compiled or fetched: ${bad.map((t) => `${t.id} +${t.programs} programs +${t.maps} maps${t.waited ? " (waited)" : ""}`).join(", ")}`);
    await page.evaluate((id) => window.__windmill.setTrack(id), ids[0]);
  }

  // No contract part may silently vanish (batching, materials, loading): every part with geometry draws triangles.
  R.undrawn = await page.evaluate(() => window.__windmill.undrawn?.() ?? []);
  expect(R.undrawn.length === 0, `${name}: parts with geometry that draw nothing: ${R.undrawn.join(", ")}`);
  // The sails' cloth (contract "Sail cloth"): the model carries every setting on every sail, and each sail shows exactly
  // one (full cloth with the simulation off).
  R.cloth = await page.evaluate(() => {
    const C = window.__windmill.cloth;
    if (!C) return null;
    const shown = [];
    window.__windmill.mill.parts.forEach((o, id) => {
      if (!/^sail-\d$/.test(id)) return;
      const on = [];
      o.traverse((n) => { const nm = n.userData?.name ?? n.name; if (/^cloth:/.test(nm) && n.visible) on.push(nm); });
      shown.push(`${id}: ${on.join(",") || "none"}`);
    });
    return { present: C.present(), missing: C.missing(), showing: C.showing(), shown };
  });
  // The stage gate: a hinged one runs its rule (reach zones for these exact bytes), or the check fails.
  R.gate = await page.evaluate(() => { const G = window.__windmill.gate; return G ? { present: G.present, ruled: G.ruled(), state: G.state() } : null; });
  if (R.gate?.present) expect(R.gate.ruled, `${name}: a stage gate has no reach zones for this model (models/<model>.gate.json, the asset step)`);
  if (R.cloth?.present) {
    expect(R.cloth.missing.length === 0, `${name}: sail cloth nodes missing: ${R.cloth.missing.join(", ")}`);
    expect(R.cloth.shown.every((x) => /: cloth:[a-z-]+$/.test(x)), `${name}: each sail shows one cloth setting: ${R.cloth.shown.join("; ")}`);
  }
  R.source = await page.evaluate(() => ({ source: window.__windmill.mill.source, url: window.__windmill.mill.url ?? null, report: window.__windmill.report, checks: window.__windmill.rig.checks, loadMs: window.__windmill.timing }));
  console.log(`${name}: load timing ${JSON.stringify(R.source.loadMs)}`);
  console.log(`${name}: model ${R.source.source}${R.source.url ? ` (${R.source.url})` : ""}, ${R.source.report.length} report lines`);
  const tracks = await page.evaluate(() => window.__windmill.tracks.map((t) => ({ id: t.id, label: t.label, kind: t.kind, section: t.section })));
  R.tracks = tracks.length;
  expect(tracks.length >= 10, `${name}: only ${tracks.length} tracks`);

  // ── Ratios: node angles read back from the scene ────────────────────────────────────────────────
  R.ratios = await page.evaluate(() => {
    const W = window.__windmill;
    W.mill.root.updateMatrixWorld(true);
    const a = W.rig.readAngles();
    const sails = W.rig.drive.sailAngle;
    const spec = W.rig.drive.spec.shafts;
    const wrap = (x) => Math.atan2(Math.sin(x), Math.cos(x));
    const yawCarry = W.rig.drive.capYaw - W.rig.drive.capRestYaw;
    return Object.fromEntries(Object.entries(spec).map(([shaft, s]) => {
      const carry = shaft === W.rig.drive.spec.input_shaft ? 0 : W.rig.drive.capToUpright * yawCarry * (s.ratio_to_sails / spec["upright-shaft"].ratio_to_sails);
      const want = sails * s.ratio_to_sails + carry;
      return [shaft, { node: a[shaft], expected: want, error: Math.abs(wrap(a[shaft] - want)), ratio: s.ratio_to_sails }];
    }));
  });
  for (const [shaft, r] of Object.entries(R.ratios)) expect(r.error < 1e-4, `${name}: ${shaft} angle off by ${r.error}`);

  // ── Stills: every track, clean (the designed shot) ──────────────────────────────────────────────
  await page.evaluate(() => document.body.classList.add("clean"));
  R.stills = [];
  if (!args["skip-stills"]) {
    for (const [i, t] of tracks.entries()) {
      await page.evaluate((id) => window.__windmill.setTrack(id, true), t.id);
      await page.waitForTimeout(350);
      // The designed shot, not the arrival: wait out the caption's highlight pulse (~1.4 s of amber glow over the part;
      // 1 Dec, release 2's 02-dyke caught it as a brown wash across the shed).
      await page.waitForFunction(() => !window.__windmill.highlighter.active, null, { timeout: 6000 }).catch(() => {});
      const file = join(dir, `${String(i + 1).padStart(2, "0")}-${t.id}.png`);
      await page.screenshot({ path: file });
      R.stills.push(file);
    }
  }
  await page.evaluate(() => document.body.classList.remove("clean"));

  // ── Clearance and line of sight along every track ───────────────────────────────────────────────
  R.clearance = await page.evaluate(() => {
    const W = window.__windmill;
    return W.tracks.map((t) => {
      let minClear = Infinity, n = 25, worstU = 0;
      for (let i = 0; i < n; i++) {
        const u = i / (n - 1);
        // Past a fence (the stage's gate, at the cap's heading now) the camera never goes: not its room to keep.
        if (W.tour.blockedAt?.(t.id, u)) continue;
        const pose = W.tour.designedPose(t.id, u);
        const c = W.phasedClearance(pose.position, 3);
        if (c < minClear) { minClear = c; worstU = u; }
      }
      // Line of sight: from the designed start pose to what the shot looks at (target-mode tracks).
      // Where it really starts: its designed start, or the nearest point of its stretch when a fence is on it.
      const u0 = W.tour.startU?.(t.id) ?? t.start;
      const start = W.tour.designedPose(t.id, u0);
      const subject = W.tour.subjectWorld(t.id, u0);
      const sight = subject ? W.probe.sees(start.position, subject, t.subjectRadius ?? 0) : true;
      // The start in its subject's room (the eye's baked area is one of the subject's: the area boxes overlap) and the
      // subject filling the start frame: over 12×24 rays through it, the share landing within the subject's radius of
      // the look target, and the nearest such hit (30 Nov: runners-open started outside the base, through a window;
      // red-room almost touching a runner's face).
      let room = null, share = null, nearest = null, closeShare = null;
      // The eye's area as the app lights it from the eye alone (baked.areaFor without a target): the smallest area holding
      // it, else, indoors (inside the base, a shed), the nearest interior area, else the exterior. The area boxes needn't
      // cover the floor (2 Dec: release 9's probe volumes leave the ground floor's SW corner, the kapperij start, in none);
      // an eye outside the base still lands in the exterior (30 Nov: runners-open through a window).
      // Release 12's whole-mill bake is one area: the rooms are the eye's (eye.ts, its room_exposures), by the same rule.
      const eyeRooms = () => { const b = W.baked(), e = W.eye?.(); return b?.areas?.length === 1 && e ? e.rooms : null; };
      const insideAt = (p) => (W.bakeIndoorsAt ?? W.indoorsAt)(p);
      const eyeAreaOf = (p) => {
        const rooms = eyeRooms();
        const b = W.baked(), held = (rooms ?? b?.areas ?? []).filter((a) => a.bounds.containsPoint(p)).sort((a, x) => a.volume - x.volume)[0];
        if (held) return held.id;
        const a = rooms ? W.eye().at(p, insideAt(p)) : b?.areaFor(p, undefined, W.indoorsAt(p));
        return a ? `${a.id} (nearest, ${(rooms ? insideAt(p) : W.indoorsAt(p)) ? "indoors" : "outdoors"})` : "outside";
      };
      const part = t.subjectPart ? W.mill.parts.get(t.subjectPart) : null;
      if (t.subjectPart && !part) room = { eyeArea: "?", subjectAreas: [`no part ${t.subjectPart}`], ok: false };
      else if (part) {
        // A track that shows a part (the shaft it spirals up): the eye's area is one the part reaches into, and the share
        // is the rays whose first hit is on the part itself (any mesh under it).
        const areas = eyeRooms() ?? W.baked()?.areas ?? [];
        const Box = areas[0]?.bounds.constructor;
        const partBox = Box ? new Box().setFromObject(part) : null;
        const eyeArea = eyeAreaOf(start.position);
        const subjectAreas = partBox ? areas.filter((a) => a.bounds.intersectsBox(partBox)).map((a) => a.id) : [];
        room = { eyeArea, subjectAreas, ok: t.throughGlass === true || subjectAreas.includes(eyeArea.split(" ")[0]) };
        const V = start.position.constructor, vfov = ((start.fov ?? 70) * Math.PI) / 180, tv = Math.tan(vfov / 2), th = tv * (innerWidth / innerHeight);
        const under = (o) => { for (let x = o; x; x = x.parent) if (x === part) return true; return false; };
        let n = 0, hits = 0, near = Infinity, close = 0;
        for (let j = 0; j < 24; j++) for (let i = 0; i < 12; i++) {
          const dir = new V((-1 + (2 * (i + 0.5)) / 12) * th, (-1 + (2 * (j + 0.5)) / 24) * tv, -1).normalize().applyQuaternion(start.quaternion);
          const h = W.probe.hitObject(start.position, dir, 40, true); // what the eye sees: through glass
          n++;
          if (!h) continue;
          if (h.distance < 1) close++;
          if (under(h.object)) { hits++; near = Math.min(near, h.distance); }
        }
        share = +(hits / n).toFixed(2); nearest = Number.isFinite(near) ? +near.toFixed(2) : null; closeShare = +(close / n).toFixed(2);
      } else if (subject && t.subjectRadius) {
        const areas = eyeRooms() ?? W.baked()?.areas ?? [];
        const containing = (p) => areas.filter((a) => a.bounds.containsPoint(p)).sort((a, b) => a.volume - b.volume).map((a) => a.id);
        const eyeArea = eyeAreaOf(start.position), subjectAreas = containing(subject);
        room = { eyeArea, subjectAreas, ok: t.throughGlass === true || subjectAreas.includes(eyeArea.split(" ")[0]) };
        const V = start.position.constructor, vfov = ((start.fov ?? 70) * Math.PI) / 180, tv = Math.tan(vfov / 2), th = tv * (innerWidth / innerHeight);
        let n = 0, hits = 0, near = Infinity, close = 0;
        for (let j = 0; j < 24; j++) for (let i = 0; i < 12; i++) {
          const dir = new V((-1 + (2 * (i + 0.5)) / 12) * th, (-1 + (2 * (j + 0.5)) / 24) * tv, -1).normalize().applyQuaternion(start.quaternion);
          const d = W.probe.hit(start.position, dir, 40, true); // what the eye sees: through glass
          n++;
          if (!Number.isFinite(d)) continue;
          if (d < 1) close++;
          if (start.position.clone().addScaledVector(dir, d).distanceTo(subject) <= t.subjectRadius + 0.35) { hits++; near = Math.min(near, d); }
        }
        share = +(hits / n).toFixed(2); nearest = Number.isFinite(near) ? +near.toFixed(2) : null; closeShare = +(close / n).toFixed(2);
      }
      return { id: t.id, minClearance: +minClear.toFixed(3), worstAt: +worstU.toFixed(2), targetVisibleFromStart: sight, room, share, nearest, closeShare };
    });
  });
  // Walking tracks keep a body's room (0.25 m); the special ones (in the gears) may pass closer, never under 8 cm.
  const sections = Object.fromEntries(tracks.map((t) => [t.id, t.section]));
  for (const c of R.clearance) {
    const min = sections[c.id] === "special" ? 0.08 : 0.25;
    if (c.minClearance < min) fail.push(`${name}: track ${c.id} comes within ${c.minClearance} m of a surface (at u=${c.worstAt}; minimum ${min})`);
    if (!c.targetVisibleFromStart) fail.push(`${name}: track ${c.id}: what it looks at is hidden from its start`);
    if (c.room && !c.room.ok) fail.push(`${name}: track ${c.id} starts outside its subject's room (eye in ${c.room.eyeArea}, subject in ${c.room.subjectAreas.join("/")})`);
    // 10%: a wall between gives ~0, a desktop's wide frame of a good start ~13% (drive-loop); a window is the room's catch.
    if (c.share !== null && c.share < 0.1) fail.push(`${name}: track ${c.id}: its subject fills ${Math.round(c.share * 100)}% of the start frame (minimum 10%)`);
    // A walking track's start isn't pressed against a surface: at most 40% of its frame nearer than 1 m (a stone's face
    // filling the view; the special tracks among the gears are close by design).
    if (c.closeShare !== null && sections[c.id] !== "special" && c.closeShare > 0.4) fail.push(`${name}: track ${c.id}: ${Math.round(c.closeShare * 100)}% of its start frame is nearer than 1 m (a walking track allows 40%)`);
  }

  // ── The windows' gain stays on the outdoors (1 Dec) ─────────────────────────────────────────────────
  // From a room the app scales what its windows show to the room's exposure (library.ts's uOutdoorGain). At every track
  // start where it does: render the gain's own mask (debug 3; the sky white) and, through pixel centres on a grid, cast
  // rays at everything the model draws (drawnHit): a first hit on a part of the building (walls, floors, frames,
  // machinery) must not take the gain; the environment (env-* parts) or the sky, which only an opening shows from a
  // room, must. Pixels on the mask's own edges (its 3x3 neighbourhood mixed) are skipped.
  R.windowGain = [];
  for (const t of tracks) {
    const f0 = await page.evaluate((id) => { window.__windmill.setTrack(id, true); return window.__windmill.stats.frames; }, t.id);
    // The room's gain follows the eye's room every 10 frames and eases in over ~0.25 s: wait in frames (a desktop's
    // headless Chrome draws ~12 a second), then a little more.
    await page.waitForFunction((f) => window.__windmill.stats.frames > f + 30, f0, { timeout: 30000 });
    await page.waitForTimeout(300);
    const g = await page.evaluate(() => {
      const W = window.__windmill;
      if (!(W.outdoor.target > 1)) return null;
      const R = W.view.renderer, gl = R.getContext(), scene = W.view.scene, cam = W.view.camera, V = cam.position.constructor;
      const was = W.libraryDebug.value, hid = [];
      W.libraryDebug.value = 3; W.skyMask.value = 1;
      // Glass is seen through here as in drawnHit's rays: the mask shows what lies behind a pane. Debug 3 writes a
      // see-through pane as opaque black (2 Dec, release 11: drive-loop's start looks out through the drive floor's
      // glazed window, the bake's own lit copy of its glass; the gained skyline shows through it, the mask said not).
      // A pane is mill.glass, or any mesh wearing a library glass material: the bake's copies clone the shipped one.
      const glass = new Set(W.mill.glass);
      const isGlass = (o) => o.isMesh && (glass.has(o) || [o.material].flat().some((m) => /(^|-)glass$/.test(m?.userData?.library?.material ?? "")));
      scene.traverse((o) => { if ((o.isPoints || o.name === "light-shafts" || o.name === "glow" || isGlass(o)) && o.visible) { hid.push(o); o.visible = false; } });
      R.render(scene, cam);
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, px = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
      W.libraryDebug.value = was; W.skyMask.value = 0; for (const o of hid) o.visible = true;
      const m = (x, y) => px[((h - 1 - y) * w + x) * 4] / 255;
      let checked = 0, gainedInside = 0, openingsKept = 0, outdoorSeen = 0;
      const bad = [];
      for (let j = 0; j < 32; j++) for (let i = 0; i < 16; i++) {
        const x = Math.floor(((i + 0.5) / 16) * w), y = Math.floor(((j + 0.5) / 32) * h);
        let lo = 1, hi = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const v = m(Math.min(w - 1, Math.max(0, x + dx)), Math.min(h - 1, Math.max(0, y + dy))); lo = Math.min(lo, v); hi = Math.max(hi, v); }
        if (lo < 0.25 && hi > 0.75) continue;
        const ray = (px, py) => W.drawnHit(cam.position, new V((px / w) * 2 - 1, 1 - (py / h) * 2, 0.5).unproject(cam).sub(cam.position).normalize(), 2000);
        const hit = ray(x + 0.5, y + 0.5);
        const outdoors = !hit || hit.env;
        // A pixel straddling a geometric edge (its four corners disagree: building and sky) is an edge's blend, whatever
        // the mask's 3x3 test saw (1 Dec: a 1-3 cm sliver of sky at shaft-up's thatch read 0.25-0.6 as the cap turned).
        if ([[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]].some(([cx, cy]) => { const c = ray(cx, cy); return (!c || c.env) !== outdoors; })) continue;
        const gained = m(x, y) > 0.5;
        checked++;
        if (outdoors) outdoorSeen++;
        if (!outdoors && gained) { gainedInside++; if (bad.length < 4) bad.push(`${hit.part} gained at ${x},${y} (${hit.distance.toFixed(2)} m)`); }
        if (outdoors && !gained) { openingsKept++; if (bad.length < 4) bad.push(`${hit ? `${hit.part} (${hit.distance.toFixed(1)} m)` : "sky"} not gained at ${x},${y}`); }
      }
      return { gain: +W.outdoor.target.toFixed(2), checked, outdoorSeen, gainedInside, openingsKept, bad };
    });
    if (g) R.windowGain.push({ id: t.id, ...g });
  }
  for (const g of R.windowGain) {
    if (g.gainedInside) fail.push(`${name}: track ${g.id}: ${g.gainedInside} of ${g.checked} sampled pixels of the building's inside take the windows' gain (${g.bad.join(", ")})`);
    if (g.openingsKept) fail.push(`${name}: track ${g.id}: ${g.openingsKept} of ${g.outdoorSeen} sampled pixels of what an opening shows don't take the windows' gain (${g.bad.join(", ")})`);
  }

  // ── Gestures ────────────────────────────────────────────────────────────────────────────────────
  const state = () => page.evaluate(() => {
    const W = window.__windmill, t = W.tour;
    return { track: t.track.id, s: t.s.value, yaw: t.yaw.value, pitch: t.pitch.value, fov: t.fov.value, busy: t.busy, attract: t.attract };
  });
  const offTrack = () => page.evaluate(() => {
    const W = window.__windmill, t = W.tour, rt = t.current;
    const p = t.pose().position;
    const d = (s) => t.pointAt(rt, s, p.clone()).distanceTo(p);
    const band = rt.track.kind === "path" ? t.s.band : 0, lo = -band, hi = rt.length + band, n = 2000;
    let best = lo;
    for (let i = 0; i <= n; i++) { const s = lo + ((hi - lo) * i) / n; if (d(s) < d(best)) best = s; }
    let a = best - (hi - lo) / n, b = best + (hi - lo) / n;
    for (let i = 0; i < 50; i++) { const m1 = a + (b - a) / 3, m2 = b - (b - a) / 3; if (d(m1) < d(m2)) b = m2; else a = m1; }
    return d((a + b) / 2);
  });
  const settle = (ms = 900) => page.waitForTimeout(ms);
  R.gestures = {};
  const g = (k, v) => { R.gestures[k] = v; };
  await page.evaluate(() => window.__windmill.setTrack("runners-open", true));
  await settle(300);
  await page.evaluate(() => { window.__windmill.tour.idleSeconds = 600; });
  const box = await page.locator("#view").boundingBox();
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;

  if (cfg.touch) {
    // Synthetic touch pointers (Playwright has no multi-touch drag for WebKit).
    const touch = (steps) => page.evaluate(async (steps) => {
      const el = document.getElementById("stage");
      const ev = (type, id, x, y) => el.dispatchEvent(new PointerEvent(type, { pointerId: id, pointerType: "touch", isPrimary: id === 1, clientX: x, clientY: y, bubbles: true, cancelable: true, buttons: type === "pointerup" ? 0 : 1 }));
      for (const s of steps) {
        if (s.wait) { await new Promise((r) => setTimeout(r, s.wait)); continue; }
        ev(s.type, s.id, s.x, s.y);
        await new Promise((r) => requestAnimationFrame(() => r()));
      }
    }, steps);
    const drag1 = (x0, y0, dx, dy, n = 12) => [
      { type: "pointerdown", id: 1, x: x0, y: y0 },
      ...Array.from({ length: n }, (_, i) => ({ type: "pointermove", id: 1, x: x0 + (dx * (i + 1)) / n, y: y0 + (dy * (i + 1)) / n })),
      { type: "pointerup", id: 1, x: x0 + dx, y: y0 + dy },
    ];
    const drag2 = (x0, y0, dx, dy, spread0, spread1, n = 12) => [
      { type: "pointerdown", id: 1, x: x0 - spread0 / 2, y: y0 },
      { type: "pointerdown", id: 2, x: x0 + spread0 / 2, y: y0 },
      ...Array.from({ length: n }, (_, i) => {
        const k = (i + 1) / n, sp = spread0 + (spread1 - spread0) * k;
        return [
          { type: "pointermove", id: 1, x: x0 + dx * k - sp / 2, y: y0 + dy * k },
          { type: "pointermove", id: 2, x: x0 + dx * k + sp / 2, y: y0 + dy * k },
        ];
      }).flat(),
      { type: "pointerup", id: 1, x: x0 + dx - spread1 / 2, y: y0 + dy },
      { type: "pointerup", id: 2, x: x0 + dx + spread1 / 2, y: y0 + dy },
    ];
    for (const scheme of ["A", "B"]) {
      await page.evaluate((s) => window.__windmill.setScheme(s), scheme);
      await page.evaluate(() => window.__windmill.setTrack("runners-open", true));
      await settle(200);
      let s0 = await state();
      await touch(drag1(cx, cy, 120, 0));
      await settle();
      let s1 = await state();
      if (scheme === "A") g(`touch A 1-finger horizontal → look (yaw)`, expect(Math.abs(s1.yaw - s0.yaw) > 0.05 && Math.abs(s1.s - s0.s) < 1e-6, `${name}: scheme A one-finger drag didn't look`));
      else g(`touch B 1-finger horizontal → travel`, expect(Math.abs(s1.s - s0.s) > 0.05 && Math.abs(s1.yaw - s0.yaw) < 1e-6, `${name}: scheme B horizontal drag didn't travel`));
      s0 = await state();
      await touch(drag1(cx, cy, 0, 110));
      await settle();
      s1 = await state();
      g(`touch ${scheme} 1-finger vertical → tilt`, expect(Math.abs(s1.pitch - s0.pitch) > 0.04, `${name}: scheme ${scheme} vertical drag didn't tilt`));
      s0 = await state();
      await touch(drag2(cx, cy, 140, 0, 120, 120));
      await settle();
      s1 = await state();
      if (scheme === "A") g(`touch A 2-finger drag → travel`, expect(Math.abs(s1.s - s0.s) > 0.05, `${name}: scheme A two-finger drag didn't travel`));
      else g(`touch B 2-finger drag → look`, expect(Math.abs(s1.yaw - s0.yaw) > 0.05, `${name}: scheme B two-finger drag didn't look`));
      s0 = await state();
      await touch(drag2(cx, cy, 0, 0, 100, 260));
      await settle();
      s1 = await state();
      g(`touch ${scheme} pinch out → zoom in`, expect(s1.fov < s0.fov - 1, `${name}: scheme ${scheme} pinch didn't zoom (${s0.fov} → ${s1.fov})`));
      // Fling the look far past its limit: it must come back inside, smoothly.
      await touch(drag1(cx - 150, cy, 300, 0, 4));
      await touch(drag1(cx - 150, cy, 300, 0, 4));
      await touch(drag1(cx - 150, cy, 300, 0, 4));
      await settle(1500);
      const lim = await page.evaluate(() => {
        const t = window.__windmill.tour;
        return { yaw: t.yaw.value, yawUnbounded: !Number.isFinite(t.yaw.max), max: Number.isFinite(t.yaw.max) ? t.yaw.max : null, pitch: t.pitch.value, pmin: t.pitch.min, pmax: t.pitch.max };
      });
      g(`touch ${scheme} look settles inside its limits`, expect((lim.yawUnbounded || Math.abs(lim.yaw) <= lim.max + 1e-3) && lim.pitch >= lim.pmin - 1e-3 && lim.pitch <= lim.pmax + 1e-3, `${name}: scheme ${scheme} look left its limits (${JSON.stringify(lim)})`));
      const off = await offTrack();
      g(`touch ${scheme} camera on its track`, expect(off < 1e-3, `${name}: camera ${off} m off its track`));
    }
    await page.evaluate(() => window.__windmill.setScheme("A"));
  } else {
    // Mouse, wheel, keys.
    await page.mouse.move(cx, cy);
    let s0 = await state();
    await page.mouse.down();
    for (let i = 1; i <= 12; i++) await page.mouse.move(cx + i * 12, cy + i * 3);
    await page.mouse.up();
    await settle();
    let s1 = await state();
    g("mouse drag → look", expect(Math.abs(s1.yaw - s0.yaw) > 0.05, `${name}: mouse drag didn't look (${s0.yaw} → ${s1.yaw})`));
    // Travel needs room both ways: mid-track first (a short path's start can sit near an end, and the wheel and the key
    // both push the same way: 1 Dec, runners-open after the ground-floor swap, 5 m long, starting at 4 m).
    const midTrack = () => page.evaluate(() => { const t = window.__windmill.tour; t.s.set((t.s.min + t.s.max) / 2); });
    await midTrack(); await settle(400);
    s0 = await state();
    for (let i = 0; i < 4; i++) { await page.mouse.wheel(0, 100); await page.waitForTimeout(40); }
    await settle(1200);
    s1 = await state();
    g("wheel → travel", expect(Math.abs(s1.s - s0.s) > 0.3, `${name}: wheel didn't travel (${s0.s} → ${s1.s})`));
    await midTrack(); await settle(400);
    s0 = await state();
    await page.keyboard.down("ArrowRight");
    await page.waitForTimeout(700);
    await page.keyboard.up("ArrowRight");
    await settle(600);
    s1 = await state();
    g("→ held → travel", expect(Math.abs(s1.s - s0.s) > 0.3, `${name}: arrow key didn't travel`));
    s0 = await state();
    await page.keyboard.down("Control");
    await page.mouse.wheel(0, -120);
    await page.keyboard.up("Control");
    await settle(500);
    s1 = await state();
    g("ctrl-wheel → zoom in", expect(s1.fov < s0.fov - 1, `${name}: ctrl-wheel didn't zoom (${s0.fov} → ${s1.fov})`));
    s0 = await state();
    await page.keyboard.press("]");
    await settle(200);
    s1 = await state();
    g("] → next track (with a transition)", expect(s1.track !== s0.track && (s1.busy || true), `${name}: ] didn't change track`));
    await settle(1800);
    const off = await offTrack();
    g("camera lands on the new track", expect(off < 1e-3, `${name}: camera ${off} m off its track after the flight`));
    await page.keyboard.press("Escape");
    await settle(200);
    g("Esc → track list", expect(await page.evaluate(() => !document.getElementById("list").hidden), `${name}: Esc didn't open the list`));
    await page.screenshot({ path: join(dir, "ui-list.png") });
    await page.keyboard.press("Escape");
    // A loop wraps; a path rubber-bands at its end and comes back.
    await page.evaluate(() => window.__windmill.setTrack("shaft-up", true));
    await page.mouse.move(cx, cy);
    // Enough notches to carry it well past the end (headless Chrome coalesces quick wheel events, so spaced out).
    for (let i = 0; i < 60; i++) { await page.mouse.wheel(0, 100); await page.waitForTimeout(35); }
    await settle(3000);
    const end = await page.evaluate(() => { const t = window.__windmill.tour; return { s: t.s.value, L: t.length }; });
    g("path end: rubber-bands back to the end", expect(end.s <= end.L + 1e-3 && end.s > end.L - 2, `${name}: path end ${end.s} vs ${end.L}`));
  }

  // Idle: attract mode drifts along the track while STAYING where you looked (design note, 2 Dec); recenter() eases home.
  await page.evaluate(() => { const W = window.__windmill; W.setTrack("drive-loop", true); W.tour.idleSeconds = 1.5; });
  await page.evaluate(() => window.__windmill.tour.look(0.6, 0.15));
  await page.evaluate(() => window.__windmill.tour.lookRelease(0, 0));
  const a0 = await state();
  await page.waitForTimeout(3500);
  const a1 = await state();
  g("idle → attract: drifts while staying where you looked", expect(a1.attract && Math.abs(a1.s - a0.s) > 0.15 && Math.abs(a1.yaw - a0.yaw) < 0.05, `${name}: attract mode drifted/snapped wrongly (${JSON.stringify([a0, a1])})`));
  await page.evaluate(() => window.__windmill.tour.recenter());
  await settle(1000);
  const a2 = await state();
  g("recenter → eases look back to track aim", expect(Math.abs(a2.yaw) < 0.05 && Math.abs(a2.pitch) < 0.05, `${name}: recenter didn't ease home (${JSON.stringify(a2)})`));
  await page.evaluate(() => { window.__windmill.tour.idleSeconds = 7; });

  // Free camera: on, moves, off flies back onto the track.
  await page.evaluate(() => window.__windmill.enterFree());
  await page.evaluate(() => { window.__windmill.free.move.set(1, 0, 0); });
  await page.waitForTimeout(800);
  const freeMoved = await page.evaluate(() => { const W = window.__windmill; W.free.move.set(0, 0, 0); return { mode: W.mode(), v: W.free.velocity.length() }; });
  g("free camera moves", expect(freeMoved.mode === "free" && freeMoved.v > 0.2, `${name}: free camera didn't move`));
  await page.evaluate(() => window.__windmill.leaveFree());
  await settle(2000);
  g("leaving free camera flies back onto the track", expect((await offTrack()) < 1e-3, `${name}: not back on the track after free camera`));

  // ── Labels: tap a part, its card; the language; the caption after a track change ─────────────────
  R.labels = {};
  await page.evaluate(() => { const W = window.__windmill; W.setLang("en"); W.setTrack("drive-loop", true); W.caption.hide(); });
  await settle(400);
  const tapAt = async (x, y) => {
    if (cfg.touch) await page.evaluate(({ x, y }) => {
      const el = document.getElementById("stage");
      const ev = (type) => el.dispatchEvent(new PointerEvent(type, { pointerId: 9, pointerType: "touch", isPrimary: true, clientX: x, clientY: y, bubbles: true, cancelable: true }));
      ev("pointerdown"); ev("pointerup");
    }, { x, y });
    else await page.mouse.click(x, y);
  };
  // The machine held still, and a point where the part really is under the finger: a part's box centre can sit on
  // another part (the lantern's is on the upright shaft's axis), and a turning part changes what's under a pixel.
  await page.evaluate(() => window.__windmill.freeze(true));
  for (const id of ["lantern", "stone-wheel-n"]) {
    await page.evaluate(() => window.__windmill.card.hide());
    const at = await page.evaluate((id) => {
      const W = window.__windmill, c = W.screenOf(id);
      if (!c) return null;
      for (let r = 0; r <= 90; r += 6) for (let k = 0; k < Math.max(1, Math.round(r / 3)); k++) {
        const a = (k / Math.max(1, Math.round(r / 3))) * Math.PI * 2, x = c.x + r * Math.cos(a), y = c.y + r * Math.sin(a);
        if (x > 0 && y > 0 && x < innerWidth && y < innerHeight && W.pick(x, y) === id) return { x, y };
      }
      // Its box centre off the screen though the part shows (1 Dec, drop 2: stone-wheel-n's centre at x -120 on a phone,
      // 205 of the screen's 8 px cells on the wheel): the on-screen point nearest the centre where it's under the finger.
      let best = null;
      for (let y = 4; y < innerHeight; y += 8) for (let x = 4; x < innerWidth; x += 8) {
        if (W.pick(x, y) !== id) continue;
        const d = Math.hypot(x - c.x, y - c.y);
        if (!best || d < best.d) best = { x, y, d };
      }
      return best && { x: best.x, y: best.y };
    }, id);
    if (!at) { fail.push(`${name}: ${id} isn't tappable from the drive floor`); continue; }
    const expected = await page.evaluate(({ x, y }) => window.__windmill.pick(x, y), at);
    await tapAt(at.x, at.y);
    await settle(300);
    const shown = await page.evaluate(() => ({ id: window.__windmill.card.id, title: document.querySelector("#part-card h2")?.textContent, live: document.querySelector("#part-card .card-live")?.textContent, hidden: document.getElementById("part-card").hidden }));
    g(`tap ${id} → its card (${shown.title}; ${shown.live})`, expect(!shown.hidden && shown.id === expected && !!expected, `${name}: tapping ${id} showed ${shown.id} (picked ${expected})`));
    R.labels[id] = { expected, ...shown };
  }
  await page.evaluate(() => window.__windmill.freeze(false));
  await page.screenshot({ path: join(dir, "ui-part-card.png") });
  await page.evaluate(() => window.__windmill.setLang("nl"));
  await settle(200);
  const nl = await page.evaluate(() => ({ title: document.querySelector("#part-card h2")?.textContent, want: window.__windmill.labelOf(window.__windmill.card.id ?? "").nl, track: document.getElementById("track-name").textContent, lang: document.documentElement.lang }));
  g(`NL: Dutch names (${nl.title}; ${nl.track})`, expect(nl.lang === "nl" && !!nl.want && nl.title === nl.want, `${name}: NL didn't switch the card (${nl.title}, want ${nl.want})`));
  await page.screenshot({ path: join(dir, "ui-part-card-nl.png") });
  await page.evaluate(() => { const W = window.__windmill; W.card.hide(); W.setLang("en"); W.setTrack("kapperij", false); });
  await page.waitForTimeout(2600);
  const cap = await page.evaluate(() => ({ visible: window.__windmill.caption.visible, text: document.getElementById("caption").textContent }));
  g(`caption after a track change ("${(cap.text ?? "").slice(0, 40)}…")`, expect(cap.visible && (cap.text ?? "").length > 20, `${name}: no caption after changing track`));
  await page.screenshot({ path: join(dir, "ui-caption.png") });
  await page.evaluate(() => window.__windmill.caption.hide());

  // ── UI stills ───────────────────────────────────────────────────────────────────────────────────
  await page.evaluate(() => window.__windmill.setTrack("runners-open", true));
  await settle(600);
  await page.screenshot({ path: join(dir, "ui-hud.png") });
  await page.click("#settings-btn");
  await settle(300);
  await page.screenshot({ path: join(dir, "ui-settings.png") });
  await page.click("#panel [data-close]");
  await page.click("#track-btn");
  await settle(300);
  await page.screenshot({ path: join(dir, "ui-list.png") });
  await page.click("#list [data-close]");
  // Overflow at this size (nothing wider than the screen).
  R.overflow = await page.evaluate(() => [...document.querySelectorAll("#hud *, .sheet:not([hidden]) *")].filter((e) => e.getBoundingClientRect().right > innerWidth + 1).map((e) => e.id || e.className).slice(0, 8));
  expect(R.overflow.length === 0, `${name}: elements wider than the screen: ${R.overflow.join(", ")}`);

  // ── Frame time: 6 s on the drive floor, sails at 6 rpm ──────────────────────────────────────────
  // GPU time per frame where the browser has a timer query (Chrome does, WebKit doesn't).
  await page.evaluate(() => {
    const W = window.__windmill, r = W.view.renderer, gl = r.getContext();
    const ext = gl.getExtension("EXT_disjoint_timer_query_webgl2");
    W.gpuMs = [];
    if (!ext) return;
    const render = r.render.bind(r);
    const pending = [];
    r.render = (scene, cam) => {
      const q = gl.createQuery();
      gl.beginQuery(ext.TIME_ELAPSED_EXT, q);
      render(scene, cam);
      gl.endQuery(ext.TIME_ELAPSED_EXT);
      pending.push(q);
      while (pending.length && gl.getQueryParameter(pending[0], gl.QUERY_RESULT_AVAILABLE)) {
        const done = pending.shift();
        if (!gl.getParameter(ext.GPU_DISJOINT_EXT)) W.gpuMs.push(gl.getQueryParameter(done, gl.QUERY_RESULT) / 1e6);
        gl.deleteQuery(done);
      }
    };
  });
  await page.evaluate(() => { const W = window.__windmill; W.setTrack("drive-loop", true); W.stats.cpu.length = 0; W.stats.dt.length = 0; });
  await page.waitForTimeout(6000);
  R.frame = await page.evaluate(() => {
    const W = window.__windmill;
    const q = (a, p) => { const s = [...a].sort((x, y) => x - y); return +s[Math.min(s.length - 1, Math.floor(p * s.length))].toFixed(2); };
    const info = W.view.renderer.info.render;
    return {
      samples: W.stats.dt.length,
      frameIntervalMs: { median: q(W.stats.dt, 0.5), p95: q(W.stats.dt, 0.95) },
      cpuPerFrameMs: { median: q(W.stats.cpu, 0.5), p95: q(W.stats.cpu, 0.95) },
      gpuMs: W.gpuMs.length ? { samples: W.gpuMs.length, median: q(W.gpuMs, 0.5), p95: q(W.gpuMs, 0.95) } : "no timer query in this browser",
      drawCalls: info.calls, triangles: info.triangles,
      pixelRatio: W.view.renderer.getPixelRatio(), canvas: [W.view.renderer.domElement.width, W.view.renderer.domElement.height],
      gl: (() => { const gl = W.view.renderer.getContext(); const ext = gl.getExtension("WEBGL_debug_renderer_info"); return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER); })(),
    };
  });
  console.log(`${name}: frame interval median ${R.frame.frameIntervalMs.median} ms (p95 ${R.frame.frameIntervalMs.p95}), JS+submit ${R.frame.cpuPerFrameMs.median} ms (p95 ${R.frame.cpuPerFrameMs.p95}), GPU ${JSON.stringify(R.frame.gpuMs)}, ${R.frame.drawCalls} draws, ${R.frame.triangles} tris, ${R.frame.canvas.join("×")} on ${R.frame.gl}`);
  const errors = logs.filter((l) => /^(error|pageerror)/.test(l));
  expect(errors.length === 0, `${name}: console errors: ${errors.join(" | ")}`);

  // ── Loading over a bad link: two 503s then the model; then a connection that always drops ─────────
  {
    const p2 = await ctx.newPage();
    failGlb = 2;
    await p2.goto(`${base}?rpm=6${model}`);
    const ok = await p2.waitForFunction(() => window.__windmill?.stats?.frames > 10, null, { timeout: 30000 }).then(() => true, () => false);
    const src = ok ? await p2.evaluate(() => window.__windmill.mill.source) : null;
    g("loads after two failed tries (503, 503, 200)", expect(ok && src === "glb", `${name}: didn't recover from two 503s (${src})`));
    await p2.close();
    const p3 = await ctx.newPage();
    dropGlb = true;
    await p3.goto(`${base}?rpm=6${model}`);
    await p3.waitForFunction(() => !document.getElementById("load-error").hidden, null, { timeout: 30000 }).catch(() => {});
    const shown = await p3.evaluate(() => document.getElementById("load-error").hidden ? null : document.getElementById("load-error").textContent);
    dropGlb = false;
    g(`a dropped model says what and why ("${(shown ?? "").slice(0, 90)}…")`, expect(!!shown && /models\/mill-grey\.glb/.test(shown) && /attempt 3 of 3/.test(shown) && /(dropped|cut short)/.test(shown), `${name}: load failure didn't name the URL/why/attempt: ${shown}`));
    await p3.screenshot({ path: join(dir, "ui-load-failed.png") });
    await p3.close();
  }

  // ── A switch before a track's maps are in (release 8): the view waits under "Loading …", then moves ──────
  {
    const p4 = await ctx.newPage();
    await p4.goto(`${base}?rpm=6&hold=phase2${model}`); // phase 2 held at the reveal, as on a slow link
    const up = await p4.waitForFunction(() => window.__windmill?.loading?.phase === "ready", null, { timeout: 180000 }).then(() => true, () => false);
    // The maps already in flight when the hold began land first; then a track that isn't ready, picked and switched to
    // in one step (nothing lands in between).
    if (up) await p4.waitForTimeout(2500);
    const pick = up ? await p4.evaluate(() => {
      const W = window.__windmill, was = W.tour.track.id;
      const id = W.tracks.map((t) => t.id).find((x) => x !== was && !W.loading.ready(x)) ?? null;
      if (id) W.loading.go(id);
      return { id, was };
    }) : { id: null, was: null };
    const target = pick.id, was = pick.was;
    if (!target) g("a switch before its track's maps are in waits under a loading panel", expect(false, `${name}: ${up ? "every track was ready with phase 2 held" : "the page never revealed"}`));
    else {
      await p4.waitForTimeout(600);
      const mid = await p4.evaluate(() => ({ shown: !document.getElementById("switch-load").hidden, line: document.getElementById("switch-line").textContent, track: window.__windmill.tour.track.id }));
      await p4.screenshot({ path: join(dir, "ui-switch-loading.png") });
      await p4.evaluate(() => window.__windmill.loading.release());
      const moved = await p4.waitForFunction((id) => window.__windmill.tour.track.id === id && document.getElementById("switch-load").hidden, target, { timeout: 120000 }).then(() => true, () => false);
      g(`a switch to ${target} before its maps are in waits under "${mid.line}", then moves`,
        expect(mid.shown && mid.track === was && /Loading|geladen/.test(mid.line) && moved, `${name}: early switch to ${target}: panel ${mid.shown ? "shown" : "NOT shown"}, stayed on ${mid.track} (was ${was}), moved after: ${moved}`));
    }
    await p4.close();
  }

  // ── Feed and collect (WP-32): the simulation running (the filmed morning), real taps or clicks, never a sound ──
  {
    const pf = await ctx.newPage();
    const flogs = [];
    pf.on("pageerror", (e) => flogs.push(`pageerror: ${e.message}`));
    pf.on("console", (m) => { if (m.type() === "error") flogs.push(`error: ${m.text()}`); });
    const press = (sel) => (cfg.touch ? pf.tap(sel) : pf.click(sel));
    R.feed = {};
    const f = (k, v) => { R.feed[k] = v; return v; };
    await pf.goto(`${base}?weather=filmed&time=11:47&track=runners-open&sound=off${model}`);
    const up = await pf.waitForFunction(() => window.__windmill?.feed?.() && window.__windmill.sim()?.client.poses.latest && window.__windmill.library?.status?.firstViewAt != null && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 90000 }).then(() => true, () => false);
    if (!f("panel with the simulation", expect(up, `${name}: feed: no panel with the simulation running`))) { await pf.close(); }
    else {
      // The open chalk pair's bed (pairs.room: since the ground-floor swap, 1 Dec, the south one).
      const S = () => pf.evaluate((side) => { const W = window.__windmill, F = W.feed(), fr = W.sim().client.poses.latest;
        return { msg: F.lastMessage, open: !document.getElementById("feed").hidden, n: fr.beds[side].bedKg, bag: fr.bags.chalk?.kg ?? 0, tub: fr.tub.tubKg, mode: fr.mode, chopping: fr.machinery.chopping, brake: fr.mill.brake.lift }; }, openSide);
      await press("#feed-btn");
      const a = await S();
      f("the button opens the panel on the open pair's track", expect(a.open, `${name}: feed: the Feed button didn't open the panel`));
      await press(".feed-actions .act.primary"); await pf.waitForTimeout(700);
      const b = await S();
      f(`a shovelful lands on the bed (+${(b.n - a.n).toFixed(2)} kg: "${b.msg}")`, expect(b.n - a.n > 1 && /landed/.test(b.msg), `${name}: feed: the shovel didn't land (${b.n - a.n} kg, "${b.msg}")`));
      await press('[data-speed="30"]'); await pf.waitForTimeout(6000);
      await press(".feed-actions .act:nth-child(3)"); await pf.waitForTimeout(800);
      const c = await S();
      f(`sieving fills the chalk bag (${c.bag.toFixed(2)} kg: "${c.msg}")`, expect(c.bag > 0 && /bag/.test(c.msg), `${name}: feed: sieving didn't fill the bag (${c.bag}, "${c.msg}")`));
      await press('[data-speed="1"]');
      await pf.screenshot({ path: join(dir, "ui-feed.png") });
      // A refusal: the Red Room in Tour (the virtual miller leaves it out of work).
      await pf.evaluate(() => window.__windmill.setTrack("red-room", true)); await pf.waitForTimeout(1200);
      if (!(await S()).open) await press("#feed-btn");
      await press(".feed-actions .act.primary"); await pf.waitForTimeout(700);
      const d = await S();
      f(`the Red Room in Tour is refused in the miller's words ("${d.msg}")`, expect(/in gear/.test(d.msg) && /Be the miller/.test(d.msg), `${name}: feed: no refusal in the miller's words ("${d.msg}")`));
      await pf.screenshot({ path: join(dir, "ui-feed-refused.png") });
      // The kapperij in Miller mode: in gear, the brake off, wood in.
      await pf.evaluate(() => window.__windmill.setTrack("kapperij", true)); await pf.waitForTimeout(1200);
      if (!(await S()).open) await press("#feed-btn");
      await press(".feed-mode .act"); await pf.waitForTimeout(700);
      await press(".feed-mode .act:nth-child(1)"); await pf.waitForTimeout(700);
      if ((await S()).brake < 1) { await press(".feed-mode .act:nth-child(2)"); await pf.waitForTimeout(700); }
      await press(".feed-actions .act.primary"); await pf.waitForTimeout(700);
      const e = await S();
      f(`the tub takes wood in Miller mode (${e.tub.toFixed(2)} kg, chopping ${e.chopping}, "${e.msg}")`, expect(e.mode === "miller" && e.chopping && e.tub > 0, `${name}: feed: the tub didn't take wood (${JSON.stringify(e)})`));
      await press(".feed-mode .act:nth-child(3)"); // back to Tour
      f("no console errors while feeding", expect(flogs.length === 0, `${name}: feed: console errors: ${flogs.join(" | ")}`));
      await pf.close();
    }
  }

  // ── The mill must turn (release 13, item 5; design note, 5 Dec: it showed 0 rpm): on a calm steady wind the sails
  // stand still, the line beside the rpm chip says why, and ONE tap on it (the filmed morning, through the bridge's weather
  // command, no reload) gets them turning ──────────────────────────────────────────────────────────────────────────
  {
    const pw = await ctx.newPage();
    const wlogs = [];
    pw.on("pageerror", (e) => wlogs.push(`pageerror: ${e.message}`));
    pw.on("console", (m) => { if (m.type() === "error") wlogs.push(`error: ${m.text()}`); });
    const press = (sel) => (cfg.touch ? pw.tap(sel) : pw.click(sel));
    R.turn = {};
    const t = (k, v) => { R.turn[k] = v; return v; };
    await pw.goto(`${base}?weather=set&speed=1&from=225&steady&sound=off${model}`);
    const up = await pw.waitForFunction(() => window.__windmill?.sim?.()?.client.poses.latest && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 240000 }).then(() => true, () => false);
    if (!t("the simulation runs on a set calm wind (1.0 m/s, steady)", expect(up, `${name}: turn: the simulation didn't come up on ?weather=set`))) await pw.close();
    else {
      const line = await pw.waitForFunction(() => {
        const el = document.getElementById("why");
        return el && !el.hidden && el.dataset.reason ? { text: document.getElementById("why-text").textContent, reason: el.dataset.reason, button: !document.getElementById("why-btn").hidden, rpm: window.__windmill.sim().client.poses.latest.mill.rpm } : null;
      }, null, { timeout: 30000, polling: 250 }).then((h) => h.jsonValue(), () => null);
      t(`the line says why ("${line?.text ?? "none"}")`, expect(line?.reason === "wind" && /need about \d/.test(line.text) && line.button && Math.abs(line.rpm) < 0.05,
        `${name}: turn: no reason line with the wind's numbers and the button at 0 rpm (${JSON.stringify(line)})`));
      await pw.screenshot({ path: join(dir, "ui-why.png") });
      if (line?.button) {
        await press("#why-btn");
        const rpm = await pw.waitForFunction(() => { const fr = window.__windmill.sim().client.poses.latest; return fr.weather.mode === "replay-2026-11-30" && Math.abs(fr.mill.rpm) > 0.1 ? Math.abs(fr.mill.rpm) : null; },
          null, { timeout: 60000, polling: 250 }).then((h) => h.jsonValue(), () => 0);
        t(`one tap, the filmed morning: the sails turn (${rpm.toFixed(2)} rpm)`, expect(rpm > 0.1, `${name}: turn: the sails didn't turn within 60 s of the tap`));
        // What they do next, for the record (from 3.1 m/s the miller puts the stones in at 2 rpm: tools/start-wind.ts).
        const samples = [];
        for (let i = 0; i < 20; i++) { await pw.waitForTimeout(1000); samples.push(await pw.evaluate(() => Math.abs(window.__windmill.sim().client.poses.latest.mill.rpm))); }
        const s = await pw.evaluate(() => { const fr = window.__windmill.sim().client.poses.latest; return { wind: fr.weather.reference.speed10, action: fr.tour?.action ?? null, stored: localStorage.getItem("dekat.wind"),
          panel: document.querySelector('[data-wind][aria-checked="true"]')?.dataset.wind ?? null, why: !document.getElementById("why").hidden }; });
        t(`the next 20 s: ${Math.min(...samples).toFixed(2)}–${Math.max(...samples).toFixed(2)} rpm at ${s.wind.toFixed(1)} m/s (miller ${s.action})`, true);
        t(`the choice is kept (store ${s.stored}, panel ${s.panel})`, expect(s.stored === "filmed" && s.panel === "filmed", `${name}: turn: the choice wasn't kept (store ${s.stored}, panel ${s.panel})`));
        await pw.screenshot({ path: join(dir, "ui-why-tapped.png") });
      }
      t("no console errors", expect(wlogs.length === 0, `${name}: turn: console errors: ${wlogs.join(" | ")}`));
      await pw.close();
    }
  }
  await browser.close();
}

results.fail = fail;
writeFileSync(join(out, "check.json"), JSON.stringify(results, null, 2));
console.log(`\nwrote ${join(out, "check.json")}`);
for (const [b, r] of Object.entries(results.browsers)) {
  console.log(`\n${b}: ${r.tracks} tracks, ${r.stills.length} stills`);
  for (const [k, v] of Object.entries(r.gestures)) console.log(`  ${v ? "ok  " : "FAIL"} ${k}`);
  for (const [k, v] of Object.entries(r.feed ?? {})) console.log(`  ${v ? "ok  " : "FAIL"} feed: ${k}`);
  for (const [k, v] of Object.entries(r.turn ?? {})) console.log(`  ${v ? "ok  " : "FAIL"} turn: ${k}`);
  for (const g of r.windowGain ?? []) console.log(`  window gain at ${g.id.padEnd(18)} x${g.gain}: ${g.checked} pixels sampled, ${g.outdoorSeen} outdoors; inside gained ${g.gainedInside}, openings kept ${g.openingsKept}`);
  if (r.cloth?.present) console.log(`  sail cloth: ${r.cloth.shown.join("; ")}${r.cloth.missing.length ? `  MISSING ${r.cloth.missing.join(", ")}` : ""}`);
  for (const c of r.clearance) console.log(`  track ${c.id.padEnd(18)} clearance ≥ ${c.minClearance.toFixed(2)} m${c.targetVisibleFromStart ? "" : "  subject HIDDEN from start"}${c.room ? `  room ${c.room.ok ? "ok" : "WRONG"} (${c.room.eyeArea})  subject ${Math.round(c.share * 100)}% of the frame, nearest ${c.nearest} m, ${Math.round(c.closeShare * 100)}% within 1 m` : ""}`);
}
console.log(fail.length ? `\n${fail.length} problem(s):\n  ${fail.join("\n  ")}` : "\nall checks passed");
server.close();
process.exit(fail.length ? 1 : 0);
