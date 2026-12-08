// node tools/gate-live.mjs <dist>: the stage gates live in the real app (contract "The stage gates"; drop 2, release 7).
// The camera parked at each end of stage-ring while the cap winds a full turn at 2°/s (the rule's budgeted fastest wind),
// then attract mode with the cap still. Every frame: each gate's state against its zones (fully open whenever the cap is
// in a zone), the camera's horizontal distance to each leaf as it actually stands (its meshes' footprint, re-measured
// every frame), the visible step (the camera's move between two unfaded frames), fades; every visible step over 2 cm is
// listed with its moment (cap yaw, track position, gates, stretches). After parking it waits until the camera has
// settled (its step under 1 mm for 30 frames; at least 2 s, at most 10 s), so a park's own settle isn't counted
// (1 Dec, release 9: a 400 ms wait read a park's 6.2 cm settle as a 6.2 cm drag). It starts once every map has landed
// (phase 2's uploads stall frames), and each big step carries its frame's length and how far it went beyond the camera's
// own motion (the last step's speed over this frame): parked on the ring the camera turns with the cap (~0.2 m/s), so a
// 200 ms frame is a 4 cm step that is no snap (2 Dec, the final freeze: four 2.1-4.3 cm steps). maxJumpCm is the snap
// measure.
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";
const { webkit } = await quietBrowser();
const dist = resolve(process.argv[2]);
const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const srv = createServer((q, r) => { const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html")); if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); } r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" }); r.end(readFileSync(f)); });
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const b = await webkit.launch();
const page = await (await b.newContext({ viewport: { width: 960, height: 540 } })).newPage();
const errors = []; page.on("pageerror", (e) => errors.push(e.message));
await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off&track=stage-ring&sound=off`);
await page.waitForFunction(() => window.__windmill?.mill && window.__windmill.tour && window.__windmill.gate, null, { timeout: 180000 });
await page.waitForFunction(() => window.__windmill.loading?.allReady?.(), null, { timeout: 300000 });
await page.waitForTimeout(2000);
const g0 = await page.evaluate(() => { const G = window.__windmill.gate; return { present: G.present, ids: G.ids, ruled: G.ruled(), state: G.state() }; });
console.log("gates:", JSON.stringify(g0));
const run = (setup, seconds, degPerS) => page.evaluate(async ([setup, seconds, degPerS]) => {
  const W = window.__windmill, T = W.tour, ids = W.gate.ids;
  const CLEAR = 0.6, BAND = 0.15;
  // A leaf's footprint now: the principal axis of its meshes' world vertices (fence.ts footprintDistance).
  const footprint = (id) => {
    const node = W.mill.parts.get(id), pts = [];
    node.updateWorldMatrix(true, true);
    node.traverse((o) => { if (!o.isMesh) return; const P = o.geometry.attributes.position; for (let i = 0; i < P.count; i += 1) { const v = { x: P.getX(i), y: P.getY(i), z: P.getZ(i) }; const e = o.matrixWorld.elements; pts.push({ x: e[0] * v.x + e[4] * v.y + e[8] * v.z + e[12], z: e[2] * v.x + e[6] * v.y + e[10] * v.z + e[14] }); } });
    let cx = 0, cz = 0; for (const q of pts) { cx += q.x; cz += q.z; } cx /= pts.length; cz /= pts.length;
    let xx = 0, xz = 0, zz = 0; for (const q of pts) { const dx = q.x - cx, dz = q.z - cz; xx += dx * dx; xz += dx * dz; zz += dz * dz; }
    const ang = 0.5 * Math.atan2(2 * xz, xx - zz), ux = Math.cos(ang), uz = Math.sin(ang);
    let lo = Infinity, hi = -Infinity, across = 0;
    for (const q of pts) { const a = (q.x - cx) * ux + (q.z - cz) * uz, bb = -(q.x - cx) * uz + (q.z - cz) * ux; lo = Math.min(lo, a); hi = Math.max(hi, a); across = Math.max(across, Math.abs(bb)); }
    return (p) => { const a = (p.x - cx) * ux + (p.z - cz) * uz, bb = Math.abs(-(p.x - cx) * uz + (p.z - cz) * ux); const dA = Math.max(lo - a, 0, a - hi), dB = Math.max(bb - across, 0); return dA === 0 && dB === 0 ? -1 : Math.hypot(dA, dB); };
  };
  const inZones = (z, y, w) => { const yy = ((y % 360) + 360) % 360; return z.some(([a, b]) => [-360, 0, 360].some((k) => yy + k >= a - w && yy + k <= b + w)); };
  let yaw = setup.yaw0;
  W.pose({ sailDeg: 0, capYawDeg: yaw });
  T.setTrack("stage-ring", { instant: true });
  if (setup.park) { T.s.set(setup.park === "start" ? T.s.min : T.s.max); T.idle = 0; T.idleSeconds = 1e9; } else T.idleSeconds = 0.5;
  // Settled: 30 frames running with the camera moving under 1 mm, after at least 2 s (10 s at most).
  await new Promise((done) => {
    const t0s = performance.now(); let still = 0, prev = W.view.camera.position.clone();
    const tick = () => requestAnimationFrame(() => {
      const p = W.view.camera.position, step = p.distanceTo(prev); prev = p.clone();
      still = step < 0.001 ? still + 1 : 0;
      const age = performance.now() - t0s;
      if ((age >= 2000 && still >= 30) || age >= 10000) done(); else tick();
    });
    tick();
  });
  const stats = Object.fromEntries(ids.map((id) => [id, { minDistM: 1e9, swings: 0, inZoneNotOpen: 0, wasSwinging: false }]));
  let last = null, lastT = 0, speed = 0, maxJump = 0, maxStep = 0, fades = 0, wasF = false, frames = 0, tPrev = performance.now(); const big = [];
  const t0 = tPrev;
  await new Promise((done) => {
    const tick = () => {
      const now = performance.now(); yaw += degPerS * (now - tPrev) / 1000; tPrev = now;
      W.pose({ sailDeg: 0, capYawDeg: yaw });
      requestAnimationFrame(() => {
        const st = W.gate.state(), p = W.view.camera.position, f = T.fade;
        if (f > 0 && !wasF) fades++;
        for (const id of ids) {
          const s = st[id], S = stats[id];
          if (inZones(s.zones, yaw, 0) && s.swing < 1) S.inZoneNotOpen++;
          if (s.phase === "swinging" && !S.wasSwinging) S.swings++;
          S.wasSwinging = s.phase === "swinging";
          if (f < 0.95) S.minDistM = Math.min(S.minDistM, footprint(id)(p));
        }
        if (f < 0.95) {
          if (last && f === 0 && !wasF) {
            const st = p.distanceTo(last), dt = performance.now() - lastT, beyond = Math.max(0, st - speed * dt);
            maxStep = Math.max(maxStep, st); maxJump = Math.max(maxJump, beyond);
            if (st > 0.02 && big.length < 40) big.push({ t: +((performance.now() - t0) / 1000).toFixed(2), cm: +(st * 100).toFixed(1), dtMs: Math.round(dt), beyondCm: +(beyond * 100).toFixed(1), yaw: +yaw.toFixed(1), s: +T.s.value.toFixed(3), smin: +T.s.min.toFixed(3), smax: +T.s.max.toFixed(3), gates: Object.fromEntries(ids.map((id) => [id, W.gate.state()[id].phase + ":" + W.gate.state()[id].swing.toFixed(2)])), stretches: T.allowedStretches(T.current).map((x) => x.map((v) => +v.toFixed(2))), pos: [p.x, p.y, p.z].map((v) => +v.toFixed(2)) });
          }
          const nowT = performance.now();
          if (last && lastT) speed = p.distanceTo(last) / Math.max(1, nowT - lastT);
          last = p.clone(); lastT = nowT;
        }
        wasF = f > 0; frames++;
        if (performance.now() - t0 < seconds * 1000) tick(); else done();
      });
    };
    tick();
  });
  const out = { big, frames, woundDeg: +(yaw - setup.yaw0).toFixed(1), maxVisibleStepCm: +(maxStep * 100).toFixed(1), maxJumpCm: +(maxJump * 100).toFixed(1), fades, floorM: CLEAR - BAND - 0.02 };
  for (const id of ids) out[id] = { minDistM: +stats[id].minDistM.toFixed(3), swings: stats[id].swings, framesInZoneNotFullyOpen: stats[id].inZoneNotOpen };
  return out;
}, [setup, seconds, degPerS]);
for (const park of ["start", "end"]) console.log(`parked at the ${park}, cap wound 360° at 2°/s:`, JSON.stringify(await run({ yaw0: 0, park }, 182, 2)));
console.log("attract mode, cap still at 0°:", JSON.stringify(await run({ yaw0: 0 }, 90, 0)));
console.log("errors:", JSON.stringify(errors.slice(0, 3)));
await b.close(); srv.close();
