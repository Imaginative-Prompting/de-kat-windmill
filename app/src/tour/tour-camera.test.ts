// node --test src/tour/tour-camera.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { Matrix4, Vector3 } from "three";
import { SoftAxis, VelocityTracker } from "./soft.ts";
import { FENCE_BAND, TourCamera, effectiveFov } from "./tour-camera.ts";
import type { Track } from "./types.ts";

const ring: Track = {
  id: "ring", section: "ground-floor", label: "Ring", kind: "loop",
  points: Array.from({ length: 12 }, (_, i) => {
    const a = (i / 12) * Math.PI * 2;
    return [Math.cos(a) * 4, 1.6, Math.sin(a) * 4] as [number, number, number];
  }),
  look: { mode: "target", target: [0, 1, 0] }, yawLimit: 40, pitchLimit: 25, fov: [35, 60], driftSpeed: 0.3, start: 0,
};
const line: Track = {
  id: "line", section: "special", label: "Line", kind: "path",
  points: [[0, 1, 0], [3, 1.5, 0], [6, 2, 1], [9, 2, 2]],
  look: { mode: "along", ahead: 2 }, yawLimit: 30, pitchLimit: 20, fov: [40, 70], driftSpeed: 0.4, start: 0.5,
};
const capTrack: Track = {
  id: "cap", section: "special", label: "Cap", kind: "loop", frame: "cap",
  points: [[2, 18, 0], [0, 18, 2], [-2, 18, 0], [0, 18, -2]],
  look: { mode: "target", target: [0.7, 17, 0] }, yawLimit: 40, pitchLimit: 30, fov: [40, 70], driftSpeed: 0.2, start: 0,
};

const capM = new Matrix4();
const mk = () => new TourCamera([ring, line, capTrack], { cap: () => capM }, () => false, { idleSeconds: 5 });

/** Distance from the camera to the nearest point of its track (sampled densely). */
function offTrack(cam: TourCamera): number {
  const p = cam.pose().position;
  const rt = cam.current;
  const d = (s: number) => cam.pointAt(rt, s, new Vector3()).distanceTo(p);
  const n = 2000, lo = rt.track.kind === "path" ? -cam.s.band : 0, hi = rt.length + (rt.track.kind === "path" ? cam.s.band : 0);
  let bestS = lo;
  for (let i = 0; i <= n; i++) { const s = lo + ((hi - lo) * i) / n; if (d(s) < d(bestS)) bestS = s; }
  // Refine around the best sample (ternary search).
  let a = bestS - (hi - lo) / n, b = bestS + (hi - lo) / n;
  for (let i = 0; i < 60; i++) { const m1 = a + (b - a) / 3, m2 = b - (b - a) / 3; if (d(m1) < d(m2)) b = m2; else a = m1; }
  return d((a + b) / 2);
}

test("soft axis: over-drag past a limit is resisted, then springs back inside without bouncing", () => {
  const a = new SoftAxis({ min: -1, max: 1, band: 0.2, stiffness: 90 });
  a.dragBy(5);
  assert.ok(a.value > 1 && a.value < 1.2, `overscroll ${a.value}`);
  a.release(3);
  let maxBack = -Infinity;
  for (let i = 0; i < 120; i++) {
    a.update(1 / 60);
    maxBack = Math.max(maxBack, a.value);
  }
  assert.ok(Math.abs(a.value - 1) < 1e-3, `settled at ${a.value}`);
  assert.ok(a.value <= 1 + 1e-6, "never undershoots into a bounce past the limit");
  // Dragging back in undoes the overscroll first, then moves normally.
  a.dragBy(0.5); // raw overscroll 0.5 → shown 1 + 0.2·0.5/0.7
  assert.ok(Math.abs(a.value - (1 + 0.1 / 0.7)) < 1e-9, `${a.value}`);
  a.dragBy(-0.6); // the 0.5 of overscroll first, then 0.1 inside
  assert.ok(Math.abs(a.value - 0.9) < 1e-9, `${a.value}`);
});

test("soft axis: coasting decays, cruise reaches its speed, home eases back", () => {
  const a = new SoftAxis({ decay: 0.5 });
  a.release(2);
  for (let i = 0; i < 300; i++) a.update(1 / 60);
  assert.ok(Math.abs(a.vel) < 1e-3 && a.value > 0.9 && a.value < 1.01, `${a.value}`);
  a.cruise = 0.5;
  a.cruiseTau = 0.5;
  for (let i = 0; i < 300; i++) a.update(1 / 60);
  assert.ok(Math.abs(a.vel - 0.5) < 1e-3);
  a.cruise = null;
  a.home = 0;
  a.homeStiffness = 4;
  for (let i = 0; i < 600; i++) a.update(1 / 60);
  assert.ok(Math.abs(a.value) < 0.01, `${a.value}`);
});

test("soft axis: the same motion at 30 and 144 fps", () => {
  const run = (fps: number) => {
    const a = new SoftAxis({ min: 0, max: 10, stiffness: 60 });
    a.set(9.5);
    a.release(4);
    for (let i = 0; i < fps * 3; i++) a.update(1 / fps);
    return a.value;
  };
  assert.ok(Math.abs(run(30) - run(144)) < 0.01);
});

test("velocity tracker: least-squares slope, zero after a pause", () => {
  const v = new VelocityTracker(90);
  for (let i = 0; i <= 10; i++) v.add(i * 10, i * 5);
  assert.ok(Math.abs(v.velocity(100) - 500) < 1e-6);
  assert.equal(v.velocity(400), 0);
});

test("the camera stays on its track whatever the input", () => {
  const cam = mk();
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (const id of ["ring", "line"]) {
    cam.setTrack(id, { instant: true });
    for (let i = 0; i < 400; i++) {
      const r = rnd();
      if (r < -0.5) cam.travel(rnd() * 2);
      else if (r < 0) cam.look(rnd() * 0.3, rnd() * 0.3);
      else if (r < 0.3) { cam.travelRelease(rnd() * 10); cam.lookRelease(rnd() * 5, rnd() * 5); }
      else cam.zoom(1 + rnd() * 0.2);
      cam.update(1 / 60);
      // Paths may overscroll their ends by at most the rubber band, along the end tangent.
      const tol = 1e-4;
      assert.ok(offTrack(cam) <= tol, `${id}: ${offTrack(cam)} off the track`);
    }
    // Let go: camera stays on the track; pitch stays within world ±84°; yaw is unrestricted 360° (design note, 2 Dec).
    cam.travelRelease(0);
    cam.lookRelease(0, 0);
    for (let i = 0; i < 240; i++) cam.update(1 / 60);
    assert.ok(offTrack(cam) < 1e-4, `${id}: settled ${offTrack(cam)} off`);
    assert.ok(cam.yaw.min === -Infinity && cam.yaw.max === Infinity, "unrestricted 360° yaw");
    assert.ok(cam.pitch.value >= cam.pitch.min - 1e-3 && cam.pitch.value <= cam.pitch.max + 1e-3);
    assert.ok(cam.fov.value >= cam.track.fov[0] - 1e-3 && cam.fov.value <= cam.track.fov[1] + 1e-3);
  }
});

test("a loop wraps; a path rubber-bands back from its end", () => {
  const cam = mk();
  cam.setTrack("ring", { instant: true });
  const L = cam.length;
  cam.travel(L * 1.25);
  cam.travelRelease(0);
  cam.update(1 / 60);
  assert.ok(Math.abs(cam.s.value - L * 0.25) < 1e-6, `${cam.s.value}`);
  cam.setTrack("line", { instant: true });
  cam.travel(100);
  assert.ok(cam.s.value > cam.length && cam.s.value < cam.length + cam.s.band);
  cam.travelRelease(5);
  for (let i = 0; i < 180; i++) cam.update(1 / 60);
  assert.ok(Math.abs(cam.s.value - cam.length) < 1e-3);
});

test("idle: attract mode drifts along the track while STAYING where you looked; recenter() eases home along shortest arc", () => {
  const cam = mk();
  cam.setTrack("line", { instant: true });
  cam.look(0.8, 0.25);
  cam.lookRelease(0, 0);
  for (let i = 0; i < 60 * 4; i++) cam.update(1 / 60);
  assert.equal(cam.attract, false);
  const s0 = cam.s.value;
  const yawBeforeIdle = cam.yaw.value;
  const pitchBeforeIdle = cam.pitch.value;
  for (let i = 0; i < 60 * 30; i++) {
    cam.update(1 / 60);
    assert.ok(cam.s.value >= -1e-6 && cam.s.value <= cam.length + 1e-6, `drift left the path: ${cam.s.value}`);
  }
  assert.equal(cam.attract, true);
  assert.notEqual(cam.s.value, s0);
  // Design note (2 Dec): stays where you looked — never yanked back on idle.
  assert.ok(Math.abs(cam.yaw.value - yawBeforeIdle) < 0.02, `yaw snapped back during idle (${yawBeforeIdle} → ${cam.yaw.value})`);
  assert.ok(Math.abs(cam.pitch.value - pitchBeforeIdle) < 0.02, `pitch snapped back during idle (${pitchBeforeIdle} → ${cam.pitch.value})`);
  assert.equal(cam.needsRecenter(), true);
  // Dragging past 350° and calling recenter() takes the short 10° arc to 0, not 350°.
  cam.yaw.set((350 * Math.PI) / 180);
  cam.recenter();
  assert.ok(Math.abs(cam.yaw.value - (-10 * Math.PI) / 180) < 1e-5, `wrapped to shortest arc: ${cam.yaw.value}`);
  for (let i = 0; i < 180; i++) cam.update(1 / 60);
  assert.ok(Math.abs(cam.yaw.value) < 1e-3 && Math.abs(cam.pitch.value) < 1e-3, "recenter eased smoothly home");
  assert.equal(cam.needsRecenter(), false);
  cam.activity();
  assert.equal(cam.attract, false);
});

test("free 360° look: drags past 180°/360° with no yaw wall; recenter yields immediately on drag", () => {
  const cam = mk();
  cam.setTrack("ring", { instant: true });
  for (let i = 0; i < 40; i++) cam.look(0.15, 0); // 6 radians (~344°)
  cam.lookRelease(0, 0);
  for (let i = 0; i < 60; i++) cam.update(1 / 60);
  assert.ok(cam.yaw.value > 5.5, `yaw was clamped: ${cam.yaw.value}`);
  cam.recenter();
  assert.equal(cam.recentering, true);
  cam.update(1 / 60);
  // User drag immediately interrupts recenter.
  cam.look(0.2, 0);
  assert.equal(cam.recentering, false);
  assert.equal(cam.yaw.home, null);
});

test("nearestTrack picks the closest clear track and u (preferring unblocked rooms)", () => {
  const cam = mk();
  // Near line's midpoint (4.5, 1.75, 0.5), far from ring (radius 4) and cap (y=18).
  const n1 = cam.nearestTrack(new Vector3(6, 2.2, 1.2));
  assert.equal(n1.id, "line");
  assert.ok(n1.u > 0.5 && n1.u < 0.85, `u=${n1.u}`);
  // Near cap track (y=18).
  const n2 = cam.nearestTrack(new Vector3(0, 18.1, 2.2));
  assert.equal(n2.id, "cap");
  // SetTrack with startU lands right at the chosen u.
  cam.setTrack(n1.id, { instant: true, startU: n1.u });
  assert.ok(Math.abs(cam.progress - n1.u) < 0.02);
});

test("changing track flies there and lands on the new track", () => {
  const cam = mk();
  cam.setTrack("ring", { instant: true });
  cam.setTrack("line");
  assert.equal(cam.transition?.kind, "fly");
  for (let i = 0; i < 120; i++) cam.update(1 / 60);
  assert.equal(cam.transition, null);
  assert.ok(offTrack(cam) < 1e-3);
  // A blocked line of sight fades instead.
  const blocked = new TourCamera([ring, line], { cap: () => capM }, () => true);
  blocked.setTrack("line");
  assert.equal(blocked.transition?.kind, "fade");
});

test("a track in the cap's frame turns with the cap", () => {
  const cam = mk();
  cam.setTrack("cap", { instant: true });
  const before = cam.pose().position.clone();
  capM.makeRotationY(Math.PI / 2);
  const after = cam.pose().position.clone();
  capM.identity();
  assert.ok(Math.abs(before.y - after.y) < 1e-9);
  assert.ok(new Vector3(before.x, 0, before.z).applyAxisAngle(new Vector3(0, 1, 0), Math.PI / 2).distanceTo(new Vector3(after.x, 0, after.z)) < 1e-6);
});

test("narrow screens widen the vertical fov; 16:9 keeps the track's; a tall subject keeps its height; portraitFovMax caps interior fisheye", () => {
  assert.equal(effectiveFov(60, 16 / 9), 60);
  const portrait = effectiveFov(60, 390 / 844);
  assert.ok(portrait > 80 && portrait <= 100, `${portrait}`);
  const capped = effectiveFov(60, 390 / 844, "width", 74);
  assert.equal(capped, 74);
  const tall = effectiveFov(30, 390 / 844, "height");
  assert.ok(tall > 30 && tall <= 39 + 1e-9, `${tall}`);
});

test("dragging on an orbit: the scene follows the finger", () => {
  const cam = mk();
  cam.setTrack("ring", { instant: true });
  const ds = cam.travelForDrag(100, 0, 800);
  // Track goes counter-clockwise from +x: at start the camera is at (4,·,0) looking at the centre (−x); +s heads
  // towards +z, which is the camera's left. Dragging right (scene right) moves the camera left: +s.
  assert.ok(ds > 0, `${ds}`);
});

// ── Fences (release 7): the stage's safety gate across the cap-framed stage walk ─────────────────────
// A cap-framed arc at stage height (radius 6, from 62° to 298° round the cap's own +X, the sails' side), and a gate fixed
// to the world: a radial segment from r 4.3 to 8.0 at azimuth 137°, waist-high, measured horizontally.
const DEGR = Math.PI / 180;
const stageArc: Track = {
  id: "stage", section: "stage", label: "Stage", kind: "path", frame: "cap",
  points: Array.from({ length: 23 }, (_, i) => { const a = (62 + (i / 22) * 236) * DEGR; return [Math.cos(a) * 6, 8.7, -Math.sin(a) * 6] as [number, number, number]; }),
  look: { mode: "orbit-centre", centre: [0, 0, 0], pitch: 8, yaw: -56 }, yawLimit: 160, pitchLimit: 55, fov: [35, 74], driftSpeed: 0.35, start: 0.5,
};
const GATE = 137 * DEGR, gateA = new Vector3(Math.cos(GATE) * 4.3, 0, -Math.sin(GATE) * 4.3), gateB = new Vector3(Math.cos(GATE) * 8.0, 0, -Math.sin(GATE) * 8.0);
const gateDist = (p: Vector3) => {
  const ab = gateB.clone().sub(gateA), ap = new Vector3(p.x, 0, p.z).sub(gateA);
  const t = Math.max(0, Math.min(1, ap.dot(ab) / ab.lengthSq()));
  return new Vector3(p.x, 0, p.z).distanceTo(gateA.clone().addScaledVector(ab, t)) - 0.03;
};
const CLEAR = 0.6;
// Which side of the gate's radial line a point is (the sign of the angle from the gate to it, -180..180).
const sideOf = (p: Vector3) => Math.sign(((Math.atan2(-p.z, p.x) - GATE + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
function stageCam(capDeg: number) {
  const cap = new Matrix4().makeRotationY(capDeg * DEGR);
  const cam = new TourCamera([stageArc], { cap: () => cap }, () => false, { idleSeconds: 1e9 });
  cam.setFences([{ track: "stage", distance: gateDist, clearM: CLEAR }]);
  return { cam, cap };
}

test("soft axis: a side's own band holds a drag that side, the other keeps the default", () => {
  const a = new SoftAxis({ min: 0, max: 10, band: 0.8 });
  a.bandMax = 0.15;
  a.set(9.9); a.dragBy(50);
  assert.ok(a.value < 10.15 && a.value > 10, `${a.value}`);
  a.set(0.1); a.dragBy(-50);
  assert.ok(a.value < -0.6, `${a.value}`);
});

test("a fence: two stretches when it's on the path, none blocked when the cap turns it into the sails' gap", () => {
  const { cam, cap } = stageCam(0); // the gate at 137°, mid-arc
  const st = cam.allowedStretches();
  assert.equal(st.length, 2);
  assert.ok(st[0][1] < st[1][0]);
  cap.makeRotationY(137 * DEGR); // the arc now spans 199°..435°: the gate (137°) is in the gap round the sails
  assert.deepEqual(cam.allowedStretches(), [[0, cam.length]]);
});

test("a drag or a fling toward the gate stops short of it, on the camera's side", () => {
  for (const dir of [1, -1]) {
    const { cam } = stageCam(0);
    const startSide = sideOf(cam.pose().position);
    // Walk the stretch's way toward the gate: the side the gate is on.
    const towards = (cam.allowedStretches()[0][1] < cam.s.value ? -1 : 1) * dir;
    for (let i = 0; i < 300; i++) { cam.s.dragBy(towards * 0.2); cam.update(1 / 60); }
    cam.s.release(towards * 8); // a fling
    for (let i = 0; i < 600; i++) {
      cam.update(1 / 60);
      const p = cam.pose().position;
      assert.ok(gateDist(p) >= CLEAR - FENCE_BAND - 1e-6, `${gateDist(p)} m from the gate`);
      assert.equal(sideOf(p), startSide);
    }
  }
});

test("winding the cap through 360° with the camera parked at each end: eased back smoothly, never through the gate", () => {
  for (const end of ["start", "end"] as const) {
    for (const degPerS of [1, 6]) {
      const { cam, cap } = stageCam(137); // the gate begins in the sails' gap: no fence on the path yet
      cam.s.set(end === "start" ? 0 : cam.length);
      let yaw = 137, last = cam.pose().position.clone(), lastSide = sideOf(last), hops = 0, wasFading = false;
      const steps = Math.ceil((360 / degPerS) * 60);
      for (let i = 0; i < steps; i++) {
        yaw += degPerS / 60;
        cap.makeRotationY(yaw * DEGR);
        cam.update(1 / 60);
        const p = cam.pose().position;
        if (cam.fade > 0) wasFading = true;
        const visible = cam.fade < 0.95;
        if (visible) {
          // Clear of the gate on its own side; it moves only as the cap and the spring carry it (no snap).
          assert.ok(gateDist(p) >= CLEAR - FENCE_BAND - 0.02, `${end} ${degPerS}°/s step ${i}: ${gateDist(p).toFixed(3)} m from the gate`);
          const side = sideOf(p);
          if (side !== lastSide && gateDist(p) < 3) { assert.ok(wasFading, `${end}: changed side at step ${i} without a fade`); hops++; }
          if (!wasFading) assert.ok(p.distanceTo(last) < 0.12, `${end} ${degPerS}°/s step ${i}: jumped ${p.distanceTo(last).toFixed(3)} m`);
          lastSide = side;
          if (cam.fade === 0) wasFading = false;
        }
        last.copy(p);
      }
      assert.ok(hops <= 2, `${end}: ${hops} hops`);
    }
  }
});

test("attract mode turns round before the fence with no jitter", () => {
  const { cam } = stageCam(0);
  cam.idleSeconds = 0.5;
  let reversals = 0, lastSign = 0, lastAt = -1e9;
  const gaps: number[] = [];
  for (let i = 0; i < 60 * 240; i++) {
    cam.update(1 / 60);
    const p = cam.pose().position;
    assert.ok(gateDist(p) >= CLEAR - FENCE_BAND - 1e-6);
    const sign = Math.sign(cam.s.cruise ?? 0);
    if (sign && lastSign && sign !== lastSign) { reversals++; gaps.push(i / 60 - lastAt); lastAt = i / 60; }
    if (sign) lastSign = sign;
  }
  assert.ok(reversals >= 2, `${reversals} reversals in 4 min`);
  assert.ok(Math.min(...gaps.slice(1)) > 5, `reversals ${gaps.map((g) => g.toFixed(1)).join(", ")} s apart`);
});
