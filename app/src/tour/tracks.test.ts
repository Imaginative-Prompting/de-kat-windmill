// node --test src/tour/tracks.test.ts : where a chosen control point sits along its track, as the tour measures it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { CatmullRomCurve3, Vector3 } from "three";
import { uAtPoint } from "./tracks.ts";
import type { V3 } from "./types.ts";

test("a control point's track position is its arc-length fraction (getPointAt lands on it), not i / n", () => {
  // Unevenly spaced along a bent line: point 1 is 1 m in, point 2 is 9 m in, of 10 m and a bit.
  const points: V3[] = [[0, 0, 0], [1, 0, 0], [9, 0, 0], [9, 0, 1.5]];
  const curve = new CatmullRomCurve3(points.map((p) => new Vector3(...p)), false, "centripetal");
  for (const i of [0, 1, 2, 3]) {
    const at = curve.getPointAt(uAtPoint(points, "path", i));
    assert.ok(at.distanceTo(new Vector3(...points[i])) < 0.03, `point ${i}: ${at.toArray()}`);
  }
  // i / n would put point 1 a third of the way, ~3.5 m in, not at it.
  assert.ok(curve.getPointAt(1 / 3).distanceTo(new Vector3(...points[1])) > 2);
});

test("on a loop, the last point is short of 1 (the curve closes back to the first)", () => {
  const points: V3[] = [[1, 0, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -1]];
  const curve = new CatmullRomCurve3(points.map((p) => new Vector3(...p)), true, "centripetal");
  const u = uAtPoint(points, "loop", 3);
  assert.ok(Math.abs(u - 0.75) < 0.01, String(u));
  assert.ok(curve.getPointAt(u).distanceTo(new Vector3(...points[3])) < 0.02);
});

test("shaft-up's spiral keeps the clash gate's near-plane reach through a tight floor opening (12 cm of room wasn't enough)", async () => {
  const { Fitter } = await import("./tracks.ts");
  const { nearReach } = await import("./tour-camera.ts");
  // A 0.21 m shaft up the axis through a 0.3 m thick floor whose opening is 0.555 m across the axis: at the spiral's
  // preferred tuck (0.43 m) the floor's edge is 12.5 cm away: room for 12 cm, not for the gate's 12.85.
  const SHAFT = 0.21, OPEN = 0.555, Y0 = 2.0, Y1 = 2.3;
  const clearance = (p: Vector3) => {
    const rho = Math.hypot(p.x, p.z);
    const shaft = rho - SHAFT;
    const floor = Math.hypot(Math.max(0, OPEN - rho), Math.max(0, Y0 - p.y, p.y - Y1));
    return Math.min(shaft, floor);
  };
  const need = nearReach({ fov: [50, 86] });
  assert.ok(need > 0.128 && need < 0.129, `86°: ${need}`);
  const r = (y: number): [number, number, number] => (y > Y0 - 0.95 && y < Y1 + 0.55 ? [0.36, 0.43, 0.55] : [0.5, 1.15, 1.5]);
  const least = (room: number) => {
    const pts = new Fitter((p, n) => clearance(p) >= n).spiral(new Vector3(0, 0, 0), 1.0, 3.4, 2.5, r, room);
    const curve = new CatmullRomCurve3(pts.map((p) => new Vector3(...p)), false, "centripetal");
    let min = Infinity;
    for (let k = 0; k <= 2000; k++) min = Math.min(min, clearance(curve.getPointAt(k / 2000)));
    return min;
  };
  assert.ok(least(0.12) < need, `fitted with 12 cm: ${least(0.12).toFixed(4)} m, short of the gate's ${need.toFixed(4)}`);
  assert.ok(least(Math.max(0.12, need)) >= need - 1e-3, `fitted with the gate's reach: ${least(Math.max(0.12, need)).toFixed(4)} m`);
});

test("cap-air-orbit is a clash-safe cap-frame aerial loop with a 6 m vertical altitude wave", async () => {
  const { buildTracks } = await import("./tracks.ts");
  const { standinMill } = await import("../model/mill.ts");
  const tracks = buildTracks(standinMill());
  const t = tracks.find((x) => x.id === "cap-air-orbit");
  assert.ok(t, "cap-air-orbit missing from buildTracks");
  assert.equal(t.section, "air");
  assert.equal(t.kind, "loop");
  assert.equal(t.frame, "cap");
  assert.equal(t.portrait, "height");
  assert.ok(t.points.length >= 20, `expected >=20 points, got ${t.points.length}`);
  const ys = t.points.map((p) => p[1]);
  const dy = Math.max(...ys) - Math.min(...ys);
  assert.ok(dy >= 5.5, `expected dynamic vertical wave >= 5.5 m, got ${dy.toFixed(2)} m`);
  const minR = Math.min(...t.points.map((p) => Math.hypot(p[0], p[2])));
  assert.ok(minR >= 12.5, `expected min horizontal radius >= 12.5 m (clears sails & tail), got ${minR.toFixed(2)} m`);
});
