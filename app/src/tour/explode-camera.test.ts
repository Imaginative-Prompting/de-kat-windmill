import test from "node:test";
import assert from "node:assert/strict";
import { PerspectiveCamera, Quaternion, Vector3 } from "three";
import { ExplodeCamera, explodeFitPoints } from "./explode-camera.ts";
import { placeOf } from "../render/explode-plan.ts";

const SOUTH_BY_WEST: [number, number, number] = [-0.18, -0.95, 0.26]; // the windshaft tilts up

function rig(aspect: number) {
  let a = 0;
  const camera = new ExplodeCamera({ amount: () => a, windshaft: () => SOUTH_BY_WEST, aspect: () => aspect });
  camera.enter(null, true);
  const open = (v: number) => { a = v; camera.update(1 / 60); };
  const worst = (isOpen: boolean) => {
    const three = new PerspectiveCamera();
    camera.apply(three, aspect);
    three.aspect = aspect;
    three.updateProjectionMatrix();
    three.updateMatrixWorld();
    let x = 0, top = -1, bottom = 1;
    for (const p of explodeFitPoints(SOUTH_BY_WEST, isOpen)) {
      const q = p.clone().project(three);
      x = Math.max(x, Math.abs(q.x));
      top = Math.max(top, q.y);
      bottom = Math.min(bottom, q.y);
    }
    return { x, top, bottom };
  };
  /** The highest the sails' sweep reaches on screen where it is at this amount (NDC: 1 is the top edge). */
  const sailsTop = (v: number) => {
    open(v);
    const three = new PerspectiveCamera();
    camera.apply(three, aspect);
    three.aspect = aspect;
    three.updateProjectionMatrix();
    three.updateMatrixWorld();
    const moved = placeOf("sails", v, { windshaft: SOUTH_BY_WEST });
    return Math.max(...explodeFitPoints(SOUTH_BY_WEST, false).slice(0, 12).map((p) => p.applyMatrix4(moved).project(three).y));
  };
  return { camera, open, worst, sailsTop };
}

for (const [name, aspect] of [["a phone held upright", 390 / 844], ["a phone on its side", 844 / 390], ["a wide screen", 16 / 9]] as const) {
  test(`${name}: the mill is in frame closed and fully open, clear of the chips and the dock`, () => {
    const { open, worst } = rig(aspect);
    for (const isOpen of [false, true]) {
      open(isOpen ? 1 : 0);
      const w = worst(isOpen);
      assert.ok(w.x <= 1.001, `${isOpen ? "open" : "closed"} sides ${w.x}`);
      assert.ok(w.top <= 0.83 && w.bottom >= -0.77, `${isOpen ? "open" : "closed"} top ${w.top} bottom ${w.bottom}`);
    }
  });
}

test("a phone held upright: the sails stay under the chips all the way open", () => {
  const { sailsTop } = rig(390 / 844);
  for (let i = 0; i <= 50; i++) {
    const top = sailsTop(i / 50);
    assert.ok(top <= 0.84, `a ${i / 50}: ${top.toFixed(3)}`); // the title chip ends at 0.86
  }
});

test("it backs off as the mill opens and comes back as it closes", () => {
  const { camera, open } = rig(390 / 844);
  const closed = camera.radius.value, y = camera.centre.y;
  open(1);
  assert.ok(camera.radius.value > closed * 1.2, `${closed} → ${camera.radius.value}`);
  assert.ok(camera.centre.y > y);
  open(0);
  assert.ok(Math.abs(camera.radius.value - closed) < 1e-6);
  assert.ok(Math.abs(camera.centre.y - y) < 1e-6);
});

test("the visitor's zoom stays, as a ratio, while the amount changes", () => {
  const { camera, open } = rig(16 / 9);
  const closed = camera.radius.value;
  open(1);
  const opened = camera.radius.value;
  open(0);
  camera.zoom(0.7);
  for (let i = 0; i < 120; i++) camera.update(1 / 60);
  const mine = camera.radius.value / closed;
  open(1);
  assert.ok(Math.abs(camera.radius.value / opened - mine) < 1e-6, `${camera.radius.value / opened} vs ${mine}`);
});

test("it enters looking into the gap, whichever side the visitor came from", () => {
  const { camera } = rig(16 / 9);
  const from = { position: new Vector3(30, 5, -30), quaternion: new Quaternion(), fov: 60 };
  camera.enter(from, true);
  const p = camera.pose().position;
  // Compass 215°: south-west of the mill (three: −x west, +z south).
  assert.ok(p.x < 0 && p.z > 0, p.toArray().join(", "));
  assert.ok(Math.abs((Math.atan2(p.x, -p.z) * 180) / Math.PI + 360 - 215) < 1);
});
