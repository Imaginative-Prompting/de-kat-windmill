import test from "node:test";
import assert from "node:assert/strict";
import model from "../../../blender/dimensions.json" with { type: "json" };
import spec from "../../../spec/drive.json" with { type: "json" };
import { chisels, initialDrive, kineticJ, pairs, partAngles, stepDrive, TAU } from "./drive.ts";
import type { DriveControls } from "./drive.ts";

const free: DriveControls = { brakeRope: 1, engaged: { n: false, s: false }, chopping: false };
const loaded = { ...free, engaged: { n: true, s: true }, chopping: true, grindingNm: { n: 1000, s: 2500 } };
function close(a: number, b: number, tolerance = 1e-8) { assert.ok(Math.abs(a - b) < tolerance, `${a} vs ${b}`); }

test("every carried part follows the recorded teeth and the winding cap", () => {
  const a = 456.7, yaw = -1.25, u = 65 / 32 * a + yaw;
  const parts = partAngles(a, yaw);
  close(parts.windshaft, a); close(parts["upright-shaft"], u);
  close(parts.camshaft, u * 21 / 47);
  for (const p of pairs) close(parts[`spindle-${p}`], u * 15 / 80);
  for (const [id, shaft] of Object.entries(spec.shafts)) for (const child of shaft.carries) close(parts[child], parts[id]);
});

test("each rolling disc advances the same arc length as its spindle track", () => {
  const parts = partAngles(123, -0.4);
  for (const pair of pairs) {
    const g = model.dims[`runners.${pair}`].value;
    for (const [i, track] of g.track_radii.entries()) {
      close(parts[`runner-${pair}-${i + 1}`] * g.diameter / 2, parts[`spindle-${pair}`] * track);
    }
  }
});

test("gravity brake holds the rotor while a winding cap drives the lower shafts", () => {
  let s = initialDrive();
  for (let i = 0; i < 2400; i++) s = stepDrive(s, { ...loaded, brakeRope: 0 }, 0, 1/240, 0.02).state;
  close(s.angle, 0, 1e-5); close(s.omega, 0); close(s.capYaw, 0.2);
  close(s.spindleAngle.n, (s.capYaw + s.angle * 65 / 32) * 15 / 80);
});

test("positive and reverse motion stop and hold under the gravity brake", () => {
  for (const sign of [1, -1]) {
    let s = initialDrive(sign * TAU / 10, 0, free.engaged), t = 0;
    const braked = { ...free, brakeRope: 0 };
    while (s.omega !== 0 && t < 45) {
      s = stepDrive(s, braked, sign * 1500, 1/240).state; t += 1/240;
      assert.ok(sign * s.omega >= 0);
    }
    assert.ok(t > 0.5 && t < 35, `stop in ${t}s`);
    assert.ok(s.brakeHeatJ > 1000);
    const held = stepDrive(s, braked, sign * 1500, 2).state;
    close(held.angle, s.angle); assert.ok(held.brakeHeatJ < s.brakeHeatJ);
  }
});

test("work balances across acceleration, clutch pickup, cam lifts, winding and decoupled coast", () => {
  let s = initialDrive(0.64, 0, free.engaged), clutch = 0, cam = 0, mesh = 0;
  for (let i = 0; i < 2600; i++) {
    const controls = i < 100 || i > 2200 ? free : loaded;
    const before = kineticJ(s);
    const stepped = stepDrive(s, controls, 5000, 1/240, i > 1200 && i < 1800 ? -0.02 : 0);
    const { work } = stepped;
    const output = work.bearingsJ + work.meshJ + work.rollingJ + work.grindingJ + work.choppingJ + work.brakeJ + work.clutchJ;
    close(work.windJ + work.windingJ - output, kineticJ(stepped.state) - before, 1e-8);
    if (i === 100) assert.ok(stepped.state.omega < s.omega);
    if (i > 2200) close(stepped.shafts["spindle-n"].torqueNm, 0);
    clutch += work.clutchJ; cam += work.choppingJ; mesh += work.meshJ;
    s = stepped.state;
  }
  assert.ok(clutch > 100 && cam > 100 && mesh > 100);
});

test("chopping work per turn equals the weight lifted and chisels fall after release", () => {
  const controls = { ...loaded, grindingNm: undefined };
  const samples = 100_000;
  let work = 0;
  for (let i = 0; i < samples; i++) {
    const s = initialDrive(1);
    s.angle = (i + 0.5) * TAU / (65/32 * 21/47 * samples);
    const step = stepDrive(s, controls, 4000, 1e-5);
    work += step.work.choppingJ / (step.state.angle - s.angle) * TAU / (65/32 * 21/47 * samples);
  }
  close(work, chisels.reduce((sum, c) => sum + c.camsPerRev * c.liftM * 400 * 9.81, 0), 1);
  let s = initialDrive(1.2);
  for (let i = 0; i < 1200; i++) s = stepDrive(s, controls, 7000, 1/240).state;
  assert.ok(s.chisel.every(c => c.strikes >= 1 && c.height >= 0));
});
