import assert from "node:assert/strict";
import test from "node:test";
import spec from "../../../spec/drive.json" with { type: "json" };
import { initialDrive, kineticJ, stepDrive, TAU } from "./drive.ts";
import { MillSimulation } from "./sim.ts";
import { createWind } from "./wind.ts";

const wind = (fromDeg: number) => createWind({ speed10: 7, fromDeg, gusts: [], turbulence: 0, meanderDeg: 0 });
const pitch = TAU / spec.wheels["brake-wheel"].teeth;

test("the weighted lever falls on release unless its hook carries the weight", () => {
  const m = new MillSimulation({ wind: wind(90) });
  assert.ok(!m.hookBrakeRope() && !m.unhookBrakeRope());
  m.liftBrakeRope(.5);
  assert.ok(!m.hookBrakeRope());
  m.releaseBrakeRope();
  assert.equal(m.snapshot().brake.lift, 0);
  m.liftBrakeRope();
  assert.ok(m.hookBrakeRope());
  m.releaseBrakeRope();
  assert.equal(m.snapshot().brake.handLift, 0);
  assert.ok(m.snapshot().brake.hooked && m.snapshot().brake.lift === 1);
  m.advance(5);
  assert.ok(m.snapshot().rpm > 0 && !m.unhookBrakeRope());
  m.liftBrakeRope();
  assert.ok(m.unhookBrakeRope());
  assert.equal(m.snapshot().brake.lift, 1);
  m.releaseBrakeRope(); m.advance(15);
  assert.equal(m.snapshot().rpm, 0);
  assert.ok(m.snapshot().brakeHeatJ > 0);
});

test("seat the pal only at standstill; it supports rear wind with the brake clear and passes forward motion", () => {
  const m = new MillSimulation({ wind: wind(270) });
  assert.ok(m.setPawl(true));
  m.liftBrakeRope(); m.hookBrakeRope(); m.releaseBrakeRope(); m.advance(10);
  const held = m.snapshot();
  assert.ok(held.brake.pawl && held.brake.pawlReactionNm > 0);
  assert.equal(held.angles.windshaft, 0);
  assert.equal(held.work.pawlJ, 0);
  assert.equal(held.brakeHeatJ, 0);
  m.setControls({ wind: wind(90) }); m.advance(5);
  assert.ok(m.snapshot().rpm > 0);
  assert.equal(m.snapshot().brake.pawlReactionNm, 0);
  assert.ok(m.setPawl(false));
  assert.ok(!m.setControls({ pawl: true }));
  assert.ok(!m.snapshot().brake.pawl);
  assert.throws(() => new MillSimulation({ wind: wind(90), pawl: true, initialRpm: 1 }));
  m.setControls({ brakeRope: 0 }); m.advance(10);
  m.setControls({ wind: wind(270), brakeRope: 1 }); m.advance(5);
  assert.ok(m.snapshot().rpm < 0);
});

test("backlash ends on the previous physical tooth and the impact closes the loaded drive energy ledger", () => {
  for (const capRate of [0, .002]) {
    const controls = { pawl: true, brakeRope: 1, engaged: { n: true, s: true }, chopping: false };
    let s = initialDrive(0, 0, controls.engaged);
    const tooth = -3 * pitch;
    s.angle = tooth + pitch * .6;
    let heat = 0, loss = 0;
    for (let i = 0; i < 480; i++) {
      const next = stepDrive(s, controls, -24000, 1/240, capRate);
      const w = next.work;
      const net = w.windJ + w.windingJ - w.bearingsJ - w.meshJ - w.rollingJ - w.choppingJ -
        w.grindingJ - w.clutchJ - w.brakeJ - w.pawlJ;
      assert.ok(Math.abs(net - kineticJ(next.state) + kineticJ(s)) < 1e-7);
      assert.ok(next.state.angle >= tooth - 1e-12);
      s = next.state;
      loss += w.pawlJ; heat += w.brakeJ;
    }
    assert.equal(s.angle, tooth);
    assert.equal(s.omega, 0);
    assert.ok(loss > 100 && heat === 0);
    const loaded = stepDrive(s, controls, -24000, 1/240, capRate);
    assert.ok(loaded.pawlNm > 20000 && loaded.work.pawlJ === 0);
  }
});
