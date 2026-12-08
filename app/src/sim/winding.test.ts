import assert from "node:assert/strict";
import test from "node:test";
import { MillSimulation } from "./sim.ts";
import { createWind } from "./wind.ts";
import { windingGear } from "./winding.ts";

const wind = (speed10 = 0, fromDeg = 90) => createWind({ speed10, fromDeg, gusts: [], meanderDeg: 0, turbulence: 0 });

test("the rim must overcome static curb friction, then lower effort sustains sliding", () => {
  // Bracket the breakaway effort for the current wheel, hook and tail geometry.
  let lo = 0, hi = 1;
  for (let i = 0; i < 10; i++) {
    const probe = new MillSimulation({ wind: wind() });
    const effort = (lo + hi) / 2;
    probe.startWinding(1, effort);
    probe.advance(.1);
    if (probe.snapshot().winding.yawRateRadS === 0) lo = effort;
    else hi = effort;
  }
  const partial = .9 * lo;
  const m = new MillSimulation({ wind: wind() });
  m.startWinding(1, partial);
  m.advance(1);
  const still = m.snapshot().winding;
  assert.equal(still.yawRateRadS, 0);
  assert.ok(still.tensionN > 0);
  m.setWindingEffort(1);
  m.advance(1);
  const moving = m.snapshot().winding;
  assert.ok(moving.yawRateRadS > .001 && moving.yawRateRadS < .02);
  assert.ok(Math.abs(still.ropeLengthM! - moving.ropeLengthM! - moving.wheelAngleRad * windingGear.drumRadiusM) < 1e-10);
  m.setWindingEffort(partial);
  m.advance(1);
  assert.ok(m.snapshot().winding.yawRateRadS > 0);
  assert.throws(() => m.setWindingEffort(NaN), RangeError);
});

test("the short rope holds the cap until the next iron hook in either direction", () => {
  for (const sense of [1, -1] as const) {
    const m = new MillSimulation({ wind: wind() });
    m.startWinding(sense);
    m.advance(160);
    const end = m.snapshot();
    assert.equal(end.winding.phase, "rehook");
    assert.ok(end.angles.cap * sense > .01);
    m.advance(2);
    assert.equal(m.snapshot().angles.cap, end.angles.cap);
    assert.ok(m.rehookWinding());
    const reset = m.snapshot().winding;
    assert.equal(reset.hook, (end.winding.hook! + sense + windingGear.hookCount) % windingGear.hookCount);
    assert.ok(reset.ropeLengthM! > end.winding.ropeLengthM!);
    assert.equal(reset.wheelAngleRad, end.winding.wheelAngleRad);
    m.advance(1);
    assert.ok((m.snapshot().angles.cap - end.angles.cap) * sense > 0);
    m.secureCap();
    const secured = m.snapshot().angles.cap;
    m.advance(1);
    assert.equal(m.snapshot().angles.cap, secured);
  }
});

test("off-axis strip forces alter winching speed and moorings hold a secured cap", () => {
  const a = new MillSimulation({ wind: wind(9, 50) }), b = new MillSimulation({ wind: wind(9, 130) });
  for (const m of [a, b]) {
    m.advance(1);
    assert.equal(m.snapshot().angles.cap, 0);
    m.startWinding(1); m.advance(1);
  }
  const x = a.snapshot().winding, y = b.snapshot().winding;
  assert.ok(x.windMomentNm > y.windMomentNm + 500);
  assert.ok(x.yawRateRadS > y.yawRateRadS);
});

test("a compass command winds through successive hooks to the requested heading", () => {
  const m = new MillSimulation({ wind: wind() });
  m.setControls({ headingDeg: 45 });
  m.advance(240);
  const end = m.snapshot();
  assert.ok(Math.abs(Math.PI / 4 - end.angles.cap) < 1e-10);
  assert.ok(end.winding.rehooks > 0);
  assert.equal(end.winding.phase, "secured");
  assert.equal(end.winding.yawRateRadS, 0);
});
