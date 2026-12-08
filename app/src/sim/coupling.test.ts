import assert from "node:assert/strict";
import test from "node:test";
import { GrindBed } from "./grind/index.ts";
import { MillSimulation } from "./sim.ts";
import { chalkPair } from "./drive.ts";
import { createWind } from "./wind.ts";

const wind = createWind({ speed10: 9, fromDeg: 180, turbulence: 0, meanderDeg: 0, gusts: [] });
const base = { wind, headingDeg: 180, initialRpm: 7, brakeRope: 1, engaged: { n: true, s: true } };
function fed(seed: number) {
  const bed = new GrindBed("chalk", seed);
  for (let i = 0; i < 4; i++) bed.feed(5);
  return bed;
}
test("each engaged spindle pays the exact work absorbed by its batch, including sector crossings and braking", () => {
  const n = fed(13), s = fed(82);
  const before = n.snapshot();
  const m = new MillSimulation({ ...base, beds: { n, s } });
  assert.deepEqual(n.snapshot(), before);
  const empty = new MillSimulation(base);
  m.advance(30); empty.advance(30);
  let snap = m.snapshot();
  assert.ok(snap.rpm < empty.snapshot().rpm);
  assert.ok(snap.bedWorkJ.n > 100 && snap.bedWorkJ.s > 100);
  assert.ok(snap.bedStressEvents.n > 0 && snap.bedStressEvents.s > 0);
  const closed = () => {
    const { bedWorkJ, work: w, initialKineticJ, kineticJ } = m.snapshot();
    assert.ok(Math.abs(w.grindingJ - bedWorkJ.n - bedWorkJ.s) < 1e-5,
      `drive ${w.grindingJ} J, beds ${bedWorkJ.n + bedWorkJ.s} J`);
    assert.ok(Math.abs(w.windJ + w.windingJ - w.choppingJ - w.rollingJ - w.bearingsJ - w.grindingJ -
      w.brakeJ - w.meshJ - w.clutchJ - kineticJ + initialKineticJ) < 1e-5);
  };
  closed();
  m.setControls({ engaged: { n: true, s: false } });
  const out = s.snapshot(), paid = snap.bedWorkJ.s;
  m.advance(15);
  assert.deepEqual(s.snapshot(), out); assert.equal(m.snapshot().bedWorkJ.s, paid);
  m.setControls({ engaged: base.engaged, brakeRope: 0, wind: createWind({ speed10: 3, fromDeg: 180 }) });
  m.advance(30); snap = m.snapshot();
  assert.equal(snap.rpm, 0); closed();
  const held = n.snapshot(); m.advance(1); assert.deepEqual(n.snapshot(), held);
  assert.ok(n.clear(75e-6).productKg > 0);
});

test("native charge works in reverse and remains deterministic under different frame cadences", () => {
  function run(frames: number[]) {
    const bed = fed(8);
    const m = new MillSimulation({ ...base, initialRpm: 0, headingDeg: 0,
      engaged: { n: chalkPair === "n", s: chalkPair === "s" }, beds: { [chalkPair]: bed } });
    for (const sec of frames) m.advance(sec);
    return m.snapshot();
  }
  const a = run([60]), b = run(Array(60).fill(1));
  assert.deepEqual(a, b);
  assert.ok(a.rpm < 0 && a.bedWorkJ[chalkPair] > 0);
  assert.ok(Math.abs(a.work.grindingJ - a.bedWorkJ[chalkPair]) < 1e-5);
  const bed = fed(3);
  assert.throws(() => new MillSimulation({ ...base, beds: { n: bed, s: bed } }), RangeError);
});
