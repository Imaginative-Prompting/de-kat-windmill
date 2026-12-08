import { test } from "node:test";
import assert from "node:assert/strict";
import { contacts, millParameters } from "./parameters.ts";
import { MillSimulation } from "../sim/sim.ts";
import { createWind } from "../sim/wind.ts";

const trial = () => new MillSimulation({ wind: createWind({ speed10: 7, fromDeg: 90, turbulence: 0 }),
  engaged: { n: true, s: true }, brakeRope: 1, initialRpm: 6 });
const tau = 2 * Math.PI;

test("counts the four passes and every mesh at the spec rate, in both directions", () => {
  for (const direction of [-1, 1]) {
    const before = trial().snapshot(), after = structuredClone(before);
    const totals = { sail: 0, cap: 0, gearN: 0, gearS: 0, cam: 0, chisel: 0 };
    for (let i = 1; i <= 600; i++) {
      after.timeS = i / 60;
      after.angles.windshaft = direction * tau * i / 600;
      after.angles["upright-shaft"] = after.angles.windshaft * 65 / 32;
      for (const s of ["spindle-n", "spindle-s"]) after.angles[s] = after.angles["upright-shaft"] * 15 / 80;
      for (const hit of contacts(before, after)) {
        assert.ok(hit.fraction > 0 && hit.fraction <= 1);
        totals[hit.machine]++;
      }
      Object.assign(before, structuredClone(after));
    }
    assert.deepEqual(totals, { sail: 4, cap: 65, gearN: 30, gearS: 30, cam: 42, chisel: 0 });
  }
});

test("wind follows gusts, stones follow each load, and a disengaged wheel coasts without teeth", () => {
  const old = trial().snapshot(), t = structuredClone(old);
  t.timeS += .1; t.hubWind.speed += 2;
  t.shafts["spindle-n"].torqueNm = 0; t.angles["spindle-n"] += .2;
  t.shafts["spindle-s"].torqueNm = 8000; t.shafts["spindle-s"].omega = t.shafts["spindle-n"].omega;
  const p = millParameters(old, t), q = millParameters(old, old);
  assert.ok(p.windGain > q.windGain && p.windCutoff > q.windCutoff);
  assert.ok(p.n.gain > 0 && p.s.gain > p.n.gain);
  assert.equal(contacts(old, t).filter(c => c.machine === "gearN").length, 0);
  t.shafts["spindle-s"].omega = 0;
  assert.equal(millParameters(old, t).s.gain, 0);
});

test("uses actual brake work and individual impact counters, drops historical events on resume", () => {
  const sim = trial();
  const old = sim.snapshot();
  sim.setControls({ brakeRope: 0 });
  sim.advance(.1);
  const t = sim.snapshot();
  assert.ok(millParameters(old, t).brakeW > 0);
  t.chisel[1].strikes += 2;
  assert.equal(contacts(old, t).filter(c => c.machine === "chisel" && c.index === 1).length, 2);
  assert.deepEqual(contacts(t, t), []);
  assert.deepEqual(contacts(t, old), []);
  t.timeS += 3;
  assert.deepEqual(contacts(old, t), []);
  sim.advance(25);
  const stopped = sim.snapshot(); sim.advance(.1);
  assert.equal(millParameters(stopped, sim.snapshot()).brakeGain, 0);
});
