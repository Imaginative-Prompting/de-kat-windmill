import assert from "node:assert/strict";
import test from "node:test";
import { yawToHeading } from "../kinematics.ts";
import { chalkPair } from "../drive.ts";
import { hubHeightM } from "../sails.ts";
import { MillSimulation } from "../sim.ts";
import { morningWeather } from "../weather.ts";
import { createWind, logProfile } from "../wind.ts";
import type { Gust } from "../wind.ts";
import { TourMiller } from "./index.ts";
import type { MillerWeather } from "./index.ts";
import { turn } from "./rules.ts";
/** The open chalk pair and the Red Room's (pairs.room): the tests follow the layout. */
const C = chalkPair, R = chalkPair === "n" ? "s" : "n";

function steady(speed10: number, fromDeg = 90, gusts: Gust[] = []): MillerWeather {
  return { wind: createWind({ speed10, fromDeg, turbulence: 0, meanderDeg: 0, gusts }),
    referenceAt: () => ({ speed10, fromDeg, gust10: speed10 }) };
}
function tour(weather: MillerWeather) {
  const mill = new MillSimulation({ wind: weather.wind, headingDeg: weather.referenceAt(0).fromDeg });
  return new TourMiller(mill, weather);
}

test("Bft 4 starts loose then picks up chalk, Bft 5 changes all four sails at the stage and lands chisel strikes", () => {
  const t = tour(steady(6));
  assert.equal(t.decision.action, "starting");
  t.advance(60);
  assert.equal(t.decision.action, "chalk");
  assert.deepEqual(t.decision.engaged, { n: chalkPair === "n", s: chalkPair === "s" });
  t.setWeather(steady(9));
  const changed = new Set<number>();
  // Check each change against the last stopped physical sail. Sampling at the decision period
  // keeps an accepted setCloth and the later move onto the next sail separate.
  let previous = t.mill.snapshot();
  for (let i = 0; i < 460; i++) {
    t.advance(.5);
    const next = t.mill.snapshot();
    for (let b = 0; b < 4; b++) if (previous.cloth[b] !== next.cloth[b]) {
      changed.add(b + 1);
      assert.equal(previous.rpm, 0); assert.equal(previous.stage.bottomSail, b + 1);
    }
    previous = next;
  }
  assert.equal(changed.size, 4);
  assert.deepEqual(previous.cloth, Array(4).fill("lange halve"));
  assert.equal(t.decision.action, "all-in"); assert.deepEqual(t.decision.engaged, { n: C === "n", s: C === "s" });
  assert.ok(previous.chisel.every(c => c.strikes > 0));
});

test("two-hour morning replay keeps the cap windward and its load follows the recorded mean", () => {
  const w = morningWeather(), t = tour(w);
  let maxError = 0, workingSamples = 0;
  for (let k = 0; k < 1440; k++) {
    t.advance(5);
    const s = t.mill.snapshot();
    assert.equal(s.windFromBehind, false);
    maxError = Math.max(maxError, Math.abs(turn(yawToHeading(s.angles.cap), s.hubWind.fromDeg)));
    assert.equal(t.decision.engaged[R], false);
    if (t.decision.engaged[C]) workingSamples++;
  }
  assert.ok(workingSamples > 0.9 * 1440);
  assert.ok(maxError < 12, `maximum direction error ${maxError}°`);
});

test("a forecast severe gust gives enough time to furl all four sails and stop before gale speed", () => {
  const w = steady(6, 90, [{ start: 240, duration: 60, deltaMps: 13 }]);
  w.referenceAt = t => ({ speed10: 6, fromDeg: 90, gust10: t >= 240 && t <= 300 ? 19 : 6 });
  const t = tour(w);
  let firstBrake = Infinity, peak = 0;
  for (let i = 0; i < 340; i++) {
    t.advance(1);
    const s = t.mill.snapshot(), speed10 = s.hubWind.speed / logProfile(hubHeightM);
    if (t.decision.action === "storm") firstBrake = Math.min(firstBrake, s.timeS);
    if (speed10 >= 17.2) {
      assert.deepEqual(s.cloth, ["bare","bare","bare","bare"]);
      assert.equal(s.rpm, 0); assert.equal(t.decision.brakeRope, 0); assert.equal(s.stage.indexing, false);
    }
    peak = Math.max(peak, speed10);
  }
  assert.ok(firstBrake < 90 && peak > 18);
});

test("an unforecast gust applies the brake on its rising edge and keeps the coupled load while braking", () => {
  const t = tour(steady(6, 90, [{ start: 90, duration: 60, deltaMps: 13 }]));
  let firstBrakeSpeed = Infinity, peak = 0;
  for (let i = 0; i < 145; i++) {
    t.advance(1); const s = t.mill.snapshot();
    const speed10 = s.hubWind.speed / logProfile(hubHeightM);
    if (t.decision.action === "storm" && firstBrakeSpeed === Infinity) {
      firstBrakeSpeed = speed10;
      assert.ok(t.decision.engaged[chalkPair]);
    }
    if (speed10 >= 17.2) assert.equal(t.decision.brakeRope, 0);
    peak = Math.max(peak, speed10);
  }
  assert.ok(firstBrakeSpeed < 13.9 && peak > 18);
});

test("the winch prepositions for a forecast 120-degree wind shift across north", () => {
  const ref = (seconds: number) => ({ fromDeg: seconds < 240 ? 350 : 110, speed10: 6, gust10: 6 });
  const w = { referenceAt: ref, wind: { sample(t: number) {
    const { fromDeg } = ref(t), a = fromDeg * Math.PI / 180;
    return { fromDeg, speed: 6, east: -6 * Math.sin(a), north: -6 * Math.cos(a) };
  } } };
  const t = tour(w);
  for (let i = 0; i < 500; i++) {
    t.advance(1);
    const s = t.mill.snapshot();
    assert.equal(s.windFromBehind, false, `at ${s.timeS}s`);
    if (s.timeS === 240) assert.equal(t.decision.brakeRope, 0);
  }
  assert.equal(t.decision.action, "chalk");
  assert.ok(Math.abs(turn(yawToHeading(t.mill.snapshot().angles.cap), 110)) < 3);
});

test("an abrupt manual rear wind cancels stage indexing, brakes and aims the cap into the new wind", () => {
  const t = tour(steady(9)); t.advance(4);
  assert.ok(t.mill.snapshot().stage.indexing);
  t.setWeather(steady(9, 270));
  assert.ok(t.mill.snapshot().windFromBehind);
  assert.equal(t.decision.action, "winding"); assert.equal(t.decision.brakeRope, 0);
  assert.equal(t.mill.snapshot().stage.indexing, false); assert.equal(t.decision.headingDeg, 270);
});

test("frame partitions drive identical mechanical, stage and miller decisions", () => {
  const a = tour(steady(9)), b = tour(steady(9));
  a.advance(61);
  for (let i = 0; i < 61 * 59; i++) b.advance(1 / 59);
  assert.deepEqual(a.mill.snapshot(), b.mill.snapshot()); assert.deepEqual(a.decision, b.decision);
});

test("Bft 6 reefs the accessible sail before creep indexing and adds cloth when the load stalls", () => {
  const t = tour(steady(12.9));
  assert.deepEqual(t.mill.snapshot().cloth, ["vol", "vol", "stormeindje", "vol"]);
  let stormRigged = false, crept = false;
  // 600 s: the miller lets the storm-rigged sails come up to speed (they plateau near 5 rpm) before the stones go in (release 13).
  for (let i = 0; i < 600; i++) {
    t.advance(1);
    const s = t.mill.snapshot();
    if (s.stage.indexing && s.stage.mode === "creep") crept = true;
    if (s.cloth.every(setting => setting === "stormeindje")) stormRigged = true;
    assert.ok(!s.windFromBehind);
  }
  assert.ok(crept && stormRigged);
  const s = t.mill.snapshot();
  assert.deepEqual(s.cloth, Array(4).fill("hoge lijn")); assert.equal(t.decision.action, "all-in");
  assert.ok(s.rpm > 2 && s.chisel.every(c => c.strikes > 0));
});
