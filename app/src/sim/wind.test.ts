import test from "node:test";
import assert from "node:assert/strict";
import { createWind, intensity, logProfile } from "./wind.ts";
const steady = { speed10: 7, fromDeg: 90, turbulence: 0, meanderDeg: 0, gusts: [], shadow: false };

test("10 m reference, east wind, ground cutoff and log shear", () => {
  const { sample } = createWind(steady);
  assert.equal(sample(0, 0, 0, 10).speed, 7);
  assert.equal(sample(0, 0, 0, 10).east, -7);
  assert.ok(Math.abs(sample(0, 0, 0, 10).north) < 1e-12);
  assert.equal(sample(0, 0, 0, 0).speed, 0);
  assert.equal(sample(0, 0, 0, 20).speed, 7 * logProfile(20));
  assert.ok(logProfile(20) > 1);
  assert.throws(() => createWind({ ...steady, roughnessM: 10 }), RangeError);
});

test("seeded wind is reproducible at arbitrary space-time queries and drifts downwind", () => {
  const a = createWind({ speed10: 8, fromDeg: 90, seed: 52, shadow: false });
  const b = createWind({ speed10: 8, fromDeg: 90, seed: 52, shadow: false });
  const c = createWind({ speed10: 8, fromDeg: 90, seed: 53, shadow: false });
  for (const t of [45, -20.2, 3, 500, 100.25, 3]) {
    assert.deepEqual(a.sample(t, 2, -1, 15), b.sample(t, 2, -1, 15));
    assert.notEqual(a.sample(t, 2, -1, 15).speed, c.sample(t, 2, -1, 15).speed);
    assert.deepEqual(a.sample(t, 0, 0, 10), a.sample(t + 1, -8, 0, 10));
  }
});

test("the Kaimal series has the specified mean, intensity and low-frequency energy", () => {
  const { sample } = createWind({ ...steady, turbulence: 1 });
  let sum = 0, square = 0, increment = 0, previous = sample(-0.25, 0, 0, 10).speed;
  for (let i = 0; i < 4096; i++) {
    const v = sample(i / 4, 0, 0, 10).speed;
    sum += v; square += (v - 7) ** 2; increment += (v - previous) ** 2; previous = v;
  }
  assert.ok(Math.abs(sum / 4096 - 7) < .002);
  assert.ok(Math.abs(Math.sqrt(square / 4096) / 7 - intensity(7)) < .002);
  assert.ok(increment < 0.3 * square);
});

test("specified gusts and octagon shadow have bounded spatial and temporal extent", () => {
  const gust = createWind({ ...steady, gusts: [{ start: 4, duration: 8, deltaMps: 3 }] });
  assert.deepEqual([4, 8, 12].map(t => gust.sample(t, 0, 0, 10).speed), [7, 10, 7]);
  const wind = createWind({ ...steady, shadow: true });
  assert.ok(wind.sample(1, 4, 0, 10).speed < 0.8 * wind.sample(1, 4, 9, 10).speed);
  assert.equal(wind.sample(1, 4, 0, 25).speed, 7 * logProfile(25));
  assert.equal(createWind({ speed10: 0, fromDeg: 225 }).sample(1, 2, 3, 20).speed, 0);
});
