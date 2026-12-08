import assert from "node:assert/strict";
import test from "node:test";
import { interpolatePose, PoseBuffer } from "./interpolate.ts";
import { WorkerMill } from "./session.ts";
import { loadWeather } from "../sim/weather.ts";

test("signed unwrapped angles cross complete turns and chisels interpolate by GLB id", () => {
  const a = { timeS: 2, rpm: -4, angles: { windshaft: -7, cap: 3.1 }, chisel: [{ id: "a", height: .1 }, { id: "b", height: .3 }] };
  const b = { timeS: 4, rpm: -6, angles: { windshaft: -15, cap: 3.3 }, chisel: [{ id: "b", height: .1 }, { id: "a", height: .3 }] };
  const mid = interpolatePose(a, b, 3);
  assert.equal(mid.rpm, -5); assert.equal(mid.angles.windshaft, -11);
  assert.deepEqual(mid.chiselHeightM, { b: .2, a: .2 });
  assert.ok(Math.abs(mid.angles.cap - 3.2) < 1e-10);
  assert.deepEqual(interpolatePose(a, b, -1).angles, a.angles);
  assert.deepEqual(interpolatePose(a, b, 8).angles, b.angles);
});

test("the display clock holds at either endpoint and resets on pause, resume or a missed publication", async () => {
  const s = new WorkerMill({ mode: "miller", mill: { initialRpm: 6, brakeRope: 1 } }, await loadWeather({ mode: "manual" }));
  const timing = { simulatedS: 0, computeMs: 0, droppedWallS: 0 };
  const read = (sequence: number, paused = false) => s.frame(sequence, paused, timing);
  const buffer = new PoseBuffer();
  assert.equal(buffer.sample(100), null);
  const a = read(1); buffer.push(a, 100);
  s.advance(8);
  const b = read(2); buffer.push(b, 133);
  assert.equal(buffer.push(a, 134), false);
  assert.equal(buffer.sample(133)!.angles.windshaft, a.mill.angles.windshaft);
  assert.ok(Math.abs(buffer.sample(133 + 50/3)!.angles.windshaft -
    (a.mill.angles.windshaft + b.mill.angles.windshaft) / 2) < 1e-12);
  assert.equal(buffer.sample(999)!.angles.windshaft, b.mill.angles.windshaft);
  s.advance(8); const stopped = read(3, true); buffer.push(stopped, 1000);
  assert.equal(buffer.sample(1000)!.timeS, stopped.mill.timeS);
  buffer.push(read(4), 1500);
  assert.equal(buffer.sample(1500)!.timeS, stopped.mill.timeS);
  s.advance(16); const skipped = read(6); buffer.push(skipped, 1567);
  assert.equal(buffer.sample(1567)!.timeS, skipped.mill.timeS);
});
