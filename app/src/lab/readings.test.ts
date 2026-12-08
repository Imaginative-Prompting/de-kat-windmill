import assert from "node:assert/strict";
import test from "node:test";
import { Readings, cumulativePercent } from "./readings.ts";
import { WorkerMill } from "../bridge/session.ts";
import { loadWeather } from "../sim/weather.ts";

test("fine output uses actual elapsed time, preserves sieved fines and bounds the history", async () => {
  const mill = new WorkerMill({ mode: "miller" }, await loadWeather({ mode: "manual" }));
  const f = mill.frame(1, true, { computeMs: 0, droppedWallS: 0, simulatedS: 0 });
  const h = new Readings();
  for (let i = 0; i <= 300; i++) {
    f.mill.timeS = i / 4;
    f.beds.n.passingKg = i < 120 ? i / 400 : (i - 120) / 400;
    f.beds.n.baggedKg = i < 120 ? 0 : .3;
    h.append(f); assert.equal(h.append(f), false);
  }
  assert.equal(h.points.length, 241);
  assert.ok(Math.abs(h.points.at(-1)!.output - 36) < 1e-8);
  assert.deepEqual(cumulativePercent(new Float64Array([1, 2, 1])), [25, 75, 100]);
  assert.deepEqual(cumulativePercent(new Float64Array(24)), []);
});
