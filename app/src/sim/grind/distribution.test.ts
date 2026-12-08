import assert from "node:assert/strict";
import test from "node:test";
import { blendColour, breakageProbability, classCount, diametersM, feedClass, massKg, passingKg, stressEvent } from "./distribution.ts";
import { materials } from "./materials.ts";

const chalk = materials.chalk;

test("one-particle threshold scales inversely with size; independent passes compound", () => {
  const size = .001, threshold = chalk.xWmin / size;
  assert.equal(breakageProbability(size, threshold, chalk), 0);
  assert.equal(breakageProbability(size / 2, threshold * 2, chalk), 0);
  const bins = new Float64Array(classCount), i = feedClass(size);
  bins[i] = 1;
  const p = breakageProbability(diametersM[i], 100, chalk);
  assert.ok(p > 0 && p < 1);
  for (let pass = 1; pass <= 8; pass++) {
    stressEvent(bins, 100, chalk);
    assert.ok(Math.abs(bins[i] - (1 - p) ** pass) < 1e-14);
  }
});

test("a single event has a normalized fragment spectrum with no second break in that pass", () => {
  const bins = new Float64Array(classCount);
  bins[classCount - 1] = 2;
  assert.equal(stressEvent(bins, 1e12, chalk), 2);
  assert.equal(bins[classCount - 1], 0);
  assert.ok(Math.abs(bins[classCount - 2] - 2 * (1 - diametersM[0] / diametersM[1])) < 1e-14);
  assert.ok(Math.abs(massKg(bins) - 2) < 1e-14);
  assert.ok(bins[0] > 0);
  const before = bins.slice();
  for (let k = 0; k < 500; k++) stressEvent(bins, 1000, chalk);
  for (const mesh of diametersM) assert.ok(passingKg(bins, mesh) >= passingKg(before, mesh) - 1e-13);
  assert.ok(Math.abs(massKg(bins) - 2) < 1e-13);
});

test("pure size classes recover their dry colour; empty bed has no colour", () => {
  const bins = new Float64Array(classCount);
  const lapis = materials["lapis-lazuli"];
  assert.equal(blendColour(bins, lapis), null);
  bins[0] = 3;
  assert.deepEqual(blendColour(bins, lapis), lapis.colour[2]);
  bins[0] = 0; bins[classCount - 1] = 3;
  assert.deepEqual(blendColour(bins, lapis), lapis.colour[0]);
});
