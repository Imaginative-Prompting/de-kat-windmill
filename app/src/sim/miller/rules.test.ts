import assert from "node:assert/strict";
import test from "node:test";
import { clothForWind, desiredLoad, reefIndex, turn, windTarget } from "./rules.ts";

test("mean wind selects loose running, the open pair and the chisels before the near gale stop", () => {
  assert.deepEqual([.1, 3.0, 3.1, 7.9, 8, 10.8, 13.8, 13.9, 17.2].map(desiredLoad),
    ["sheltered", "loose", "chalk", "chalk", "all-in", "all-in", "all-in", "storm", "storm"]);
});

test("the six progressively reefed settings and the bare state are ordered", () => {
  const cloth = [4, 7, 9, 10.5, 12, 13].map(clothForWind);
  assert.deepEqual(cloth, ["vol", "duikertje", "lange halve", "halve", "hoge lijn", "stormeindje"]);
  assert.deepEqual([...cloth, "bare" as const].map(reefIndex), [0, 1, 2, 3, 4, 5, 6]);
});

test("pre-winding follows the shorter compass arc and leaves both forecast bearings ahead", () => {
  const target = windTarget(350, [{ fromDeg: 110, speed10: 6, gust10: 7 }]);
  assert.equal(target.headingDeg, 50); assert.ok(target.bigTurn);
  assert.equal(turn(350, target.headingDeg), 60); assert.equal(turn(110, target.headingDeg), -60);
  assert.equal(windTarget(359, [{ fromDeg: 2, speed10: 6, gust10: 6 }]).headingDeg, 359);
});
