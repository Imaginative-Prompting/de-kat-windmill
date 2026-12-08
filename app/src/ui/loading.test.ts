// node --test src/ui/loading.test.ts : the loading screen's bar (release 8).
import { test } from "node:test";
import assert from "node:assert/strict";
import { LoadProgress, megabytes } from "./loading.ts";

test("the bar is each stage's share times its progress, and only moves forward", () => {
  const p = new LoadProgress([{ id: "model", weight: 25 }, { id: "data", weight: 65 }, { id: "warm", weight: 10 }]);
  assert.equal(p.value, 0);
  assert.equal(p.set("model", 1.75e6, 3.5e6), 0.125);
  assert.equal(p.set("model", 3.5e6, 3.5e6), 0.25);
  // A stage's total that grows (the opening track's plan lands, more maps to fetch) can't pull the bar back.
  assert.ok(Math.abs(p.set("data", 10, 20) - (0.25 + 0.325)) < 1e-9);
  assert.ok(Math.abs(p.set("data", 10, 40) - 0.575) < 1e-9, "held, not 0.4125");
  assert.ok(Math.abs(p.set("data", 40, 40) - 0.9) < 1e-9);
  // The warm pass still moves it, view by view, to the end.
  assert.ok(Math.abs(p.set("warm", 6, 12) - 0.95) < 1e-9);
  assert.equal(p.set("warm", 12, 12), 1);
  // A total of 0 is "not started", not done.
  assert.equal(new LoadProgress([{ id: "a", weight: 1 }]).set("a", 0, 0), 0);
});

test("bytes as the screen says them", () => {
  assert.equal(megabytes(2.1e6, 3.5e6), "2.1 of 3.5 MB");
  assert.equal(megabytes(12.34e6, 140.2e6), "12 of 140 MB");
});
