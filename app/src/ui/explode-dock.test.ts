import test from "node:test";
import assert from "node:assert/strict";
import { OPEN_S, explodeWords, playStep } from "./explode-dock.ts";

test("playing opens the mill at an even pace and stops at the ends", () => {
  let a = 0, seconds = 0, done = false;
  while (!done) {
    ({ a, done } = playStep(a, 1, 0.05, OPEN_S));
    seconds += 0.05;
    assert.ok(seconds < OPEN_S + 1);
  }
  assert.equal(a, 1);
  assert.ok(Math.abs(seconds - OPEN_S) <= 0.051, `${seconds}`);
  assert.deepEqual(playStep(0.01, -1, 1, 4), { a: 0, done: true });
  assert.deepEqual(playStep(0.5, 1, -1, 4), { a: 0.5, done: false }, "a clock that steps back moves nothing");
});

test("every word is there in English and Dutch", () => {
  assert.deepEqual(Object.keys(explodeWords("nl")), Object.keys(explodeWords("en")));
  for (const lang of ["en", "nl"] as const) for (const word of Object.values(explodeWords(lang))) assert.ok(word.length > 0);
});
