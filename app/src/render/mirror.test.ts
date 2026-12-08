// node --test src/render/mirror.test.ts : what the water reflects of the mill (release 10: the whole box, not its centre).
import { test } from "node:test";
import assert from "node:assert/strict";
import { Box3, Vector3 } from "three";
import { Mirror } from "./mirror.ts";

const interior = { centre: new Vector3(0, 0, 0), radius: 4.45, boxRadius: 4.05, topY: 6.7 };
const box = (x0: number, x1: number, y0: number, y1: number, z0 = -0.2, z1 = 0.2) => new Box3(new Vector3(x0, y0, z0), new Vector3(x1, y1, z1));

test("interior means the whole box inside the shell, under the stage; a piece reaching past the wall is outside, alone or merged", () => {
  assert.equal(Mirror.interior(box(-1, 1, 0.5, 2), interior, "box"), true, "a runner frame in the middle");
  // A stage strut from 3.6 m out to 5.5 m, under the stage: its centre (4.55) is inside the old radius only just, and
  // its whole box is not inside: the old rule dropped it from the reflection when it was drawn alone.
  const strut = box(3.6, 5.5, 3, 6.5);
  assert.equal(Mirror.interior(strut, interior, "box"), false);
  assert.equal(Mirror.interior(box(3.0, 4.4, 3, 6.5), interior, "centre"), true, "the old rule: centre 3.7 inside → interior");
  assert.equal(Mirror.interior(box(3.0, 4.4, 3, 6.5), interior, "box"), false, "the new: its corner at 4.4 is past 4.05 → outside");
  assert.equal(Mirror.interior(box(-1, 1, 0.5, 7), interior, "box"), false, "anything reaching the stage is outside");
});
