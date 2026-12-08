// node --test src/render/eye.test.ts : the eye adapts to the room it stands in, never to where it looks, and eases.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Vector3 } from "three";
import { Adaptation, EYE_TAU, ease, roomAt, roomsFrom } from "./eye.ts";
import { libraryBakeTint, libraryBakeTintOut } from "./library.ts";
import { lumaOf, whiteBalance } from "./white-balance.ts";

const rooms = roomsFrom([
  { id: "stage-exterior", outdoors: true, bounds_min: [-11.5, 6.8, -11.5], bounds_max: [11.5, 27.5, 11.5], exposure_scale: 1.32, calibration_rgb: [1.05, 1.02, 0.96] },
  { id: "runners-n", bounds_min: [-1.25, 0, 0.2], bounds_max: [2.75, 3.15, 3.65], exposure_scale: 2.0 },
  { id: "ground-floor-rest", bounds_min: [-4.6, 0, -0.25], bounds_max: [-0.6, 3.05, 3.0], exposure_scale: 4.05 },
  { id: "drive-floor", bounds_min: [-3.6, 5.45, -3.6], bounds_max: [3.6, 8.6, 3.6], exposure_scale: 0.96 },
]);

test("the room is where the eye stands: outdoors when not enclosed, else the smallest room holding it, else the nearest", () => {
  assert.equal(roomAt(rooms, new Vector3(0, 7.5, 0), false)?.id, "stage-exterior", "on the stage (not enclosed), even inside the drive floor's box");
  assert.equal(roomAt(rooms, new Vector3(0, 7.5, 0), true)?.id, "drive-floor");
  assert.equal(roomAt(rooms, new Vector3(1, 1.5, 1), true)?.id, "runners-n");
  assert.equal(roomAt(rooms, new Vector3(-2, 1.5, 1), true)?.id, "ground-floor-rest");
  assert.equal(roomAt(rooms, new Vector3(0, 4.5, 0), true)?.id, "drive-floor", "between floors: the nearest room (1 m below the drive floor)");
});

test("the eye eases in log light: ~95% in 3 time constants, a halving as fast as a doubling, never past the target", () => {
  const steps = (from: number, to: number, seconds: number) => { let v = from; for (let t = 0; t < seconds; t += 1 / 60) v = ease(v, to, 1 - Math.exp(-(1 / 60) / EYE_TAU)); return v; };
  const up = steps(1, 4, 3 * EYE_TAU), down = steps(4, 1, 3 * EYE_TAU);
  assert.ok(Math.log(up / 1) / Math.log(4) > 0.94 && up < 4, `up ${up}`);
  assert.ok(Math.abs(Math.log(up / 1) + Math.log(down / 4)) < 1e-9, "symmetric in log light");
  assert.ok(steps(1, 4, 0.1) < 1.6, "no snap: a tenth of a second moves a third of the way at most");
});

test("adaptation: the building's light takes the room's exposure, everything drawn its balance; together the room's exposure x calibration", () => {
  const eye = new Adaptation(rooms);
  const r4 = (v: Vector3) => v.toArray().map((x) => +x.toFixed(4));
  // The outdoors: 1.32 x [1.05, 1.02, 0.96] = [1.386, 1.3464, 1.2672], split into its brightness and its colour.
  const e = 1.32 * lumaOf([1.05, 1.02, 0.96]);
  assert.deepEqual(r4(libraryBakeTint.value), r4(new Vector3(e, e, e)), "starts adapted to the outdoors: one exposure in all channels");
  assert.deepEqual(r4(libraryBakeTintOut.value), r4(new Vector3(e, e, e)), "the surroundings: the outdoors' exposure");
  assert.ok(Math.abs(lumaOf(whiteBalance.value.toArray() as [number, number, number]) - 1) < 1e-12, "the balance has unit luminance");
  assert.deepEqual(r4(libraryBakeTint.value.clone().multiply(whiteBalance.value)), [1.386, 1.3464, 1.2672], "exposure x balance is the room's exposure x calibration");
  eye.update(new Vector3(-2, 1.5, 1), true);
  assert.equal(eye.room?.id, "ground-floor-rest");
  for (let i = 0; i < 6; i++) eye.tick(1 / 60);
  const mid = libraryBakeTint.value.y;
  assert.ok(mid > e && mid < 4.05 * 0.5, `eased, not snapped: ${mid}`);
  assert.ok(whiteBalance.value.z > 0.94 && whiteBalance.value.z < 1, `the balance eases too: ${whiteBalance.value.z}`);
  for (let i = 0; i < 300; i++) eye.tick(1 / 60);
  assert.deepEqual(libraryBakeTint.value.toArray().map((x) => +x.toFixed(4)), [4.05, 4.05, 4.05]);
  assert.deepEqual(whiteBalance.value.toArray().map((x) => +x.toFixed(6)), [1, 1, 1], "an interior's calibration is neutral");
  // A step back over the ground floor's edge (0.1 m into the runners' box, which is smaller) holds it; further, it changes.
  eye.update(new Vector3(-0.5, 1.5, 1), true);
  assert.equal(eye.room?.id, "ground-floor-rest", "held within 0.25 m of its edge");
  eye.update(new Vector3(0.2, 1.5, 1), true);
  assert.equal(eye.room?.id, "runners-n");
  eye.snap();
  assert.equal(libraryBakeTint.value.x, 2.0, "a cut adapts at once");
});

test("a cut never holds the last room: a track's start just outside it takes the room it is in, at once", () => {
  const eye = new Adaptation(rooms);
  eye.update(new Vector3(1, 1.5, 1), true);
  assert.equal(eye.room?.id, "runners-n");
  // 0.15 m outside runners-n's box (x >= -1.25), inside ground-floor-rest's: a walk holds runners-n ...
  const start = new Vector3(-1.4, 1.5, 1);
  eye.update(start, true);
  assert.equal(eye.room?.id, "runners-n", "a step over the edge is held");
  // ... a jump there (kapperij after red-room, 5 Dec) does not.
  eye.update(start, true, true);
  assert.equal(eye.room?.id, "ground-floor-rest", "a cut takes the room it lands in");
  eye.snap();
  assert.equal(libraryBakeTint.value.x, 4.05, "and is adapted to it at once");
});

test("inRoom: an interior room's box counts as indoors, only for the whole-mill bake's rooms, never the outdoors' box", () => {
  const whole = new Adaptation(rooms, { boxesIndoors: true }), legacy = new Adaptation(rooms);
  assert.equal(whole.inRoom(new Vector3(-3.88, 2.1, 2.23)), true, "the chopping tub's start, in ground-floor-rest's box");
  assert.equal(whole.inRoom(new Vector3(0, 20, 0)), false, "in the outdoors' box only");
  assert.equal(whole.inRoom(new Vector3(8, 1, 8)), false, "in the yard, in no box");
  assert.equal(legacy.inRoom(new Vector3(-3.88, 2.1, 2.23)), false, "release 11's areas: never by box");
});

test("the white balance never pops: stepping from the outdoors into a room, no frame moves it more than the ease allows", () => {
  const eye = new Adaptation(rooms);
  const from = whiteBalance.value.toArray(), k = 1 - Math.exp(-(1 / 60) / EYE_TAU);
  eye.update(new Vector3(-2, 1.5, 1), true);
  let prev = from, worst = 0;
  for (let i = 0; i < 300; i++) {
    eye.tick(1 / 60);
    const v = whiteBalance.value.toArray();
    worst = Math.max(worst, ...v.map((x, c) => Math.abs(Math.log(x / prev[c]))));
    prev = v;
  }
  const bound = Math.max(...from.map((x) => Math.abs(Math.log(x)))) * k;
  assert.ok(worst <= bound + 1e-12, `largest step ${worst} (ln) against the ease's first step ${bound}`);
  assert.ok(worst < 0.005, `under 0.5% a frame: ${worst}`);
});
