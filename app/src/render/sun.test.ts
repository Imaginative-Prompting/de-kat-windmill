import assert from "node:assert/strict";
import { test } from "node:test";
import { dutchOffset, fromDutch, moonAt, sunAt, toDutch } from "./sun.ts";

const near = (got: number, want: number, within: number, what: string) =>
  assert.ok(Math.abs(got - want) <= within, `${what}: ${got.toFixed(2)}, expected ${want} ± ${within}`);

test("the sun over the mill: noon heights at the visit and midsummer", () => {
  // 30 Nov: solar noon is 11:29 UTC; the sun stands 90 − latitude − 21.7° high, due south.
  const nov = sunAt(new Date("2026-11-30T11:29:00Z"));
  near(nov.elevation, 15.9, 0.3, "30 Nov noon elevation");
  near(nov.azimuth, 180, 0.6, "30 Nov noon azimuth");
  const june = sunAt(new Date("2026-06-21T11:42:00Z"));
  near(june.elevation, 61.0, 0.3, "21 June noon elevation");
  near(june.azimuth, 180, 1.2, "21 June noon azimuth");
});

test("the sun rises in the south-east and sets in the south-west in late November", () => {
  const rise = sunAt(fromDutch("2026-11-30", 8 * 60 + 25)), set = sunAt(fromDutch("2026-11-30", 16 * 60 + 33));
  near(rise.elevation, -0.4, 1.0, "sunrise elevation");
  near(rise.azimuth, 127, 3, "sunrise azimuth");
  near(set.elevation, -0.4, 1.0, "sunset elevation");
  near(set.azimuth, 233, 3, "sunset azimuth");
});

test("the Dutch clock: summer time from the last Sunday of March to the last of October", () => {
  assert.equal(dutchOffset(new Date("2026-03-29T00:59:00Z")), 1);
  assert.equal(dutchOffset(new Date("2026-03-29T01:00:00Z")), 2);
  assert.equal(dutchOffset(new Date("2026-10-25T00:59:00Z")), 2);
  assert.equal(dutchOffset(new Date("2026-10-25T01:00:00Z")), 1);
  assert.equal(fromDutch("2026-11-30", 12 * 60 + 20).toISOString(), "2026-11-30T11:20:00.000Z");
  assert.equal(fromDutch("2026-06-21", 12 * 60).toISOString(), "2026-06-21T10:00:00.000Z");
  assert.deepEqual(toDutch(new Date("2026-11-30T11:20:00Z")), { date: "2026-11-30", minutes: 740 });
});

test("the moon's phase at a known full and new moon", () => {
  assert.ok(moonAt(new Date("2024-01-25T17:54:00Z")).lit > 0.98);
  assert.ok(moonAt(new Date("2024-01-11T11:57:00Z")).lit < 0.02);
});
