import assert from "node:assert/strict";
import test from "node:test";
import { camLift, releaseHeight, releasesBetween, headingToYaw, yawToHeading, wrapPi } from "./kinematics.ts";

test("linear and radial cams keep their own release height and phase", () => {
  const linear = { id: "test", camsPerRev: 2, liftM: .4, phase: .05, liftShare: .25 };
  const radial = { ...linear, camRadiusM: .48 };
  const window = Math.PI / 4, half = linear.phase + window / 2;
  assert.equal(camLift(linear, half), .2);
  assert.ok(Math.abs(camLift(radial, half) - .48 * Math.sin(window / 2)) < 1e-12);
  assert.equal(releaseHeight(linear), .4);
  assert.equal(releaseHeight(radial), .48 * Math.sin(window));
  assert.deepEqual(releasesBetween(radial, linear.phase, linear.phase + 2 * Math.PI),
    [linear.phase + window, linear.phase + window + Math.PI]);
});

test("the photo heading and wrapped yaw use the same east/north convention", () => {
  const yaw = headingToYaw(191);
  assert.ok(Math.abs(yaw + 101 * Math.PI / 180) < 1e-12);
  assert.equal(yawToHeading(yaw), 191);
  assert.ok(Math.abs(wrapPi(yaw + 8 * Math.PI) - yaw) < 1e-12);
});
