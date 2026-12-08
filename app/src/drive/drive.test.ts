// node --test src/drive/drive.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Drive, camLift, releaseHeight, releasesBetween, ratioMismatches, shaftRatios, headingToYaw, yawToHeading, G } from "./drive.ts";
import type { DriveSpec, ChiselSpec } from "./drive.ts";

const specPath = fileURLToPath(new URL("../../../spec/drive.json", import.meta.url));
const spec = JSON.parse(readFileSync(specPath, "utf8")) as DriveSpec;
const TAU = Math.PI * 2;

test("ratios from the teeth match spec/drive.json's own ratios", () => {
  assert.deepEqual(ratioMismatches(spec), []);
  const r = shaftRatios(spec);
  assert.equal(r.get("windshaft"), 1);
  assert.ok(Math.abs(r.get("upright-shaft")! - 65 / 32) < 1e-12);
  assert.ok(Math.abs(r.get("spindle-n")! - (65 / 32) * (15 / 80)) < 1e-12);
  assert.ok(Math.abs(r.get("spindle-s")! - (65 / 32) * (15 / 80)) < 1e-12);
  assert.ok(Math.abs(r.get("camshaft")! - (65 / 32) * (21 / 47)) < 1e-12);
  // The recorded ratios (Molendatabase): kantstenen 1 : 0.38, kapperij 1 : 0.91.
  assert.equal(r.get("spindle-n")!.toFixed(3), "0.381");
  assert.equal(r.get("camshaft")!.toFixed(3), "0.908");
});

test("every mesh passes the same number of teeth on both sides, at any angle", () => {
  const d = new Drive(spec);
  d.setTargetRpm(6);
  const steps = [0.016, 0.033, 0.25, 0.007, 1.3, 0.05];
  for (let i = 0; i < 200; i++) {
    d.step(steps[i % steps.length]);
    for (const [a, b] of spec.meshes) {
      const wa = spec.wheels[a], wb = spec.wheels[b];
      // Teeth past the mesh point = angle/2π × teeth. In the cap's frame (cap yaw 0 here) they must agree exactly.
      const ta = (d.shaftAngle(wa.shaft) / TAU) * wa.teeth;
      const tb = (d.shaftAngle(wb.shaft) / TAU) * wb.teeth;
      assert.ok(Math.abs(ta - tb) < 1e-9 * Math.max(1, Math.abs(ta)), `${a}–${b}: ${ta} vs ${tb}`);
    }
  }
});

test("motion doesn't depend on frame rate", () => {
  const a = new Drive(spec), b = new Drive(spec);
  a.setTargetRpm(9);
  b.setTargetRpm(9);
  for (let i = 0; i < 600; i++) a.step(1 / 60); // 10 s at 60 fps
  for (let i = 0; i < 37; i++) b.step(10 / 37); // 10 s in 37 uneven-sized frames
  assert.ok(Math.abs(a.sailAngle - b.sailAngle) < 1e-9, `${a.sailAngle} vs ${b.sailAngle}`);
  assert.ok(Math.abs(a.sailRate - b.sailRate) < 1e-12);
});

test("the rotor spins up to the target rpm", () => {
  const d = new Drive(spec, { spinUpSeconds: 2.5 });
  d.setTargetRpm(6);
  for (let i = 0; i < 60 * 10; i++) d.step(1 / 60);
  assert.ok(Math.abs(d.rpm - 6) < 1e-3, `rpm ${d.rpm}`);
  d.setTargetRpm(0);
  for (let i = 0; i < 60 * 10; i++) d.step(1 / 60);
  assert.ok(d.rpm < 1e-3);
});

test("turning the cap carries the upright shaft round with it, and teeth still mesh in the cap's frame", () => {
  const d = new Drive(spec, { capDegPerSecond: 30 });
  d.capToUpright = 1;
  d.setHeading(0); // from east (90°) to north: yaw +90°
  for (let i = 0; i < 60 * 5; i++) d.step(1 / 60);
  assert.ok(Math.abs(d.capYaw - Math.PI / 2) < 1e-9, `yaw ${d.capYaw}`);
  // Sails haven't turned, so the brake wheel hasn't moved in the cap; the wallower turned with the cap: +90°.
  assert.ok(Math.abs(d.shaftAngle("upright-shaft") - Math.PI / 2) < 1e-9);
  // The wallower relative to the cap (upright angle − yaw) is still exactly ratio × sails: meshed.
  d.setTargetRpm(6);
  for (let i = 0; i < 300; i++) d.step(1 / 60);
  const rel = d.shaftAngle("upright-shaft") - d.capToUpright * d.capYaw;
  assert.ok(Math.abs(rel - d.sailAngle * (65 / 32)) < 1e-9);
  // Downstream gears keep their ratio to the upright shaft.
  assert.ok(Math.abs(d.shaftAngle("spindle-n") - d.shaftAngle("upright-shaft") * (15 / 80)) < 1e-9);
  assert.ok(Math.abs(d.shaftAngle("camshaft") - d.shaftAngle("upright-shaft") * (21 / 47)) < 1e-9);
});

test("headings: 90° (east) is yaw 0; the cap takes the short way round", () => {
  assert.equal(headingToYaw(90), 0);
  assert.ok(Math.abs(yawToHeading(headingToYaw(237)) - 237) < 1e-9);
  const d = new Drive(spec, { capDegPerSecond: 1000 });
  d.setHeading(100); // 10° clockwise from east = yaw −10°
  d.step(1);
  assert.ok(Math.abs(d.capYaw - (-10 * Math.PI) / 180) < 1e-9);
});

test("runners roll: spin = spindle × track radius / runner radius", () => {
  const runner = { id: "runner-n-1", spindle: "spindle-n", trackRadiusM: 0.6, runnerRadiusM: 0.9 };
  const d = new Drive(spec, { runners: [runner] });
  d.setTargetRpm(6);
  for (let i = 0; i < 100; i++) d.step(0.05);
  assert.ok(Math.abs(d.runnerAngle(runner) - (d.shaftAngle("spindle-n") * 0.6) / 0.9) < 1e-12);
});

const chisel: ChiselSpec = { id: "chisel-1", camsPerRev: 2, liftM: 0.45, phase: 0.3, liftShare: 0.6 };

test("cam lift: linear in angle across the lift window, zero outside it", () => {
  const period = Math.PI;
  assert.equal(camLift(chisel, 0.3), 0);
  assert.ok(Math.abs(camLift(chisel, 0.3 + 0.3 * period) - 0.225) < 1e-12);
  assert.equal(camLift(chisel, 0.3 + 0.6 * period + 1e-9), 0);
  assert.ok(Math.abs(camLift(chisel, 0.3 + period + 0.3 * period) - 0.225) < 1e-12); // second cam
  const rel = releasesBetween(chisel, 0, 3 * TAU);
  assert.equal(rel.length, 6);
  assert.ok(Math.abs(rel[0] - (0.3 + 0.6 * period)) < 1e-12);
});

test("chisels free-fall after release and strike once per lift", () => {
  const d = new Drive(spec, { chisels: [chisel], spinUpSeconds: 0.001 });
  d.setTargetRpm(6);
  d.step(0.01);
  const heights: number[] = [];
  let lastStrikes = 0, maxV = 0, prev = d.chiselHeight("chisel-1");
  for (let i = 0; i < 60 * 30; i++) {
    d.step(1 / 60);
    const h = d.chiselHeight("chisel-1");
    heights.push(h);
    assert.ok(h >= 0 && h <= chisel.liftM + 1e-12);
    maxV = Math.max(maxV, (prev - h) * 60);
    prev = h;
    lastStrikes = d.chiselState.get("chisel-1")!.strikes;
  }
  // Camshaft at 6 × 0.9076 rpm for ~30 s, 2 lifts a turn → ~5.4 lifts.
  const camTurns = (d.shaftAngle("camshaft") / TAU);
  assert.ok(Math.abs(lastStrikes - Math.floor(camTurns * 2)) <= 1, `strikes ${lastStrikes}, cam turns ${camTurns}`);
  // Falling speed never exceeds the free-fall impact speed √(2 g h).
  assert.ok(maxV <= Math.sqrt(2 * G * chisel.liftM) + 1e-6, `max fall speed ${maxV}`);
});

test("the chisel's fall is the same whatever the frame rate", () => {
  const mk = () => { const d = new Drive(spec, { chisels: [chisel], spinUpSeconds: 0.001 }); d.setTargetRpm(12); return d; };
  const a = mk(), b = mk();
  for (let i = 0; i < 1200; i++) a.step(1 / 120);
  for (let i = 0; i < 300; i++) b.step(1 / 30);
  // Both at t = 10 s; the release time is interpolated within a step, so heights agree closely.
  assert.ok(Math.abs(a.chiselHeight("chisel-1") - b.chiselHeight("chisel-1")) < 2e-3, `${a.chiselHeight("chisel-1")} vs ${b.chiselHeight("chisel-1")}`);
  assert.equal(a.chiselState.get("chisel-1")!.strikes, b.chiselState.get("chisel-1")!.strikes);
});

test("a radius cam (grey v1's profile): height = r·sin φ through the window, released at its top", () => {
  const c: ChiselSpec = { id: "c", camsPerRev: 2, liftM: 0.4, phase: (1.59 * Math.PI) / 180, liftShare: 0.2323, camRadiusM: 0.6 };
  const win = 0.2323 * Math.PI;
  assert.ok(Math.abs(camLift(c, c.phase + win / 2) - 0.6 * Math.sin(win / 2)) < 1e-12);
  assert.ok(Math.abs(releaseHeight(c) - 0.4) < 0.001, `release at ${releaseHeight(c)} (lift_m 0.4)`);
  const d = new Drive(spec, { chisels: [c], spinUpSeconds: 0.001 });
  d.setTargetRpm(6);
  let maxH = 0;
  for (let i = 0; i < 60 * 20; i++) { d.step(1 / 60); maxH = Math.max(maxH, d.chiselHeight("c")); }
  assert.ok(maxH <= releaseHeight(c) + 1e-9 && maxH > 0.39, `max height ${maxH}`);
  assert.ok(d.chiselState.get("c")!.strikes >= 3);
});
