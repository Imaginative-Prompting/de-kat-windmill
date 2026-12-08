// node --test src/model/rig.test.ts : the stand-in mill against the contract and the drive spec.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Vector3 } from "three";
import { standinMill } from "./mill.ts";
import { Rig } from "./rig.ts";
import type { DriveSpec } from "../drive/drive.ts";

const spec = JSON.parse(readFileSync(fileURLToPath(new URL("../../../spec/drive.json", import.meta.url)), "utf8")) as DriveSpec;

test("the stand-in has every part and anchor the contract names", () => {
  const m = standinMill();
  assert.deepEqual(m.report, []);
});

test("the stand-in's axes agree with the ratios at every mesh, and its runners roll", () => {
  const rig = new Rig(standinMill(), spec);
  assert.deepEqual(rig.report.filter((r) => !/cam_phase_deg|cams_per_rev/.test(r)), []);
  const names = rig.checks.map((c) => c.mesh);
  for (const m of ["brake-wheel/wallower", "lantern/stone-wheel-n", "lantern/stone-wheel-s", "lower-wallower/cam-wheel", "runner-n-1 rolling", "runner-s-2 rolling"]) assert.ok(names.includes(m), m);
  for (const c of rig.checks) assert.ok(c.ok, `${c.mesh}: cos ${c.cos} speed ${c.speedRatio}`);
  // Within 2%: the tilted windshaft puts the brake wheel's pitch circle ~1.5 cm off the wallower's at the anchor.
  for (const c of rig.checks.filter((c) => c.speedRatio !== null)) assert.ok(Math.abs(c.speedRatio! - 1) < 0.02, `${c.mesh} speed ratio ${c.speedRatio}`);
});

test("node angles read back from the scene match the spec's ratios", () => {
  const rig = new Rig(standinMill(), spec);
  rig.drive.setTargetRpm(6);
  for (let i = 0; i < 37; i++) rig.update(0.07);
  rig.mill.root.updateMatrixWorld(true);
  const a = rig.readAngles();
  const wrap = (x: number) => Math.atan2(Math.sin(x), Math.cos(x));
  const sails = rig.drive.sailAngle;
  for (const [shaft, s] of Object.entries(spec.shafts)) {
    assert.ok(Math.abs(wrap(a[shaft] - sails * s.ratio_to_sails)) < 1e-6, `${shaft}: ${a[shaft]} vs ${sails * s.ratio_to_sails}`);
  }
});

test("turning the cap keeps the brake wheel and wallower teeth together", () => {
  const rig = new Rig(standinMill(), spec);
  const m = rig.mill;
  const meshPoint = () => m.anchors.get("mesh-brake-wallower")!.getWorldPosition(new Vector3());
  // A brake-wheel cog near the mesh and the wallower: track the brake wheel's bottom cog relative to the wallower.
  rig.drive.setHeading(20); // from east (90°) round to 20°
  for (let i = 0; i < 600; i++) rig.update(1 / 60);
  m.root.updateMatrixWorld(true);
  // The mesh point turned with the cap; the wallower turned by the same yaw, so in the wallower's own frame the mesh
  // point hasn't moved (the brake wheel didn't turn: sails at rest).
  const wall = m.parts.get("wallower")!;
  const local = wall.worldToLocal(meshPoint());
  const rig0 = new Rig(standinMill(), spec);
  rig0.mill.root.updateMatrixWorld(true);
  const local0 = rig0.mill.parts.get("wallower")!.worldToLocal(rig0.mill.anchors.get("mesh-brake-wallower")!.getWorldPosition(new Vector3()));
  assert.ok(local.distanceTo(local0) < 1e-6, `mesh point moved ${local.distanceTo(local0)} m in the wallower's frame`);
});
