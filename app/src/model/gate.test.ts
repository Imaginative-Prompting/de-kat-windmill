// node --test src/model/gate.test.ts : the stage gate's rule (lead, hysteresis), its plan and distances, and the
// controller with the tour: the cap wound through 360° at the fastest the miller winds, the camera parked at each end of
// the stage path: the gate fully open whenever the cap is in a reach zone; the camera never within reach of the leaf
// where it actually is, before, during or after a swing; no visible jump.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Matrix4, Mesh, Quaternion, Vector3 } from "three";
import { CLEAR_S, GateController, HYST_DEG, LEAD_DEG, MAX_WIND_DEG_S, SWING_S, gatePlan, inZones, wantsOpen } from "./gate.ts";
import type { GateZones } from "./gate.ts";
import { FENCE_BAND, TourCamera } from "../tour/tour-camera.ts";
import { GATE_CLEAR_M, gateFences, gateNodes, gatePoints, nodePoints } from "../tour/fence.ts";
import type { Track } from "../tour/types.ts";

const DEG = Math.PI / 180;
const zones: GateZones = { model: "test", marginM: 0.1, stepDeg: 1, zones: [[120, 150], [300, 330]], openClear: true };

test("the rule: open a lead before a zone, closed only a hysteresis band further out", () => {
  assert.equal(inZones(zones, 135, 0), true);
  assert.equal(inZones(zones, 135 - 360, 0), true, "wraps");
  assert.equal(wantsOpen(zones, 120 - LEAD_DEG + 0.5, false), true, "opens within the lead");
  assert.equal(wantsOpen(zones, 120 - LEAD_DEG - 0.5, false), false);
  assert.equal(wantsOpen(zones, 120 - LEAD_DEG - 0.5, true), true, "stays open in the band");
  assert.equal(wantsOpen(zones, 120 - LEAD_DEG - HYST_DEG - 0.5, true), false, "closes past it");
  assert.ok(LEAD_DEG >= (CLEAR_S + SWING_S) * MAX_WIND_DEG_S, "the lead covers clearing and swinging at the fastest wind");
});

// A gate: hinge at r 4.3 on azimuth 137° (world), closed radially outward, 3.7 m long, 0.9 m high, 0.06 m thick; opens
// by -90° about its +Y (flush along the weeg).
const AZ = 137;
function gatePart(): { root: Group; part: Group } {
  const root = new Group(), part = new Group();
  part.userData.name = "part:stage-gate";
  part.userData.gate = { open_deg: -90 };
  part.position.set(Math.cos(AZ * DEG) * 4.3, 7.1, -Math.sin(AZ * DEG) * 4.3);
  part.rotation.y = AZ * DEG; // its +X radially outward
  const leaf = new Mesh(new BoxGeometry(3.7, 0.9, 0.06));
  leaf.position.set(1.85, 0.51, 0);
  part.add(leaf); root.add(part);
  root.updateMatrixWorld(true);
  return { root, part };
}

test("the plan from the part: hinge, length, closed radially, open flush (turned by open_deg)", () => {
  const { root, part } = gatePart();
  const plan = gatePlan(part, gatePoints(root))!;
  assert.ok(Math.abs(plan.length - 3.7) < 1e-3, `${plan.length}`); // to its farthest corner: √(3.7² + 0.03²)
  assert.ok(Math.abs(plan.half - 0.03) < 1e-6);
  const radial = new Vector3(Math.cos(AZ * DEG), 0, -Math.sin(AZ * DEG));
  assert.ok(plan.closed.distanceTo(radial) < 1e-6);
  assert.ok(Math.abs(plan.open.dot(radial)) < 1e-6, "open is square to closed");
  assert.equal(gatePlan(new Group(), gatePoints(root)), null, "no open_deg: no hinged gate");
});

const stageArc: Track = {
  id: "stage", section: "stage", label: "Stage", kind: "path", frame: "cap",
  points: Array.from({ length: 23 }, (_, i) => { const a = (62 + (i / 22) * 236) * DEG; return [Math.cos(a) * 6, 8.7, -Math.sin(a) * 6] as [number, number, number]; }),
  look: { mode: "orbit-centre", centre: [0, 0, 0], pitch: 8, yaw: -56 }, yawLimit: 160, pitchLimit: 55, fov: [35, 74], driftSpeed: 0.35, start: 0.5,
};

test("winding the cap through 360° at the fastest wind, the camera parked at each end: open in every zone, the camera clear of the leaf every frame, no jump", () => {
  for (const end of ["start", "end"] as const) {
    const { root, part } = gatePart();
    const plan = gatePlan(part, gatePoints(root))!;
    const rest = part.quaternion.clone(), q = new Quaternion(), up = new Vector3(0, 1, 0);
    const gate = new GateController(plan, zones, (f) => { part.quaternion.copy(rest).multiply(q.setFromAxisAngle(up, f * plan.openDeg * DEG)); part.updateMatrixWorld(true); });
    // The cap's yaw turns the cap-framed path; the rig's yaw 0 has the sails' gap round the cap's +X.
    let yaw = 0;
    const cap = new Matrix4();
    const cam = new TourCamera([stageArc], { cap: () => cap }, () => false, { idleSeconds: 1e9 });
    gate.settle(yaw);
    cam.setFences(gateFences(root, [stageArc], { "stage-gate": { distance: gate.distance, version: () => gate.version, settled: gate.settled } }));
    cam.s.set(end === "start" ? cam.s.min : cam.s.max);
    // The leaf where it actually is now: closed, turned by the swing.
    const leafNow = () => plan.closed.clone().applyAxisAngle(up, gate.swing * plan.openDeg * DEG);
    const leafDist = (p: Vector3) => {
      const d = leafNow(), x = p.x - plan.hinge.x, z = p.z - plan.hinge.z, a = x * d.x + z * d.z, b = Math.abs(-x * d.z + z * d.x);
      return Math.hypot(Math.max(-a, 0, a - plan.length), Math.max(b - plan.half, 0));
    };
    let last = cam.pose().position.clone(), minLeaf = Infinity, swings = 0, wasSwinging = false, maxStep = 0;
    const steps = Math.ceil((360 / MAX_WIND_DEG_S) * 60);
    for (let i = 0; i < steps; i++) {
      yaw += MAX_WIND_DEG_S / 60;
      cap.makeRotationY(yaw * DEG);
      gate.update(yaw, 1 / 60);
      cam.update(1 / 60);
      // The sails and the tail: whenever the cap is in a reach zone the gate is fully open.
      if (inZones(zones, yaw, 0)) assert.equal(gate.swing, 1, `${end}: yaw ${yaw.toFixed(1)} in a zone with the gate at ${gate.swing.toFixed(2)}`);
      if (gate.phase === "swinging" && !wasSwinging) swings++;
      wasSwinging = gate.phase === "swinging";
      const p = cam.pose().position;
      if (cam.fade < 0.95) {
        const d = leafDist(p);
        minLeaf = Math.min(minLeaf, d);
        assert.ok(d >= GATE_CLEAR_M - FENCE_BAND - 0.02, `${end}: step ${i} (yaw ${yaw.toFixed(1)}, ${gate.phase}, swing ${gate.swing.toFixed(2)}): ${d.toFixed(3)} m from the leaf`);
        if (cam.fade === 0) { maxStep = Math.max(maxStep, p.distanceTo(last)); assert.ok(p.distanceTo(last) < 0.02, `${end}: step ${i} (yaw ${yaw.toFixed(1)}, ${gate.phase}): moved ${(p.distanceTo(last) * 100).toFixed(1)} cm in one frame without a fade`); }
      }
      last.copy(p);
    }
    assert.equal(swings, 4, `${end}: ${swings} swings (open and close round each of the 2 zones)`);
    assert.ok(minLeaf >= GATE_CLEAR_M - FENCE_BAND - 0.02);
  }
});

// Two gates on one stage path (release 7 drop 2: the flat-2/3 gate and the SE one): a short leaf (2.2 m from a hinge at
// r 4.6) crosses the r-6 path closed and clears it open (flush, tangential).
function gatePartAt(root: Group, az: number, name: string, openDeg: number): Group {
  const part = new Group();
  part.userData.name = name;
  part.userData.gate = { open_deg: openDeg };
  part.position.set(Math.cos(az * DEG) * 4.6, 7.1, -Math.sin(az * DEG) * 4.6);
  part.rotation.y = az * DEG;
  const leaf = new Mesh(new BoxGeometry(2.2, 0.9, 0.06));
  leaf.position.set(1.1, 0.51, 0);
  part.add(leaf); root.add(part);
  return part;
}

test("two gates: a fence each; both closed, the camera between them keeps the stretch between; one opening frees its side", () => {
  const root = new Group();
  const a = gatePartAt(root, 137, "part:stage-gate", -90), b = gatePartAt(root, 230, "part:stage-gate-se", 90);
  root.updateMatrixWorld(true);
  assert.deepEqual([...gateNodes(root).keys()].sort(), ["stage-gate", "stage-gate-se"]);
  const up = new Vector3(0, 1, 0), q = new Quaternion();
  const ctl = (part: Group, z: GateZones) => {
    const plan = gatePlan(part, nodePoints(part))!, rest = part.quaternion.clone();
    return new GateController(plan, z, (f) => { part.quaternion.copy(rest).multiply(q.setFromAxisAngle(up, f * plan.openDeg * DEG)); part.updateMatrixWorld(true); });
  };
  const ga = ctl(a, zones), gb = ctl(b, { ...zones, zones: [[200, 220]] });
  ga.settle(0); gb.settle(0);
  const cap = new Matrix4();
  const cam = new TourCamera([stageArc], { cap: () => cap }, () => false, { idleSeconds: 1e9 });
  const fences = gateFences(root, [stageArc], { "stage-gate": { distance: ga.distance, version: () => ga.version, settled: ga.settled }, "stage-gate-se": { distance: gb.distance, version: () => gb.version, settled: gb.settled } });
  assert.equal(fences.length, 2, "one fence per gate on the stage path");
  cam.setFences(fences);
  const rt = cam.runtimes.get("stage")!;
  const closed = cam.allowedStretches(rt);
  assert.equal(closed.length, 3, `both closed: three stretches, got ${JSON.stringify(closed)}`);
  // Park the camera in the middle stretch (between the gates) and let it drift: it stays there.
  const mid = closed[1];
  cam.s.set((mid[0] + mid[1]) / 2 / rt.length);
  for (let i = 0; i < 600; i++) {
    cam.update(1 / 60);
    const p = cam.pose().position;
    for (const f of fences) assert.ok(f.distance(p) >= GATE_CLEAR_M - FENCE_BAND - 0.02, `frame ${i}: ${f.distance(p).toFixed(3)} m from a closed gate`);
  }
  // The SE gate's zone: it opens (the other stays shut), and the stretch between joins the one beyond it.
  gb.settle(210); ga.settle(210);
  assert.equal(gb.open, true); assert.equal(ga.open, false);
  const opened = cam.allowedStretches(rt);
  assert.equal(opened.length, 2, `the SE gate open: two stretches, got ${JSON.stringify(opened)}`);
  assert.ok(opened.some(([s0, s1]) => s0 <= mid[0] + 1e-6 && s1 >= closed[2][1] - 1e-6), "the middle stretch now runs on past the open gate");
});
