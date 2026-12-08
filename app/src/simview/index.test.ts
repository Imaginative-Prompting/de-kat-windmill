import assert from "node:assert/strict";
import test from "node:test";
import { Vector3 } from "three";
import spec from "../../../spec/drive.json" with { type: "json" };
import type { DriveSpec } from "../drive/drive.ts";
import type { Frame } from "../bridge/protocol.ts";
import { standinMill } from "../model/mill.ts";
import { Rig } from "../model/rig.ts";
import { SimView } from "./index.ts";
import type { SceneEvent } from "./index.ts";
import { workerClient } from "./test-worker.ts";

const driveSpec: DriveSpec = { ...spec, meshes: spec.meshes.map(([a, b]) => [a, b]) };
function near(a: number, b: number) { assert.ok(Math.abs(a - b) < 1e-8, `${a} vs ${b}`); }
function sameTurn(a: number, b: number) { near(Math.atan2(Math.sin(a - b), Math.cos(a - b)), 0); }

test("Rig's world-space chisels, cap and independent runner pivots follow a real worker", async t => {
  const mill = standinMill(), rig = new Rig(mill, driveSpec);
  const cap = mill.parts.get("cap")!, capRest = cap.quaternion.clone();
  const chisel = mill.parts.get("chisel-1")!, chiselRest = chisel.getWorldPosition(new Vector3());
  const client = workerClient({ scene: true, mill: { camSpecs: rig.drive.chisels,
    headingDeg: 120, brakeRope: 1, initialRpm: 9, chopping: true, engaged: { n: true, s: false } } });
  const sim = new SimView(rig, client);
  t.after(() => sim.close());
  assert.equal(sim.render(), null);
  await client.ready;
  const initial = sim.render()!;
  await sim.control({ type: "controls", controls: { headingDeg: 90 } });
  await client.send({ type: "step", ticks: 783 });
  const state = sim.render()!;
  assert.notEqual(state.pose.angles.cap, initial.pose.angles.cap);
  const relativeCap = capRest.invert().multiply(cap.quaternion);
  sameTurn(2 * Math.atan2(relativeCap.y, relativeCap.w), state.pose.angles.cap - rig.drive.capRestYaw);
  near(rig.drive.rpm, state.pose.rpm);
  const heights = state.pose.chiselHeightM;
  near(chisel.getWorldPosition(new Vector3()).y - chiselRest.y, heights["chisel-1"]);
  assert.ok(Object.values(heights).some(h => h > 0));
  for (const [id, angle] of Object.entries(rig.readAngles())) sameTurn(angle, state.pose.angles[id]);
  near(state.pose.angles["spindle-s"], initial.pose.angles["spindle-s"]);
  assert.notEqual(state.pose.angles["spindle-n"], initial.pose.angles["spindle-n"]);
  const before = rig.readAngles();
  sim.render(); assert.deepEqual(rig.readAngles(), before);
});

test("cap and train use a GLB's nonzero meshed rest yaw", async t => {
  const mill = standinMill();
  const restYaw = Math.PI / 6, cap = mill.parts.get("cap")!;
  cap.rotateY(restYaw); cap.userData.rest_yaw_deg = 30;
  const rig = new Rig(mill, driveSpec);
  const client = workerClient({ mill: { headingDeg: 60, initialRpm: 0 } });
  const sim = new SimView(rig, client); t.after(() => sim.close());
  await client.ready; sim.render();
  for (const shaft of Object.keys(spec.shafts)) sameTurn(rig.readAngles()[shaft], 0);
  near(rig.drive.capYaw, restYaw);
});

test("Tour controls return worker refusals and one-shot events survive draws at a lower rate", async t => {
  const rig = new Rig(standinMill(), driveSpec), client = workerClient({ scene: true });
  const sim = new SimView(rig, client); t.after(() => sim.close());
  const expected: SceneEvent[] = [];
  client.onFrame(f => expected.push(...[...f.events, ...(f.scene?.bursts ?? [])].sort((a,b) => a.timeS - b.timeS)));
  await client.ready;
  assert.ok((await sim.control({ type: "mode", mode: "tour" })).accepted);
  assert.deepEqual(await sim.control({ type: "lift-rope" }), { accepted: false, reason: "tour-controls-the-mill" });
  await sim.control({ type: "mode", mode: "miller" });
  await sim.control({ type: "controls", controls: { brakeRope: 1, chopping: true, engaged: { n: true, s: false } } });
  await sim.control({ type: "feed", target: "tub", kg: 4 });
  for (let i = 0; i < 3; i++) await client.send({ type: "step", ticks: 960 });
  const drawn = sim.render()!;
  for (const type of ["sail-pass", "chisel-strike", "chip-spray"]) assert.ok(drawn.events.some(e => e.type === type), type);
  assert.deepEqual(drawn.events, expected);
  assert.deepEqual(sim.render()!.events, []);
  assert.equal(drawn.maps, drawn.frame.scene!.maps);
  assert.equal(drawn.dust, drawn.frame.scene!.dust);
  assert.equal(drawn.frame.mill.brake.lift, 1);
  assert.deepEqual(drawn.frame.machinery.engaged, { n: true, s: false });
});

test("the interpolated display releases crossings when the pose reaches them and retains maps between uploads", { timeout: 10000 }, async t => {
  const client = workerClient({ scene: true, displayHz: 30 });
  const sim = new SimView(new Rig(standinMill(), driveSpec), client);
  t.after(() => sim.close());
  await client.ready; sim.render();
  let lastMap = sim.render()!.maps, retained = false;
  const crossed = new Promise<Frame>(resolve => {
    const off = client.onFrame(frame => {
      const sampled = sim.render(-Infinity)!;
      if (!frame.scene?.maps && sampled.maps === lastMap) retained = true;
      lastMap = sampled.maps;
      if (frame.events.some(e => e.type === "sail-pass" && e.timeS > sampled.pose.timeS)) {
        off(); resolve(frame);
      }
    });
  });
  await sim.control({ type: "resume" });
  const f = await crossed;
  const events = sim.render(Infinity)!.events;
  assert.ok(events.some(e => e.type === "sail-pass" && f.events.includes(e)));
  assert.ok(retained && lastMap);
  assert.deepEqual(sim.render(Infinity)!.events, []);
  await sim.control({ type: "pause" });
});
