import assert from "node:assert/strict";
import test from "node:test";
import { batchTrial, throughputTrial, productMeshM } from "./lab.ts";
import { massKg, passingKg } from "./distribution.ts";
import { materials } from "./materials.ts";
import type { MaterialId } from "./materials.ts";

test("an hour of Bft 5 wind makes about 80 kg of 75 µm chalk on the open pair", () => {
  const r = throughputTrial("chalk");
  assert.equal(r.minutes.filter(m => m.measured).length, 60);
  assert.ok(r.productKgh >= 76 && r.productKgh <= 84, `${r.productKgh} kg/h`);
  assert.ok(Math.abs(r.bed.fedKg - r.bed.baggedKg - r.bed.bedKg) < 1e-8);
  assert.ok(r.minutes.every(m => Math.abs(m.productKg + m.retainedKg - 12) < 1e-8));
  assert.ok(r.grindKW > 0 && r.grindKW < r.windKW);
  assert.ok(Math.abs(r.bedJ - r.driveGrindJ) / r.bedJ < 1e-8);
});

test("each batch reaches 90% through the mesh, with plausible material ordering at equal speed", () => {
  const trials = new Map<MaterialId, number>();
  for (const material of Object.keys(materials) as MaterialId[]) {
    const r = batchTrial(material, .345);
    trials.set(material, r.t90S);
    const final = r.samples.at(-1)!.bins;
    assert.ok(Math.abs(massKg(final) - 12) < 1e-8);
    assert.ok(passingKg(final, productMeshM) >= .9 * 12 - 1e-8);
    assert.ok(passingKg(r.samples.at(-2)!.bins, productMeshM) < .9 * 12 + 1e-8);
  }
  const chalk = trials.get("chalk")!;
  for (const [m, time] of trials) if (m !== "cochineal" && m !== "chalk") assert.ok(time > chalk, m);
  assert.ok(trials.get("cochineal")! < chalk * .6);
  assert.ok(trials.get("tile-red")! > chalk * 3);
  assert.ok(trials.get("lapis-lazuli")! > trials.get("malachite")!);
  assert.ok(trials.get("brazilwood")! > trials.get("logwood")!);
});


test("the four Red Room earths reproduce the miller's group throughput using a shared fit", () => {
  for (const id of ["yellow-ochre", "red-ochre", "raw-umber", "burnt-sienna"] as const) {
    const r = throughputTrial(id);
    assert.ok(r.productKgh >= 75 && r.productKgh <= 85, `${id}: ${r.productKgh} kg/h`);
    assert.ok(Math.abs(r.bedJ - r.driveGrindJ) / r.bedJ < 1e-8);
  }
});
