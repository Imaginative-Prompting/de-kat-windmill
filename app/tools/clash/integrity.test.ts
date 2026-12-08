// node --test tools/clash/integrity.test.ts : the clash gate fails on a broken or degenerate model instead of passing it
// (the packer, 30 Nov: a `gltfpack -vpi -vp 1` pack collapsed every mesh and the gate still exited 0).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { BufferAttribute, Mesh, Object3D } from "three";
import { buildModel, gearClearances, integrity, modelStats, motionStates } from "./analyze.ts";
import type { GearResult } from "./analyze.ts";
import { buildStandin } from "../../src/model/standin.ts";
import { nodeName } from "../../src/model/mill.ts";
import type { DriveSpec } from "../../src/drive/drive.ts";

const spec = JSON.parse(readFileSync(fileURLToPath(new URL("../../../spec/drive.json", import.meta.url)), "utf8")) as DriveSpec;
const find = (root: Object3D, id: string) => { let hit: Object3D | null = null; root.traverse((o) => { if (nodeName(o) === `part:${id}`) hit = o; }); return hit as Object3D | null; };

/** The stand-in as the gate sees it, with its gears measured over a coarse turn. */
function gated(mutate?: (root: Object3D) => void) {
  const root = buildStandin();
  mutate?.(root);
  const model = buildModel(root, spec, "standin");
  const stats = modelStats(model);
  const gears = gearClearances(model, motionStates(model, { perTooth: 1, capStepDeg: 90 }).slice(0, 40));
  return { model, stats, gears };
}

test("the intact stand-in passes integrity, against itself as the reference", () => {
  const ref = gated();
  const { model, stats, gears } = gated();
  assert.deepEqual(integrity(model, stats, gears, ref.stats), []);
  for (const g of gears) assert.ok(Number.isFinite(g.minClearanceM) && g.samples > 0, g.pair);
});

test("a contract part that's missing fails", () => {
  const { model, stats, gears } = gated((root) => { const tub = find(root, "tub")!; tub.parent!.remove(tub); });
  assert.ok(integrity(model, stats, gears).includes("missing part:tub"));
});

test("a contract part with no geometry fails, and so do its gears", () => {
  const { model, stats, gears } = gated((root) => {
    const lantern = find(root, "lantern")!;
    for (const c of [...lantern.children]) if ((c as Mesh).isMesh) lantern.remove(c);
  });
  const f = integrity(model, stats, gears);
  assert.ok(f.includes("part:lantern has no geometry"), f.join("\n"));
  assert.ok(f.some((x) => x.startsWith("gear lantern/stone-wheel-n: not measured")), f.join("\n"));
});

test("a gear pair with no samples or a non-finite clearance fails", () => {
  const { model, stats, gears } = gated();
  const broken: GearResult[] = gears.map((g, i) => (i === 0 ? { ...g, minClearanceM: Infinity } : i === 1 ? { ...g, samples: 0 } : g));
  const f = integrity(model, stats, broken);
  assert.ok(f.some((x) => /clearance is Infinity/.test(x)), f.join("\n"));
  assert.ok(f.some((x) => /no tooth samples/.test(x)), f.join("\n"));
});

test("collapsed geometry (a degenerate pack) fails against its source: bounds and closed meshes", () => {
  const ref = gated();
  // What `-vpi -vp 1` did: every position rounded onto a 1-bit grid, so the meshes collapse.
  const { model, stats, gears } = gated((root) => root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    m.geometry = m.geometry.clone();
    const pos = m.geometry.attributes.position as BufferAttribute;
    for (let i = 0; i < pos.count; i++) pos.setXYZ(i, Math.round(pos.getX(i) / 4) * 4, Math.round(pos.getY(i) / 4) * 4, Math.round(pos.getZ(i) / 4) * 4);
    m.geometry.computeBoundingBox();
    m.geometry.computeBoundingSphere();
  }));
  const f = integrity(model, stats, gears, ref.stats);
  assert.ok(f.some((x) => /bounds moved/.test(x)), f.join("\n"));
  assert.ok(stats.closed < ref.stats.closed ? f.some((x) => /^closed meshes/.test(x)) : true, f.join("\n"));
  assert.ok(f.length > 5, `only ${f.length} failures`);
});

test("a part that moved by more than the tolerance fails; within it, passes", () => {
  const ref = gated();
  const moved = gated((root) => { find(root, "tub")!.position.x += 0.01; });
  assert.ok(integrity(moved.model, moved.stats, moved.gears, ref.stats).some((x) => /^part:tub's bounds moved 10\.0 mm/.test(x)));
  const nudged = gated((root) => { find(root, "tub")!.position.x += 0.001; });
  assert.deepEqual(integrity(nudged.model, nudged.stats, nudged.gears, ref.stats), []);
});
