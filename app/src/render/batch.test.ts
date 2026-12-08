// node --test src/render/batch.test.ts : load-time batching keeps every vertex where it was, moves with its node, and
// leaves the originals (hidden) for picking and the probe.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Mesh, MeshStandardMaterial, Vector3 } from "three";
import type { BufferAttribute } from "three";
import { BufferAttribute as Attr } from "three";
import { HIDDEN_LAYER, batchMeshes, drawn, mergeInto, mergeRules, mergeSkinned, undrawnParts } from "./batch.ts";

function scene() {
  const root = new Group();
  const oak = new MeshStandardMaterial({ name: "oak" }), iron = new MeshStandardMaterial({ name: "iron" });
  const a = new Mesh(new BoxGeometry(1, 1, 1), oak); a.position.set(2, 0, 0);
  const b = new Mesh(new BoxGeometry(1, 2, 1), oak); b.position.set(-2, 1, 0); b.rotation.y = 0.7;
  const shaft = new Group(); shaft.position.set(0, 5, 0); // a mover
  const c = new Mesh(new BoxGeometry(0.5, 0.5, 0.5), oak); c.position.set(1, 0, 0);
  const d = new Mesh(new BoxGeometry(0.5, 0.5, 0.5), oak); d.position.set(-1, 0, 0); d.scale.setScalar(2);
  const e = new Mesh(new BoxGeometry(0.2, 3, 0.2), iron);
  shaft.add(c, d, e);
  root.add(a, b, shaft);
  return { root, a, b, c, d, e, shaft };
}

const worldVerts = (m: Mesh) => {
  m.updateMatrixWorld(true);
  const p = m.geometry.attributes.position as BufferAttribute;
  return Array.from({ length: p.count }, (_, i) => new Vector3().fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld));
};

test("one draw per material per rigid group; singletons stay; originals hidden, not removed", () => {
  const { root, a, b, c, d, e, shaft } = scene();
  const r = batchMeshes(root, [shaft]);
  assert.equal(r.before, 5);
  assert.equal(r.after, 3); // static oak, shaft oak, shaft iron (alone)
  assert.equal(r.meshes.length, 2);
  for (const m of [a, b, c, d]) { assert.equal(drawn(m), false); assert.ok(m.layers.isEnabled(HIDDEN_LAYER)); assert.ok(m.parent); assert.ok(m.userData.batchedInto); }
  assert.equal(drawn(e), true);
  assert.equal(r.meshes.find((m) => m.parent === shaft)?.userData.batch, true);
});

test("every vertex lands where it was, and a batch under a mover moves with it", () => {
  const { root, a, b, c, d, shaft } = scene();
  root.updateMatrixWorld(true);
  const want = [...worldVerts(a), ...worldVerts(b)];
  const r = batchMeshes(root, [shaft]);
  const stat = r.meshes.find((m) => m.parent === root)!, moving = r.meshes.find((m) => m.parent === shaft)!;
  const got = worldVerts(stat);
  assert.equal(got.length, want.length);
  got.forEach((v, i) => assert.ok(v.distanceTo(want[i]) < 1e-5, `vertex ${i}`));
  // Turn the shaft: the batch's vertices follow its hidden originals exactly.
  shaft.rotation.set(0.3, 1.1, -0.4);
  root.updateMatrixWorld(true);
  const follow = [...worldVerts(c), ...worldVerts(d)], now = worldVerts(moving);
  now.forEach((v, i) => assert.ok(v.distanceTo(follow[i]) < 1e-5, `moving vertex ${i}`));
});

test("enable(false) shows the originals again (the grey comparison)", () => {
  const { root, a, shaft } = scene();
  const r = batchMeshes(root, [shaft]);
  r.enable(false);
  assert.equal(drawn(a), true);
  assert.ok(r.meshes.every((m) => !m.visible));
  r.enable(true);
  assert.equal(drawn(a), false);
});

test("a moving node that is itself a mesh keeps drawing its children (the windshaft carries the sails)", () => {
  // part:windshaft is a mesh with the four sails as children, each with pieces in shared materials (as the GLB has it).
  const root = new Group();
  const iron = new MeshStandardMaterial({ name: "iron" }), wood = new MeshStandardMaterial({ name: "wood" });
  const windshaft = new Mesh(new BoxGeometry(0.4, 0.4, 6), iron); windshaft.name = "part:windshaft";
  const parts = new Map<string, Mesh | Group>([["windshaft", windshaft]]);
  for (let i = 1; i <= 4; i++) {
    const sail = new Group(); sail.name = `part:sail-${i}`; sail.rotation.z = (i * Math.PI) / 2;
    for (let k = 0; k < 3; k++) { const piece = new Mesh(new BoxGeometry(0.1, 10, 0.1), k ? wood : iron); piece.position.x = k * 0.5; sail.add(piece); }
    windshaft.add(sail);
    parts.set(`sail-${i}`, sail);
  }
  root.add(windshaft);
  const r = batchMeshes(root, [windshaft]);
  assert.ok(r.after < r.before, `${r.before} → ${r.after}`);
  assert.equal(windshaft.visible, true); // never hidden: it carries the sails and the batches
  assert.deepEqual(undrawnParts(parts), []);
  // And the guard does catch a vanished part.
  windshaft.visible = false;
  assert.deepEqual(undrawnParts(parts).sort(), ["sail-1", "sail-2", "sail-3", "sail-4", "windshaft"]);
});

/** Two moving groups (a shaft and a runner under it) and the static mill, sharing materials as the machinery does. */
function machinery() {
  const root = new Group();
  const iron = new MeshStandardMaterial({ name: "iron" }), oak = new MeshStandardMaterial({ name: "oak" });
  const glass = new MeshStandardMaterial({ name: "glass", transparent: true });
  const shaft = new Group(); shaft.position.set(0, 3, 0);
  const runner = new Group(); runner.position.set(1.2, 0.5, 0); shaft.add(runner);
  const bolt = (x: number, mat = iron) => { const b = new Mesh(new BoxGeometry(0.1, 0.1, 0.1), mat); b.position.set(x, 0.2, 0.1); return b; };
  const s1 = bolt(0.3), s2 = bolt(-0.3), r1 = bolt(0.05), r2 = bolt(-0.05);
  const sOak = new Mesh(new BoxGeometry(0.3, 4, 0.3), oak); // oak only on the shaft
  const rGlass = bolt(0.2, glass), sGlass = bolt(0.4, glass);
  shaft.add(s1, s2, sOak, sGlass); runner.add(r1, r2, rGlass);
  const static1 = new Mesh(new BoxGeometry(1, 1, 1), iron), static2 = new Mesh(new BoxGeometry(1, 1, 1), iron); static2.position.x = 3;
  root.add(shaft, static1, static2);
  return { root, shaft, runner, s1, s2, r1, r2, sOak, rGlass, sGlass, static1, static2, iron };
}

const skinnedVerts = (b: Mesh) => {
  const sk = b as unknown as { getVertexPosition(i: number, t: Vector3): Vector3 };
  b.updateMatrixWorld(true);
  const n = (b.geometry.attributes.position as BufferAttribute).count;
  return Array.from({ length: n }, (_, i) => sk.getVertexPosition(i, new Vector3()).applyMatrix4(b.matrixWorld));
};

test("skinnable: one moving material is one draw across its groups, and every piece follows its own node", () => {
  const { root, shaft, runner, s1, s2, r1, r2, sOak, static1, static2 } = machinery();
  const r = batchMeshes(root, [shaft, runner], { skinnable: (m) => m.name !== "oak" });
  const skinned = r.meshes.filter((m) => m.userData.skinned);
  assert.equal(skinned.length, 1); // the iron on the shaft and the runner
  const iron = skinned[0];
  assert.equal(iron.parent, root);
  // By identity (a deep compare of three's objects walks their parent/child links without end).
  const members = iron.userData.members as Mesh[];
  assert.equal(members.length, 4);
  assert.ok([s1, s2, r1, r2].every((m) => members.includes(m)));
  for (const m of [s1, s2, r1, r2]) assert.equal(m.userData.batchedInto, iron);
  // The static iron is a plain batch, as before; the shaft's oak is alone (one mesh), drawn itself.
  assert.ok(r.meshes.some((m) => !m.userData.skinned && m.parent === root && m.userData.members.includes(static1) && m.userData.members.includes(static2)));
  assert.equal(drawn(sOak), true);
  // Turn the shaft and spin the runner on it: each merged vertex lands on its original's.
  shaft.rotation.set(0, 1.3, 0); runner.rotation.set(0.9, 0, 0.2);
  root.updateMatrixWorld(true);
  const want = members.flatMap(worldVerts), got = skinnedVerts(iron);
  assert.equal(got.length, want.length);
  got.forEach((v, i) => assert.ok(v.distanceTo(want[i]) < 1e-5, `vertex ${i}: ${v.toArray()} vs ${want[i].toArray()}`));
  assert.equal(iron.frustumCulled, false);
});

test("skinnable merges split by zone, skip transparent materials, and a material on one mover stays its plain batch", () => {
  const { root, shaft, runner, s1, s2, r1, r2, rGlass, sGlass } = machinery();
  const inside = new Set<Mesh>([s1, r1]);
  const r = batchMeshes(root, [shaft, runner], { skinnable: () => true, zone: (m) => (inside.has(m) ? "in" : "out") });
  const skinned = r.meshes.filter((m) => m.userData.skinned);
  assert.deepEqual(skinned.map((m) => [m.userData.zone, (m.userData.members as Mesh[]).length]).sort(), [["in", 2], ["out", 2]]);
  assert.ok(skinned.every((m) => !(m.userData.members as Mesh[]).some((x) => x === rGlass || x === sGlass)));
  // Glass on two movers, one piece each: never skinned, each drawn itself.
  assert.equal(drawn(rGlass), true); assert.equal(drawn(sGlass), true);
  // Not pickable: picks and the probe test the originals.
  for (const b of r.meshes) { const hits: unknown[] = []; b.raycast(new (class { ray = null; })() as never, hits as never); assert.equal(hits.length, 0); }
  // Off and on again (the grey comparison) covers the skinned ones too.
  r.enable(false);
  assert.ok([s1, s2, r1, r2].every(drawn));
  r.enable(true);
  assert.ok(![s1, s2, r1, r2].some(drawn));
});

// The stage windows are mirrored meshes (scale -1): three.js turns their faces for an object, not for a merged batch,
// so until 7 December they drew inside-out.
test("a mirrored member's triangles still face outward in both merges", () => {
  const root = new Group(), mat = new MeshStandardMaterial({ name: "paint" });
  const plain = new Mesh(new BoxGeometry(1, 1, 1), mat);
  const mirrored = new Mesh(new BoxGeometry(0.5, 0.6, 0.7), mat);
  mirrored.position.set(3, 0.2, -1); mirrored.rotation.y = 0.4; mirrored.scale.x = -1;
  root.add(plain, mirrored);
  root.updateMatrixWorld(true);
  for (const merged of [mergeInto(root, mat, [plain, mirrored]), mergeSkinned(root, mat, [plain, mirrored], () => root)]) {
    const g = merged!.geometry, P = g.attributes.position as BufferAttribute, N = g.attributes.normal as BufferAttribute, I = g.index!;
    assert.equal(I.count, 72);
    const a = new Vector3(), b = new Vector3(), c = new Vector3(), n = new Vector3();
    for (let t = 0; t < I.count; t += 3) {
      a.fromBufferAttribute(P, I.getX(t)); b.fromBufferAttribute(P, I.getX(t + 1)); c.fromBufferAttribute(P, I.getX(t + 2));
      n.fromBufferAttribute(N, I.getX(t));
      assert.ok(b.sub(a).cross(c.sub(a)).dot(n) > 0, `triangle ${t / 3} faces inward`);
    }
  }
});

test("a projected part's grain UV (uv2) comes through both merges as it was; members that differ in it don't merge", () => {
  // On its grain UVs (the library sets LIB_GRAIN_UV on such a slot before anything batches): the material reads uv2.
  const mat = new MeshStandardMaterial({ name: "lib:exterior-projected/stage-deck" });
  mat.defines = { LIB_GRAIN_UV: "" };
  const withUv2 = (x: number, seed: number) => {
    const g = new BoxGeometry(1, 1, 1), n = g.attributes.position.count;
    g.setAttribute("uv2", new Attr(Float32Array.from({ length: n * 2 }, (_, i) => seed + i * 0.25), 2));
    const m = new Mesh(g, mat); m.position.set(x, 0, 0); return m;
  };
  const root = new Group(), a = withUv2(2, 0), b = withUv2(-2, 100);
  root.add(a, b);
  const want = [a, b].flatMap((m) => Array.from((m.geometry.attributes.uv2 as BufferAttribute).array as Float32Array));
  for (const merged of [mergeInto(root, mat, [a, b]), mergeSkinned(root, mat, [a, b], () => root)]) {
    assert.ok(merged);
    assert.deepEqual(Array.from(merged!.geometry.attributes.uv2.array as Float32Array), want);
  }
  const plain = new Mesh(new BoxGeometry(1, 1, 1), mat);
  root.add(plain);
  assert.equal(mergeInto(root, mat, [a, plain]), null);
  assert.equal(mergeSkinned(root, mat, [a, plain], () => root), null);
});

test("an unused TEXCOORD_2 doesn't stop a merge; ?uv2merge=off keeps them apart; a material that reads it (LIB_GRAIN_UV) needs it on every member", () => {
  const plain = new MeshStandardMaterial(), grain = new MeshStandardMaterial();
  const strict = mergeRules.strictUv2;
  grain.defines = { LIB_GRAIN_UV: "" };
  const withUv2 = (mat: MeshStandardMaterial) => { const g = new BoxGeometry(1, 1, 1); g.setAttribute("uv2", new Attr(new Float32Array(g.attributes.position.count * 2), 2)); return new Mesh(g, mat); };
  const root = new Group(), a = withUv2(plain), b = new Mesh(new BoxGeometry(1, 1, 1), plain);
  b.position.set(2, 0, 0);
  root.add(a, b);
  root.updateMatrixWorld(true);
  mergeRules.strictUv2 = true; // release 9's rule (?uv2merge=off): they stay apart
  assert.equal(mergeInto(root, plain, [a, b]), null);
  mergeRules.strictUv2 = false;
  const merged = mergeInto(root, plain, [a, b]);
  assert.ok(merged, "a plain material's members merge across TEXCOORD_2");
  assert.equal(merged!.geometry.attributes.uv2, undefined, "and the merge carries no TEXCOORD_2");
  const c = withUv2(grain), d = new Mesh(new BoxGeometry(1, 1, 1), grain), e = withUv2(grain);
  root.add(c, d, e);
  assert.equal(mergeInto(root, grain, [c, d]), null, "a grain material's members without TEXCOORD_2 stay apart");
  assert.ok(mergeInto(root, grain, [c, e])?.geometry.attributes.uv2, "and with it on every member they merge, keeping it");
  mergeRules.strictUv2 = strict;
});
