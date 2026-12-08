// node --test src/render/visible.test.ts : the visible set's identities, its interior rule and its hide/restore.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Mesh, MeshBasicMaterial } from "three";
import { VisibleSet, indexMeshes, interiorDrawables, sigOf } from "./visible.ts";

const box = (x: number, y: number, z: number, s = 0.5) => { const m = new Mesh(new BoxGeometry(s, s, s), new MeshBasicMaterial()); m.position.set(x, y, z); return m; };

test("identities: a shipped mesh by its load index, a batch by its members', a lit copy by its area and place", () => {
  const root = new Group(), a = box(0, 1, 0), b = box(1, 1, 0), c = box(2, 1, 0);
  root.add(a, b, c);
  assert.equal(indexMeshes(root), 3);
  assert.equal(sigOf(a), "m:0");
  const batch = new Mesh(new BoxGeometry(), new MeshBasicMaterial());
  batch.userData.members = [c, a];
  assert.equal(sigOf(batch), "b:0,2");
  const copy = box(0, 0, 0); copy.userData.area = "runners-n"; copy.userData.copyIndex = 7;
  assert.equal(sigOf(copy), "u:runners-n:7");
  const remainder = box(0, 0, 0); remainder.userData.sig = "r:runners-n:1,2";
  assert.equal(sigOf(remainder), "r:runners-n:1,2");
  assert.equal(sigOf(new Mesh()), null); // sky, water, labels: never hidden
});

test("interior: only what lies wholly inside the shell under the stage; a mesh reaching the wall never counts", () => {
  const root = new Group(), inside = box(0, 1, 0), wall = box(3.9, 1, 0), high = box(0, 7.5, 0), out = box(9, 1, 0);
  root.add(inside, wall, high, out);
  indexMeshes(root);
  root.updateMatrixWorld(true);
  const got = interiorDrawables(root, { cx: 0, cz: 0, r: 4, top: 7 });
  assert.deepEqual(got.map((m) => sigOf(m)), [sigOf(inside)]);
  inside.visible = false; // what isn't drawn isn't a candidate
  assert.equal(interiorDrawables(root, { cx: 0, cz: 0, r: 4, top: 7 }).length, 0);
});

test("hide: the track's set off for one render, then exactly those back; other tracks and a disabled set hide nothing", () => {
  const root = new Group(), a = box(0, 1, 0), b = box(1, 1, 0);
  root.add(a, b);
  indexMeshes(root);
  const vs = new VisibleSet({ sha256: "x", tracks: { water: { hidden: ["m:1"] }, dyke: { hidden: [] } } });
  const h = vs.hide(root, "water")!;
  assert.equal(h.count, 1);
  assert.equal(a.visible, true); assert.equal(b.visible, false);
  h.restore();
  assert.equal(b.visible, true);
  assert.equal(vs.hide(root, "dyke"), null);
  assert.equal(vs.hide(root, "runners-open"), null);
  // Something already hidden by others stays theirs: restore() never shows what it didn't hide.
  b.visible = false;
  const h2 = vs.hide(root, "water")!;
  assert.equal(h2.count, 0); h2.restore(); assert.equal(b.visible, false);
  vs.enabled = false;
  assert.equal(vs.hide(root, "water"), null);
});
