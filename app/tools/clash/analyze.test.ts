// node --test tools/clash/analyze.test.ts : the clash gate's inside test and depth against shapes with known answers.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Group, LatheGeometry, TorusGeometry, Vector2, Vector3, BoxGeometry, Mesh, MeshBasicMaterial } from "three";
import { MeshBVH } from "three-mesh-bvh";
import { alternativeOf, exclusive, inside } from "./analyze.ts";

test("inside a torus's tube; outside it, in its hole and beyond", () => {
  const g = new TorusGeometry(1.0, 0.25, 32, 96); // in the XY plane, tube radius 0.25 round a 1.0 m circle
  const bvh = new MeshBVH(g);
  assert.equal(inside(bvh, new Vector3(1.0, 0, 0)), true, "tube centre");
  assert.equal(inside(bvh, new Vector3(0, 1.1, 0.05)), true, "near the tube wall, inside");
  assert.equal(inside(bvh, new Vector3(0, 0, 0)), false, "the hole's centre");
  assert.equal(inside(bvh, new Vector3(1.4, 0, 0)), false, "just beyond the tube");
  assert.equal(inside(bvh, new Vector3(0.7, 0, 0)), false, "just inside the hole");
  assert.equal(inside(bvh, new Vector3(1.0, 0, 0.3)), false, "just above the tube");
});

test("a thick tube (a bed's curb ring): inside its wall, not in its bore or beside it", () => {
  // Lathe a closed rectangle (r 1.23..1.37, y 0..0.3) round Y: a closed ring like bed-n_1.
  const prof = [new Vector2(1.23, 0), new Vector2(1.37, 0), new Vector2(1.37, 0.3), new Vector2(1.23, 0.3), new Vector2(1.23, 0)];
  const g = new LatheGeometry(prof, 96);
  const bvh = new MeshBVH(g);
  assert.equal(inside(bvh, new Vector3(1.30, 0.15, 0)), true);
  assert.equal(inside(bvh, new Vector3(0, 0.15, 1.30)), true);
  assert.equal(inside(bvh, new Vector3(1.10, 0.15, 0)), false, "in the bore, 13 cm from the wall");
  assert.equal(inside(bvh, new Vector3(1.51, 0.15, 0)), false, "outside, 14 cm from the wall");
  assert.equal(inside(bvh, new Vector3(1.30, 0.45, 0)), false, "above the wall");
  assert.equal(inside(bvh, new Vector3(0, 0.15, 0)), false, "the centre");
});

test("depth: a box's vertex 5 cm into another box reads 5 cm", () => {
  const a = new BoxGeometry(1, 1, 1);
  const bvh = new MeshBVH(a);
  const p = new Vector3(0.45, 0, 0);
  assert.equal(inside(bvh, p), true);
  const r = bvh.closestPointToPoint(p, { point: new Vector3(), distance: 0, faceIndex: 0 })!;
  assert.ok(Math.abs(r.distance - 0.05) < 1e-6, `${r.distance}`);
  void Mesh; void MeshBasicMaterial;
});

test("a sail's cloth settings are alternatives: never paired with each other, always with the rest", () => {
  const sail = new Group(); sail.name = "part:sail-1";
  const vol = new Group(); vol.name = "cloth:vol";
  const halve = new Group(); halve.name = "cloth:halve";
  const spread = new Mesh(new BoxGeometry()), bundle = new Mesh(new BoxGeometry()), half = new Mesh(new BoxGeometry()), lattice = new Mesh(new BoxGeometry());
  vol.add(spread, bundle); halve.add(half); sail.add(vol, halve, lattice);
  assert.equal(alternativeOf(spread), "cloth:vol");
  assert.equal(alternativeOf(half), "cloth:halve");
  assert.equal(alternativeOf(lattice), null);
  const m = (o: Mesh, part = "sail-1") => ({ part, alt: alternativeOf(o) });
  assert.equal(exclusive(m(spread), m(half)), true, "two settings of one sail: never shown together");
  assert.equal(exclusive(m(spread), m(bundle)), false, "one setting's spread cloth and its furled bundle: shown together");
  assert.equal(exclusive(m(half), m(lattice)), false, "a setting against the lattice: checked");
  assert.equal(exclusive(m(spread), m(half, "sail-2")), false, "different sails: checked");
});
