// node --test src/model/bvh.test.ts : two geometries sharing one index buffer (as GLTFLoader gives Blender's
// de-duplicated accessors) each keep a correct BVH once ownIndex has run before each build.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BufferAttribute, BufferGeometry, Triangle, Vector3 } from "three";
import { MeshBVH } from "three-mesh-bvh";
import { ownIndex } from "./bvh.ts";

// Two meshes with the same topology (one shared index) and unrelated vertex positions, as a de-duplicated accessor
// gives two different props; a seeded generator keeps the test repeatable.
function rng(seed: number) { return () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646; }
function pair(): [BufferGeometry, BufferGeometry] {
  const tris = 2000, verts = tris * 3, idx = new BufferAttribute(new Uint32Array(Array.from({ length: verts }, (_, i) => i)), 1);
  const mesh = (seed: number) => {
    const r = rng(seed), a = new Float32Array(verts * 3);
    for (let t = 0; t < tris; t++) {
      const cx = r() * 10, cy = r() * 10, cz = r() * 10;
      for (let k = 0; k < 3; k++) a.set([cx + (r() - 0.5) * 0.3, cy + (r() - 0.5) * 0.3, cz + (r() - 0.5) * 0.3], (t * 3 + k) * 3);
    }
    const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(a, 3)); g.setIndex(idx); return g;
  };
  return [mesh(7), mesh(99)];
}
/** The true nearest distance, triangle by triangle (current index and positions). */
function brute(g: BufferGeometry, p: Vector3): number {
  const P = g.attributes.position, I = g.index!, t = new Triangle(), q = new Vector3();
  let best = Infinity;
  for (let i = 0; i < I.count; i += 3) {
    t.a.fromBufferAttribute(P, I.getX(i)); t.b.fromBufferAttribute(P, I.getX(i + 1)); t.c.fromBufferAttribute(P, I.getX(i + 2));
    best = Math.min(best, t.closestPointToPoint(p, q).distanceTo(p));
  }
  return best;
}
const probes = Array.from({ length: 40 }, (_, i) => { const r = rng(1000 + i); return new Vector3(r() * 10, r() * 10, r() * 10); });
const wrong = (bvh: MeshBVH, g: BufferGeometry) => probes.filter((p) => Math.abs(bvh.closestPointToPoint(p)!.distance - brute(g, p)) > 1e-5).length;

test("a shared index scrambles the first BVH; ownIndex keeps both right", () => {
  {
    const [a, b] = pair();
    const ba = new MeshBVH(a);
    assert.equal(wrong(ba, a), 0, "right before the second build");
    new MeshBVH(b);
    assert.ok(wrong(ba, a) > 0, "the second build on the shared index breaks the first BVH (the hazard reproduces)");
  }
  {
    const [a, b] = pair();
    const ba = new MeshBVH(ownIndex(a)), bb = new MeshBVH(ownIndex(b));
    assert.notEqual(a.index, b.index, "the second geometry got its own index");
    assert.equal(wrong(ba, a), 0); assert.equal(wrong(bb, b), 0);
  }
});
