// node --test tools/bake-surface.test.ts : bake-static's surface match sees a cut opening (1 Dec: the drive-floor bake's
// thatch, made before the flat-2 stage door, matched the live thatch "within 0.0 mm" by vertices alone).
import { test } from "node:test";
import assert from "node:assert/strict";
import { BufferAttribute, BufferGeometry, Mesh, Vector3 } from "three";
import { offSurface, surfacePoints } from "./bake-surface.ts";

const mesh = (tris: [number, number][][]) => {
  const g = new BufferGeometry();
  g.setAttribute("position", new BufferAttribute(new Float32Array(tris.flat().flatMap(([x, z]) => [x, 0, z])), 3));
  const m = new Mesh(g);
  m.updateMatrixWorld(true);
  return m;
};
// A 2 m square, two triangles.
const square = mesh([[[-1, -1], [1, -1], [1, 1]], [[-1, -1], [1, 1], [-1, 1]]]);
// The same square split along the other diagonal.
const square2 = mesh([[[-1, -1], [1, -1], [-1, 1]], [[1, -1], [1, 1], [-1, 1]]]);
// The same square with a 0.5 m opening cut in its middle: every vertex lies on the plain square, and the plain square's
// vertices on it, so a vertex-only measure says they match.
const O: [number, number][] = [[-1, -1], [1, -1], [1, 1], [-1, 1]], I: [number, number][] = [[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]];
const holed = mesh([0, 1, 2, 3].flatMap((k) => { const j = (k + 1) % 4; return [[O[k], O[j], I[j]], [O[k], I[j], I[k]]]; }));

/** The old measure: vertices of `from` against the surface of `to` (here every surface is the plane y = 0 within |x|,|z| <= 1). */
function vertexOff(from: Mesh, to: Mesh): number {
  let off = 0;
  const P = from.geometry.attributes.position;
  for (let i = 0; i < P.count; i++) off = Math.max(off, offSurface([mesh([[[P.getX(i), P.getZ(i)], [P.getX(i), P.getZ(i)], [P.getX(i), P.getZ(i)]]])], [to], Infinity, 10));
  return off;
}

test("a cut opening: vertices match both ways, the surfaces don't", () => {
  assert.ok(vertexOff(square, holed) < 1e-6 && vertexOff(holed, square) < 1e-6, "the vertex-only measure is blind to the opening");
  const off = offSurface([square], [holed]);
  assert.ok(off > 0.2 && off <= 0.25 + 1e-6, `the plain square's points over the opening lie ${off.toFixed(3)} m off (about its half-width, 0.25 m)`);
  assert.ok(offSurface([holed], [square]) < 1e-6, "the holed square lies on the plain one");
});

test("the same surface triangulated differently matches", () => {
  assert.ok(Math.max(offSurface([square], [square2]), offSurface([square2], [square])) < 1e-6);
});

test("points cover a triangle at about area / spacing^2, a long thin one included", () => {
  const sliver = mesh([[[0, 0], [10, 0], [5, 0.01]]]); // 10 m long, 1 cm high: 0.05 m^2
  const n = [...surfacePoints(sliver, 0.02)].length;
  assert.ok(n <= 2 * (10 / 0.02) + 4, `${n} points (a grid set by the long edge both ways would take ~125,000)`);
  const big = mesh([[[0, 0], [1, 0], [0, 1]]]); // 0.5 m^2
  const pts = Array.from(surfacePoints(big, 0.02), (p) => p.clone()); // it yields one vector, reused
  assert.ok(pts.length >= 0.5 / 0.02 ** 2 && pts.length <= 4 * 0.5 / 0.02 ** 2, `${pts.length} points for 0.5 m^2`);
  // Every spot of it within the spacing of a point measured (a 41 x 41 probe grid over the triangle).
  let worst = 0;
  for (let i = 0; i <= 40; i++) for (let j = 0; j <= 40 - i; j++) {
    const q = new Vector3(i / 40, 0, j / 40);
    worst = Math.max(worst, Math.min(...pts.map((p) => p.distanceTo(q))));
  }
  assert.ok(worst <= 0.02, `worst gap ${worst.toFixed(4)} m`);
});
