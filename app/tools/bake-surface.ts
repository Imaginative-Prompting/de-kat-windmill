// How far one surface lies from another, for bake-static.ts (WP-23): is the geometry a bake lights the geometry the
// shipped model has? Measured at points over every triangle, not only at vertices (1 Dec): an opening cut into a face
// of the bake (the flat-2 stage door through the thatch, model drop 40882ee, after the 09:52 drive-floor bake) leaves
// every vertex of each surface on the other one, so the two matched "within 0.0 mm" and the bake drew thatch across
// the live model's doorway (found by the app check's window-gain test).
import { Matrix4, Vector3 } from "three";
import type { Mesh } from "three";
import { MeshBVH } from "three-mesh-bvh";
import { ownIndex } from "../src/model/bvh.ts";

/** Spacing of the points measured over each surface (metres): a hole or added piece wider than about 1.5x it is found. */
export const SAMPLE_M = 0.02;

/**
 * Every point measured on a mesh (world space): each triangle in rows across its height from its longest edge, rows and
 * the points along each no further apart than `spacing`, so any spot of the surface lies within about `spacing` of a
 * point measured, at about area / spacing^2 points (a grid set by the longest edge in both directions cost a long, thin
 * triangle its length squared: 165 M points for stage-exterior, against ~14 M this way). It yields one vector, reused:
 * copy a point to keep it.
 */
export function* surfacePoints(m: Mesh, spacing = SAMPLE_M): Generator<Vector3> {
  const pos = m.geometry.attributes.position, idx = m.geometry.index;
  const tris = (idx ? idx.count : pos.count) / 3;
  const v = [new Vector3(), new Vector3(), new Vector3()], ab = new Vector3(), ac = new Vector3(), pa = new Vector3(), pb = new Vector3(), p = new Vector3();
  for (let t = 0; t < tris; t++) {
    for (let k = 0; k < 3; k++) v[k].fromBufferAttribute(pos, idx ? idx.getX(3 * t + k) : 3 * t + k).applyMatrix4(m.matrixWorld);
    // a-b the longest edge, c the apex.
    const e = [v[0].distanceTo(v[1]), v[1].distanceTo(v[2]), v[2].distanceTo(v[0])], l = e.indexOf(Math.max(...e));
    const a = v[l], b = v[(l + 1) % 3], c = v[(l + 2) % 3];
    const L = a.distanceTo(b), h = L > 0 ? ab.subVectors(b, a).cross(ac.subVectors(c, a)).length() / L : 0;
    const rows = Math.max(1, Math.ceil(h / spacing));
    for (let j = 0; j <= rows; j++) {
      const f = j / rows, n = Math.max(1, Math.ceil((L * (1 - f)) / spacing));
      pa.copy(a).lerp(c, f); pb.copy(b).lerp(c, f);
      for (let i = 0; i <= n; i++) yield p.copy(pa).lerp(pb, i / n);
    }
  }
}

/**
 * Furthest any point of `from`'s surface lies from the surface of `to` (world space). Stops measuring once past
 * `enough` (already far off) and returns what it has.
 */
export function offSurface(from: Mesh[], to: Mesh[], enough = Infinity, spacing = SAMPLE_M): number {
  const targets = to.map((m) => ({ bvh: new MeshBVH(ownIndex(m.geometry)), inv: new Matrix4().copy(m.matrixWorld).invert(), s: m.matrixWorld.getMaxScaleOnAxis() }));
  const q = new Vector3();
  const hit = { point: new Vector3(), distance: 0, faceIndex: 0 };
  let off = 0;
  for (const m of from) {
    for (const p of surfacePoints(m, spacing)) {
      let best = Infinity;
      for (const t of targets) {
        const r = t.bvh.closestPointToPoint(q.copy(p).applyMatrix4(t.inv), hit, 0, best / t.s);
        if (r) best = Math.min(best, r.distance * t.s);
      }
      off = Math.max(off, best);
      if (off > enough) return off;
    }
  }
  return off;
}
