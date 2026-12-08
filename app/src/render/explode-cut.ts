// Shares a mesh's triangles out among the exploded view's groups (explode-plan.ts). Each connected piece (a post, a
// window, a barrel) goes whole to the group of its centre; a big piece of a part that has cut planes (a thatch skin, a
// floorboard, the stage's ring) is first cut along them, so it parts on a straight line and never along a diagonal of
// its triangles. Pure: the app builds its pieces from it and the clash sampler (tools/explode/sample.mjs) the same ones.

import { assign, cutsFor, cutsSmallPieces, type Cut, type Vec3 } from "./explode-plan.ts";

/** A corner of an output triangle: weights over the source triangle's three vertices. */
export interface Corner { v: [number, number, number]; w: Vec3 }
export type Tri = [Corner, Corner, Corner];

/** A piece this big (its box's diagonal, m) is cut where the part has cut planes. */
export const BIG_M = 1.6;

/**
 * The triangles of one mesh by group. `pos`: its vertex positions in the model's frame (x east, y north, z up), flat.
 * `index`: three vertex ids per triangle. `parts`: the part ids it belongs to, its own first.
 */
export function partition(pos: ArrayLike<number>, index: ArrayLike<number>, parts: readonly string[]): Map<string, Tri[]> {
  const out = new Map<string, Tri[]>();
  const put = (group: string, tri: Tri) => {
    let list = out.get(group);
    if (!list) out.set(group, (list = []));
    list.push(tri);
  };
  const cuts = cutsFor(parts);
  const at = (i: number): Vec3 => [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
  for (const tris of islands(pos, index)) {
    const lo: Vec3 = [Infinity, Infinity, Infinity], hi: Vec3 = [-Infinity, -Infinity, -Infinity];
    for (const t of tris) for (let k = 0; k < 3; k++) {
      const p = at(index[t * 3 + k]);
      for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], p[c]); hi[c] = Math.max(hi[c], p[c]); }
    }
    const big = cuts.length > 0 && (cutsSmallPieces(parts) || Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) > BIG_M);
    const whole = big ? "" : assign(parts, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]);
    for (const t of tris) {
      const v: [number, number, number] = [index[t * 3], index[t * 3 + 1], index[t * 3 + 2]];
      const tri: Tri = [{ v, w: [1, 0, 0] }, { v, w: [0, 1, 0] }, { v, w: [0, 0, 1] }];
      if (!big) { put(whole, tri); continue; }
      const P = v.map(at) as [Vec3, Vec3, Vec3];
      for (const piece of cut(tri, P, cuts)) {
        const c: Vec3 = [0, 0, 0];
        for (const corner of piece) for (let k = 0; k < 3; k++) for (let a = 0; a < 3; a++) c[a] += (corner.w[k] * P[k][a]) / 3;
        put(assign(parts, c), piece);
      }
    }
  }
  return out;
}

/** The connected pieces of a mesh (triangles that share a corner position, to 1 mm), as lists of triangle numbers. */
export function islands(pos: ArrayLike<number>, index: ArrayLike<number>): number[][] {
  const n = pos.length / 3;
  const ids = new Map<string, number>();
  const weld = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const key = `${Math.round(pos[i * 3] * 1000)},${Math.round(pos[i * 3 + 1] * 1000)},${Math.round(pos[i * 3 + 2] * 1000)}`;
    let id = ids.get(key);
    if (id === undefined) ids.set(key, (id = ids.size));
    weld[i] = id;
  }
  const parent = new Int32Array(ids.size).map((_, i) => i);
  const find = (a: number): number => {
    while (parent[a] !== a) a = parent[a] = parent[parent[a]];
    return a;
  };
  const triangles = index.length / 3;
  for (let t = 0; t < triangles; t++) {
    const a = find(weld[index[t * 3]]);
    parent[find(weld[index[t * 3 + 1]])] = a;
    parent[find(weld[index[t * 3 + 2]])] = a;
  }
  const out = new Map<number, number[]>();
  for (let t = 0; t < triangles; t++) {
    const root = find(weld[index[t * 3]]);
    let list = out.get(root);
    if (!list) out.set(root, (list = []));
    list.push(t);
  }
  return [...out.values()];
}

/** One triangle cut by every plane it crosses: the pieces, each wholly on one side of each (winding kept). */
export function cut(tri: Tri, P: [Vec3, Vec3, Vec3], cuts: readonly Cut[]): Tri[] {
  const where = (c: Corner): Vec3 => [0, 1, 2].map((a) => c.w[0] * P[0][a] + c.w[1] * P[1][a] + c.w[2] * P[2][a]) as Vec3;
  let pieces: Tri[] = [tri];
  for (const { n, d } of cuts) {
    const next: Tri[] = [];
    for (const piece of pieces) {
      const s = piece.map((c) => { const p = where(c); return p[0] * n[0] + p[1] * n[1] + p[2] * n[2] - d; });
      if (s.every((v) => v >= -1e-5) || s.every((v) => v <= 1e-5)) { next.push(piece); continue; }
      const front: Corner[] = [], back: Corner[] = [];
      for (let k = 0; k < 3; k++) {
        const a = piece[k], b = piece[(k + 1) % 3], sa = s[k], sb = s[(k + 1) % 3];
        if (sa >= 0) front.push(a);
        if (sa <= 0) back.push(a);
        if ((sa > 0 && sb < 0) || (sa < 0 && sb > 0)) {
          const t = sa / (sa - sb);
          const m: Corner = { v: a.v, w: [0, 1, 2].map((i) => a.w[i] + (b.w[i] - a.w[i]) * t) as Vec3 };
          front.push(m);
          back.push(m);
        }
      }
      for (const poly of [front, back]) for (let k = 1; k + 1 < poly.length; k++) next.push([poly[0], poly[k], poly[k + 1]]);
    }
    pieces = next;
  }
  return pieces;
}
