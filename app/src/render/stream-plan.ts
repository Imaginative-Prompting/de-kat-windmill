// Which library materials each camera track sees, how sharp they need to be, and the order to stream their full maps in
// (3c, progressive loading): the current track's first, the most demanding first, then the other tracks', nearest track
// first. A material is seen from an eye when a ray to a point on one of its meshes hits that mesh first (not "something
// near it": from outside, the shed's interior boards sit 5 cm behind the tarred ones). What it needs there is the screen
// pixels one texture repeat covers (focal length in pixels × tile size / distance): a texture with fewer texels than
// that looks soft; one with more is sampled at a smaller mip anyway. A 2 m pantile 40 m off covers ~70 px on a phone,
// so its 128 px preview already is everything the GPU would sample.

import { Raycaster, Vector3 } from "three";
import type { BufferAttribute, Frustum, Mesh } from "three";

/** A slot: its meshes, and one texture repeat's size in metres (null for a 0..1 chart: the chart spans its mesh). */
export interface PlanSlot { key: string; meshes: readonly Mesh[]; tileM: number | null }

/** An eye: where, and its focal length in device pixels (screen height / (2 tan(fov/2))). */
/** An eye: where it stands and its focal length in device pixels; with a `frustum`, it sees only what is inside it (the
 * first view's shares: the opening frame, not everything round the track's points). */
export interface Eye { position: Vector3; fpx: number; frustum?: Frustum }

interface Sample { mesh: Mesh; radius: number; tileM: number; points: Vector3[] }

/** Rays per planner step: a slice ends between steps, so a step stays well under a frame's spare time. */
export const RAYS_PER_STEP = 64;

export class StreamPlanner {
  private ray = new Raycaster();
  private samples = new Map<string, Sample[]>();
  private occluders: Mesh[];

  /**
   * @param slots the library's slots and their meshes (world matrices current)
   * @param occluders every visible mesh, BVH-accelerated (probe.ts installs three-mesh-bvh's raycast)
   */
  constructor(slots: readonly PlanSlot[], occluders: Mesh[], opts: { meshesPerSlot?: number } = {}) {
    this.occluders = occluders;
    this.ray.firstHitOnly = true;
    this.ray.layers.enableAll(); // batched originals sit on a hidden layer (batch.ts)
    const per = opts.meshesPerSlot ?? 8;
    for (const s of slots) {
      const withR = s.meshes.map((mesh) => {
        if (!mesh.geometry.boundingSphere) mesh.geometry.computeBoundingSphere();
        return { mesh, radius: mesh.geometry.boundingSphere!.radius * mesh.matrixWorld.getMaxScaleOnAxis() };
      });
      // The biggest meshes, then an even spread of the rest.
      withR.sort((a, b) => b.radius - a.radius);
      const big = withR.slice(0, Math.ceil(per / 2));
      const rest = withR.slice(big.length);
      const step = Math.max(1, rest.length / Math.max(1, per - big.length));
      const chosen = [...big];
      for (let i = 0; i < rest.length && chosen.length < per; i += step) chosen.push(rest[Math.floor(i)]);
      this.samples.set(s.key, chosen.map(({ mesh, radius }) => {
        const tileM = s.tileM ?? 2 * radius;
        return { mesh, radius, tileM, points: surfacePoints(mesh) };
      }));
    }
  }

  /**
   * The texels each slot needs from these eyes: the most screen pixels one of its texture repeats covers where it's seen
   * (0 = unseen). A generator, so long plans can be cut into slices.
   */
  *scores(eyes: readonly Eye[]): Generator<void, Map<string, number>, void> {
    const out = new Map<string, number>();
    const dir = new Vector3();
    let rays = 0;
    for (const [key, list] of this.samples) {
      let best = 0;
      for (const s of list) for (const eye of eyes) for (const pt of s.points) {
        dir.subVectors(pt, eye.position);
        const len = dir.length();
        const need = (eye.fpx * s.tileM) / Math.max(len, 0.25);
        if (need <= best) continue; // can't beat what this slot already needs
        this.ray.set(eye.position, dir.divideScalar(len));
        this.ray.near = 0;
        this.ray.far = len + 0.05;
        const hit = this.ray.intersectObjects(this.occluders, false)[0];
        if (!hit || hit.object === s.mesh || hit.distance >= len - 0.03) best = need;
        // A step every RAYS_PER_STEP rays (release 9): one slot's eyes and points ran to tens of ms in one step, past
        // any slice it was given (the frames after the reveal hitched while the rest planned). Same rays, same order.
        if (++rays % RAYS_PER_STEP === 0) yield;
      }
      out.set(key, best);
      yield;
    }
    return out;
  }

  /**
   * How much of each of these slots the eyes see: the share of (eye, point) pairs with a clear line (0..1). A material
   * seen only in glimpses (a roof through a window, the cap up the shaft) has a small share: the first view needn't wait
   * for it. A generator, so it can be cut into slices.
   */
  *shares(eyes: readonly Eye[], keys: readonly string[]): Generator<void, Map<string, number>, void> {
    const out = new Map<string, number>();
    const dir = new Vector3();
    let rays = 0;
    for (const key of keys) {
      const list = this.samples.get(key) ?? [];
      let seen = 0, total = 0;
      for (const s of list) for (const eye of eyes) for (const pt of s.points) {
        total++;
        if (eye.frustum && !eye.frustum.containsPoint(pt)) continue;
        dir.subVectors(pt, eye.position);
        const len = dir.length();
        this.ray.set(eye.position, dir.divideScalar(len));
        this.ray.near = 0;
        this.ray.far = len + 0.05;
        const hit = this.ray.intersectObjects(this.occluders, false)[0];
        if (!hit || hit.object === s.mesh || hit.distance >= len - 0.03) seen++;
        if (++rays % RAYS_PER_STEP === 0) yield;
      }
      out.set(key, total ? seen / total : 0);
      yield;
    }
    return out;
  }

  /** The shares, all at once. */
  sharesNow(eyes: readonly Eye[], keys: readonly string[]): Map<string, number> {
    const g = this.shares(eyes, keys);
    for (;;) {
      const r = g.next();
      if (r.done) return r.value;
    }
  }

  /** The same, all at once. */
  scoreNow(eyes: readonly Eye[]): Map<string, number> {
    const g = this.scores(eyes);
    for (;;) {
      const r = g.next();
      if (r.done) return r.value;
    }
  }
}

/**
 * The full-tier order: the current track's seen slots, most demanding first; then each other planned track's (nearest
 * track first, by the distance between their eyes' centres), skipping slots already listed. Unplanned and unseen slots
 * aren't listed (the library takes them last).
 */
export function streamOrder(current: string, plans: ReadonlyMap<string, ReadonlyMap<string, number>>, centres: ReadonlyMap<string, Vector3>, likely: readonly string[] = []): { order: string[]; current: number } {
  const out: string[] = [];
  const seen = new Set<string>();
  const add = (plan: ReadonlyMap<string, number> | undefined) => {
    if (!plan) return;
    for (const [k] of [...plan].filter(([, w]) => w > 0).sort((a, b) => b[1] - a[1])) if (!seen.has(k)) { seen.add(k); out.push(k); }
  };
  add(plans.get(current));
  const here = out.length;
  // Then the tracks the visitor is likeliest to pick next (release 8, the review: the next and previous in the list, and
  // the interiors the walk went to), in that order; then the rest, nearest first.
  for (const id of likely) if (id !== current) add(plans.get(id));
  const c = centres.get(current);
  const others = [...plans.keys()].filter((id) => id !== current && !likely.includes(id))
    .sort((a, b) => (c ? centres.get(a)!.distanceTo(c) - centres.get(b)!.distanceTo(c) : 0) || a.localeCompare(b));
  for (const id of others) add(plans.get(id));
  return { order: out, current: here };
}

/**
 * The first view: the slots this plan sees that need more than their preview gives (`previewTexels` for a slot that has
 * one; a slot without a preview needs its full tier wherever it's seen).
 */
export function firstViewSlots(plan: ReadonlyMap<string, number>, previewTexels: (key: string) => number, shares?: ReadonlyMap<string, number>, minShare = 0): string[] {
  return [...plan].filter(([k, need]) => need > 0 && need > previewTexels(k) && (!shares || (shares.get(k) ?? 0) >= minShare)).map(([k]) => k);
}

/**
 * Points spread over a mesh's surface (world space), area-weighted and seeded so a plan is the same every time: more on
 * bigger meshes (4 to 12). Vertices alone won't do: a long shaft's vertices are only at its two ends, under the bed and
 * up in the cap, while the camera sees its middle. Each point sits a centimetre off the surface along its face normal,
 * so a ray to it ends in front of the mesh, not inside it.
 */
export function surfacePoints(mesh: Mesh): Vector3[] {
  const g = mesh.geometry, pos = g.attributes.position as BufferAttribute, idx = g.index;
  const tris = idx ? idx.count / 3 : pos.count / 3;
  if (tris < 1) return [];
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), ab = new Vector3(), ac = new Vector3();
  const vert = (t: number, k: number, out: Vector3) => out.fromBufferAttribute(pos, idx ? idx.getX(t * 3 + k) : t * 3 + k).applyMatrix4(mesh.matrixWorld);
  const cum: number[] = [];
  let total = 0;
  for (let t = 0; t < tris; t++) {
    vert(t, 0, a); vert(t, 1, b); vert(t, 2, c);
    total += ab.subVectors(b, a).cross(ac.subVectors(c, a)).length() / 2;
    cum.push(total);
  }
  if (total <= 0) return [];
  const k = Math.min(12, Math.max(4, Math.ceil(total / 3)));
  let seed = 0x9e3779b9 ^ tris;
  const rand = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  const out: Vector3[] = [];
  for (let i = 0; i < k; i++) {
    const r = ((i + rand()) / k) * total; // stratified over the area
    let lo = 0, hi = tris - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cum[mid] < r) lo = mid + 1; else hi = mid; }
    vert(lo, 0, a); vert(lo, 1, b); vert(lo, 2, c);
    let u = rand(), v = rand();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const p = a.clone().addScaledVector(ab.subVectors(b, a), u).addScaledVector(ac.subVectors(c, a), v);
    const n = ab.subVectors(b, a).cross(ac.subVectors(c, a)).normalize();
    out.push(p.addScaledVector(n, 0.01));
  }
  return out;
}
