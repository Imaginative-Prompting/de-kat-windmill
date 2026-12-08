// The visible set (release 9, the review, 2 Dec): on an outdoor track, the mill's interior-only meshes that no eye on
// that track can see (through a window, a door) are left out of its main pass. Which ones is measured, not guessed:
// tools/visible-set.mjs renders, from every eye 0.5 m along the track, each interior drawable in its own colour behind
// everything else and keeps what shows; it proves the result invisible by pixel diff (the tier swap's bar: max ≤ 29,
// p99 ≤ 3) and writes models/mill-grey.visible.json, keyed by the model's sha-256. The app hides those drawables only
// for its main render, only while the camera rides that track (never in a flight, a fade or the free camera), and puts
// them back at once after it: nothing else ever sees them hidden.
import type { Mesh, Object3D } from "three";
import { Box3, Vector3 } from "three";

/** The shipped model's meshes, numbered in load order (before batching): what a drawable's signature is made of. */
export function indexMeshes(root: Object3D): number {
  let i = 0;
  root.traverse((o) => { if ((o as Mesh).isMesh) o.userData.meshIndex = i++; });
  return i;
}

const sorted = (xs: number[]) => xs.sort((a, b) => a - b).join(",");

/**
 * A drawable's identity across loads of the same model and app: a shipped mesh by its index; a batch by its members'
 * (b:); a lit area's remainder of a batch (r:, set by baked.ts); a lit copy's batch by the area and its copies' indices
 * (u:, set there too). Anything else (sky, water, labels) has none and is never hidden.
 */
export function sigOf(o: Object3D): string | null {
  const u = o.userData;
  if (typeof u.sig === "string") return u.sig;
  let sig: string | null = null;
  const members = u.members as Mesh[] | undefined;
  if (Array.isArray(members) && members.length) {
    if (members.every((m) => typeof m.userData.meshIndex === "number")) sig = `b:${sorted(members.map((m) => m.userData.meshIndex as number))}`;
    else if (members.every((m) => typeof m.userData.copyIndex === "number" && typeof m.userData.area === "string"))
      sig = `u:${members[0].userData.area}:${sorted(members.map((m) => m.userData.copyIndex as number))}`;
  } else if (typeof u.meshIndex === "number") sig = `m:${u.meshIndex}`;
  else if (typeof u.copyIndex === "number" && typeof u.area === "string") sig = `u:${u.area}:${u.copyIndex}`;
  if (sig) u.sig = sig;
  return sig;
}

/** The mill's shell: the base's axis and inner radius, and the stage's height (the interior is inside and below). */
export interface Shell { cx: number; cz: number; r: number; top: number }

export function shellOf(base: Object3D | undefined, stageTop: number): Shell | null {
  if (!base) return null;
  const b = new Box3().setFromObject(base);
  return { cx: (b.min.x + b.max.x) / 2, cz: (b.min.z + b.max.z) / 2, r: (b.max.x - b.min.x) / 2, top: stageTop };
}

const drawn = (o: Object3D) => { for (let p: Object3D | null = o; p; p = p.parent) if (!p.visible) return false; return o.layers.isEnabled(0); };

/**
 * The drawables entirely inside the shell, below the stage: every corner of the world box within the base's radius less
 * 0.3 m (so a mesh that reaches the walls, the base itself, its cladding, windows and doors, never counts), its top
 * 0.1 m under the stage. A skinned batch spans the whole machine and is never one.
 */
export function interiorDrawables(root: Object3D, shell: Shell): Mesh[] {
  const out: Mesh[] = [], p = new Vector3();
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh || !drawn(m) || m.userData.skinned || (m as Mesh & { isSkinnedMesh?: boolean }).isSkinnedMesh || !sigOf(m)) return;
    m.geometry.computeBoundingBox();
    const g = m.geometry.boundingBox!;
    let inside = true, top = -Infinity;
    for (const x of [g.min.x, g.max.x]) for (const y of [g.min.y, g.max.y]) for (const z of [g.min.z, g.max.z]) {
      p.set(x, y, z).applyMatrix4(m.matrixWorld);
      top = Math.max(top, p.y);
      if (Math.hypot(p.x - shell.cx, p.z - shell.cz) > shell.r - 0.3) inside = false;
    }
    if (inside && top < shell.top - 0.1) out.push(m);
  });
  return out;
}

export interface VisibleData { sha256: string; tracks: Record<string, { hidden: string[] }> }

/** Holds the measured sets; hide() leaves a track's out of one render and returns how to put them back. */
export class VisibleSet {
  enabled = true;
  private readonly sets = new Map<string, Set<string>>();
  constructor(data: VisibleData) {
    for (const [id, t] of Object.entries(data.tracks ?? {})) if (t.hidden?.length) this.sets.set(id, new Set(t.hidden));
  }
  has(track: string): boolean { return this.enabled && this.sets.has(track); }
  /** Hides the track's set among what `root` draws now; restore() shows exactly those again. Null when it has none. */
  hide(root: Object3D, track: string): { count: number; restore(): void } | null {
    const set = this.enabled ? this.sets.get(track) : undefined;
    if (!set) return null;
    const off: Object3D[] = [];
    root.traverse((o) => { if ((o as Mesh).isMesh && o.visible) { const s = sigOf(o); if (s && set.has(s)) { o.visible = false; off.push(o); } } });
    return { count: off.length, restore: () => { for (const o of off) o.visible = true; } };
  }
}
