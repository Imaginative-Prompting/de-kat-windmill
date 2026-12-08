// The stage's safety gate as a fence on the stage paths (release 7). The 2052-t25 frame shows a green steel-framed mesh
// gate closed across the stage deck at corner c2; the model build models it, fixed shut, under part:stage in a node named
// `stage-gate`. The tour adapts to the mill: the stage paths (cap-framed, so they turn with the cap) may not pass it, so
// the camera turns back short of it on whichever side it is (tour-camera.ts, Fence). Shared by the app and the clash
// gate, so both measure the same thing.
//
// The distance is HORIZONTAL, to the gate's footprint: it is waist-high (0.96 m) and a stage eye passes ~0.5 m over its
// top rail, so a 3D clearance would let the camera glide over a closed gate.

import { Vector3 } from "three";
import type { Mesh, Object3D } from "three";
import { nodeName } from "../model/mill.ts";
import type { Fence } from "./tour-camera.ts";
import type { Track } from "./types.ts";

/** The gate's node name in the model. */
export const GATE_NODE = "stage-gate";
/** How close the camera may come to it, horizontally, m (a visitor's room before a barrier). */
export const GATE_CLEAR_M = 0.6;

/**
 * The horizontal distance from a point to a thin upright panel's footprint, from the panel's world points: their
 * principal horizontal axis is its length, the spread across it its thickness. Negative inside the panel.
 */
export function footprintDistance(points: readonly Vector3[]): (p: Vector3) => number {
  let cx = 0, cz = 0;
  for (const q of points) { cx += q.x; cz += q.z; }
  cx /= points.length; cz /= points.length;
  let xx = 0, xz = 0, zz = 0;
  for (const q of points) { const dx = q.x - cx, dz = q.z - cz; xx += dx * dx; xz += dx * dz; zz += dz * dz; }
  // The larger eigenvector of the 2x2 covariance: the panel's long axis.
  const ang = 0.5 * Math.atan2(2 * xz, xx - zz), ux = Math.cos(ang), uz = Math.sin(ang);
  let lo = Infinity, hi = -Infinity, across = 0;
  for (const q of points) {
    const a = (q.x - cx) * ux + (q.z - cz) * uz, b = -(q.x - cx) * uz + (q.z - cz) * ux;
    lo = Math.min(lo, a); hi = Math.max(hi, a); across = Math.max(across, Math.abs(b));
  }
  // The footprint: a rectangle, `lo..hi` along the axis and `±across` over it.
  return (p) => {
    const a = (p.x - cx) * ux + (p.z - cz) * uz, b = Math.abs(-(p.x - cx) * uz + (p.z - cz) * ux);
    const dA = Math.max(lo - a, 0, a - hi), dB = Math.max(b - across, 0);
    if (dA === 0 && dB === 0) return -Math.min(a - lo, hi - a, across - b); // inside: minus the depth
    return Math.hypot(dA, dB);
  };
}

/** The gates' nodes, by id: every part carrying extras.gate (hinged, contract "The stage gates"), and a plain
 * `stage-gate` node (fixed, before release 7). */
export function gateNodes(root: Object3D): Map<string, Object3D> {
  const out = new Map<string, Object3D>();
  root.traverse((o) => {
    const n = nodeName(o), id = n.startsWith("part:") ? n.slice(5) : n;
    if (out.has(id)) return;
    if ((n.startsWith("part:") && o.userData?.gate) || n === `part:${GATE_NODE}` || n === GATE_NODE) out.set(id, o);
  });
  return out;
}

/** The first gate's node (part:stage-gate or a plain `stage-gate`), or null. */
export function gateNode(root: Object3D): Object3D | null {
  const all = gateNodes(root);
  return all.get(GATE_NODE) ?? all.values().next().value ?? null;
}

/** The first gate's world points, or null when the model has no gate. */
export function gatePoints(root: Object3D): Vector3[] | null {
  const gate = gateNode(root);
  return gate ? nodePoints(gate) : null;
}

/** A node's world points (its meshes' vertices), or null with fewer than 3. */
export function nodePoints(gate: Object3D): Vector3[] | null {
  const pts: Vector3[] = [];
  gate.updateWorldMatrix(true, true);
  gate.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const pos = m.geometry.attributes.position;
    for (let i = 0; i < pos.count; i++) pts.push(new Vector3().fromBufferAttribute(pos, i).applyMatrix4(m.matrixWorld));
  });
  return pts.length >= 3 ? pts : null;
}

/** The paths the gate fences: the stage's (they walk the deck it closes). */
export const fencedTracks = (tracks: readonly Track[]): Track[] => tracks.filter((t) => t.section === "stage" && t.kind === "path");

export interface HingedFence { distance: (p: Vector3) => number; version: () => number; settled?: (p: Vector3) => number }
/** The fences the model's gates put on its stage paths, one per gate per path (none without a gate): a hinged gate's
 * controller's distance (gate.ts: the closed leaf, the swing's sector before and while it swings), by its id; a gate
 * without one (fixed, or hinged without zones: it stays closed) by its footprint. Between two closed gates the camera
 * keeps the stretch between them (tour-camera.ts: any fence blocks). */
export function gateFences(root: Object3D, tracks: readonly Track[], hinged: Readonly<Record<string, HingedFence>> = {}): Fence[] {
  const out: Fence[] = [];
  for (const [id, node] of gateNodes(root)) {
    const h = hinged[id];
    const distance = h?.distance ?? (() => { const pts = nodePoints(node); return pts ? footprintDistance(pts) : null; })();
    if (!distance) continue;
    for (const t of fencedTracks(tracks)) out.push({ track: t.id, distance, clearM: GATE_CLEAR_M, ...(h ? { version: h.version } : {}), ...(h?.settled ? { settled: h.settled } : {}) });
  }
  return out;
}
