// node tools/gate-zones.ts <model.glb> <out.json>
// The stage gate's reach zones (docs/contract.md "The stage gate"): the cap yaws (degrees from rest, 1° steps) at which
// anything the cap carries comes within MARGIN_M of the CLOSED gate:
// - the sails at ANY sail angle: their swept volume, a solid of revolution about the windshaft's axis (the outermost
//   radius per 2 cm slice along it, sampled along triangle edges, where a distance from a line peaks);
// - the winding wheel at any turn of its own: the same about its axle;
// - the cap's other parts (the tail, its struts, the cap itself): rigid with it, by BVH distance.
// And whether the OPEN gate (flush on the weeg) is clear of all of them at every yaw. Written for gate.ts's rule; the
// asset step re-makes it when the model or this tool changes. Never copied numbers: it follows the gate wherever the
// model puts it.

import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Matrix4, Sphere, Vector3 } from "three";
import type { BufferAttribute, Mesh, Object3D } from "three";
import { loadModel, setState } from "./clash/analyze.ts";
import type { Model } from "./clash/analyze.ts";
import { GATE_PART, gateIds, gateOpenDegOf } from "../src/model/gate.ts";
import type { GateZones, GateZonesFile } from "../src/model/gate.ts";

export const MARGIN_M = 0.1;
const SLICE_M = 0.02, EDGE_STEP_M = 0.02, SURFACE_STEP_M = 0.05;

const under = (o: Object3D, anc: Object3D) => { for (let p: Object3D | null = o; p; p = p.parent) if (p === anc) return true; return false; };
const meshesUnder = (root: Object3D): Mesh[] => { const out: Mesh[] = []; root.traverse((o) => { if ((o as Mesh).isMesh) out.push(o as Mesh); }); return out; };

/** Points over a mesh's surface (world, now), about `step` apart, vertices included. */
function surfacePoints(m: Mesh, step: number): Vector3[] {
  const g = m.geometry, P = g.attributes.position as BufferAttribute, idx = g.index, n = idx ? idx.count : P.count, out: Vector3[] = [];
  const a = new Vector3(), b = new Vector3(), c = new Vector3();
  for (let i = 0; i + 2 < n; i += 3) {
    a.fromBufferAttribute(P, idx ? idx.getX(i) : i).applyMatrix4(m.matrixWorld);
    b.fromBufferAttribute(P, idx ? idx.getX(i + 1) : i + 1).applyMatrix4(m.matrixWorld);
    c.fromBufferAttribute(P, idx ? idx.getX(i + 2) : i + 2).applyMatrix4(m.matrixWorld);
    const k = Math.max(1, Math.ceil(Math.max(a.distanceTo(b), a.distanceTo(c), b.distanceTo(c)) / step));
    for (let u = 0; u <= k; u++) for (let v = 0; v <= k - u; v++) out.push(a.clone().multiplyScalar(1 - (u + v) / k).addScaledVector(b, u / k).addScaledVector(c, v / k));
  }
  return out;
}

/** A spinning assembly's swept volume about its node's own +Y: the outermost radius in each slice along that axis. */
function sweptProfile(axisNode: Object3D, meshes: Mesh[]): { lo: number; r: number[] } {
  const inv = new Matrix4().copy(axisNode.matrixWorld).invert(), pts: { a: number; rho: number }[] = [];
  const p = new Vector3(), q = new Vector3(), e = new Vector3();
  for (const m of meshes) {
    const g = m.geometry, P = g.attributes.position as BufferAttribute, idx = g.index, n = idx ? idx.count : P.count;
    const toAxis = new Matrix4().multiplyMatrices(inv, m.matrixWorld);
    for (let i = 0; i + 2 < n; i += 3) for (const [s, t] of [[0, 1], [1, 2], [2, 0]]) {
      p.fromBufferAttribute(P, idx ? idx.getX(i + s) : i + s).applyMatrix4(toAxis);
      q.fromBufferAttribute(P, idx ? idx.getX(i + t) : i + t).applyMatrix4(toAxis);
      const k = Math.max(1, Math.ceil(p.distanceTo(q) / EDGE_STEP_M));
      for (let j = 0; j <= k; j++) { e.copy(p).lerp(q, j / k); pts.push({ a: e.y, rho: Math.hypot(e.x, e.z) }); }
    }
  }
  let lo = Infinity, hi = -Infinity; // (a loop: millions of samples overflow a spread)
  for (const x of pts) { if (x.a < lo) lo = x.a; if (x.a > hi) hi = x.a; }
  const r = new Array(Math.ceil((hi - lo) / SLICE_M) + 1).fill(-1);
  for (const x of pts) { const i = Math.floor((x.a - lo) / SLICE_M); r[i] = Math.max(r[i], x.rho); }
  return { lo, r };
}

/** Is a world point within `margin` of a swept profile (its axis node as posed now)? */
function nearSwept(axisNode: Object3D, prof: { lo: number; r: number[] }, pts: Vector3[], margin: number): boolean {
  const inv = new Matrix4().copy(axisNode.matrixWorld).invert(), p = new Vector3(), span = Math.ceil(margin / SLICE_M);
  for (const w of pts) {
    p.copy(w).applyMatrix4(inv);
    const i = Math.floor((p.y - prof.lo) / SLICE_M), rho = Math.hypot(p.x, p.z);
    for (let j = i - span; j <= i + span; j++) if (j >= 0 && j < prof.r.length && prof.r[j] >= 0 && rho <= prof.r[j] + margin) return true;
  }
  return false;
}

/** Is any of the points within `margin` of a rigid mesh (by its BVH, posed now)? */
function nearMesh(model: Model, m: Mesh, pts: Vector3[], sph: Sphere, margin: number): boolean {
  const M = model.meshes.find((x) => x.mesh === m);
  if (!M) return false;
  if (!m.geometry.boundingSphere) m.geometry.computeBoundingSphere();
  const ms = m.geometry.boundingSphere!.clone().applyMatrix4(m.matrixWorld);
  if (ms.center.distanceTo(sph.center) > ms.radius + sph.radius + margin) return false;
  const inv = new Matrix4().copy(m.matrixWorld).invert(), scale = m.matrixWorld.getMaxScaleOnAxis(), p = new Vector3();
  const target = { point: new Vector3(), distance: 0, faceIndex: 0 };
  for (const w of pts) { p.copy(w).applyMatrix4(inv); const r = M.bvh.closestPointToPoint(p, target, 0, margin / scale); if (r && r.distance * scale < margin) return true; }
  return false;
}

type Derived = GateZones & { hits: Record<string, number[]> };

/** Every gate's zones (each part carrying extras.gate), by id; a gate whose zones can't be derived is missing. */
export function deriveAllGateZones(model: Model, sha = "", stepDeg = 1, margin = MARGIN_M): Record<string, Derived> {
  const out: Record<string, Derived> = {};
  for (const id of gateIds(model.mill.parts)) { const z = deriveGateZones(model, sha, stepDeg, margin, id); if (z) out[id] = z; }
  return out;
}

/** One gate's zones for a model in memory (the others held closed), or null without that hinged gate. */
export function deriveGateZones(model: Model, sha = "", stepDeg = 1, margin = MARGIN_M, id = GATE_PART): Derived | null {
  const gate = model.mill.parts.get(id), openDeg = gateOpenDegOf(gate);
  const cap = model.mill.parts.get("cap"), shaft = model.mill.parts.get("windshaft"), wheel = model.mill.parts.get("winding-wheel");
  if (!gate || !Number.isFinite(openDeg) || !cap || !shaft) return null;
  const closedAll = Object.fromEntries(gateIds(model.mill.parts).map((g) => [g, 0]));
  setState(model, { sailDeg: 0, capYawDeg: 0, label: "", swings: closedAll });
  const gateMeshes = meshesUnder(gate);
  const closedPts = gateMeshes.flatMap((m) => surfacePoints(m, SURFACE_STEP_M));
  setState(model, { sailDeg: 0, capYawDeg: 0, label: "", swings: { ...closedAll, [id]: openDeg } });
  const openPts = gateMeshes.flatMap((m) => surfacePoints(m, SURFACE_STEP_M));
  const sphOf = (pts: Vector3[]) => new Sphere().setFromPoints(pts);
  const sphClosed = sphOf(closedPts), sphOpen = sphOf(openPts);
  // The spinning assemblies' profiles (posed at rest; a spin about their own axis doesn't change them).
  setState(model, { sailDeg: 0, capYawDeg: 0, label: "", swings: closedAll });
  const sails = sweptProfile(shaft, meshesUnder(shaft));
  const wheelProf = wheel ? sweptProfile(wheel, meshesUnder(wheel)) : null;
  const rigid = meshesUnder(cap).filter((m) => !under(m, shaft) && !(wheel && under(m, wheel)));
  const hits: Record<string, number[]> = { sails: [], "winding-wheel": [], cap: [], open: [] };
  const zonesAt: boolean[] = [];
  for (let y = 0; y < 360; y += stepDeg) {
    setState(model, { sailDeg: 0, capYawDeg: y, label: "", swings: closedAll });
    const s = nearSwept(shaft, sails, closedPts, margin), w = !!wheel && !!wheelProf && nearSwept(wheel, wheelProf, closedPts, margin);
    const c = rigid.some((m) => nearMesh(model, m, closedPts, sphClosed, margin));
    if (s) hits.sails.push(y);
    if (w) hits["winding-wheel"].push(y);
    if (c) hits.cap.push(y);
    zonesAt.push(s || w || c);
    // The open gate, flush on the weeg: nothing may reach it at any yaw.
    if (nearSwept(shaft, sails, openPts, margin) || (wheel && wheelProf && nearSwept(wheel, wheelProf, openPts, margin)) || rigid.some((m) => nearMesh(model, m, openPts, sphOpen, margin))) hits.open.push(y);
  }
  setState(model, { sailDeg: 0, capYawDeg: 0, label: "", swings: closedAll });
  // Runs of reaching yaws, a run over 360 → 0 joined (to > 360).
  const zones: [number, number][] = [];
  const n = zonesAt.length;
  for (let i = 0; i < n; i++) if (zonesAt[i] && !zonesAt[(i - 1 + n) % n]) {
    let j = i;
    while (zonesAt[(j + 1) % n] && j - i < n) j++;
    zones.push([i * stepDeg, j * stepDeg]);
  }
  if (zonesAt.every(Boolean)) zones.splice(0, zones.length, [0, 360]);
  return { model: sha, marginM: margin, stepDeg, zones, openClear: hits.open.length === 0, hits };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const [file, out] = process.argv.slice(2);
  if (!file || !out) { console.error("usage: node tools/gate-zones.ts <model.glb> <out.json>"); process.exit(2); }
  const sha = createHash("sha256").update(readFileSync(file)).digest("hex").slice(0, 16);
  const model = await loadModel(file, fileURLToPath(new URL("../../spec/drive.json", import.meta.url)));
  const ids = gateIds(model.mill.parts), all = deriveAllGateZones(model, sha);
  if (!ids.length) { console.log(`gate-zones: ${file} has no hinged stage gate (a part with extras.gate.open_deg)`); process.exit(0); }
  const file_: GateZonesFile = { model: sha, gates: Object.fromEntries(Object.entries(all).map(([id, { hits, ...z }]) => [id, z])) };
  writeFileSync(out, JSON.stringify(file_, null, 1) + "\n");
  const runs = (ys: number[]) => (ys.length ? `${ys[0]}..${ys[ys.length - 1]} (${ys.length})` : "none");
  let bad = false;
  for (const id of ids) {
    const z = all[id];
    if (!z) { console.log(`gate-zones: ${id}: its zones couldn't be derived (no cap or windshaft?)`); bad = true; continue; }
    console.log(`gate-zones: ${id}: ${z.zones.map(([a, b]) => `${a}°..${b}°`).join(", ") || "none"}; sails ${runs(z.hits.sails)}, winding wheel ${runs(z.hits["winding-wheel"])}, cap ${runs(z.hits.cap)}; open gate ${z.openClear ? "clear" : `REACHED at ${runs(z.hits.open)}`}`);
    if (!z.openClear) bad = true;
  }
  if (bad) process.exit(1);
}
