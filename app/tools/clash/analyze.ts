// The clash gate's geometry (WP-27: in a realistic model nothing clips into anything else).
// Pure node: loads a GLB, builds a BVH per mesh, and finds where surfaces cross, statically and through the whole range
// of the machine's motion, how deep one part sits inside another, how close meshing teeth come, and whether the camera
// tracks (with their near-plane box) stay clear of everything. tools/clash/check.mjs runs it and writes the reports.

import { readFileSync } from "node:fs";
import { Box3, CatmullRomCurve3, DoubleSide, Group, Line3, Matrix4, Plane, Ray, Vector3 } from "three";
import type { BufferGeometry, Mesh, Object3D } from "three";
import { ExtendedTriangle, MeshBVH } from "three-mesh-bvh";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { gateFences, nodePoints } from "../../src/tour/fence.ts";
import { GateController, HYST_DEG, LEAD_DEG, gateIds, gateOpenDegOf, gatePlan, inZones } from "../../src/model/gate.ts";
import type { GateZones } from "../../src/model/gate.ts";
import type { Fence } from "../../src/tour/tour-camera.ts";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { camLift } from "../../src/drive/drive.ts";
import type { DriveSpec } from "../../src/drive/drive.ts";
import { REQUIRED_PARTS, indexMill, nodeName } from "../../src/model/mill.ts";
import type { Mill } from "../../src/model/mill.ts";
import { Rig } from "../../src/model/rig.ts";
import { Swings } from "../../src/model/swings.ts";
import { nearReach } from "../../src/tour/tour-camera.ts";
import type { Track } from "../../src/tour/types.ts";
import { ownIndex } from "../../src/model/bvh.ts";

(globalThis as { self?: unknown }).self ??= globalThis;

const DEG = Math.PI / 180;

export interface Allowed { a: string; b: string; reason: string; maxDepthM?: number }

export interface Clash {
  kind: "static" | "motion";
  a: string; b: string; // part ids
  meshA: string; meshB: string;
  /** Deepest a vertex of one sits inside the other (m); 0 if the surfaces only cross. */
  depthM: number;
  /** Where (world, m), at the worst sample. */
  at: [number, number, number];
  /** Crossing triangle pairs at the worst sample (a measure of extent). */
  crossings: number;
  /** For motion: the machine state at the worst sample and in how many samples it clashed. */
  state?: State;
  samples?: number;
  coplanar?: boolean;
  allowed?: string;
}

export interface State {
  sailDeg: number;
  capYawDeg: number;
  chisels?: Record<string, number>;
  swings?: Record<string, number>;
  label: string;
}

export interface GearResult { pair: string; minClearanceM: number; atSailDeg: number; at: [number, number, number]; samples: number }
export interface CameraResult { track: string; minClearanceM: number; neededM: number; at: [number, number, number]; atU: number; phase: string; inside: boolean; ok: boolean }

interface M {
  mesh: Mesh;
  part: string;
  name: string;
  bvh: MeshBVH;
  /** The node whose motion carries this mesh (or null: static). */
  motion: Object3D | null;
  closed: boolean;
  /** One of a part's mutually exclusive alternatives (a sail's cloth:<setting>, contract "Sail cloth"), or null. */
  alt: string | null;
}

/** The alternative a node belongs to: its nearest `cloth:<setting>` ancestor's name (itself included), or null. */
export function alternativeOf(o: Object3D | null, nameOf: (o: Object3D) => string = (x) => x.name): string | null {
  for (let p = o; p; p = p.parent) if (nameOf(p).startsWith("cloth:")) return nameOf(p);
  return null;
}

/** Two meshes never shown together: different alternatives of the same part (a sail's cloth settings overlap in space,
 * one at a time). Each alternative is still checked against everything else, and meshes within one against each other. */
export function exclusive(a: Pick<M, "part" | "alt">, b: Pick<M, "part" | "alt">): boolean {
  return !!a.alt && !!b.alt && a.part === b.part && a.alt !== b.alt;
}

export interface Model { mill: Mill; rig: Rig; meshes: M[]; root: Object3D; swings: Swings;
  /** The stage gate's reach zones (tools/gate-zones.ts), when the model has a hinged gate: its swing follows the rule. */
  /** Each stage gate's reach zones by part id (gate-zones.ts): the rule poses each in every state. */
  gates?: Record<string, GateZones> | null }

export async function loadModel(file: string, specFile: string): Promise<Model> {
  const buf = readFileSync(file);
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), "");
  const root = new Group();
  root.add(gltf.scene);
  return buildModel(root, JSON.parse(readFileSync(specFile, "utf8")) as DriveSpec, file);
}

/** The gate's model from a scene already in memory (a loaded GLB, or the stand-in in the tests). */
export function buildModel(root: Object3D, spec: DriveSpec, file = "scene"): Model {
  root.updateMatrixWorld(true);
  const mill = indexMill(root, "glb", file);
  const rig = new Rig(mill, spec);
  rig.apply();
  root.updateMatrixWorld(true);
  const movers = new Set<Object3D>();
  for (const id of ["cap", "windshaft", "upright-shaft", "spindle-n", "spindle-s", "camshaft"]) { const n = mill.parts.get(id); if (n) movers.add(n); }
  for (const [id, n] of mill.parts) if (/^(chisel-\d+|runner-[ns]-\d|wervelbalk-[ns]|brake-lever)$/.test(id)) movers.add(n);
  const bvhs = new Map<BufferGeometry, MeshBVH>();
  const meshes: M[] = [];
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const mat = Array.isArray(m.material) ? m.material[0] : m.material;
    if (/water|ground/.test(mat?.name ?? "")) return; // the ground and water planes: things stand on them
    let bvh = bvhs.get(m.geometry);
    if (!bvh) { bvh = new MeshBVH(ownIndex(m.geometry)); bvhs.set(m.geometry, bvh); }
    let part = "", motion: Object3D | null = null;
    for (let p: Object3D | null = m; p; p = p.parent) {
      const n = nodeName(p);
      if (!part && n.startsWith("part:")) part = n.slice(5);
      if (!motion && movers.has(p)) motion = p;
    }
    meshes.push({ mesh: m, part, name: m.name || nodeName(m), bvh, motion, closed: isClosed(m.geometry), alt: alternativeOf(m, nodeName) });
  });
  return { mill, rig, meshes, root, swings: new Swings(mill) };
}

// ── Integrity: the gate must fail on a broken or degenerate model, never pass it ─────────────────

export interface PartStats { triangles: number; min: [number, number, number]; max: [number, number, number] }
export interface ModelStats { meshes: number; closed: number; triangles: number; parts: Record<string, PartStats> }

const triCount = (m: Mesh) => (m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count) / 3;

/** Counts and each part's bounds at rest (its whole subtree), to compare a packed GLB against its source. */
export function modelStats(model: Model): ModelStats {
  // Geometry at one fixed pose: every swing closed, the stage gate included, whatever its rule would do at rest (a model
  // with zones set opens it at rest yaw; the reference it's compared with may have none: the model build, 1 Dec).
  setState(model, { ...rest(), swings: Object.fromEntries(gateIds(model.mill.parts).map((id) => [id, 0])) });
  const parts: Record<string, PartStats> = {};
  for (const [id, n] of model.mill.parts) {
    let triangles = 0;
    const box = new Box3();
    n.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh) return;
      triangles += triCount(m);
      box.union(worldBox({ mesh: m } as M, new Box3()));
    });
    parts[id] = { triangles, min: box.isEmpty() ? [0, 0, 0] : box.min.toArray(), max: box.isEmpty() ? [0, 0, 0] : box.max.toArray() };
  }
  return { meshes: model.meshes.length, closed: model.meshes.filter((m) => m.closed).length, triangles: model.meshes.reduce((a, m) => a + triCount(m.mesh), 0), parts };
}

export interface IntegrityTolerance { boundsM: number; trianglesFrac: number }

/** Every reason the model can't be trusted to the gate (an empty list: it can). */
export function integrity(model: Model, stats: ModelStats, gears: GearResult[], reference?: ModelStats, tol: IntegrityTolerance = { boundsM: 0.003, trianglesFrac: 0.005 }): string[] {
  const out: string[] = [];
  for (const id of REQUIRED_PARTS) {
    if (!model.mill.parts.has(id)) out.push(`missing part:${id}`);
    else if (!(stats.parts[id]?.triangles > 0)) out.push(`part:${id} has no geometry`);
  }
  for (const [a, b] of MESHES) {
    const g = gears.find((x) => x.pair === `${a}/${b}`);
    if (!g) out.push(`gear ${a}/${b}: not measured (a wheel has no meshes)`);
    else if (!(g.samples > 0)) out.push(`gear ${a}/${b}: no tooth samples`);
    else if (!Number.isFinite(g.minClearanceM)) out.push(`gear ${a}/${b}: clearance is ${g.minClearanceM} (the wheels never came near each other)`);
  }
  if (reference) {
    if (stats.meshes !== reference.meshes) out.push(`mesh count ${stats.meshes}, the source has ${reference.meshes}`);
    if (stats.closed !== reference.closed) out.push(`closed meshes ${stats.closed}, the source has ${reference.closed}`);
    if (Math.abs(stats.triangles - reference.triangles) > tol.trianglesFrac * reference.triangles) out.push(`triangles ${stats.triangles}, the source has ${reference.triangles}`);
    for (const [id, r] of Object.entries(reference.parts)) {
      const p = stats.parts[id];
      if (!p) { out.push(`part:${id} is in the source but not here`); continue; }
      const drift = Math.max(...[0, 1, 2].flatMap((k) => [Math.abs(p.min[k] - r.min[k]), Math.abs(p.max[k] - r.max[k])]));
      if (drift > tol.boundsM) out.push(`part:${id}'s bounds moved ${(drift * 1000).toFixed(1)} mm from the source (allowed ${(tol.boundsM * 1000).toFixed(1)})`);
    }
  }
  return out;
}

/** A mesh is closed (watertight) if every edge has exactly two faces, matching positions within 0.1 mm. */
function isClosed(g: BufferGeometry): boolean {
  const pos = g.attributes.position, idx = g.index;
  const n = idx ? idx.count : pos.count;
  const key = (i: number) => `${Math.round(pos.getX(i) * 1e4)},${Math.round(pos.getY(i) * 1e4)},${Math.round(pos.getZ(i) * 1e4)}`;
  const vid = new Map<string, number>();
  const id = (i: number) => { const k = key(i); let v = vid.get(k); if (v === undefined) { v = vid.size; vid.set(k, v); } return v; };
  const edges = new Map<string, number>();
  for (let t = 0; t < n; t += 3) {
    const a = id(idx ? idx.getX(t) : t), b = id(idx ? idx.getX(t + 1) : t + 1), c = id(idx ? idx.getX(t + 2) : t + 2);
    for (const [u, v] of [[a, b], [b, c], [c, a]]) { const e = u < v ? `${u}-${v}` : `${v}-${u}`; edges.set(e, (edges.get(e) ?? 0) + 1); }
  }
  for (const c of edges.values()) if (c !== 2) return false;
  return true;
}

const tmpBoxA = new Box3(), tmpBoxB = new Box3();

function worldBox(m: M, out: Box3): Box3 {
  if (!m.mesh.geometry.boundingBox) m.mesh.geometry.computeBoundingBox();
  return out.copy(m.mesh.geometry.boundingBox!).applyMatrix4(m.mesh.matrixWorld);
}

/** Do two meshes' surfaces cross? Returns the crossings (count, a sample location, coplanar overlap) or null. */
function crossings(a: M, b: M, limit = 64): { n: number; at: Vector3; coplanar: boolean } | null {
  if (!worldBox(a, tmpBoxA).expandByScalar(1e-4).intersectsBox(worldBox(b, tmpBoxB))) return null;
  const bToA = new Matrix4().copy(a.mesh.matrixWorld).invert().multiply(b.mesh.matrixWorld);
  let n = 0, coplanar = false;
  const line = new Line3(), at = new Vector3(), sum = new Vector3();
  a.bvh.bvhcast(b.bvh, bToA, {
    intersectsTriangles(t1: ExtendedTriangle, t2: ExtendedTriangle) {
      // The third argument (suppress its log on degenerate triangles) is in three-mesh-bvh's code but not its typings.
      if ((t1 as unknown as { intersectsTriangle(o: ExtendedTriangle, l: Line3, quiet: boolean): boolean }).intersectsTriangle(t2, line, true)) {
        if (line.distance() < 1e-7) {
          // A degenerate result: coplanar overlap (z-fighting) or a single touching point.
          if (Math.abs(t1.getNormal(new Vector3()).dot(t2.getNormal(new Vector3()))) > 0.9999 && Math.abs(t1.getPlane(new Plane()).distanceToPoint(t2.a)) < 1e-5) coplanar = true;
          else return false;
        }
        n++;
        sum.add(line.getCenter(at));
        if (n >= limit) return true;
      }
      return false;
    },
  });
  if (!n) return null;
  return { n, at: sum.divideScalar(n).applyMatrix4(a.mesh.matrixWorld), coplanar };
}

/** How deep any vertex of `a` sits inside closed mesh `b` (m), sampled. */
function depthInside(a: M, b: M, maxVerts = 4000): number {
  if (!b.closed) return 0;
  const pos = a.mesh.geometry.attributes.position;
  const aToB = new Matrix4().copy(b.mesh.matrixWorld).invert().multiply(a.mesh.matrixWorld);
  const scaleB = b.mesh.matrixWorld.getMaxScaleOnAxis();
  const boxB = worldBox(b, new Box3()).expandByScalar(1e-4).applyMatrix4(new Matrix4().copy(b.mesh.matrixWorld).invert());
  const step = Math.max(1, Math.floor(pos.count / maxVerts));
  const p = new Vector3();
  let deepest = 0;
  const target = { point: new Vector3(), distance: 0, faceIndex: 0 };
  for (let i = 0; i < pos.count; i += step) {
    p.fromBufferAttribute(pos, i).applyMatrix4(aToB);
    if (!boxB.containsPoint(p)) continue;
    if (!inside(b.bvh, p)) continue;
    const r = b.bvh.closestPointToPoint(p, target);
    if (r) deepest = Math.max(deepest, r.distance * scaleB);
  }
  return deepest;
}

/**
 * Inside a closed mesh: an odd number of surfaces crossed along all six axis directions (slightly skewed off the axes).
 * Unanimous, not a majority: a point beside an open or doubled-up surface can cross it an odd number of times one way.
 */
const AXES = [[1, 0.0013, 0.0007], [0.0011, 1, 0.0019], [0.0017, 0.0005, 1]].flatMap(([x, y, z]) => [new Vector3(x, y, z).normalize(), new Vector3(-x, -y, -z).normalize()]);
export function inside(bvh: MeshBVH, p: Vector3): boolean {
  for (const d of AXES) if (bvh.raycast(new Ray(p, d), DoubleSide).length % 2 === 0) return false;
  return true;
}

/** A stage gate's open swing from the model (extras.gate.open_deg), 0 without one. */
function gateOpenDeg(model: Model, id: string): number {
  const d = gateOpenDegOf(model.mill.parts.get(id));
  return Number.isFinite(d) ? d : 0;
}

function allowedFor(a: string, b: string, list: Allowed[]): Allowed | undefined {
  return list.find((x) => (new RegExp(`^(${x.a})$`).test(a) && new RegExp(`^(${x.b})$`).test(b)) || (new RegExp(`^(${x.a})$`).test(b) && new RegExp(`^(${x.b})$`).test(a)));
}

function measure(kind: Clash["kind"], a: M, b: M, allowed: Allowed[]): Clash | null {
  const c = crossings(a, b);
  const depth = Math.max(depthInside(a, b), depthInside(b, a));
  if (!c && depth <= 0) return null;
  const al = allowedFor(a.part, b.part, allowed);
  const at = c?.at ?? worldBox(a, new Box3()).intersect(worldBox(b, new Box3())).getCenter(new Vector3());
  const clash: Clash = { kind, a: a.part, b: b.part, meshA: a.name, meshB: b.name, depthM: depth, at: [at.x, at.y, at.z], crossings: c?.n ?? 0, coplanar: c?.coplanar || undefined };
  if (al && depth <= (al.maxDepthM ?? 0.0005)) clash.allowed = al.reason;
  return clash;
}

// ── (1) Static ───────────────────────────────────────────────────────────────────────────────────

export function staticClashes(model: Model, allowed: Allowed[]): Clash[] {
  setState(model, rest());
  const out: Clash[] = [];
  const ms = model.meshes;
  for (let i = 0; i < ms.length; i++) for (let j = i + 1; j < ms.length; j++) {
    if (exclusive(ms[i], ms[j])) continue;
    const c = measure("static", ms[i], ms[j], allowed);
    if (c) out.push(c);
  }
  return out;
}

// ── (2) Motion ───────────────────────────────────────────────────────────────────────────────────

export function rest(): State {
  return { sailDeg: 0, capYawDeg: 0, label: "rest" };
}

/** Poses the machine: the drive's angles, chisel heights, lever swings. */
export function setState(model: Model, s: State): void {
  const d = model.rig.drive;
  d.sailAngle = s.sailDeg * DEG;
  d.capYaw = d.capRestYaw + s.capYawDeg * DEG;
  const cam = d.shaftAngle("camshaft");
  for (const c of d.chisels) d.chiselState.get(c.id)!.height = s.chisels?.[c.id] ?? camLift(c, cam);
  model.rig.apply();
  for (const id of ["brake-lever", "wervelbalk-n", "wervelbalk-s"]) model.swings.setDeg(id, s.swings?.[id] ?? 0);
  // Each stage gate as its rule leaves it at this cap yaw (open within a zone's lead), unless the state says.
  for (const id of gateIds(model.mill.parts)) {
    if (!model.swings.has(id)) continue;
    const z = model.gates?.[id];
    model.swings.setDeg(id, s.swings?.[id] ?? (z && inZones(z, s.capYawDeg, LEAD_DEG) ? gateOpenDeg(model, id) : 0));
  }
  model.root.updateMatrixWorld(true);
}

/** The motion programme: a full turn of every wheel (fine enough for the teeth), the cap round, the chisels, the swings. */
export function motionStates(model: Model, opts: { perTooth?: number; capStepDeg?: number } = {}): State[] {
  const perTooth = opts.perTooth ?? 8;
  const d = model.rig.drive;
  const spindle = d.ratios.get("spindle-n") ?? 0.381;
  // The finest tooth period, in sail degrees, over the three meshes: 65/32 (brake wheel), 15/80 (lantern), 21/47.
  const up = d.ratios.get("upright-shaft") ?? 65 / 32;
  const periods = [360 / 65, 360 / 15 / up, 360 / 21 / up];
  const step = Math.min(...periods) / perTooth;
  // One full spindle turn (so the runners go all the way round their beds), at that step.
  const total = 360 / spindle;
  const states: State[] = [];
  for (let a = 0; a < total; a += step) states.push({ sailDeg: a, capYawDeg: 0, label: `drive ${a.toFixed(2)}°` });
  const capStep = opts.capStepDeg ?? 3;
  const gz = gateIds(model.mill.parts).flatMap((id) => { const z = model.gates?.[id]; return z ? [{ id, z, openDeg: gateOpenDeg(model, id) }] : []; });
  for (let y = capStep; y < 360; y += capStep) {
    if (!gz.length) { states.push({ sailDeg: 0, capYawDeg: y, label: `cap ${y}°` }); continue; }
    // Each stage gate in every state its rule can leave it in at this yaw: closed outside a zone's lead, open within its
    // lead and hysteresis (both in the band between); every combination of the gates' states. Near any gate's zone, the
    // sails turned through a whole turn too: a closed gate must be clear of every sail at any angle there.
    const options = gz.map(({ z, openDeg }) => [...(!inZones(z, y, LEAD_DEG) ? [0] : []), ...(inZones(z, y, LEAD_DEG + HYST_DEG) ? [openDeg] : [])]);
    const combos = options.reduce<number[][]>((acc, opts) => acc.flatMap((c) => opts.map((o) => [...c, o])), [[]]);
    const near = gz.some(({ z }) => inZones(z, y, LEAD_DEG + HYST_DEG + 10));
    for (const combo of combos) for (const sa of near ? Array.from({ length: 24 }, (_, k) => k * 15) : [0])
      states.push({ sailDeg: sa, capYawDeg: y, swings: Object.fromEntries(gz.map(({ id }, i) => [id, combo[i]])),
        label: `cap ${y}°, sails ${sa}°, ${gz.map(({ id }, i) => `${id} ${combo[i] ? "open" : "closed"}`).join(", ")}` });
  }
  // Each chisel through its stroke (0 → lift), the others at rest.
  for (const c of d.chisels) for (let k = 1; k <= 8; k++) states.push({ sailDeg: 0, capYawDeg: 0, chisels: { [c.id]: (k / 8) * Math.max(c.liftM, c.camRadiusM ?? 0) }, label: `${c.id} up ${k}/8` });
  // The hinges: the engaging beams both ways through their swing; the brake lever lifted off its blocks (its positive
  // swing, the only way it moves) — brake on is its rest.
  for (const [id, n] of model.mill.parts) {
    const sw = Number(n.userData?.swing_deg);
    if (!Number.isFinite(sw)) continue;
    const fractions = id === "brake-lever" ? [0.25, 0.5, 0.75, 1] : /^wervelbalk-/.test(id) ? [-1, -0.5, 0.5, 1] : [];
    for (const f of fractions) states.push({ sailDeg: 0, capYawDeg: 0, swings: { [id]: f * sw }, label: `${id} ${(f * sw).toFixed(1)}°` });
  }
  return states;
}

export function motionClashes(model: Model, states: State[], allowed: Allowed[], onProgress?: (i: number, n: number) => void): Clash[] {
  const ms = model.meshes;
  // Pairs that move relative to each other (a rigid pair is the static pass's).
  const pairs: [number, number][] = [];
  for (let i = 0; i < ms.length; i++) for (let j = i + 1; j < ms.length; j++) {
    if (ms[i].motion === ms[j].motion || (!ms[i].motion && !ms[j].motion) || exclusive(ms[i], ms[j])) continue;
    pairs.push([i, j]);
  }
  // Each mesh's swept box over every state: pairs whose swept boxes never meet are never tested.
  const swept = ms.map(() => new Box3());
  const boxes: Box3[][] = [];
  for (const st of states) {
    setState(model, st);
    boxes.push(ms.map((m, k) => { const bx = worldBox(m, new Box3()); swept[k].union(bx); return bx; }));
  }
  const live = pairs.filter(([i, j]) => swept[i].intersectsBox(swept[j]));
  // Per pair: the state with the most crossing triangles, and how many states clash at all.
  const worst = new Map<string, { i: number; j: number; s: number; n: number; samples: number }>();
  for (let s = 0; s < states.length; s++) {
    setState(model, states[s]);
    for (const [i, j] of live) {
      if (!boxes[s][i].intersectsBox(boxes[s][j])) continue;
      const c = crossings(ms[i], ms[j], 24);
      if (!c) continue;
      const key = `${i}|${j}`;
      const w = worst.get(key);
      if (!w) worst.set(key, { i, j, s, n: c.n, samples: 1 });
      else { w.samples++; if (c.n > w.n) { w.n = c.n; w.s = s; } }
    }
    onProgress?.(s + 1, states.length);
  }
  // Depth and place, once per pair, at its worst state.
  const out: Clash[] = [];
  for (const w of worst.values()) {
    setState(model, states[w.s]);
    const c = measure("motion", ms[w.i], ms[w.j], allowed);
    if (!c) continue;
    c.state = states[w.s];
    c.samples = w.samples;
    out.push(c);
  }
  setState(model, rest());
  return out;
}

// ── (3) Gears ────────────────────────────────────────────────────────────────────────────────────

export const MESHES: [string, string][] = [["brake-wheel", "wallower"], ["lantern", "stone-wheel-n"], ["lantern", "stone-wheel-s"], ["lower-wallower", "cam-wheel"]];

export function gearClearances(model: Model, states: State[]): GearResult[] {
  const out: GearResult[] = [];
  const under = (id: string) => model.meshes.filter((m) => m.part === id);
  const target = { point: new Vector3(), distance: 0, faceIndex: 0 };
  for (const [a, b] of MESHES) {
    const A = under(a), B = under(b);
    const r: GearResult = { pair: `${a}/${b}`, minClearanceM: Infinity, atSailDeg: 0, at: [0, 0, 0], samples: 0 };
    // A wheel with no meshes: no result, and integrity() reports the pair as not measured.
    if (!A.length || !B.length) continue;
    for (const s of states) {
      if (s.capYawDeg || s.chisels || s.swings) continue;
      setState(model, s);
      r.samples++;
      for (const ma of A) for (const mb of B) {
        // Overlapping teeth: crossing surfaces, by their depth.
        if (crossings(ma, mb, 4)) {
          const depth = Math.max(depthInside(ma, mb, 1500), depthInside(mb, ma, 1500), 1e-4);
          if (-depth < r.minClearanceM) { r.minClearanceM = -depth; r.atSailDeg = s.sailDeg; r.at = worldBox(ma, new Box3()).intersect(worldBox(mb, new Box3())).getCenter(new Vector3()).toArray() as [number, number, number]; }
          continue;
        }
        // Clear: the closest approach, from each mesh's vertices near the other to the other's surface (both ways).
        for (const [m1, m2] of [[ma, mb], [mb, ma]] as const) {
          const zone = worldBox(m2, new Box3()).expandByScalar(0.05);
          const pos = m1.mesh.geometry.attributes.position;
          const toM2 = new Matrix4().copy(m2.mesh.matrixWorld).invert();
          const s2 = m2.mesh.matrixWorld.getMaxScaleOnAxis();
          const p = new Vector3();
          for (let v = 0; v < pos.count; v++) {
            p.fromBufferAttribute(pos, v).applyMatrix4(m1.mesh.matrixWorld);
            if (!zone.containsPoint(p)) continue;
            const hit = m2.bvh.closestPointToPoint(p.clone().applyMatrix4(toM2), target, 0, r.minClearanceM / s2);
            if (hit && hit.distance * s2 < r.minClearanceM) { r.minClearanceM = hit.distance * s2; r.atSailDeg = s.sailDeg; r.at = [p.x, p.y, p.z]; }
          }
        }
      }
    }
    out.push(r);
  }
  setState(model, rest());
  return out;
}

// ── (4) Cameras ──────────────────────────────────────────────────────────────────────────────────

/** How far the near-plane box reaches from the camera (src/tour/tour-camera.ts: the fitter keeps the same room). */
export { nearReach };

/**
 * Each track's least clearance over cap headings and machine phases. A fenced track (the stage's gate, fence.ts) skips the
 * points the camera never reaches (within the fence's clearance at that heading) and, the gate being fixed while the
 * track turns with the cap, is checked at every 15° of heading instead of `capHeadings`.
 */
export function cameraClearances(model: Model, tracks: Track[], capHeadings: number[], phases = 8, stepM = 0.05, fences?: Fence[]): CameraResult[] {
  // Each hinged gate: its fence at each heading is the leaf where the rule leaves it (closed: across the deck; open: flush).
  const ctls = gateIds(model.mill.parts).flatMap((id) => {
    const z = model.gates?.[id], node = model.mill.parts.get(id), plan = z && node ? gatePlan(node, nodePoints(node)) : null;
    return plan && z ? [{ id, ctl: new GateController(plan, z, (f) => model.swings.setDeg(id, f * plan.openDeg)) }] : [];
  });
  fences ??= gateFences(model.root, tracks, Object.fromEntries(ctls.map(({ id, ctl }) => [id, { distance: ctl.distance, version: () => ctl.version, settled: ctl.settled }])));
  const out: CameraResult[] = [];
  const solids = model.meshes;
  const capNode = model.mill.parts.get("cap");
  for (const t of tracks) {
    const curve = new CatmullRomCurve3(t.points.map((p) => new Vector3(...p)), t.kind === "loop", "centripetal");
    const L = curve.getLength();
    const n = Math.max(20, Math.ceil(L / stepM));
    const need = nearReach(t);
    const r: CameraResult = { track: t.id, minClearanceM: Infinity, neededM: need, at: [0, 0, 0], atU: 0, phase: "", inside: false, ok: true };
    const fs = fences.filter((f) => f.track === t.id);
    const headings = t.frame === "cap" ? (fs.length ? Array.from({ length: 24 }, (_, i) => i * 15) : capHeadings) : [capHeadings[0]];
    for (const h of headings) for (let k = 0; k < phases; k++) {
      for (const { ctl } of ctls) ctl.settle(h);
      const spindle = model.rig.drive.ratios.get("spindle-n") ?? 0.381;
      setState(model, { sailDeg: (k / phases) * (360 / spindle), capYawDeg: h, label: "" });
      capNode?.updateWorldMatrix(true, false);
      const capRestInv = model.rig.capRestInv;
      const capNow = capNode ? new Matrix4().multiplyMatrices(capNode.matrixWorld, capRestInv) : new Matrix4();
      for (let i = 0; i <= n; i++) {
        const u = i / n;
        const p = curve.getPointAt(Math.min(1, u));
        if (t.frame === "cap") p.applyMatrix4(capNow);
        if (fs.some((f) => f.distance(p) < f.clearM)) continue; // the camera never stands here: behind the fence
        const d = distanceTo(solids, p, Math.max(need * 3, 0.5));
        const isIn = d.inside;
        if (d.distance < r.minClearanceM || isIn) {
          if (d.distance < r.minClearanceM) { r.minClearanceM = d.distance; r.at = [p.x, p.y, p.z]; r.atU = u; r.phase = `cap ${h}°, phase ${k}/${phases}`; }
          if (isIn) r.inside = true;
        }
      }
    }
    r.ok = !r.inside && r.minClearanceM >= need;
    out.push(r);
  }
  setState(model, rest());
  return out;
}

function distanceTo(ms: M[], p: Vector3, max: number): { distance: number; inside: boolean } {
  let best = max, isIn = false;
  const local = new Vector3(), inv = new Matrix4(), box = new Box3();
  const target = { point: new Vector3(), distance: 0, faceIndex: 0 };
  for (const m of ms) {
    if (worldBox(m, box).distanceToPoint(p) > best) continue;
    inv.copy(m.mesh.matrixWorld).invert();
    local.copy(p).applyMatrix4(inv);
    const s = m.mesh.matrixWorld.getMaxScaleOnAxis();
    const r = m.bvh.closestPointToPoint(local, target, 0, best / s);
    if (r) best = Math.min(best, r.distance * s);
    if (m.closed && box.containsPoint(p) && inside(m.bvh, local)) isIn = true;
  }
  return { distance: best, inside: isIn };
}
