// node tools/placement/check.ts <shipped.glb> [--labels <spec/placement>] [--sheets <review/placement>] [--out <dir>]
// The placement gate (1 Dec; contract "Placed objects": everything stands exactly where the footage
// shows it). For every camera with labels (spec/placement/<camera>.json) and an outline pass of this model
// (review/placement/<camera>/objects.json, census.json: `node tools/proof.mjs <dist> review/placement --outlines` then
// tools/placement-sheet.py):
// - controls: each source pixel against the same feature's world position on the model ("model_xyz", Blender m: the
//   review, 1 Dec; a pixel read off a render went stale with every re-solve), as the distance from that point to the
//   pixel's ray through the camera as solved now: their median is the camera's tolerance (at least 10 cm); over 15 cm the
//   camera is flagged for a re-solve and its objects aren't judged on it. A control without model_xyz fails (convert
//   one read off app.png with tools/placement/controls-xyz.ts); so does a CIRCULAR one, whose model_xyz lies within 1 mm
//   of the source pixel's cast onto its node: derived from the pixel through the camera, it measures nothing (the
//   review, 1 Dec);
// - controls SPREAD around the labels (docs/decisions.md#measuring-rules "spread across the frame", made mechanical for release 10: the
//   review, 2 Dec, after st-2051-cap's three controls, all on the cap ring, passed while its pose floated 0.91 m off):
//   a control verifies the camera near it, and a pose error grows with distance from the controls, so a contact lying
//   farther outside the controls' image hull than the controls themselves span is unverified. Over 10% of a camera's
//   label contacts that far out and the camera is flagged ("spread": re-pick controls around its labels on sharp settled
//   features, or re-solve). Blocked per object (the review, 2 Dec): an object with a contact beyond reach, on any
//   camera, is measured but not judged ("unverified (camera reach)"), the rest are judged as usual;
// - a listed entry the gate couldn't judge (beyond reach, its camera off for a re-solve, its census stale) is reported as
//   "unverified", never as resolved: blocking must never look like fixing (the review, 2 Dec);
// - objects: the contacts ray-cast onto the surface they stand on or hang from; the model object's footprint (its
//   vertices nearest that surface, as a hull in the surface's plane) fitted to them: the offset (cm, and which way) and,
//   where "front" is given, the yaw against the node's frame;
// - it FAILS on any object over tolerance or 10° of yaw, any "missing:" label, and any model object over 0.1% of a
//   covered view neither labelled nor listed unseen. Objects no camera covers are listed as estimated.
// - Every camera in the solved set (each outline pass's camera) needs its label file, or a reason in
//   spec/placement/excluded.json ({ "<camera>": "<why>" }): a camera without either FAILS, "not labelled". A gate that
//   passes with no labels would prove nothing (the review, 1 Dec). An excluded camera FAILS once its census shows a
//   placed object over 0.1%: the exclusion holds only while nothing is in view.
// - Every census must come from the GLB being checked (census.json's glb_sha256, written by the outline pass): one made
//   from another model FAILS "census stale" and its camera isn't judged (the review, 1 Dec: exclusions passed on
//   censuses made before 40882ee turned doors, windows and signs into obj: nodes).
// - --baseline <known.json>[,<known.json>…] (the review, 2 Dec, for release 9's ~68 classified failures): a RATCHET, not a loosening.
//   Every failure is still found and reported as before; the gate exits 0 only when each one is listed in the baseline
//   (camera, object, kind, its measured value, class, owner, release) and none got worse: an offset or a re-solve's
//   controls more than 5 cm over its listed value, a turn more than 5° over. ANY failure not listed fails, and so does
//   every kind that is a labelling or process fault rather than a known model/camera/state error (stale censuses, missing
//   controls, unmeasured contacts...): only offset, turned, re-solve, spread, missing and extra can be listed. Entries that no longer fail,
//   or improved by over 5 cm/5°, are reported to remove or tighten. A malformed baseline exits 2.
// - --pack <glb> (the review, 2 Dec): the same cameras, controls and labels, the objects scored on another pack (a
//   previous release's): its surfaces for contacts, its objects for fits, each features label's model points carried to
//   its object by the object's own move (rigidTransfer); "did this release's move make it worse" answered per object.
// - A features label's model points must lie within 2 cm of its object's SURFACE on the pack being scored (not just in
//   its box), and the label names the pack they were read on ("read_on"): one read on another pack is refused (carry it
//   with tools/placement/reread-features.ts, or re-read it), so a stale point is never read wrong.
// Writes report.json and report.md.

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Box3, Mesh, Raycaster, Vector2, Vector3 } from "three";
import type { Object3D } from "three";
import { acceleratedRaycast } from "three-mesh-bvh";
import { loadModel, setState } from "../clash/analyze.ts";
import type { Model } from "../clash/analyze.ts";
import { nodeName } from "../../src/model/mill.ts";
import { gateOpenDegOf } from "../../src/model/gate.ts";

Mesh.prototype.raycast = acceleratedRaycast;
const app = fileURLToPath(new URL("../..", import.meta.url));
export const MIN_TOL_M = 0.1, FLAG_CONTROLS_M = 0.15, MAX_YAW_DEG = 10, COVER_SHARE = 0.001;
/**
 * The controls' reach: a contact more than SPREAD_REACH × the controls' own spread (their widest pixel distance) outside
 * their image hull is beyond it; a camera with more than SPREAD_SHARE of its label contacts beyond it is flagged. Why 1×:
 * a pose error that the controls hold to ε at their own spread D can reach ε(D + d)/D at a point d outside them, so at
 * d = D the camera alone may move a label 2ε, past the tolerance (the controls' median, at least 10 cm) the controls set.
 * On 2a76a802 (2 Dec): st-2051-cap 4 of 8 beyond (flagged), 2058 0 of 35 (its four controls span the stage; its ground-floor
 * labels lie 0.3–0.5 spreads below them).
 */
export const SPREAD_REACH = 1, SPREAD_SHARE = 0.1;

type Px = readonly [number, number];
function hull2(points: readonly Px[]): Px[] {
  const P = [...new Map(points.map((p) => [`${p[0]},${p[1]}`, p])).values()].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (P.length < 3) return P;
  const cr = (o: Px, a: Px, b: Px) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo: Px[] = [], up: Px[] = [];
  for (const p of P) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], p) <= 0) lo.pop(); lo.push(p); }
  for (const p of [...P].reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], p) <= 0) up.pop(); up.push(p); }
  return [...lo.slice(0, -1), ...up.slice(0, -1)];
}
function outsideHull(p: Px, h: readonly Px[]): number {
  const seg = (a: Px, b: Px) => {
    const dx = b[0] - a[0], dy = b[1] - a[1], L2 = dx * dx + dy * dy;
    const t = L2 === 0 ? 0 : Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2));
    return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
  };
  if (h.length === 1) return Math.hypot(p[0] - h[0][0], p[1] - h[0][1]);
  if (h.length >= 3) {
    const side = h.map((a, i) => { const b = h[(i + 1) % h.length]; return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); });
    if (side.every((x) => x >= 0) || side.every((x) => x <= 0)) return 0;
  }
  return Math.min(...h.map((a, i) => seg(a, h[(i + 1) % h.length])));
}

/** A camera's controls' spread (px) and, for any pixel, how far outside their hull it lies in spreads (0 inside). */
export function controlReach(controls: readonly Px[]): { spreadPx: number; reachOf: (p: Px) => number } {
  const spreadPx = Math.max(0, ...controls.flatMap((a) => controls.map((b) => Math.hypot(a[0] - b[0], a[1] - b[1]))));
  const h = hull2(controls);
  return { spreadPx, reachOf: (p) => { if (!h.length) return Infinity; const d = outsideHull(p, h); return d === 0 ? 0 : spreadPx > 0 ? d / spreadPx : Infinity; } };
}

/** Whether an object is beyond its camera's controls' reach (the review, 2 Dec: blocked per object): any contact beyond. */
export function beyondReach(controls: readonly Px[], contacts: readonly Px[]): boolean {
  if (!controls.length) return false; // no controls fails on its own
  const { reachOf } = controlReach(controls);
  return contacts.some((p) => reachOf(p) > SPREAD_REACH);
}

/**
 * How far a camera's label contacts lie outside the reach of its controls (all in the pixels): the controls' spread (px),
 * each contact's distance outside their hull in spreads, and the share beyond SPREAD_REACH. Null when there's nothing to
 * judge (no contacts) or no controls (that fails on its own).
 */
export function controlSpread(controls: readonly Px[], contacts: readonly Px[]): { spreadPx: number; beyond: number; of: number; share: number; worst: number } | null {
  if (!contacts.length || !controls.length) return null;
  const { spreadPx, reachOf } = controlReach(controls);
  const reach = contacts.map(reachOf);
  const beyond = reach.filter((r) => r > SPREAD_REACH).length;
  return { spreadPx: +spreadPx.toFixed(0), beyond, of: contacts.length, share: beyond / contacts.length, worst: Math.max(...reach) };
}
/**
 * An "unseen" entry whose object the model shows on more of the frame than this is reviewed (the review, 2 Dec: where
 * the model shows something only because it's wrong, the stage-door guardrail posts under floor 2, floor-1 gaps the
 * frames show solid, a lantern hanging low, it must fail, not be excused). On 2a76a802: 25 of 217 entries over 2%.
 */
export const UNSEEN_REVIEW_SHARE = 0.02;
/** Which unseen entries need review: over the share, and no "modelShows" saying why the model is right to show it. */
/** The objects a camera's labels name: "obj:X", "X", and "extra:obj:X" all name X (5acbc04's extra: also fired "not labelled"). */
export function labelledNames(objects: readonly { id: string }[]): Set<string> {
  return new Set(objects.map((o) => o.id.replace(/^extra:/, "").replace(/^obj:/, "")));
}

export function unseenToReview(unseen: readonly { id: string; modelShows?: string }[], shareOf: (name: string) => number): { id: string; share: number }[] {
  return unseen.map((u) => ({ id: u.id, share: shareOf(u.id.replace(/^obj:/, "")) }))
    .filter((x, i) => x.share > UNSEEN_REVIEW_SHARE && !(typeof unseen[i].modelShows === "string" && unseen[i].modelShows!.trim()));
}

/** One failure, as found: the text the report has always carried, and what it is about (the baseline's key). */
export interface Failure { camera: string; object: string; kind: FailureKind; value: number | null; text: string }
export type FailureKind = "offset" | "turned" | "re-solve" | "spread" | "missing" | "extra" | "unseen-review" | "not-labelled" | "unmeasured" | "unknown" | "box-only"
  | "control" | "stale" | "no-outline" | "no-census" | "coverage" | "label-file" | "outline-gap";
/** The kinds a baseline may list: a known model error, a camera to re-solve or a state difference shows as one of these. */
/** spec/placement holds one camera's labels per file, plus excluded.json, not-placed.json and the baselines (known-*.json). */
export const isLabelFile = (f: string) => f.endsWith(".json") && f !== "excluded.json" && f !== "not-placed.json" && !f.startsWith("known-");

/**
 * The outline pass's guard (release 10, the review): every obj:* node in the model is in the pass's object list, or in
 * spec/placement/not-placed.json ({ "<name>": "<why it isn't a placed object>" }). 2 Dec: the pass had skipped whole
 * structure parts and with them 95 of 171 placed objects, silently; a part can't drop out like that again. A skip with
 * no reason, or one for a name the model doesn't have, is a fault too.
 */
export function outlineGaps(objNodes: readonly string[], outlined: ReadonlySet<string>, notPlaced: Readonly<Record<string, unknown>>): string[] {
  const out: string[] = [];
  const have = new Set(objNodes);
  for (const n of objNodes) if (!outlined.has(n) && !(n in notPlaced)) out.push(`obj:${n}: in the model, but not in the outline pass's objects (nor in spec/placement/not-placed.json with a reason)`);
  for (const [n, why] of Object.entries(notPlaced)) {
    if (typeof why !== "string" || !why.trim()) out.push(`not-placed.json: obj:${n} has no reason`);
    if (!have.has(n)) out.push(`not-placed.json: obj:${n} isn't in the model`);
  }
  return out;
}
/** What may be marked stateDiffers: a part that moves or opens (a hinged gate carries extras.gate; doors, hatches,
 * shutters, windows and gates by name). Anything else in another place is a position error, never a state. */
export const MOVING_PART = /^(obj:)?(stage-gate[\w-]*|gate-[\w-]+|door-[\w-]+|hatch-[\w-]+|shutter-[\w-]+|window-[\w-]+|[\w-]*-shutter-\d+)$/;
export function stateDiffersProblem(id: string, reason: unknown, isGate: boolean): string | null {
  if (typeof reason !== "string" || !reason.trim()) return "stateDiffers needs its reason (what the frame shows)";
  if (!isGate && !MOVING_PART.test(id)) return "stateDiffers is for moving parts (gates, doors, hatches, shutters, windows) only: anything else in another place is a position error";
  return null;
}
/**
 * The stage gates as the frame shows them: each label's swingDeg (degrees open from closed) as the hinge's turn
 * (Swings.setDeg: the sign of extras.gate.open_deg), for setState. Only on a hinged gate, and within its swing (2° slack).
 */
export function gateSwingsOf(objects: readonly { id: string; swingDeg?: number }[], openDegOf: (id: string) => number): { swings: Record<string, number>; problems: string[] } {
  const swings: Record<string, number> = {}, problems: string[] = [];
  for (const o of objects) {
    if (o.swingDeg === undefined) continue;
    const id = o.id.replace(/^(obj:|part:)/, ""), open = openDegOf(id);
    if (!Number.isFinite(open)) { problems.push(`${o.id}: swingDeg is for the hinged stage gates (extras.gate) only`); continue; }
    if (typeof o.swingDeg !== "number" || !Number.isFinite(o.swingDeg) || o.swingDeg < -2 || o.swingDeg > Math.abs(open) + 2) { problems.push(`${o.id}: swingDeg ${o.swingDeg} is outside its swing (0 closed .. ${Math.abs(open)} open)`); continue; }
    swings[id] = Math.sign(open || 1) * o.swingDeg;
  }
  return { swings, problems };
}
export const BASELINE_KINDS: readonly FailureKind[] = ["offset", "turned", "re-solve", "spread", "missing", "extra"];
export const BASELINE_CLASSES = ["model-error", "re-solve", "state"] as const;
/** How far a listed value may move before it counts as worse (or improved): cm for offsets and controls, degrees for turns. */
export const RATCHET_CM = 5, RATCHET_DEG = 5;
export interface KnownFailure { camera: string; object: string; kind: FailureKind; value: number | null; class: (typeof BASELINE_CLASSES)[number]; owner: string; release: string; note?: string }
const keyOf = (f: { camera: string; object: string; kind: string }) => `${f.camera}\u0000${f.object}\u0000${f.kind}`;

/** A baseline file's entries, checked: every field present and of its kind, no key twice. Throws on any fault. */
export function readBaseline(json: unknown): KnownFailure[] {
  const list = (json as { known?: unknown })?.known;
  if (!Array.isArray(list)) throw new Error('a baseline is { "known": [ … ] }');
  const seen = new Set<string>();
  return list.map((e, i) => {
    const k = e as Partial<KnownFailure>, at = `entry ${i} (${k.camera ?? "?"}: ${k.object ?? "?"})`;
    for (const f of ["camera", "object", "kind", "class", "owner", "release"] as const) if (typeof k[f] !== "string" || !(k[f] as string).trim()) throw new Error(`${at}: no ${f}`);
    if (!BASELINE_KINDS.includes(k.kind!)) throw new Error(`${at}: kind "${k.kind}" can't be listed (only ${BASELINE_KINDS.join(", ")}: the rest are labelling or process faults to fix)`);
    if (!(BASELINE_CLASSES as readonly string[]).includes(k.class!)) throw new Error(`${at}: class "${k.class}" is not one of ${BASELINE_CLASSES.join(", ")}`);
    const valued = k.kind !== "missing" && k.kind !== "extra";
    if (valued !== (typeof k.value === "number" && Number.isFinite(k.value))) throw new Error(`${at}: ${valued ? "needs its measured value" : "has no value"}`);
    const key = keyOf(k as KnownFailure);
    if (seen.has(key)) throw new Error(`${at}: listed twice`);
    seen.add(key);
    return { camera: k.camera!, object: k.object!, kind: k.kind!, value: valued ? k.value! : null, class: k.class!, owner: k.owner!, release: k.release!, ...(k.note ? { note: k.note } : {}) };
  });
}

/**
 * A baseline counts only on the model it was measured on (the review, 2 Dec): its file names that pack ("pack": the
 * GLB's sha-256 or at least its first 8 hex), and a baseline for another pack is refused, so a stale one can never pass a
 * release. Null when it's fine.
 */
export function baselinePackProblem(pack: unknown, glbSha: string): string | null {
  if (typeof pack !== "string" || !/^[0-9a-f]{8,64}$/i.test(pack)) return 'names no pack (a baseline is { "pack": "<the GLB\'s sha-256, 8+ hex>", "known": [ … ] })';
  if (!glbSha.toLowerCase().startsWith(pack.toLowerCase())) return `was measured on pack ${pack}, and this model is ${glbSha.slice(0, 8)}: rebuild it on this model`;
  return null;
}

/** An object the gate couldn't judge on a camera, and why: beyond its controls' reach, its camera flagged for a re-solve, or its census stale. */
export interface Unverified { camera: string; object: string; why: "camera reach" | "camera re-solve" | "no controls" | "census stale" | "label refused" }

/**
 * The ratchet: which failures are new or worse than the baseline lists (either fails the gate), and which listed entries
 * resolved or improved. A listed entry the gate couldn't judge this time (its object unverified) is NOT resolved: it's
 * "unverified", counted on its own (the review, 2 Dec: blocking must never look like fixing).
 */
export function ratchet(found: readonly Failure[], known: readonly KnownFailure[], unverified: readonly Unverified[] = []) {
  const byKey = new Map(known.map((k) => [keyOf(k), k]));
  const fresh: Failure[] = [], worse: { failure: Failure; listed: number }[] = [], improved: { failure: Failure; listed: number }[] = [], matched = new Set<string>();
  for (const f of found) {
    const k = byKey.get(keyOf(f));
    if (!k) { fresh.push(f); continue; }
    matched.add(keyOf(f));
    if (k.value === null || f.value === null) continue;
    const slack = f.kind === "turned" ? RATCHET_DEG : RATCHET_CM;
    if (f.value > k.value + slack) worse.push({ failure: f, listed: k.value });
    else if (f.value < k.value - slack) improved.push({ failure: f, listed: k.value });
  }
  const why = new Map(unverified.map((u) => [`${u.camera}\u0000${u.object}`, u.why]));
  const whyOf = (k: KnownFailure) => why.get(`${k.camera}\u0000${k.object.replace(/ piece \d+$/, "")}`);
  const gone = known.filter((k) => !matched.has(keyOf(k)));
  const unjudged = gone.filter((k) => whyOf(k)).map((k) => ({ ...k, why: whyOf(k)! }));
  const resolved = gone.filter((k) => !whyOf(k));
  return { ok: fresh.length === 0 && worse.length === 0, fresh, worse, improved, resolved, unverified: unjudged, known: matched.size };
}

interface Camera { pos: [number, number, number]; ypr: [number, number, number]; f_mm: number; aspect: number; rms_px: number | null; capYawDeg: number; sailDeg: number }
interface Label {
  camera: string;
  controls?: { on: string; his: [number, number]; model?: [number, number]; model_xyz?: [number, number, number]; note?: string }[];
  objects: { id: string; on: string; contacts: [number, number][]; front?: [[number, number], [number, number]];
    /** A moving part the frame shows in another state than the model's rest (a gate open ~106°): its position isn't judged
     * from this camera, with this reason (release 10, the review). Moving parts only (MOVING_PART). */
    stateDiffers?: string;
    /** A hinged stage gate (extras.gate) as open as in the frame: degrees from closed, measured on the leaf's outer post.
     * The camera's outline pass and the gate both pose the gate so (release 10, the review). */
    swingDeg?: number;
    /** An object nothing under it can measure (a hanging lantern): its own features, each source pixel against the model
     * object's same feature point (model_xyz, Blender m, read off the model, never cast from the pixel), judged like a
     * control (the point's distance from the pixel's ray). In place of contacts (release 10, 2 Dec). */
    features?: { his: [number, number]; model_xyz: [number, number, number]; note?: string }[];
    /** The pack (its GLB's sha-256, 8+ hex) the features' model points were read on: the gate refuses any other
     * (tools/placement/reread-features.ts carries them to a new pack). */
    read_on?: string }[];
  unseen?: { id: string; reason: string; /** why the model is right to show it on more than UNSEEN_REVIEW_SHARE of this frame */ modelShows?: string }[];
}
interface SheetObject { name: string; part: string; world?: { lo: number[]; hi: number[]; /** plan outline, world (x, z) */ hull?: number[][] }; /** a placed object recorded piece by piece (pieces more than 0.5 m apart): which, of how many */ piece?: number; pieces?: number }

/** The frame's own size, from its header (PNG or JPEG). */
export function imageSize(file: string): [number, number] {
  const b = readFileSync(file);
  if (b[0] === 0x89 && b[1] === 0x50) return [b.readUInt32BE(16), b.readUInt32BE(20)];
  for (let i = 2; i < b.length;) {
    if (b[i] !== 0xff) { i++; continue; }
    const m = b[i + 1], len = b.readUInt16BE(i + 2);
    if (m >= 0xc0 && m <= 0xcf && m !== 0xc4 && m !== 0xc8 && m !== 0xcc) return [b.readUInt16BE(i + 7), b.readUInt16BE(i + 5)];
    i += 2 + len;
  }
  throw new Error(`can't read the size of ${file}`);
}

/** The ray through a pixel of the frame (its own W×H), as the app's held camera makes it: 36 mm horizontal fit,
 * bake_area.py's cam_R_from_ypr (Blender, Z up), then into glTF (Y up). */
export function pixelRay(c: Camera, px: number, py: number, W: number, H: number): { origin: Vector3; dir: Vector3 } {
  const [yaw, pitch, roll] = c.ypr.map((d) => (d * Math.PI) / 180);
  const fwd = new Vector3(Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch));
  const right0 = new Vector3().crossVectors(fwd, new Vector3(0, 0, 1)).normalize(), up0 = new Vector3().crossVectors(right0, fwd);
  const right = right0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(up0, Math.sin(roll));
  const up = up0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(right0, -Math.sin(roll));
  const fpx = (c.f_mm / 36) * W;
  const d = fwd.clone().addScaledVector(right, (px - W / 2) / fpx).addScaledVector(up, -(py - H / 2) / fpx).normalize();
  const g = (v: Vector3) => new Vector3(v.x, v.z, -v.y);
  return { origin: g(new Vector3(...c.pos)), dir: g(d) };
}

/** The other way: the pixel (W×H) of a Blender world point, through the camera as pixelRay builds it; null behind it. */
export function pixelOf(c: Camera, xyz: readonly number[], W: number, H: number): [number, number] | null {
  const [yaw, pitch, roll] = c.ypr.map((d) => (d * Math.PI) / 180);
  const fwd = new Vector3(Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch));
  const right0 = new Vector3().crossVectors(fwd, new Vector3(0, 0, 1)).normalize(), up0 = new Vector3().crossVectors(right0, fwd);
  const right = right0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(up0, Math.sin(roll));
  const up = up0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(right0, -Math.sin(roll));
  const d = new Vector3(...xyz).sub(new Vector3(...c.pos)), z = d.dot(fwd), fpx = (c.f_mm / 36) * W;
  return z <= 0 ? null : [W / 2 + (fpx * d.dot(right)) / z, H / 2 - (fpx * d.dot(up)) / z];
}

/** The node a label names: a part ("floor-1"), any node by its glTF name ("obj:drive-barrel-3"), or the camera's own
 * floor ("floor": the first floor-like surface the ray meets). */
export function nodeOf(model: Model, name: string): Object3D | null {
  const part = model.mill.parts.get(name.replace(/^part:/, ""));
  if (part) return part;
  let hit: Object3D | null = null;
  model.root.traverse((o) => { if (!hit && nodeName(o) === name) hit = o; });
  return hit;
}
const FLOORS = /^(floor-\d|ground|stage|quay|dock)$/;
function surfaceMeshes(model: Model, on: string): Object3D[] {
  if (on === "floor") return [...model.mill.parts].filter(([id]) => FLOORS.test(id)).map(([, n]) => n);
  const n = nodeOf(model, on);
  return n ? [n] : [];
}
/** The part a hit belongs to. */
const partOfHit = (o: Object3D): string => { for (let p: Object3D | null = o; p; p = p.parent) { const n = nodeName(p); if (n.startsWith("part:")) return n.slice(5); } return "?"; };

/** A label's contacts on its surface. A named node keeps every contact that meets it (a spindle or a post is curved:
 * no plane to hold them to). On "floor", the floor part most of them meet, then within 5 cm of their median plane (a
 * contact past an edge or over an opening lands on a floor below, or the ground). Why each dropped one was dropped. */
export interface ContactCast { hits: { p: Vector3; n: Vector3; object?: Object3D; origin?: Vector3; px?: [number, number] }[]; missed: number; otherFloor: number; offPlane: number; noNode: boolean }
function castContacts(model: Model, c: Camera, pxs: [number, number][], W: number, H: number, on: string): ContactCast {
  if (!surfaceMeshes(model, on).length) return { hits: [], missed: pxs.length, otherFloor: 0, offPlane: 0, noNode: true };
  let hits = pxs.map((px) => cast(model, c, px, W, H, on)).filter((h): h is { p: Vector3; n: Vector3; part: string; object: Object3D; origin: Vector3; px: [number, number] } => !!h);
  const missed = pxs.length - hits.length;
  let otherFloor = 0, offPlane = 0;
  if (on === "floor" && hits.length) {
    // The camera's own floor: the floor part straight below the eye (not the one most contacts meet: contacts on a
    // rail all reach the ground outside, and would outvote it).
    const mine = floorBelow(model, c) ?? hits[0].part;
    otherFloor = hits.filter((h) => h.part !== mine).length;
    hits = hits.filter((h) => h.part === mine);
    if (hits.length >= 3) {
      // A floor is level: heights, not a plane through averaged hit normals (a hit on a board's edge or a hole's rim
      // faces sideways and would tilt it).
      const d = hits.map((h) => h.p.y), med = [...d].sort((a, b) => a - b)[Math.floor((d.length - 1) / 2)];
      offPlane = d.filter((x) => Math.abs(x - med) > 0.05).length;
      hits = hits.filter((_, i) => Math.abs(d[i] - med) <= 0.05);
    }
  }
  return { hits, missed, otherFloor, offPlane, noNode: false };
}
/** The floor part straight below a camera's eye, or null. */
function floorBelow(model: Model, c: Camera): string | null {
  const { origin } = pixelRay(c, 0, 0, 1, 1);
  const rc = new Raycaster(origin, new Vector3(0, -1, 0), 0.05, 50);
  const h = rc.intersectObjects(surfaceMeshes(model, "floor"), true)[0];
  return h ? partOfHit(h.object) : null;
}
/** Why a label's contacts can't be measured, in words a labeller can act on. */
export function contactProblem(on: string, total: number, r: Omit<ContactCast, "hits"> & { kept: number }): string {
  if (r.noNode) return `"${on}" names no node in the model (a part's id, e.g. "floor-1", or a node's glTF name)`;
  const why = [r.missed && `${r.missed} miss "${on}" (the ray passes it: the camera, or the model's surface isn't there)`,
    r.otherFloor && `${r.otherFloor} reach a floor only beyond the camera's own (a lower floor or the ground outside: the contact is above the floor, e.g. on a rail or a rim, not where the object meets it; or past an edge, through an opening)`,
    r.offPlane && `${r.offPlane} lie over 5 cm above or below the others (on a step, a beam or a raised board of that floor)`].filter(Boolean).join("; ");
  return `only ${r.kept} of ${total} contacts measure on "${on}" (3 needed): ${why}`;
}

/** Blender world (Z up) ↔ glTF (Y up). */
export const fromBlender = (v: readonly number[]) => new Vector3(v[0], v[2], -v[1]);
export const toBlender = (v: Vector3): [number, number, number] => [v.x, -v.z, v.y];
/** A world point's distance from the pixel's ray through the camera (m): the camera's error at that point's depth; null
 * when the point is behind the camera. */
export function controlOffset(c: Camera, his: [number, number], W: number, H: number, xyz: readonly number[]): number | null {
  const { origin, dir } = pixelRay(c, his[0], his[1], W, H), d = fromBlender(xyz).sub(origin), along = d.dot(dir);
  return along <= 0 ? null : d.addScaledVector(dir, -along).length();
}
/**
 * How far a control's model point moves with the drive's phase (m): it rides the node that turns it (a shaft, a wheel, a
 * runner frame), and the model renders the drive at the camera's sail angle while the frame caught it at whatever phase
 * it was in. Over PHASE_FREE_M, the control measures the phase, not the camera (release 10, the review, 2 Dec:
 * gf-2053-verfwaren's control on runner-frame-s read 26 cm, and the frame's track pose is reliable). A point on its
 * shaft's axis doesn't move and passes. 0 for a node nothing turns (the cap's yaw is part of the camera's state).
 */
export const PHASE_FREE_M = 0.02;
export function phaseTravel(model: Model, on: string, xyz: readonly number[], at: Parameters<typeof setState>[1]): number {
  const node = nodeOf(model, on);
  if (!node) return 0;
  const movers = new Set(model.meshes.map((m) => m.motion).filter((m): m is Object3D => !!m && nodeName(m) !== "part:cap"));
  let mover: Object3D | null = null;
  for (let o: Object3D | null = node; o && !mover; o = o.parent) if (movers.has(o)) mover = o;
  if (!mover) return 0;
  const p0 = fromBlender(xyz), local = mover.worldToLocal(p0.clone());
  let far = 0;
  // A full turn of the slowest shaft (the spindles, 0.38× the sails) in 15° of sail.
  for (let ds = 15; ds <= 960; ds += 15) { setState(model, { ...at, sailDeg: at.sailDeg + ds }); far = Math.max(far, mover.localToWorld(local.clone()).distanceTo(p0)); }
  setState(model, at);
  return far;
}

/**
 * What hides a control's model point from the camera in the model, if anything: the nearest surface on the line from the
 * camera to it, more than HIDDEN_M in front of it, that isn't the control's own node (a shaft's axis sits inside its own
 * shaft) or a turning part (the model's drive is at rest, the footage's at whatever phase). A model point nothing shows can't have
 * been read off the model's view (2 Dec: df-2037-camshaft's floor-1 points lay behind the model's sack; 2052-t29's
 * shaft-axis points behind a stair). Reported, not refused: glass (the Red Room's viewing window), pickets and spokes hide
 * a single ray where the frame sees through, and a model point may come from the model's geometry rather than its view.
 * On 2a76a802 (2 Dec, labels at beaddf5): 22 of 145 controls; check each with control-pairs.py.
 */
export const HIDDEN_M = 0.05;
export function hiddenBy(model: Model, c: Camera, on: string, xyz: readonly number[]): { part: string; inFrontM: number } | null {
  const own = nodeOf(model, on), p = fromBlender(xyz);
  const origin = pixelRay(c, 0, 0, 2, 2).origin, d = p.clone().sub(origin), dist = d.length();
  const under = (o: Object3D) => { for (let x: Object3D | null = o; x; x = x.parent) if (x === own) return true; return false; };
  const occluders = model.meshes.filter((m) => !(m.motion && nodeName(m.motion) !== "part:cap") && !under(m.mesh)).map((m) => m.mesh);
  const rc = new Raycaster(origin, d.normalize(), 0.05, dist - HIDDEN_M);
  rc.firstHitOnly = true as never;
  const h = rc.intersectObjects(occluders, false).sort((a, b) => a.distance - b.distance)[0];
  return h ? { part: partOfHit(h.object), inFrontM: +(dist - h.distance).toFixed(2) } : null;
}

/** A control derived from the source pixel through the camera: its model point within 1 mm of the pixel's cast. */
export const CIRCULAR_M = 0.001;
export function circularControl(xyz: readonly number[], hisCast: readonly number[] | null): boolean {
  return !!hisCast && Math.hypot(xyz[0] - hisCast[0], xyz[1] - hisCast[1], xyz[2] - hisCast[2]) < CIRCULAR_M;
}
/** Where a pixel's ray first meets the named surface, in Blender world coordinates (the controls' converter), or null. */
export function castBlender(model: Model, c: Camera, px: [number, number], W: number, H: number, on: string): [number, number, number] | null {
  const h = cast(model, c, px, W, H, on);
  return h ? toBlender(h.p) : null;
}

/** Where a pixel's ray first meets a surface: the point, its normal (world) and its part, or null. */
function cast(model: Model, c: Camera, px: [number, number], W: number, H: number, on: string): { p: Vector3; n: Vector3; part: string; object: Object3D; origin: Vector3; px: [number, number] } | null {
  const { origin, dir } = pixelRay(c, px[0], px[1], W, H);
  const rc = new Raycaster(origin, dir, 0.05, 200);
  rc.firstHitOnly = true as never;
  const hits = rc.intersectObjects(surfaceMeshes(model, on), true);
  const h = hits[0];
  if (!h) return null;
  const n = h.face ? h.face.normal.clone().transformDirection(h.object.matrixWorld) : new Vector3(0, 1, 0);
  if (n.dot(dir) > 0) n.negate();
  return { p: h.point.clone(), n, part: partOfHit(h.object), object: h.object, origin: origin.clone(), px };
}

/**
 * A STRAY contact (release 11, the review: a contact on door-shed-east-entry whose ray passed through the open doorway
 * met the shed wall 18 m behind, and read as a 52 cm "model error"): one whose hit lands farther from its object than any
 * plausible misplacement, more than max(STRAY_MIN_M, the object's own size) from its box, or more than STRAY_PAST_M
 * beyond it along the ray (through a gap). Refused, so it can't pass for a model error. A contact merely 15-50 cm off is
 * NOT stray: that is what a real misplacement looks like, and refusing it would hide one. World (glTF) points.
 */
export const STRAY_MIN_M = 1, STRAY_PAST_M = 1;
export function strayContact(box: Box3, hit: Vector3, eye: Vector3): string | null {
  const bound = Math.max(STRAY_MIN_M, box.getSize(new Vector3()).length()), away = box.distanceToPoint(hit);
  if (away > bound) return `lands ${away.toFixed(2)} m from the object (more than ${bound.toFixed(2)} m: its size, at least ${STRAY_MIN_M} m)`;
  const dir = hit.clone().sub(eye).normalize(), depth = hit.clone().sub(eye).dot(dir);
  let far = -Infinity;
  for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) far = Math.max(far, new Vector3(x, y, z).sub(eye).dot(dir));
  if (depth > far + STRAY_PAST_M) return `lands ${(depth - far).toFixed(2)} m past the object along the ray (it went through a gap)`;
  return null;
}

/** A convex hull (2D, counter-clockwise). Fewer than two distinct points: those points (a lone point is its own
 * "hull": the monotone chain would drop it, and an empty polygon can't be fitted; drop 2's new nodes had one). */
export function hull(pts: Vector2[]): Vector2[] {
  const distinct = pts.filter((p, i) => pts.findIndex((q) => q.distanceToSquared(p) < 1e-12) === i);
  if (distinct.length < 2) return distinct;
  return monotoneHull(distinct);
}
function monotoneHull(pts: Vector2[]): Vector2[] {
  const p = [...pts].sort((a, b) => a.x - b.x || a.y - b.y), cross = (o: Vector2, a: Vector2, b: Vector2) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lo: Vector2[] = [], hi: Vector2[] = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of [...p].reverse()) { while (hi.length >= 2 && cross(hi[hi.length - 2], hi[hi.length - 1], q) <= 0) hi.pop(); hi.push(q); }
  return lo.slice(0, -1).concat(hi.slice(0, -1));
}
function nearestOnPolygon(poly: Vector2[], q: Vector2): Vector2 {
  let best = poly[0], bd = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length], ab = b.clone().sub(a);
    const t = Math.max(0, Math.min(1, q.clone().sub(a).dot(ab) / Math.max(ab.lengthSq(), 1e-12)));
    const p = a.clone().addScaledVector(ab, t), d = p.distanceToSquared(q);
    if (d < bd) { bd = d; best = p; }
  }
  return best;
}
/** The translation that puts a footprint's outline through the contacts (2D, iterative closest point). */
export function fitFootprint(poly: Vector2[], contacts: Vector2[]): Vector2 {
  const t = new Vector2();
  for (let k = 0; k < 60; k++) {
    const step = new Vector2();
    for (const c of contacts) step.add(c.clone().sub(nearestOnPolygon(poly.map((p) => p.clone().add(t)), c)));
    step.divideScalar(contacts.length);
    t.add(step);
    if (step.length() < 1e-4) break;
  }
  return t;
}

type Census = { name: string; share: number; piece?: number }[];
/** A camera's census and the GLB it was made from (null: written before the sha was recorded). */
export interface CensusFile { sha: string | null; objects: Census; /** older than its camera's outline pass */ older?: boolean }
function readCensus(dir: string): CensusFile | null {
  if (!existsSync(join(dir, "census.json"))) return null;
  const c = JSON.parse(readFileSync(join(dir, "census.json"), "utf8")) as Census | { glb_sha256?: string | null; objects: Census };
  // The sheet step must follow the outline pass: a census older than its objects.json is of the camera before (1 Dec: the
  // sheet step failed twice after a pass, and the GLB's sha alone didn't show it).
  const older = existsSync(join(dir, "objects.json")) && statSync(join(dir, "census.json")).mtimeMs < statSync(join(dir, "objects.json")).mtimeMs;
  return Array.isArray(c) ? { sha: null, objects: c, older } : { sha: c.glb_sha256 ?? null, objects: c.objects, older };
}
export const staleCensus = (cam: string, c: CensusFile, glbSha: string): string | null =>
  c.sha !== glbSha ? `${cam}: census stale (made from ${c.sha ? c.sha.slice(0, 16) : "an unrecorded model"}, checking ${glbSha.slice(0, 16)}): re-run the outline pass and placement-sheet.py`
    : c.older ? `${cam}: census stale (older than its outline pass: placement-sheet.py didn't run after it)` : null;
/**
 * A RE-SOLVE exclusion ("re-solve: <why>"): the camera's pose isn't valid on this model (release 11, the review: the
 * Commons cap cameras, landmark-solved against release 10's floors, sit inside or under the re-stacked decks). Unlike an
 * ordinary exclusion it holds even over the camera's labels (kept for its re-solve, not judged), and its census isn't
 * checked: what an invalid pose sees means nothing.
 */
export const isResolveExclusion = (why: string | undefined) => typeof why === "string" && /^re-solve\b/i.test(why.trim());

/** The solved set's coverage: every camera is labelled, or excluded with a reason; an exclusion holds only while its
 * census shows no placed object over COVER_SHARE (a prop added later can't hide behind it; the review, 1 Dec). A
 * missing census on an excluded camera fails too: the exclusion can't be checked. A re-solve exclusion isn't checked. */
export function coverage(solved: string[], labelled: Set<string>, excluded: Record<string, string>, censusOf: (cam: string) => CensusFile | null, glbSha: string): { notLabelled: string[]; failures: string[] } {
  const notLabelled = solved.filter((cam) => !labelled.has(cam) && !excluded[cam]), failures: string[] = [];
  for (const cam of notLabelled) failures.push(`${cam}: not labelled (spec/placement/${cam}.json, or a reason in spec/placement/excluded.json)`);
  for (const cam of solved.filter((c) => excluded[c] && !labelled.has(c) && !isResolveExclusion(excluded[c]))) {
    const census = censusOf(cam);
    if (!census) { failures.push(`${cam}: excluded ("${excluded[cam]}") but it has no census.json to check that against: run tools/placement-sheet.py`); continue; }
    const stale = staleCensus(cam, census, glbSha);
    if (stale) { failures.push(`${stale} (excluded: "${excluded[cam]}")`); continue; }
    for (const k of census.objects.filter((k) => k.share > COVER_SHARE)) failures.push(`${cam}: excluded ("${excluded[cam]}") but ${k.name} is in view (${(k.share * 100).toFixed(2)}% of the frame): label it`);
  }
  return { notLabelled, failures };
}

/** A model object's points (world, posed): an obj:* node or a whole part by its meshes; "part #n" by its box. */
export function objectPoints(model: Model, id: string, sheet: SheetObject[]): { pts: Vector3[]; frame: Object3D | null; boxOnly?: boolean } | null {
  const bare = id.replace(/^obj:/, "");
  const node = nodeOf(model, id) ?? (id.startsWith("obj:") ? null : nodeOf(model, bare));
  if (node && !/ #\d+$/.test(id)) {
    const pts: Vector3[] = [];
    node.updateWorldMatrix(true, true);
    node.traverse((o) => { const m = o as Mesh; if (!m.isMesh) return; const P = m.geometry.attributes.position; for (let i = 0; i < P.count; i++) pts.push(new Vector3().fromBufferAttribute(P, i).applyMatrix4(m.matrixWorld)); });
    return pts.length ? { pts, frame: node } : null;
  }
  const s = sheet.find((o) => o.name === bare && o.world);
  if (!s?.world) return null;
  return { ...piecePoints(s.world), frame: null };
}

/**
 * The footprint fit on a surface: the contacts' plane, the object's points nearest it (its footprint) in that plane, and
 * the shift that moves the footprint onto the contacts: the model is `off` (world) away from where it should be.
 */
export function fitOn(pts: readonly Vector3[], hits: readonly { p: Vector3; n: Vector3 }[]): { off: Vector3; offM: number; u: Vector3; v: Vector3; eachM: number[]; residualM: number[] } {
  const origin = hits.reduce((a, h) => a.add(h.p), new Vector3()).divideScalar(hits.length);
  const n = hits.reduce((a, h) => a.add(h.n), new Vector3()).normalize();
  const u = new Vector3().crossVectors(n, Math.abs(n.y) < 0.9 ? new Vector3(0, 1, 0) : new Vector3(1, 0, 0)).normalize(), v = new Vector3().crossVectors(n, u);
  const h = pts.map((p) => p.clone().sub(origin).dot(n)), near = Math.min(...h.map((x) => Math.abs(x)));
  const foot = pts.filter((_, i) => Math.abs(h[i]) <= near + 0.1).map((p) => new Vector2(p.clone().sub(origin).dot(u), p.clone().sub(origin).dot(v)));
  const poly = hull(foot), cs = hits.map((x) => new Vector2(x.p.clone().sub(origin).dot(u), x.p.clone().sub(origin).dot(v)));
  const t = fitFootprint(poly, cs);
  const off = u.clone().multiplyScalar(t.x).addScaledVector(v, t.y);
  // Each contact's own distance to the outline (as the model stands), and what's left after the fitted shift: contacts
  // that agree leave small residuals; one picked off the object's foot leaves a large one (INCONSISTENT).
  const moved = poly.map((p) => p.clone().add(t));
  return { off, offM: off.length(), u, v, eachM: cs.map((q) => q.distanceTo(nearestOnPolygon(poly, q))), residualM: cs.map((q) => q.distanceTo(nearestOnPolygon(moved, q))) };
}

/**
 * INCONSISTENT contacts (release 11, the review): an object's contacts disagree when, after the shift that seats its
 * footprint on them, they sit at distances off the outline that differ by more than the camera's tolerance (one on a
 * post's foot, another picked 40 cm inward on the deck). Residuals that are large but EQUAL are contacts agreeing with
 * each other on an outline of another size or shape (2058's north window: 27 / 27 / 27 / 27 cm), not a slipped pick,
 * so they aren't flagged. A flag, not a refusal: the object stays measured and each contact's numbers are reported, so a
 * person checks the picks. (Contacts picked off the foot by the same amount everywhere agree: features on the object
 * itself, not contacts, judge railings, fences and guardrails.)
 */
export function inconsistentContacts(residualM: readonly number[], tol: number): string | null {
  const spread = Math.max(...residualM) - Math.min(...residualM);
  return residualM.length >= 3 && spread > tol ? `its contacts disagree: after the fit, ${residualM.map((r) => `${(r * 100).toFixed(0)}`).join(" / ")} cm off its outline, ${(spread * 100).toFixed(0)} cm apart (tolerance ${(tol * 100).toFixed(0)} cm): check the picks` : null;
}

/**
 * A placed object recorded piece by piece: the pieces this view's census shows (over COVER_SHARE; all of them if it shows
 * none), each fitted on its own hull with the contacts nearest it (fewer than 3: not judged). A piece over `tol` is FAIL.
 */
export function judgePieces(name: string, pieces: readonly SheetObject[], census: Census, hits: readonly { p: Vector3; n: Vector3 }[], tol: number, flagged: boolean | string = false) {
  const visible = pieces.filter((p) => (census.find((k) => k.name === name && k.piece === p.piece)?.share ?? 0) > COVER_SHARE);
  const judged = visible.length ? visible : [...pieces];
  // Each contact to the piece it lies nearest among ALL pieces (one on a hidden piece is never lent to a visible one).
  const groups = new Map<SheetObject, { p: Vector3; n: Vector3 }[]>();
  for (const h of hits) { const i = nearestPiece([h.p.x, h.p.z], pieces.map((p) => p.world?.hull ?? [])); if (i >= 0) groups.set(pieces[i], [...(groups.get(pieces[i]) ?? []), h]); }
  const verdicts = judged.map((p) => {
    const hs = groups.get(p) ?? [];
    if (hs.length < 3) return { piece: p.piece!, of: p.pieces!, contacts: hs.length, verdict: hs.length ? "too few contacts" : "no contacts" } as { piece: number; of: number; contacts: number; offsetCm?: number; toward?: string; verdict: string };
    const { off, offM } = fitOn(piecePoints(p.world!).pts, hs);
    const over = !flagged && offM > tol;
    return { piece: p.piece!, of: p.pieces!, contacts: hs.length, offsetCm: +(offM * 100).toFixed(1), toward: offM > 0.005 ? compass(off) : "", verdict: flagged ? (typeof flagged === "string" ? flagged : "camera flagged") : over ? "FAIL" : "ok" };
  });
  return { verdicts, judged };
}

/** Which of these plan outlines (world x, z) a point belongs to: the one it lies in, else the nearest. */
export function nearestPiece(p: readonly [number, number], hulls: readonly (readonly number[][])[]): number {
  let best = -1, bestD = Infinity;
  hulls.forEach((h, i) => {
    let inside = h.length >= 3, d = Infinity;
    for (let j = 0, k = h.length - 1; j < h.length; k = j++) {
      const [ax, az] = h[k], [bx, bz] = h[j], ex = bx - ax, ez = bz - az;
      if ((bx - ax) * (p[1] - az) - (bz - az) * (p[0] - ax) < 0) inside = false; // a convex hull, counter-clockwise
      const t = Math.max(0, Math.min(1, ((p[0] - ax) * ex + (p[1] - az) * ez) / (ex * ex + ez * ez || 1)));
      d = Math.min(d, Math.hypot(p[0] - (ax + t * ex), p[1] - (az + t * ez)));
    }
    if (inside) d = 0;
    if (d < bestD) { bestD = d; best = i; }
  });
  return best;
}

/**
 * A split piece's points ("part #n": the outline pass's connected geometry): its plan hull (world x, z) at its lowest and
 * highest y, so its footprint is its real outline. Without a hull (a pass from before 1 Dec, release 9) its box's eight
 * corners, which inflate an oblique piece's error: `boxOnly` says so.
 */
export function piecePoints(world: { lo: number[]; hi: number[]; hull?: number[][] }): { pts: Vector3[]; boxOnly: boolean } {
  const [lo, hi] = [world.lo, world.hi], pts: Vector3[] = [];
  if (world.hull?.length) {
    for (const y of [lo[1], hi[1]]) for (const [x, z] of world.hull) pts.push(new Vector3(x, y, z));
    return { pts, boxOnly: false };
  }
  for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) pts.push(new Vector3(x, y, z));
  return { pts, boxOnly: true };
}

/**
 * An object's contacts must land on what it stands on or hangs from, never on the object itself: a ray cast onto the
 * object reads ~0 wherever it hits (it measures hit or miss, not distance; the review, 2 Dec, on 84a3f5a's
 * lantern-drive-2 cast "on" itself). Null when "on" names another node. A contact that lands on the object through an
 * "on" node containing it (a window in its wall, a railing on its deck) is judged by how PROUD of that surface the hit
 * is: flush (within PROUD_M) it still measures across the ray; proud, the hit's depth moves with the object (the
 * review, 2 Dec), and the label is refused by proudProblem.
 */
export function selfCastProblem(id: string, on: string): string | null {
  const bare = (x: string) => x.replace(/^(obj:|part:)/, "");
  if (bare(on) === bare(id)) return `its contacts are cast onto the object itself, which reads ~0 wherever a ray hits (hit or miss, not distance): cast them onto what it stands on, or label its "features" (the pixel against the model's same feature point) for an object nothing under it can measure`;
  return null;
}

/** How far proud of its containing surface a contact that landed on the object may be (m). */
export const PROUD_M = 0.05;
/** The refusal for contacts that landed on the object standing proud of the surface ("on") that contains it, or null. */
export function proudProblem(on: string, proudM: readonly number[]): string | null {
  const proud = proudM.filter((d) => d > PROUD_M);
  if (!proud.length) return null;
  const worst = Math.max(...proud);
  return `${proud.length} of its contacts land on the object itself ${Number.isFinite(worst) ? `up to ${(worst * 100).toFixed(0)} cm` : "far"} proud of ${on} (the hit's depth moves with the object, so it reads ~0 along the ray): put them where the object meets ${on}, on ${on} itself, or label its "features"`;
}
/** The nearest point of the "on" node's own geometry (never the object's) to a contact that hit the object (m; up to 1 m). */
function proudOf(model: Model, onNode: Object3D, selfNode: Object3D, p: Vector3): number {
  const under = (x: Object3D, n: Object3D) => { for (let y: Object3D | null = x; y; y = y.parent) if (y === n) return true; return false; };
  let best = Infinity;
  for (const m of model.meshes) {
    if (!under(m.mesh, onNode) || under(m.mesh, selfNode)) continue;
    const local = p.clone().applyMatrix4(m.mesh.matrixWorld.clone().invert());
    const hit = m.bvh.closestPointToPoint(local, undefined, 0, 1);
    if (hit) best = Math.min(best, hit.point.clone().applyMatrix4(m.mesh.matrixWorld).distanceTo(p));
  }
  return best;
}

/** The outline pass's piece a "#N" label names ("runner-barrier #6": one object of a merged prop), or null for a node's own label. */
export function pieceOf<T extends { name: string; part?: string; world?: unknown }>(id: string, sheet: readonly T[]): (T & { part: string }) | null {
  if (!/ #\d+$/.test(id)) return null;
  const s = sheet.find((o) => o.name === id.replace(/^obj:/, "") && o.world && o.part);
  return (s as T & { part: string }) ?? null;
}

/** The distance (m) from a world point (glTF) to the nearest surface of the meshes under `node`, up to `maxM` (Infinity beyond). */
export function surfaceDistance(model: Model, node: Object3D, p: Vector3, maxM = 1): number {
  let best = Infinity;
  for (const m of model.meshes) {
    let under = false;
    for (let x: Object3D | null = m.mesh; x && !under; x = x.parent) under = x === node;
    if (!under) continue;
    const hit = m.bvh.closestPointToPoint(p.clone().applyMatrix4(m.mesh.matrixWorld.clone().invert()), undefined, 0, maxM);
    if (hit) best = Math.min(best, hit.point.clone().applyMatrix4(m.mesh.matrixWorld).distanceTo(p));
  }
  return best;
}

/**
 * A point on a part whose geometry changed between two packs (no whole-part rigid move), carried by how the part's
 * geometry AROUND it moved (release 11: the re-stack reshaped the base, the weeg, the thatch and the stage, while each
 * patch of them only rose with its floor). Its vertices within LOCAL_CARRY_R of the point in the first pack (twice that
 * when too few) are tried against each candidate shift (the release's own moves); a shift is exact when every one of
 * them lands within 1 cm of a vertex of the second pack. Exactly one exact shift carries the point; none, or several (a
 * repeating pattern fits more than one), is a re-pick. glTF world space; the candidates should be distinct (1 cm).
 */
export const LOCAL_CARRY_R = 0.25, LOCAL_CARRY_MIN = 6;
export function localShift(p: Vector3, a: readonly Vector3[], b: readonly Vector3[], candidates: readonly Vector3[]): { shift: Vector3; patch: number } | { problem: string } {
  let r = LOCAL_CARRY_R, patch = a.filter((q) => q.distanceTo(p) <= r);
  if (patch.length < LOCAL_CARRY_MIN) { r = 2 * LOCAL_CARRY_R; patch = a.filter((q) => q.distanceTo(p) <= r); }
  if (patch.length < LOCAL_CARRY_MIN) return { problem: `too few vertices round it (${patch.length} within ${r} m) to tell how it moved: re-pick` };
  // The second pack's vertices hashed in 1 cm cells: a point is matched when one lies within 1 cm of it.
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`, cell = (v: number) => Math.floor(v / 0.01), grid = new Map<string, Vector3[]>();
  for (const v of b) { const k = key(cell(v.x), cell(v.y), cell(v.z)); (grid.get(k) ?? grid.set(k, []).get(k)!).push(v); }
  const near = (q: Vector3) => {
    const x = cell(q.x), y = cell(q.y), z = cell(q.z);
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (let k = -1; k <= 1; k++)
      for (const v of grid.get(key(x + i, y + j, z + k)) ?? []) if (v.distanceToSquared(q) <= 1e-4) return true;
    return false;
  };
  const ok = candidates.filter((s) => patch.every((q) => near(q.clone().add(s))));
  if (ok.length === 1) return { shift: ok[0].clone(), patch: patch.length };
  return { problem: ok.length ? `its surroundings fit ${ok.length} of the release's moves (a repeating pattern): re-pick` : `its surroundings moved by none of the release's moves: re-pick` };
}

/**
 * How an object moved between two packs (its world points in each, glTF): when the two hold the same vertices, the
 * rigid move that best takes one onto the other (a translation and a turn about the vertical, the moves releases make:
 * a lantern raised, a board turned round), exact when every vertex lands within 1 cm; else (its geometry changed) the
 * shift of its box's centre, approximate. `map` carries a point on the object in the first pack to the second.
 */
export function rigidTransfer(a: readonly Vector3[], b: readonly Vector3[]): { map: (p: Vector3) => Vector3; exact: boolean; residualM: number; shiftM: number; turnDeg: number } {
  const centre = (ps: readonly Vector3[]) => ps.reduce((s, p) => s.add(p), new Vector3()).divideScalar(Math.max(1, ps.length));
  if (a.length && a.length === b.length) {
    const ca = centre(a), cb = centre(b);
    let sxx = 0, sxz = 0;
    for (let i = 0; i < a.length; i++) {
      const p = a[i].clone().sub(ca), q = b[i].clone().sub(cb);
      sxx += p.x * q.x + p.z * q.z; sxz += p.z * q.x - p.x * q.z;
    }
    const t = Math.atan2(sxz, sxx), cos = Math.cos(t), sin = Math.sin(t);
    const map = (p: Vector3) => { const d = p.clone().sub(ca); return new Vector3(d.x * cos + d.z * sin, d.y, -d.x * sin + d.z * cos).add(cb); };
    const residualM = Math.max(...a.map((p, i) => map(p).distanceTo(b[i])));
    if (residualM <= 0.01) return { map, exact: true, residualM, shiftM: cb.distanceTo(ca), turnDeg: Math.abs(((t * 180) / Math.PI + 540) % 360 - 180) };
  }
  const box = (ps: readonly Vector3[]) => new Box3().setFromPoints(ps as Vector3[]).getCenter(new Vector3());
  const shift = box(b).sub(box(a));
  return { map: (p) => p.clone().add(shift), exact: false, residualM: NaN, shiftM: shift.length(), turnDeg: NaN };
}

/**
 * A features label's model points count only on the pack they were read on (the review, 2 Dec: door-flat-2's
 * release-9 hinge points lay on release 10's wider leaf, on its surface, and read 19.3 cm where 2.7-9.6 was right; no
 * geometric test catches that without refusing good edge and face picks). Null when fine.
 */
export function readOnProblem(readOn: unknown, labelsSha: string): string | null {
  if (typeof readOn !== "string" || !/^[0-9a-f]{8,64}$/i.test(readOn)) return `names no pack its feature points were read on ("read_on": the GLB's sha-256, 8+ hex)`;
  if (!labelsSha.toLowerCase().startsWith(readOn.toLowerCase())) return `its feature points were read on pack ${readOn}, and this is ${labelsSha.slice(0, 8)}: carry them (tools/placement/reread-features.ts) or re-read them on this pack`;
  return null;
}

/**
 * A features label carried from one pack to another by its object's move: exact (the object moved rigidly) gives the
 * points on the new pack; otherwise its geometry changed and the points must be re-picked (null, with the reason).
 */
export function carryFeatures<F extends { model_xyz: readonly number[] }>(features: readonly F[], fromPts: readonly Vector3[], toPts: readonly Vector3[]):
  { features: F[]; shiftCm: number; turnDeg: number } | { problem: string } {
  const x = rigidTransfer(fromPts, toPts);
  if (!x.exact) return { problem: `its geometry changed between the packs (not a rigid move): re-pick its feature points on the new pack` };
  return { features: features.map((f) => ({ ...f, model_xyz: toBlender(x.map(fromBlender(f.model_xyz))) })), shiftCm: +(x.shiftM * 100).toFixed(1), turnDeg: +x.turnDeg.toFixed(1) };
}

/**
 * An object judged by its own features (a hanging lantern): each feature's model point against the pixel's ray, like a
 * control (the point-to-ray distance is the reprojection error at the feature's depth, in m). Refused: fewer than 3, a
 * model point not on the object (over 2 cm from its surface on the pack being scored: a stale point, read off another
 * release's object, can sit inside this one's box and read wrong, 2 Dec: door-flat-2's release-9 hinge point read
 * 19.3 cm inside release 10's wider leaf), or a circular one (within 1 mm of the pixel's cast onto the
 * object). The offset is the WORST feature's, and "toward" is its way from the model's point to the ray: a rigid object
 * is right only if every feature is (2 Dec: st-2040-deck-e's railing, feet 2.5-5 cm, tops 22.5 cm out and down, read
 * 5 cm "ok" on the median: a lean hidden). Each feature's offset is returned (eachM) so a lean shows as their spread.
 */
export const FEATURES_MIN = 3, FEATURE_ON_OBJECT_M = 0.02;
export function judgeFeatures(c: Camera, W: number, H: number, features: readonly { his: [number, number]; model_xyz: readonly number[] }[],
  onObject: (p: Vector3) => boolean, castOnObject: (his: [number, number]) => readonly number[] | null): { offM: number | null; off: Vector3; eachM: number[]; problems: string[] } {
  const problems: string[] = [], offs: number[] = [], ways: Vector3[] = [];
  for (const f of features) {
    const p = fromBlender(f.model_xyz);
    if (!onObject(p)) { problems.push(`the feature at the frame's pixel (${f.his.join(", ")}) has a model point off the object (over ${FEATURE_ON_OBJECT_M * 100} cm from its surface on this pack: re-read it off this pack's object)`); continue; }
    if (circularControl(f.model_xyz, castOnObject(f.his))) { problems.push(`the feature at the frame's pixel (${f.his.join(", ")}) is circular (its model point is the source pixel cast onto the object): read it off the model`); continue; }
    const { origin, dir } = pixelRay(c, f.his[0], f.his[1], W, H), d = p.clone().sub(origin), along = d.dot(dir);
    if (along <= 0) { problems.push(`the feature at the frame's pixel (${f.his.join(", ")}) is behind the camera`); continue; }
    const toRay = d.clone().addScaledVector(dir, -along).negate(); // from the model's point to the ray
    offs.push(toRay.length()); ways.push(toRay);
  }
  if (offs.length < FEATURES_MIN) problems.push(`${offs.length} usable features (${FEATURES_MIN} needed)`);
  const worst = offs.indexOf(Math.max(...offs));
  return { offM: offs.length >= FEATURES_MIN ? offs[worst] : null, off: worst >= 0 ? ways[worst].clone() : new Vector3(), eachM: offs, problems };
}

const compass = (v: Vector3) => { // glTF (x, z) → Blender (x, -z): degrees clockwise from north (+Y)
  const b = ((Math.atan2(v.x, -v.z) * 180) / Math.PI + 360) % 360;
  return `${Math.round(b)}° (${["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(b / 45) % 8]})`;
};

export async function placementCheck(glb: string, labelsDir: string, sheetsDir: string, scorePack?: string) {
  const model = await loadModel(glb, resolve(app, "../spec/drive.json"));
  // --pack (the review, 2 Dec: "did this release's move make it worse"): the cameras, their controls and the labels as
  // they are (on `glb`, the pack the outline pass and the labels were made on), the objects scored on ANOTHER pack: its
  // surfaces for contacts, its objects' own points for their fits, and each features label's model points carried to that
  // pack's object (rigidTransfer). A piece of the current outline ("#N") isn't scored there.
  const om = scorePack ? await loadModel(scorePack, resolve(app, "../spec/drive.json")) : model;
  const glbSha = createHash("sha256").update(readFileSync(glb)).digest("hex");
  const cameras: Record<string, unknown>[] = [], failures: string[] = [], found: Failure[] = [], unverified: Unverified[] = [];
  // Objects whose contacts disagree (INCONSISTENT): flagged for a person to check the picks, still measured.
  const inconsistent: { camera: string; object: string; text: string }[] = [];
  // Every failure's text starts with its camera.
  const fail = (text: string, kind: FailureKind, object = "", value: number | null = null) => {
    failures.push(text);
    found.push({ camera: text.slice(0, text.indexOf(": ")), object, kind, value, text });
  };
  const labelled = new Set<string>(), seenAnywhere = new Set<string>(), allObjects = new Set<string>();
  const files = existsSync(labelsDir) ? readdirSync(labelsDir).filter(isLabelFile) : [];
  const excludedFile = join(labelsDir, "excluded.json");
  const excluded = existsSync(excludedFile) ? (JSON.parse(readFileSync(excludedFile, "utf8")) as Record<string, string>) : {};
  for (const f of files) {
    const L = JSON.parse(readFileSync(join(labelsDir, f), "utf8")) as Label;
    // Not a camera's labels (a baseline must be named known-*.json): said, never a crash.
    if (typeof L.camera !== "string" || !L.camera) { fail(`${f}: not a label file (no "camera"; a baseline is named known-*.json)`, "label-file", f); continue; }
    // A camera whose pose isn't valid on this model: its labels kept for the re-solve, not judged.
    if (isResolveExclusion(excluded[L.camera])) { cameras.push({ camera: L.camera, excluded: excluded[L.camera], objects: [], unseen: [], unlabelled: [], controls: [], controlsMedianCm: null, toleranceCm: 0, flagged: false }); continue; }
    const dir = join(sheetsDir, L.camera);
    if (!existsSync(join(dir, "objects.json"))) { fail(`${L.camera}: no outline pass for this model (review/placement/${L.camera}/objects.json)`, "no-outline"); continue; }
    const meta = JSON.parse(readFileSync(join(dir, "objects.json"), "utf8")) as { frame: string; camera: Camera; objects: SheetObject[] };
    const cf = readCensus(dir);
    if (!cf) { fail(`${L.camera}: no census.json (run tools/placement-sheet.py)`, "no-census"); continue; }
    const stale = staleCensus(L.camera, cf, glbSha);
    if (stale) {
      for (const o of L.objects) if (!/^(missing|extra):/.test(o.id)) unverified.push({ camera: L.camera, object: o.id, why: "census stale" });
      fail(stale, "stale"); cameras.push({ camera: L.camera, stale: true, objects: [], unseen: [], unlabelled: [], controls: [], controlsMedianCm: null, toleranceCm: 0, flagged: false }); continue;
    }
    const census = cf.objects;
    for (const o of meta.objects) allObjects.add(o.name);
    const [W, H] = imageSize(meta.frame), c = meta.camera;
    // The stage gates as open as the frame shows them (each gate label's swingDeg); without one, closed.
    const gs = gateSwingsOf(L.objects, (id) => gateOpenDegOf(model.mill.parts.get(id)));
    for (const p of gs.problems) fail(`${L.camera}: ${p}`, "control", p.split(":")[0]);
    const state = { sailDeg: c.sailDeg, capYawDeg: c.capYawDeg, label: L.camera, swings: gs.swings };
    setState(model, state);
    if (om !== model) setState(om, state);
    // Controls: the camera's own error near its objects.
    const controls = (L.controls ?? []).map((k) => {
      if (!k.model_xyz) { fail(`${L.camera}: a control on ${k.on} has no model_xyz (a pixel read off app.png: convert it with tools/placement/controls-xyz.ts)`, "control", `control ${k.on}`); return { on: k.on, offsetM: null }; }
      if (circularControl(k.model_xyz, castBlender(model, c, k.his, W, H, k.on))) {
        fail(`${L.camera}: the control on ${k.on} at the frame's pixel (${k.his.join(", ")}) is circular (its model_xyz is the source pixel cast onto the model): re-pick the model side from the model`, "control", `control ${k.on}`);
        return { on: k.on, offsetM: null, circular: true };
      }
      const travel = phaseTravel(model, k.on, k.model_xyz, state);
      if (travel > PHASE_FREE_M) {
        fail(`${L.camera}: the control on ${k.on} at the frame's pixel (${k.his.join(", ")}) rides a turning part (it moves ${(travel * 100).toFixed(0)} cm with the drive's phase, which the frame and the model don't share): re-pick it on static structure, or on its shaft's axis`, "control", `control ${k.on}`);
        return { on: k.on, offsetM: null, turning: +(travel * 100).toFixed(1) };
      }
      return { on: k.on, offsetM: controlOffset(c, k.his, W, H, k.model_xyz), hiddenBy: hiddenBy(model, c, k.on, k.model_xyz), ...(k.note ? { note: k.note } : {}) };
    });
    const offs = controls.map((k) => k.offsetM).filter((x): x is number => x !== null).sort((a, b) => a - b);
    const median = offs.length ? offs[Math.floor((offs.length - 1) / 2)] : null;
    const offFlag = median !== null && median > FLAG_CONTROLS_M;
    const tol = Math.max(MIN_TOL_M, median ?? 0);
    if (!offs.length) fail(`${L.camera}: no control points (2–4 on settled structure)`, "control", "(controls)");
    if (offFlag) fail(`${L.camera}: its controls are ${(median! * 100).toFixed(0)} cm off: the camera needs a re-solve (its objects not judged)`, "re-solve", "(controls)", +(median! * 100).toFixed(1));
    // Controls that cluster verify only the part of the frame they're in (the RULES' "spread across the frame").
    const judgedContacts = L.objects.filter((o) => !/^(missing|extra):/.test(o.id) && o.stateDiffers === undefined).flatMap((o) => (o.features?.length ? o.features.map((f) => f.his) : o.contacts));
    // Only controls that measure anything reach (not one refused: circular, turning, unconverted).
    const controlPx = (L.controls ?? []).filter((_, i) => controls[i].offsetM !== null).map((k) => k.his);
    const spread = controlSpread(controlPx, judgedContacts);
    const spreadFlag = !!spread && spread.share > SPREAD_SHARE;
    if (spreadFlag) fail(`${L.camera}: its controls cluster: ${spread!.beyond} of ${spread!.of} label contacts lie farther outside them than they span (${spread!.spreadPx} px): re-pick controls around its labels on sharp settled features, or re-solve (its objects beyond reach not judged)`, "spread", "(controls)", +(spread!.share * 100).toFixed(1));
    const flagged = offFlag || spreadFlag;
    const objects = L.objects.map((o) => {
      labelled.add(o.id.replace(/^obj:/, ""));
      if (o.id.startsWith("missing:")) { fail(`${L.camera}: ${o.id}: in the frame, not in the model`, "missing", o.id); return { id: o.id, verdict: "missing" }; }
      // The reverse: the model shows it, the frame doesn't (a model error: in the wrong place, or not there at all).
      if (o.id.startsWith("extra:")) { labelled.add(o.id.slice(6).replace(/^obj:/, "")); fail(`${L.camera}: ${o.id.slice(6)}: in the model, not in the frame`, "extra", o.id.slice(6)); return { id: o.id, verdict: "extra" }; }
      // A moving part in another state in the frame: labelled (coverage counts it), not judged on its position here.
      if (o.stateDiffers !== undefined) {
        const node = nodeOf(model, o.id) ?? nodeOf(model, o.id.replace(/^obj:/, ""));
        const problem = stateDiffersProblem(o.id, o.stateDiffers, !!node?.userData?.gate);
        if (problem) { fail(`${L.camera}: ${o.id}: ${problem}`, "control", o.id); return { id: o.id, verdict: "state label refused" }; }
        return { id: o.id, on: o.on, verdict: "state differs", reason: o.stateDiffers };
      }
      // Blocked per object (the review, 2 Dec): the whole camera when its controls are off; else an object with a contact
      // beyond its controls' reach. Its offsets are still measured and shown, never judged, and never read as resolved.
      const blockedBy: Unverified["why"] | null = offFlag ? "camera re-solve" : !offs.length ? "no controls" : beyondReach(controlPx, o.features?.length ? o.features.map((f) => f.his) : o.contacts) ? "camera reach" : null;
      if (blockedBy) unverified.push({ camera: L.camera, object: o.id, why: blockedBy });
      const blocked = blockedBy !== null, blockedVerdict = blockedBy === "camera re-solve" ? "camera flagged" : `unverified (${blockedBy})`;
      if (om !== model && pieceOf(o.id, meta.objects)) return { id: o.id, verdict: "not scored on another pack (a piece of the current outline)" };
      const selfNode = nodeOf(om, o.id) ?? nodeOf(om, o.id.replace(/^obj:/, ""));
      const underSelf = (x: Object3D) => { for (let y: Object3D | null = x; y; y = y.parent) if (y === selfNode) return true; return false; };
      // Judged by its own features (an object nothing under it can measure).
      if (o.features?.length) {
        if (o.contacts?.length) { fail(`${L.camera}: ${o.id}: give contacts or features, not both`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured" }; }
        const stale = readOnProblem(o.read_on, glbSha);
        if (stale) { fail(`${L.camera}: ${o.id}: ${stale}`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured", features: o.features.length }; }
        // A piece of a merged prop ("runner-barrier #6", the review 2 Dec: its foot out of frame, its features in view):
        // its feature points must lie on that piece's own geometry; the circularity cast goes onto the prop it's part of.
        const piece = pieceOf(o.id, meta.objects);
        const owner = selfNode ?? (piece ? nodeOf(om, piece.part) ?? nodeOf(om, `obj:${piece.part}`) : null);
        const pts = objectPoints(om, o.id, meta.objects);
        if (!pts || !owner) { fail(`${L.camera}: ${o.id}: no such model object`, "unknown", o.id); return { id: o.id, verdict: "unknown" }; }
        const box = new Box3().setFromPoints(pts.pts).expandByScalar(FEATURE_ON_OBJECT_M);
        const ownerName = piece ? (nodeOf(om, piece.part) ? piece.part : `obj:${piece.part}`) : o.id;
        // On another pack: each model point carried with the object from the labels' pack to this one.
        let features = o.features, transfer: string | undefined;
        if (om !== model) {
          const from = objectPoints(model, o.id, meta.objects);
          if (from) {
            const x = rigidTransfer(from.pts, pts.pts);
            features = o.features.map((f) => ({ ...f, model_xyz: toBlender(x.map(fromBlender(f.model_xyz))) }));
            transfer = x.exact ? `moved rigidly (residual ${(x.residualM * 100).toFixed(1)} cm)` : "geometry changed: carried by its box's shift (approximate)";
          }
        }
        // On the object's own surface on this pack (within 2 cm), inside its box: a stale point (another release's) is refused.
        const onObject = (p: Vector3) => box.containsPoint(p) && surfaceDistance(om, owner, p, 0.1) <= FEATURE_ON_OBJECT_M;
        const jf = judgeFeatures(c, W, H, features, onObject, (his) => castBlender(om, c, his, W, H, ownerName));
        if (jf.offM === null) { fail(`${L.camera}: ${o.id}: ${jf.problems.join("; ")}`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured", features: o.features.length, transfer }; }
        for (const p of jf.problems) fail(`${L.camera}: ${o.id}: ${p}`, "control", o.id);
        const offM = jf.offM, over = !blocked && offM > tol;
        const way = `${compass(jf.off)}${Math.abs(jf.off.y) > 0.5 * Math.hypot(jf.off.x, jf.off.z) ? (jf.off.y > 0 ? " and up" : " and down") : ""}`;
        const range = `${(Math.min(...jf.eachM) * 100).toFixed(0)}-${(offM * 100).toFixed(0)} cm`;
        if (over) fail(`${L.camera}: ${o.id}: ${(offM * 100).toFixed(0)} cm off at its worst feature (features ${range}; tolerance ${(tol * 100).toFixed(0)} cm): move that part ${(offM * 100).toFixed(0)} cm toward ${way}`, "offset", o.id, +(offM * 100).toFixed(1));
        return { id: o.id, on: "(features)", offsetCm: +(offM * 100).toFixed(1), toward: offM > 0.005 ? way : "", yawDeg: null, verdict: blocked ? blockedVerdict : over ? "FAIL" : "ok", features: o.features.length, featureCm: jf.eachM.map((m) => +(m * 100).toFixed(1)), transfer };
      }
      const cc = castContacts(om, c, o.contacts, W, H, o.on), { hits } = cc, dropped = o.contacts.length - hits.length;
      const selfCast = selfCastProblem(o.id, o.on);
      if (selfCast) { fail(`${L.camera}: ${o.id}: ${selfCast}`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured" }; }
      const onSelf = selfNode ? hits.filter((h) => !!h.object && underSelf(h.object)) : [];
      const contactsOnSelf = onSelf.length;
      const onNode = o.on === "floor" ? null : nodeOf(om, o.on);
      const proudM = onNode && selfNode ? onSelf.map((h) => proudOf(om, onNode, selfNode, h.p)) : [];
      const proud = proudProblem(o.on, proudM);
      if (proud) { fail(`${L.camera}: ${o.id}: ${proud}`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured", contactsOnSelf, proudCm: proudM.map((d) => (Number.isFinite(d) ? +(d * 100).toFixed(1) : null)) }; }
      // STRAY: a contact landing beyond any plausible misplacement (through a doorway onto a wall 18 m behind) is refused,
      // so it can't pass for a model error; a merely large offset is measured (strayContact).
      const whole = objectPoints(om, o.id, meta.objects);
      if (whole?.pts.length) {
        const box = new Box3().setFromPoints(whole.pts as Vector3[]);
        const strays = hits.map((h, k) => ({ h, k, why: h.origin ? strayContact(box, h.p, h.origin) : null })).filter((x) => x.why);
        if (strays.length) {
          fail(`${L.camera}: ${o.id}: STRAY contact${strays.length > 1 ? "s" : ""} (${strays.map((x) => `pixel ${x.h.px ? `(${x.h.px.join(", ")})` : `#${x.k + 1}`} ${x.why}`).join("; ")}): re-pick on the object's own foot`, "unmeasured", o.id);
          return { id: o.id, verdict: "unmeasured", stray: strays.map((x) => ({ his: x.h.px ?? null, why: x.why })) };
        }
      }
      if (hits.length < 3) { fail(`${L.camera}: ${o.id}: ${contactProblem(o.on, o.contacts.length, { ...cc, kept: hits.length })}`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured" }; }
      // An object recorded piece by piece (release 10, the review): the pieces this view's census shows (over 0.1%), each
      // judged on its own hull with the contacts nearest it; the label fails if any visible piece does, naming it.
      const bare = o.id.replace(/^obj:/, "");
      const pieces = om !== model ? [] : meta.objects.filter((s) => s.name === bare && typeof s.piece === "number" && s.world);
      if (pieces.length > 1) {
        const { verdicts, judged } = judgePieces(bare, pieces, census, hits, tol, blocked && blockedVerdict);
        for (const x of verdicts) if (x.verdict === "FAIL") fail(`${L.camera}: ${o.id}: piece ${x.piece} of ${x.of}: ${x.offsetCm!.toFixed(0)} cm off (tolerance ${(tol * 100).toFixed(0)} cm): move it ${x.offsetCm!.toFixed(0)} cm toward ${x.toward}`, "offset", `${o.id} piece ${x.piece}`, x.offsetCm!);
        if (!verdicts.some((x) => x.contacts >= 3)) { fail(`${L.camera}: ${o.id}: no visible piece has 3 contacts (${verdicts.map((x) => `piece ${x.piece}: ${x.contacts}`).join(", ")})`, "unmeasured", o.id); return { id: o.id, verdict: "unmeasured", pieces: verdicts }; }
        const worst = verdicts.filter((x) => x.offsetCm !== undefined).sort((a, b) => b.offsetCm! - a.offsetCm!)[0];
        return { id: o.id, on: o.on, contactsDropped: dropped, contactsOnSelf, offsetCm: worst?.offsetCm, toward: worst?.toward ?? "", yawDeg: null, verdict: blocked ? blockedVerdict : verdicts.some((x) => x.verdict === "FAIL") ? "FAIL" : "ok", pieces: verdicts, skipped: pieces.length - judged.length };
      }
      const model3 = objectPoints(om, o.id, meta.objects);
      if (!model3) { fail(`${L.camera}: ${o.id}: no such model object`, "unknown", o.id); return { id: o.id, verdict: "unknown" }; }
      if (model3.boxOnly) fail(`${L.camera}: ${o.id}: measured on its box (the outline pass predates piece hulls): re-run the outline pass`, "box-only", o.id);
      // The surface's plane at the contacts, the object's footprint in it, and how far the model is from the footage's (fitOn).
      const { off, offM, u, v, eachM, residualM } = fitOn(model3.pts, hits);
      const disagree = blocked ? null : inconsistentContacts(residualM, tol);
      if (disagree) inconsistent.push({ camera: L.camera, object: o.id, text: disagree });
      let yawDeg: number | null = null;
      if (o.front && model3.frame) {
        const a = cast(om, c, o.front[0], W, H, o.on), b = cast(om, c, o.front[1], W, H, o.on);
        if (a && b) {
          const his = b.p.clone().sub(a.p), mine = new Vector3(1, 0, 0).transformDirection(model3.frame.matrixWorld);
          const ang = (x: Vector3) => Math.atan2(x.dot(v), x.dot(u));
          let d = Math.abs(((ang(his) - ang(mine)) * 180) / Math.PI) % 180;
          yawDeg = Math.min(d, 180 - d);
        }
      }
      const over = !blocked && offM > tol, yawOver = !blocked && yawDeg !== null && yawDeg > MAX_YAW_DEG;
      if (over) fail(`${L.camera}: ${o.id}: ${(offM * 100).toFixed(0)} cm off (tolerance ${(tol * 100).toFixed(0)} cm): move it ${(offM * 100).toFixed(0)} cm toward ${compass(off)}`, "offset", o.id, +(offM * 100).toFixed(1));
      if (yawOver) fail(`${L.camera}: ${o.id}: turned ${yawDeg!.toFixed(0)}° from the footage's`, "turned", o.id, +yawDeg!.toFixed(1));
      return { id: o.id, on: o.on, contactsDropped: dropped, contactsOnSelf, offsetCm: +(offM * 100).toFixed(1), toward: offM > 0.005 ? compass(off) : "", yawDeg: yawDeg === null ? null : +yawDeg.toFixed(1), verdict: blocked ? blockedVerdict : over || yawOver ? "FAIL" : "ok", contactsCm: eachM.map((d) => +(d * 100).toFixed(1)), residualCm: residualM.map((d) => +(d * 100).toFixed(1)), ...(disagree ? { inconsistent: disagree } : {}) };
    });
    // On another pack, each object's OWN move between the two, beside its score (the review, 2 Dec: a change in its score
    // with no move is its contacts landing on a different surface, not the object regressing).
    if (om !== model) for (const r of objects as Record<string, unknown>[]) {
      const id = String(r.id);
      if (/^(missing|extra):/.test(id) || pieceOf(id, meta.objects)) continue;
      const a = objectPoints(model, id, meta.objects), b = objectPoints(om, id, meta.objects);
      if (!a || !b) { r.moved = { note: "not in both packs" }; continue; }
      const x = rigidTransfer(a.pts, b.pts);
      r.moved = x.exact ? { cm: +(x.shiftM * 100).toFixed(1), turnDeg: +x.turnDeg.toFixed(1), rigid: true } : { cm: +(x.shiftM * 100).toFixed(1), rigid: false, note: "geometry changed: its box's shift" };
    }
    // An object whose label the gate refused or couldn't measure was not judged: its listed entries are unverified, never resolved.
    for (const r of objects as { id: string; verdict: string }[]) if (["unmeasured", "unknown", "state label refused"].includes(r.verdict)) unverified.push({ camera: L.camera, object: r.id, why: "label refused" });
    // Coverage: anything of the model's that this view shows and nobody labelled or excused.
    const excused = new Set((L.unseen ?? []).map((x) => x.id.replace(/^obj:/, "")));
    // An excuse the model contradicts: listed unseen, but the model shows it prominently here.
    const shareOf = (name: string) => census.filter((k) => k.name === name).reduce((a, k) => a + k.share, 0);
    for (const x of unseenToReview(L.unseen ?? [], shareOf))
      fail(`${L.camera}: ${x.id}: listed unseen, but the model shows it on ${(x.share * 100).toFixed(1)}% of this frame: review it: label it, mark it "extra:${x.id}" (the model shows what the frame doesn't: a model error), or say in "modelShows" why the model is right`, "unseen-review", x.id, +(x.share * 100).toFixed(2));
    for (const k of census) if (k.share > 0) seenAnywhere.add(k.name);
    // This camera's own labels (an "extra:" label names its object too; never another camera's: coverage is per view).
    const labelledHere = labelledNames(L.objects);
    const unlabelled = census.filter((k) => k.share > COVER_SHARE && !labelledHere.has(k.name) && !excused.has(k.name)).map((k) => k.name);
    for (const x of unlabelled) fail(`${L.camera}: ${x}: in view (over ${COVER_SHARE * 100}% of the frame) but not labelled or listed unseen`, "not-labelled", x);
    cameras.push({ camera: L.camera, controls, controlsMedianCm: median === null ? null : +(median * 100).toFixed(1), toleranceCm: +(tol * 100).toFixed(1), flagged, flaggedFor: [...(offFlag ? ["re-solve"] : []), ...(spreadFlag ? ["spread"] : [])],
      spread: spread && { spreadPx: spread.spreadPx, beyond: spread.beyond, of: spread.of, worstSpreads: Number.isFinite(spread.worst) ? +spread.worst.toFixed(2) : null }, objects, unseen: L.unseen ?? [], unlabelled });
  }
  // The outline pass's guard: every obj:* node is one of its objects (or reasoned out in not-placed.json).
  {
    const objNodes: string[] = [];
    model.root.traverse((o) => { const n = nodeName(o); if (n.startsWith("obj:")) objNodes.push(n.slice(4)); });
    const notPlacedFile = join(labelsDir, "not-placed.json");
    const notPlaced = existsSync(notPlacedFile) ? (JSON.parse(readFileSync(notPlacedFile, "utf8")) as Record<string, unknown>) : {};
    const passes = existsSync(sheetsDir) ? readdirSync(sheetsDir).filter((d) => existsSync(join(sheetsDir, d, "objects.json"))).sort() : [];
    const current = passes.map((d) => JSON.parse(readFileSync(join(sheetsDir, d, "objects.json"), "utf8")) as { glbSha256?: string; objects: SheetObject[] }).find((m) => m.glbSha256 === glbSha);
    if (current) for (const g of outlineGaps(objNodes, new Set(current.objects.map((o) => o.name)), notPlaced)) fail(`outline: ${g}`, "outline-gap", g.split(":")[1] ?? g);
  }
  // The solved set: every camera the outline pass covers. Each is labelled, or excluded with a reason (a re-solve
  // exclusion counts as excluded even where its labels are kept).
  const done = new Set(files.map((f) => (JSON.parse(readFileSync(join(labelsDir, f), "utf8")) as Label).camera).filter((c): c is string => typeof c === "string" && !!c && !isResolveExclusion(excluded[c])));
  const solved = existsSync(sheetsDir) ? readdirSync(sheetsDir).filter((d) => existsSync(join(sheetsDir, d, "objects.json"))).sort() : [];
  const { notLabelled, failures: uncovered } = coverage(solved, done, excluded, (cam) => readCensus(join(sheetsDir, cam)), glbSha);
  for (const t of uncovered) fail(t, "coverage");
  for (const cam of solved) if (!done.has(cam)) for (const f of JSON.parse(readFileSync(join(sheetsDir, cam, "objects.json"), "utf8")).objects as SheetObject[]) allObjects.add(f.name);
  const estimated = [...allObjects].filter((o) => !labelled.has(o)).sort();
  const scoredOn = scorePack ? { pack: scorePack, sha256: createHash("sha256").update(readFileSync(scorePack)).digest("hex") } : undefined;
  return { glb, scoredOn, labels: done.size, solved: solved.length, excluded, notLabelled, cameras, failures, found, unverified, estimated, inconsistent };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2), opt = (k: string, d: string) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
  const glb = args.find((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
  if (!glb) { console.error("usage: node tools/placement/check.ts <shipped.glb> [--labels spec/placement] [--sheets review/placement] [--out dir] [--pack <another.glb>] [--baseline spec/placement/known-r9-gd.json,spec/placement/known-r9-se.json]"); process.exit(2); }
  // One or more baselines (--baseline a.json,b.json or --baseline repeated: each audit writes its own); a relative path
  // is the repo's (spec/placement/known-r9-gd.json), whether run from app/ by npm or not. Together they are one list:
  // a key in two files is refused like a key twice in one.
  const baselineFiles = args.flatMap((a, i) => (args[i - 1] === "--baseline" ? a.split(",") : [])).filter(Boolean).map((f) => resolve(app, "..", f));
  // --pack <glb>: score these cameras and labels on another pack (a previous release's): no baseline there (a baseline
  // names the pack it was measured on), and its report goes where --out says.
  const scorePack = args.includes("--pack") ? resolve(opt("pack", "")) : undefined;
  if (scorePack && args.includes("--baseline")) { console.error("placement: --pack scores another pack; a baseline names its own: not both"); process.exit(2); }
  if (scorePack && !existsSync(scorePack)) { console.error(`placement: --pack ${scorePack}: no such file`); process.exit(2); }
  const baselineFile = baselineFiles.length ? baselineFiles.join(", ") : null;
  let known: KnownFailure[] | null = null;
  if (args.includes("--baseline")) {
    try {
      if (!baselineFiles.length) throw new Error("--baseline names no file");
      const glbSha = createHash("sha256").update(readFileSync(resolve(glb))).digest("hex");
      known = readBaseline({ known: baselineFiles.flatMap((f) => {
        const j = JSON.parse(readFileSync(f, "utf8")) as { known?: unknown; pack?: unknown };
        if (!Array.isArray(j?.known)) throw new Error(`${f}: a baseline is { "known": [ … ] }`);
        const stale = baselinePackProblem(j.pack, glbSha);
        if (stale) throw new Error(`${f} ${stale}`);
        return j.known;
      }) });
    } catch (e) { console.error(`placement: the baseline ${baselineFile ?? ""} is not usable: ${(e as Error).message}`); process.exit(2); }
  }
  const r = await placementCheck(resolve(glb), resolve(opt("labels", join(app, "../spec/placement"))), resolve(opt("sheets", join(app, "../review/placement"))), scorePack);
  const out = resolve(opt("out", join(app, "../review/placement")));
  mkdirSync(out, { recursive: true });
  const rt = known ? ratchet(r.found, known, r.unverified) : null;
  writeFileSync(join(out, "report.json"), JSON.stringify({ ...r, ...(rt ? { baseline: { file: baselineFile, ...rt } } : {}) }, null, 1) + "\n");
  const md = [`# Placement gate`, "", ...(r.scoredOn ? [`Objects SCORED ON ${r.scoredOn.pack} (${r.scoredOn.sha256.slice(0, 8)}); cameras, controls and labels from ${r.glb}.`, ""] : []), `${r.labels} of ${r.solved} solved cameras labelled, ${Object.keys(r.excluded).length} excluded; ${r.failures.length} failures.`, "",
    ...(r.notLabelled.length ? [`Not labelled: ${r.notLabelled.join(", ")}`, ""] : []),
    ...(Object.keys(r.excluded).length ? [`Excluded: ${Object.entries(r.excluded).map(([k, v]) => `${k} (${v})`).join("; ")}`, ""] : [])];
  for (const c of r.cameras as { camera: string; controlsMedianCm: number | null; toleranceCm: number; flagged: boolean; flaggedFor?: string[]; spread?: { spreadPx: number; beyond: number; of: number } | null; controls?: { on: string; hiddenBy?: { part: string; inFrontM: number } | null; note?: string }[]; objects: { id: string; offsetCm?: number; toward?: string; yawDeg?: number | null; verdict: string; moved?: { cm?: number; turnDeg?: number; rigid?: boolean; note?: string } }[]; unseen: { id: string; reason: string }[]; unlabelled: string[] }[]) {
    md.push(`## ${c.camera}`, "", `Controls median ${c.controlsMedianCm ?? "?"} cm; tolerance ${c.toleranceCm} cm${c.spread ? `; ${c.spread.beyond} of ${c.spread.of} contacts beyond the controls' reach` : ""}${c.flagged ? ` (FLAGGED: ${(c.flaggedFor ?? ["re-solve"]).join(", ")})` : ""}.`, "", "| object | offset | toward | yaw | verdict |", "|---|---|---|---|---|",
      ...c.objects.map((o) => `| ${o.id} | ${o.offsetCm ?? ""} cm | ${o.toward ?? ""} | ${o.yawDeg ?? ""}° | ${o.verdict}${o.moved ? ` (it moved ${o.moved.cm ?? "?"} cm${o.moved.turnDeg ? `, turned ${o.moved.turnDeg}°` : ""}${o.moved.rigid === false ? ", its geometry changed" : ""}${o.moved.note === "not in both packs" ? ": not in both packs" : ""} between the packs)` : ""} |`), "",
      ...((c.controls ?? []).some((k) => k.hiddenBy) ? [`Controls whose model point the model hides (check with control-pairs.py): ${(c.controls ?? []).filter((k) => k.hiddenBy).map((k) => `${k.on} behind ${k.hiddenBy!.part} (${k.hiddenBy!.inFrontM} m in front${k.note ? `; noted: ${k.note}` : "; no note"})`).join("; ")}`, ""] : []),
      ...(c.unseen.length ? [`Unseen: ${c.unseen.map((x) => `${x.id} (${x.reason})`).join("; ")}`, ""] : []),
      ...(c.unlabelled.length ? [`Unlabelled: ${c.unlabelled.join(", ")}`, ""] : []));
  }
  md.push(`## Estimated (no camera covers them)`, "", r.estimated.join(", ") || "none", "", `## Failures`, "", ...(r.failures.length ? r.failures.map((f) => `- ${f}`) : ["None."]));
  if (rt) md.push("", `## Against the baseline (${baselineFile})`, "", `${rt.known} of ${r.failures.length} failures listed; ${rt.fresh.length} new, ${rt.worse.length} worse (both fail); ${rt.improved.length} improved, ${rt.resolved.length} no longer failing (tighten or remove those entries); ${rt.unverified.length} unverified (listed, not judged this time: NOT resolved).`, "",
    ...rt.fresh.map((f) => `- NEW: ${f.text}`), ...rt.worse.map((w) => `- WORSE (listed ${w.listed}): ${w.failure.text}`),
    ...rt.improved.map((w) => `- improved (listed ${w.listed}): ${w.failure.text}`), ...rt.resolved.map((k) => `- resolved: ${k.camera}: ${k.object} (${k.kind}, listed ${k.value ?? ""})`),
    ...rt.unverified.map((k) => `- unverified (${k.why}): ${k.camera}: ${k.object} (${k.kind}, listed ${k.value ?? ""})`));
  if (r.unverified.length) md.push("", `## Unverified (${r.unverified.length}: measured, not judged)`, "", ...r.unverified.map((u) => `- ${u.camera}: ${u.object} (${u.why})`));
  if (r.inconsistent?.length) md.push("", `## Inconsistent contacts (${r.inconsistent.length}: flagged, still measured: check the picks)`, "", ...r.inconsistent.map((x) => `- ${x.camera}: ${x.object}: ${x.text}`));
  writeFileSync(join(out, "report.md"), md.join("\n") + "\n");
  console.log(`placement: ${r.labels} of ${r.solved} solved cameras labelled, ${Object.keys(r.excluded).length} excluded, ${r.failures.length} failures${r.failures.length ? `: ${r.failures.slice(0, 3).join("; ")}${r.failures.length > 3 ? "; …" : ""}` : ""}`);
  if (rt) {
    console.log(`placement against ${baselineFile}: ${rt.known} of ${r.failures.length} failures listed; ${rt.fresh.length} new, ${rt.worse.length} worse, ${rt.improved.length} improved, ${rt.resolved.length} resolved, ${rt.unverified.length} unverified (${[...new Set(rt.unverified.map((k) => k.why))].map((w) => `${w} ${rt.unverified.filter((k) => k.why === w).length}`).join(", ") || "none"})`);
    for (const f of rt.fresh.slice(0, 10)) console.log(`  NEW: ${f.text}`);
    for (const w of rt.worse.slice(0, 10)) console.log(`  WORSE (listed ${w.listed}): ${w.failure.text}`);
    process.exit(rt.ok ? 0 : 1);
  }
  process.exit(r.failures.length ? 1 : 0);
}
