// The stage's safety gate (release 7; docs/contract.md "The stage gate"). The 2052-t25 frame shows a green steel-framed
// mesh gate closed across the stage deck at a corner; on the real mill the miller ties it open against the weeg before
// winding the cap past it. The model carries it as part:stage-gate, its origin at the hinge (on the weeg), local +Y up,
// at rest CLOSED, and extras.gate.open_deg: the turn about its local +Y that lays it flush on the weeg (swings.ts).
//
// Which cap yaws need it open (the sails' swept disc at any sail angle, or the tail and winding wheel, within reach of the
// closed gate) is derived from the model by the asset step (tools/gate-zones.ts → models/<model>.gate.json), never
// copied numbers. Here: the rule (open inside a reach zone widened by a lead, closed only a hysteresis band further out),
// and the controller that runs it: before every swing the stage paths' fence first takes the quarter-disc the gate will
// sweep, growing over CLEAR_S so a camera inside is eased out, then the gate swings through the cleared sector.

import { MathUtils, Quaternion, Vector3 } from "three";
import type { Object3D } from "three";

/** The first gate's id (part:stage-gate); every part carrying extras.gate is a gate (gateIds), each with its own zones. */
export const GATE_PART = "stage-gate";

/** A part's open swing (extras.gate.open_deg), or NaN when it isn't a gate. */
export const gateOpenDegOf = (node: Object3D | undefined): number => Number((node?.userData?.gate as { open_deg?: unknown } | undefined)?.open_deg);
/** Every hinged gate in the model (release 7 drop 2: the flat-2/3 and the SE gates): the parts carrying
 * extras.gate.open_deg, by id, sorted. */
export function gateIds(parts: ReadonlyMap<string, Object3D>): string[] {
  return [...parts].filter(([, n]) => Number.isFinite(gateOpenDegOf(n))).map(([id]) => id).sort();
}
/** Seconds the fence takes to clear the sector the gate will sweep, then the swing's own. */
export const CLEAR_S = 2;
export const SWING_S = 1.5;
/** The fastest the cap winds (the simulation's winding stays under 0.02 rad/s ≈ 1.2°/s; budgeted at 2°/s). */
export const MAX_WIND_DEG_S = 2;
/** Open this far before a reach zone (clearing, swinging and a second to spare at the fastest wind)… */
export const LEAD_DEG = (CLEAR_S + SWING_S + 1) * MAX_WIND_DEG_S;
/** …and close only this much further out than that (no chattering at the edge). */
export const HYST_DEG = 3;

/** models/<model>.gate.json: the cap yaws (degrees, the rig's, from rest) where the closed gate is within reach. */
export interface GateZones {
  /** The model it was derived from (its sha-256, first 16). */
  model: string;
  marginM: number;
  stepDeg: number;
  /** [from, to] degrees, from < to, each within 0..360 or wrapping (to > 360). */
  zones: [number, number][];
  /** Every cap yaw clear of the OPEN gate too (the flush gate never meets the sails or the tail). */
  openClear: boolean;
}

/** models/<model>.gate.json: each gate's zones by its part id. */
export interface GateZonesFile { model: string; gates: Record<string, GateZones> }
/** Each gate's zones from the file; drop 1's single-gate file (one GateZones) reads as part:stage-gate's. */
export function readGateZones(json: unknown): Record<string, GateZones> {
  const j = json as Partial<GateZonesFile> & Partial<GateZones>;
  if (j.gates) return j.gates;
  return j.zones ? { [GATE_PART]: j as GateZones } : {};
}

const wrap360 = (d: number) => ((d % 360) + 360) % 360;
/** Is a cap yaw within a zone widened by `widen` degrees each side? */
export function inZones(z: GateZones, capYawDeg: number, widen: number): boolean {
  const y = wrap360(capYawDeg);
  return z.zones.some(([a, b]) => {
    const lo = a - widen, hi = b + widen;
    for (const k of [-360, 0, 360]) if (y + k >= lo && y + k <= hi) return true;
    return false;
  });
}

/** The rule: the state the gate wants at a cap yaw, given whether it is open now (the hysteresis). */
export function wantsOpen(z: GateZones, capYawDeg: number, openNow: boolean): boolean {
  return openNow ? inZones(z, capYawDeg, LEAD_DEG + HYST_DEG) : inZones(z, capYawDeg, LEAD_DEG);
}

/** The gate's plan view: its hinge, its length, and its direction closed and open (horizontal unit vectors). */
export interface GatePlan {
  hinge: Vector3;
  length: number;
  /** Half its thickness. */
  half: number;
  closed: Vector3;
  open: Vector3;
  openDeg: number;
}

/** The plan from the part at rest (closed), from its meshes' world points; null without a gate or its open angle. */
export function gatePlan(node: Object3D | undefined, points: readonly Vector3[] | null): GatePlan | null {
  const openDeg = gateOpenDegOf(node);
  if (!node || !points?.length || !Number.isFinite(openDeg)) return null;
  node.updateWorldMatrix(true, false);
  const hinge = new Vector3().setFromMatrixPosition(node.matrixWorld);
  // Its long axis: the principal axis of its footprint, pointing away from the hinge; its length the farthest along it,
  // its thickness the spread across it (not the farthest corner's direction, which skews it by the thickness).
  let cx = 0, cz = 0;
  for (const p of points) { cx += p.x; cz += p.z; }
  cx /= points.length; cz /= points.length;
  let xx = 0, xz = 0, zz = 0;
  for (const p of points) { const dx = p.x - cx, dz = p.z - cz; xx += dx * dx; xz += dx * dz; zz += dz * dz; }
  const axis = 0.5 * Math.atan2(2 * xz, xx - zz);
  const closed = new Vector3(Math.cos(axis), 0, Math.sin(axis));
  if ((cx - hinge.x) * closed.x + (cz - hinge.z) * closed.z < 0) closed.negate();
  let best = 0, half = 0;
  for (const p of points) {
    best = Math.max(best, (p.x - hinge.x) * closed.x + (p.z - hinge.z) * closed.z);
    half = Math.max(half, Math.abs(-(p.x - hinge.x) * closed.z + (p.z - hinge.z) * closed.x));
  }
  // Open: the closed direction turned by open_deg about the hinge's own +Y (its world up, the stage being level).
  const up = new Vector3(0, 1, 0).applyQuaternion(node.getWorldQuaternion(new Quaternion())).normalize();
  const open = closed.clone().applyAxisAngle(up, (openDeg * Math.PI) / 180).setY(0).normalize();
  return { hinge, length: best, half, closed, open, openDeg };
}

/** Horizontal distance from a point to the gate lying along `dir` (a thin rectangle from the hinge); negative inside. */
function leafDistance(plan: GatePlan, dir: Vector3, p: Vector3): number {
  const x = p.x - plan.hinge.x, z = p.z - plan.hinge.z;
  const a = x * dir.x + z * dir.z, b = Math.abs(-x * dir.z + z * dir.x);
  const dA = Math.max(-a, 0, a - plan.length), dB = Math.max(b - plan.half, 0);
  if (dA === 0 && dB === 0) return -Math.min(a, plan.length - a, plan.half - b);
  return Math.hypot(dA, dB);
}

/** A plan direction turned by `a` radians in the plan's own sense (the one `signedAngle` measures). */
function turn2(u: Vector3, a: number): Vector3 {
  const c = Math.cos(a), s = Math.sin(a);
  return new Vector3(u.x * c - u.z * s, 0, u.x * s + u.z * c);
}
/** The signed angle from plan direction u to v (radians, -π..π). */
function signedAngle(u: { x: number; z: number }, v: { x: number; z: number }): number {
  return Math.atan2(u.x * v.z - u.z * v.x, u.x * v.x + u.z * v.z);
}

/** Horizontal distance from a point to the sector the gate sweeps turning from `from` towards `to`, for the fraction `f`
 * of that turn (0: just the leaf at `from`); negative inside. */
function sweptDistance(plan: GatePlan, from: Vector3, to: Vector3, f: number, p: Vector3): number {
  const turn = signedAngle(from, to) * MathUtils.clamp(f, 0, 1);
  const end = turn2(from, turn);
  const x = p.x - plan.hinge.x, z = p.z - plan.hinge.z, r = Math.hypot(x, z), R = plan.length + plan.half;
  const ang = signedAngle(from, { x, z });
  const within = turn >= 0 ? ang >= 0 && ang <= turn : ang <= 0 && ang >= turn;
  if (within) return r <= R ? -Math.max(1e-3, R - r) : r - R; // inside the sector; or beyond it, past the arc
  return Math.min(leafDistance(plan, from, p), leafDistance(plan, end, p)); // nearest a leaf it is bounded by
}

type Phase = "steady" | "clearing" | "swinging";

/**
 * Runs the rule on the hinge every frame and gives the stage paths their fence. `swing(f)` sets the gate's swing (0 closed,
 * 1 open). A cap that jumps (a check or a still posing it) settles the gate at once.
 */
export class GateController {
  open = false;
  /** The gate's swing now, 0..1. */
  swing = 0;
  phase: Phase = "steady";
  private t = 0;
  private lastYaw: number | null = null;
  /** Bumped whenever the fence's shape changes (the tour recomputes its stretches). */
  version = 0;

  readonly plan: GatePlan;
  readonly zones: GateZones;
  private readonly setSwing: (f: number) => void;

  constructor(plan: GatePlan, zones: GateZones, setSwing: (f: number) => void) {
    this.plan = plan;
    this.zones = zones;
    this.setSwing = setSwing;
    setSwing(0);
  }

  /** At once to the rule's state for a cap yaw (a jump: a still, a check). */
  settle(capYawDeg: number): void {
    this.open = wantsOpen(this.zones, capYawDeg, this.open);
    this.swing = this.open ? 1 : 0;
    this.phase = "steady";
    this.t = 0;
    this.lastYaw = capYawDeg;
    this.setSwing(this.swing);
    this.version++;
  }

  update(capYawDeg: number, dt: number): void {
    if (this.lastYaw === null || Math.abs(((capYawDeg - this.lastYaw + 540) % 360) - 180) > 5) { this.settle(capYawDeg); return; }
    this.lastYaw = capYawDeg;
    if (this.phase === "steady") {
      const want = wantsOpen(this.zones, capYawDeg, this.open);
      if (want !== this.open) { this.open = want; this.phase = "clearing"; this.t = 0; this.version++; }
      return;
    }
    this.t += dt;
    if (this.phase === "clearing") {
      this.version++;
      if (this.t >= CLEAR_S) { this.phase = "swinging"; this.t = 0; }
      return;
    }
    // Swinging: smootherstep through the cleared sector.
    const u = MathUtils.clamp(this.t / SWING_S, 0, 1), e = u * u * u * (u * (u * 6 - 15) + 10);
    this.swing = this.open ? e : 1 - e;
    this.setSwing(this.swing);
    this.version++;
    if (u >= 1) { this.phase = "steady"; this.t = 0; }
  }

  /** The fence once the change under way completes: while clearing or swinging, the whole sector the gate sweeps (the
   * tour hops a camera out of it at once rather than be dragged by the growing clearance); steady, the leaf. */
  settled = (p: Vector3): number => {
    if (this.phase === "steady") return this.distance(p);
    const { plan } = this, from = this.open ? plan.closed : plan.open, to = this.open ? plan.open : plan.closed;
    return sweptDistance(plan, from, to, 1, p);
  };

  /** The fence's horizontal distance now: the closed leaf; nothing to keep from the open leaf beyond itself; while
   * clearing, the sector it will sweep, growing; while swinging, the whole sector. */
  distance = (p: Vector3): number => {
    const { plan } = this;
    if (this.phase === "steady") return leafDistance(plan, this.open ? plan.open : plan.closed, p);
    const from = this.open ? plan.closed : plan.open, to = this.open ? plan.open : plan.closed;
    if (this.phase === "clearing") {
      const u = MathUtils.clamp(this.t / CLEAR_S, 0, 1);
      return sweptDistance(plan, from, to, u * u * (3 - 2 * u), p);
    }
    return sweptDistance(plan, from, to, 1, p);
  };
}
