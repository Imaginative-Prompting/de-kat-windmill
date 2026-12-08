// Binds the drive's angles to the mill's nodes. Every rotating node turns about its OWN local +Y, positive, by the
// spec/drive.json ratios (docs/contract.md "Positive angles"); the rig never flips a sign. It does check the model's
// geometry against the ratios and the rolling (velocities at the mesh points, the runners' contact) and reports any
// disagreement, so a wrong axis in an export shows up as a line in the report, not as teeth grinding through each other.

import { Matrix4, Object3D, Quaternion, Vector3 } from "three";
import { Drive, yawToHeading } from "../drive/drive.ts";
import type { ChiselSpec, DriveSpec, RunnerSpec } from "../drive/drive.ts";
import type { Mill } from "./mill.ts";

const Y = new Vector3(0, 1, 0);
const UP = Y;

interface Spinner { node: Object3D; rest: Quaternion; shaft: string }
interface RunnerBind { node: Object3D; rest: Quaternion; spec: RunnerSpec }
interface ChiselBind { node: Object3D; rest: Vector3; upLocal: Vector3; spec: ChiselSpec }

export interface MeshCheck { mesh: string; cos: number; speedRatio: number | null; ok: boolean }

export class Rig {
  readonly drive: Drive;
  readonly mill: Mill;
  readonly report: string[] = [];
  readonly checks: MeshCheck[] = [];
  private spinners: Spinner[] = [];
  private runners: RunnerBind[] = [];
  private chisels: ChiselBind[] = [];
  private cap: { node: Object3D; rest: Quaternion } | null = null;
  /** The cap's world matrix at rest, inverted (for tracks in the cap's frame). */
  readonly capRestInv = new Matrix4();
  private capNow = new Matrix4();
  private q = new Quaternion();

  constructor(mill: Mill, spec: DriveSpec) {
    this.mill = mill;
    const P = mill.parts;
    mill.root.updateMatrixWorld(true);

    // Tail and winding wheel turn with the cap; if the export didn't parent them to it, the app does.
    const cap = P.get("cap");
    for (const id of ["tail", "winding-wheel"]) {
      const n = P.get(id);
      if (cap && n && !isUnder(n, cap)) {
        cap.attach(n);
        this.report.push(`part:${id} wasn't under part:cap; re-parented so it turns with the cap`);
      }
    }
    for (const id of ["winding-wheel", "mesh-brake-wallower", "cap-centre"]) {
      const a = mill.anchors.get(id);
      if (cap && a && !isUnder(a, cap)) {
        cap.attach(a);
        this.report.push(`anchor:${id} wasn't under part:cap; re-parented`);
      }
    }
    if (cap && P.get("wallower") && isUnder(P.get("wallower")!, cap)) this.report.push("part:wallower is under part:cap; the contract puts it on part:upright-shaft");
    if (P.get("brake-wheel") && P.get("windshaft") && !isUnder(P.get("brake-wheel")!, P.get("windshaft")!)) this.report.push("part:brake-wheel isn't under part:windshaft");
    mill.root.updateMatrixWorld(true);

    // Runners and chisels from their extras.
    const runnerSpecs: RunnerSpec[] = [];
    for (const [id, node] of P) {
      const m = /^runner-([ns])-(\d+)$/.exec(id);
      if (!m) continue;
      const spindle = `spindle-${m[1]}`;
      const ex = node.userData ?? {};
      let tr = num(ex.track_radius_m), rr = num(ex.runner_radius_m);
      if (tr === null || rr === null) {
        const sp = P.get(spindle);
        const c = node.getWorldPosition(new Vector3());
        if (tr === null && sp) {
          const o = sp.getWorldPosition(new Vector3());
          tr = Math.hypot(c.x - o.x, c.z - o.z);
        }
        if (rr === null) rr = Math.max(0.1, c.y - (mill.anchors.get(`runners-${m[1]}`)?.getWorldPosition(new Vector3()).y ?? 0));
        this.report.push(`part:${id}: no track_radius_m/runner_radius_m extras; measured from the geometry (${tr?.toFixed(3)} m, ${rr.toFixed(3)} m)`);
      }
      const spec: RunnerSpec = { id, spindle, trackRadiusM: tr ?? 0.6, runnerRadiusM: rr };
      runnerSpecs.push(spec);
      this.runners.push({ node, rest: node.quaternion.clone(), spec });
    }
    const chiselIds = [...P.keys()].filter((k) => /^chisel-\d+$/.test(k)).sort((a, b) => +a.slice(7) - +b.slice(7));
    const chiselSpecs: ChiselSpec[] = [];
    chiselIds.forEach((id, i) => {
      const node = P.get(id)!;
      const ex = node.userData ?? {};
      const camsPerRev = num(ex.cams_per_rev) ?? 2;
      const period = (Math.PI * 2) / camsPerRev;
      const phaseDeg = num(ex.cam_phase_deg);
      const spec: ChiselSpec = {
        id,
        camsPerRev,
        liftM: num(ex.lift_m) ?? 0.4,
        phase: phaseDeg !== null ? (phaseDeg * Math.PI) / 180 : (i * period) / chiselIds.length,
        liftShare: num(ex.lift_share) ?? 0.55,
        camRadiusM: num(ex.cam_radius_m) ?? undefined,
      };
      if (num(ex.cams_per_rev) === null || num(ex.lift_m) === null) this.report.push(`part:${id}: no cams_per_rev/lift_m extras; using ${spec.camsPerRev}, ${spec.liftM} m`);
      if (phaseDeg === null) this.report.push(`part:${id}: no cam_phase_deg extra; staggered evenly (${((spec.phase * 180) / Math.PI).toFixed(1)}°)`);
      if (num(ex.lift_share) === null) this.report.push(`part:${id}: no lift_share extra; using ${spec.liftShare}`);
      chiselSpecs.push(spec);
      const parentInv = new Quaternion();
      node.parent?.getWorldQuaternion(parentInv);
      parentInv.invert();
      this.chisels.push({ node, rest: node.position.clone(), upLocal: UP.clone().applyQuaternion(parentInv), spec });
    });

    this.drive = new Drive(spec, { runners: runnerSpecs, chisels: chiselSpecs });

    for (const shaft of Object.keys(spec.shafts)) {
      const node = P.get(shaft);
      if (!node) continue;
      this.spinners.push({ node, rest: node.quaternion.clone(), shaft });
    }

    if (cap) {
      this.cap = { node: cap, rest: cap.quaternion.clone() };
      this.capRestInv.copy(cap.matrixWorld).invert();
      // Rest yaw: the extra if given, else where the sails face.
      const extra = num(cap.userData?.rest_yaw_deg);
      let yaw = 0;
      if (extra !== null) yaw = (extra * Math.PI) / 180;
      else if (P.get("sails")) {
        const d = P.get("sails")!.getWorldPosition(new Vector3()).sub(cap.getWorldPosition(new Vector3()));
        yaw = Math.atan2(-d.z, d.x);
      }
      this.drive.setRestYaw(yaw);
      const capAxis = axisWorld(cap);
      const up = P.get("upright-shaft");
      if (up) this.drive.capToUpright = Math.sign(capAxis.dot(axisWorld(up))) || 1;
      if (Math.abs(capAxis.y) < 0.99) this.report.push(`part:cap's local +Y isn't vertical (${fmt(capAxis)})`);
    }

    this.checkGeometry(spec);
  }

  get heading(): number {
    return yawToHeading(this.drive.capYaw);
  }

  update(dt: number): void {
    this.drive.step(dt);
    this.apply();
  }

  apply(): void {
    const d = this.drive;
    for (const s of this.spinners) s.node.quaternion.copy(s.rest).multiply(this.q.setFromAxisAngle(Y, d.shaftAngle(s.shaft)));
    for (const r of this.runners) r.node.quaternion.copy(r.rest).multiply(this.q.setFromAxisAngle(Y, d.runnerAngle(r.spec)));
    for (const c of this.chisels) c.node.position.copy(c.rest).addScaledVector(c.upLocal, d.chiselHeight(c.spec.id));
    if (this.cap) this.cap.node.quaternion.copy(this.cap.rest).multiply(this.q.setFromAxisAngle(Y, d.capYaw - d.capRestYaw));
  }

  /**
   * Hold a runner at an angle from rest about its axle (local +Y; radians). Real stones slip on the bed, so a runner's
   * roll isn't its bearing's: a proof poses the roll measured in the footage (local/projection/<clip>/motion.json
   * rollDeg, the angle the camera projection was baked at). The next apply() puts the kinematic roll back.
   */
  setRunnerRoll(id: string, rad: number): boolean {
    const r = this.runners.find((x) => x.spec.id === id);
    if (!r) return false;
    r.node.quaternion.copy(r.rest).multiply(this.q.setFromAxisAngle(Y, rad));
    return true;
  }

  /** Rest-world → current-world for things that turn with the cap. */
  /** Every node this rig moves: the shafts and their wheels, the runners, the chisels, the cap (batch.ts keeps what's
   * under each of them together). */
  movers(): Object3D[] {
    return [...this.spinners.map((s) => s.node), ...this.runners.map((r) => r.node), ...this.chisels.map((c) => c.node), ...(this.cap ? [this.cap.node] : [])];
  }

  capFrame(): Matrix4 {
    if (!this.cap) return this.capNow.identity();
    this.cap.node.updateWorldMatrix(true, false);
    return this.capNow.multiplyMatrices(this.cap.node.matrixWorld, this.capRestInv);
  }

  /** Each node's angle from rest about its local +Y, read back from the scene (for the ratio check in the browser). */
  readAngles(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const s of this.spinners) out[s.shaft] = angleAboutY(s.rest, s.node.quaternion);
    for (const r of this.runners) out[r.spec.id] = angleAboutY(r.rest, r.node.quaternion);
    return out;
  }

  // ── Geometry checks (reported, never acted on) ───────────────────────────────────────────────────

  private checkGeometry(_spec: DriveSpec): void {
    const P = this.mill.parts, A = this.mill.anchors;
    const ratio = (s: string) => this.drive.ratios.get(s) ?? NaN;
    const vel = (shaft: string, p: Vector3) => {
      const n = P.get(shaft)!;
      return axisWorld(n).multiplyScalar(ratio(shaft)).cross(p.clone().sub(n.getWorldPosition(new Vector3())));
    };
    const compare = (mesh: string, p: Vector3 | null, a: string, b: string, speed: boolean) => {
      if (!p || !P.get(a) || !P.get(b)) { this.report.push(`mesh ${mesh}: can't check (missing ${!p ? "mesh point" : "a shaft"})`); return; }
      const va = vel(a, p), vb = vel(b, p);
      const cos = va.dot(vb) / Math.max(1e-9, va.length() * vb.length());
      const sr = speed ? va.length() / Math.max(1e-9, vb.length()) : null;
      const ok = cos > 0.95 && (sr === null || Math.abs(sr - 1) < 0.08);
      this.checks.push({ mesh, cos, speedRatio: sr, ok });
      if (!ok) this.report.push(`mesh ${mesh}: the two wheels' pitch velocities disagree (cos ${cos.toFixed(3)}${sr !== null ? `, speed ratio ${sr.toFixed(3)}` : ""}): an axis or a position is off`);
    };
    const anchor = (n: string) => A.get(n)?.getWorldPosition(new Vector3()) ?? null;
    // Brake wheel → wallower at the anchor.
    compare("brake-wheel/wallower", anchor("mesh-brake-wallower"), "windshaft", "upright-shaft", true);
    // Lantern → stone wheels: the anchor gives the mesh's radius from the upright shaft's axis and its height (it sits on
    // either wheel: 1 Dec, it moves to the south one); each wheel's mesh point lies at that radius towards its own spindle.
    const pl = anchor("mesh-lantern-stone");
    for (const side of ["n", "s"] as const) {
      const spindle = `spindle-${side}`;
      if (!pl || !P.get("upright-shaft") || !P.get(spindle)) { compare(`lantern/stone-wheel-${side}`, null, "upright-shaft", spindle, true); continue; }
      const o = P.get("upright-shaft")!.getWorldPosition(new Vector3());
      const sp = P.get(spindle)!.getWorldPosition(new Vector3());
      const r = Math.hypot(pl.x - o.x, pl.z - o.z);
      const d = new Vector3(sp.x - o.x, 0, sp.z - o.z).normalize();
      compare(`lantern/stone-wheel-${side}`, new Vector3(o.x + d.x * r, pl.y, o.z + d.z * r), "upright-shaft", spindle, true);
    }
    // Lower wallower → cam wheel: at its anchor if the model has one; else a point on the lower wallower's rim towards
    // the cam wheel (direction only).
    const lw = P.get("lower-wallower"), cw = P.get("cam-wheel");
    const pc = anchor("mesh-lower-wallower-cam");
    if (pc) compare("lower-wallower/cam-wheel", pc, "upright-shaft", "camshaft", true);
    else if (lw && cw) {
      const o = lw.getWorldPosition(new Vector3()), c = cw.getWorldPosition(new Vector3());
      // No anchor for this mesh: a point on the lower wallower's side facing the cam wheel, at its height. Enough to
      // check the direction of turning (not the speed).
      const h = new Vector3(c.x - o.x, 0, c.z - o.z);
      compare("lower-wallower/cam-wheel", o.clone().addScaledVector(h.normalize(), Math.min(h.length(), 0.45)), "upright-shaft", "camshaft", false);
    }
    // Runners roll: frame velocity + spin velocity ≈ 0 at the contact.
    for (const r of this.runners) {
      const sp = P.get(r.spec.spindle);
      if (!sp) continue;
      const c = r.node.getWorldPosition(new Vector3());
      const contact = c.clone().addScaledVector(UP, -r.spec.runnerRadiusM);
      const wS = this.drive.ratios.get(r.spec.spindle)!;
      const vFrame = axisWorld(sp).multiplyScalar(wS).cross(contact.clone().sub(sp.getWorldPosition(new Vector3())));
      const vSpin = axisWorld(r.node).multiplyScalar((wS * r.spec.trackRadiusM) / r.spec.runnerRadiusM).cross(contact.clone().sub(c));
      const res = vFrame.clone().add(vSpin).length() / Math.max(1e-9, vFrame.length());
      const ok = res < 0.1;
      this.checks.push({ mesh: `${r.spec.id} rolling`, cos: 1 - res, speedRatio: null, ok });
      if (!ok) this.report.push(`part:${r.spec.id}: doesn't roll (slip ${(res * 100).toFixed(0)}% at the contact): its axle points the wrong way or its radii are off`);
    }
    // The windshaft points to the front, so positive is counter-clockwise seen from in front of the sails.
    const ws = P.get("windshaft"), sails = P.get("sails"), cap = P.get("cap");
    if (ws && sails && cap) {
      const front = sails.getWorldPosition(new Vector3()).sub(cap.getWorldPosition(new Vector3())).setY(0).normalize();
      if (axisWorld(ws).dot(front) <= 0) this.report.push("part:windshaft's +Y points away from the sails: positive would turn them clockwise seen from the front");
    }
  }
}

export function axisWorld(o: Object3D): Vector3 {
  const q = new Quaternion();
  o.getWorldQuaternion(q);
  return Y.clone().applyQuaternion(q).normalize();
}

function angleAboutY(rest: Quaternion, now: Quaternion): number {
  const d = rest.clone().invert().multiply(now);
  // d = rotation about local Y by θ: (0, sin θ/2, 0, cos θ/2)
  return 2 * Math.atan2(d.y, d.w);
}

function isUnder(n: Object3D, ancestor: Object3D): boolean {
  for (let p = n.parent; p; p = p.parent) if (p === ancestor) return true;
  return false;
}

function num(x: unknown): number | null {
  const n = typeof x === "string" ? Number(x) : x;
  return typeof n === "number" && Number.isFinite(n) ? n : null;
}

function fmt(v: Vector3): string {
  return `${v.x.toFixed(2)}, ${v.y.toFixed(2)}, ${v.z.toFixed(2)}`;
}
