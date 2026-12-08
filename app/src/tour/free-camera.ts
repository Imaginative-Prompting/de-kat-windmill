// The free camera (release 12, design note 2 Dec): fly anywhere with momentum, 360° look, explicit vertical controls,
// and full 3D sphere-sliding collision against solid geometry (walls, floors, glass, beams, and moving machinery) so
// it never clips through any solid part. Plain math, no DOM.

import { Euler, MathUtils, Quaternion, Vector3 } from "three";
import type { SolidHit } from "../model/probe.ts";
import { SoftAxis } from "./soft.ts";

export interface FloorProbe {
  /** Height of the nearest floor surface below p and above p (null if none). */
  (p: Vector3): { below: number | null; above: number | null };
}

export interface FreeCollider {
  /** Nearest solid surface within `max` m (point + outward normal), or null if clear. */
  nearestSolid(p: Vector3, max: number): SolidHit | null;
  /** Ray hit distance along `dir` up to `far`, or Infinity. */
  hit(p: Vector3, dir: Vector3, far: number): number;
  /** Optional floor/ceiling height probe. */
  floors?(p: Vector3): { below: number | null; above: number | null };
}

export interface CollisionFeedback {
  /** Decaying intensity 0..1 when sliding against an obstacle. */
  strength: number;
  /** Contact side in camera space (−1 left edge, +1 right edge, 0 centre/floor/ceiling). */
  side: number;
}

const DEG = Math.PI / 180;
const MIN_RADIUS = 0.11;

export class FreeCamera {
  readonly position = new Vector3();
  readonly velocity = new Vector3();
  readonly yaw = new SoftAxis({ decay: 0.2 });
  readonly pitch = new SoftAxis({ min: -85 * DEG, max: 85 * DEG, decay: 0.2, band: 4 * DEG });
  readonly fov = new SoftAxis({ min: 30, max: 85, decay: 0.15, band: 3 });
  /** Held movement input, each −1..1: forward, right, up. */
  readonly move = new Vector3();
  /** Decaying contact cue for subtle edge feedback when sliding along a solid. */
  readonly collision: CollisionFeedback = { strength: 0, side: 0 };
  speed = 2.2;
  /** The mill is opened (the exploded view): nothing to collide with but the ground, and three times the pace. */
  open = false;
  /** Full sphere-collision radius in open space (metres). */
  radius = 0.28;
  eyeClearance = 0.35;
  /** Current active radius (may start smaller when entering from a tight gear track, then expands back to `radius`). */
  private activeRadius = 0.28;
  private collider: FreeCollider | null;
  private floorProbe: FloorProbe | null;
  private tmpDir = new Vector3();
  private tmpNext = new Vector3();
  private tmpRight = new Vector3();

  constructor(probe: FreeCollider | FloorProbe) {
    if (typeof probe === "function") {
      this.collider = null;
      this.floorProbe = probe;
    } else {
      this.collider = probe;
      this.floorProbe = probe.floors ? (p) => probe.floors!(p) : null;
    }
    this.fov.set(70);
  }

  /** Start where the previous camera mode was (zero-jump handoff). */
  placeAt(position: Vector3, quaternion: Quaternion, fov: number): void {
    this.position.copy(position);
    const e = new Euler().setFromQuaternion(quaternion, "YXZ");
    this.yaw.set(e.y);
    this.pitch.set(MathUtils.clamp(e.x, -85 * DEG, 85 * DEG));
    this.fov.set(MathUtils.clamp(fov, 30, 85));
    this.velocity.set(0, 0, 0);
    this.move.set(0, 0, 0);
    this.collision.strength = 0;
    this.collision.side = 0;
    // Entering from a tight special gear track (e.g. 0.15 m clearance): start with a safe bubble that fits without
    // jumping, then expand smoothly back to `this.radius` as the visitor moves into open space.
    if (this.collider) {
      const hit = this.collider.nearestSolid(position, this.radius);
      this.activeRadius = hit ? MathUtils.clamp(hit.distance - 0.01, MIN_RADIUS, this.radius) : this.radius;
    } else {
      this.activeRadius = this.radius;
    }
  }

  look(dyaw: number, dpitch: number): void {
    this.pitch.home = null;
    this.yaw.dragBy(dyaw);
    this.pitch.dragBy(dpitch);
  }

  /** Smoothly ease pitch by `dpitch` radians (e.g. framing a tapped part above a bottom sheet); yields on drag. */
  nudgePitch(dpitch: number): void {
    if (!Number.isFinite(dpitch) || Math.abs(dpitch) < 1e-4) return;
    this.pitch.held = false;
    this.pitch.home = MathUtils.clamp(this.pitch.value + dpitch, this.pitch.min, this.pitch.max);
    this.pitch.homeStiffness = 32;
  }

  lookRelease(vy: number, vp: number): void {
    this.yaw.release(vy);
    this.pitch.release(vp);
  }

  zoom(factor: number): void {
    this.fov.moveBy(this.fov.value * factor - this.fov.value);
  }

  /** A push along the view (wheel / trackpad scroll): metres per second added. */
  push(forward: number): void {
    this.velocity.addScaledVector(this.forward(), forward);
  }

  /** Direct vertical nudge (e.g. 2-finger vertical drag), routed through clash-safe collision. */
  nudgeVertical(dy: number): void {
    if (!Number.isFinite(dy) || Math.abs(dy) < 1e-6) return;
    this.moveSafe(new Vector3(0, dy, 0));
  }

  quaternion(out = new Quaternion()): Quaternion {
    return out.setFromEuler(new Euler(this.pitch.value, this.yaw.value, 0, "YXZ"));
  }

  forward(out = new Vector3()): Vector3 {
    return out.set(0, 0, -1).applyQuaternion(this.quaternion());
  }

  update(dt: number): void {
    dt = Math.min(Math.max(dt, 0), 0.1);
    this.yaw.update(dt);
    this.pitch.update(dt);
    if (this.pitch.home !== null && Math.abs(this.pitch.value - this.pitch.home) < 1e-3 && Math.abs(this.pitch.vel) < 1e-3) {
      this.pitch.set(this.pitch.home);
      this.pitch.home = null;
    }
    this.fov.update(dt);
    // Decay visual collision edge feedback smoothly.
    this.collision.strength *= Math.exp(-dt / 0.18);
    if (this.collision.strength < 0.01) this.collision.strength = 0;

    // Steer velocity towards held input (level forward/right so looking down doesn't dive, plus vertical move.z), else glide to rest.
    const yawQ = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), this.yaw.value);
    const fwd = new Vector3(0, 0, -1).applyQuaternion(yawQ);
    const right = new Vector3(1, 0, 0).applyQuaternion(yawQ);
    const want = new Vector3()
      .addScaledVector(fwd, this.move.x)
      .addScaledVector(right, this.move.y)
      .addScaledVector(new Vector3(0, 1, 0), this.move.z);
    if (want.lengthSq() > 1) want.normalize();
    want.multiplyScalar(this.speed * (this.open ? 3 : 1));
    const k = 1 - Math.exp(-dt / (want.lengthSq() > 0 ? 0.22 : 0.36));
    this.velocity.lerp(want, k);
    if (this.velocity.lengthSq() < 1e-8) this.velocity.set(0, 0, 0);

    const step = this.velocity.clone().multiplyScalar(dt);
    this.moveSafe(step);

    // If a moving part (rolling runner stone, gear, sail) approaches while stationary, gently push clear.
    if (this.collider && !this.open) {
      this.pushOut(this.position);
      // Expand active bubble back toward full `radius` whenever room opens up.
      if (this.activeRadius < this.radius) {
        const hit = this.collider.nearestSolid(this.position, this.radius);
        const avail = hit ? hit.distance - 0.01 : this.radius;
        if (avail > this.activeRadius) {
          this.activeRadius = Math.min(this.radius, Math.max(this.activeRadius, avail));
        }
      }
    }
  }

  /** Advance position by `delta` using sub-stepped ray guards + iterative sphere slide collision. */
  private moveSafe(delta: Vector3): void {
    const dist = delta.length();
    if (this.open) {
      this.position.add(delta);
      this.position.y = Math.max(this.position.y, this.eyeClearance);
      return;
    }
    if (!this.collider) {
      // Legacy floor-only fallback (unit tests with FloorProbe).
      const next = this.position.clone().add(delta);
      this.applyFloorBounds(next);
      this.position.copy(next);
      return;
    }
    if (dist < 1e-6) return;
    const R = this.activeRadius;
    const maxSub = Math.max(0.06, R * 0.4);
    const steps = Math.min(16, Math.max(1, Math.ceil(dist / maxSub)));
    const sub = delta.clone().divideScalar(steps);

    for (let s = 0; s < steps; s++) {
      const prev = this.position.clone();
      const subLen = sub.length();
      if (subLen < 1e-7) break;
      this.tmpDir.copy(sub).divideScalar(subLen);
      // Segment ray guard: never tunnel across a thin wall, floorboard, or glass pane in one substep.
      const rayHit = this.collider.hit(prev, this.tmpDir, subLen + R);
      if (Number.isFinite(rayHit) && rayHit < subLen + R) {
        const allow = Math.max(0, rayHit - R);
        this.tmpNext.copy(prev).addScaledVector(this.tmpDir, allow);
        // Let pushOut find the exact surface normal and slide along it.
        const remaining = subLen - allow;
        const contact = this.collider.nearestSolid(this.tmpNext, R + 0.05);
        if (contact) {
          const n = contact.normal;
          const vIn = this.velocity.dot(n);
          if (vIn < 0) this.velocity.addScaledVector(n, -vIn);
          // Slide the remaining substep tangentially along the wall.
          const slide = this.tmpDir.clone().multiplyScalar(remaining);
          const sIn = slide.dot(n);
          if (sIn < 0) slide.addScaledVector(n, -sIn);
          this.tmpNext.add(slide);
          this.recordCollision(n, 1);
        }
      } else {
        this.tmpNext.copy(prev).add(sub);
      }

      this.pushOut(this.tmpNext);
      this.applyFloorBounds(this.tmpNext);

      // Hard safety guard: never squeeze into a tight acute corner worse than 65% of the active bubble.
      const prevHit = this.collider.nearestSolid(prev, R);
      const nextHit = this.collider.nearestSolid(this.tmpNext, R);
      const prevClr = prevHit ? prevHit.distance : R;
      const nextClr = nextHit ? nextHit.distance : R;
      if (nextClr < R * 0.65 && prevClr >= nextClr + 1e-4) {
        this.velocity.multiplyScalar(0.25);
        break;
      }
      this.position.copy(this.tmpNext);
    }
  }

  /** Iteratively push `p` outside any solid within `activeRadius`, projecting inward velocity onto the tangent plane. */
  private pushOut(p: Vector3): void {
    if (!this.collider) return;
    const R = this.activeRadius;
    for (let iter = 0; iter < 4; iter++) {
      const hit = this.collider.nearestSolid(p, R);
      if (!hit || hit.distance >= R - 1e-4) break;
      const pen = R - hit.distance;
      p.addScaledVector(hit.normal, pen + 1e-4);
      const vIn = this.velocity.dot(hit.normal);
      if (vIn < 0) this.velocity.addScaledVector(hit.normal, -vIn);
      this.recordCollision(hit.normal, MathUtils.clamp(pen / R + 0.35, 0.25, 1));
    }
  }

  private applyFloorBounds(p: Vector3): void {
    if (!this.floorProbe) return;
    const f = this.floorProbe(p);
    // Keep eye comfortably above any solid floor below (and never below ground y = 0.25 outdoors).
    const minBelow = f.below !== null ? f.below + Math.min(this.eyeClearance, this.activeRadius + 0.05) : 0.25;
    if (p.y < minBelow) {
      p.y = minBelow;
      this.velocity.y = Math.max(0, this.velocity.y);
    }
    if (f.above !== null && p.y > f.above - Math.max(0.12, this.activeRadius * 0.7)) {
      p.y = f.above - Math.max(0.12, this.activeRadius * 0.7);
      this.velocity.y = Math.min(0, this.velocity.y);
    }
  }

  private recordCollision(normal: Vector3, strength: number): void {
    const yawQ = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), this.yaw.value);
    this.tmpRight.set(1, 0, 0).applyQuaternion(yawQ);
    // Normal points away from the obstacle: if normal points right (+1), obstacle is on the LEFT (−1).
    const side = -MathUtils.clamp(normal.dot(this.tmpRight), -1, 1);
    if (strength >= this.collision.strength) {
      this.collision.strength = Math.min(1, strength);
      this.collision.side = side;
    }
  }
}
