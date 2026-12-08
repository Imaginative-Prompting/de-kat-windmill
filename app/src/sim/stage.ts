// Stage access follows the four named GLB sails. Sail 1 points up at zero windshaft angle.
import { mod } from "./kinematics.ts";

export type SailNumber = 1 | 2 | 3 | 4;
const pitch = Math.PI / 2;
const reach = Math.PI / 90; // about 38 cm either side of centre at a 10.9 m tip
export const creepRate = .075;
const capture = reach / 4;
export function bottomSail(angle: number): SailNumber | null {
  const slot = Math.round(angle / pitch);
  return Math.abs(angle - slot * pitch) <= reach ? (1 + mod(2 - slot, 4)) as SailNumber : null;
}

export function nextStageAngle(angle: number) {
  const slot = bottomSail(angle) === null ? Math.floor(angle / pitch) : Math.round(angle / pitch);
  return (slot + 1) * pitch;
}

type MoveResult = "idle" | "moving" | "arrived" | "stalled" | "missed" | "cancelled";
export class StageMove {
  private target: number | null = null;
  private mode: "light" | "creep" = "light";
  private reason: "brake-released" | "moving" | "too-strong" | "no-forward-travel" | null = null;
  private elapsed = 0;
  private startAngle = 0;
  private result: MoveResult = "idle";
  get indexing() { return this.target !== null; }

  reject(reason: "brake-released" | "moving" | "too-strong") {
    if (!this.indexing) this.reason = reason;
    return false;
  }

  begin(angle: number, wind10: number) {
    if (this.indexing) return false;
    this.target = nextStageAngle(angle);
    this.startAngle = angle;
    this.elapsed = 0;
    this.result = "moving";
    this.reason = null;
    this.mode = wind10 >= 9 ? "creep" : "light";
    return true;
  }

  cancel() {
    if (this.indexing) { this.target = null; this.result = "cancelled"; }
  }

  brakeLift(angle: number, omega: number, dt: number, wind10: number, speedAfter: (lift: number) => number) {
    if (this.target === null) return 0;
    if (wind10 >= 9) this.mode = "creep";
    this.elapsed += dt;
    const gap = this.target - angle;
    if (gap <= capture || omega < -1e-8 || this.elapsed >= 45 ||
      (this.elapsed >= 3 && angle - this.startAngle < .001)) {
      // Drop the lever. Let the actual drive stop before declaring the outcome.
      if (omega === 0 || this.elapsed >= 45) {
        this.result = omega !== 0 ? "missed" : Math.abs(gap) <= reach ? "arrived" : gap < 0 ? "missed" : "stalled";
        this.reason = this.result === "missed" ? "too-strong" : this.result === "stalled" ? "no-forward-travel" : null;
        this.target = null;
      }
      return 0;
    }
    // Meter the lift to limit creep speed and leave braking distance. These previews are pure.
    const creep = this.mode === "creep";
    const distance = Math.max(0, gap - capture);
    const desired = creep
      ? Math.min(creepRate, .35 * distance + .004, omega + .012 * dt)
      : Math.min(.23, Math.sqrt(2 * .06 * distance));
    const maximumLift = creep ? .99 : 1;
    const released = speedAfter(maximumLift);
    if (released < 0) return 0;
    if (released <= desired) return maximumLift;
    let applied = 0, clear = maximumLift;
    for (let i = 0; i < 10; i++) {
      const lift = (applied + clear) / 2;
      if (speedAfter(lift) > desired) clear = lift;
      else applied = lift;
    }
    return applied;
  }

  snapshot(angle: number) {
    return { bottomSail: bottomSail(angle), indexing: this.indexing, move: this.result,
      mode: this.mode, reason: this.reason, targetSail: this.target === null ? null : bottomSail(this.target) };
  }
}
