// Tail winch and cap curb, in SI units. Positive yaw is CCW viewed from above.
import model from "../../../blender/dimensions.json" with { type: "json" };
import { G, mod, wrapPi } from "./kinematics.ts";

const d = model.dims;
const sheet: Partial<Record<string, { value: unknown }>> = d;
const [footX, footZ] = d["tail.foot"].value;
const tailRadius = Math.abs(footX);
const curbRadius = d["octagon.thatch_profile"].value.at(-1)![1] - .18; // camera-matched builder
const deckRadius = d["stage.outer_corner_r"].value;
const deckDrop = footZ - d["octagon.stage_z"].value;
const orientation = d["octagon.rotation_deg"].value * Math.PI / 180;
const tau = 2 * Math.PI;
export const windingGear = {
  wheelRadiusM: d["winding_wheel.diameter"].value / 2,
  drumRadiusM: Number(sheet["winding_wheel.drum_radius"]?.value ?? 0.14),
  blockRadiusM: Number(sheet["cap.curb_block_radius"]?.value ?? curbRadius),
  hookCount: Number(sheet["stage.hook_count"]?.value ?? 16),
  blockCount: 24,
} as const;
const pitch = tau / windingGear.hookCount;
const massKg = 15000;
const inertia = massKg * 2.5 ** 2;
const normalPerBlock = massKg * G / windingGear.blockCount;
const friction = (mu: number) => windingGear.blockCount * normalPerBlock * mu * windingGear.blockRadiusM;
const staticNm = friction(.025), slidingNm = friction(.019);
const maxTensionN = 320 * .85 * windingGear.wheelRadiusM / windingGear.drumRadiusM;
const unloadedRopeSpeed = .7 * windingGear.drumRadiusM / windingGear.wheelRadiusM;
const shortAngle = Math.PI / 12;
type Direction = 1 | -1;

function rope(yaw: number, hook: number) {
  const azimuth = orientation + hook * pitch;
  const delta = wrapPi(azimuth - yaw - Math.PI);
  // Hook on the edge of the octagonal deck at this azimuth.
  const apothem = deckRadius * Math.cos(Math.PI / 8);
  const radius = apothem / Math.cos(mod(azimuth - orientation + Math.PI / 8, Math.PI / 4) - Math.PI / 8);
  const length = Math.sqrt(tailRadius ** 2 + radius ** 2 - 2 * tailRadius * radius * Math.cos(delta) + deckDrop ** 2);
  return { delta, length, arm: tailRadius * radius * Math.sin(delta) / length };
}

export class CapWinding {
  private phase: "secured" | "hauling" | "rehook" = "secured";
  private direction: Direction = 1;
  private effort = 0;
  private hook = 0;
  private rate = 0;
  private wheelAngle = 0;
  private tension = 0;
  private target: number | null = null;
  private waitS = 0;
  private changes = 0;
  private payoutYaw = 0;

  secure() {
    this.phase = "secured";
    this.target = null;
    this.effort = this.rate = this.tension = 0;
  }

  start(yaw: number, direction: Direction, effort: number) {
    if (direction !== 1 && direction !== -1) throw new RangeError("winding direction must be +1 or -1");
    this.setEffort(effort);
    this.target = null;
    if (this.phase !== "secured" && this.direction === direction) return;
    this.direction = direction;
    this.attach(yaw);
  }

  setEffort(value: number) {
    if (!Number.isFinite(value) || value < 0 || value > 1) throw new RangeError("winding effort must be 0 to 1");
    this.effort = value;
  }

  private attach(yaw: number) {
    // First hook at least one full hauling stroke ahead of the tail.
    const at = (yaw + Math.PI + this.direction * shortAngle - orientation) / pitch;
    this.hook = mod(this.direction > 0 ? Math.floor(at) + 1 : Math.ceil(at) - 1, windingGear.hookCount);
    this.payoutYaw = yaw;
    this.phase = "hauling";
    this.waitS = 0;
  }

  rehook(yaw: number) {
    if (this.phase !== "rehook") return false;
    this.hook = mod(this.hook + this.direction, windingGear.hookCount);
    this.payoutYaw = yaw;
    this.phase = "hauling";
    this.changes++;
    return true;
  }

  aim(yaw: number, target: number) {
    if (!Number.isFinite(target)) throw new RangeError("cap heading must be finite");
    if (this.target !== null && Math.abs(wrapPi(target - this.target)) < 1e-12) return;
    const gap = wrapPi(target - yaw);
    if (Math.abs(gap) < 1e-12) { this.secure(); return; }
    this.start(yaw, gap > 0 ? 1 : -1, 1);
    this.target = yaw + gap;
  }

  step(yaw: number, windNm: number, dt: number, trainReaction: (rate: number) => number) {
    if (this.phase === "rehook" && this.target !== null) {
      this.waitS += dt;
      if (this.waitS >= 3) this.rehook(yaw);
    }
    if (this.phase !== "hauling") return 0;
    const line = rope(yaw, this.hook);
    const tension = (rate: number) => maxTensionN * this.effort *
      Math.min(1, Math.max(0, 1 - line.arm * rate / unloadedRopeSpeed));
    const available = (rate: number) => windNm + line.arm * tension(rate) - trainReaction(rate)
      - inertia * (rate - this.rate) / dt;
    const atRest = available(0);
    const threshold = this.rate === 0 ? staticNm : slidingNm;
    let rate = 0;
    if (Math.abs(atRest) > threshold) {
      // Human force falls with rim speed. Solve inertia, curb and the geared reaction together.
      const sign = Math.sign(atRest);
      let lo = 0, hi = Math.abs(atRest) * dt / inertia;
      for (let i = 0; i < 18; i++) {
        const mid = (lo + hi) / 2;
        if (sign * available(sign * mid) > slidingNm) lo = mid;
        else hi = mid;
      }
      rate = sign * (lo + hi) / 2;
    }
    let travel = rate * dt;
    const stroke = line.delta - this.direction * shortAngle;
    const targetGap = this.target === null ? Infinity : this.direction * (this.target - yaw);
    const reach = this.direction * travel;
    if (this.direction * (yaw + travel - this.payoutYaw) < 0) {
      travel = this.payoutYaw - yaw;
      this.rate = 0;
      this.tension = Math.max(tension(0), Math.abs((trainReaction(0) - windNm) / line.arm));
    } else if (reach >= targetGap && targetGap <= this.direction * stroke) {
      travel = this.direction * targetGap;
      this.secure();
    } else if (reach >= this.direction * stroke) {
      travel = stroke;
      this.phase = "rehook";
      this.waitS = 0;
      this.rate = this.tension = 0;
    } else {
      this.rate = rate;
      this.tension = tension(rate);
    }
    this.wheelAngle += this.direction * (line.length - rope(yaw + travel, this.hook).length) / windingGear.drumRadiusM;
    return travel / dt;
  }

  snapshot(yaw: number, windNm: number) {
    const line = rope(yaw, this.hook);
    return { phase: this.phase, effort: this.effort, direction: this.direction, hook: this.phase === "secured" ? null : this.hook,
      ropeLengthM: this.phase === "secured" ? null : line.length, wheelAngleRad: this.wheelAngle,
      yawRateRadS: this.rate, tensionN: this.tension, windMomentNm: windNm, rehooks: this.changes };
  }
}
