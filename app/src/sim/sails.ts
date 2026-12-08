// Four-sector blade-element momentum model. Wake velocities are in m/s and are carried across gusts.
import model from "../../../blender/dimensions.json" with { type: "json" };
import type { WindSource } from "./wind.ts";

const d = model.dims;
const rad = Math.PI / 180;
export const radiusM = d["sails.span"].value / 2;
export const sweptAreaM2 = Math.PI * radiusM ** 2;
export const airDensity = 1.225;
const root = d["sails.lattice_start_r"].value, tip = d["sails.lattice_end_r"].value;
const chord = d["sails.leading_width"].value + d["sails.trailing_width"].value;
const tilt = d["windshaft.tilt_deg"].value * rad;
const hubX = d["windshaft.hub_x"].value;
export const hubHeightM = d["windshaft.z_at_axis"].value + hubX * Math.tan(tilt);
const cosTilt = Math.cos(tilt), sinTilt = Math.sin(tilt);
export const clothFraction = { vol: 1, duikertje: 0.86, "lange halve": 0.68, halve: 0.5,
  "hoge lijn": 0.32, stormeindje: 0.15, bare: 0 } as const;
export type Cloth = keyof typeof clothFraction;
export type SailCloth = readonly [Cloth, Cloth, Cloth, Cloth];
export const fullCloth: SailCloth = ["vol", "vol", "vol", "vol"];

const stall = 18 * rad, slope = 4.0, drag0 = 0.08, dragK = 0.09, cd90 = 1.75;
const sinStall = Math.sin(stall), cosStall = Math.cos(stall);
const clStall = slope * stall, cdStall = drag0 + dragK * clStall ** 2;
const viternaA = (clStall - cd90 * sinStall * cosStall) * sinStall / cosStall ** 2;
const viternaB = (cdStall - cd90 * sinStall ** 2) / cosStall;

/** Lift and drag of the covered cloth, board and stock assembly. Periodic for a symmetric plate in reverse flow. */
export function platePolar(angle: number) {
  const alpha = angle - Math.PI * Math.round(angle / Math.PI);
  if (Math.abs(alpha) <= stall) {
    const cl = slope * alpha;
    return { cl, cd: drag0 + dragK * cl ** 2 };
  }
  const s = Math.sin(Math.abs(alpha)), c = Math.cos(alpha);
  return { cl: Math.sign(alpha) * (cd90 * s * c + viternaA * c * c / s),
    cd: cd90 * s * s + viternaB * c };
}

/** Momentum below a=0.4, then the positive root of Buhl's loss-adjusted thrust curve. */
export function induction(ct: number, loss: number) {
  if (ct <= 0.96 * loss) return Math.max(-0.25, 0.5 * (1 - Math.sqrt(1 - ct / loss)));
  const a2 = 50/9 - 4 * loss, a1 = 4 * loss - 40/9;
  return Math.min(0.80, (-a1 + Math.sqrt(a1 ** 2 + 4 * a2 * (ct - 8/9))) / (2 * a2));
}
interface Strip { r: number; twist: number; area: number; solidity: number }
export interface Wake { axial: Float64Array; swirl: Float64Array }
export interface AeroLoads { torqueNm: number; thrustN: number; yawMomentNm: number; sailTorqueNm: number[]; wake: Wake }
export interface RotorPose { angle: number; omega: number; capYaw: number }

export function createSails(count = 15) {
  if (!Number.isInteger(count) || count < 1) throw new RangeError("positive integer strip count required");
  const dr = (tip - root) / count;
  const [inner, outer] = d["sails.twist_deg"].value;
  const strips: Strip[] = Array.from({ length: count }, (_, i) => {
    const f = (i + 0.5) / count, r = root + (tip - root) * f;
    return { r, twist: (inner + f * (outer - inner)) * rad, solidity: 4 * chord / (2 * Math.PI * r), area: chord * dr };
  });

  /** With no prior wake, solve steady induction at the requested pose. Otherwise advance the wake for dt seconds. */
  function evaluate(wind: WindSource, t: number, pose: RotorPose, cloth: SailCloth, previous?: Wake, dt = 0): AeroLoads {
    if (previous && (previous.axial.length !== 4 * count || previous.swirl.length !== 4 * count)) {
      throw new RangeError("wake and sail strip counts differ");
    }
    const wake = { axial: new Float64Array(count * 4), swirl: new Float64Array(count * 4) };
    const cx = Math.cos(pose.capYaw), cy = Math.sin(pose.capYaw);
    const sailTorqueNm = [0, 0, 0, 0];
    let thrustN = 0, yawMomentNm = 0;
    for (let b = 0; b < 4; b++) {
      const az = pose.angle + b * Math.PI / 2, c = Math.cos(az), s = Math.sin(az);
      const rx = -sinTilt * c * cx + s * cy, ry = -sinTilt * c * cy - s * cx;
      const tx = sinTilt * s * cx + c * cy, ty = sinTilt * s * cy - c * cx;
      const covered = clothFraction[cloth[b]];
      for (let i = 0; i < count; i++) {
        const strip = strips[i], r = strip.r, j = b * count + i;
        const x = hubX * cx + r * rx, y = hubX * cy + r * ry;
        const v = wind.sample(t, x, y, hubHeightM + r * cosTilt * c);
        const axial = -(v.east * cx + v.north * cy) * cosTilt;
        const baseTan = pose.omega * r - (v.east * tx + v.north * ty);
        let deficit = previous?.axial[j] ?? 0, swirl = previous?.swirl[j] ?? 0;
        const iterations = previous ? 1 : 24;
        const relax = previous ? -Math.expm1(-dt * Math.max(1, Math.abs(axial)) * 2 / radiusM) : 0.35;
        let tangentialN = 0, normalN = 0;
        for (let k = 0; k <= iterations; k++) {
          const va = axial - deficit, vt = baseTan + swirl, v2 = va * va + vt * vt;
          const speed = Math.sqrt(v2);
          if (speed < 1e-8) break;
          const sp = va / speed, cp = vt / speed;
          const p = platePolar(Math.atan2(va, vt) - strip.twist);
          const cl = covered * p.cl, cd = covered * p.cd + (1 - covered) * 0.16;
          const ct = cl * sp - cd * cp, cn = cl * cp + cd * sp;
          const pressureArea = 0.5 * airDensity * v2 * strip.area;
          tangentialN = pressureArea * ct; normalN = pressureArea * cn;
          if (k === iterations) break;
          const sinPhi = Math.max(0.001, Math.abs(sp));
          const fTip = 2 / Math.PI * Math.acos(Math.exp(-2 * (tip - r) / (r * sinPhi)));
          const fRoot = 2 / Math.PI * Math.acos(Math.exp(-2 * (r - root) / (root * sinPhi)));
          const loss = Math.max(0.05, fTip * fRoot);
          const ctThrust = strip.solidity * cn * v2 * Math.sign(axial) / Math.max(axial * axial, 0.25);
          const targetDeficit = axial * induction(ctThrust, loss);
          const bound = Math.abs(axial) * 0.5;
          const targetSwirl = Math.max(-bound, Math.min(bound, strip.solidity * ct * v2 /
            (4 * loss * Math.max(0.5, Math.abs(va)))));
          deficit += relax * (targetDeficit - deficit);
          swirl += relax * (targetSwirl - swirl);
        }
        wake.axial[j] = deficit; wake.swirl[j] = swirl;
        const fx = tangentialN * tx - normalN * cosTilt * cx;
        const fy = tangentialN * ty - normalN * cosTilt * cy;
        yawMomentNm += x * fy - y * fx;
        sailTorqueNm[b] += tangentialN * r; thrustN += normalN;
      }
    }
    return { torqueNm: sailTorqueNm.reduce((sum, q) => sum + q, 0), thrustN, yawMomentNm, sailTorqueNm, wake };
  }
  return { evaluate };
}
