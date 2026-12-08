// SI units throughout. Angles are unwrapped, positive in each part's own working direction.
import spec from "../../../spec/drive.json" with { type: "json" };
import model from "../../../blender/dimensions.json" with { type: "json" };
import chalkFit from "./data/chalk-fit.json" with { type: "json" };
import { camLift, G, mod, releasesBetween, shaftRatios } from "./kinematics.ts";
import type { ChiselSpec } from "./kinematics.ts";

const d = model.dims;
export const TAU = 2 * Math.PI;
const toothPitch = TAU / spec.wheels["brake-wheel"].teeth;
const ratios = shaftRatios({ ...spec, meshes: spec.meshes.map(([a, b]) => [a, b]) });
const upright = ratios.get("upright-shaft")!;
const stone = ratios.get("spindle-n")! / upright;
const cam = ratios.get("camshaft")! / upright;
export const pairs = ["n", "s"] as const;
export type Pair = (typeof pairs)[number];
export const chalkPair: Pair = (() => {
  const open = pairs.filter(p => d["pairs.room"].value[p] === "open");
  if (open.length !== 1) throw new Error("the dimension sheet must identify one open chalk pair in pairs.room");
  return open[0];
})();
type Both<T> = Record<Pair, T>;
export type Shaft = keyof typeof spec.shafts;

const pitchRadius = (teeth: number, pitch: number) => teeth * pitch / TAU;
const rim = (kg: number, r: number) => kg * r * r;
const disk = (kg: number, r: number) => rim(kg, r) / 2;
const brakeRadius = pitchRadius(spec.wheels["brake-wheel"].teeth, d["gears.pitch_cap"].value);
const rotorI = 4 * 650 * (d["sails.span"].value / 2) ** 2 / 3
  + disk(3800, d["windshaft.diameter"].value / 2) + rim(850, brakeRadius);
const uprightI = disk(1650, d["upright_shaft.section"].value / 2)
  + rim(240, pitchRadius(spec.wheels["wallower"].teeth, d["gears.pitch_cap"].value))
  + rim(95, pitchRadius(spec.wheels["lantern"].teeth, d["gears.pitch_stone"].value))
  + rim(115, pitchRadius(spec.wheels["lower-wallower"].teeth, d["gears.pitch_kap"].value));
const camI = disk(550, d["camshaft.diameter"].value / 2)
  + rim(260, pitchRadius(spec.wheels["cam-wheel"].teeth, d["gears.pitch_kap"].value));
const meshEfficiency = 0.96;
const liftShare = d["kapperij.lift_share"].value;
export const chisels: ReadonlyArray<ChiselSpec> = Array.from({ length: d["kapperij.chisels"].value }, (_, i) => ({
  id: `chisel-${i + 1}`, camsPerRev: d["kapperij.cams_per_rev"].value, liftM: d["kapperij.lift"].value,
  phase: TAU * i / (d["kapperij.chisels"].value * d["kapperij.cams_per_rev"].value), liftShare,
}));

function runnerPair(p: Pair) {
  const { diameter, width, track_radii } = d[`runners.${p}`].value;
  const r = diameter / 2;
  const mass = Math.PI * r * r * width * 2700;
  let inertia = disk(360, d["spindles.section"].value / 2) + rim(480, pitchRadius(spec.wheels["stone-wheel-n"].teeth, d["gears.pitch_stone"].value))
    + rim(320, 0.7);
  let rolling = 0;
  for (const track of track_radii) {
    // Vertical-axis orbit and diametral inertia, plus the disc's rolling spin.
    inertia += mass * (track ** 2 + (3 * r ** 2 + width ** 2) / 12) + disk(mass, r) * (track / r) ** 2;
    rolling += 0.025 * mass * G * track;
  }
  return { inertia, rolling, spins: track_radii.map(track => track / r) };
}
const runners = { n: runnerPair("n"), s: runnerPair("s") };
const baseLowerI = uprightI + camI * cam ** 2;

export interface DriveControls {
  /** 0 drops the lever and applies the brake, 1 pulls it completely clear. */
  brakeRope: number;
  pawl?: boolean;
  engaged: Both<boolean>;
  chopping: boolean;
  /** Additional resisting Nm at each engaged stone spindle, e.g. charge from the grinding model. */
  grindingNm?: Both<number>;
}
export interface DriveState {
  angle: number;
  omega: number;
  capYaw: number;
  capRate: number;
  spindleAngle: Both<number>;
  spindleRate: Both<number>;
  brakeHeatJ: number;
  chisel: { height: number; fallSeconds: number | null; strikes: number }[];
}

export function initialDrive(omega = 0, capYaw = 0, engaged: Both<boolean> = { n: true, s: true },
  camSpecs: readonly ChiselSpec[] = chisels): DriveState {
  return { angle: 0, omega, capYaw, capRate: 0, spindleAngle: { n: capYaw * stone, s: capYaw * stone },
    spindleRate: { n: engaged.n ? omega * upright * stone : 0, s: engaged.s ? omega * upright * stone : 0 },
    brakeHeatJ: 0, chisel: camSpecs.map(c => ({ height: camLift(c, capYaw * cam), fallSeconds: null, strikes: 0 })) };
}

/** Absolute mechanical coordinates from the meshed rest pose. Apply spin only at the GLB's pivot parents. */
export function partAngles(angle: number, capYaw: number, spindles?: Both<number>, brakeRope = 0): Record<string, number> {
  const u = upright * angle + capYaw;
  const shafts = { windshaft: angle, "upright-shaft": u, camshaft: cam * u,
    "spindle-n": spindles?.n ?? stone * u, "spindle-s": spindles?.s ?? stone * u };
  const parts: Record<string, number> = { ...shafts, cap: capYaw, "brake-blocks": 0,
    "brake-lever": Math.max(0, Math.min(1, brakeRope)) * Math.asin(0.35 / 5.85) };
  for (const id of Object.keys(shafts) as Shaft[]) {
    for (const part of spec.shafts[id].carries) parts[part] = shafts[id];
  }
  for (const p of pairs) runners[p].spins.forEach((spin, i) => {
    parts[`runner-${p}-${i + 1}`] = shafts[`spindle-${p}`] * spin;
  });
  return parts;
}
export function kineticJ(s: DriveState) {
  const u = upright * s.omega + s.capRate;
  return (rotorI * s.omega ** 2 + baseLowerI * u ** 2 +
    runners.n.inertia * s.spindleRate.n ** 2 + runners.s.inertia * s.spindleRate.s ** 2) / 2;
}

function brakeNm(rope: number, sense: number) {
  const leverTension = 300 * G * 3.2 * (1 - Math.max(0, Math.min(1, rope)));
  const wrap = 0.32 * d["brake.blocks"].value * 44 * Math.PI / 180;
  return leverTension * brakeRadius * (sense < 0 ? -Math.expm1(-wrap) : Math.expm1(wrap));
}

function camLoad(phi: number, camSpecs: readonly ChiselSpec[]) {
  let load = 0;
  for (const c of camSpecs) {
    const period = TAU / c.camsPerRev;
    if (mod(phi - c.phase, period) < period * c.liftShare) {
      load += d["kapperij.chisel_mass"].value * G * c.liftM / (period * c.liftShare);
    }
  }
  return load;
}

function moveChisel(previous: DriveState["chisel"][number], c: ChiselSpec, a: number, b: number, dt: number, working: boolean) {
  if (!working) return { height: c.liftM, fallSeconds: null, strikes: previous.strikes };
  const releases = releasesBetween(c, a, b);
  let fall = previous.fallSeconds;
  let strikes = previous.strikes;
  if (releases.length) fall = dt * (b - releases[releases.length - 1]) / (b - a);
  else if (fall !== null) fall += dt;
  else if (previous.height > camLift(c, a) + 1e-10) fall = dt; // lowered from its hanging rope
  let height = camLift(c, b);
  if (fall !== null) {
    const free = c.liftM - G * fall ** 2 / 2;
    if (free <= height) { if (height === 0) strikes++; fall = null; }
    else height = free;
  }
  return { height, fallSeconds: fall, strikes };
}
const bearing = (dry: number, viscous: number, speed: number) => dry + viscous * Math.abs(speed);
const clampSign = (x: number) => Math.min(1, Math.max(-1, x));

/** Solve the two dry-friction contacts implicitly. Downstream zero speed is at rotor rate -capRate/upright.
 * At either sticking point the reaction takes only the fraction of the available friction needed to hold. */
function frictionStep(free: number, rotorDrop: number, lowerDrop: number, lowerZero: number) {
  if (lowerZero === 0) {
    const sense = clampSign(free / (rotorDrop + lowerDrop));
    return { speed: Math.abs(sense) < 1 ? 0 : free - sense * (rotorDrop + lowerDrop), rotor: sense, lower: sense };
  }
  const atRotor = (free - Math.sign(-lowerZero) * lowerDrop) / rotorDrop;
  if (Math.abs(atRotor) <= 1) return { speed: 0, rotor: atRotor, lower: Math.sign(-lowerZero) };
  const atLower = (free - lowerZero - Math.sign(lowerZero) * rotorDrop) / lowerDrop;
  if (Math.abs(atLower) <= 1) return { speed: lowerZero, rotor: Math.sign(lowerZero), lower: atLower };
  const rotor = Math.sign(atRotor), lower = Math.sign(atLower);
  return { speed: free - rotor * rotorDrop - lower * lowerDrop, rotor, lower };
}

export interface ShaftReading { omega: number; torqueNm: number; powerW: number }
export interface StepWork {
  windJ: number; windingJ: number; bearingsJ: number; meshJ: number; rollingJ: number;
  grindingJ: number; choppingJ: number; brakeJ: number; clutchJ: number; pawlJ: number;
}

/** One mechanical time step. capRate is prescribed winding speed in rad/s, positive CCW from above. */
function mechanicalStep(s: DriveState, controls: DriveControls, aeroNm: number, dt: number, capRate: number,
  camSpecs: readonly ChiselSpec[], atTooth: boolean) {
  if (!(dt > 0) || !Number.isFinite(dt)) throw new RangeError("drive dt must be positive and finite");
  const u0 = upright * s.omega + s.capRate;
  let lowerI = baseLowerI;
  let lowerMomentum = baseLowerI * u0;
  const roll = { n: 0, s: 0 }, grind = { n: 0, s: 0 }, stoneBearing = { n: 0, s: 0 };
  const stoneDrag = { n: 0, s: 0 };
  const uBearing = bearing(45, 12, u0), camBearing = bearing(28, 6, cam * u0);
  const chop = controls.chopping && u0 >= 0 ? camLoad((s.angle * upright + s.capYaw) * cam, camSpecs) : 0;
  let downstreamDrag = (camBearing + chop) * cam / meshEfficiency;
  for (const p of pairs) {
    // Effective empty-bed resistance of the open pair, fitted to the filmed working speed.
    // It belongs to the mechanical floor; only fed material goes in grindingJ.
    roll[p] = runners[p].rolling + (p === chalkPair ? chalkFit.emptyBedNmPerRadS2 * s.spindleRate[p] ** 2 : 0);
    grind[p] = controls.engaged[p] ? Math.max(0, controls.grindingNm?.[p] ?? 0) : 0;
    stoneBearing[p] = bearing(32, 12, s.spindleRate[p]);
    stoneDrag[p] = roll[p] + grind[p] + stoneBearing[p];
    if (controls.engaged[p]) {
      lowerI += stone ** 2 * runners[p].inertia;
      lowerMomentum += runners[p].inertia * s.spindleRate[p] * stone;
      downstreamDrag += stone * stoneDrag[p] / meshEfficiency;
    }
  }
  // Project angular momentum onto the newly engaged train before applying continuous torques.
  const inertia = rotorI + upright ** 2 * lowerI;
  const pickupRate = (rotorI * s.omega + upright * (lowerMomentum - lowerI * capRate)) / inertia;
  // A seated tooth takes an inelastic impulse if the cap, clutch or reversing wheel loads it.
  const w0 = atTooth ? Math.max(0, pickupRate) : pickupRate;
  // (a speed under 1e-12 rad/s is the projection's rounding, not an impact)
  const pawlJ = atTooth && pickupRate < -1e-12 ? inertia * pickupRate ** 2 / 2 : 0;
  const startU = upright * w0 + capRate;
  let windBearing = bearing(185, 65, w0);
  const brake = brakeNm(controls.brakeRope, w0 || aeroNm);
  const lowerDrag = (uBearing + downstreamDrag) / meshEfficiency;
  const solve = (windFriction: number) => frictionStep(w0 + aeroNm * dt / inertia,
    (windFriction + brake) * dt / inertia, upright * lowerDrag * dt / inertia, -capRate / upright);
  // Extra breakaway torque only while static. Once it slips, use kinetic friction from the first moving tick.
  if (Math.abs(w0) < 1e-12 && solve(windBearing + chalkFit.breakawayNm).speed === 0) windBearing += chalkFit.breakawayNm;
  const f = solve(windBearing);
  let pawlNm = 0;
  if (atTooth && w0 === 0 && f.speed < 0) {
    // Reverse static demand beyond the friction capacity passes to the tooth. At zero
    // rotor travel the pawl can support torque indefinitely without doing work.
    f.speed = 0;
    f.rotor = -1;
    f.lower = Math.sign(capRate) || -1;
    pawlNm = Math.max(0, upright * lowerDrag * f.lower - windBearing - brake - aeroNm);
  }
  const omega = f.speed;
  const u = upright * omega + capRate;
  const da = (w0 + omega) * dt / 2, du = upright * da + capRate * dt;
  const camA = (s.angle * upright + s.capYaw) * cam;
  const state: DriveState = { angle: s.angle + da, omega, capYaw: s.capYaw + capRate * dt, capRate,
    spindleAngle: { ...s.spindleAngle }, spindleRate: { ...s.spindleRate }, brakeHeatJ: s.brakeHeatJ,
    chisel: camSpecs.map((c, i) => moveChisel(s.chisel[i], c, camA, camA + du * cam, dt, controls.chopping && du >= 0)) };
  const work: StepWork = { windJ: aeroNm * da, windingJ: 0, bearingsJ: windBearing * f.rotor * da +
    (uBearing + camBearing * cam) * f.lower * du, meshJ: 0, rollingJ: 0, grindingJ: 0,
    choppingJ: chop * cam * f.lower * du, brakeJ: brake * f.rotor * da, clutchJ: 0, pawlJ };
  const reading = (speed: number, torque: number): ShaftReading => ({ omega: speed, torqueNm: torque, powerW: speed * torque });
  const accelU = (u - startU) / dt;
  const shafts: Record<Shaft, ShaftReading> = {
    windshaft: reading(omega, aeroNm),
    "upright-shaft": reading(u, lowerI * accelU + (uBearing + downstreamDrag) * f.lower),
    camshaft: reading(cam * u, camI * cam * accelU + (camBearing + chop) * f.lower),
    "spindle-n": reading(0, 0), "spindle-s": reading(0, 0),
  };
  const meshPremium = 1 / meshEfficiency - 1;
  work.meshJ = ((uBearing + downstreamDrag) + cam * (camBearing + chop)) * meshPremium * f.lower * du;
  const spindleTravel = { n: 0, s: 0 };
  for (const p of pairs) {
    const engaged = controls.engaged[p], before = s.spindleRate[p];
    const speed = engaged ? stone * u : Math.sign(before) * Math.max(0, Math.abs(before) - stoneDrag[p] * dt / runners[p].inertia);
    const sense = engaged ? f.lower : clampSign((before - speed) * runners[p].inertia / (dt * stoneDrag[p]));
    const travel = engaged ? stone * du : (before + speed) * dt / 2;
    state.spindleRate[p] = speed;
    state.spindleAngle[p] += travel;
    spindleTravel[p] = travel;
    work.rollingJ += roll[p] * sense * travel;
    work.grindingJ += grind[p] * sense * travel;
    work.bearingsJ += stoneBearing[p] * sense * travel;
    if (engaged) {
      shafts[`spindle-${p}`] = reading(speed, runners[p].inertia * stone * accelU + stoneDrag[p] * sense);
      work.meshJ += stoneDrag[p] * meshPremium * sense * travel;
    } else shafts[`spindle-${p}`] = reading(speed, 0);
  }
  // Clutch pickup is inelastic. Impose the new cap rate separately from the clutch loss, so manual winding
  // has its own input work, including the constraint impulse when the commanded winding speed changes.
  let pickupMomentum = 0, pickupEnergy = 0;
  for (const p of pairs) if (controls.engaged[p]) {
    const mismatch = s.spindleRate[p] - stone * u0;
    pickupMomentum += runners[p].inertia * stone * mismatch;
    pickupEnergy += runners[p].inertia * mismatch ** 2 / 2;
  }
  work.clutchJ = Math.max(0, pickupEnergy - (upright * pickupMomentum) ** 2 / (2 * inertia));
  const projectedK = (rotorI * w0 ** 2 + lowerI * startU ** 2) / 2 +
    pairs.reduce((sum, p) => sum + (controls.engaged[p] ? 0 : runners[p].inertia * s.spindleRate[p] ** 2 / 2), 0);
  work.windingJ = (capRate !== 0 || s.capRate !== 0)
    ? projectedK - kineticJ(s) + work.clutchJ + pawlJ + capRate * dt * (lowerI * accelU + lowerDrag * f.lower) : 0;
  state.brakeHeatJ = Math.max(0, s.brakeHeatJ * Math.exp(-dt / 900) + work.brakeJ);
  const capReactionNm = (lowerI * u - lowerMomentum) / dt + lowerDrag * f.lower;
  return { state, work, shafts, spindleTravel, capReactionNm, pawlNm };
}

/** Apply the pal at the last passed brake-wheel tooth. Resolve rollback and impact at their actual times. */
export function stepDrive(s: DriveState, controls: DriveControls, aeroNm: number, dt: number, capRate = 0,
  camSpecs: readonly ChiselSpec[] = chisels) {
  const solve = (state: DriveState, duration: number, atTooth: boolean) =>
    mechanicalStep(state, controls, aeroNm, duration, capRate, camSpecs, atTooth);
  if (!controls.pawl) return solve(s, dt, false);
  const tooth = Math.floor(s.angle / toothPitch + 1e-12) * toothPitch;
  const free = solve(s, dt, Math.abs(s.angle - tooth) < 1e-12 && s.omega <= 0);
  if (free.state.angle >= tooth - 1e-13) return free;
  // Contact lies within this step. The first part travels freely through the clearance.
  let lo = 0, hi = dt;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    if (solve(s, mid, false).state.angle < tooth) hi = mid;
    else lo = mid;
  }
  // A stationary shaft can also be pushed directly against the tooth by a clutch change.
  if (lo === 0) return solve(s, dt, true);
  const first = solve(s, lo, false);
  first.state.angle = tooth;
  const last = solve(first.state, dt - lo, true);
  for (const key of Object.keys(first.work) as (keyof StepWork)[]) last.work[key] += first.work[key];
  for (const p of pairs) last.spindleTravel[p] += first.spindleTravel[p];
  last.capReactionNm = (lo * first.capReactionNm + (dt - lo) * last.capReactionNm) / dt;
  return last;
}
