// The drive train's kinematics: one rotor angle drives every shaft through spec/drive.json's tooth counts.
// Plain TypeScript, no three.js, no DOM: tested by drive.test.ts with `node --test`.
//
// Conventions (docs/contract.md, spec/drive.json):
// - every angle is in radians about the node's own spin axis (glTF local +Y, which is Blender's local Z);
// - a positive angle is the real turning direction, so every ratio here is positive and nothing is ever flipped;
// - every angle starts at 0 from the model's rest pose, where all the teeth already interleave.

export interface WheelSpec {
  nl: string;
  en: string;
  teeth: number;
  tooth_kind: string;
  shaft: string;
}

export interface ShaftSpec {
  nl: string;
  carries: string[];
  ratio_to_sails: number;
  derivation?: string;
}

export interface DriveSpec {
  input_shaft: string;
  shafts: Record<string, ShaftSpec>;
  wheels: Record<string, WheelSpec>;
  meshes: [string, string][];
}

/** Each shaft's turns per turn of the input shaft, worked out from the teeth along the meshes (never read from the spec's own ratios). */
export function shaftRatios(spec: DriveSpec): Map<string, number> {
  const ratios = new Map<string, number>([[spec.input_shaft, 1]]);
  // A mesh passes teeth at the same rate on both sides: turns_a * teeth_a = turns_b * teeth_b.
  let grew = true;
  while (grew) {
    grew = false;
    for (const [a, b] of spec.meshes) {
      const wa = spec.wheels[a];
      const wb = spec.wheels[b];
      if (!wa || !wb) throw new Error(`mesh ${a}–${b}: wheel missing from spec.wheels`);
      const ra = ratios.get(wa.shaft);
      const rb = ratios.get(wb.shaft);
      if (ra !== undefined && rb === undefined) {
        ratios.set(wb.shaft, (ra * wa.teeth) / wb.teeth);
        grew = true;
      } else if (rb !== undefined && ra === undefined) {
        ratios.set(wa.shaft, (rb * wb.teeth) / wa.teeth);
        grew = true;
      } else if (ra !== undefined && rb !== undefined) {
        const err = Math.abs(ra * wa.teeth - rb * wb.teeth);
        if (err > 1e-9) throw new Error(`mesh ${a}–${b} disagrees with another path through the train (${ra * wa.teeth} vs ${rb * wb.teeth})`);
      }
    }
  }
  for (const shaft of Object.keys(spec.shafts)) {
    if (!ratios.has(shaft)) throw new Error(`shaft ${shaft} isn't connected to ${spec.input_shaft} by any mesh`);
  }
  return ratios;
}

/** Checks the teeth-derived ratios against the spec's own `ratio_to_sails`; returns the mismatches (empty when all agree). */
export function ratioMismatches(spec: DriveSpec, tolerance = 1e-6): string[] {
  const derived = shaftRatios(spec);
  const out: string[] = [];
  for (const [shaft, s] of Object.entries(spec.shafts)) {
    const r = derived.get(shaft)!;
    if (Math.abs(r - s.ratio_to_sails) > tolerance) out.push(`${shaft}: teeth give ${r}, spec says ${s.ratio_to_sails}`);
  }
  return out;
}

/** The kapperij's chisels: lifted by cams on the camshaft, dropped in free fall (spec/drive.json derived_motion.chisels). */
export interface ChiselSpec {
  id: string;
  /** Lifts per camshaft revolution. */
  camsPerRev: number;
  /** Height of one lift, metres. */
  liftM: number;
  /** Camshaft angle (rad) where this chisel's first cam starts to lift it. */
  phase: number;
  /** Share of one cam period during which the cam lifts (the rest of the period the chisel is free). */
  liftShare: number;
  /**
   * If set, the cam's profile is a radius: height = camRadiusM · sin(φ) for φ (rad) into the lift window (the model build,
   * grey v1 extras `cam_radius_m`, `lift_profile`). If not, an involute cam: height rises linearly to liftM.
   */
  camRadiusM?: number;
}

export interface RunnerSpec {
  id: string;
  spindle: string;
  trackRadiusM: number;
  runnerRadiusM: number;
}

export interface ChiselState {
  /** Height above rest, metres. */
  height: number;
  /** Sim time (s) of the last release from the cam, or null if it hasn't been released since the start. */
  releasedAt: number | null;
  /** Sim time (s) of the last strike (the chisel landing), or null. */
  struckAt: number | null;
  /** Strikes since the start (for sound and grinding later). */
  strikes: number;
}

export const G = 9.81;
const TAU = Math.PI * 2;

/** Cam surface height under the chisel's tappet at camshaft angle `phi`. Involute cams lift at a constant rate per angle. */
export function camLift(c: ChiselSpec, phi: number): number {
  const period = TAU / c.camsPerRev;
  const u = mod(phi - c.phase, period);
  const window = c.liftShare * period;
  if (u >= window) return 0;
  return c.camRadiusM !== undefined ? c.camRadiusM * Math.sin(u) : (c.liftM * u) / window;
}

/** Height at which the cam lets the chisel go (the top of the lift). */
export function releaseHeight(c: ChiselSpec): number {
  const window = (c.liftShare * TAU) / c.camsPerRev;
  return c.camRadiusM !== undefined ? c.camRadiusM * Math.sin(window) : c.liftM;
}

/** The camshaft angles in (a, b] at which this chisel's cam lets go (the top of each lift). */
export function releasesBetween(c: ChiselSpec, a: number, b: number): number[] {
  if (!(b > a)) return [];
  const period = TAU / c.camsPerRev;
  const first = c.phase + c.liftShare * period;
  // The smallest release angle r = first + k*period with r > a.
  let k = Math.floor((a - first) / period) + 1;
  const out: number[] = [];
  for (let r = first + k * period; r <= b; r = first + ++k * period) out.push(r);
  return out;
}

export interface DriveOptions {
  runners?: RunnerSpec[];
  chisels?: ChiselSpec[];
  /** Seconds for the rotor to close most of the gap to a new target rpm (a stand-in for inertia until the sim lands). */
  spinUpSeconds?: number;
  /** Degrees per second the cap turns towards a new heading. */
  capDegPerSecond?: number;
}

/** Compass bearing (deg, 0 = north, 90 = east) the sails face → cap yaw (rad, about +Y up, 0 = sails east). */
export function headingToYaw(headingDeg: number): number {
  return ((90 - headingDeg) * Math.PI) / 180;
}

export function yawToHeading(yaw: number): number {
  return mod(90 - (yaw * 180) / Math.PI, 360);
}

/**
 * The running mill's motion state. `step(dt)` advances it by real time; every output is a function of the integrated
 * rotor angle and the cap yaw, so frame rate never changes the motion.
 */
export class Drive {
  readonly spec: DriveSpec;
  readonly ratios: Map<string, number>;
  readonly runners: RunnerSpec[];
  readonly chisels: ChiselSpec[];
  readonly chiselState = new Map<string, ChiselState>();
  /** Sim time, seconds. */
  time = 0;
  /** The input shaft's (sails') angle, rad, positive the real way. */
  sailAngle = 0;
  /** Sails' angular velocity, rad/s. */
  sailRate = 0;
  /** Target sail speed, rpm. */
  targetRpm = 0;
  /** Cap yaw, rad about world +Y (0 = sails face east). */
  capYaw = 0;
  /** Target cap yaw, rad. */
  targetCapYaw = 0;
  /** The cap's yaw in the model's rest pose (where every angle is 0 and the teeth interleave), rad. */
  capRestYaw = 0;
  /**
   * How the upright shaft's spin axis lines up with the cap's yaw axis: +1 if both point the same way (both up), −1 if
   * opposite. When the cap turns, it carries the brake wheel round the wallower, which turns the whole upright shaft
   * with it; this sign says which way that is in the shaft's own angle. Set from the model's axes on load.
   */
  capToUpright = 1;
  private spinUp: number;
  private capRate: number;

  constructor(spec: DriveSpec, opts: DriveOptions = {}) {
    this.spec = spec;
    this.ratios = shaftRatios(spec);
    this.runners = opts.runners ?? [];
    this.chisels = opts.chisels ?? [];
    this.spinUp = opts.spinUpSeconds ?? 2.5;
    this.capRate = ((opts.capDegPerSecond ?? 12) * Math.PI) / 180;
    for (const c of this.chisels) this.chiselState.set(c.id, { height: camLift(c, 0), releasedAt: null, struckAt: null, strikes: 0 });
  }

  get rpm(): number {
    return (this.sailRate * 60) / TAU;
  }

  setTargetRpm(rpm: number): void {
    this.targetRpm = Math.max(0, rpm);
  }

  /** Puts the cap at its rest yaw with no motion (on load). */
  setRestYaw(yaw: number): void {
    this.capRestYaw = this.capYaw = this.targetCapYaw = yaw;
  }

  setHeading(headingDeg: number): void {
    // Take the short way round from where the cap is now.
    const want = headingToYaw(headingDeg);
    this.targetCapYaw = this.capYaw + wrapPi(want - this.capYaw);
  }

  /** Advance by `dt` seconds of real time. */
  step(dt: number): void {
    if (!(dt > 0)) return;
    const t0 = this.time;
    const camBefore = this.shaftAngle("camshaft");
    // Rotor speed eases to the target: exact exponential approach, so any split of dt gives the same result.
    const target = (this.targetRpm * TAU) / 60;
    const k = Math.exp(-dt / (this.spinUp / 3));
    const w0 = this.sailRate;
    this.sailRate = target + (w0 - target) * k;
    // Integral of the exponential approach over dt.
    this.sailAngle += target * dt + (w0 - target) * (this.spinUp / 3) * (1 - k);
    // Cap: constant-rate slew to its target.
    const gap = this.targetCapYaw - this.capYaw;
    const move = Math.sign(gap) * Math.min(Math.abs(gap), this.capRate * dt);
    this.capYaw += move;
    this.time = t0 + dt;
    if (this.chisels.length) this.stepChisels(t0, camBefore, this.shaftAngle("camshaft"));
  }

  /** A shaft's angle (rad) from rest about its own axis. The upright train also turns with the cap (see capToUpright). */
  shaftAngle(shaft: string): number {
    const r = this.ratios.get(shaft);
    if (r === undefined) throw new Error(`unknown shaft ${shaft}`);
    return this.sailAngle * r + this.capCarry(shaft);
  }

  /** Every shaft's angle, rad. */
  angles(): Map<string, number> {
    const out = new Map<string, number>();
    for (const shaft of this.ratios.keys()) out.set(shaft, this.shaftAngle(shaft));
    return out;
  }

  /** A runner's spin about its own axle: it rolls, so spin = spindle angle × track radius / runner radius. */
  runnerAngle(r: RunnerSpec): number {
    return (this.shaftAngle(r.spindle) * r.trackRadiusM) / r.runnerRadiusM;
  }

  chiselHeight(id: string): number {
    return this.chiselState.get(id)?.height ?? 0;
  }

  // Turning the cap carries the brake wheel round the wallower, so everything below the wallower turns with the cap's
  // yaw. Downstream shafts turn by that amount times their ratio to the upright shaft.
  private capCarry(shaft: string): number {
    if (shaft === this.spec.input_shaft) return 0;
    const upright = this.ratios.get("upright-shaft");
    const r = this.ratios.get(shaft);
    if (upright === undefined || r === undefined) return 0;
    return this.capToUpright * (this.capYaw - this.capRestYaw) * (r / upright);
  }

  private stepChisels(t0: number, phiA: number, phiB: number): void {
    const t1 = this.time;
    for (const c of this.chisels) {
      const s = this.chiselState.get(c.id)!;
      // Releases in this step: the cam's tip passes the tappet. Time of release by linear interpolation in angle.
      for (const r of releasesBetween(c, phiA, phiB)) {
        s.releasedAt = t0 + ((t1 - t0) * (r - phiA)) / (phiB - phiA);
      }
      const cam = camLift(c, phiB);
      const top = releaseHeight(c);
      let fall = 0;
      if (s.releasedAt !== null) {
        const tf = t1 - s.releasedAt;
        fall = top - 0.5 * G * tf * tf;
        const impact = s.releasedAt + Math.sqrt((2 * top) / G);
        if (fall <= 0 && (s.struckAt === null || s.struckAt < s.releasedAt)) {
          s.struckAt = impact;
          s.strikes += 1;
        }
        if (fall < 0) fall = 0;
      }
      // The chisel rests on whichever is higher: the cam under its tappet, or where its free fall has got to.
      s.height = Math.max(cam, fall);
    }
  }
}

export function mod(a: number, n: number): number {
  return ((a % n) + n) % n;
}

export function wrapPi(a: number): number {
  return mod(a + Math.PI, TAU) - Math.PI;
}
