// Shared SI geometry and motion conventions for the simulation and its consumers.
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

/** Compass bearing (deg, 0 = north, 90 = east) the sails face → cap yaw (rad, about +Y up, 0 = sails east). */
export function headingToYaw(headingDeg: number): number {
  return ((90 - headingDeg) * Math.PI) / 180;
}

export function yawToHeading(yaw: number): number {
  return mod(90 - (yaw * 180) / Math.PI, 360);
}

export function mod(a: number, n: number): number {
  return ((a % n) + n) % n;
}

export function wrapPi(a: number): number {
  return mod(a + Math.PI, TAU) - Math.PI;
}
