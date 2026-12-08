// The clear sky as the air makes it (release 14): sunlight scattered by molecules (Rayleigh), haze (Mie) and absorbed by
// ozone, over a round earth. Computed on the CPU into a small table (azimuth from the sun × elevation) whenever the time
// changes, so the dome pays one texture read per pixel on a phone. Ozone is what keeps the sky blue after sunset.
// All results are per unit of sunlight outside the atmosphere (white): multiply by the sun's illuminance.
// Pure: no three.js, no DOM (atmosphere.test.ts).

export type Rgb = [number, number, number];

const GROUND = 6_360_000, TOP = 6_460_000;
const RAYLEIGH: Rgb = [5.802e-6, 13.558e-6, 33.1e-6];
const MIE_SCATTER = 3.996e-6, MIE_ABSORB = 4.4e-6, MIE_G = 0.8;
const OZONE: Rgb = [0.65e-6, 1.881e-6, 0.085e-6];
const H_RAYLEIGH = 8000, H_MIE = 1200;
/** The eye's height (m): above the ground's rounding, below anything that changes the sky. */
const EYE = 200;

/** The sky table's size: azimuth from the sun's 0..180° across, elevation −90..90° up (denser at the horizon). */
export const SKY_W = 48, SKY_H = 96;

const densities = (h: number): [number, number, number] =>
  [Math.exp(-h / H_RAYLEIGH), Math.exp(-h / H_MIE), Math.max(0, 1 - Math.abs(h - 25_000) / 15_000)];

/** How far along a ray from radius r, at cosine mu from the zenith, the air ends: the top, or the ground (hit: true). */
function reach(r: number, mu: number): { d: number; hit: boolean } {
  const b = r * mu, ground = b * b - r * r + GROUND * GROUND;
  if (mu < 0 && ground >= 0) return { d: -b - Math.sqrt(ground), hit: true };
  return { d: -b + Math.sqrt(Math.max(0, b * b - r * r + TOP * TOP)), hit: false };
}

/** The share of light that gets from space to radius r along cosine mu (zero if the earth is in the way). */
function transmit(r: number, mu: number, steps = 40): Rgb {
  const { d, hit } = reach(r, mu);
  if (hit) return [0, 0, 0];
  let od0 = 0, od1 = 0, od2 = 0, prev = 0;
  for (let i = 1; i <= steps; i++) {
    const s = d * (i / steps) ** 2, ds = s - prev, mid = (s + prev) / 2;
    prev = s;
    const h = Math.sqrt(r * r + mid * mid + 2 * r * mid * mu) - GROUND;
    const [a, b, c] = densities(h);
    od0 += a * ds; od1 += b * ds; od2 += c * ds;
  }
  const mie = (MIE_SCATTER + MIE_ABSORB) * od1;
  return [0, 1, 2].map((k) => Math.exp(-(RAYLEIGH[k] * od0 + mie + OZONE[k] * od2))) as Rgb;
}

const LUT_H = 24, LUT_MU = 96;
let lut: Float32Array | null = null;
/** transmit() from a table: heights spaced by their square root, cosines by their sign-square root (dense at the horizon). */
function transmitAt(h: number, mu: number, out: Rgb): Rgb {
  if (!lut) {
    lut = new Float32Array(LUT_H * LUT_MU * 3);
    for (let j = 0; j < LUT_H; j++) {
      const r = GROUND + (TOP - GROUND) * (j / (LUT_H - 1)) ** 2 + 1;
      for (let i = 0; i < LUT_MU; i++) {
        const t = (i / (LUT_MU - 1)) * 2 - 1;
        lut.set(transmit(r, t * Math.abs(t), 32), (j * LUT_MU + i) * 3);
      }
    }
  }
  const y = Math.sqrt(Math.min(1, Math.max(0, h / (TOP - GROUND)))) * (LUT_H - 1);
  const x = ((Math.sign(mu) * Math.sqrt(Math.min(1, Math.abs(mu))) + 1) / 2) * (LUT_MU - 1);
  const x0 = Math.min(LUT_MU - 2, Math.floor(x)), y0 = Math.min(LUT_H - 2, Math.floor(y)), fx = x - x0, fy = y - y0;
  for (let k = 0; k < 3; k++) {
    const a = lut[(y0 * LUT_MU + x0) * 3 + k], b = lut[(y0 * LUT_MU + x0 + 1) * 3 + k];
    const c = lut[((y0 + 1) * LUT_MU + x0) * 3 + k], d = lut[((y0 + 1) * LUT_MU + x0 + 1) * 3 + k];
    out[k] = (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
  }
  return out;
}

/** The sun's light at the ground, per channel, at an elevation in degrees (0 once it is below the horizon). */
export function sunThrough(elevationDeg: number): Rgb {
  // The disc is half a degree across: it fades out over that, not at a point.
  const up = Math.min(1, Math.max(0, (elevationDeg + 0.5) / 1));
  const t = transmit(GROUND + EYE, Math.sin((Math.max(0, elevationDeg) * Math.PI) / 180));
  return [t[0] * up, t[1] * up, t[2] * up];
}

/** The sky's light towards (elevation, azimuth from the sun) in radians, with the sun at sunEl radians. */
export function skyRadiance(el: number, dAz: number, sunEl: number, steps = 28): Rgb {
  const r = GROUND + EYE, mu = Math.sin(el);
  const { d, hit } = reach(r, mu);
  const ce = Math.cos(el), se = Math.sin(el);
  const sx = Math.cos(sunEl), sy = Math.sin(sunEl);
  const dx = ce * Math.cos(dAz), dy = se, dz = ce * Math.sin(dAz);
  const cos = dx * sx + dy * sy;
  const pr = (3 / (16 * Math.PI)) * (1 + cos * cos);
  const pm = ((3 / (8 * Math.PI)) * (1 - MIE_G * MIE_G) * (1 + cos * cos)) / ((2 + MIE_G * MIE_G) * (1 + MIE_G * MIE_G - 2 * MIE_G * cos) ** 1.5);
  const out: Rgb = [0, 0, 0], through: Rgb = [1, 1, 1], t: Rgb = [0, 0, 0], soft: Rgb = [0, 0, 0];
  let prev = 0;
  for (let i = 1; i <= steps; i++) {
    const s = d * (i / steps) ** 2, ds = s - prev, mid = (s + prev) / 2;
    prev = s;
    const px = dx * mid, py = r + dy * mid, pz = dz * mid;
    const rr = Math.hypot(px, py, pz), h = rr - GROUND;
    const muSun = (px * sx + py * sy) / rr;
    const [a, b, c] = densities(h);
    transmitAt(h, muSun, t);
    // Light scattered more than once: roughly isotropic, and it reaches a little into the earth's shadow.
    transmitAt(h + 6000, muSun + 0.08, soft);
    for (let k = 0; k < 3; k++) {
      const ray = RAYLEIGH[k] * a, mie = MIE_SCATTER * b;
      const ext = ray + (MIE_SCATTER + MIE_ABSORB) * b + OZONE[k] * c;
      const step = Math.exp(-ext * ds);
      const gain = (ray * pr + mie * pm) * t[k] + (ray + mie) * soft[k] * 0.055;
      // The scattering over this step, with its own dimming integrated.
      out[k] += through[k] * gain * (ext > 1e-12 ? (1 - step) / ext : ds);
      through[k] *= step;
    }
  }
  if (hit) {
    // Below the horizon the dome shows the ground's light through the same air (only the mirror and the far edge see it).
    transmitAt(0, sy, t);
    for (let k = 0; k < 3; k++) out[k] += through[k] * t[k] * Math.max(0, sy) * (0.09 / Math.PI);
  }
  return out;
}

/** The table's elevation (radians) at row coordinate v in 0..1, and back. */
export const elevationAt = (v: number): number => { const t = v * 2 - 1; return t * Math.abs(t) * (Math.PI / 2); };
export const rowOf = (el: number): number => (Math.sign(el) * Math.sqrt(Math.min(1, Math.abs(el) / (Math.PI / 2))) + 1) / 2;

/** The table for a sun elevation (degrees): SKY_W × SKY_H × rgb, row 0 straight down. */
export function skyTable(sunElevationDeg: number): Float32Array {
  const sunEl = (sunElevationDeg * Math.PI) / 180, out = new Float32Array(SKY_W * SKY_H * 3);
  for (let j = 0; j < SKY_H; j++) {
    const el = elevationAt(j / (SKY_H - 1));
    for (let i = 0; i < SKY_W; i++) {
      // Azimuth spaced by its square: dense round the sun, where the glow is.
      const f = i / (SKY_W - 1);
      out.set(skyRadiance(el, f * f * Math.PI, sunEl), (j * SKY_W + i) * 3);
    }
  }
  return out;
}

/** The sky's light on flat ground, per channel: the table's upper half summed against the cosine. */
export function skyIrradiance(table: Float32Array): Rgb {
  const out: Rgb = [0, 0, 0];
  const nel = 24, naz = 24;
  for (let j = 0; j < nel; j++) {
    const el = ((j + 0.5) / nel) * (Math.PI / 2), w = Math.sin(el) * Math.cos(el) * (Math.PI / 2 / nel) * ((2 * Math.PI) / naz);
    for (let i = 0; i < naz; i++) {
      const az = ((i + 0.5) / naz) * Math.PI;
      const c = sampleTable(table, el, az);
      for (let k = 0; k < 3; k++) out[k] += c[k] * w;
    }
  }
  return out;
}

/** The table read as the dome's shader reads it (elevation, azimuth from the sun, radians). */
export function sampleTable(table: Float32Array, el: number, dAz: number): Rgb {
  const a = Math.min(Math.PI, Math.abs(((dAz + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI));
  const x = Math.sqrt(a / Math.PI) * (SKY_W - 1), y = rowOf(el) * (SKY_H - 1);
  const x0 = Math.min(SKY_W - 2, Math.floor(x)), y0 = Math.min(SKY_H - 2, Math.floor(y)), fx = x - x0, fy = y - y0;
  return [0, 1, 2].map((k) => {
    const at = (i: number, j: number) => table[(j * SKY_W + i) * 3 + k];
    return (at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx) * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy;
  }) as Rgb;
}
