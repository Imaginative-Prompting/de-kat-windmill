// Project coordinates: x east, y north, z metres above ground. Direction is the compass bearing wind comes FROM.
import model from "../../../blender/dimensions.json" with { type: "json" };

export interface WindSample {
  east: number; north: number; speed: number; fromDeg: number;
}
export interface WindSource {
  sample(t: number, x: number, y: number, z: number): WindSample;
}
export interface Gust { start: number; duration: number; deltaMps: number }
export interface WindOptions {
  speed10: number; fromDeg: number; seed?: number; roughnessM?: number;
  /** Multiplier on longitudinal turbulence intensity. Zero disables the spectrum. */
  turbulence?: number;
  meanderDeg?: number;
  /** Leave undefined for seeded gusts. An empty list gives no events. */
  gusts?: readonly Gust[];
  shadow?: boolean;
}
const tau = 2 * Math.PI;
const d = model.dims;
const hubOffset = d["windshaft.hub_x"].value;
const bodyTop = d["cap.curb_z"].value;
const bodyBase = d["octagon.base_flat_r"].value;
const bodyCrown = d["cap.radius"].value;
const period = 1024, sampleHz = 16, tableSize = period * sampleHz;
const radians = Math.PI / 180;

export function seedFraction(i: number) {
  i = Math.imul(i ^ i >>> 16, 0x21f0aaad);
  i = Math.imul(i ^ i >>> 15, 0x735a2d97);
  return ((i ^ i >>> 15) >>> 0) / 4294967296;
}
export function intensity(speed10: number) {
  return Math.min(0.28, 0.12 * (0.75 + 5.6 / Math.max(0.5, speed10)));
}
export function logProfile(z: number, roughnessM = 0.03) {
  return Math.log(Math.max(z, roughnessM) / roughnessM) / Math.log(10 / roughnessM);
}

export function kaimalSeries(seed: number, speed: number) {
  // Integrate the one-sided Kaimal PSD across log-spaced bins using its analytic cumulative variance.
  // Integer harmonics make a continuous periodic lookup table. Scale the finite band to unit variance.
  const modes = new Map<number, number>();
  const timeScale = 70 / Math.max(0.5, speed);
  const tail = (f: number) => (1 + 6 * timeScale * f) ** (-2/3);
  let lo = 0;
  for (let k = 0; k < 64; k++) {
    const hi = Math.exp(Math.log(1 / period) + k / 63 * Math.log(4 * period));
    const harmonic = Math.max(1, Math.round((hi + lo) / 2 * period));
    modes.set(harmonic, (modes.get(harmonic) ?? 0) + tail(lo) - tail(hi));
    lo = hi;
  }
  const tab = new Float32Array(tableSize);
  for (const [h, mass] of modes) {
    const phase = tau * seedFraction(seed + h);
    const amp = Math.sqrt(2 * mass / (1 - tail(lo)));
    const step = h * tau / tableSize;
    for (let i = 0; i < tableSize; i++) tab[i] += amp * Math.cos(step * i + phase);
  }
  return (seconds: number) => {
    const p = seconds * sampleHz, i = Math.floor(p), f = p - i;
    const a = tab[i & (tableSize - 1)], b = tab[(i + 1) & (tableSize - 1)];
    return a + f * (b - a);
  };
}

function pulse(t: number, gust: Gust) {
  const u = (t - gust.start) / gust.duration;
  return u > 0 && u < 1 ? gust.deltaMps * Math.sin(Math.PI * u) ** 2 : 0;
}

/** Local blockage near the octagon: the deficit moves across the rotor as sails pass the body. */
export function bodyShadow(atWind: number, across: number, z: number) {
  const width = bodyBase + (bodyCrown - bodyBase) * Math.min(1, Math.max(0, z / bodyTop));
  const below = Math.min(1, Math.max(0, (bodyTop + 0.75 - z) / 1.5));
  return 1 - 0.24 * below * Math.exp(-0.5 * ((across / (0.7 * width)) ** 2 +
    ((Math.abs(atWind) - hubOffset) / (1.25 * width)) ** 2));
}

export function createWind(options: WindOptions): WindSource {
  const { speed10, fromDeg, seed = 1, turbulence = 1, roughnessM = 0.03, meanderDeg = 4, gusts } = options;
  if (![speed10, fromDeg, seed, turbulence, roughnessM, meanderDeg].every(Number.isFinite) ||
      speed10 < 0 || turbulence < 0 || roughnessM <= 0 || roughnessM >= 10) throw new RangeError("invalid wind settings");
  if (gusts?.some(g => ![g.start, g.duration, g.deltaMps].every(Number.isFinite) || g.duration <= 0)) {
    throw new RangeError("gusts require a positive duration and finite start and speed change");
  }
  const useShadow = options.shadow ?? true;
  const series = turbulence > 0 && speed10 > 0 ? kaimalSeries(seed, speed10) : null;
  const sigma = intensity(speed10) * turbulence;
  const ux = Math.sin(fromDeg * radians), uy = Math.cos(fromDeg * radians);
  const phaseA = tau * seedFraction(seed + 911), phaseB = tau * seedFraction(seed - 297);
  function gustAt(t: number) {
    if (gusts) return gusts.reduce((sum, g) => sum + pulse(t, g), 0);
    const cell = Math.floor(t / 90), index = seed + 7 * cell;
    return pulse(t, { start: 90 * cell + 8 + 40 * seedFraction(index), duration: 10 + 18 * seedFraction(index + 1),
      deltaMps: speed10 * (0.12 + 0.28 * seedFraction(index + 2)) });
  }
  return { sample(t, x, y, z) {
    const along = ux * x + uy * y, across = -uy * x + ux * y;
    const advected = t + along / Math.max(0.5, speed10);
    // Frozen turbulence advects downwind. Inclined wavefronts introduce lateral/vertical variation.
    const perturbed = series ? series(advected + (0.35 * across + 0.18 * (z - 10)) / Math.max(0.5, speed10)) : 0;
    const speed = Math.max(0, speed10 * (1 + sigma * perturbed) + gustAt(advected)) *
      logProfile(z, roughnessM) * (useShadow ? bodyShadow(along, across, z) : 1);
    const heading = fromDeg + meanderDeg * (0.65 * Math.sin(tau * advected / 151 + phaseA) +
      0.35 * Math.sin(tau * advected / 67 + phaseB));
    return { east: -speed * Math.sin(heading * radians), north: -speed * Math.cos(heading * radians),
      speed, fromDeg: ((heading % 360) + 360) % 360 };
  } };
}
