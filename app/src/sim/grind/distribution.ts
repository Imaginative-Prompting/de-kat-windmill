import { powderColour } from "./materials.ts";
import type { GrindMaterial, Srgb } from "./materials.ts";

/** Each entry is the representative sieve diameter, in ascending order. */
export const classCount = 24;
export const diametersM: readonly number[] = Object.freeze(Array.from({ length: classCount },
  (_, i) => 2e-6 * 10 ** (4 * i / (classCount - 1))));

export function feedClass(sizeM: number) {
  if (!(sizeM > 0) || !Number.isFinite(sizeM)) throw new RangeError("feed diameter must be positive and finite");
  const index = (classCount - 1) * Math.log10(sizeM / diametersM[0]) / 4;
  return Math.max(0, Math.min(classCount - 1, Math.round(index)));
}

export function massKg(bins: Float64Array) {
  let sum = 0;
  for (const kg of bins) sum += kg;
  return sum;
}

export function passingKg(bins: Float64Array, meshM: number) {
  if (!(meshM > 0) || !Number.isFinite(meshM)) throw new RangeError("mesh must be positive and finite");
  let kg = 0;
  for (let i = 0; i < classCount && diametersM[i] <= meshM; i++) kg += bins[i];
  return kg;
}

/** Vogel & Peukert (2003), Eq. 13. xWmin is x times the size-dependent Wmin. */
export function breakageProbability(sizeM: number, specificJkg: number, material: GrindMaterial) {
  return -Math.expm1(-material.fMat * Math.max(0, sizeM * specificJkg - material.xWmin));
}

// Cumulative fragment mass finer than x scales as x^q. q=1 is an estimated
// broad brittle-fracture spectrum. The unresolved lower tail enters the finest bin.
const childRatio = diametersM[0] / diametersM[1];

/** Apply exactly one event, in expected mass. Fragments wait for a later pass before they can break again. */
export function stressEvent(bins: Float64Array, specificJkg: number, material: GrindMaterial, coveredFraction = 1) {
  let finerTailKg = 0, brokenKg = 0;
  for (let i = classCount - 1; i > 0; i--) {
    const broken = bins[i] * coveredFraction * breakageProbability(diametersM[i], specificJkg, material);
    bins[i] = (bins[i] - broken) + finerTailKg * (1 - childRatio);
    finerTailKg = finerTailKg * childRatio + broken;
    brokenKg += broken;
  }
  bins[0] += finerTailKg;
  return brokenKg;
}

/** Mass-weighted linear-light appearance of the dry size blend (visual estimate). */
export function blendColour(bins: Float64Array, material: GrindMaterial): Srgb | null {
  const kg = massKg(bins);
  if (kg === 0) return null;
  const light = [0, 0, 0];
  for (let i = 0; i < classCount; i++) {
    if (!bins[i]) continue;
    const rgb = powderColour(material.colour, diametersM[i]);
    for (let c = 0; c < 3; c++) {
      const s = rgb[c] / 255;
      light[c] += (s <= .04045 ? s / 12.92 : ((s + .055) / 1.055) ** 2.4) * bins[i] / kg;
    }
  }
  const encode = (v: number) => Math.round(255 * (v <= .0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - .055));
  return [encode(light[0]), encode(light[1]), encode(light[2])];
}
