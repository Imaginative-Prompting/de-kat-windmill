import type { Frame } from "../bridge/protocol.ts";

export const signals = ["rpm", "wind", "tsr", "power", "output"] as const;
export type Signal = typeof signals[number];
export type Reading = Record<Signal, number> & { timeS: number; fineKg: number };

/** One point every quarter simulated second. Count passing + collected fines so sieving cannot spike production. */
export class Readings {
  readonly points: Reading[] = [];
  append(frame: Frame) {
    const { timeS, rpm, hubWind, tipSpeedRatio, shafts } = frame.mill;
    const last = this.points.at(-1);
    if (last && timeS - last.timeS < .25 - 1e-8) return false;
    const fineKg = Object.values(frame.beds).reduce((kg, bed) => kg + bed.passingKg + bed.baggedKg, 0);
    while (this.points.length && this.points[0].timeS < timeS - 60 - 1e-8) this.points.shift();
    const base = this.points[0];
    const output = base && timeS > base.timeS ? 3600 * (fineKg - base.fineKg) / (timeS - base.timeS) : 0;
    this.points.push({ rpm, timeS, fineKg, wind: hubWind.speed, tsr: tipSpeedRatio, power: shafts.windshaft.powerW / 1000, output });
    return true;
  }
}

export function cumulativePercent(bins: Float64Array) {
  const kg = bins.reduce((a, b) => a + b, 0);
  if (!kg) return [];
  let total = 0;
  return Array.from(bins, b => 100 * (total += b) / kg);
}
