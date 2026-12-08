import type { Cloth } from "../sails.ts";
import type { ReferenceWind } from "../weather.ts";

const wrap = (deg: number) => (deg % 360 + 360) % 360;
export const turn = (from: number, to: number) => wrap(to - from + 180) - 180;
export const clothSteps = ["vol", "duikertje", "lange halve", "halve", "hoge lijn", "stormeindje"] as const;
// Estimated cloth bands for this model, using the mill's real settings from full to most reefed.
const reefAt = [0, 6.8, 8.3, 10.1, 11.5, 12.8];

export function clothForWind(speed10: number): typeof clothSteps[number] {
  if (!Number.isFinite(speed10) || speed10 < 0) throw new RangeError("invalid wind speed");
  return clothSteps[reefAt.findLastIndex(threshold => speed10 >= threshold)];
}

export function desiredLoad(speed10: number): "sheltered" | "loose" | "chalk" | "all-in" | "storm" {
  if (speed10 < .5) return "sheltered";
  if (speed10 < 3.1) return "loose";
  if (speed10 < 8) return "chalk";
  return speed10 < 13.9 ? "all-in" : "storm";
}

export function reefIndex(cloth: Cloth) {
  return cloth === "bare" ? clothSteps.length : clothSteps.indexOf(cloth);
}

/** For a forecast shift, the bisector remains on the windward side of both bearings. */
export function windTarget(from: number, future: readonly ReferenceWind[]) {
  const nextTurn = future.map(w => turn(from, w.fromDeg)).find(d => Math.abs(d) >= 45) ?? 0;
  return { headingDeg: wrap(from + nextTurn / 2), bigTurn: Math.abs(nextTurn) >= 90 };
}
