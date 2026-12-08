// Numerical evidence is attached to individual facts: one model part can have a recorded tooth count
// and an estimated diameter. JSON locations use RFC 6901 pointers. An excerpt uses {n} for the value.
import dimensions from "../../../blender/dimensions.json" with { type: "json" };
import drive from "../../../spec/drive.json" with { type: "json" };

export const dimsFile = "blender/dimensions.json";
export const driveFile = "spec/drive.json";
export const researchFile = "docs/research.md";
export const modelFile = "blender/out/mill-grey.glb";
export type SourceFile = typeof dimsFile | typeof driveFile | typeof researchFile | typeof modelFile;
export interface Source { file: SourceFile; at: string; excerpt?: string }
export type Confidence = "record" | "measured" | "estimated";
export interface Fact {
  label: string;
  value: number;
  unit: string;
  confidence: Confidence;
  source: Source;
  rolling?: { spindle: Source; trackRadius: Source; diameter: Source };
  calculation?: "granite-disc-mass";
  note?: string;
}
type Dim = keyof typeof dimensions.dims;
type Wheel = keyof typeof drive.wheels;
type Shaft = keyof typeof drive.shafts;

export function dim(label: string, key: Dim, unit = "m", ...keys: (number | string)[]): Fact {
  const row = dimensions.dims[key];
  let value: unknown = row.value;
  for (const k of keys) {
    if (value === null || typeof value !== "object") throw new Error(`Missing dimension ${key}/${k}`);
    value = (value as Record<string, unknown>)[k];
  }
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`Expected numeric ${key}/${keys.join("/")}`);
  if (row.confidence !== "record" && row.confidence !== "measured" && row.confidence !== "estimated") {
    throw new Error(`Unknown confidence on ${key}`);
  }
  return { label, value, unit, confidence: row.confidence,
    source: { file: dimsFile, at: ["/dims", key, "value", ...keys].join("/") } };
}
export function teeth(id: Wheel): Fact {
  const stave = id === "lantern";
  return { label: stave ? "Iron staves" : "Wooden cogs", value: drive.wheels[id].teeth, unit: "count",
    confidence: "record", source: { file: driveFile, at: `/wheels/${id}/teeth` } };
}
export function ratio(id: Shaft, label = "Turns per sail revolution"): Fact {
  return { label, value: drive.shafts[id].ratio_to_sails, unit: "rev/rev", confidence: "record",
    source: { file: driveFile, at: `/shafts/${id}/ratio_to_sails` },
    note: "Ratio with the cap stationary and the gears in mesh." };
}

/** Use excerpts for numbers that live in prose, e.g. a historical mass or an export-only measurement. */
export function cited(label: string, value: number, unit: string, confidence: Confidence, source: Source, note?: string): Fact {
  if (!source.excerpt?.includes("{n}")) throw new Error(`Missing numerical excerpt for ${label}`);
  return { label, value, unit, confidence, source, ...(note ? { note } : {}) };
}
export function research(at: string, excerpt?: string): Source {
  return { file: researchFile, at, ...(excerpt ? { excerpt } : {}) };
}
export function modelNumber(part: string, label: string, value: number, unit: string, excerpt: string): Fact {
  return cited(label, value, unit, "estimated", { file: modelFile, at: `part:${part}/extras/dims`, excerpt },
    "Size of the modelled part.");
}

export function rollingRatio(side: "n" | "s", track: number): Fact {
  const spindle = ratio(`spindle-${side}`);
  const trackRadius = dim("Track radius", `runners.${side}`, "m", "track_radii", track);
  const diameter = dim("Diameter", `runners.${side}`, "m", "diameter");
  return { label: "Turns about the runner axle per sail revolution", unit: "rev/rev", confidence: "estimated",
    value: spindle.value * trackRadius.value / (diameter.value / 2),
    source: { file: driveFile, at: "/derived_motion/runners" },
    rolling: { spindle: spindle.source, trackRadius: trackRadius.source, diameter: diameter.source },
    note: "Rolling speed at the middle of the stone's track, with the pair engaged." };
}
