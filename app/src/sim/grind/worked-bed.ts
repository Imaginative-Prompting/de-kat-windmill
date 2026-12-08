import worked from "../data/worked-beds.json" with { type: "json" };
import { GrindBed } from "./bed.ts";
import type { MaterialId } from "./materials.ts";
import type { Pair } from "../drive.ts";

export function sessionBed(_pair: Pair, material: MaterialId, seed: number) {
  // The worked charge is the material's (chalk on the open pair, ochre in the Red Room), on whichever side pairs.room puts it.
  const cells = material === "chalk" ? worked.chalk : material === "red-ochre" ? worked["red-ochre"] : undefined;
  return new GrindBed(material, seed, cells);
}
