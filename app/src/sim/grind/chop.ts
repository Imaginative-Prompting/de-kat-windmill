import model from "../../../../blender/dimensions.json" with { type: "json" };
import { G, releaseHeight } from "../kinematics.ts";
import type { ChiselSpec } from "../kinematics.ts";
import { chisels as modelChisels } from "../drive.ts";
import type { BedCell, GrindBed } from "./bed.ts";
import { classCount, diametersM, feedClass, massKg } from "./distribution.ts";
import { materials } from "./materials.ts";

export type Dyewood = "logwood" | "brazilwood";
export interface StrikeCount { id: string; strikes: number }
export interface ChipCut {
  chiselId: string;
  strike: number; // cumulative landing number on this chisel
  wood: Dyewood;
  impactJ: number;
  cutJ: number;
  chipsKg: Float64Array; // newly dischargeable chips per bed size class
}

/** Characteristic cross-section, including blocks above the grinding bed's 20 mm limit. */
export const tubDiametersM: readonly number[] = Object.freeze([...diametersM, .032, .05, .08, .125, .20, .32]);
const chipClass = feedClass(.008);
const sliverClass = feedClass(.003);
const chiselKg = model.dims["kapperij.chisel_mass"].value;
const fragments = tubDiametersM.map((_, i) =>
  [[i - 1, .55], [i - 2, .25], [chipClass, .12], [sliverClass, .08]] as const);

/** A single dry wood species in the kapperij. Strike counters come from MillSimulation.snapshot().chisel. */
export class ChoppingTub {
  private species: Dyewood;
  private readonly bins = new Float64Array(tubDiametersM.length);
  private readonly cutters = new Map<string, { strikeJ: number; seen: number }>();
  private fedKg = 0;
  private dischargedKg = 0;
  private cutJ = 0;

  constructor(wood: Dyewood, cams: readonly ChiselSpec[] = modelChisels, initialCounts?: readonly StrikeCount[]) {
    if (wood !== "logwood" && wood !== "brazilwood") throw new RangeError("tub feed must be dyewood");
    this.species = wood;
    for (const c of cams) {
      const height = releaseHeight(c);
      if (!c.id || this.cutters.has(c.id) || !(height > 0) || !Number.isFinite(height)) throw new RangeError("invalid chisel");
      this.cutters.set(c.id, { strikeJ: chiselKg * G * height, seen: 0 });
    }
    // Attaching to a running mill may supply its counter baseline before the first feed.
    if (initialCounts) this.observe(initialCounts);
  }

  get wood() { return this.species; }

  /** Keep the drive's cumulative strike baseline when changing wood in an empty tub. */
  startBatch(wood: Dyewood) {
    if (wood !== "logwood" && wood !== "brazilwood") throw new RangeError("tub feed must be dyewood");
    if (wood === this.species) return true;
    if (this.bins.some(kg => kg > 0)) return false;
    this.species = wood;
    this.fedKg = 0; this.dischargedKg = 0; this.cutJ = 0;
    return true;
  }

  feed(kg: number, blockWidthM = .125) {
    if (!Number.isFinite(kg) || kg < 0 || !(blockWidthM > 0) || !Number.isFinite(blockWidthM) ||
        blockWidthM > tubDiametersM.at(-1)!) throw new RangeError("invalid wood mass or block width");
    let bin = 0;
    while (bin + 1 < tubDiametersM.length && blockWidthM > Math.sqrt(tubDiametersM[bin] * tubDiametersM[bin + 1])) bin++;
    this.bins[bin] += kg; this.fedKg += kg;
  }

  /** Consume each landing once. Opt in to chip yields per productive landing for the renderer. */
  observe(counts: readonly StrikeCount[], collectCuts = false) {
    const ids = new Set<string>();
    const cuts: ChipCut[] = [];
    let impactJ = 0, strikes = 0;
    for (const { id, strikes: now } of counts) {
      const cutter = this.cutters.get(id);
      if (!cutter || ids.has(id) || !Number.isSafeInteger(now) || now < cutter.seen) throw new RangeError("invalid strike counter");
      ids.add(id);
      const landed = now - cutter.seen;
      strikes += landed; impactJ += landed * cutter.strikeJ;
    }
    let cutJ = 0;
    if (strikes > 0) {
      if (collectCuts) {
        for (const { id, strikes: now } of counts) {
          const cutter = this.cutters.get(id)!;
          for (let strike = cutter.seen + 1; strike <= now; strike++) {
            const chipsKg = new Float64Array(classCount);
            const workJ = this.cut(cutter.strikeJ, chipsKg);
            if (!workJ) break; // Remaining impacts on a fully chipped charge produce no spray.
            cutJ += workJ;
            cuts.push({ chiselId: id, strike, wood: this.wood, impactJ: cutter.strikeJ, cutJ: workJ, chipsKg });
          }
        }
      } else {
        cutJ = this.cut(impactJ);
      }
      for (const { id, strikes: now } of counts) this.cutters.get(id)!.seen = now;
      this.cutJ += cutJ;
    }
    return { strikes, impactJ, cutJ, cuts };
  }

  private cut(impactJ: number, chipsKg?: Float64Array) {
    // Estimated dry slicing cost. A finer piece needs more cut surface per unit mass.
    // 35% of impact work reaches useful cuts; the remainder is rebound, vibration and compression.
    const referenceJkg = this.wood === "logwood" ? 3200 : 4400;
    const availableJ = .35 * impactJ;
    let left = availableJ;
    let workJ = 0;
    for (let i = this.bins.length - 1; i > chipClass && left > 0; i--) {
      if (!this.bins[i]) continue;
      const cost = referenceJkg * Math.sqrt(.02 / tubDiametersM[i]);
      const cut = Math.min(this.bins[i], left / cost);
      this.bins[i] -= cut;
      workJ += cut * cost;
      left = Math.max(0, left - cut * cost);
      // Split along the grain into shorter pieces and immediately shed thin chips and splinters.
      for (const [grade, fraction] of fragments[i]) {
        const kg = fraction * cut;
        this.bins[grade] += kg;
        if (chipsKg && grade <= chipClass) chipsKg[grade] += kg;
      }
    }
    return workJ;
  }

  snapshot() {
    const bins = this.bins.slice(), chips = bins.slice(0, classCount);
    chips.fill(0, chipClass + 1);
    return { bins, chips, chipKg: massKg(chips), tubKg: massKg(bins), fedKg: this.fedKg,
      dischargedKg: this.dischargedKg, cutJ: this.cutJ };
  }

  /** Shovel each available chip grade onto the corresponding wood bed, keeping larger pieces in the tub. */
  transferTo(bed: GrindBed, limitKg = Infinity, aim?: BedCell) {
    if (bed.material !== materials[this.wood]) throw new RangeError("bed and tub must contain the same dyewood");
    if (!(limitKg >= 0)) throw new RangeError("invalid chip transfer mass");
    const { chips, chipKg: available } = this.snapshot();
    const fraction = limitKg < available ? limitKg / available : 1;
    for (let i = 0; i <= chipClass; i++) {
      chips[i] *= fraction;
      if (chips[i]) bed.feed(chips[i], diametersM[i], aim);
      this.bins[i] -= chips[i];
    }
    const chipKg = massKg(chips);
    this.dischargedKg += chipKg;
    return { chips, chipKg };
  }
}
