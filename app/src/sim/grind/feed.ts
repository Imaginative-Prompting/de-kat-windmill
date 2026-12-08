// Visitor actions on the same beds and tub that the drive advances. SI units throughout.
import { grindCopy, materialContent } from "../../content/materials.ts";
import type { ChiselSpec } from "../kinematics.ts";
import { bedPackingFraction, GrindBed, isBedCell } from "./bed.ts";
import type { BedCell } from "./bed.ts";
import { ChoppingTub } from "./chop.ts";
import type { Dyewood, StrikeCount } from "./chop.ts";
import { blendColour, classCount, diametersM, massKg, passingKg } from "./distribution.ts";
import { pairGeometry, ringCount, sectorCount, sectorRad } from "./geometry.ts";
import { materials } from "./materials.ts";
import { chalkPair } from "../drive.ts";
import type { MaterialId } from "./materials.ts";

type Pair = "n" | "s";
export type FeedStation = Pair | "tub";
export interface FeedMachinery { engaged: Record<Pair, boolean>; chopping: boolean }
export type FeedRefusal = "wrong-station" | "pair-not-engaged" | "chopper-not-engaged" | "bed-too-full" |
  "batch-in-use" | "outside-bed" | "invalid-mesh" | "no-chips-ready";
const refuse = (reason: FeedRefusal) => ({ accepted: false as const, reason });
const isWood = (id: MaterialId): id is Dyewood => id === "logwood" || id === "brazilwood";
/** The Red Room's pair: the other one (pairs.room on the dimension sheet). */
const redPair: Pair = chalkPair === "n" ? "s" : "n";
/** Chalk goes to the open pair, everything else (pigments, dyewood chips) to the Red Room's, wherever pairs.room puts them. */
export const feedPair = (material: MaterialId): Pair => material === "chalk" ? chalkPair : redPair;
const ids = Object.keys(materialContent) as MaterialId[];

// Estimated two-litre level scoop and 8 mm working layer averaged over the whole annulus.
export const shovelKg = (id: MaterialId) => .002 * bedPackingFraction * materials[id].densityKgM3;
export function bedCapacityKg(pair: Pair, id: MaterialId) {
  const g = pairGeometry[pair];
  return Math.PI * (g.bedRadiusM ** 2 - g.innerRadiusM ** 2) * .008 * bedPackingFraction * materials[id].densityKgM3;
}

/** Convert the visitor's polar hit on the stone to the same cells used by the visual maps. */
export function aimedCell(pair: Pair, angleRad: number, radiusM: number): BedCell | null {
  const g = pairGeometry[pair];
  if (!Number.isFinite(angleRad) || !Number.isFinite(radiusM) || radiusM < g.innerRadiusM || radiusM > g.bedRadiusM) return null;
  const tau = sectorCount * sectorRad;
  const angle = angleRad % tau;
  const sector = Math.max(0, Math.floor((angle < 0 ? angle + tau : angle) / sectorRad) % sectorCount);
  const ring = Math.min(ringCount - 1, Math.floor(ringCount * (radiusM - g.innerRadiusM) / (g.bedRadiusM - g.innerRadiusM)));
  return { sector, ring };
}

function bagSample(id: MaterialId, bins: Float64Array, meshM: number) {
  const kg = massKg(bins);
  let cumulative = 0, d50M: number | null = null, d90M: number | null = null;
  if (kg > 0) {
    for (let i = 0; i < bins.length; i++) {
      cumulative += bins[i];
      if (d50M === null && cumulative >= .5 * kg) d50M = diametersM[i];
      if (cumulative >= .9 * kg) { d90M = diametersM[i]; break; }
    }
  }
  return { kg, bins: bins.slice(), colour: blendColour(bins, materials[id]), d50M, d90M, meshM, passingKg: passingKg(bins, meshM) };
}

interface FeedOptions {
  /** Work on these beds and this tub (the worker's own, which the drive advances) instead of making new ones. */
  beds?: Record<Pair, GrindBed>;
  tub?: ChoppingTub;
  seed?: number;
  materials?: Partial<Record<Pair, MaterialId>>;
  wood?: Dyewood;
  camSpecs?: readonly ChiselSpec[];
  initialCounts?: readonly StrikeCount[];
}

export class FeedController {
  readonly beds: Record<Pair, GrindBed>;
  readonly tub: ChoppingTub;
  readonly copy = grindCopy;
  private material: MaterialId = "chalk";
  private station: FeedStation = chalkPair;
  private readonly ledger = new Map(ids.map(id => [id, { fedKg: 0, bag: new Float64Array(classCount) }]));

  constructor(options: FeedOptions = {}) {
    const seed = options.seed ?? 1;
    if (options.beds) this.beds = options.beds;
    else {
      const n = options.materials?.n ?? (chalkPair === "n" ? "chalk" : "red-ochre"), s = options.materials?.s ?? (chalkPair === "s" ? "chalk" : "red-ochre");
      if (feedPair(n) !== "n" || feedPair(s) !== "s") throw new RangeError("material assigned to wrong stone pair");
      this.beds = { n: new GrindBed(n, seed), s: new GrindBed(s, seed + 1) };
    }
    this.tub = options.tub ?? new ChoppingTub(options.wood ?? "logwood", options.camSpecs, options.initialCounts);
  }

  get selection() {
    return { material: this.material, station: this.station, card: materialContent[this.material], shovelKg: shovelKg(this.material) };
  }

  select(material: MaterialId, station: FeedStation = feedPair(material)) {
    if (!Object.hasOwn(materialContent, material) ||
        (station === "tub" ? !isWood(material) : station !== feedPair(material))) return refuse("wrong-station");
    this.material = material; this.station = station;
    return { accepted: true as const };
  }

  private prepareBed(pair: Pair, material: MaterialId, kg: number, machinery: FeedMachinery, aim?: BedCell | null) {
    if (!machinery.engaged[pair]) return refuse("pair-not-engaged");
    if (aim !== undefined && (!aim || !isBedCell(aim))) return refuse("outside-bed");
    const bed = this.beds[pair], bedKg = bed.bedKg;
    if (bed.materialId !== material && bedKg > 0) return refuse("batch-in-use");
    if (bedKg + kg > bedCapacityKg(pair, material)) return refuse("bed-too-full");
    if (!bed.startBatch(material)) return refuse("batch-in-use");
    return { accepted: true as const };
  }

  /** A wood feed to the tub is blocks; the same species fed directly to the Red Room is prepared chips. */
  shovel(machinery: FeedMachinery, aim?: BedCell | null) {
    const { material, station } = this, kg = shovelKg(material);
    if (station === "tub") {
      if (!machinery.chopping) return refuse("chopper-not-engaged");
      if (!isWood(material) || !this.tub.startBatch(material)) return refuse("batch-in-use");
      this.tub.feed(kg);
    } else {
      const ready = this.prepareBed(station, material, kg, machinery, aim);
      if (!ready.accepted) return ready;
      this.beds[station].feed(kg, undefined, aim ?? undefined);
    }
    this.ledger.get(material)!.fedKg += kg;
    return { accepted: true as const, kg };
  }

  /** Internal transfer. Only new feed from the visitor's barrels increments fedKg. */
  transferChips(machinery: FeedMachinery, aim?: BedCell | null) {
    const wood = this.tub.wood;
    const kg = Math.min(shovelKg(wood), this.tub.snapshot().chipKg);
    if (!kg) return refuse("no-chips-ready");
    const ready = this.prepareBed(redPair, wood, kg, machinery, aim);
    if (!ready.accepted) return ready;
    const moved = this.tub.transferTo(this.beds[redPair], kg, aim ?? undefined);
    return { accepted: true as const, kg: moved.chipKg };
  }

  sweep(pair: Pair, sector: number, direction: 1 | -1 = 1) {
    if (!isBedCell({ sector, ring: 0 })) return refuse("outside-bed");
    return { accepted: true as const, movedKg: this.beds[pair].handSweep(sector, pairGeometry[pair], direction) };
  }

  collect(pair: Pair, meshM = 75e-6) {
    if (!(meshM > 0) || !Number.isFinite(meshM)) return refuse("invalid-mesh");
    const bed = this.beds[pair], { product, productKg, retainedKg } = bed.clear(meshM);
    const id = bed.materialId, bag = this.ledger.get(id)!.bag;
    product.forEach((kg, i) => { bag[i] += kg; });
    return { accepted: true as const, material: id, retainedKg, product: bagSample(id, product, meshM),
      bag: bagSample(id, bag, meshM), message: productKg === 0 ? this.copy.collect.empty : null };
  }

  /** The visitor's bags: what each material has been fed and bagged so far (only those touched), without the bins. */
  bags(meshM = 75e-6) {
    const out: Partial<Record<MaterialId, { fedKg: number; kg: number; colour: ReturnType<typeof blendColour>; d50M: number | null; d90M: number | null }>> = {};
    for (const [id, account] of this.ledger) {
      if (!account.fedKg && !massKg(account.bag)) continue;
      const b = bagSample(id, account.bag, meshM);
      out[id] = { fedKg: account.fedKg, kg: b.kg, colour: b.colour, d50M: b.d50M, d90M: b.d90M };
    }
    return out;
  }

  inventory(meshM = 75e-6) {
    const beds = { n: this.beds.n.snapshot(meshM), s: this.beds.s.snapshot(meshM) };
    const tub = this.tub.snapshot();
    return Object.fromEntries(ids.map(id => {
      const pair = feedPair(id), account = this.ledger.get(id)!;
      return [id, { fedKg: account.fedKg, bedKg: this.beds[pair].materialId === id ? beds[pair].bedKg : 0,
        tubKg: this.tub.wood === id ? tub.tubKg : 0, bag: bagSample(id, account.bag, meshM) }];
    })) as Record<MaterialId, { fedKg: number; bedKg: number; tubKg: number; bag: ReturnType<typeof bagSample> }>;
  }
}
