import { classCount, diametersM, feedClass, massKg, passingKg, stressEvent, blendColour } from "./distribution.ts";
import { contactLayout, pairGeometry, ringCount, sectorCount, sectorRad } from "./geometry.ts";
import type { GrindGeometry } from "./geometry.ts";
import { materials } from "./materials.ts";
import type { GrindMaterial, MaterialId } from "./materials.ts";

const wrap = (sector: number) => (sector % sectorCount + sectorCount) % sectorCount;
const index = (sector: number, ring: number) => wrap(sector) * ringCount + ring;
export const bedPackingFraction = .55; // Estimated solids volume fraction of the loose layer.
const coverDepthM = .002; // Estimated depth at which the charge transmits 63% of the limiting traction.
const sweepFraction = .45; // Estimated pickup per strijker pass.
const modelLayouts = new Map(Object.values(pairGeometry).map(g => [g, contactLayout(g)]));
const layoutFor = (g: GrindGeometry) => modelLayouts.get(g) ?? contactLayout(g);
type Contact = { cell: number; torque: number; covered: number };
export interface BedCell { sector: number; ring: number }

export function isBedCell(cell: BedCell) {
  return Number.isInteger(cell.sector) && cell.sector >= 0 && cell.sector < sectorCount &&
    Number.isInteger(cell.ring) && cell.ring >= 0 && cell.ring < ringCount;
}

/** A single-colour batch on one runner pair. Geometry objects are immutable; supply the same one each tick. */
export class GrindBed {
  private batchMaterial: MaterialId;
  private randomState: number;
  private readonly cells = Array.from({ length: sectorCount * ringCount }, () => new Float64Array(classCount));
  private readonly masses = new Float64Array(sectorCount * ringCount);
  private geometry?: GrindGeometry;
  private layout?: ReturnType<typeof contactLayout>;
  private sector = 0; // sector of the first runner
  private offset = 0; // radians from its lower angular edge, in [0, sectorRad]
  private contact: Contact[] | undefined;
  private readonly paid = new Map<number, { joules: number; covered: number }>();
  private torque = 0;
  private travel = 0; // absolute travel already paid for in this sector visit
  private fed = 0;
  private bagged = 0;

  constructor(material: MaterialId, seed = 1, cellsKg?: readonly (readonly number[])[]) {
    this.batchMaterial = material;
    if (!Object.hasOwn(materials, material) || !Number.isSafeInteger(seed)) throw new RangeError("unknown material or invalid seed");
    this.randomState = seed >>> 0;
    if (cellsKg) {
      if (cellsKg.length !== this.cells.length) throw new RangeError("wrong number of bed cells");
      cellsKg.forEach((bins, i) => {
        if ((bins.length !== 0 && bins.length !== classCount) || bins.some(kg => !Number.isFinite(kg) || kg < 0))
          throw new RangeError("invalid bed size distribution");
        this.cells[i].set(bins);
        this.masses[i] = massKg(this.cells[i]);
      });
      this.fed = this.bedKg; // Opening inventory belongs to this batch. No product has been bagged in the session.
    }
  }

  get materialId() { return this.batchMaterial; }
  get material(): GrindMaterial { return materials[this.batchMaterial]; }
  get bedKg() { return massKg(this.masses); }

  /** Change colour on an emptied bed, preserving the mechanical position of the runners. */
  startBatch(material: MaterialId) {
    if (!Object.hasOwn(materials, material)) throw new RangeError("unknown material");
    if (material === this.batchMaterial) return true;
    if (this.masses.some(kg => kg > 0)) return false;
    this.batchMaterial = material;
    this.fed = 0; this.bagged = 0;
    return true;
  }

  /** One shovel across three neighbouring sectors, aimed at a ring or by default near the curb. */
  feed(kg: number, sizeM = this.material.feedSizeM, aim?: BedCell) {
    if (!(kg >= 0) || !Number.isFinite(kg)) throw new RangeError("feed mass must be finite and nonnegative");
    if (aim && !isBedCell(aim)) throw new RangeError("unknown bed cell");
    const c = feedClass(sizeM);
    if (!kg) return;
    // Recompute depth and traction without turning a mid-pass feed into another pass.
    this.bankContact();
    const centre = aim?.sector ?? this.nextShovelSector();
    const rings = aim ? [[aim.ring, 1]] : [[ringCount - 1, .65], [ringCount - 3, .35]];
    for (let offset = -1; offset <= 1; offset++) {
      const weight = offset === 0 ? .5 : .25;
      for (const [r, fraction] of rings) {
        const cell = index(centre + offset, r), added = kg * weight * fraction;
        this.cells[cell][c] += added;
        this.masses[cell] += added;
      }
    }
    this.fed += kg;
  }

  private nextShovelSector() {
    this.randomState = (this.randomState + 0x6d2b79f5) >>> 0;
    let draw = Math.imul(this.randomState ^ this.randomState >>> 15, this.randomState | 1);
    draw ^= draw + Math.imul(draw ^ draw >>> 7, draw | 61);
    return Math.floor(((draw ^ draw >>> 14) >>> 0) / 2 ** 32 * sectorCount);
  }

  /** Copy of the batch's current size histogram in kg. */
  distribution() {
    const bins = new Float64Array(classCount);
    for (const cell of this.cells) for (let i = 0; i < classCount; i++) bins[i] += cell[i];
    return bins;
  }

  /** Read-only inspection for rendering and tests; angle is the sector index, increasing with spindle angle. */
  cellDistribution(sector: number, ring: number) {
    if (!Number.isInteger(sector) || sector < 0 || sector >= sectorCount ||
        !Number.isInteger(ring) || ring < 0 || ring >= ringCount) throw new RangeError("unknown bed cell");
    return this.cells[index(sector, ring)].slice();
  }

  snapshot(meshM = 75e-6) {
    const bins = this.distribution();
    return { bins, bedKg: massKg(bins), passingKg: passingKg(bins, meshM), fedKg: this.fed,
      baggedKg: this.bagged, colour: blendColour(bins, this.material) };
  }

  /** Ideal dry riddle. All retained classes return to their cell for another pass. */
  clear(meshM: number) {
    if (!(meshM > 0) || !Number.isFinite(meshM)) throw new RangeError("mesh must be finite and positive");
    this.finishContact();
    const product = new Float64Array(classCount);
    for (let n = 0; n < this.cells.length; n++) {
      const cell = this.cells[n];
      for (let i = 0; i < classCount && diametersM[i] <= meshM; i++) {
        product[i] += cell[i]; cell[i] = 0;
      }
      this.masses[n] = massKg(cell);
    }
    const productKg = massKg(product);
    this.bagged += productKg;
    return { productKg, product, retainedKg: massKg(this.masses), colour: blendColour(product, this.material) };
  }

  /** Positive angular distance to the next torque change. Zero direction uses the forward track. */
  remainingAngleRad(direction: number) {
    if (!Number.isFinite(direction)) throw new RangeError("invalid spindle direction");
    return (direction < 0 ? this.offset : sectorRad - this.offset) || sectorRad;
  }

  private contactSector(direction: number) {
    if (direction < 0 && this.offset === 0) return wrap(this.sector - 1);
    if (direction >= 0 && this.offset === sectorRad) return wrap(this.sector + 1);
    return this.sector;
  }

  /** First runner's polar position on this batch; at a boundary, select the cell it will enter. */
  runnerPosition(direction: number) {
    if (!Number.isFinite(direction)) throw new RangeError("invalid spindle direction");
    return { sector: this.contactSector(direction), angleRad: (this.sector * sectorRad + this.offset) % (2 * Math.PI) };
  }

  /** Instantaneous resisting Nm, without spending work, moving the sweeps, or consuming random state. */
  resistingTorqueNm(spindleRate: number, geometry: GrindGeometry) {
    if (!Number.isFinite(spindleRate)) throw new RangeError("invalid spindle rate");
    const direction = spindleRate < 0 ? -1 : 1;
    const sector = this.contactSector(direction);
    if (sector === this.sector && this.contact && this.geometry === geometry) return this.torque;
    const layout = this.geometry === geometry ? this.layout! : layoutFor(geometry);
    return this.contactTorque(sector, layout);
  }

  private contactTorque(firstSector: number, layout: ReturnType<typeof contactLayout>, contacts?: Contact[]) {
    let total = 0;
    for (const [runner, strips] of layout.contacts.entries()) {
      const sector = firstSector + runner * sectorCount / 2;
      for (const { ring, covered, fullNm } of strips) {
        const cell = index(sector, ring), kg = this.masses[cell];
        if (!kg) continue;
        const depth = kg / (layout.areas[ring] * bedPackingFraction * this.material.densityKgM3);
        const torque = fullNm * -Math.expm1(-depth / coverDepthM);
        contacts?.push({ cell, torque, covered });
        total += torque;
      }
    }
    return total;
  }

  private bankContact() {
    if (this.contact && this.travel > 0) {
      for (const { cell, torque, covered } of this.contact) {
        const joules = torque * this.travel;
        const previous = this.paid.get(cell);
        if (previous) previous.joules += joules;
        else this.paid.set(cell, { joules, covered });
      }
    }
    this.travel = 0;
    this.contact = undefined;
  }

  private finishContact(affectedSectors?: readonly number[]) {
    this.bankContact();
    let events = 0;
    for (const [cell, { joules, covered }] of this.paid) {
      if (affectedSectors && !affectedSectors.includes(Math.floor(cell / ringCount))) continue;
      const specific = joules / (this.masses[cell] * covered);
      stressEvent(this.cells[cell], specific, this.material, covered);
      events++;
      if (affectedSectors) this.paid.delete(cell);
    }
    if (!affectedSectors) this.paid.clear();
    return events;
  }

  /** Rake one sector onto the adjacent runner tracks using the same pickup as a mechanical sweep. */
  handSweep(sector: number, geometry: GrindGeometry, direction: 1 | -1 = 1) {
    if (!isBedCell({ sector, ring: 0 }) || (direction !== 1 && direction !== -1)) throw new RangeError("invalid sweep");
    const { sweepWeights } = layoutFor(geometry);
    const start = sector * ringCount;
    if (!this.masses.subarray(start, start + ringCount).some(kg => kg > 0)) return 0;
    // Only material gathered or deposited by this rake leaves its current exposure.
    this.finishContact([sector, wrap(sector + direction)]);
    return this.sweep(sector, direction, sweepWeights);
  }

  private sweep(sector: number, direction: number, weights = this.layout!.sweepWeights) {
    const moved = new Float64Array(classCount);
    for (let r = 0; r < ringCount; r++) {
      const source = index(sector, r);
      if (!this.masses[source]) continue;
      const cell = this.cells[source];
      for (let i = 0; i < classCount; i++) {
        const kg = cell[i] * sweepFraction;
        cell[i] -= kg; moved[i] += kg;
      }
      this.masses[source] *= 1 - sweepFraction;
    }
    const kg = massKg(moved);
    if (!kg) return 0;
    for (const [r, fraction] of weights.entries()) {
      if (!fraction) continue;
      const dest = index(sector + direction, r);
      for (let i = 0; i < classCount; i++) this.cells[dest][i] += moved[i] * fraction;
      this.masses[dest] += kg * fraction;
    }
    return kg;
  }

  /** Average nonnegative resisting torque and charge work over dt. Signed spindleRate is in rad/s. */
  step(dt: number, spindleRate: number, geometry: GrindGeometry) {
    const angle = dt * Math.abs(spindleRate);
    if (dt < 0 || !Number.isFinite(dt) || !Number.isFinite(angle)) throw new RangeError("invalid grinding interval or rate");
    if (!angle) return { torqueNm: 0, workJ: 0, stressEvents: 0 };
    if (geometry !== this.geometry) {
      const old = this.geometry;
      if (!old || old.bedRadiusM !== geometry.bedRadiusM || old.innerRadiusM !== geometry.innerRadiusM ||
          old.widthM !== geometry.widthM || old.runnerMassKg !== geometry.runnerMassKg ||
          old.trackRadiiM.some((r, i) => r !== geometry.trackRadiiM[i])) {
        const layout = layoutFor(geometry);
        this.finishContact();
        this.layout = layout;
      }
      this.geometry = geometry;
    }
    const direction = Math.sign(spindleRate);
    let remaining = angle, workJ = 0, stressEvents = 0;
    while (remaining > 0) {
      const available = direction > 0 ? sectorRad - this.offset : this.offset;
      const meetsBoundary = available > 0 && Math.abs(remaining - available) <= 1e-13;
      const travel = meetsBoundary ? remaining : Math.min(remaining, available);
      if (travel > 0) {
        if (!this.contact) {
          this.contact = [];
          this.torque = this.contactTorque(this.sector, this.layout!, this.contact);
        }
        this.travel += travel; workJ += travel * this.torque;
        this.offset += direction * travel;
      }
      remaining -= travel;
      if (available - travel > 1e-13) break;
      stressEvents += this.finishContact();
      // A reverse start at an exact boundary enters its neighbour without an extra sweep.
      if (available > 0) {
        this.sweep(this.sector + sectorCount / 4, direction);
        this.sweep(this.sector - sectorCount / 4, direction);
      }
      this.sector = wrap(this.sector + direction);
      this.offset = direction > 0 ? 0 : sectorRad;
    }
    return { torqueNm: workJ / angle, workJ, stressEvents };
  }
}
