// Renderer-neutral data in SI units. Polar angle starts on runner 1's rest radius;
// increase in the spindle's positive direction. Vertical height is relative to the bed top.
import { bedPackingFraction } from "./bed.ts";
import type { GrindBed } from "./bed.ts";
import type { ChipCut } from "./chop.ts";
import { seedFraction } from "../wind.ts";
import { materials, powderColour } from "./materials.ts";
import type { Srgb } from "./materials.ts";
import { blendColour, diametersM, massKg } from "./distribution.ts";
import { contactLayout, ringCount, sectorCount, sectorRad } from "./geometry.ts";
import type { GrindGeometry } from "./geometry.ts";

// Integral subdivisions preserve each annular cell's exact area and fit in two small textures.
const angularPixels = 5, radialPixels = 3;
export const bedMapWidth = sectorCount * angularPixels;
export const bedMapHeight = ringCount * radialPixels;

/** Row zero is the innermost ring. U wraps in angle, V runs linearly from eye to rim. */
export function bedMaps(bed: GrindBed, geometry: GrindGeometry) {
  const { areas } = contactLayout(geometry);
  const width = bedMapWidth, height = bedMapHeight;
  const heightM = new Float32Array(width * height), rgba = new Uint8Array(4 * width * height);
  const bulkDensity = bed.material.densityKgM3 * bedPackingFraction;
  for (let ring = 0; ring < ringCount; ring++) for (let sector = 0; sector < sectorCount; sector++) {
    const bins = bed.cellDistribution(sector, ring), kg = massKg(bins);
    if (!kg) continue;
    const depth = kg / (areas[ring] * bulkDensity);
    const rgb = blendColour(bins, bed.material)!;
    for (let y = ring * radialPixels; y < (ring + 1) * radialPixels; y++) {
      const start = y * width + sector * angularPixels;
      heightM.fill(depth, start, start + angularPixels);
      for (let x = start; x < start + angularPixels; x++) {
        rgba[4 * x] = rgb[0]; rgba[4 * x + 1] = rgb[1]; rgba[4 * x + 2] = rgb[2]; rgba[4 * x + 3] = 255;
      }
    }
  }
  return { width, height, heightM, rgba };
}

export interface CoarseChunk {
  id: number;
  sizeClass: number;
  diameterM: number;
  angleRad: number;
  radiusM: number;
  spinRad: number;
  colour: Srgb;
}

interface Share { weight: number; capacity: number }
function allot(groups: readonly Share[], budget: number, reserveEach = false) {
  const counts: number[] = groups.map(() => reserveEach && budget >= groups.length ? 1 : 0);
  let left = budget - counts.reduce((a, b) => a + b, 0);
  while (left-- > 0) {
    let best = -1, priority = 0;
    for (let i = 0; i < groups.length; i++) {
      const next = groups[i].weight / (counts[i] + 1);
      if (counts[i] < groups[i].capacity && next > priority) { priority = next; best = i; }
    }
    if (best < 0) break;
    counts[best]++;
  }
  return counts;
}

const chunkLimit = 256;
interface ChunkCell extends Share { sector: number; ring: number }
interface ChunkClass extends Share { sizeClass: number; cells: ChunkCell[] }

/** Stable instance IDs let a renderer diff successive samples into births, updates and removals.
 * Budget goes by visible projected area, with at least one proxy per occupied size class when possible. */
export function coarseChunks(bed: GrindBed, geometry: GrindGeometry, seed = 1, budget = 192): CoarseChunk[] {
  if (!Number.isSafeInteger(seed) || !Number.isInteger(budget) || budget < 0 || budget > chunkLimit) {
    throw new RangeError("expected an integer seed and a chunk budget in [0, 256]");
  }
  if (!budget) return [];
  const grades: ChunkClass[] = diametersM.flatMap((d, i) => d >= .002 ? [{ sizeClass: i, cells: [], weight: 0, capacity: 0 }] : []);
  for (let ring = 0; ring < ringCount; ring++) for (let sector = 0; sector < sectorCount; sector++) {
    const bins = bed.cellDistribution(sector, ring);
    for (const g of grades) {
      const d = diametersM[g.sizeClass], kg = bins[g.sizeClass];
      const capacity = Math.floor(kg / (bed.material.densityKgM3 * Math.PI * d ** 3 / 6));
      if (!capacity) continue;
      const weight = kg / d; // projected area proportional to (kg/d³) × d² for equal density
      g.weight += weight; g.capacity += capacity; g.cells.push({ ring, sector, capacity, weight });
    }
  }
  const occupied = grades.filter(g => g.capacity > 0);
  const quotas = allot(occupied, budget, true);
  const chunks: CoarseChunk[] = [];
  const dr = (geometry.bedRadiusM - geometry.innerRadiusM) / ringCount;
  for (const [i, grade] of occupied.entries()) {
    const slots = allot(grade.cells, quotas[i]);
    const diameterM = diametersM[grade.sizeClass], colour = powderColour(bed.material.colour, diameterM);
    for (const [c, cell] of grade.cells.entries()) {
      const lo = geometry.innerRadiusM + dr * cell.ring, hi = lo + dr;
      const cellId = cell.sector * ringCount + cell.ring;
      for (let k = 0; k < slots[c]; k++) {
        const id = (cellId * diametersM.length + grade.sizeClass) * chunkLimit + k;
        const random = (channel: number) => seedFraction(seed ^ Math.imul(3 * id + channel + 1, 0x9e3779b1));
        chunks.push({ id, sizeClass: grade.sizeClass, diameterM, colour,
          angleRad: (cell.sector + random(0)) * sectorRad,
          radiusM: Math.sqrt(lo ** 2 + random(1) * (hi ** 2 - lo ** 2)), spinRad: 2 * Math.PI * random(2) });
      }
    }
  }
  return chunks;
}

// Appearance estimates for dry material, per traversal of a 15° bed cell.
const entrainableDiameterM = 20e-6;
const liftedFraction = .001;

export interface RunnerDust {
  runner: number;
  sector: number;
  angleRad: number;
  radiusM: number;
  kgPerPass: number;
  kgPerSecond: number;
  colour: Srgb | null;
}

/** Local fines under each moving contact strip. The renderer integrates kgPerSecond over its timestep. */
export function runnerDust(bed: GrindBed, geometry: GrindGeometry, spindleRateRadS: number): RunnerDust[] {
  const first = bed.runnerPosition(spindleRateRadS);
  const { contacts } = contactLayout(geometry);
  return contacts.map((strips, runner) => {
    const sector = (first.sector + runner * sectorCount / 2) % sectorCount;
    const fines = new Float64Array(diametersM.length);
    if (spindleRateRadS !== 0) {
      for (const { ring, covered } of strips) {
        const bins = bed.cellDistribution(sector, ring);
        for (let i = 0; i < bins.length && diametersM[i] <= entrainableDiameterM; i++) {
          fines[i] += bins[i] * covered;
        }
      }
    }
    const kgPerPass = liftedFraction * massKg(fines);
    return { runner: runner + 1, sector, angleRad: (first.angleRad + runner * Math.PI) % (2 * Math.PI),
      radiusM: geometry.trackRadiiM[runner], kgPerPass, kgPerSecond: kgPerPass * Math.abs(spindleRateRadS) / sectorRad,
      colour: blendColour(fines, bed.material) };
  });
}

export interface SprayChip {
  sizeClass: number;
  widthM: number;
  lengthM: number;
  thicknessM: number;
  colour: Srgb;
  velocityMS: readonly [number, number, number]; // glTF coordinates, +Y up
  yawRad: number;
}

/** Launch one bounded sample of fresh chips from the named chisel's cutting edge at impact. */
export function chipSpray(cut: ChipCut, seed = 1, budget = 8) {
  if (!Number.isSafeInteger(seed) || !Number.isInteger(budget) || budget < 0 || budget > 16) {
    throw new RangeError("expected an integer seed and a spray budget in [0, 16]");
  }
  const chips: SprayChip[] = [];
  const burst = { chiselId: cut.chiselId, strike: cut.strike, chips };
  const totalKg = massKg(cut.chipsKg);
  if (!budget || !totalKg || !cut.cutJ) return burst;
  const wood = materials[cut.wood];
  const grades = diametersM.map((d, sizeClass) => {
    // Elongated chip with length 2d, width d and thickness d/4.
    const capacity = Math.floor(cut.chipsKg[sizeClass] / (.5 * d ** 3 * wood.densityKgM3));
    return { sizeClass, capacity, weight: cut.chipsKg[sizeClass] / d };
  }).filter(g => g.capacity > 0);
  const counts = allot(grades, budget, true);
  // Visual estimate: at most 0.01% of cutting work becomes translational energy of the new chips.
  const speedLimit = Math.min(2.5, Math.sqrt(2e-4 * cut.cutJ / totalKg));
  let hash = 2166136261;
  for (const char of `${cut.chiselId}:${cut.strike}:${seed}`) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
  for (const [i, { sizeClass }] of grades.entries()) {
    const d = diametersM[sizeClass], colour = powderColour(wood.colour, d);
    for (let j = 0; j < counts[i]; j++) {
      const key = hash ^ Math.imul(16 * sizeClass + j, 0x9e3779b1);
      const azimuth = 2 * Math.PI * seedFraction(key);
      const up = .35 + .5 * seedFraction(key ^ 1);
      const speed = speedLimit * (.55 + .45 * seedFraction(key ^ 2));
      const horizontal = speed * Math.sqrt(1 - up ** 2);
      chips.push({ sizeClass, widthM: d, lengthM: 2 * d, thicknessM: .25 * d, colour,
        velocityMS: [horizontal * Math.cos(azimuth), speed * up, horizontal * Math.sin(azimuth)],
        yawRad: 2 * Math.PI * seedFraction(key ^ 3) });
    }
  }
  return burst;
}
