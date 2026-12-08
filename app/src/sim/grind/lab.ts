// Headless experiments. Both benches use the public material, bed and drive interfaces.
import { chalkPair as openPair } from "../drive.ts";
import { MillSimulation } from "../sim.ts";
import { createWind } from "../wind.ts";
import { GrindBed, pairGeometry } from "./index.ts";
import type { MaterialId } from "./materials.ts";
import { massKg, passingKg } from "./distribution.ts";

export const productMeshM = 75e-6;
const chargeKg = 12;
const seed = 27;
const warmupMinutes = 15;
const measuredMinutes = 60;
export { openPair };

function chargeBed(material: MaterialId) {
  const bed = new GrindBed(material, seed);
  for (let shovel = 0; shovel < 6; shovel++) bed.feed(chargeKg / 6);
  return bed;
}

export const workingPair = (material: MaterialId) => material === "chalk" ? openPair : openPair === "n" ? "s" : "n";

function loadedMill(material: MaterialId, bed: GrindBed) {
  const pair = workingPair(material);
  const allIn = pair !== openPair;
  return new MillSimulation({
    wind: createWind({ speed10: 9, fromDeg: 90, turbulence: 0, gusts: [], meanderDeg: 0, shadow: true }),
    headingDeg: 90, cloth: allIn ? ["vol", "vol", "vol", "vol"] : ["halve", "vol", "halve", "vol"], initialRpm: 8.7, brakeRope: 1,
    engaged: { n: allIn || pair === "n", s: allIn || pair === "s" }, chopping: allIn, beds: { [pair]: bed },
  });
}

export function throughputTrial(material: MaterialId) {
  const bed = chargeBed(material), pair = workingPair(material);
  const mill = loadedMill(material, bed);
  const minutes = [];
  let prevAngle = mill.snapshot().angles[`spindle-${pair}`], prevWindJ = 0, prevLoadJ = 0, prevBedJ = 0;
  for (let minute = 1; minute <= warmupMinutes + measuredMinutes; minute++) {
    mill.advance(60);
    const s = mill.snapshot();
    const angle = s.angles[`spindle-${pair}`], absorbedJ = s.bedWorkJ[pair];
    const { productKg, retainedKg } = bed.clear(productMeshM);
    bed.feed(productKg); // restore holdup after weighing the product
    minutes.push({ minute, measured: minute > warmupMinutes, productKg, retainedKg,
      travelRad: angle - prevAngle, windJ: s.work.windJ - prevWindJ,
      grindingJ: s.work.grindingJ - prevLoadJ, bedJ: absorbedJ - prevBedJ });
    prevAngle = angle; prevWindJ = s.work.windJ; prevLoadJ = s.work.grindingJ; prevBedJ = absorbedJ;
  }
  const measured = minutes.filter(m => m.measured);
  const sum = (field: "productKg" | "travelRad" | "windJ" | "grindingJ" | "bedJ") =>
    measured.reduce((v, m) => v + m[field], 0);
  const seconds = measuredMinutes * 60;
  return { productKgh: sum("productKg") * 3600 / seconds, spindleRadS: sum("travelRad") / seconds,
    windKW: sum("windJ") / seconds / 1000, grindKW: sum("grindingJ") / seconds / 1000,
    specificKJkg: sum("bedJ") / sum("productKg") / 1000, bedJ: sum("bedJ"), driveGrindJ: sum("grindingJ"),
    bed: bed.snapshot(productMeshM), minutes };
}

export interface BatchSample { seconds: number; bins: Float64Array }
export function batchTrial(material: MaterialId, fixedRate?: number) {
  const bed = chargeBed(material), pair = workingPair(material);
  const mill = fixedRate === undefined ? loadedMill(material, bed) : undefined;
  const samples: BatchSample[] = [{ seconds: 0, bins: bed.distribution() }];
  let joules = 0, angle = 0;
  // Optional fixed-rate mode isolates the material; the report runs each batch on the real wind-driven branch.
  for (let seconds = 5; seconds <= 8 * 3600; seconds += 5) {
    if (mill) {
      mill.advance(5);
      const s = mill.snapshot();
      joules = s.bedWorkJ[pair]; angle = s.angles[`spindle-${pair}`];
    } else {
      joules += bed.step(5, fixedRate!, pairGeometry[pair]).workJ;
      angle += 5 * fixedRate!;
    }
    const bins = bed.distribution();
    samples.push({ seconds, bins });
    if (passingKg(bins, productMeshM) >= .9 * massKg(bins)) {
      return { material, pair, t90S: seconds, meanSpindleRadS: angle / seconds, joules, samples };
    }
  }
  throw new Error(`${material} did not reach 90% passing in eight simulated hours`);
}
