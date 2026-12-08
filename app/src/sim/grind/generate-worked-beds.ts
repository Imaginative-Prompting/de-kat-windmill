// Offline only. Run from the project root with node app/src/sim/grind/generate-worked-beds.ts.
import { writeFileSync } from "node:fs";
import { MillSimulation } from "../sim.ts";
import { filmedHeadingDeg, morningWeather } from "../weather.ts";
import { GrindBed } from "./bed.ts";
import { pairGeometry, ringCount, sectorCount } from "./geometry.ts";
import { productMeshM } from "./lab.ts";
import { chalkPair } from "../drive.ts";

// The open chalk pair and the Red Room's (pairs.room on the dimension sheet).
const redPair = chalkPair === "n" ? "s" : "n";

// Use the calibrated 11:00–13:00 drive replay (working drag already included) to get
// spindle travel over IMG_2036. With equal wheel ratios the two spindles have the same
// speed when engaged. Preparing the Red Room's charge is a separate, hypothetical prior run.
const weather = morningWeather();
const mill = new MillSimulation({ wind: weather.wind, headingDeg: filmedHeadingDeg, brakeRope: 1,
  initialRpm: 8, engaged: { n: chalkPair === "n", s: chalkPair === "s" } });
mill.advance(47 * 60 + 35);
const start = mill.snapshot().angles[`spindle-${chalkPair}`];
mill.advance(10);
const spindleRadS = (mill.snapshot().angles[`spindle-${chalkPair}`] - start) / 10;
if (!(spindleRadS > 0)) throw new Error("morning replay did not drive the open pair");

// As in the throughput bench, keep 12 kg in circulation through a 75 µm sieve.
// Return to the same runner phase at each weighing, nearest a minute at this speed.
const turns = Math.max(1, Math.round(spindleRadS * 60 / (2 * Math.PI)));
const intervalS = turns * 2 * Math.PI / spindleRadS;
function workedCharge(material: "chalk" | "red-ochre", pair: "n" | "s") {
  const bed = new GrindBed(material);
  function replenish(kg: number) {
    // A miller shovelling from a fixed station at the curb. Same radial split as bed.feed.
    bed.feed(.65 * kg, undefined, { sector: 0, ring: ringCount - 1 });
    bed.feed(.35 * kg, undefined, { sector: 0, ring: ringCount - 3 });
  }
  replenish(12);
  let previous: number[][] | undefined;
  for (let cycles = 1; cycles <= 2000; cycles++) {
    bed.step(intervalS, spindleRadS, pairGeometry[pair]);
    const cells = Array.from({ length: sectorCount * ringCount }, (_, i) =>
      [...bed.cellDistribution(Math.floor(i / ringCount), i % ringCount)]);
    // Compare the entire spatial and size distribution at the same instant in successive cycles.
    if (previous) {
      let changeKg = 0;
      for (const [i, cell] of cells.entries()) for (const [j, kg] of cell.entries()) changeKg += Math.abs(kg - previous[i][j]);
      if (changeKg < 1e-7) {
        console.log(material, { cycles, changeKg, spindleRadS, intervalS, fines20Kg: bed.snapshot(20e-6).passingKg });
        // Save SI kg to 0.1 µg; an empty radial strip needs no bins.
        return cells.map(cell => cell.some(kg => kg >= 5e-11) ? cell.map(kg => Number(kg.toFixed(10))) : []);
      }
    }
    previous = cells;
    replenish(bed.clear(productMeshM).productKg);
  }
  throw new Error(material + " failed to converge");
}
const data = { chalk: workedCharge("chalk", chalkPair), "red-ochre": workedCharge("red-ochre", redPair) };
const rows = Object.entries(data).map(([key, cells]) =>
  '  "' + key + '": [\n    ' + cells.map(cell => JSON.stringify(cell)).join(",\n    ") + "\n  ]");
writeFileSync(new URL("../data/worked-beds.json", import.meta.url), "{\n" + rows.join(",\n") + "\n}\n");
