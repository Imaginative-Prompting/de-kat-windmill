// node tools/start-wind.ts [--out src/sim/data/start-wind.json] [--seconds 300] [--from 0.5] [--to 8] [--step 0.25]
// The lowest steady wind that starts the sails (release 13, item 5; design note, 5 Dec: on a calm
// steady wind the app showed 0 rpm). The mill as the app's tour opens it (bridge/session.ts WorkerMill: the virtual miller, TourMiller,
// winds the cap into the wind, sets the cloth for it, picks the load and the brake), at rest, on a STEADY wind at 10 m
// (no turbulence, no meander, no gusts) from the south, for --seconds of simulated time. A wind STARTS the sails when they
// break away from rest and reach 0.5 rpm within that time. Whether they then KEEP turning is recorded beside it, not
// counted: from 3.1 m/s the miller's load is "chalk" (rules.ts desiredLoad) and he puts the stones in once the sails are
// up to speed (release 13, after the drag refit: from 3.25 m/s they work at 4.7–7 rpm, a lull can still stall them at
// 3.75; before it they crawled at 0.4–1.9 rpm). The coarse grid shows whether starting is monotone in the wind; the
// threshold N is then bisected to 0.01 m/s between the fastest wind that doesn't start them and the slowest that does.
// The app reads N from the JSON (the reason line beside the rpm chip: "the sails need about N m/s"). CPU work: run it
// through
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { WorkerMill } from "../src/bridge/session.ts";
import { loadWeather } from "../src/sim/weather.ts";
import { tickHz } from "../src/sim/sim.ts";

const args = process.argv.slice(2);
const opt = (k: string, d: string) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const out = resolve(opt("out", "src/sim/data/start-wind.json"));
const seconds = Number(opt("seconds", "300")), from = Number(opt("from", "0.5")), to = Number(opt("to", "8")), step = Number(opt("step", "0.25"));
const fromDeg = 180;

interface Run { speed10: number; started: boolean; keepsTurning: boolean; endRpm: number; maxRpm: number; firstTurnS: number | null; action: string | null; brakeRope: number | null; cloth: string }
async function run(speed10: number): Promise<Run> {
  const weather = await loadWeather({ mode: "manual", manual: { speed10, fromDeg, turbulence: 0, meanderDeg: 0, gusts: [] } });
  const session = new WorkerMill({ mode: "tour", seed: 1 }, weather);
  const last60: number[] = [];
  let maxRpm = 0, firstTurnS: number | null = null;
  const perS = tickHz;
  for (let s = 0; s < seconds; s++) {
    session.advance(perS);
    const r = session.mill.snapshot();
    const rpm = Math.abs(r.rpm);
    maxRpm = Math.max(maxRpm, rpm);
    if (firstTurnS === null && rpm > 0.1) firstTurnS = s + 1;
    if (s >= seconds - 60) last60.push(rpm);
  }
  const r = session.mill.snapshot(), f = session.frame(0, false, { simulatedS: r.timeS, computeMs: 0, droppedWallS: 0 });
  const endRpm = Math.abs(r.rpm);
  return { speed10, started: maxRpm >= 0.5, keepsTurning: last60.every((x) => x > 0.1), endRpm: +endRpm.toFixed(3), maxRpm: +maxRpm.toFixed(3), firstTurnS,
    action: f.tour?.action ?? null, brakeRope: f.tour?.brakeRope ?? null, cloth: [...new Set(r.cloth)].join("/") };
}

const t0 = performance.now();
const grid: Run[] = [];
for (let v = from; v <= to + 1e-9; v += step) {
  const r = await run(+v.toFixed(3));
  grid.push(r);
  console.log(`${r.speed10.toFixed(2)} m/s: ${r.started ? `STARTS${r.keepsTurning ? "" : " (stalls again)"}` : "stays"}  end ${r.endRpm} rpm, max ${r.maxRpm}, first turn ${r.firstTurnS ?? "-"} s; miller ${r.action}, brake rope ${r.brakeRope}, cloth ${r.cloth}`);
}
// N: above it every grid wind starts the sails.
const lastStill = grid.map((r) => r.started).lastIndexOf(false);
if (lastStill === grid.length - 1) { console.error(`no wind up to ${to} m/s starts the sails`); process.exit(1); }
const monotone = grid.slice(0, Math.max(0, lastStill)).every((r) => !r.started) || grid.findIndex((r) => r.started) > lastStill;
let lo = lastStill >= 0 ? grid[lastStill].speed10 : from - step, hi = grid[lastStill + 1].speed10;
const bisect: Run[] = [];
while (hi - lo > 0.01) {
  const mid = +((lo + hi) / 2).toFixed(4);
  const r = await run(mid);
  bisect.push(r);
  console.log(`  bisect ${mid.toFixed(3)} m/s: ${r.started ? "STARTS" : "stays"} (end ${r.endRpm} rpm)`);
  if (r.started) hi = mid; else lo = mid;
}
const N = Math.ceil(hi * 100) / 100;
const result = {
  what: "The lowest steady 10 m wind that starts the sails from rest at full cloth under the tour's virtual miller (tools/start-wind.ts).",
  when: new Date().toISOString(),
  startsAboveMs: N,
  criterion: `from rest, the rpm reaches 0.5 within ${seconds} s simulated (keepsTurning: above 0.1 rpm through the last 60 s)`,
  steadyAboveMs: (() => { const i = grid.map((r) => r.started && r.keepsTurning).lastIndexOf(false); return i < grid.length - 1 ? grid[i + 1].speed10 : null; })(),
  wind: { kind: "manual, steady: turbulence 0, meander 0, no gusts", fromDeg },
  startMonotoneOnGrid: monotone,
  grid, bisect,
};
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify(result, null, 1) + "\n");
console.log(`N = ${N} m/s (starting ${monotone ? "is" : "is NOT"} monotone on the grid); ${((performance.now() - t0) / 1000).toFixed(0)} s; wrote ${out}`);
