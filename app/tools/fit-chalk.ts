// node tools/fit-chalk.ts [--write] [--target 5.75] [--lo 40000] [--hi 90000]
// The open chalk pair's working drag (chalk-fit.json emptyBedNmPerRadS2, drive.ts: c × spindle rate², on top of the
// runners' rolling friction), fitted to the footage WITH the charge the app's mill carries. Release 13, 5 Dec: the first
// fit (CALIBRATION.md) was made on an empty bed and then stood for ALL the working drag in the clip; since aa79619 (30 Nov
// 18:51) every session starts with a worked 12 kg chalk charge on that bed (grind/worked-bed.ts), whose grinding torque the
// bed model adds on top, so the drag was counted twice: on the filmed morning the app's mill fell from 6 to ~1.5 rpm in
// 5 min against the footage's 5–6.5. The coefficient is now the working drag the bed model doesn't resolve.
// The fit: the running equilibrium at the filmed moment's modelled wind (the replay's reference at 12:20:14, 4.10 m/s from
// 181°, held steady: no turbulence, meander or gusts), the cap at the filmed heading, full cloth, the open pair in with the
// session's worked beds (sessionBed, the seeds WorkerMill gives them at seed 1), approached on the running branch from
// above as the working-rpm lab does; c bisected until the last minute's mean is --target (the middle of the footage's 5–6.5). The
// replay's gust timing is synthetic (CALIBRATION.md), so the five seconds constrain the mean, not one gust's phase: with the
// charge a fixed-control mill can't ride the replay's lulls (they stall it for good), which a miller never lets happen.
// Checked beside it: the app itself, the tour miller on the replay from the filmed moment for 30 min, and the same from rest.
// The loose start (breakawayNm, 3.05 m/s) doesn't involve the stones and isn't refitted.
// --write puts the rounded coefficient and its provenance into src/sim/data/chalk-fit.json. CPU only.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import chalkFit from "../src/sim/data/chalk-fit.json" with { type: "json" };
import { MillSimulation, tickHz } from "../src/sim/sim.ts";
import { chalkPair } from "../src/sim/drive.ts";
import { filmedHeadingDeg, filmedOffsetS, loadWeather, morningWeather } from "../src/sim/weather.ts";
import { createWind } from "../src/sim/wind.ts";
import { sessionBed } from "../src/sim/grind/worked-bed.ts";
import { WorkerMill } from "../src/bridge/session.ts";

const args = process.argv.slice(2);
const opt = (k: string, d: string) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const target = Number(opt("target", "5.75")), write = args.includes("--write");
let lo = Number(opt("lo", "40000")), hi = Number(opt("hi", "90000"));
const fitPath = fileURLToPath(new URL("../src/sim/data/chalk-fit.json", import.meta.url));
const fit = chalkFit as { emptyBedNmPerRadS2: number };
const old = fit.emptyBedNmPerRadS2;

const beds = () => ({ n: sessionBed("n", chalkPair === "n" ? "chalk" : "red-ochre", 1), s: sessionBed("s", chalkPair === "s" ? "chalk" : "red-ochre", 2) });
const ref = morningWeather().referenceAt(filmedOffsetS);
/** The running equilibrium at the filmed moment's wind, held steady: the last minute's mean rpm after 10 min from `rpm0`. */
function steady(c: number, rpm0 = 8) {
  fit.emptyBedNmPerRadS2 = c;
  const wind = createWind({ speed10: ref.speed10, fromDeg: ref.fromDeg, turbulence: 0, meanderDeg: 0, gusts: [], shadow: true });
  const m = new MillSimulation({ wind, headingDeg: filmedHeadingDeg, brakeRope: 1, initialRpm: rpm0, beds: beds(), engaged: { n: chalkPair === "n", s: chalkPair === "s" } });
  m.advance(600);
  let mean = 0;
  for (let i = 0; i < 120; i++) { m.advance(0.5); mean += m.snapshot().rpm / 120; }
  return mean;
}
/** The app: the tour miller on the replayed wind from the filmed moment, opened working (6 rpm) or at rest after a calm. */
async function app(c: number, fromRest: boolean, seconds = 1800) {
  fit.emptyBedNmPerRadS2 = c;
  const replay = await loadWeather({ mode: "replay-2026-11-30", replayOffsetS: filmedOffsetS });
  let s: WorkerMill;
  if (fromRest) {
    s = new WorkerMill({ mode: "tour", seed: 1 }, await loadWeather({ mode: "manual", manual: { speed10: 1, fromDeg: 225, turbulence: 0, meanderDeg: 0, gusts: [] } }));
    s.advance(20 * tickHz);
    s.setWeather(replay); // the one tap
  } else s = new WorkerMill({ mode: "tour", seed: 1 }, replay);
  let sum = 0, min = Infinity, settledMin = Infinity, under3 = 0, declutches = 0, prev = "", firstWorkingS: number | null = null;
  for (let t = 0; t < seconds; t++) {
    s.advance(tickHz);
    const r = s.mill.snapshot(), x = Math.abs(r.rpm);
    const action = s.frame(0, false, { simulatedS: r.timeS, computeMs: 0, droppedWallS: 0 }).tour?.action ?? "";
    if (firstWorkingS === null && action === "chalk" && x >= 5) firstWorkingS = t + 1;
    if (firstWorkingS !== null) { sum += x; min = Math.min(min, x); if (t > firstWorkingS + 120) settledMin = Math.min(settledMin, x); if (x < 3) under3++; }
    if (prev === "chalk" && action === "starting") declutches++;
    prev = action;
  }
  const n = firstWorkingS === null ? 0 : seconds - firstWorkingS + 1;
  return { firstWorkingS, mean: n ? sum / n : 0, min: n ? min : 0, settledMin: Number.isFinite(settledMin) ? settledMin : null, under3S: under3, declutches };
}

const t0 = performance.now();
const steps: { c: number; rpm: number }[] = [];
const sLo = steady(lo), sHi = steady(hi);
if (!(sLo > target && sHi < target)) { console.error(`c ${lo}..${hi} doesn't bracket ${target} rpm (${sLo.toFixed(2)}, ${sHi.toFixed(2)})`); process.exit(1); }
while (hi - lo > 50) {
  const mid = (lo + hi) / 2, rpm = steady(mid);
  steps.push({ c: Math.round(mid), rpm: +rpm.toFixed(3) });
  console.log(`c ${mid.toFixed(0)}: ${rpm.toFixed(3)} rpm steady at ${ref.speed10.toFixed(2)} m/s`);
  if (rpm > target) lo = mid; else hi = mid;
}
const c = Math.round((lo + hi) / 2 / 100) * 100;
const eq = steady(c), eqBelow = steady(c, target - 0.3);
const open = await app(c, false), tap = await app(c, true);
const f2 = (v: number | null) => (v === null ? "-" : v.toFixed(2));
const appLine = (a: typeof open) => `working from ${a.firstWorkingS ?? "never"} s: mean ${f2(a.mean)}, min ${f2(a.min)} (after 2 min ${f2(a.settledMin)}), ${a.under3S} s under 3 rpm, ${a.declutches} declutches`;
const summary = `c = ${c} (was ${old}): steady ${eq.toFixed(2)} rpm at ${ref.speed10.toFixed(2)} m/s from ${ref.fromDeg.toFixed(0)}° (from below: ${eqBelow.toFixed(2)}); ` +
  `the app on the replay, 30 min: opened working ${appLine(open)}; from rest after the tap ${appLine(tap)}`;
console.log(`${summary}; ${((performance.now() - t0) / 1000).toFixed(0)} s`);
if (write) {
  const json = JSON.parse(readFileSync(fitPath, "utf8"));
  json.emptyBedNmPerRadS2 = c;
  json.charge = { what: "the session's worked beds (grind/worked-bed.ts sessionBed, seeds 1 and 2), the open pair engaged", chalkBedKg: beds()[chalkPair].bedKg };
  json.provenance = { ...json.provenance,
    chargeRefit: `${new Date().toISOString()} (release 13, tools/fit-chalk.ts): refitted WITH the session's worked chalk charge on the open bed. ` +
      `The ${old} fit was made on an empty bed and stood for all the working drag in the clip; the worked charge (aa79619, 30 Nov) ` +
      `adds its grinding torque on top, so the drag was counted twice and the app's filmed morning fell from 6 to ~1.5 rpm in 5 min. ` +
      `Target: the running equilibrium at the filmed moment's modelled wind, ${target} rpm (the middle of the footage's 5–6.5). ${summary}.`,
    chargeRefitSteps: steps };
  writeFileSync(fitPath, JSON.stringify(json, null, 2) + "\n");
  console.log(`wrote ${fitPath}`);
}
