// From the project root: node app/tools/simlab.ts [scenario ...] [--out directory]
import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { tmpdir } from "node:os";
import { measuredMorning, knmiUrl } from "../src/sim/knmi.ts";
import { fileURLToPath } from "node:url";
import { chalkPair, partAngles, TAU } from "../src/sim/drive.ts";
import type { DriveState } from "../src/sim/drive.ts";
import { MillSimulation } from "../src/sim/sim.ts";
import { filmedHeadingDeg, filmedOffsetS, morningWeather } from "../src/sim/weather.ts";
import { sessionBed } from "../src/sim/grind/worked-bed.ts";
import { TourMiller } from "../src/sim/miller/index.ts";
import { createWind } from "../src/sim/wind.ts";
import type { Gust } from "../src/sim/wind.ts";

const normalOut = fileURLToPath(new URL("../../local/simlab/", import.meta.url));
const shaftIds = ["windshaft", "upright-shaft", "spindle-n", "spindle-s", "camshaft"] as const;
const chargeDamping = 1000 / partAngles(6 * TAU / 60, 0)["spindle-s"] ** 2;
function charge(s: Readonly<DriveState>) {
  return { n: chargeDamping * Math.abs(s.spindleRate.n), s: chargeDamping * Math.abs(s.spindleRate.s) };
}
type Stones = "loose" | "chalk" | "both";
const engages = (stones: Stones) => ({ n: stones === "both" || (stones === "chalk" && chalkPair === "n"),
  s: stones === "both" || (stones === "chalk" && chalkPair === "s") });
function weather(speed10: number, gusts: Gust[] = []) {
  return createWind({ speed10, fromDeg: 90, turbulence: 0, meanderDeg: 0, gusts, shadow: true });
}

interface Scenario {
  id: string; title: string; wind: number; duration: number; stones: Stones;
  rpm?: number; yaw?: number; brake?: boolean; gusts?: Gust[]; engageAllAt?: number;
}
const scenarios: Scenario[] = [
  { id: "start-bft4", title: "Start from rest at Beaufort 4", wind: 6, stones: "chalk", duration: 180 },
  { id: "start-7", title: "Start loose at 7 m/s", wind: 7, stones: "loose", duration: 180 },
];
for (const wind of [5, 7, 9]) for (const stones of ["loose", "both"] as const) {
  scenarios.push({ id: `steady-${wind}-${stones}`, title: `${wind} m/s with ${stones === "both" ? "both pairs engaged" : "both pairs out"}`,
    wind, stones, duration: 240, rpm: 6 });
}
scenarios.push(
  { id: "gust", title: "A 3 m/s gust across the working mill", wind: 6, stones: "chalk", rpm: 6,
    gusts: [{ start: 60, duration: 22, deltaMps: 3 }], duration: 150 },
  { id: "brake-6rpm", title: "Apply the vang at 6 rpm", wind: 7, rpm: 6, stones: "chalk", brake: true, duration: 30 },
  { id: "cap-30deg", title: "Cap facing 30° off the wind", wind: 7, rpm: 6, stones: "both", yaw: 30, duration: 240 },
  { id: "wind-from-behind", title: "Wind from behind a turning rotor", wind: 7, rpm: 6, stones: "loose", yaw: 180, duration: 120 },
  { id: "all-bft5", title: "Engage both runner pairs and the chopping tub", wind: 9, stones: "loose", engageAllAt: 20, duration: 180 },
);
export const scenarioNames = [...scenarios.map(s => s.id), "working-rpm", "morning-replay", "breakaway"];
type Row = Record<string, number | string>;
interface Series { label: string; points: [number, number][] }
interface Panel { unit: string; lines: Series[] }
const palette = ["#0072B2", "#D55E00", "#009E73"]; // Okabe–Ito, with distinct line styles.
const textInk = "#202529";
const escape = (s: string) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const fmt = (v: number) => Number(v.toFixed(2)).toString();

function chart(title: string, detail: string, xLabel: string, panels: Panel[]) {
  const left = 76, right = 766, panelHeight = 176;
  const height = 102 + panels.length * panelHeight;
  const parts = [`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 ${height}" role="img" aria-labelledby="title desc">
<title id="title">${escape(title)}</title><desc id="desc">${escape(detail)}</desc>
<rect width="800" height="${height}" fill="white"/><g fill="${textInk}" font-family="system-ui,sans-serif">
<text x="26" y="32" font-size="22" font-weight="600">${escape(title)}</text>
<text x="26" y="55" font-size="13">${escape(detail)}</text>`];
  for (const [i, { unit, lines }] of panels.entries()) {
    const top = 103 + i * panelHeight, bottom = top + 112;
    const pts = lines.flatMap(l => l.points);
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const xmin = Math.min(...xs), xmax = Math.max(...xs);
    const ymin = Math.min(0, ...ys), ymax = Math.max(0, ...ys);
    const extent = Math.max(1e-3, ymax - ymin), floor = ymin < 0 ? ymin - .04 * extent : 0;
    const ceiling = ymax + .04 * extent;
    const x = (v: number) => left + (right-left) * (v - xmin) / (xmax - xmin || 1);
    const y = (v: number) => bottom - (bottom-top) * (v - floor) / (ceiling - floor);
    parts.push(`<text x="26" y="${top - 11}" font-size="14" font-weight="600">${escape(unit)}</text>`);
    for (let k = 0; k <= 4; k++) {
      const val = floor + k * (ceiling - floor) / 4, py = y(val), xv = xmin + k * (xmax - xmin) / 4;
      parts.push(`<path d="M${left} ${py}H${right}" stroke="#d8dee1"/>
<text x="${left - 9}" y="${py + 4}" font-size="11" text-anchor="end">${fmt(val)}</text>
<text x="${x(xv)}" y="${bottom + 16}" font-size="11" text-anchor="middle">${fmt(xv)}</text>`);
    }
    if (ymin < 0 && ymax > 0) parts.push(`<path d="M${left} ${y(0)}H${right}" stroke="#777"/>`);
    for (const [j, line] of lines.entries()) {
      const style = `stroke="${palette[j]}" stroke-width="2" fill="none" stroke-dasharray="${["none", "7 3", "2 3"][j]}"`;
      const points = line.points.map(([vx, vy]) => `${x(vx).toFixed(2)},${y(vy).toFixed(2)}`).join(" ");
      parts.push(`<polyline points="${points}" ${style}/>`);
      if (line.label) {
        const lx = 288 + 166 * j;
        parts.push(`<path d="M${lx} ${top - 15}h22" ${style}/><text x="${lx + 27}" y="${top - 11}" font-size="12">${escape(line.label)}</text>`);
      }
    }
  }
  parts.push(`<text x="420" y="${height - 9}" font-size="13" text-anchor="middle">${escape(xLabel)}</text></g></svg>\n`);
  return parts.join("\n");
}
async function output(dir: string, name: string, rows: Row[], svg: string) {
  const columns = Object.keys(rows[0]);
  const data = rows.map(row => columns.map(k => {
    const v = row[k];
    if (typeof v === "number") {
      if (!Number.isFinite(v)) throw new Error(`non-finite value for ${k}`);
      return Number(v.toPrecision(12));
    }
    return '"' + v.replaceAll('"', '""') + '"';
  }).join(","));
  await mkdir(dir, { recursive: true });
  await Promise.all([writeFile(resolve(dir, name + ".csv"), [columns.join(","), ...data, ""].join("\n")),
    writeFile(resolve(dir, "plot.svg"), svg)]);
}

async function trace(sc: Scenario, dir: string) {
  const m = new MillSimulation({ wind: weather(sc.wind, sc.gusts), headingDeg: 90 + (sc.yaw ?? 0), brakeRope: sc.brake ? 0 : 1,
    initialRpm: sc.rpm ?? 0, engaged: engages(sc.stones), grindingNm: charge });
  const rows: Row[] = [];
  const interval = sc.brake ? 1/24 : .25;
  let firstStop: number | null = null;
  for (let i = 0; i <= Math.round(sc.duration / interval); i++) {
    if (i > 0) m.advance(interval);
    const s = m.snapshot();
    if (s.timeS === sc.engageAllAt) m.setControls({ engaged: engages("both"), chopping: true });
    const row: Row = { time_s: s.timeS, wind10_mean_mps: sc.wind, hub_mps: s.hubWind.speed, hub_from_deg: s.hubWind.fromDeg,
      cap_yaw_rad: s.angles.cap, back_wind: Number(s.windFromBehind), rpm: s.rpm, passes_per_min: s.sailPassesPerMinute,
      tip_speed_ratio: s.tipSpeedRatio, thrust_N: s.thrustN, brake_heat_J: s.brakeHeatJ,
      chisel_strikes: s.chisel.reduce((sum, c) => sum + c.strikes, 0) };
    for (const id of shaftIds) {
      const sh = s.shafts[id];
      row[id + "_rad_s"] = sh.omega; row[id + "_Nm"] = sh.torqueNm; row[id + "_kW"] = sh.powerW / 1000;
    }
    Object.assign(row, s.work, { kinetic_J: s.kineticJ, initial_kinetic_J: s.initialKineticJ });
    const w = s.work;
    row.energy_residual_J = w.windJ + w.windingJ - w.brakeJ - w.meshJ - w.bearingsJ - w.grindingJ - w.rollingJ -
      w.choppingJ - w.clutchJ - w.pawlJ - (s.kineticJ - s.initialKineticJ);
    rows.push(row);
    if (sc.brake && firstStop === null && s.rpm === 0) firstStop = s.timeS;
  }
  const series = (key: string, label = ""): Series => ({ label, points: rows.map(r => [+r.time_s, +r[key]]) });
  const panels: Panel[] = [{ unit: "Hub wind (m/s)", lines: [series("hub_mps")] }, { unit: "Sail speed (rpm)", lines: [series("rpm")] },
    { unit: "Shaft power (kW)", lines: [series("windshaft_kW", "Windshaft"), series(`spindle-${chalkPair}_kW`, "Chalk spindle"), series("camshaft_kW", "Camshaft")] }];
  if (sc.brake) panels.push({ unit: "Brake heat (J)", lines: [series("brake_heat_J")] });
  const detail = `${sc.wind} m/s at 10 m · full cloth · ${sc.stones === "loose" ? "starts loose" : sc.stones === "chalk" ? "open chalk pair engaged" : "both pairs engaged"} · ${sc.brake ? "brake applied" : "brake released"}`;
  await output(dir, "trace", rows, chart(sc.title, detail, "Simulation time (s)", panels));
  const last = rows[rows.length - 1];
  return `${sc.id}: ${fmt(+last.rpm)} rpm at ${sc.duration} s` + (firstStop === null ? "" : `, first zero at ${fmt(firstStop)} s`);
}

// The session's worked beds (the app's mill opens with them; the chalk fit carries them since release 13).
const sessionBeds = () => ({ n: sessionBed("n", chalkPair === "n" ? "chalk" : "red-ochre", 1), s: sessionBed("s", chalkPair === "s" ? "chalk" : "red-ochre", 2) });
const modes = ["loose", "chalk-empty", "chalk-charge", "chalk-worked"] as const;
type Mode = typeof modes[number];
function trimMill(speed: number, rpm: number, mode: Mode) {
  return new MillSimulation({ wind: weather(speed), initialRpm: rpm, brakeRope: 1,
    engaged: engages(mode === "loose" ? "loose" : "chalk"), grindingNm: mode === "chalk-charge" ? charge : undefined,
    beds: mode === "chalk-worked" ? sessionBeds() : undefined });
}
function minute(m: MillSimulation) {
  let rpm = 0, tsr = 0, hub = 0, power = 0;
  for (let i = 0; i < 120; i++) {
    m.advance(0.5);
    const s = m.snapshot();
    rpm += s.rpm / 120; tsr += s.tipSpeedRatio / 120; hub += s.hubWind.speed / 120; power += s.shafts.windshaft.powerW / 120;
  }
  return { rpm, tsr, hub, power };
}

async function workingBand(dir: string) {
  const rows: Row[] = [];
  for (const mode of modes) for (const target of [5, 5.75, 6.5]) {
    // Approach on the already-running branch, as in the footage. Inertia can keep a transient near the target
    // for minutes, so repeat the solution from a perturbed speed and check two independent final windows.
    let lo = 1, hi = 10;
    for (let k = 0; k < 15; k++) {
      const mid = (lo + hi) / 2, mill = trimMill(mid, target, mode);
      mill.advance(240);
      if (minute(mill).rpm > target) hi = mid; else lo = mid;
    }
    const speed = (lo + hi) / 2, m = trimMill(speed, target + 0.15, mode);
    m.advance(600);
    const a = minute(m), b = minute(m);
    if (Math.abs(b.rpm - target) > .04 || Math.abs(a.rpm - b.rpm) > .015) {
      // With the worked charge the loaded branch has a floor (release 13: ~5.5 rpm): below it no wind holds the target.
      if (mode === "chalk-worked" && Math.abs(a.rpm - b.rpm) <= .05 && b.rpm > target) {
        rows.push({ mode, target_rpm: target, wind10_mps: "", hub_mps: "", tip_speed_ratio: "", mean_rpm: b.rpm, previous_mean_rpm: a.rpm, mean_rotor_kW: "", floor_rpm: b.rpm });
        continue;
      }
      throw new Error(`steady trim failed for ${mode} at ${target} rpm: last means ${a.rpm}, ${b.rpm}`);
    }
    rows.push({ mode, target_rpm: target, wind10_mps: speed, hub_mps: b.hub, tip_speed_ratio: b.tsr,
      mean_rpm: b.rpm, previous_mean_rpm: a.rpm, mean_rotor_kW: b.power/1000 });
  }
  const labels = ["Loose", "Chalk empty bed", "Chalk with lab charge", "Chalk with the worked charge"];
  const lines = (key: string): Series[] => modes.map((mode, i) => ({ label: labels[i],
    points: rows.filter(r => r.mode === mode && r.wind10_mps !== "").map(r => [+r.target_rpm, +r[key]]) }));
  await output(dir, "wind-band", rows, chart("Full cloth at the filmed 5–6.5 rpm",
    "Steady east wind · full cloth · running equilibria · charge is an estimated test load", "Target sail speed (rpm)",
    [{ unit: "Wind at 10 m (m/s)", lines: lines("wind10_mps") }, { unit: "Tip-speed ratio at hub", lines: lines("tip_speed_ratio") }]));
  return modes.map(mode => {
    const all = rows.filter(r => r.mode === mode), match = all.filter(r => r.wind10_mps !== ""), floor = all.find(r => r.floor_rpm !== undefined);
    return `${mode}: ${fmt(+match[0].wind10_mps)}–${fmt(+match.at(-1)!.wind10_mps)} m/s at 10 m for ${fmt(+match[0].target_rpm)}–${fmt(+match.at(-1)!.target_rpm)} rpm; ` +
      `TSR ${fmt(+match[0].tip_speed_ratio)}–${fmt(+match.at(-1)!.tip_speed_ratio)}${floor ? `; no steady ${fmt(+floor.target_rpm)} rpm (the loaded branch's floor is ${fmt(+floor.floor_rpm)} rpm)` : ""}`;
  }).join("\n");
}

async function morningRun(dir: string) {
  // The app's mill (release 13): the session's worked charge, worked by the tour miller, who takes the stones out when a
  // lull stalls them and puts them back once the sails are up to speed (with fixed controls the charge stalls for good).
  const weather = morningWeather();
  const mill = new MillSimulation({ wind: weather.wind, headingDeg: filmedHeadingDeg, initialRpm: 8, brakeRope: 1, engaged: engages("chalk"), beds: sessionBeds() });
  const miller = new TourMiller(mill, weather);
  const rows: Row[] = [];
  for (let t = 0; t <= 7200;) {
    const snap = mill.snapshot(), ref = weather.referenceAt(t);
    rows.push({ time_s: t, time_utc: new Date((weather.originUnix! + t) * 1000).toISOString(),
      reference_10m_mps: ref.speed10, gust_ceiling_10m_mps: ref.gust10, from_deg: ref.fromDeg,
      hub_mps: snap.hubWind.speed, rpm: snap.rpm, tip_speed_ratio: snap.tipSpeedRatio,
      chalk_spindle_Nm: snap.shafts[`spindle-${chalkPair}`].torqueNm, aero_kW: snap.shafts.windshaft.powerW/1000,
      rolling_J: snap.work.rollingJ, grinding_J: snap.work.grindingJ });
    if (t === 7200) break;
    const dt = t >= filmedOffsetS && t < filmedOffsetS + 6 ? .25 : 2;
    miller.advance(dt); t += dt;
  }
  const clip = rows.filter(r => +r.time_s >= filmedOffsetS && +r.time_s <= filmedOffsetS + 5);
  const line = (values: Row[], key: string, label = ""): Series =>
    ({ label, points: values.map(r => [(+r.time_s)/60, +r[key]]) });
  await output(dir, "replay", rows, chart("De Kat on the morning of 30 November", weather.source +
    " · the session's worked charge · the tour miller · cap facing 191°", "Minutes since 11:00 CET", [
    { unit: "Wind (m/s)", lines: [line(rows, "reference_10m_mps", "10 m reference"), line(rows, "hub_mps", "Hub wind")] },
    { unit: "Sail speed (rpm)", lines: [line(rows, "rpm", "Two-hour replay"), line(clip, "rpm", "Filmed interval")] },
  ]));
  const values = clip.map(r => +r.rpm);
  return `morning-replay: ${fmt(Math.min(...values))}–${fmt(Math.max(...values))} rpm over IMG_2066; ${weather.source}`;
}

async function breakawayRun(dir: string) {
  const rows: Row[] = [];
  for (let i = 24; i <= 36; i++) {
    const speed = i / 10;
    const run = (initialRpm: number) => {
      const mill = new MillSimulation({ wind: weather(speed), brakeRope: 1, initialRpm });
      mill.advance(30);
      return mill.snapshot().rpm;
    };
    rows.push({ wind10_mps: speed, from_rest_rpm: run(0), already_turning_rpm: run(3) });
  }
  const lines = ["from_rest_rpm", "already_turning_rpm"].map((key, i) => ({
    label: ["From rest", "Initially 3 rpm"][i],
    points: rows.map(r => [+r.wind10_mps, +r[key]] as [number, number]),
  }));
  await output(dir, "startup", rows, chart("Loose mill breakaway", "Full cloth · brake released · speed after 30 seconds",
    "Steady wind at 10 m (m/s)", [{ unit: "Sail speed (rpm)", lines }]));
  return `breakaway: first moving run at ${rows.find(r => +r.from_rest_rpm > 0)?.wind10_mps} m/s`;
}

export async function runScenario(id: string, root = normalOut) {
  if (id === "breakaway") return breakawayRun(resolve(root, id));
  if (id === "morning-replay") return morningRun(resolve(root, id));
  if (id === "working-rpm") return workingBand(resolve(root, id));
  const sc = scenarios.find(s => s.id === id);
  if (!sc) throw new Error(`unknown scenario "${id}"; see --list`);
  return trace(sc, resolve(root, id));
}

const replayPath = fileURLToPath(new URL("../src/sim/data/morning-2026-11-30.json", import.meta.url));

/** One-shot publication check. Incomplete station hours leave the existing replay intact. */
export async function refreshKnmi(fetcher = globalThis.fetch, path = replayPath) {
  const response = await fetcher(knmiUrl, { signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error("KNMI response " + response.status);
  const measured = measuredMorning(await response.text());
  if (!measured) return "KNMI morning observations incomplete; replay retained.";
  const data = JSON.stringify(measured, null, 2) + "\n";
  if (await readFile(path, "utf8") === data) return "KNMI station replay is current.";
  const scratch = await mkdtemp(resolve(tmpdir(), "windmill-knmi-"));
  try {
    const file = resolve(scratch, "morning.json");
    await writeFile(file, data);
    await rename(file, path);
  } finally { await rm(scratch, { recursive: true, force: true }); }
  return "Replaced the replay with nine measured station hours. Re-run the morning calibration and review the fit.";
}

if (import.meta.main) {
  let root = normalOut;
  const ids: string[] = [];
  const args = process.argv.slice(2);
  if (args.length === 1 && args[0] === "--refresh-knmi") {
    console.log(await refreshKnmi());
    process.exit(0);
  }
  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--list") { console.log(scenarioNames.join("\n")); process.exit(0); }
    else if (args[i] === "--out") {
      if (!args[i+1]) throw new Error("--out requires a directory");
      root = resolve(args[++i]);
    } else ids.push(args[i]);
  }
  for (const id of ids.length ? ids : scenarioNames) console.log(await runScenario(id, root));
}
