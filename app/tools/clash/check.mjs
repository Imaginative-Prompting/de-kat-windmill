// The clash gate (WP-27): node tools/clash/check.mjs <file.glb> [--reference <source.glb>] [--out <dir>] [--no-stills] [--quick]
// From app/. Static clashes, clashes through the machine's whole motion, tooth clearance at every sampled angle, and the
// camera tracks against their near-plane box; then report.json, report.md (worst first) and a still of each top clash
// (review/clash/). Exit code 1 if anything not on tools/clash/allowed.json clashes, or if the model fails integrity: a
// contract part missing or empty, a gear pair unmeasured or never near, and (with --reference, the GLB it was packed from)
// mesh, closed-mesh or triangle counts or part bounds drifting from the source. Run it through gpu.py (the stills
// open a quiet browser): python3 ../../pipelines/lyric-video/tools/gpu.py run --kind stills --who <you> --label "windmill clash gate" -- node tools/clash/check.mjs ../blender/out/mill-grey.glb
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deriveAllGateZones } from "../gate-zones.ts";
import { gateIds } from "../../src/model/gate.ts";
import { cameraClearances, gearClearances, integrity, loadModel, modelStats, motionClashes, motionStates, staticClashes } from "./analyze.ts";
import { buildTracks } from "../../src/tour/tracks.ts";
import { makeProbe } from "../../src/model/probe.ts";
import { phasedRoom } from "../../src/model/phased.ts";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const argv = process.argv.slice(2);
const file = argv.find((a) => !a.startsWith("--"));
const flag = (k) => argv.includes(`--${k}`);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
if (!file) { console.error("usage: node tools/clash/check.mjs <file.glb> [--reference <source.glb>] [--out <dir>] [--no-stills] [--quick]"); process.exit(2); }
const out = resolve(opt("out", join(app, "../review/clash")));
mkdirSync(out, { recursive: true });
const t0 = Date.now();
const log = (s) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0).padStart(4)} s] ${s}`);
const allowed = JSON.parse(readFileSync(join(app, "tools/clash/allowed.json"), "utf8")).allowed;
const sha = createHash("sha256").update(readFileSync(file)).digest("hex");

const model = await loadModel(resolve(file), join(app, "../spec/drive.json"));
// Each stage gate's reach zones, derived from this model (tools/gate-zones.ts): its swing follows the rule in every state.
model.gates = deriveAllGateZones(model);
const gates = gateIds(model.mill.parts);
const gateProblem = gates.flatMap((id) => !model.gates[id] ? [`${id}: a hinged gate the zones couldn't be derived for`]
  : !model.gates[id].openClear ? [`${id}: the open gate is within reach of the sails or the tail`] : []).join("; ");
for (const id of gates) if (model.gates[id]) log(`${id}: reach zones ${model.gates[id].zones.map(([a, b]) => `${a}°..${b}°`).join(", ")}; open gate ${model.gates[id].openClear ? "clear at every yaw" : "REACHED"}`);
const stats = modelStats(model);
log(`${file}: sha ${sha.slice(0, 16)}, ${stats.meshes} meshes (${stats.closed} closed), ${stats.triangles} triangles, ${model.mill.parts.size} parts`);
// A packed GLB is checked against the source it was packed from: nothing may have collapsed, vanished or moved.
const refFile = opt("reference");
let refStats;
if (refFile) {
  refStats = modelStats(await loadModel(resolve(refFile), join(app, "../spec/drive.json")));
  log(`reference ${refFile}: ${refStats.meshes} meshes (${refStats.closed} closed), ${refStats.triangles} triangles`);
}

const statics = staticClashes(model, allowed);
log(`static: ${statics.length} clashing pairs`);

const states = motionStates(model, flag("quick") ? { perTooth: 2, capStepDeg: 15 } : {});
let last = 0;
const motions = motionClashes(model, states, allowed, (i, n) => { if (Date.now() - last > 15000) { last = Date.now(); log(`motion: ${i}/${n} states`); } });
log(`motion: ${states.length} states, ${motions.length} clashing pairs`);

const gears = gearClearances(model, states);
log(`gears: ${gears.map((g) => `${g.pair} min ${(g.minClearanceM * 1000).toFixed(1)} mm over ${g.samples} angles`).join("; ")}`);
const broken = integrity(model, stats, gears, refStats);
log(broken.length ? `INTEGRITY: ${broken.length} failure(s): ${broken.slice(0, 4).join("; ")}${broken.length > 4 ? " …" : ""}` : "integrity: ok");

// The camera tracks, fitted to this model exactly as the app's bake fits them.
const probe = makeProbe(model.mill);
const tracks = buildTracks(model.mill, { room: phasedRoom(model.rig, probe, 8), sees: (e, a, r) => probe.sees(e, a, r) });
const cams = cameraClearances(model, tracks, [0, -101]);
log(`cameras: ${cams.filter((c) => !c.ok).length} of ${cams.length} tracks fail`);

// ── Report ─────────────────────────────────────────────────────────────────────────────────────
// A motion entry that only repeats a static clash (same meshes, no deeper) adds nothing: the static one stands for it.
const staticDepth = new Map(statics.map((c) => [`${c.a}|${c.meshA}|${c.b}|${c.meshB}`, c.depthM]));
const newInMotion = motions.filter((c) => { const d = staticDepth.get(`${c.a}|${c.meshA}|${c.b}|${c.meshB}`); return d === undefined || c.depthM > d + 0.001; });
const clashes = [...statics, ...newInMotion].sort((a, b) => b.depthM - a.depthM || b.crossings - a.crossings);
const bad = clashes.filter((c) => !c.allowed);
const report = {
  glb: file, sha256: sha, when: new Date().toISOString(), seconds: Math.round((Date.now() - t0) / 1000),
  integrity: broken, reference: refFile ? { glb: refFile, stats: { meshes: refStats.meshes, closed: refStats.closed, triangles: refStats.triangles } } : null,
  stats: { meshes: stats.meshes, closed: stats.closed, triangles: stats.triangles },
  counts: {
    integrityFailures: broken.length,
    static: statics.filter((c) => !c.allowed).length, motion: newInMotion.filter((c) => !c.allowed).length,
    allowed: clashes.length - bad.length, gearPairsBelowZero: gears.filter((g) => g.minClearanceM <= 0).length,
    camerasFailing: cams.filter((c) => !c.ok).length, motionStates: states.length,
    // The stage gate: a hinged one without its zones, or an open one anything can reach, fails.
    stageGate: gateProblem ? 1 : 0,
  },
  stageGate: gates.length ? Object.fromEntries(gates.map((id) => [id, model.gates[id] ? { zones: model.gates[id].zones, openClear: model.gates[id].openClear } : "no zones"])) : null,
  notTested: model.mill.parts.get("brake-lever") && !Number.isFinite(Number(model.mill.parts.get("brake-lever").userData?.swing_deg))
    ? ["brake lever on/off: part:brake-lever has no hinge (swing_deg/axis) in its extras"] : [],
  clashes: bad, allowedContacts: clashes.filter((c) => c.allowed), gears, cameras: cams,
};
writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 1));
const mm = (m) => `${(m * 1000).toFixed(1)} mm`;
const xyz = (p) => `(${p.map((v) => v.toFixed(2)).join(", ")})`;
const md = [
  `# Clash report: ${file.split("/").pop()}`, "",
  `sha-256 ${sha.slice(0, 16)}… · ${report.when} · ${report.seconds} s · ${states.length} motion states`, "",
  `${stats.meshes} meshes (${stats.closed} closed), ${stats.triangles} triangles${refFile ? `; reference ${refFile.split("/").pop()}: ${refStats.meshes} (${refStats.closed} closed), ${refStats.triangles}` : " (no --reference: drift from the source not checked)"}`, "",
  ...(broken.length ? ["## INTEGRITY FAILURES (the model can't be trusted to this gate)", "", ...broken.map((b) => `- ${b}`), ""] : []),
  `| | Count |`, `|---|---|`,
  `| Integrity failures | ${broken.length} |`,
  `| Static clashing pairs | ${report.counts.static} |`, `| Clashes in motion | ${report.counts.motion} |`,
  `| Allowed contacts | ${report.counts.allowed} |`, `| Gear pairs touching or overlapping | ${report.counts.gearPairsBelowZero} |`,
  `| Camera tracks failing | ${report.counts.camerasFailing} of ${cams.length} |`, "",
  ...(report.notTested.length ? ["**Not tested:** " + report.notTested.join("; "), ""] : []),
  `## Clashes, worst first`, "",
  `| # | Parts | Meshes | Depth | Crossings | Where (world m) | When |`, `|---|---|---|---|---|---|---|`,
  ...bad.slice(0, 200).map((c, i) => `| ${i + 1} | ${c.a} × ${c.b} | ${c.meshA} × ${c.meshB} | ${c.depthM > 0 ? mm(c.depthM) : (c.coplanar ? "coplanar" : "surfaces cross")} | ${c.crossings} | ${xyz(c.at)} | ${c.kind === "static" ? "static" : `${c.state.label} (${c.samples} states)`} |`),
  "", `## Gears: minimum tooth clearance over ${gears[0]?.samples ?? 0} angles`, "",
  `| Mesh | Minimum clearance | At sail angle | Where |`, `|---|---|---|---|`,
  ...gears.map((g) => `| ${g.pair} | ${mm(g.minClearanceM)}${g.minClearanceM <= 0 ? " **overlap**" : ""} | ${g.atSailDeg.toFixed(2)}° | ${xyz(g.at)} |`),
  "", `## Camera tracks (position and near-plane box, every 5 cm, 8 machine phases, cap at rest and at 191°)`, "",
  `| Track | Closest surface | Needs | Inside a solid | Where | At | OK |`, `|---|---|---|---|---|---|---|`,
  ...cams.map((c) => `| ${c.track} | ${mm(c.minClearanceM)} | ${mm(c.neededM)} | ${c.inside ? "yes" : "no"} | ${xyz(c.at)} | u ${c.atU.toFixed(2)}, ${c.phase} | ${c.ok ? "ok" : "**fail**"} |`),
  "", `## Allowed contacts`, "", ...(report.allowedContacts.length ? report.allowedContacts.map((c) => `- ${c.a} × ${c.b}: ${mm(c.depthM)} (${c.allowed})`) : ["None."]), "",
];
writeFileSync(join(out, "report.md"), md.join("\n"));
log(`wrote ${join(out, "report.json")} and report.md: ${bad.length} clashes, ${report.counts.camerasFailing} camera tracks failing`);

if (!flag("no-stills") && bad.length) {
  const { stills } = await import("./stills.mjs");
  await stills({ app, glb: resolve(file), out, clashes: bad.slice(0, Number(opt("stills", 20))) });
  log(`stills: ${Math.min(bad.length, Number(opt("stills", 20)))} in ${out}`);
}
if (gateProblem) log(`stage gate: ${gateProblem}`);
process.exit(broken.length || bad.length || report.counts.camerasFailing || report.counts.gearPairsBelowZero || gateProblem ? 1 : 0);
