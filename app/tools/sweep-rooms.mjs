// node tools/sweep-rooms.mjs <area-sweep.json> [--log <out.tsv>]
// The kapperij rule's gate (release 12; the review, 5 Dec: "indoors = enclosed() OR inside an interior room box",
// on conditions): from area-sweep.mjs's 12-track sweep (41 points a track, 48 head directions a point; the build's own
// bakeIndoorsAt and the eye's room per view),
//  1. water, dyke, stage-ring and tail are 100% stage-exterior: every point outdoors and every view's room stage-exterior;
//  2. the kapperij track starts indoors: at u = 0, 0.025 and 0.05 the eye is indoors and no view's room is stage-exterior.
// Prints, and with --log writes, the per-point room log (track, u, indoors, the rooms its views took with their counts).
// Exit 1 if a condition fails, 2 if the sweep has no room per view (not a release 12 sweep).
import { readFileSync, writeFileSync } from "node:fs";

const [file, ...rest] = process.argv.slice(2);
if (!file) { console.error("usage: node tools/sweep-rooms.mjs <area-sweep.json> [--log out.tsv]"); process.exit(2); }
const opt = (k) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : null; };
const { report } = JSON.parse(readFileSync(file, "utf8"));
const OUTDOOR = ["water", "dyke", "stage-ring", "tail"], START = { track: "kapperij", us: [0, 0.025, 0.05] };
const roomsOf = (row) => {
  const out = {};
  for (const [k, n] of Object.entries(row.areas ?? {})) {
    const room = k.includes("|") ? k.split("|")[1] : null;
    if (!room) { console.error(`sweep-rooms: ${file} has no room per view ("${k}"): run area-sweep.mjs from a release 12 build`); process.exit(2); }
    out[room] = (out[room] ?? 0) + n;
  }
  return out;
};
const lines = ["track\tu\tindoors\trooms"], fails = [];
for (const [track, rows] of Object.entries(report)) {
  let outdoorsOk = 0;
  for (const row of rows) {
    const rooms = roomsOf(row), u = +row.u.toFixed(3);
    lines.push(`${track}\t${u}\t${row.indoors ? "in" : "out"}\t${Object.entries(rooms).map(([r, n]) => `${r}:${n}`).join(" ")}`);
    if (OUTDOOR.includes(track)) {
      const ok = !row.indoors && Object.keys(rooms).every((r) => r === "stage-exterior");
      if (ok) outdoorsOk++; else fails.push(`${track} u=${u}: ${row.indoors ? "indoors" : "outdoors"}, rooms ${JSON.stringify(rooms)} (expected outdoors, all stage-exterior)`);
    }
    if (track === START.track && START.us.some((s) => Math.abs(s - row.u) < 1e-6)) {
      const ok = row.indoors && !("stage-exterior" in rooms);
      if (!ok) fails.push(`${track} u=${u}: ${row.indoors ? "indoors" : "outdoors"}, rooms ${JSON.stringify(rooms)} (expected indoors, no stage-exterior)`);
    }
  }
  if (OUTDOOR.includes(track)) console.log(`${track}: ${outdoorsOk}/${rows.length} points outdoors and all stage-exterior`);
}
for (const s of START.us) if (!(report[START.track] ?? []).some((r) => Math.abs(r.u - s) < 1e-6)) fails.push(`${START.track} u=${s}: not in the sweep`);
for (const t of OUTDOOR) if (!report[t]) fails.push(`${t}: not in the sweep`);
console.log(lines.join("\n"));
if (opt("log")) writeFileSync(opt("log"), lines.join("\n") + "\n");
for (const f of fails) console.log(`FAIL ${f}`);
console.log(`ALL: ${fails.length} failing points (outdoor tracks ${OUTDOOR.join(", ")} all stage-exterior; ${START.track} indoors at u=${START.us.join("/")})`);
process.exit(fails.length ? 1 : 0);
