import { surfaceMasks } from "./surface-masks.mjs";
// node tools/proof.mjs <dist> <out-dir> [--desktop | --phone-portrait] [--query "bake=off"] [--only 2036-f57-dust,2053] [--no-rolls] [--outlines]
//   --outlines (the placement gate's first step, 1 Dec): for each solved camera, the model's placed objects as an id
//   image (depth-tested) and their census into <out-dir>/<id>/; tools/placement-sheet.py draws them over the frame.
//   [--sweep "water.strength=0,1;water.waveSlope=0.5,1"]: after each proof's own still, one more per combination of
//   those test-hook uniforms (window.__windmill.<path>.value), as <id>-sweep-<k>.png with sweep.json (calibration).
// WP-23's proof is the app: phone-size stills from the solved cameras (IMG_2036 f57 at the open runners, IMG_2037 on
// the drive floor, IMG_2065 from across the Zaan), with the machine posed as in the frame, the baked light (lightmaps
// and probes), the phone tier's maps and Neutral tone mapping all live. Writes <id>-app.png per proof and proof.json;
// tools/proof-sheet.py puts each beside the frame and the bake's Cycles render. Through

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { createHash } from "node:crypto";
import { materialAlbedos } from "./material-albedo.mjs";
import { quietBrowser } from "../../tools/browser.mjs";

const { webkit, chromium } = await quietBrowser();
const args = process.argv.slice(2);
const [distArg, outArg] = args.filter((a, i) => !a.startsWith("--") && !["--query", "--only", "--sweep"].includes(args[i - 1]));
const sweepArg = args.includes("--sweep") ? args[args.indexOf("--sweep") + 1] : null;
const sweep = sweepArg ? sweepArg.split(";").map((d) => { const [k, v] = d.split("="); return v.split(",").map((x) => [k.trim(), Number(x)]); })
  .reduce((acc, axis) => acc.flatMap((c) => axis.map((kv) => [...c, kv])), [[]]) : [];
const sweepLog = [];
const only = args.includes("--only") ? new Set(args[args.indexOf("--only") + 1].split(",")) : null;
if (!distArg || !outArg) { console.error("usage: node tools/proof.mjs <dist> <out-dir> [--desktop]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg), repo = resolve(import.meta.dirname, "../..");
// The model this run renders (the placement gate refuses a census made from another: the review, 1 Dec).
const glbSha = existsSync(join(dist, "models/mill-grey.glb")) ? createHash("sha256").update(readFileSync(join(dist, "models/mill-grey.glb"))).digest("hex") : null;
mkdirSync(out, { recursive: true });
const json = (f) => JSON.parse(readFileSync(join(repo, f), "utf8"));

const c2036 = json("local/bake/cameras_2036_director.json").frames.find((f) => f.frame === 57);
// The open pair's runner 2036's camera faces (the ground-floor swap, 1 Dec: runner-s-2; the old solve's runner-n-2), and
// its bearing round its spindle as the solve gives it.
const front2036 = (c2036.front_runner ?? "part:runner-n-2").replace(/^part:/, ""), side2036 = front2036.split("-")[1];
const bearing2036 = c2036[`runner_${side2036}2_bearing_deg`] ?? c2036.runner_n2_bearing_deg;
// The runner the camera projection saw in a frame, at the roll it measured there (the stones slip on the bed, so the
// roll isn't the bearing's): the projected face texture sits on the stone as it was then. --no-rolls keeps the
// kinematic roll (a comparison).
const motion2036 = json("local/projection/2036/motion.json");
const rollsAt = (frame) => {
  const m = motion2036.find((f) => f.frame === frame);
  return m && !args.includes("--no-rolls") ? { [`runner-${side2036}-${m.runner}`]: m.rollDeg } : undefined;
};
const c2037 = json("local/bake/cameras_2037_director.json").frames[0];
const c2065 = json("blender/out/match_cameras.json")["2065"];
// IMG_2058, the mill from the dyke path to the north-north-east (the same solve set as 2065; one of the exterior
// projection's sources, so its projected surfaces match by construction and the rest is the test: sails, stage, light).
const c2058 = json("blender/out/match_cameras.json")["2058"];
// Regions the sheet measures against the frame (luminance percentiles and mean Lab inside each): a name and the
// library material(s) it is (by name; several as "a|b"), masked from the same camera.
const OUTSIDE = { water: "env-zaan-water", reeds: "env-foreground-reeds", sails: "ext-sailcloth|sail-lattice", building: "exterior-projected" };
// From inside: what the windows and doors show (the library's outdoor mask and the sky; "@outdoors").
const INSIDE = { outdoors: "@outdoors" };
// The panes: what a window shows through its glass (the pixels a pane is the visible surface of, mullions and frames
// not; "@glass"). The review, 2 Dec: the Red Room's amber through its south window (the f596: lin Y 0.151, R/B 1.97,
// the bake's measure of the panes) and f1629's window glass, on the same masks as every other region.
const PANES = { panes: "@glass" };
// IMG_2053, the kapperij's chopping tub from the north walkway (the bake's landmark solve, settled by overlay d502e89).
const c2053 = json("local/bake/cameras_2053_director.json").frames[0];
// An OpenCV solve (rvec/tvec, K) as holdCamera's pose: the camera's centre, yaw/pitch/roll in bake_area.py's
// cam_R_from_ypr convention, the lens on a 36 mm sensor, horizontal fit. (From the 2053 director camera's rvec it gives
// its stored pos and ypr to 4 decimals.)
const fromOpenCV = (f, K, width) => {
  const r = f.rvec, th = Math.hypot(...r), k = r.map((v) => v / th), c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  const R = [[c + k[0] * k[0] * C, k[0] * k[1] * C - k[2] * s, k[0] * k[2] * C + k[1] * s],
    [k[1] * k[0] * C + k[2] * s, c + k[1] * k[1] * C, k[1] * k[2] * C - k[0] * s],
    [k[2] * k[0] * C - k[1] * s, k[2] * k[1] * C + k[0] * s, c + k[2] * k[2] * C]];
  const t = f.tvec, pos = [0, 1, 2].map((j) => -(R[0][j] * t[0] + R[1][j] * t[1] + R[2][j] * t[2]));
  const fwd = R[2], right = R[0], deg = 180 / Math.PI;
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const r0 = cross(fwd, [0, 0, 1]), n = Math.hypot(...r0), right0 = r0.map((v) => v / n), up0 = cross(right0, fwd);
  return { pos, ypr: [(Math.atan2(fwd[0], fwd[1]) * deg + 360) % 360, Math.asin(fwd[2]) * deg, Math.atan2(dot(right, up0), dot(right, right0)) * deg],
    f_mm: (36 * K[0][0]) / width };
};
// Release 6, every area against a real reference. The stage close up: the material library's exterior projection solves (4K video
// frames, the 0.5x lens).
const ext = json("local/projection/exterior/cameras.json");
// The Red Room through its viewing window: IMG_2053's rr_* frames (OpenCV solves; the south spindle's turn from rest as
// the projection posed it). rr_t10.5 isn't used: a wreath in the foreground hides a third of it.
const redroom = json("local/projection/kapperij-redroom/cameras.json");
const rrOpenCV = (key) => { const f = redroom.frames.find((x) => x.key === key); return { ...fromOpenCV(f, redroom.K, redroom.width), spindleSDeg: f.spindle_s_yaw_deg, file_rel: f.file_rel, rms_px: f.rmsPx4k ?? f.rms_px }; };
// Since the ground-floor swap (1 Dec) the Red Room frames are the bake's layout-B solves (the Red Room north):
// a direct pose and lens, and the front runner's bearing round its spindle. The projection's OpenCV frames (south) remain
// for a model before the swap.
const rrB = existsSync(join(repo, "local/bake/cameras_2042_rr_solve.json")) ? json("local/bake/cameras_2042_rr_solve.json") : {};
const rr = (key) => {
  const b = rrB[key];
  if (!b?.front_runner) return rrOpenCV(key);
  const front = b.front_runner.replace(/^part:/, ""), side = front.split("-")[1];
  return { pos: b.pos, ypr: b.ypr, f_mm: b.f_mm, file_rel: b.file_rel, rms_px: b.rms_px, front, side, bearing: b[`runner_${side}2_bearing_deg`] };
};
// The drive entry (IMG_2052) and the cap and upper floors (Commons photographs, 2011), as the bake solves
// them: local/bake/cameras_r6.json, keyed by proof id, { file_rel, width, height, pos, ypr, f_mm, sail_roll_deg?,
// cap_yaw_deg?, track?, source: "his" | "commons", commons? (the manifest's local_file, when file_rel is a crop) }.
const r6 = existsSync(join(repo, "local/bake/cameras_r6.json")) ? json("local/bake/cameras_r6.json") : {};
// The placement coverage set (the bake, 1 Dec): more of the frames solved so every placed object is seen by
// some camera; cameras_r6.json's schema plus "area" ("drive-floor", …). Outline pass only (no Cycles renders, not in the
// release proof sheets).
const coverage = existsSync(join(repo, "local/bake/cameras_coverage.json")) ? json("local/bake/cameras_coverage.json") : {};
const commons = json("local/material-refs/wikimedia_dekat_cap/wikimedia_manifest.json");
// The app's tracks (src/tour/tracks.ts): a solve naming another ("upper") gets its area's default (the light follows
// the held camera's room once loaded).
const TRACKS = new Set([...readFileSync(join(repo, "app/src/tour/tracks.ts"), "utf8").matchAll(/\bid: "([a-z-]+)", section:/g)].map((m) => m[1]));
const commonsLabel = (c) => {
  const m = commons.find((e) => e.local_file === (c.commons ?? c.file_rel));
  return m ? `Commons (${m.date.slice(0, 4)}): ${m.title.replace(/^File:/, "")}, ${m.author}, ${m.license}` : "Commons";
};
// What a comparison with the frame showed, against the solve it was made on (its rms): the sheet prints the camera's
// lens and rms, then this, or, when the camera has been re-solved since (another rms), that it needs looking at again,
// never a judgement of an older solve (1 Dec: notes written for the first solves stood on re-solved cameras).
const SEEN = {
  // 2042, 2051, 2052-t25 judged on the release 6 hotfix (model eda45dc, the material library 707120e, the bake 38a6ef6); the rest
  // on drop 2 (e3c3dff) with the material library's 2e0be1f and the bake's 784a6fc.
  "2042-f93": [147.28, "frames the stage as the footage does: the tall mint wall and its window, the chevron deck, the rail, the winding wheel edge-on by its tail; the wheel a little farther off than the footage's (near the lens is approximate)"],
  "2051-f195": [22.7, "the model's 5-corner refit: frames as in the footage (the mint wall and its window, the deck's chevron, the rail). Beyond the rail the footage shows the village (red roofs, a wind turbine) where the app shows water and the far-shore card"],
  "rr-t11.5": [160.4, "the outer runner (runner-s-2) seen obliquely as in the footage, a little right of it; green posts in front where the camera looks through a glass pane (its reflections are not the room)"],
  "rr-t11.0": [147.0, "as rr-t11.5: the outer runner oblique as the footage's, a little right; through a glass pane"],
  "2052-t29": [58.8, "not yet the same view: the footage looks down past the DANGER sign and the stair rails onto the floor, the app across under the stone wheel"],
  "2052-t25": [81.8, "roughly the view (the open door, the thatch's eave over the tall mint wall), offset: the eye stands farther back; the pale-blue door leaf, open on the left, isn't in the app (a dark opening)"],
  "c-bovenwiel": [75.0, "the same subject (the brake wheel over the wallower, from below), framed approximately; the mill in 2011, lit by the photographer's flash (hard frontal light, the iron band's glare): compare shapes and materials, not light levels"],
  "c-vangbalk": [136.8, "the same subject (the brake beam by the brake wheel), framed approximately; the mill in 2011, lit by the photographer's flash: compare shapes and materials, not light levels"],
  "c-achtkant": [173.6, "the same wall (the octagon's post and its cross braces over the thatch), framed approximately; the mill in 2011"],
};
const noteOf = (id, cam) => {
  const rms = cam.rms_px, head = `camera: f ${cam.f_mm.toFixed(1)} mm, rms ${rms == null ? "not recorded" : `${rms.toFixed(0)} px`}`;
  const s = SEEN[id];
  if (!s) return head;
  return rms != null && Math.abs(rms - s[0]) < 0.01 ? `${head}; ${s[1]}` : `${head}; re-solved since it was last compared with the frame (then rms ${s[0].toFixed(0)} px): look again`;
};
// Release 6's regions, from each view's census (what fills it).
// The skirt (the mint wall at stage level) in either form: projected, or since drop 2 (e3c3dff) modelled clapboards in
// ext-mill-paint/skirt-green; paint is the rest of the paint (rails, tail, winding wheel).
const STAGE = { deck: "exterior-projected/stage-deck", thatch: "exterior-projected/thatch-body", skirt: "exterior-projected/stage-skirt|ext-mill-paint/skirt-green",
  paint: "ext-mill-paint/rail-white|ext-mill-paint/zaans-green|ext-mill-paint/wheel-red" };
// The runner: both stones (the bake's verdict, 1 Dec: the foreground oblique stone is the OUTER runner; since the
// ground-floor swap the Red Room is the north pair, its stones wearing kapperij-projected/runner-n-1, runner-n-2 and the
// bed kapperij-projected/bed-n (the material library's renames, 1 Dec), or red-room-pigment where nothing is projected).
const REDROOM = { runner: "kapperij-projected/runner-[ns]-|red-room-pigment/runner-ochre", bed: "kapperij-projected/bed-[ns]", timber: "weathered-oak" };
const CAP = { thatch: "cap-interior-thatch", frame: "cap-structural-timber/frame-oak", "brake-wheel": "cap-brake-wheel", cogs: "drive-gear-cogs",
  windshaft: "cap-windshaft-iron", floor: "cap-structural-timber/upper-floor-pine", curb: "cap-structural-timber/curb-greased" };
const DRIVE = { "stone-wheel": "drive-projected/stone-wheel", walls: "kapperij-timber/wall-boards", timber: "cap-structural-timber", floor: "drive-floor-boards" };
// What a solve's view shows when its source doesn't say (IMG_2052 at 25 s is still on the stage, at the door).
// gf-2053-rr-corridor (the stance at the gap's mouth, f596/598): the open bed's curb and chalk and the gap's floor, the
// surfaces the material library calibrates against the frame there (2 Dec: the dust switch's acceptance, measured on these masks).
const REGIONS_OF = { "2052-t25": STAGE,
  "gf-2053-rr-corridor": { ...INSIDE, ...PANES, curb: "chalk-bed-curb/curb", "bed-chalk": "chalk-bed-curb/bed", floor: "runner-floor-boards/" } };
// Coverage re-solved these same stage photographs. Keep their stage masks with
// the newer pose; each ID owns one still, one mask set and one manifest row.
const stageFrames = new Map([["2042-f93", "i2042_f0093"], ["2051-f195", "i2051_f0195"]]);
const PROOFS = [
  // face: the projected runner face the sheet measures against the frame (ΔE00 inside its visible pixels).
  { id: "2036-f57", track: "runners-open", aspect: 16 / 9, cam: c2036, runnerBearing: bearing2036, bearingOf: [front2036, `spindle-${side2036}`],
    rolls: rollsAt(57), face: front2036, regions: INSIDE,
    frame: "local/projection/2036/frame-00057.png", cycles: "review/bake/runners-n_cycles_ref.png" },
  // The same camera with the simulation running: the open pair in work (the Tour miller), its chalk dust in the air.
  { id: "2036-f57-dust", track: "runners-open", aspect: 16 / 9, cam: c2036, live: true, time: "11:47",
    frame: "local/projection/2036/frame-00057.png", cycles: "review/bake/runners-n_cycles_ref.png" },
  { id: "2037", track: "drive-loop", aspect: 16 / 9, cam: c2037, regions: INSIDE,
    frame: "local/material-refs/ref_2037_drive.png", cycles: "review/bake/drive-floor_cycles_ref.png" },
  // No "panes" here: at f1629 no pane survives the masks' shrink at this view's scale (it measured nothing: 2 Dec).
  { id: "2053", track: "red-room", aspect: 16 / 9, cam: c2053, regions: INSIDE,
    frame: "local/material-refs/ref_2053_kapperij.png", cycles: "review/bake/ground-floor-rest_cycles_ref.png" },
  { id: "2065", track: "water", aspect: 4 / 3, cam: c2065, capYawDeg: c2065.cap_yaw_deg, sailDeg: c2065.sail_roll_deg,
    regions: OUTSIDE, frame: "data/capture-2026-11-30/IMG_2065.jpeg", cycles: "review/bake/stage-exterior_cycles_ref.png" },
  // No Cycles render exists for this view: the sheet is the frame and the app.
  { id: "2058", track: "dyke", aspect: 4 / 3, cam: c2058, capYawDeg: c2058.cap_yaw_deg, sailDeg: c2058.sail_roll_deg,
    regions: OUTSIDE, frame: "data/capture-2026-11-30/IMG_2058.jpeg", cycles: null },
  // Release 6. Cycles renders at these cameras are the bake's (review/bake/r6/); the sheet shows a gap until
  // each lands.
  // Notes print on the sheet: what in a view is the camera's, not the model's, so a gap list doesn't take it for a gap.
  ...Array.from(stageFrames, ([id, key]) => {
    const cam = coverage[id] ?? ext[key];
    return { id, track: "stage-ring", aspect: cam.width && cam.height ? cam.width / cam.height : 16 / 9, cam,
      capYawDeg: cam.cap_yaw_deg, sailDeg: cam.sail_roll_deg, regions: STAGE, frame: cam.file_rel,
      solve: coverage[id] ? "local/bake/cameras_coverage.json#" + id : "local/projection/exterior/cameras.json#" + key,
      cycles: coverage[id] ? null : `review/bake/r6/${key}_cycles.png`, note: cam.note ?? noteOf(id, cam) };
  }),
  ...["rr_t11.5", "rr_t11.0"].map((k) => ({ id: k.replace("_", "-"), track: "red-room", aspect: 16 / 9, cam: rr(k),
    ...(rr(k).front ? { runnerBearing: rr(k).bearing, bearingOf: [rr(k).front, `spindle-${rr(k).side}`] } : { spindle: ["spindle-s", rr(k).spindleSDeg] }),
    regions: REDROOM, frame: rr(k).file_rel, cycles: `review/bake/r6/${k}_cycles.png`,
    note: rr(k).front ? `${noteOf(k.replace("_", "-"), rr(k))}; ${rr(k).front} at ${rr(k).bearing}° round its spindle as the layout-B solve has it`
      : `${noteOf(k.replace("_", "-"), rr(k))}; spindle-s at ${rr(k).spindleSDeg}° as the projection posed it` })),
  ...Object.entries(r6).map(([id, c]) => ({ id, track: TRACKS.has(c.track) ? c.track : c.source === "commons" ? "cap-orbit" : "drive-loop", aspect: c.width / c.height,
    cam: c, capYawDeg: c.cap_yaw_deg, sailDeg: c.sail_roll_deg, regions: REGIONS_OF[id] ?? (c.source === "commons" ? CAP : DRIVE), frame: c.file_rel,
    frameLabel: c.source === "commons" ? commonsLabel(c) : undefined, cycles: `review/bake/r6/${id}_cycles.png`, note: noteOf(id, c) })),
  ...Object.entries(coverage).filter(([id]) => !stageFrames.has(id)).map(([id, c]) => ({ id, coverage: true, track: TRACKS.has(c.track) ? c.track : "drive-loop", aspect: c.width / c.height,
    cam: c, capYawDeg: c.cap_yaw_deg, sailDeg: c.sail_roll_deg, regions: REGIONS_OF[id] ?? (c.area === "drive-floor" ? DRIVE : INSIDE), frame: c.file_rel,
    frameLabel: `the frame (coverage, ${c.area ?? "?"})`, cycles: null, note: `${noteOf(id, c)}; ${c.note ?? ""}` })),
];

const ids = new Set();
for (const { id } of PROOFS) {
  if (ids.has(id)) throw Error("Duplicate proof camera " + id + " would overwrite its images");
  ids.add(id);
}

function readHeldView() {
  const W = window.__windmill, camera = W.view.camera;
  return { frame: W.stats.frames, position: camera.position.toArray(), quaternion: camera.quaternion.toArray(),
    projection: camera.projectionMatrix.toArray(), rigAngles: W.readAngles(), bearing: W.runnerBearing(),
    eyeRoom: W.eye?.()?.room?.id ?? null, eyeTint: W.bakeTint?.value.toArray() ?? null };
}

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const srv = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const desktop = args.includes("--desktop");
// Keep the solved vertical FOV. A portrait capture is a centre crop of the source frame.
const portrait = !desktop && args.includes("--phone-portrait");
const browser = await (desktop ? chromium : webkit).launch();
const results = [];
// The placement gate's objects: every part but the machinery and the building's structure (and each obj:* node inside
// one, once the props are split per object: contract "Placed objects"). Each placement sheet prints this list.
const NOT_OBJECTS = /^(base|bed-[ns]|brake-(blocks|lever|wheel)|cam-wheel|camshaft|cap|cap-frame|chisel-\d|curb|floor-\d|ground|kapperij-frame|lantern|lower-wallower|pestle-\d|reeds-(north|south)|runner-frame-[ns]|runner-[ns]-\d|sail-\d|sails|shed|skyline-backdrop|spindle-[ns]|spoorbalk|stage|stamperpotten|stone-wheel-[ns]|sweeps-[ns]|tail|thatch|tub|tub-ratchet|upright-shaft|wallower|water|weeg|wervelbalk-[ns]|winding-wheel|windshaft|drying-shed|quay|dock)$/;
const outlines = args.includes("--outlines");
// Named surface regions (spec/surface-regions.json, the review 2 Dec): a camera listed there takes its regions, its
// people boxes and its turning exclusion from it, so every lane's pair is judged on the same surfaces.
const SURFACE = existsSync(join(repo, "spec/surface-regions.json")) ? json("spec/surface-regions.json").cameras ?? {} : {};
for (const p of PROOFS) if (SURFACE[p.id]) { p.regions = SURFACE[p.id].regions; p.surface = SURFACE[p.id]; }
// A coverage camera is the outline pass's, unless --only names it (2 Dec: gf-2053-rr-corridor's still and masks).
for (const p of PROOFS.filter((p) => (!only || only.has(p.id)) && !(outlines && p.live) && (outlines || !p.coverage || !!only?.has(p.id)))) {
  const h = portrait ? 844 : 540, w = portrait ? 390 : Math.round(h * p.aspect);
  if (portrait && ["st-2046-thatch","st-2051-cap"].includes(p.id)) {
    p.regions = { ...p.regions, thatch: "exterior-projected/thatch-body|cut reed bundles|green net binding", capReeds: "ext-reed-thatch/mossy" };
  }
  if (portrait && p.id === "st-2046-thatch") p.regions.skirt = STAGE.skirt;
  if (args.includes("--plinth") && ["st-2046-thatch","2052-t25"].includes(p.id)) {
    p.regions = { ...p.regions, plinth: { object: "part:weeg", material: "ext-shed-cladding/tarred-boarding" } };
  }
  if (args.includes("--cap-bays")) {
    p.regions = { ...p.regions,
      capBlue: { object: "part:cap", material: "ext-mill-paint/cap-blue" },
      whiteRibs: { object: "part:cap", material: "ext-mill-paint/rail-white" } };
  }
  const ctx = await browser.newContext(desktop ? { viewport: { width: w, height: h } } : { viewport: { width: w, height: h }, deviceScaleFactor: portrait ? 3 : 2, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  // --query "k=v&…": more page parameters (a comparison: bake=off, water=flat, sky=hdri).
  const extra = (args.includes("--query") ? `&${args[args.indexOf("--query") + 1]}` : "") + (outlines ? "&bake=off&shafts=off" : "");
  // A live proof runs the simulation on the morning it was filmed, from the photo's time (IMG_2036: 11:47).
  await page.goto(`http://127.0.0.1:${srv.address().port}/?${p.live ? `weather=filmed&time=${p.time}&sound=off&` : "sim=off&sound=off&"}track=${p.track}${extra}`);
  await page.waitForFunction(() => /^textures/.test(window.__windmill?.looks?.library ?? "") && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
  // A live proof: let the simulation run until the open pair is in work and its dust hangs in the air, then hold.
  if (p.live) {
    await page.waitForFunction(() => window.__windmill.library.status.fullDetailAt != null, null, { timeout: 120000 }).catch(() => {});
    await page.waitForFunction(() => { const D = window.__windmill.dust(); if (!D) return false; const a = D.points.geometry.attributes.color.array; let n = 0; for (let i = 3; i < a.length; i += 4) if (a[i] > 0) n++; return n > 150; }, null, { timeout: 90000 }).catch(() => {});
  }
  // The stage gates as open as the frame shows them: the camera's labels' swingDeg (spec/placement/<camera>.json; release 10,
  // the review), so the id pass and the placement gate see the same leaf.
  const labelFile = join(repo, "spec/placement", `${p.id}.json`);
  p.gates = existsSync(labelFile) ? Object.fromEntries((JSON.parse(readFileSync(labelFile, "utf8")).objects ?? [])
    .filter((o) => typeof o.swingDeg === "number" && /^(part:)?stage-gate[\w-]*$/.test(o.id)).map((o) => [o.id.replace(/^part:/, ""), o.swingDeg])) : {};
  const posed = await page.evaluate((p) => {
    const W = window.__windmill;
    // The tour's attract mode off (it starts after 7 idle seconds and can fade the page to black under a held camera:
    // 2 Dec, a camera's later masks, past 7 s, came out darkened and lost most of their pixels).
    W.tour.idleSeconds = 1e9; W.tour.idle = 0;
    // The part highlight off: it's interface, not the model. A caption (on arriving at a track, or 7.6 s after the reveal)
    // pulses its parts at moments the proof doesn't choose: it saves their materials as it starts and puts them back as
    // it ends, so a pulse that began on one mask put that mask's black back over the next one's white (2 Dec, the final
    // build: the drive cameras' cam-wheel masks came out empty, 128-385k px down to 77-415), and mid-pulse a still is
    // tinted orange. As visible-set.mjs and two-load-proof.mjs have it.
    if (W.highlighter) { W.highlighter.pulse = () => {}; W.highlighter.set = () => {}; W.highlighter.clear(); }
    if (p.live) {
      W.holdCamera({ pos: p.cam.pos, ypr: p.cam.ypr, f_mm: p.cam.f_mm, aspect: p.aspect });
      document.body.classList.add("clean");
      W.caption.hide?.();
      return { sail: 0, bearing: W.runnerBearing(), live: true };
    }
    W.freeze(true);
    // The reeds' sway at one instant every run: its clock stops when the machine is held, so it otherwise stopped
    // wherever loading left it (2065's reeds differed in 38% of their pixels between two runs of one build).
    W.wind.time.value = 0;
    let sail = p.sailDeg ?? 0;
    // The runners where the frame has them: scan the sail angle for runner n-2's bearing round its spindle.
    if (p.runnerBearing != null) {
      let best = { err: 1e9, sail: 0 };
      for (let s = 0; s < 1080; s += 0.5) {
        W.pose({ sailDeg: s, capYawDeg: p.capYawDeg ?? 0 });
        const b = p.bearingOf ? W.runnerBearing(...p.bearingOf) : W.runnerBearing();
        const err = Math.abs(((b - p.runnerBearing + 540) % 360) - 180);
        if (err < best.err) best = { err, sail: s };
      }
      sail = best.sail;
    }
    // A spindle where the frame has it (the Red Room's south pair): scan the sail angle for its turn from rest.
    if (p.spindle) {
      const [id, deg] = p.spindle;
      let best = { err: 1e9, sail: 0 };
      for (let s = 0; s < 1080; s += 0.25) {
        W.pose({ sailDeg: s, capYawDeg: p.capYawDeg ?? 0 });
        const a = (W.readAngles()[id] * 180) / Math.PI;
        const err = Math.abs(((((a - deg) % 360) + 540) % 360) - 180);
        if (err < best.err) best = { err, sail: s };
      }
      sail = best.sail;
    }
    W.pose({ sailDeg: sail, capYawDeg: p.capYawDeg ?? 0, rolls: p.rolls, gates: p.gates });
    W.holdCamera({ pos: p.cam.pos, ypr: p.cam.ypr, f_mm: p.cam.f_mm, aspect: p.aspect });
    document.body.classList.add("clean");
    W.caption.hide?.();
    const angles = W.readAngles();
    const open = p.bearingOf ? p.bearingOf[0].split("-")[1] : null;
    return { sail, bearing: p.bearingOf ? W.runnerBearing(...p.bearingOf) : W.runnerBearing(), rolls: open ? Object.fromEntries([`runner-${open}-1`, `runner-${open}-2`].map((id) => [id, +((angles[id] * 180) / Math.PI).toFixed(2)])) : undefined,
      ...(p.spindle ? { spindle: { id: p.spindle[0], want: p.spindle[1], got: +((((angles[p.spindle[0]] * 180) / Math.PI) % 360 + 360) % 360).toFixed(2),
        runnerS1Bearing: +W.runnerBearing("runner-s-1", "spindle-s").toFixed(2) } } : {}) };
  }, p);
  // The area lights (it loads on first use), the full tier lands and crossfades.
  await page.waitForFunction(() => { const B = window.__windmill.baked(); return !B || B.status.active; }, null, { timeout: 30000 }).catch(() => {});
  await page.waitForTimeout(2500);
  if (portrait && await page.evaluate(() => !!window.__windmill.eye?.())) {
    const eyeState = () => {
      const W = window.__windmill, eye = W.eye(), status = W.library.status;
      return { tintDistance: W.bakeTint.value.distanceTo(eye.targetTint), room: eye.room?.id,
        pending: status.pending, phase: status.phase, failed: status.failed, frames: W.stats.frames,
        activeBake: W.baked()?.status.active, prepared: W.baked()?.prepared };
    };
    const stage = `${distArg} ${p.id}`;
    try {
      const initial = await page.evaluate(eyeState);
      console.log(`${stage} held ${JSON.stringify(initial)}`);
      // The camera, outdoor gain and exposure target are selected on rendered
      // frames. Use the same 36-frame settle and eye snap as opening-proof.
      await page.waitForFunction((start) => {
        const W = window.__windmill;
        return W.stats.frames - start >= 36 && W.baked()?.prepared && W.library.status.phase === "done";
      }, initial.frames, { timeout: 30000 });
      await page.evaluate(() => {
        const W = window.__windmill;
        W.eye().snap();
        if (W.outdoor?.auto) W.outdoor.apply(W.outdoor.target);
      });
      const settled = await page.evaluate(eyeState);
      console.log(`${stage} settled ${JSON.stringify(settled)}`);
      if (!settled.activeBake || settled.tintDistance >= 0.003 || settled.failed.length) {
        throw new Error("The posed view has an unsettled exposure, missing bake, or missing maps");
      }
      await page.waitForFunction((frame) => window.__windmill.stats.frames > frame, settled.frames, { timeout: 10000 });
    } catch (error) {
      const diagnostic = await page.evaluate(eyeState);
      console.error(`${stage} capture wait failed ${JSON.stringify(diagnostic)}`);
      writeFileSync(join(out, `${p.id}-wait-error.json`), JSON.stringify({ dist: distArg, id: p.id, ...diagnostic }, null, 2));
      throw error;
    }
  }
  if (outlines) {
    // The app's own render at this camera first (the labels' control points pick features on it), then the id pass.
    mkdirSync(join(out, p.id), { recursive: true });
    await page.evaluate(() => { document.body.classList.add("clean"); window.__windmill.caption.hide?.(); });
    await page.screenshot({ path: join(out, p.id, "app-render.png") });
    // Every placed object in its own id colour (16 levels a channel, through the sRGB output exactly as the census),
    // everything else black so it still hides what is behind it; the batches off so every original draws.
    const r = await page.evaluate((notObjects) => {
      const W = window.__windmill, R = W.view.renderer, scene = W.view.scene, cam = W.view.camera, gl = R.getContext();
      const NOT = new RegExp(notObjects.slice(1, notObjects.lastIndexOf("/")));
      const V = cam.position.constructor, nameOf = (o) => o.userData?.name ?? o.name;
      W.batches?.()?.enable(false);
      const objects = [], vertexObj = new Map(); // mesh -> Int32Array (object per vertex, -1 none)
      const meshesOf = (n) => { const out = []; n.traverse((o) => { if (o.isMesh) out.push(o); }); return out; };
      const box = () => ({ lo: [1e9, 1e9, 1e9], hi: [-1e9, -1e9, -1e9] });
      const grow = (b, v) => { for (let a = 0; a < 3; a++) { const x = v.getComponent(a); if (x < b.lo[a]) b.lo[a] = x; if (x > b.hi[a]) b.hi[a] = x; } };
      const mark = (m, verts, k) => { let a = vertexObj.get(m); if (!a) { a = new Int32Array(m.geometry.attributes.position.count).fill(-1); vertexObj.set(m, a); } for (const v of verts) a[v] = k; };
      for (const [id, node] of W.mill.parts) {
        // A part that is machinery or the building's structure isn't a placed object, but the obj:* nodes inside one are
        // (release 10: 95 of 171, the stage's railings, the shed's cabinets, the yard's millstones, were never in a census,
        // so coverage never saw them and a compound one couldn't be judged by piece).
        const structure = NOT.test(id);
        node.updateWorldMatrix(true, true);
        // Connected geometry (welded by position) in these meshes, and those whose boxes come within `gap` joined: pieces.
        const piecesOf = (meshes, gap) => {
          const comps = [];
          for (const m of meshes) {
            const g = m.geometry, P = g.attributes.position, idx = g.index, nT = (idx ? idx.count : P.count) / 3, key = new Map(), vid = new Int32Array(P.count);
            for (let i = 0; i < P.count; i++) { const k = `${Math.round(P.getX(i) * 1e4)},${Math.round(P.getY(i) * 1e4)},${Math.round(P.getZ(i) * 1e4)}`; let v = key.get(k); if (v === undefined) { v = key.size; key.set(k, v); } vid[i] = v; }
            const par = new Int32Array(key.size).map((_, i) => i), find = (a) => { while (par[a] !== a) { par[a] = par[par[a]]; a = par[a]; } return a; };
            const at = (t, k) => (idx ? idx.getX(t * 3 + k) : t * 3 + k);
            for (let t = 0; t < nT; t++) { const a = find(vid[at(t, 0)]); par[find(vid[at(t, 1)])] = a; par[find(vid[at(t, 2)])] = a; }
            const by = new Map(), v = new V();
            for (let i = 0; i < P.count; i++) { const rt = find(vid[i]); let c = by.get(rt); if (!c) { c = { mesh: m, verts: [], ...box() }; by.set(rt, c); } c.verts.push(i); grow(c, v.fromBufferAttribute(P, i).applyMatrix4(m.matrixWorld)); }
            comps.push(...by.values());
          }
          const cp = comps.map((_, i) => i), cf = (a) => { while (cp[a] !== a) { cp[a] = cp[cp[a]]; a = cp[a]; } return a; };
          const touch = (a, b) => [0, 1, 2].every((k) => a.lo[k] - gap <= b.hi[k] && b.lo[k] - gap <= a.hi[k]);
          for (let i = 0; i < comps.length; i++) for (let j = i + 1; j < comps.length; j++) if (touch(comps[i], comps[j])) cp[cf(j)] = cf(i);
          const groups = new Map();
          comps.forEach((c, i) => { const g = cf(i); let x = groups.get(g); if (!x) { x = { comps: [], ...box() }; groups.set(g, x); } x.comps.push(c); for (let a = 0; a < 3; a++) { x.lo[a] = Math.min(x.lo[a], c.lo[a]); x.hi[a] = Math.max(x.hi[a], c.hi[a]); } });
          return [...groups.values()].sort((a, b) => (a.lo[0] + a.hi[0]) - (b.lo[0] + b.hi[0]) || (a.lo[2] + a.hi[2]) - (b.lo[2] + b.hi[2]));
        };
        // Each piece's plan outline too (the convex hull of its vertices in world x, z): the placement gate fits a split
        // piece's footprint on it. Its box alone inflated an oblique piece's error (1 Dec, release 9: the Red Room's
        // rotated wall as red-room #2 read 26-132 cm on its box corners where its mesh hull read 5-46).
        const planHull = (x) => {
          const pts = [], w = new V();
          for (const c of x.comps) { const P = c.mesh.geometry.attributes.position; for (const i of c.verts) { w.fromBufferAttribute(P, i).applyMatrix4(c.mesh.matrixWorld); pts.push([w.x, w.z]); } }
          pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
          const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
          const lower = [], upper = [];
          for (const p of pts) { while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop(); lower.push(p); }
          for (let i = pts.length - 1; i >= 0; i--) { const p = pts[i]; while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop(); upper.push(p); }
          return [...lower.slice(0, -1), ...upper.slice(0, -1)].map(([a, b]) => [+a.toFixed(3), +b.toFixed(3)]);
        };
        const worldOf = (x) => ({ lo: x.lo.map((q) => +q.toFixed(2)), hi: x.hi.map((q) => +q.toFixed(2)), hull: planHull(x) });
        // Placed objects (obj:* nodes): one each, but one whose pieces sit more than OBJ_JOIN_M apart (release 10, the
        // director: ext-yard-millstones-1's two stones ~4 m apart, one hidden failing the visible one) is recorded piece by
        // piece under its own name ("piece": n of "pieces"), each with its box and plan hull and its own id in the pass,
        // so the census says which pieces a camera sees and the gate fits each on its own.
        const OBJ_JOIN_M = 0.5;
        const objs = []; node.traverse((o) => { if (o !== node && /^obj:/.test(nameOf(o))) objs.push(o); });
        const claimed = new Set();
        for (const o of objs) {
          const ms = meshesOf(o);
          for (const m of ms) claimed.add(m);
          const ps = piecesOf(ms, OBJ_JOIN_M);
          if (ps.length <= 1) { const k = objects.length; objects.push({ name: nameOf(o).slice(4), part: id }); for (const m of ms) mark(m, Array.from({ length: m.geometry.attributes.position.count }, (_, i) => i), k); continue; }
          ps.forEach((x, n) => { const k = objects.length; objects.push({ name: nameOf(o).slice(4), part: id, piece: n + 1, pieces: ps.length, world: worldOf(x) }); for (const c of x.comps) mark(c.mesh, c.verts, k); });
        }
        if (structure) continue; // its own geometry is structure, not a placed object
        // The rest: connected geometry (welded by position), components whose boxes overlap (within 2 cm) joined: one object each.
        const list = piecesOf(meshesOf(node).filter((m) => !claimed.has(m)), 0.02);
        list.forEach((x, n) => { const k = objects.length; objects.push({ name: list.length === 1 ? id : `${id} #${n + 1}`, part: id, world: worldOf(x) }); for (const c of x.comps) mark(c.mesh, c.verts, k); });
      }
      // The id pass.
      const q = (v) => 8 + 16 * v, lin = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
      const black = W.makeFlat(0x000000), white = W.makeFlat(0xffffff); white.vertexColors = true;
      const kept = [];
      // Glass is seen through (mill.glass): a pane would paint everything behind it as its own part (1 Dec, release 9: rr-t11.x
      // look in through the Red Room's window, and the census read 100% red-room #2 while the frame shows the stones and bed).
      const glass = new Set(W.mill.glass ?? []);
      scene.traverse((o) => {
        if (o.isPoints || /light-shafts/.test(o.name) || glass.has(o)) { kept.push([o, o.material, o.visible, null]); o.visible = false; return; }
        if (!o.isMesh) return;
        const per = vertexObj.get(o);
        kept.push([o, o.material, o.visible, o.geometry]);
        if (!per) { o.material = black; return; }
        const g = o.geometry.clone(), col = new Float32Array(per.length * 3);
        for (let i = 0; i < per.length; i++) { const k = per[i] + 1; if (k <= 0) continue; col[i * 3] = lin(q((k >> 8) & 15)); col[i * 3 + 1] = lin(q((k >> 4) & 15)); col[i * 3 + 2] = lin(q(k & 15)); }
        g.setAttribute("color", new g.attributes.position.constructor(col, 3));
        o.geometry = g; o.material = white;
      });
      const bg = scene.background; scene.background = null;
      R.compile(scene, cam); R.render(scene, cam);
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, px = new Uint8Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
      for (const [o, m, v, g] of kept) { if (m) o.material = m; o.visible = v; if (g) o.geometry = g; }
      scene.background = bg;
      W.batches?.()?.enable(true);
      const level = (v) => { const n = Math.round((v - 8) / 16); return n >= 0 && n < 16 && Math.abs(v - q(n)) <= 3 ? n : -1; };
      const ids = new Uint16Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        const i = ((h - 1 - y) * w + x) * 4; // readPixels is bottom-up
        const a = level(px[i]), b = level(px[i + 1]), c = level(px[i + 2]);
        const k = a < 0 || b < 0 || c < 0 ? 0 : (a << 8) | (b << 4) | c; // 0: nothing placed (or an edge)
        ids[y * w + x] = k > objects.length ? 0 : k;
      }
      let bin = ""; const bytes = new Uint8Array(ids.buffer);
      for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
      return { w, h, objects, ids: btoa(bin) };
    }, String(NOT_OBJECTS));
    const dir = join(out, p.id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, "ids.u16"), Buffer.from(r.ids, "base64"));
    // The camera as posed here (the placement check ray-casts through exactly this): the solve, the cap and sails.
    const camera = { pos: p.cam.pos, ypr: p.cam.ypr, f_mm: p.cam.f_mm, aspect: p.aspect, rms_px: p.cam.rms_px ?? p.cam.rmsPx4k ?? null,
      capYawDeg: p.capYawDeg ?? 0, sailDeg: posed.sail ?? p.sailDeg ?? 0 };
    writeFileSync(join(dir, "objects.json"), JSON.stringify({ id: p.id, glbSha256: glbSha, frame: join(repo, p.frame), frameLabel: p.frameLabel ?? "the frame", note: p.note ?? null, camera, w: r.w, h: r.h, notObjects: String(NOT_OBJECTS), objects: r.objects }, null, 1) + "\n");
    console.log(`${p.id}: ${r.objects.length} placed objects in the model, id image ${r.w}x${r.h}`);
    await ctx.close();
    continue;
  }
  const rolledReceivers = args.includes("--rolled-eave") ? await page.evaluate(() => {
    const W = window.__windmill;
    let count = 0;
    W.view.scene.traverseVisible(mesh => {
      if (!mesh.isMesh || !mesh.layers.test(W.view.camera.layers) || !mesh.geometry.attributes.uv2) return;
      for (const material of [mesh.material].flat()) {
        if (material.defines?.LIB_REED_ROLL !== undefined &&
            W.view.renderer.properties.get(material).currentProgram && material.u?.uReedPhotoReady.value > 0.5) count++;
      }
    });
    return count;
  }) : undefined;
  const wetReceivers = args.includes("--wet-grain") ? await page.evaluate(() => {
    const W = window.__windmill, result = [];
    W.view.scene.traverseVisible(mesh => {
      if (!mesh.isMesh || !mesh.layers.test(W.view.camera.layers)) return;
      for (const material of [mesh.material].flat()) {
        if (material.userData.library?.variant !== "stage-deck" ||
            !W.view.renderer.properties.get(material).currentProgram) continue;
        const base = material.u?.tBase.value?.image;
        result.push({ name: mesh.name, baseSize: [base?.width, base?.height], grain: mesh.geometry.hasAttribute("uv2") &&
          material.defines?.LIB_GRAIN_UV !== undefined, coat: material.defines?.USE_CLEARCOAT !== undefined,
          maps: [material.u?.uHasBase.value, material.u?.uHasOrm.value, material.u?.uHasNormal.value] });
      }
    });
    return result;
  }) : undefined;
  const plinthMaterial = args.includes("--plinth") ? await page.evaluate(() => {
    const mats = new Set();
    window.__windmill.mill.parts.get("weeg")?.traverse(mesh => {
      if (mesh.isMesh) for (const m of [mesh.material].flat()) {
        const pick = m.userData.library;
        if (pick?.material === "ext-shed-cladding" && pick.variant === "tarred-boarding") mats.add(m);
      }
    });
    return [...mats].map(m => ({name:m.name, pick:m.userData.library, baseLoaded:m.u?.uHasBase.value,
      ormLoaded:m.u?.uHasOrm.value, normalLoaded:m.u?.uHasNormal.value, fade:m.u?.uDetail.value,
      roughness:m.u?.uRough.value, fallback:m.color?.getHexString()}));
  }) : undefined;
  const file = join(out, `${p.id}-app.png`);
  if (p.live) await page.evaluate(() => window.__windmill.freeze(true)); // the same instant twice: with and without the dust
  const capture = portrait && !p.live ? {
    solve: p.solve, pos: p.cam.pos, ypr: p.cam.ypr, f_mm: p.cam.f_mm, aspect: p.aspect,
    capYawDeg: p.capYawDeg ?? 0, held: await page.evaluate(readHeldView),
  } : undefined;
  await page.screenshot({ path: file });
  if (args.includes("--coat-control")) {
    const frame = await page.evaluate(() => {
      const W = window.__windmill;
      const saved = new Map();
      W.view.scene.traverse((mesh) => {
        if (!mesh.isMesh) return;
        for (const material of [mesh.material].flat()) {
          if (material.defines?.USE_CLEARCOAT === undefined) continue;
          const weight = W.view.renderer.properties.get(material).uniforms?.clearcoat;
          if (!weight || saved.has(weight)) continue;
          saved.set(weight, weight.value);
          weight.value = 0;
        }
      });
      if (!saved.size) throw Error("The held camera has no compiled wet-coat material");
      window.restoreDeckCoat = () => saved.forEach((value, uniform) => { uniform.value = value; });
      return W.stats.frames;
    });
    await page.waitForFunction((start) => window.__windmill.stats.frames >= start + 2, frame);
    if (!capture) throw Error("--coat-control requires a held portrait pose");
    capture.coatOff = await page.evaluate(readHeldView);
    await page.screenshot({ path: join(out, p.id + "-coat-off.png") });
    await page.evaluate(() => { window.restoreDeckCoat(); delete window.restoreDeckCoat; });
  }
  if (args.includes("--albedo-means")) {
    const means = await page.evaluate(materialAlbedos, p.id);
    writeFileSync(join(out, p.id+"-albedo.json"), JSON.stringify(means,null,2)+"\n");
  }
  if (sweep.length) {
    const was = await page.evaluate((keys) => keys.map((k) => k.split(".").reduce((o, x) => o[x], window.__windmill).value), sweep[0].map(([k]) => k));
    for (const [k, combo] of sweep.entries()) {
      await page.evaluate((combo) => { for (const [path, v] of combo) path.split(".").reduce((o, x) => o[x], window.__windmill).value = v; }, combo);
      await page.waitForTimeout(400);
      const f = join(out, `${p.id}-sweep-${k}.png`);
      await page.screenshot({ path: f });
      sweepLog.push({ id: p.id, k, set: Object.fromEntries(combo), file: f });
    }
    await page.evaluate(([keys, was]) => keys.forEach((k, i) => { k.split(".").reduce((o, x) => o[x], window.__windmill).value = was[i]; }), [sweep[0].map(([k]) => k), was]);
  }
  if (p.live) {
    await page.evaluate(() => { window.__windmill.dust().points.visible = false; });
    await page.waitForTimeout(300);
    await page.screenshot({ path: join(out, `${p.id}-nodust.png`) });
    await page.evaluate(() => { window.__windmill.dust().points.visible = true; });
  }
  // What fills the view: every material's share of the frame, each drawn flat in its own colour (16 levels a channel:
  // an untoned basic material comes back within 1, so it decodes exactly; antialiased edges count apart). For choosing
  // regions and the lanes' gap lists: <id>-census.json, the sheet prints the largest.
  const census = await page.evaluate(() => {
    const W = window.__windmill, R = W.view.renderer, scene = W.view.scene, cam = W.view.camera, gl = R.getContext();
    const names = [], flats = [], kept = [];
    const q = (v) => 8 + 16 * v, colorOf = (i) => (q((i >> 8) & 15) << 16) | (q((i >> 4) & 15) << 8) | q(i & 15);
    scene.traverse((o) => {
      if (o.isMesh && /light-shafts/.test(o.name)) { kept.push([o, o.material, o.visible]); o.visible = false; return; }
      if (o.isMesh) {
        const n = (Array.isArray(o.material) ? o.material[0] : o.material)?.name || `mesh:${o.name || o.parent?.name || "?"}`;
        let i = names.indexOf(n);
        if (i < 0) { i = names.length; names.push(n); flats.push(W.makeFlat(colorOf(i + 1))); }
        kept.push([o, o.material, o.visible]); o.material = flats[i];
      } else if (o.isPoints) { kept.push([o, o.material, o.visible]); o.visible = false; }
    });
    const bg = scene.background; scene.background = null;
    R.compile(scene, cam); R.render(scene, cam);
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    for (const [o, m, v] of kept) { o.material = m; o.visible = v; }
    scene.background = bg;
    const level = (v) => { const n = Math.round((v - 8) / 16); return n >= 0 && n < 16 && Math.abs(v - q(n)) <= 3 ? n : -1; };
    const count = new Array(names.length).fill(0);
    let none = 0, edge = 0;
    for (let k = 0; k < px.length; k += 4) {
      if (px[k] < 4 && px[k + 1] < 4 && px[k + 2] < 4) { none++; continue; }
      const a = level(px[k]), b = level(px[k + 1]), c = level(px[k + 2]), i = a < 0 || b < 0 || c < 0 ? -1 : ((a << 8) | (b << 4) | c) - 1;
      if (i < 0 || i >= names.length) edge++; else count[i]++;
    }
    const total = px.length / 4, share = (n) => +(n / total).toFixed(4);
    return { pixels: total, nothing: share(none), edges: share(edge),
      materials: names.map((n, i) => [n, share(count[i])]).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1]) };
  });
  writeFileSync(join(out, `${p.id}-census.json`), JSON.stringify(census, null, 1) + "\n");
  // Each region's visible pixels, as the face's below. A named region (spec/surface-regions.json) may be one octagon
  // flat of a material (byFlat: one mask per flat that shows, named by the flat's outward bearing), a material's pixels
  // under a node as this camera sees it (underInView), or a node's own pixels (object).
  const {regionFiles,regionOpts}=await surfaceMasks(page,p.regions,out,p.id);
  // The projected face's visible pixels: it white, everything else black, the same camera and depth.
  if (p.face) {
    await page.evaluate((face) => {
      const W = window.__windmill, scene = W.view.scene, black = W.makeFlat(0x000000), white = W.makeFlat(0xffffff);
      const kept = [];
      const re = new RegExp(`runner-projected/${face}/`);
      scene.traverse((o) => {
        if (o.isPoints || /light-shafts/.test(o.name)) { kept.push([o, o.material, o.visible]); o.visible = false; }
        else if (o.isMesh) { kept.push([o, o.material, o.visible]); o.material = re.test(o.material?.name ?? "") ? white : black; }
      });
      kept.push([scene, scene.background, null]);
      scene.background = null;
      window.__faceRestore = () => { for (const [o, m, v] of kept) { if (o === scene) scene.background = m; else { o.material = m; o.visible = v; } } };
    }, p.face);
    await page.evaluate(() => { const W = window.__windmill; W.view.renderer.compile(W.view.scene, W.view.camera); });
    await page.waitForTimeout(500);
    await page.screenshot({ path: join(out, `${p.id}-face-mask.png`) });
    await page.evaluate(() => window.__faceRestore());
  }
  const state = await page.evaluate(() => {
    const W = window.__windmill, D = W.dust?.(), f = W.sim?.()?.client.poses.latest;
    let alive = 0;
    if (D) { const a = D.points.geometry.attributes.color.array; for (let i = 3; i < a.length; i += 4) if (a[i] > 0) alive++; }
    return { lit: W.baked()?.status.active ?? null,
      ...(W.eye && W.bakeTint ? { eyeRoom: W.eye()?.room?.id ?? null, eyeTint: W.bakeTint.value.toArray() } : {}),
      tier: W.library.tier, toneMapping: W.view.renderer.toneMapping, undrawn: W.undrawn(),
      dust: D ? { alive, kgPerSecond: f?.scene?.dust?.n?.map((d) => d.kgPerSecond), engaged: f?.machinery?.engaged } : null };
  });
  // The lit area's bake as this build served it (another session's re-bake can land in a build after it was made): its
  // lightmap's time and its static GLB's hash, which the sheet matches against bake-static's report in the source.
  const served = (area) => {
    const lm = join(dist, "bake", area, "lightmap_1k.ktx2"), glb = join(dist, "models", "bake", `${area}.static.glb`);
    if (!existsSync(lm) || !existsSync(glb)) return null;
    return { area, lightmapAt: statSync(lm).mtimeMs, staticSha: createHash("sha256").update(readFileSync(glb)).digest("hex") };
  };
  // The turning sweep (a named camera's excludeTurning): wherever anything the drive turns could be, at any phase, white
  // (the drive posed every 24° of sail through 960°, a full turn of the slowest shaft; the cap's yaw is the camera's).
  let turningFile = null;
  if (p.surface?.excludeTurning) {
    const b64 = await page.evaluate(async (capYaw) => {
      const W = window.__windmill, scene = W.view.scene, R = W.view.renderer, gl = R.getContext(), cam = W.view.camera;
      W.batches?.()?.enable(false);
      const movers = new Set();
      for (const n of W.rig.movers()) { if (/^part:?cap$/.test(n.name)) continue; n.traverse((o) => { if (o.isMesh) movers.add(o); }); }
      const black = W.makeFlat(0x000000), white = W.makeFlat(0xffffff), kept = [];
      scene.traverse((o) => {
        if (o.isPoints || o.isSprite || o.isLine || /light-shafts/.test(o.name)) { kept.push([o, o.material, o.visible]); o.visible = false; }
        else if (o.isMesh) { kept.push([o, o.material, o.visible]); o.material = movers.has(o) ? white : black; }
      });
      const bg = scene.background; scene.background = null;
      const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, acc = new Uint8Array(w * h), px = new Uint8Array(w * h * 4);
      for (let s = 0; s <= 960; s += 24) {
        W.pose({ sailDeg: s, capYawDeg: capYaw });
        R.render(scene, cam);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
        for (let i = 0; i < w * h; i++) if (px[4 * i] > 128) acc[i] = 255;
      }
      for (const [o, m, v] of kept) { o.material = m; o.visible = v; }
      scene.background = bg;
      W.batches?.()?.enable(true);
      const c = new OffscreenCanvas(w, h), g = c.getContext("2d"), img = g.createImageData(w, h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const v = acc[(h - 1 - y) * w + x], i = 4 * (y * w + x); img.data[i] = img.data[i + 1] = img.data[i + 2] = v; img.data[i + 3] = 255; }
      g.putImageData(img, 0, 0);
      const bytes = new Uint8Array(await (await c.convertToBlob({ type: "image/png" })).arrayBuffer());
      let bin = ""; for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
      return btoa(bin);
    }, p.capYawDeg ?? 0);
    turningFile = join(out, `${p.id}-mask-turning.png`);
    writeFileSync(turningFile, Buffer.from(b64, "base64"));
  }
  results.push({ id: p.id, app: file, glbSha256: glbSha, capture, plinthMaterial, rolledReceivers, wetReceivers, ...(portrait ? { viewport: [w, h], dpr: 3, sourceCrop: "center" } : {}), census: join(out, `${p.id}-census.json`), ...(p.frameLabel ? { frameLabel: p.frameLabel } : {}), ...(p.note ? { note: p.note } : {}), bake: state.lit ? served(state.lit) : null, ...(p.live ? { nodust: join(out, `${p.id}-nodust.png`) } : {}), ...(p.face ? { faceMask: join(out, `${p.id}-face-mask.png`), face: p.face } : {}), regions: regionFiles, ...(Object.keys(regionOpts).length ? { regionOpts } : {}), ...(p.surface ? { people: p.surface.people ?? [], turning: turningFile } : {}), frame: join(repo, p.frame), cycles: p.cycles ? join(repo, p.cycles) : null, posed, ...state, errors: errors.slice(0, 5) });
  console.log(`${p.id}: lit ${state.lit}, tier ${state.tier}, sail ${posed.sail.toFixed(1)}° (runner n-2 at ${posed.bearing?.toFixed(1)}°), errors ${errors.length}${posed.rolls ? `, rolls ${JSON.stringify(posed.rolls)}` : ""}${p.live ? `, dust ${JSON.stringify(state.dust)}` : ""}`);
  await ctx.close();
}
// --only: the other proofs' entries stay as they were.
const kept = only && existsSync(join(out, "proof.json")) ? JSON.parse(readFileSync(join(out, "proof.json"), "utf8")).filter((r) => !only.has(r.id)) : [];
const order = PROOFS.map((p) => p.id);
writeFileSync(join(out, "proof.json"), JSON.stringify([...kept, ...results].sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id)), null, 1) + "\n");
if (sweepLog.length) writeFileSync(join(out, "sweep.json"), JSON.stringify(sweepLog, null, 1) + "\n");
await browser.close();
srv.close();
