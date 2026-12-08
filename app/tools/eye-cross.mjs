// node tools/eye-cross.mjs <dist> <out dir> [--tracks a,b] [--fast 5] [--limit 0.005]
// The room-crossing check (release 12; the review, 5 Dec: "no colour pop at any doorway on the 12 tracks
// (stage-exterior -> interior is where W goes from [1.05,1.02,0.96] to 1)"). For every track, the eye is walked along its
// designed path both ways, at the track's drift speed and at a fast drag (--fast m/s), one 1/60 s frame at a time, through
// the build's own eye (W.eye(): every 10th frame update with the frame loop's indoors rule, W.bakeIndoorsAt, as main.ts's
// frame loop does; every frame tick) after a cut to the
// track's start (snap, as arriving at a track). Each frame's white balance (W.whiteBalance) and exposure (W.bakeTint) are
// read back; the largest change in one frame (max over channels of |ln now/before|) must stay under --limit (0.5%: the
// ease's first step for the outdoors' balance is ~0.24%; a pop is the whole ~6%). Lists every room change on the way and
// what the balance's target did there. No designed path leaves its lighting (5 Dec: 12 room changes on the 12 tracks, none
// between the outdoors and a room), so the doorways are crossed between tracks: every ordered pair of tracks, from the
// first's start, through the build's own tour (W.tour.setTrack: a fly when the straight path is clear and under 30 m, else
// a fade through black with a cut at its darkest), stepped as main.ts's frame loop does (tour.update, then the eye:
// update every 10th frame or on a cut, a jump over 1.5 m, which snaps it, then tick), until 1.5 s after the transition.
// A frame counts as seen while the fade is under 0.95; a pop is a seen frame's balance step over --limit (the snap at a
// fade's cut is listed, hidden). Synchronous inside the page, so the app's own frame loop never interleaves.
// Every cut (a track's start, a fade's cut) is passed to the eye as main.ts does (update's third argument), and must land
// the eye in the room a fresh page picks there (eye.at, no history): the review, 5 Dec, the release build: a
// cut from red-room to kapperij kept runners-n's exposure (the doorway hold applied to a jump), 1.84 against 3.9, so
// kapperij's first view was 2.1x too dark. Computes, renders nothing. Writes <out>/eye-cross.json. Exit 1 on a pop, a
// cut landing in another room, or an error; 2 if nothing was tested (no change of the balance's target and no cut).
// (light).
import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
if (!distArg || !outArg) { console.error("usage: node tools/eye-cross.mjs <dist> <out dir> [--tracks a,b] [--fast 5] [--limit 0.005]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg), only = opt("tracks", ""), fast = Number(opt("fast", "5")), limit = Number(opt("limit", "0.005"));
mkdirSync(out, { recursive: true });
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".png": "image/png", ".hdr": "application/octet-stream", ".wasm": "application/wasm", ".bin": "application/octet-stream" };
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const f = join(dist, p === "/" ? "index.html" : p);
  if (!f.startsWith(dist) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  res.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
let report;
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.error(`page: ${e.message}`));
  await page.goto(`http://127.0.0.1:${server.address().port}/?sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
  report = await page.evaluate(([only, fast]) => {
    const W = window.__windmill, eye = W.eye?.();
    if (!eye || !W.whiteBalance || !W.bakeTint) return { error: "the build has no eye, W.whiteBalance or W.bakeTint (not a white-balanced release 12 build)" };
    const indoorsAt = W.bakeIndoorsAt ?? W.indoorsAt, wb = W.whiteBalance.value, ex = W.bakeTint.value;
    const saved = { held: eye.held, room: eye.room, wb: wb.clone(), ex: ex.clone() };
    eye.held = false;
    const ids = W.tracks.map((t) => t.id).filter((id) => !only || only.split(",").includes(id));
    const lnStep = (a, b) => Math.max(Math.abs(Math.log(a.x / b.x)), Math.abs(Math.log(a.y / b.y)), Math.abs(Math.log(a.z / b.z)));
    // A cut's landing: the eye's room against a fresh page's (eye.at: no history).
    const arrivals = [];
    const arrival = (what, p) => {
      const got = eye.room?.id ?? null, fresh = eye.at(p, indoorsAt(p))?.id ?? null;
      return { what, at: p.toArray().map((x) => +x.toFixed(2)), room: got, fresh, exposure: +ex.x.toFixed(4), freshExposure: eye.exposureOf?.(fresh) ?? null, ok: got === fresh };
    };
    const tracks = [];
    for (const id of ids) {
      const track = W.tracks.find((t) => t.id === id);
      // The path's length (m), from 400 samples of the designed pose.
      let L = 0, prev = W.tour.designedPose(id, 0).position.clone();
      for (let k = 1; k <= 400; k++) { const q = W.tour.designedPose(id, k / 400).position; L += q.distanceTo(prev); prev = q.clone(); }
      const runs = [];
      for (const speed of [Math.abs(track.driftSpeed ?? 0.3), fast]) for (const dir of [1, -1]) {
        const du = L > 0 ? speed / 60 / L : 1 / 600;
        let u = dir > 0 ? 0 : 1, frames = 0, worstW = 0, worstE = 0, at = null;
        const crossings = [];
        const p0 = W.tour.designedPose(id, u).position.clone(), from0 = eye.room?.id ?? null;
        eye.update(p0, indoorsAt(p0), true);
        eye.snap();
        arrivals.push(arrival(`${id} start (${dir > 0 ? "u 0" : "u 1"}), from ${from0}`, p0));
        let room = eye.room?.id ?? null, lastW = wb.clone(), lastE = ex.clone(), lastT = eye.targetWhiteBalance.clone();
        while (frames < 60 * 600) {
          if (frames % 10 === 0) { const p = W.tour.designedPose(id, u).position; eye.update(p, indoorsAt(p)); }
          eye.tick(1 / 60);
          frames++;
          const sw = lnStep(wb, lastW), se = lnStep(ex, lastE);
          if (sw > worstW) { worstW = sw; at = { u: +u.toFixed(4), room: eye.room?.id ?? null, wb: wb.toArray().map((x) => +x.toFixed(4)) }; }
          worstE = Math.max(worstE, se);
          if ((eye.room?.id ?? null) !== room) {
            const t = eye.targetWhiteBalance;
            crossings.push({ u: +u.toFixed(4), from: room, to: eye.room?.id ?? null, fromWB: lastT.toArray().map((x) => +x.toFixed(4)), targetWB: t.toArray().map((x) => +x.toFixed(4)), balanceChanged: lastT.distanceTo(t) > 1e-4, wbNow: wb.toArray().map((x) => +x.toFixed(4)) });
            room = eye.room?.id ?? null;
            lastT.copy(t);
          }
          lastW.copy(wb); lastE.copy(ex);
          if ((dir > 0 && u >= 1) || (dir < 0 && u <= 0)) break;
          u = Math.min(1, Math.max(0, u + dir * du));
        }
        runs.push({ speed: +speed.toFixed(3), dir, frames, worstW: +worstW.toFixed(6), worstE: +worstE.toFixed(6), worstAt: at, crossings });
      }
      tracks.push({ id, length_m: +L.toFixed(2), runs });
    }
    // Between tracks: every ordered pair, as the tour does it.
    const tour = W.tour, transitions = [];
    for (const a of ids) for (const b of ids) {
      if (a === b) continue;
      try {
        tour.setTrack(a, { instant: true });
        let last = tour.pose().position.clone();
        eye.update(last, indoorsAt(last), true); eye.snap();
        const t0 = eye.targetWhiteBalance.clone();
        tour.setTrack(b);
        const kind = tour.transition?.kind ?? "instant";
        let frames = 0, after = 0, worstSeen = 0, worstHidden = 0, cuts = 0, lastW = wb.clone(), lastE = ex.clone(), worstE = 0;
        while (frames < 600 && after < 90) {
          tour.update(1 / 60);
          const pos = tour.pose().position, cut = pos.distanceToSquared(last) > 1.5 * 1.5;
          last.copy(pos);
          if (frames % 10 === 0 || cut) eye.update(pos, indoorsAt(pos), cut);
          if (cut) { eye.snap(); cuts++; arrivals.push(arrival(`${a} -> ${b} (${kind}) at its cut`, pos.clone())); }
          eye.tick(1 / 60);
          frames++;
          if (!tour.transition) after++;
          const sw = lnStep(wb, lastW), se = lnStep(ex, lastE);
          if ((tour.fade ?? 0) < 0.95) { worstSeen = Math.max(worstSeen, sw); worstE = Math.max(worstE, se); } else worstHidden = Math.max(worstHidden, sw);
          lastW.copy(wb); lastE.copy(ex);
        }
        transitions.push({ from: a, to: b, kind, frames, cuts, balanceChanged: t0.distanceTo(eye.targetWhiteBalance) > 1e-4, worstSeen: +worstSeen.toFixed(6), worstHidden: +worstHidden.toFixed(6), worstExposureSeen: +worstE.toFixed(6) });
      } catch (e) {
        transitions.push({ from: a, to: b, error: String(e?.message ?? e) });
      }
    }
    eye.held = saved.held; eye.room = saved.room; wb.copy(saved.wb); ex.copy(saved.ex);
    return { tracks, transitions, arrivals };
  }, [only, fast]);
} finally {
  await browser.close();
  server.close();
}
if (report.error) { console.error(`eye-cross: ${report.error}`); process.exit(2); }
writeFileSync(join(out, "eye-cross.json"), JSON.stringify({ dist, fast, limit, ...report }, null, 1) + "\n");
let pops = 0, rooms = 0, balanceCrossings = 0;
for (const t of report.tracks) for (const r of t.runs) {
  rooms += r.crossings.length;
  balanceCrossings += r.crossings.filter((c) => c.balanceChanged).length;
  const pop = r.worstW > limit;
  if (pop) pops++;
  console.log(`${t.id} (${t.length_m} m) ${r.speed} m/s ${r.dir > 0 ? "forward" : "back"}: ${r.frames} frames, ${r.crossings.length} room changes${r.crossings.length ? ` (${r.crossings.map((c) => `u ${c.u} ${c.from}->${c.to}${c.balanceChanged ? " [balance]" : ""}`).join("; ")})` : ""}; largest step in one frame: balance ${(100 * r.worstW).toFixed(3)}%, exposure ${(100 * r.worstE).toFixed(3)}%${pop ? `  POP at u ${r.worstAt.u} (${r.worstAt.room})` : ""}`);
}
console.log(`tracks: ${pops} of ${report.tracks.reduce((s, t) => s + t.runs.length, 0)} runs with a colour pop (a frame's balance step over ${(100 * limit).toFixed(2)}%); ${rooms} room changes, ${balanceCrossings} of them changing the balance's target`);
const tr = report.transitions, errs = tr.filter((t) => t.error), ok = tr.filter((t) => !t.error);
const crossing = ok.filter((t) => t.balanceChanged), trPops = ok.filter((t) => t.worstSeen > limit);
for (const t of [...crossing].sort((a, b) => b.worstSeen - a.worstSeen)) console.log(`between ${t.from} -> ${t.to} (${t.kind}${t.cuts ? `, ${t.cuts} cut` : ""}): the balance's target changes; largest seen step ${(100 * t.worstSeen).toFixed(3)}%, at the cut (hidden) ${(100 * t.worstHidden).toFixed(3)}%${t.worstSeen > limit ? "  POP" : ""}`);
for (const t of trPops.filter((t) => !t.balanceChanged)) console.log(`between ${t.from} -> ${t.to} (${t.kind}): largest seen step ${(100 * t.worstSeen).toFixed(3)}%  POP`);
for (const t of errs) console.log(`between ${t.from} -> ${t.to}: ERROR ${t.error}`);
console.log(`transitions: ${ok.length} of ${tr.length} ran (${ok.filter((t) => t.kind === "fly").length} flies, ${ok.filter((t) => t.kind === "fade").length} fades), ${crossing.length} change the balance's target (${crossing.filter((t) => t.kind === "fly").length} by a fly), ${trPops.length} with a seen pop`);
const allPops = pops + trPops.length, tested = balanceCrossings + crossing.length;
const arr = report.arrivals ?? [], wrong = arr.filter((a) => !a.ok);
for (const a of wrong) console.log(`cut ${a.what}: the eye is in ${a.room} (exposure ${a.exposure}), a fresh page there in ${a.fresh} (${a.freshExposure ?? "-"})  WRONG ROOM`);
console.log(`cuts: ${arr.length - wrong.length} of ${arr.length} land the eye in the room a fresh page picks (${arr.filter((a) => a.what.includes("at its cut")).length} transitions' cuts, ${arr.filter((a) => a.what.includes(" start ")).length} track starts)`);
console.log(`ALL: ${allPops} colour pops (a seen frame's balance step over ${(100 * limit).toFixed(2)}%) over ${tested} changes of the balance's target; ${wrong.length} of ${arr.length} cuts in the wrong room`);
process.exit(allPops || wrong.length || errs.length ? 1 : tested === 0 && arr.length === 0 ? 2 : 0);
