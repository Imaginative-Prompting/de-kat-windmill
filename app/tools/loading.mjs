// node tools/loading.mjs <dist> <out-dir> [--mbps N] [--track id] [--desktop]
// Loading, measured (3c; release 8): serves the build with a byte ledger (and, with --mbps, a shared bandwidth cap, to
// stand in for a phone or desktop on a relayed link), opens it on a phone (WebKit 390×844 @3x, touch; --desktop
// for Chrome for Testing 1280×800), and records the bytes served and the seconds to:
//   - the reveal (release 8): the loading screen lifts once the opening track's maps, every area's light and the
//     hidden warm pass are done (W.loading.revealedAt). At that moment it checks the opening track is ready, no map is
//     still easing in, and counts the compiled programs;
//   - the first textured view and full detail (library.status: the opening plan's colour and ORM, then its normals);
//   - everything (phase 2's end): every material at its full tier.
// Then a tour of every track (as a visitor's switches): no switch may compile a program or fetch a map.
// Writes report.json and report.md, and a still at the reveal.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const { chromium, webkit } = await quietBrowser();

const args = process.argv.slice(2);
const arg = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const [distArg, outArg] = args.filter((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
if (!distArg || !outArg) { console.error("usage: node tools/loading.mjs <dist> <out-dir> [--mbps N] [--track id] [--desktop]"); process.exit(2); }
const dist = resolve(distArg), out = resolve(outArg);
const mbps = Number(arg("--mbps", 0));
const desktop = args.includes("--desktop");
mkdirSync(out, { recursive: true });

// ── the server: a ledger of every response, and a shared bandwidth cap ──────────────────────────────
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2" };
const ledger = [];
const t0 = { v: 0 };
let freeAt = 0; // when the shared link is next free (ms)
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
async function send(res, body) {
  if (!mbps) { res.end(body); return; }
  const bytesPerMs = (mbps * 1e6) / 8 / 1000;
  for (let i = 0; i < body.length; i += 16384) {
    const chunk = body.subarray(i, i + 16384);
    const now = performance.now();
    freeAt = Math.max(freeAt, now) + chunk.length / bytesPerMs;
    if (freeAt > now) await sleep(freeAt - now);
    res.write(chunk);
  }
  res.end();
}
const srv = createServer(async (q, r) => {
  const path = decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html");
  const f = join(dist, path);
  if (!f.startsWith(dist) || !existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  const body = readFileSync(f);
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream", "content-length": body.length });
  await send(r, body);
  ledger.push({ path, bytes: body.length, at: performance.now() - t0.v });
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));

const browser = await (desktop ? chromium : webkit).launch();
const ctx = await browser.newContext(desktop ? { viewport: { width: 1280, height: 800 } } : { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
const track = arg("--track", null);
t0.v = performance.now();
await page.goto(`http://127.0.0.1:${srv.address().port}/?sim=off${track ? `&track=${track}` : ""}`);

const bytesBy = (ms) => ledger.filter((e) => e.at <= ms).reduce((a, e) => a + e.bytes, 0);
const state = () => page.evaluate(() => { const W = window.__windmill; return W ? { loading: W.loading?.phase ?? null, warmMs: W.loading?.warmMs ?? null, draws: W.timing.draws ?? null, looks: W.looks.library, phase: W.library.status.phase, firstViewAt: W.library.status.firstViewAt, fullDetailAt: W.library.status.fullDetailAt, pending: W.library.status.pending, loaded: W.library.status.loaded, failed: W.library.status.failed.length, slots: W.library.status.slots, firstViewSlots: W.library.status.firstViewSlots, tier: W.library.tier, track: W.tour.track.id, origin: performance.timeOrigin } : null; });

// The first textured view.
const limitMs = mbps ? 900000 : 180000;
let s = null, firstView = null, fullDetail = null, previewsAt = null, reveal = null;
for (;;) {
  s = await state();
  const now = performance.now() - t0.v;
  if (s && previewsAt === null && s.phase !== "colours" && s.phase !== "previews") previewsAt = now;
  if (s?.firstViewAt != null && !firstView) firstView = { ms: now, bytes: bytesBy(now), state: s };
  if (s?.loading === "ready" && !reveal) {
    // The moment the screen lifts: what the visitor first sees must be finished.
    const at = await page.evaluate(() => {
      const W = window.__windmill, id = W.tour.track.id;
      // As the app recorded it at that moment (this poll comes up to 100 ms later, when phase 2 may be landing maps).
      const at = W.loading.atReveal ?? {};
      return { track: at.track ?? id, ready: at.ready ?? W.loading.ready(id), fading: at.fading ?? W.library.fadingCount(), programs: at.programs ?? W.view.renderer.info.programs?.length ?? null, pending: W.library.status.pending, warmMs: W.loading.warmMs };
    });
    reveal = { ms: now, bytes: bytesBy(now), ...at };
    await page.evaluate(() => document.body.classList.add("clean"));
    await page.screenshot({ path: join(out, "reveal.png") });
  }
  if (s?.fullDetailAt != null && !fullDetail) fullDetail = { ms: now, bytes: bytesBy(now) };
  // Both ends: phase 2 can finish before the reveal (a fast link, a slow warm pass), and the reveal before phase 2.
  if (s?.phase === "done" && (reveal || s?.loading === null)) break;
  if (now > limitMs) { console.log("loading: gave up waiting"); break; }
  await sleep(100);
}
const doneMs = performance.now() - t0.v;
// Every track as a visitor switches to it, everything loaded: no switch compiles a program or fetches a map.
const tour = [];
for (const id of await page.evaluate(() => window.__windmill.tracks.map((t) => t.id))) {
  const before = await page.evaluate(() => ({ programs: window.__windmill.view.renderer.info.programs?.length ?? 0, loaded: window.__windmill.library.status.loaded }));
  await page.evaluate((id) => window.__windmill.loading.go(id), id);
  await sleep(2500); // its flight and a moment there
  const after = await page.evaluate(() => ({ programs: window.__windmill.view.renderer.info.programs?.length ?? 0, loaded: window.__windmill.library.status.loaded, waiting: window.__windmill.loading.switching() }));
  tour.push({ track: id, newPrograms: after.programs - before.programs, newMaps: after.loaded - before.loaded, waited: !!after.waiting });
}
// Every track's plan (they're all planned by now): what each would need at full tier as the opening view, (a) as the
// build is, and (b) once every material has a 128 px preview (only those needing more than 128 texels wait).
await page.waitForFunction(() => Object.keys(window.__windmill.plans()).length === window.__windmill.tracks.length, null, { timeout: 60000 }).catch(() => {});
const plans = await page.evaluate(() => window.__windmill.plans());
const slotFiles = await page.evaluate(() => Object.fromEntries(window.__windmill.library.list().map((s) => [s.key, s.previewTexels])));
const lib = JSON.parse(readFileSync(join(dist, "textures/library.json"), "utf8")).materials;
// The first view waits for colour and ORM (normals follow): those are the files it counts.
const tierFiles = (key, tier) => {
  const [m, v] = key.split("/");
  const maps = lib[m]?.variants?.[v]?.maps ?? {};
  const t = maps[tier] && Object.keys(maps[tier]).length ? maps[tier] : maps["1k"] ?? {};
  return [t.basecolor, t.orm].filter(Boolean);
};
const size = (u) => (existsSync(join(dist, u)) ? statSync(join(dist, u)).size : 0);
const fileSet = (keys, tier) => [...new Set(keys.flatMap((k) => tierFiles(k, tier)))];
const tierName = s?.tier ?? "phone";
const projection = Object.entries(plans).map(([id, plan]) => {
  const seen = Object.entries(plan).filter(([, n]) => n > 0).map(([k]) => k);
  const sharp = Object.entries(plan).filter(([, n]) => n > 128).map(([k]) => k);
  const asBuilt = Object.entries(plan).filter(([k, n]) => n > 0 && n > (slotFiles[k] ?? 0)).map(([k]) => k);
  return { track: id, seen: seen.length, needMoreThan128: sharp.length,
    asBuiltMB: +(fileSet(asBuilt, tierName).reduce((a, u) => a + size(u), 0) / 1e6).toFixed(2),
    withPreviewsMB: +(fileSet(sharp, tierName).reduce((a, u) => a + size(u), 0) / 1e6).toFixed(2) };
}).sort((a, b) => b.withPreviewsMB - a.withPreviewsMB);
await sleep(300);
const total = ledger.reduce((a, e) => a + e.bytes, 0);
const cat = (p) => (/^\/models\//.test(p) ? "model" : /^\/textures-preview\//.test(p) ? "previews" : /^\/textures(-phone)?\//.test(p) ? "textures" : /^\/env\//.test(p) ? "sky" : /^\/basis\//.test(p) ? "transcoder" : "app");
const byCat = (ms) => ledger.filter((e) => e.at <= ms).reduce((a, e) => { a[cat(e.path)] = (a[cat(e.path)] ?? 0) + e.bytes; return a; }, {});
const MB = (b) => +(b / 1e6).toFixed(2);
const report = {
  dist, browser: desktop ? "chromium 1280x800" : "webkit 390x844 @3x touch", mbps: mbps || null, track: s?.track, tier: s?.tier,
  reveal: reveal && { seconds: +(reveal.ms / 1000).toFixed(1), MB: MB(reveal.bytes), byKind: Object.fromEntries(Object.entries(byCat(reveal.ms)).map(([k, v]) => [k, MB(v)])),
    warmSeconds: reveal.warmMs != null ? +(reveal.warmMs / 1000).toFixed(1) : null, openingTrack: reveal.track, openingReady: reveal.ready, fadingAtReveal: reveal.fading, programs: reveal.programs },
  tour,
  firstView: firstView && { seconds: +(firstView.ms / 1000).toFixed(1), MB: MB(firstView.bytes), slots: firstView.state.firstViewSlots, byKind: Object.fromEntries(Object.entries(byCat(firstView.ms)).map(([k, v]) => [k, MB(v)])) },
  fullDetail: fullDetail && { seconds: +(fullDetail.ms / 1000).toFixed(1), MB: MB(fullDetail.bytes) },
  everything: { seconds: +(doneMs / 1000).toFixed(1), MB: MB(total), slots: s?.slots, failed: s?.failed, byKind: Object.fromEntries(Object.entries(byCat(Infinity)).map(([k, v]) => [k, MB(v)])) },
  previewsSeconds: previewsAt && +(previewsAt / 1000).toFixed(1),
  planMs: await page.evaluate(() => window.__windmill.timing.plan ?? null),
  firstViewByTrack: projection,
  requests: ledger.length, errors: errors.slice(0, 10), draws: s?.draws ?? null,
};
writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 1) + "\n");
const md = [`# Loading: ${dist}`, "", `${report.browser}${mbps ? `, capped at ${mbps} Mbit/s` : ", no bandwidth cap"}; tier ${report.tier}; opening track ${report.track}`, "",
  `- **Reveal (the loading screen lifts):** ${report.reveal ? `${report.reveal.MB} MB in ${report.reveal.seconds} s, of which the warm pass ${report.reveal.warmSeconds} s; opening track ${report.reveal.openingTrack} ready: ${report.reveal.openingReady}; maps easing in: ${report.reveal.fadingAtReveal}; ${report.reveal.programs} programs (${JSON.stringify(report.reveal.byKind)})` : "never"}`,
  `- **Every map in (phase 2's end):** ${report.everything.MB} MB in ${report.everything.seconds} s`,
  `- **Every track switched to afterwards:** ${tour.filter((t) => t.newPrograms || t.newMaps || t.waited).length ? tour.filter((t) => t.newPrograms || t.newMaps || t.waited).map((t) => `${t.track} +${t.newPrograms} programs +${t.newMaps} maps${t.waited ? " (waited)" : ""}`).join(", ") : "no new program, no map fetched, no wait"}`,
  `- **First textured view:** ${report.firstView ? `${report.firstView.MB} MB in ${report.firstView.seconds} s (${report.firstView.slots} materials at full tier; ${JSON.stringify(report.firstView.byKind)})` : "never"}`,
  `- **Full detail (the first view's materials with their normal maps too):** ${report.fullDetail ? `${report.fullDetail.MB} MB in ${report.fullDetail.seconds} s` : "never"}`,
  `- **Every material at full tier:** ${report.everything.MB} MB in ${report.everything.seconds} s (${report.everything.slots} materials, ${report.everything.failed} failed; ${JSON.stringify(report.everything.byKind)})`,
  `- **Previews in:** ${report.previewsSeconds ?? "?"} s; meshes drawn after batching: ${report.draws}; planning the opening track took ${report.planMs} ms; ${report.requests} requests; errors: ${errors.length}`, "",
  `First view by opening track: the ${tierName} tier's colour and ORM maps it waits for (normals follow) (add the model, sky, app and transcoder: ${MB(["model", "sky", "app", "transcoder"].reduce((a, k) => a + (byCat(Infinity)[k] ?? 0), 0))} MB, and ~0.4 MB of previews once they exist)`, "",
  "| track | materials seen | need > 128 px | as built (MB) | with 128 px previews (MB) |", "|---|---|---|---|---|",
  ...projection.map((p) => `| ${p.track} | ${p.seen} | ${p.needMoreThan128} | ${p.asBuiltMB} | ${p.withPreviewsMB} |`), ""];
writeFileSync(join(out, "report.md"), md.join("\n"));
console.log(md.join("\n"));
await browser.close();
srv.close();
process.exit(errors.length ? 1 : 0);
