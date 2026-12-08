// node tools/phone-shots.mjs <dist> <out dir> [--starts all|id,id] [--air 0,0.25,0.5,0.75] [--overview] [--list] [--lang nl]
//                            [--stops "runners-open@0,0.39,1;red-room@0,1"] [--holds "x,y,z>x,y,z@fovV;…"] [--size 390x844]
//                            [--query "weather=set&speed=1&from=225&steady"] [--why]
// Phone-size stills of the HUD as a visitor meets it (release 13), in quiet WebKit, with the HUD's text checked for
// overlap in every still: the drag hint drawn across a caption (views' R13 stills, every air-orbit stop) is a failure.
//   reveal          the first view as the loading screen lifts (the hint's moment)
//   reveal-info     ⓘ tapped while the hint is up (a caption over the hint, if anything lets both show)
//   early-<id>      a switch made while the hint is still up (lands inside the hint's 7 s): the caption on arrival
//   start-<id>      each track as a visitor arrives on it (the list's switch): with its caption, then clean (caption
//                   tapped away), so the frame itself can be judged.
//   air-<u>         the cap air orbit's stops, caption showing (--air)
//   overview-*      the overview's ghost / cutaway / selected (cap-air-orbit) at its fitted hero framing (--overview)
//   list            the track list sheet, its sections in order (--list)
//   why, why-tapped, wind-panel
//                   the line beside the rpm chip once the sails stand still (--why; open on a calm wind with --query),
//                   then 8 s after its one tap, then the mill panel's wind choice
//   stop-<id>-<u>   a track's frame at each u (--stops; a shot card's waypoints), no caption
//   hold-<k>        the camera held at an eye looking at a point (glTF metres, Y up) with a vertical fov (--holds; a
//                   waypoint candidate before it goes in a track), no caption
// Writes <out>/<name>.png and shots.json (per still: track, mode, which text shows, overlapping pairs). Exits 1 on any
// text overlap.
import { createServer } from "node:http";
import { mkdirSync, readFileSync, existsSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/phone-shots.mjs <dist> <out dir> [--starts all|id,id] [--air u,u] [--overview] [--size WxH]"); process.exit(2); }
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
const dist = resolve(distArg), out = resolve(outArg);
const starts = opt("starts", ""), air = opt("air", ""), overview = rest.includes("--overview"), list = rest.includes("--list");
const lang = opt("lang", "en"), stops = opt("stops", ""), holds = opt("holds", ""), query = opt("query", ""), why = rest.includes("--why");
const [W, H] = opt("size", "390x844").split("x").map(Number);
mkdirSync(out, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".bin": "application/octet-stream", ".hdr": "application/octet-stream" };
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const f = join(dist, p === "/" ? "index.html" : p);
  if (!f.startsWith(dist) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  res.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const port = server.address().port;

// The HUD's text-bearing elements. Two of them overlapping, both showing, is text on text.
const TEXT = ["track-btn", "why", "sound-btn", "rpm", "time-badge", "recenter-btn", "free-btn", "back-track-bar", "overview-bar", "caption", "hint", "overview-card", "part-card", "switch-load"];
const hudState = (ids) => {
  const shown = (el) => {
    if (!el || el.hidden || !el.getClientRects().length) return false;
    for (let e = el; e && e !== document.body; e = e.parentElement) {
      const s = getComputedStyle(e);
      if (e.hidden || s.display === "none" || s.visibility === "hidden" || Number(s.opacity) < 0.05) return false;
    }
    return true;
  };
  const rects = {};
  for (const id of ids) {
    const el = document.getElementById(id);
    if (!shown(el)) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 1 || r.height < 1) continue;
    rects[id] = [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)];
  }
  const overlaps = [];
  const keys = Object.keys(rects);
  for (let i = 0; i < keys.length; i++) for (let j = i + 1; j < keys.length; j++) {
    const a = rects[keys[i]], b = rects[keys[j]];
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w > 2 && h > 2) overlaps.push([keys[i], keys[j], w * h]);
  }
  const M = window.__windmill;
  return { rects, overlaps, mode: M.mode(), track: M.tour.track.id, section: document.getElementById("track-sec")?.textContent ?? "" };
};

const shots = [];
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
try {
  const ctx = await browser.newContext({ viewport: { width: W, height: H }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
  // The visitor's language as the app remembers it (main.ts store: localStorage "dekat.lang").
  await ctx.addInitScript((l) => { try { localStorage.setItem("dekat.lang", l); } catch { /* private */ } }, lang);
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  const shoot = async (name, extra = {}) => {
    const s = await page.evaluate(hudState, TEXT);
    await page.screenshot({ path: join(out, `${name}.png`) });
    shots.push({ name, still: `${name}.png`, ...s, ...extra });
    const bad = s.overlaps.map(([a, b, px]) => `${a}×${b} ${px}px²`).join(", ");
    console.log(`${name}: ${s.mode} ${s.track} [${s.section}] text ${Object.keys(s.rects).join(" ")}${bad ? `  OVERLAP ${bad}` : ""}`);
  };
  const ids = await (async () => {
    await page.goto(`http://127.0.0.1:${port}/?sound=off${query ? `&${query}` : ""}`);
    await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 300000 });
    await page.waitForTimeout(1500); // the hint shows 600 ms after the screen lifts
    await shoot("reveal");
    return page.evaluate(() => window.__windmill.tracks.map((t) => t.id));
  })();
  // The two ways a caption can meet the hint: ⓘ while it shows, and a switch landing inside its 7 s.
  await page.evaluate(() => document.getElementById("info-btn")?.click());
  await page.waitForTimeout(700);
  await shoot("reveal-info");
  await page.evaluate(() => document.getElementById("caption")?.click());
  const arrive = async (id) => {
    await page.evaluate((i) => window.__windmill.loading.go(i), id);
    await page.waitForFunction((i) => { const M = window.__windmill; return M.tour.track.id === i && !M.loading.switching() && !M.tour.busy; }, id, { timeout: 120000 });
    await page.waitForTimeout(1800); // the caption fades in after the flight lands
  };
  {
    const here = await page.evaluate(() => window.__windmill.tour.track.id);
    const early = ids.find((i) => i !== here && i !== "water");
    await page.evaluate(() => { const h = document.getElementById("hint"); h.classList.add("show"); }); // as at the reveal
    await arrive(early);
    await shoot(`early-${early}`);
  }
  const chosen = starts === "all" ? ids : starts ? starts.split(",") : [];
  for (const id of chosen) {
    await arrive(id);
    await shoot(`start-${id}`);
    await page.evaluate(() => document.getElementById("caption")?.click());
    await page.waitForTimeout(900);
    await shoot(`start-${id}-clean`);
  }
  if (air) {
    if ((await page.evaluate(() => window.__windmill.tour.track.id)) !== "cap-air-orbit") await arrive("cap-air-orbit");
    for (const u of air.split(",").map(Number)) {
      await page.evaluate((at) => window.__windmill.tour.railTo(at), u);
      await page.waitForTimeout(4000);
      await page.evaluate(() => window.__windmill.tour.railRelease());
      await page.evaluate(() => { if (!document.getElementById("caption")?.classList.contains("show")) document.getElementById("info-btn")?.click(); });
      await page.waitForTimeout(1200);
      await shoot(`air-${u.toFixed(2)}`, { u });
    }
  }
  for (const spec of stops ? stops.split(";") : []) {
    const [id, us] = spec.split("@");
    if ((await page.evaluate(() => window.__windmill.tour.track.id)) !== id) await arrive(id);
    for (const u of us.split(",").map(Number)) {
      await page.evaluate((at) => window.__windmill.tour.railTo(at), u);
      await page.waitForTimeout(4000);
      await page.evaluate(() => window.__windmill.tour.railRelease());
      await page.evaluate(() => document.getElementById("caption")?.click());
      await page.waitForTimeout(600);
      const pose = await page.evaluate(() => { const c = window.__windmill.view.camera, d = c.getWorldDirection(c.position.clone());
        return { pos: c.position.toArray().map((v) => +v.toFixed(3)), pitchDeg: +((Math.asin(d.y) * 180) / Math.PI).toFixed(1), fovV: +c.fov.toFixed(1) }; });
      await shoot(`stop-${id}-${u.toFixed(2)}`, { u, pose });
      console.log(`  ${id} u=${u}: eye ${pose.pos.join(", ")} pitch ${pose.pitchDeg}° fovV ${pose.fovV}°`);
    }
  }
  {
    let k = 0;
    for (const spec of holds ? holds.split(";") : []) {
      const [eye, rest2] = spec.split(">"), [at, fov] = rest2.split("@");
      const e = eye.split(",").map(Number), a = at.split(",").map(Number), fovV = Number(fov);
      const pose = await page.evaluate(([e, a, fovV]) => {
        const W = window.__windmill, d = [a[0] - e[0], a[1] - e[1], a[2] - e[2]], n = Math.hypot(...d);
        const B = (g) => [g[0], -g[2], g[1]]; // glTF (Y up) → Blender (Z up)
        const db = B(d.map((x) => x / n)), aspect = innerWidth / innerHeight;
        W.holdCamera({ pos: B(e), ypr: [(Math.atan2(db[0], db[1]) * 180) / Math.PI, (Math.asin(db[2]) * 180) / Math.PI, 0], f_mm: 36 / aspect / 2 / Math.tan((fovV * Math.PI) / 360), aspect });
        document.getElementById("caption")?.click();
        return { pitchDeg: +((Math.asin(d[1] / n) * 180) / Math.PI).toFixed(1), dist: +n.toFixed(2) };
      }, [e, a, fovV]);
      await page.waitForTimeout(3000);
      await shoot(`hold-${k}`, { eye: e, at: a, fovV, ...pose });
      console.log(`  hold-${k}: eye ${e.join(", ")} → ${a.join(", ")} pitch ${pose.pitchDeg}° dist ${pose.dist} m fovV ${fovV}°`);
      k++;
    }
    if (holds) await page.evaluate(() => window.__windmill.holdCamera(null));
  }
  if (why) {
    await page.waitForFunction(() => { const el = document.getElementById("why"); return el && !el.hidden; }, null, { timeout: 60000, polling: 250 });
    const text = await page.evaluate(() => document.getElementById("why-text").textContent);
    await shoot("why", { text });
    console.log(`  why: "${text}"`);
    await page.evaluate(() => document.getElementById("why-btn").click());
    await page.waitForTimeout(8000);
    const rpm = await page.evaluate(() => window.__windmill.sim().client.poses.latest.mill.rpm);
    await shoot("why-tapped", { rpm });
    console.log(`  8 s after the tap: ${rpm.toFixed(2)} rpm`);
    await page.evaluate(() => document.getElementById("mill-btn").click());
    await page.waitForTimeout(1000);
    await shoot("wind-panel");
    await page.evaluate(() => document.querySelector("#panel [data-close]")?.click());
    await page.waitForTimeout(600);
  }
  if (list) {
    await page.evaluate(() => document.getElementById("track-btn")?.click());
    await page.waitForTimeout(1200);
    const heads = await page.evaluate(() => [...document.querySelectorAll("#list-body h3")].map((h) => h.textContent));
    await shoot("list", { sections: heads });
    console.log(`list sections: ${heads.join(" | ")}`);
    await page.evaluate(() => document.getElementById("track-btn")?.click());
    await page.waitForTimeout(800);
  }
  if (overview) {
    await page.evaluate(() => window.__windmill.overview.enter());
    await page.waitForTimeout(3500); // the pull-out (0.7 s) and the ghost's materials
    const frame = await page.evaluate(() => { const c = window.__windmill.overview.camera; return { ...c.heroFrame(), radius: c.radius.value }; });
    await shoot("overview-ghost", { frame });
    await page.evaluate(() => window.__windmill.overview.setShell("cutaway"));
    await page.waitForTimeout(2000);
    await shoot("overview-cutaway", { frame });
    await page.evaluate(() => { window.__windmill.overview.setShell("ghost"); window.__windmill.overview.select("cap-air-orbit"); });
    await page.waitForTimeout(2500);
    await shoot("overview-selected", { frame });
  }
  if (errors.length) console.log(`page errors: ${errors.join(" | ")}`);
  shots.push({ errors });
} finally {
  await browser.close();
  server.close();
}
writeFileSync(join(out, "shots.json"), JSON.stringify({ dist, size: `${W}x${H}`, shots }, null, 2) + "\n");
const bad = shots.filter((s) => s.overlaps?.some(([a, b]) => a === "hint" || b === "hint" || a === "caption" || b === "caption" || a === "overview-card" || b === "overview-card"));
console.log(`${shots.length - 1} stills; ${bad.length ? `TEXT ON TEXT in ${bad.map((s) => s.name).join(", ")}` : "no text on text"}`);
process.exit(bad.length ? 1 : 0);
