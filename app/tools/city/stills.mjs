// Stills of the mill in its surroundings from held cameras, in the quiet Chrome for Testing, no sound.
//   node tools/city/stills.mjs <dist> <outDir> [--views film,stage-w,…] [--phone] [--query "&city=off"] [--heading 191]
//        [--sail 20] [--tag name] [--eval "js"]                            (from app/, through
//        [--skies "golden=clear@15:20,storm=storm@14:00"]   files are <view>-<name>-<tag>.png
// 3840×2160, or --phone: 390×844 at 3× with the interface showing. Prints each view's draws, triangles and any errors.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../../tools/channel.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const [dist, outDir] = [resolve(argv[0]), resolve(argv[1])];
const phone = argv.includes("--phone");
const heading = Number(opt("heading", 191)), sailDeg = Number(opt("sail", 20));
const tag = opt("tag", phone ? "phone" : "4k");
mkdirSync(outDir, { recursive: true });

// Cameras in the model's frame (x east, y north, z up; yaw is the compass heading looked at).
// film: the video's camera over the Zaan (docs/shots.md in jobs/2026-12-05-windmill-video).
// stage-*: standing on the stage, looking out that way (placed from the stage's own size when the page is up).
const VIEWS = {
  // The frames, through the cameras solved for them (blender/out/match_cameras.json; heading = 90 − their cap_yaw_deg).
  "2058": { pos: [20.234, 44.205, 2.076], ypr: [203.666, 11.495, -0.384], f_mm: 48, size: [1600, 1200], heading: 193.003, sail: -15.129 },
  "2065": { pos: [18.521, -73.654, 2.3], ypr: [349.241, 7.081, -1.8], f_mm: 48, size: [1600, 1200], heading: 183.746, sail: 30.114 },
  "2068": { pos: [-44.646, -172.683, 2.4], ypr: [11.823, 2.235, 1.5], f_mm: 125.22, size: [1600, 1200], heading: 191.774, sail: 50.511 },
  // The same two cameras moved sideways, each by the one shift that puts one far mill where the photo shows it (place_proof.py):
  // the solves fit De Kat alone, which leaves the camera's own spot loose by this much.
  "2065m": { pos: [9.98, -75.28, 2.3], ypr: [355.8, 7.081, -1.8], f_mm: 48, size: [1600, 1200], heading: 183.746, sail: 30.114 },
  "2068m": { pos: [-56.98, -170.1, 2.4], ypr: [15.88, 2.235, 1.5], f_mm: 125.22, size: [1600, 1200], heading: 191.774, sail: 50.511 },
  film: { pos: [-48.18, -53.51, 8], ypr: [42, 8, 0], f_mm: 32 },
  water: { tour: true }, // the app's opening view: the tour's own camera on the water track
  "film-wide": { pos: [-70, -78, 14], ypr: [42, 3, 0], f_mm: 26 },
  "stage-w": { stage: 270, ypr: [270, -3, 0], f_mm: 22 },
  "stage-s": { stage: 200, ypr: [200, -3, 0], f_mm: 22 },
  "stage-n": { stage: 340, ypr: [340, -3, 0], f_mm: 22 },
  "stage-e": { stage: 90, ypr: [90, -3, 0], f_mm: 22 },
  east: { pos: [70, 20, 14], ypr: [262, 2, 0], f_mm: 26 },
  aerial: { pos: [60, -420, 190], ypr: [352, -22, 0], f_mm: 24 },
  "aerial-n": { pos: [-120, 380, 170], ypr: [170, -21, 0], f_mm: 24 },
  high: { pos: [0.5, -0.5, 34], ypr: [320, -9, 0], f_mm: 24 },
};
const views = opt("views", "film,stage-w,stage-n").split(",");
for (const v of views) if (!VIEWS[v]) throw new Error(`no view ${v} (have ${Object.keys(VIEWS).join(", ")})`);

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".png": "image/png" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { chromium } = await quietBrowser();
const browser = await chromium.launch();
try {
  const ctx = await browser.newContext(phone
    ? { viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true }
    : { viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("response", (r) => { if (r.status() >= 400) errors.push(`${r.status()} ${new URL(r.url()).pathname}`); });
  page.on("console", (m) => { if (m.type() === "error" || m.type() === "warning" || /THREE\.WebGL|shader/i.test(m.text())) errors.push(m.text().slice(0, 1500)); });
  const t0 = Date.now();
  const query = `?sim=off&sound=off&rpm=0&track=water${phone ? "" : "&dpr=2"}${opt("query", "")}`;
  await page.goto(`http://127.0.0.1:${server.address().port}/${query}`);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
  const city = await page.evaluate(() => window.__windmill.city);
  console.log(`ready in ${((Date.now() - t0) / 1000).toFixed(1)} s; city ${JSON.stringify(city)}`);
  await page.evaluate(({ sailDeg, heading, clean }) => {
    if (clean) document.body.classList.add("clean");
    window.__windmill.pose({ sailDeg, capYawDeg: 90 - heading });
  }, { sailDeg, heading, clean: !phone });
  const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  await page.waitForTimeout(9500); // the load's caption has come and gone
  const extra = opt("eval", "");
  if (extra) {
    const said = await page.evaluate(extra);
    if (said !== undefined) console.log(`eval: ${JSON.stringify(said)}`);
  }
  // --skies "name=sky[@HH:MM[@YYYY-MM-DD]],…": every view under each, in the one page (the sky panel's own call).
  const skies = opt("skies", "").split(",").filter(Boolean).map((entry) => {
    const [name, spec] = entry.split("=");
    const [sky, time, date] = spec.split("@");
    return { name, set: { sky, ...(time ? { time } : {}), ...(date ? { date } : {}) } };
  });
  for (const look of skies.length ? skies : [{ name: "", set: null }]) {
    if (look.set) {
      await page.evaluate((set) => window.__windmill.sky.set(set), look.set);
      console.log(`sky ${look.name}: ${JSON.stringify(await page.evaluate(() => window.__windmill.sky.get()))}`);
    }
    for (const id of views) {
      const v = VIEWS[id];
      const size = v.size ?? [1920, 1080];
      if (!phone) await page.setViewportSize({ width: size[0], height: size[1] });
      await page.evaluate(({ h, s }) => window.__windmill.pose({ sailDeg: s, capYawDeg: 90 - h }), { h: v.heading ?? heading, s: v.sail ?? sailDeg });
      await page.evaluate(({ v, aspect }) => {
        const W = window.__windmill;
        if (v.tour) return W.holdCamera(null);
        let pos = v.pos;
        if (v.stage !== undefined) {
          // On the deck, a little in from the rail, eye 1.65 m up.
          let r = 0, top = -Infinity;
          W.mill.parts.get("stage").traverse((o) => {
            if (!o.geometry) return;
            const p = o.geometry.attributes.position;
            for (let i = 0; i < p.count; i += 7) {
              const e = o.matrixWorld.elements;
              const x = e[0] * p.getX(i) + e[4] * p.getY(i) + e[8] * p.getZ(i) + e[12];
              const z = e[2] * p.getX(i) + e[6] * p.getY(i) + e[10] * p.getZ(i) + e[14];
              r = Math.max(r, Math.hypot(x, z));
            }
          });
          const floor = W.mill.anchors.get("stage-floor");
          floor.updateWorldMatrix(true, false);
          top = floor.matrixWorld.elements[13];
          const a = (v.stage * Math.PI) / 180, d = r - 0.55;
          pos = [Math.sin(a) * d, Math.cos(a) * d, top + 1.65];
        }
        W.holdCamera({ pos, ypr: v.ypr, f_mm: v.f_mm, aspect });
      }, { v, aspect: phone ? 390 / 844 : size[0] / size[1] });
      await frames(90);
      if (argv.includes("--count")) {
        // Every draw of one frame, by pass and by what it draws (the repo's draws-and-triangles figure is the main pass).
        await frames(20);
        const seen = await page.evaluate(() => new Promise((ok) => {
          const W = window.__windmill, r = W.view.renderer, real = r.renderBufferDirect, mirror = W.water.texture.value;
          let sum = {};
          r.renderBufferDirect = function (camera, scene, geometry, material, object, group) {
            const target = r.getRenderTarget();
            const pass = !target ? "main" : target.texture === mirror ? "mirror" : "other";
            const name = object.name || "";
            const what = name.startsWith("city-") ? name.replace(/-\d+$/, "") : /^(sky|sky-open|rain)$/.test(name) ? name : "mill and yard";
            const count = group ? group.count : Math.min(geometry.index ? geometry.index.count : geometry.attributes.position.count, geometry.drawRange.count);
            const copies = object.isInstancedMesh ? object.count : geometry.isInstancedBufferGeometry ? geometry.instanceCount : 1;
            const k = `${pass}|${what}`;
            sum[k] ??= [0, 0];
            sum[k][0]++;
            sum[k][1] += (count / 3) * copies;
            return real.apply(this, arguments);
          };
          // Registered after the app's own next frame: cleared after one, read after the one that follows.
          requestAnimationFrame(() => { sum = {}; requestAnimationFrame(() => { r.renderBufferDirect = real; ok(sum); }); });
        }));
        const total = (pass) => Object.entries(seen).filter(([k]) => !pass || k.startsWith(`${pass}|`)).reduce((a, [, v]) => [a[0] + v[0], a[1] + v[1]], [0, 0]);
        const say = ([d, t]) => `${d} draws ${(t / 1e6).toFixed(3)} M`;
        console.log(`count ${id}: main ${say(total("main"))}; mirror ${say(total("mirror"))}; other ${say(total("other"))}; all ${say(total())}`);
        console.log(`  ${Object.entries(seen).sort().map(([k, [d, t]]) => `${k} ${d}/${Math.round(t / 1000)}k`).join(", ")}`);
      }
      const file = join(outDir, `${id}-${look.name ? `${look.name}-` : ""}${tag}.png`);
      await page.screenshot({ path: file });
      const info = await page.evaluate(() => {
        const i = window.__windmill.view.renderer.info.render;
        return { calls: i.calls, triangles: i.triangles };
      });
      console.log(`${id}: ${file}  draws ${info.calls}, triangles ${info.triangles}`);
    }
  }
  console.log(errors.length ? `page messages:\n  ${[...new Set(errors)].slice(0, 12).join("\n  ")}` : "no page errors");
} finally {
  await browser.close();
  server.close();
}
