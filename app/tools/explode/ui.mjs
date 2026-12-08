// The exploded view as a visitor meets it, in the quiet Chrome for Testing, no sound, a phone held upright:
//   node tools/explode/ui.mjs <dist> <outDir> [--size 390x844] [--scale 3]      (from app/, through
// The button, play, the slider, the free camera, close, ?explode=; the closed view pixel for pixel the same after an
// opening and closing; and what a frame costs closed and open. Screenshots into <outDir>; exit 1 on any failed check.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../../tools/channel.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const [dist, outDir] = [resolve(argv[0]), resolve(argv[1])];
const [width, height] = opt("size", "390x844").split("x").map(Number);
const scale = Number(opt("scale", 3));
mkdirSync(outDir, { recursive: true });

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const url = (extra = "") => `http://127.0.0.1:${server.address().port}/?sim=off&sound=off&track=water${extra}`;

let failed = 0;
const check = (ok, what) => { console.log(`${ok ? "ok  " : "FAIL"} ${what}`); if (!ok) failed++; };
const { chromium } = await quietBrowser();
const browser = await chromium.launch();
try {
  const ctx = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: scale, hasTouch: true, isMobile: true });
  const errors = [];
  const open = async (extra) => {
    const page = await ctx.newPage();
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text().slice(0, 300)); });
    await page.goto(url(extra));
    await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
    return page;
  };
  const frames = (page, n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  const shot = (page, name) => page.screenshot({ path: join(outDir, `${name}.png`) });
  const state = (page) => page.evaluate(() => ({
    a: window.__windmill.explode.get(),
    dock: !document.getElementById("explode-bar").hidden,
    slider: Number(document.getElementById("explode-range").value) / 1000,
    title: document.getElementById("track-sec").textContent,
    classes: document.body.className,
    camera: window.__windmill.view.camera.position.toArray(),
  }));

  // ── The closed view comes back exactly ─────────────────────────────────────────────────────────
  const page = await open("");
  await page.evaluate(() => {
    const W = window.__windmill;
    document.body.classList.add("clean");
    W.freeze(true);
    W.pose({ sailDeg: 20, capYawDeg: -101 });
    W.holdCamera({ pos: [-26, -30, 9], ypr: [41, 8, 0], f_mm: 26, aspect: window.innerWidth / window.innerHeight });
  });
  // The load's caption comes up 7.6 s in and pulses its parts: "before" is the view once that has been and gone.
  await page.waitForTimeout(9500);
  await page.waitForFunction(() => !window.__windmill.highlighter.active, null, { timeout: 30000 });
  await frames(page, 150);
  const before = await page.screenshot();
  const drawn = () => page.evaluate(() => { const i = window.__windmill.view.renderer.info.render; return { calls: i.calls, triangles: i.triangles }; });
  const closedDraws = await drawn();
  // What a frame costs: the renderer's own time for 60 renders, the GPU waited on, at this view.
  const cost = () => page.evaluate(() => {
    const W = window.__windmill, gl = W.view.renderer.getContext(), px = new Uint8Array(4);
    const wait = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    wait();
    const t0 = performance.now();
    for (let i = 0; i < 60; i++) { W.view.renderer.render(W.view.scene, W.view.camera); wait(); }
    return (performance.now() - t0) / 60;
  });
  const closedMs = await cost();
  await page.evaluate(() => window.__windmill.explode.set(1));
  await frames(page, 40);
  const openDraws = await drawn();
  const openMs = await cost();
  const stats = await page.evaluate(() => window.__windmill.explode.stats);
  // Part-way, with the shed and the Red Room drawn see-through: the heaviest stretch of the opening.
  for (const a of [0.05, 0.15, 0.25]) {
    await page.evaluate((a) => window.__windmill.explode.set(a), a);
    await frames(page, 20);
    const d = await drawn();
    console.log(`     a = ${a}: ${d.calls} draws, ${d.triangles} triangles, ${(await cost()).toFixed(1)} ms a frame`);
  }
  await page.evaluate(() => window.__windmill.explode.set(0));
  await frames(page, 40);
  const after = await page.screenshot();
  const closedAgain = await drawn();
  const differing = await page.evaluate(async ([a, b]) => {
    const load = async (d) => { const img = new Image(); img.src = `data:image/png;base64,${d}`; await img.decode(); const c = new OffscreenCanvas(img.width, img.height); const g = c.getContext("2d"); g.drawImage(img, 0, 0); return g.getImageData(0, 0, img.width, img.height).data; };
    const [x, y] = [await load(a), await load(b)];
    let n = 0;
    for (let i = 0; i < x.length; i += 4) if (Math.abs(x[i] - y[i]) + Math.abs(x[i + 1] - y[i + 1]) + Math.abs(x[i + 2] - y[i + 2]) > 6) n++;
    return n;
  }, [before.toString("base64"), after.toString("base64")]);
  check(differing === 0, `closed again, the view is the one before (${differing} pixels differ); draws ${closedDraws.calls} → ${closedAgain.calls}, triangles ${closedDraws.triangles} → ${closedAgain.triangles}`);
  console.log(`     a frame at this view: closed ${closedDraws.calls} draws, ${closedDraws.triangles} triangles, ${closedMs.toFixed(1)} ms; open ${openDraws.calls} draws, ${openDraws.triangles} triangles, ${openMs.toFixed(1)} ms; pieces ${stats.pieces}, built once in ${stats.buildMs} ms`);
  // The near plane outdoors goes out with the eye's distance to a box round the opened mill (main.ts nearRoom: the
  // building's box, 10 m more each way and 15 m up). Nothing opened may reach past it, or a close camera would cut it.
  const reach = await page.evaluate(async () => {
    const W = window.__windmill, holder = W.view.scene.getObjectByName("exploded"), v = W.view.camera.position.clone();
    const s = W.nearRoom.shell;
    const box = { min: [s.min.x - 10, s.min.y, s.min.z - 10], max: [s.max.x + 10, s.max.y + 15, s.max.z + 10] };
    const frame = () => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)));
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], moved = new Set();
    const measure = () => {
      for (const m of holder.children) {
        if (!m.visible) continue;
        const g = m.geometry, index = g.index.array, P = g.attributes.position;
        const ranges = Array.isArray(m.material) ? g.groups : [g.drawRange];
        const seen = new Uint8Array(P.count);
        for (const r of ranges) {
          for (let i = r.start; i < Math.min(index.length, r.start + r.count); i++) {
            const k = index[i];
            if (seen[k]) continue;
            seen[k] = 1;
            const group = m.skeleton.bones[g.attributes.skinIndex.getX(k)].name;
            if (group === "stay") continue; // the yard and quays, which never move (they run on past the box by design)
            moved.add(group);
            m.applyBoneTransform(k, v.fromBufferAttribute(P, k)).applyMatrix4(m.matrixWorld);
            lo[0] = Math.min(lo[0], v.x); lo[1] = Math.min(lo[1], v.y); lo[2] = Math.min(lo[2], v.z);
            hi[0] = Math.max(hi[0], v.x); hi[1] = Math.max(hi[1], v.y); hi[2] = Math.max(hi[2], v.z);
          }
        }
      }
    };
    for (const a of [0.2, 0.4, 0.6, 1]) {
      W.explode.set(a);
      for (let yaw = 0; yaw < 360; yaw += 30) {
        for (let sail = 0; sail < 90; sail += 15) {
          W.pose({ sailDeg: sail, capYawDeg: yaw });
          await frame();
          measure();
        }
      }
    }
    W.pose({ sailDeg: 20, capYawDeg: -101 });
    W.explode.set(0);
    // How far inside each face the furthest vertex stays (negative: past it). x east, y up, z south.
    return { groups: moved.size, spare: { west: lo[0] - box.min[0], east: box.max[0] - hi[0], north: lo[2] - box.min[2], south: box.max[2] - hi[2], up: box.max[1] - hi[1] } };
  });
  check(reach.groups > 30 && Object.values(reach.spare).every((m) => m >= 0), `all ${reach.groups} moving groups stay inside the near plane's box (to spare, m: ${Object.entries(reach.spare).map(([k, m]) => `${k} ${m.toFixed(1)}`).join(", ")})`);
  await page.close();

  // ── As a visitor ───────────────────────────────────────────────────────────────────────────────
  const visit = await open("");
  await frames(visit, 60);
  await shot(visit, "1-tour");
  // The page's own frame gaps (its loop, not a hand-run render): the tour as it is, then held fully open.
  const pace = (page) => page.evaluate(() => new Promise((done) => {
    const g = [];
    let last = performance.now();
    const f = (now) => {
      g.push(now - last);
      last = now;
      if (g.length < 91) { requestAnimationFrame(f); return; }
      const s = g.slice(1).sort((a, b) => a - b);
      done(`median ${s[45].toFixed(1)} ms, 95th ${s[85].toFixed(1)} ms`);
    };
    requestAnimationFrame(f);
  }));
  console.log(`     the tour's frames, closed: ${await pace(visit)}`);
  // Every frame's gap through the first opening.
  await visit.evaluate(() => {
    const g = (window.__gaps = []);
    let last = performance.now(), shown = 0;
    // Each wait goes with the amount that was on screen through it (the previous frame's).
    const f = (now) => { const a = window.__windmill.explode.get(); g.push([now - last, shown, window.__windmill.view.renderer.info.programs.length]); last = now; shown = a; if (g.at(-1)[1] < 1) requestAnimationFrame(f); };
    requestAnimationFrame(f);
  });
  // A caption's glow may still be on when the button is tapped: held on here, it must come off with the opening.
  const lit = await visit.evaluate(() => { const W = window.__windmill; W.highlighter.set(["sails", "cap"].map((id) => W.mill.parts.get(id)), 0.45); return W.highlighter.active; });
  await visit.tap("#explode-btn");
  await visit.waitForFunction(() => window.__windmill.explode.get() > 0.4, null, { timeout: 30000 });
  const still = await visit.evaluate(() => window.__windmill.highlighter.active);
  check(lit && !still, "a glow lit before the tap is off once it opens");
  // A caption that comes up while it is open (its pulse points at parts) lights nothing.
  const pulsed = await visit.evaluate(() => {
    const info = document.getElementById("info-btn");
    info.click();
    const on = window.__windmill.highlighter.active, shown = !document.getElementById("caption").hidden;
    info.click();
    return { on, shown };
  });
  check(pulsed.shown && !pulsed.on, "a caption shown while it is open lights no part");
  const mid = await state(visit);
  check(mid.dock && mid.a < 0.95, `the button opens the dock and plays (a = ${mid.a.toFixed(2)})`);
  await visit.waitForFunction(() => window.__windmill.explode.get() === 1, null, { timeout: 30000 });
  const gaps = await visit.evaluate(() => window.__gaps);
  // (a ≤ 0.002: nothing has visibly moved yet)
  const playing = gaps.filter(([, a]) => a > 0.002).map(([ms]) => ms).sort((x, y) => x - y);
  const ahead = Math.max(...gaps.filter(([, a]) => a <= 0.002).map(([ms]) => ms));
  console.log(`     frames over 150 ms (ms @ amount, shader programs): ${gaps.map(([ms, a, n]) => (ms > 150 ? `${ms.toFixed(0)}@${a.toFixed(2)}/${n}` : "")).filter(Boolean).join("  ") || "none"}; programs ${gaps[0][2]} → ${gaps.at(-1)[2]}`);
  console.log(`     first opening: ${playing.length} frames, median ${playing[playing.length >> 1].toFixed(0)} ms, worst ${playing.at(-1).toFixed(0)} ms; the longest frame before it moved ${ahead.toFixed(0)} ms (cutting and compiling)`);
  await visit.waitForTimeout(600);
  console.log(`     held fully open: ${await pace(visit)}; placing the pieces ${(await visit.evaluate(() => window.__windmill.explode.stats.applyMs)).toFixed(2)} ms a frame`);
  await shot(visit, "3-open");
  const full = await state(visit);
  check(full.a === 1 && Math.abs(full.slider - 1) < 0.002 && /Exploded|Explosie/.test(full.title), `it plays to the end (a = ${full.a}, slider ${full.slider}, "${full.title}")`);
  // A frame early in the opening (held, so the shot doesn't land in the frame times above).
  await visit.evaluate(() => window.__windmill.explode.set(0.15));
  await frames(visit, 20);
  await shot(visit, "2-opening");
  // The slider, dragged by a finger.
  const box = await visit.locator("#explode-range").boundingBox();
  await visit.touchscreen.tap(box.x + box.width * 0.5, box.y + box.height / 2);
  await frames(visit, 20);
  const half = await state(visit);
  check(Math.abs(half.a - 0.5) < 0.08 && Math.abs(half.slider - half.a) < 0.002, `a tap on the slider sets it (a = ${half.a.toFixed(2)})`);
  await shot(visit, "4-slider-half");
  await visit.tap("#explode-play");
  await visit.waitForFunction(() => window.__windmill.explode.get() === 1, null, { timeout: 20000 }).catch(() => {});
  check((await state(visit)).a === 1, "play carries on from there to open");
  // A drag orbits.
  const eye0 = (await state(visit)).camera;
  await visit.mouse.move(width * 0.7, height * 0.45);
  await visit.mouse.down();
  await visit.mouse.move(width * 0.3, height * 0.45, { steps: 8 });
  await visit.mouse.up();
  await visit.waitForTimeout(900);
  const eye1 = (await state(visit)).camera;
  check(Math.hypot(eye1[0] - eye0[0], eye1[2] - eye0[2]) > 5, "a drag orbits round the opened mill");
  await shot(visit, "5-orbited");
  await visit.tap("#explode-free");
  await visit.waitForFunction(() => document.body.classList.contains("free"), null, { timeout: 120000 });
  await frames(visit, 40);
  await shot(visit, "6-free");
  const inFree = await state(visit);
  check(inFree.dock && inFree.a === 1, "the free camera keeps the dock and the mill open");
  await visit.tap("#explode-free");
  await frames(visit, 40);
  check(!(await visit.evaluate(() => document.body.classList.contains("free"))), "and goes back to the orbit");
  await visit.tap("#explode-close");
  await visit.waitForFunction(() => document.getElementById("explode-bar").hidden, null, { timeout: 20000 }).catch(() => {});
  await visit.waitForTimeout(1200);
  const out = await state(visit);
  check(!out.dock && out.a === 0 && !out.classes.includes("exploding"), `close shuts the mill and returns to the tour (a = ${out.a})`);
  await shot(visit, "7-back");
  await visit.close();

  const linked = await open("&explode=0.6&lang=nl");
  await frames(linked, 60);
  const l = await state(linked);
  check(l.dock && Math.abs(l.a - 0.6) < 1e-9, `?explode=0.6 opens on it, held (a = ${l.a}, "${l.title}")`);
  await shot(linked, "8-linked-0.6");
  await linked.close();
  check(errors.length === 0, `no page errors${errors.length ? `:\n     ${[...new Set(errors)].slice(0, 8).join("\n     ")}` : ""}`);
} finally {
  await browser.close();
  server.close();
}
process.exit(failed ? 1 : 0);
