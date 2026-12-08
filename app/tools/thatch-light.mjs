// How De Kat's tower thatch reads through the solved cameras, in the quiet Chrome for Testing:
//   node tools/thatch-light.mjs <dist> <outDir> [--views 2065,2058,2046,2042,2051] [--also nobake,nohaze]
//        (from app/)
// 2065 and 2058 are the photographs from across the water and the dyke; 2046, 2042 and 2051 frames of the walk round the
// stage. Per view PNGs: <view>.png as shipped; -albedo (the decoded albedo, unlit and untoned); -mask (the tower's bare
// reed red, its netted lower band green, the net on the west flat yellow, the tarred shed walls blue); and with --also the same view with the bake off or
// the haze off. tools/thatch-light.py measures them against the frames inside the same masks.
// --trials '[{"id":"a","bare":[.5,.5,.5],"net":[.5,.5,.5]}]' also renders each view with the tower's reed albedo scaled by
// those linear gains on top of the build's own (patched into the shader in the page): <view>-trial-<id>.png. The list may
// also stand in <outDir>/trials.json. --phone adds the app's own opening view on a phone (390x844 at 3): phone.png.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { VIEWS } from "./his-views.mjs";
import { quietBrowser } from "../../tools/browser.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const [dist, outDir] = [resolve(argv[0]), resolve(argv[1])];
const also = opt("also", "").split(",").filter(Boolean);
// (or from <outDir>/trials.json)
const trialsFile = join(outDir, "trials.json");
const trials = JSON.parse(opt("trials", existsSync(trialsFile) ? readFileSync(trialsFile, "utf8") : "[]"));

const NET_TOP_Y = 9.6; // the netted band's upper edge (reed-surface.ts)
const views = opt("views", "2065,2058,2046,2042,2051").split(",").filter(Boolean);
mkdirSync(outDir, { recursive: true });

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const { chromium } = await quietBrowser();
const browser = await chromium.launch();
const errors = [];
try {
  const ctx = await browser.newContext({ viewport: { width: 800, height: 600 }, deviceScaleFactor: 2 });
  const open = async (query) => {
    const page = await ctx.newPage();
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text().slice(0, 300)); });
    await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&rpm=0${query}`);
    await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
    await page.evaluate(() => document.body.classList.add("clean"));
    await page.waitForTimeout(9500); // the load's caption has come and gone (it pulses its parts)
    return page;
  };
  const frames = (page, n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
  const hold = async (page, v) => {
    await page.evaluate((v) => {
      const W = window.__windmill;
      W.pose({ sailDeg: v.sailDeg, capYawDeg: v.capYawDeg });
      W.holdCamera({ pos: v.pos, ypr: v.ypr, f_mm: v.f_mm, aspect: v.size[0] / v.size[1] });
    }, v);
    await frames(page, 60);
  };
  for (const id of views) {
    const v = VIEWS[id];
    const page = await open(`&track=${v.track}`);
    await page.setViewportSize({ width: v.size[0], height: v.size[1] });
    await hold(page, v);
    await page.screenshot({ path: join(outDir, `${id}.png`) });
    if (trials.length) {
      const patched = await page.evaluate(() => {
        const W = window.__windmill, seen = new Set();
        const gains = (window.__trial = { uTrialBare: { value: { x: 1, y: 1, z: 1 } }, uTrialNet: { value: { x: 1, y: 1, z: 1 } } });
        // The last line of the reed block (reed-surface.ts): everything the photo and the net put on the surface.
        const after = "diffuseColor.rgb = mix(diffuseColor.rgb,vec3(0.080,0.140,0.090),net*mix(0.95,0.24,uReedPhotoReady));";
        W.view.scene.traverse((o) => {
          for (const m of o.isMesh ? [].concat(o.material) : []) {
            if (seen.has(m) || m.defines?.LIB_REED_TOWER === undefined) continue;
            seen.add(m);
            const compile = m.onBeforeCompile, key = m.customProgramCacheKey();
            m.onBeforeCompile = function (shader, renderer) {
              compile.call(this, shader, renderer);
              if (!shader.fragmentShader.includes(after)) console.error("trial gains: the reed block's last line has changed");
              Object.assign(shader.uniforms, gains);
              shader.fragmentShader = "uniform vec3 uTrialBare, uTrialNet;\n" + shader.fragmentShader.replace(after, after + "\n  diffuseColor.rgb *= mix(uTrialBare, uTrialNet, onBand*(1.0-reedStraw));");
            };
            m.customProgramCacheKey = () => key + "|trial";
            m.needsUpdate = true;
          }
        });
        return seen.size;
      });
      if (!patched) throw new Error("trial gains: no tower reed material in the scene");
      for (const [k, t] of trials.entries()) {
        await page.evaluate((t) => {
          for (const [uniform, g] of [["uTrialBare", t.bare], ["uTrialNet", t.net]]) Object.assign(window.__trial[uniform].value, { x: g[0], y: g[1], z: g[2] });
        }, t);
        await frames(page, k ? 8 : 40);
        await page.screenshot({ path: join(outDir, `${id}-trial-${t.id}.png`) });
      }
      await page.evaluate(() => { for (const u of Object.values(window.__trial)) Object.assign(u.value, { x: 1, y: 1, z: 1 }); });
      await frames(page, 6);
    }
    await page.evaluate(() => { window.__windmill.libraryDebug.value = 2; });
    await frames(page, 6);
    await page.screenshot({ path: join(outDir, `${id}-albedo.png`) });
    await page.evaluate(() => { window.__windmill.libraryDebug.value = 0; });
    if (also.includes("nohaze")) {
      await page.evaluate(() => { window.__windmill.haze.density.value = 0; });
      await frames(page, 6);
      await page.screenshot({ path: join(outDir, `${id}-nohaze.png`) });
    }
    // The mask: one render by hand with every mesh flat, depth-tested, read back before the app draws again.
    const mask = await page.evaluate((netTop) => {
      const W = window.__windmill, { scene, camera, renderer } = W.view;
      const classes = [[/exterior-projected\/thatch-body/, "tower"], [/exterior-projected\/shed-walls/, 0x0000ff]];
      const flat = new Map(), of = (c) => {
        if (flat.has(c)) return flat.get(c);
        const m = W.makeFlat(c === "tower" ? 0xff0000 : c);
        if (c === "tower") {
          // The tower's thatch by where it is (the same fields as reed-surface.ts): red above the net band; below it
          // green for the net, yellow for the net on the west flat, and left out where the straw by the west door shows
          // or the west flat is only half arrived.
          m.onBeforeCompile = (s) => {
            s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vAt;")
              .replace("#include <project_vertex>", "#include <project_vertex>\nvAt = (modelMatrix * vec4(transformed, 1.0)).xyz;");
            s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vAt;")
              .replace("#include <dithering_fragment>", `#include <dithering_fragment>
                if (vAt.y < ${netTop.toFixed(3)}) {
                  float warm = smoothstep(0.58, 0.91, dot(normalize(vAt.xz), normalize(vec2(-0.96, -0.28))));
                  float byDoor = warm * (1.0 - smoothstep(0.05, 0.68, vAt.z)) * (1.0 - smoothstep(8.82, 9.32, vAt.y));
                  float west = smoothstep(0.68, 0.94, -normalize(vAt.xz).x);
                  gl_FragColor = byDoor > 0.15 || (west > 0.2 && west < 0.8) ? vec4(0.0, 0.0, 0.0, 1.0)
                    : west >= 0.8 ? vec4(1.0, 1.0, 0.0, 1.0) : vec4(0.0, 1.0, 0.0, 1.0);
                }`);
          };
          m.customProgramCacheKey = () => "by-place";
        }
        flat.set(c, m);
        return m;
      };
      // The surroundings place themselves in their own shaders: painted flat they would land on De Kat. Hide them.
      const hidden = ["city", "city-ground"].map((n) => scene.getObjectByName(n)).filter((o) => o?.visible);
      for (const o of hidden) o.visible = false;
      const was = [], background = scene.background;
      scene.traverse((o) => {
        if (!o.isMesh && !o.isPoints && !o.isSprite) return;
        const m = Array.isArray(o.material) ? o.material[0] : o.material;
        const hit = classes.find(([re]) => re.test(m?.name ?? ""));
        was.push([o, o.material]);
        o.material = of(hit ? hit[1] : 0x000000);
      });
      scene.background = null;
      renderer.setRenderTarget(null);
      renderer.render(scene, camera);
      const url = renderer.domElement.toDataURL("image/png");
      for (const [o, m] of was) o.material = m;
      for (const o of hidden) o.visible = true;
      scene.background = background;
      return url.split(",")[1];
    }, NET_TOP_Y);
    (await import("node:fs")).writeFileSync(join(outDir, `${id}-mask.png`), Buffer.from(mask, "base64"));
    await page.close();
    if (also.includes("nobake")) {
      const off = await open(`&track=${v.track}&bake=off`);
      await off.setViewportSize({ width: v.size[0], height: v.size[1] });
      await hold(off, v);
      await off.screenshot({ path: join(outDir, `${id}-nobake.png`) });
      await off.close();
    }
    console.log(`${id}: done`);
  }
  if (argv.includes("--phone")) {
    const phone = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
    const page = await phone.newPage();
    page.on("pageerror", (e) => errors.push(String(e)));
    await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&rpm=0`);
    await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
    await page.waitForTimeout(9500);
    await page.screenshot({ path: join(outDir, "phone.png") });
    await phone.close();
    console.log("phone: done");
  }
} finally {
  await browser.close();
  server.close();
}
if (errors.length) console.log(`page errors:\n  ${[...new Set(errors)].slice(0, 6).join("\n  ")}`);
process.exit(errors.length ? 1 : 0);
