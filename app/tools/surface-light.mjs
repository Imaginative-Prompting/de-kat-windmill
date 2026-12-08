// The shed's tarred walls and tiled roof (and what stands beside them) through the solved cameras, in the quiet Chrome for
// Testing:
//   node tools/surface-light.mjs <dist> <outDir> [--views 2065,2051,2058]      (from app/)
// Per view: <view>.png as shipped; <view>-mask.png (the shed's walls red, its roof green, the drying shed blue, the plain
// tarred boarding yellow, the stage's pale green rail magenta, the boards under the thatch cyan); and one still per trial
// of <outDir>/trials.json: {"id", "walls"|"roof"|"drying"|"boarding": [r,g,b] linear albedo gains on top of the build's,
// "ao": 0..1 how much of the material's AO map to keep (1), "rough": a roughness to force on those four (0 = its own)}.
// tools/materials/calibrate_r13_shed.py reads the folder.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { VIEWS } from "./his-views.mjs";
import { quietBrowser } from "../../tools/browser.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const [dist, outDir] = [resolve(argv[0]), resolve(argv[1])];
const views = opt("views", "2065,2051,2058").split(",").filter(Boolean);
mkdirSync(outDir, { recursive: true });
const trialsFile = join(outDir, "trials.json");
const trials = existsSync(trialsFile) ? JSON.parse(readFileSync(trialsFile, "utf8")) : [];
// [name in a trial, material, mask colour]
const SURFACES = [
  ["walls", "exterior-projected/shed-walls", 0xff0000],
  ["roof", "exterior-projected/shed-roof", 0x00ff00],
  ["drying", "exterior-projected/drying-shed", 0x0000ff],
  ["boarding", "ext-shed-cladding/tarred-boarding", 0xffff00],
  [null, "ext-mill-paint/skirt-green", 0xff00ff],
  [null, "exterior-projected/stage-skirt", 0x00ffff],
];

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
  for (const id of views) {
    const v = VIEWS[id];
    const page = await ctx.newPage();
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error" && !/404/.test(m.text())) errors.push(m.text().slice(0, 300)); });
    await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&rpm=0&track=${v.track}`);
    await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
    await page.evaluate(() => document.body.classList.add("clean"));
    await page.waitForTimeout(9500); // the load's caption has come and gone (it pulses its parts)
    const frames = (n) => page.evaluate((n) => new Promise((ok) => { let k = 0; const f = () => (++k >= n ? ok() : requestAnimationFrame(f)); requestAnimationFrame(f); }), n);
    await page.setViewportSize({ width: v.size[0], height: v.size[1] });
    await page.evaluate((v) => {
      const W = window.__windmill;
      W.pose({ sailDeg: v.sailDeg, capYawDeg: v.capYawDeg });
      W.holdCamera({ pos: v.pos, ypr: v.ypr, f_mm: v.f_mm, aspect: v.size[0] / v.size[1] });
    }, v);
    await frames(60);
    await page.screenshot({ path: join(outDir, `${id}.png`) });
    const mask = await page.evaluate((SURFACES) => {
      const W = window.__windmill, { scene, camera, renderer } = W.view;
      const black = W.makeFlat(0x000000), flat = SURFACES.map(([, , colour]) => W.makeFlat(colour));
      // The surroundings place themselves in their own shaders: painted flat they would land on De Kat. Hide them.
      const hidden = ["city", "city-ground"].map((n) => scene.getObjectByName(n)).filter((o) => o?.visible);
      for (const o of hidden) o.visible = false;
      const was = [], background = scene.background;
      scene.traverse((o) => {
        if (!o.isMesh && !o.isPoints && !o.isSprite) return;
        const name = (Array.isArray(o.material) ? o.material[0] : o.material)?.name ?? "";
        const i = SURFACES.findIndex(([, material]) => name.includes(material));
        was.push([o, o.material]);
        o.material = i < 0 ? black : flat[i];
      });
      scene.background = null;
      renderer.setRenderTarget(null);
      renderer.render(scene, camera);
      const url = renderer.domElement.toDataURL("image/png");
      for (const [o, m] of was) o.material = m;
      for (const o of hidden) o.visible = true;
      scene.background = background;
      return url.split(",")[1];
    }, SURFACES);
    writeFileSync(join(outDir, `${id}-mask.png`), Buffer.from(mask, "base64"));
    if (trials.length) {
      const patched = await page.evaluate((SURFACES) => {
        const W = window.__windmill, seen = new Map();
        const uniforms = (window.__trial = {});
        const after = "diffuseColor.rgb = libBase.rgb;"; // library-shader.ts: the albedo as fetched
        const aoLine = "reflectedLight.indirectDiffuse *= orm.r; reflectedLight.indirectSpecular *= orm.r;";
        W.view.scene.traverse((o) => {
          for (const m of o.isMesh ? [].concat(o.material) : []) {
            const surface = SURFACES.find(([key, material]) => key && m.name?.includes(material))?.[0];
            if (!surface || seen.has(m)) continue;
            seen.set(m, surface);
            const u = (uniforms[surface] ??= { uTrialGain: { value: { x: 1, y: 1, z: 1 } }, uTrialAo: { value: 1 }, uTrialRough: { value: 0 } });
            const compile = m.onBeforeCompile, key = m.customProgramCacheKey();
            m.onBeforeCompile = function (shader, renderer) {
              compile.call(this, shader, renderer);
              for (const line of [after, aoLine, "#include <lights_physical_fragment>"]) {
                if (!shader.fragmentShader.includes(line)) console.error(`trials: the shader no longer has ${line}`);
              }
              Object.assign(shader.uniforms, u);
              shader.fragmentShader = "uniform vec3 uTrialGain; uniform float uTrialAo, uTrialRough;\n" + shader.fragmentShader
                .replace(after, `${after}\n  diffuseColor.rgb *= uTrialGain;`)
                .replace(aoLine, "float trialAo = mix(1.0, orm.r, uTrialAo); reflectedLight.indirectDiffuse *= trialAo; reflectedLight.indirectSpecular *= trialAo;")
                .replace("#include <lights_physical_fragment>", "if (uTrialRough > 0.0) roughnessFactor = uTrialRough;\n#include <lights_physical_fragment>");
            };
            m.customProgramCacheKey = () => `${key}|trial-${surface}`;
            m.needsUpdate = true;
          }
        });
        return [...seen.values()];
      }, SURFACES);
      if (!patched.includes("walls") || !patched.includes("roof")) throw new Error(`trials: only found ${patched.join(", ") || "nothing"}`);
      for (const [k, t] of trials.entries()) {
        await page.evaluate((t) => {
          for (const [surface, u] of Object.entries(window.__trial)) {
            const g = t[surface] ?? [1, 1, 1];
            Object.assign(u.uTrialGain.value, { x: g[0], y: g[1], z: g[2] });
            u.uTrialAo.value = t.ao ?? 1;
            u.uTrialRough.value = t.rough ?? 0;
          }
        }, t);
        await frames(k ? 8 : 40);
        await page.screenshot({ path: join(outDir, `${id}-trial-${t.id}.png`) });
      }
    }
    await page.close();
    console.log(`${id}: done`);
  }
} finally {
  await browser.close();
  server.close();
}
if (errors.length) console.log(`page errors:\n  ${[...new Set(errors)].slice(0, 8).join("\n  ")}`);
process.exit(errors.length ? 1 : 0);
