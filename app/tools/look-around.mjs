// node tools/look-around.mjs <dist> <out dir> [--track stage-ring] [--u 0.22] [--yaws -0.9,-0.45,0,0.45] [--pitches -0.45,0,0.2]
//                            [--views u:headingDeg:pitchDeg,…]
// The look-around check (design note, 4 Dec): stands on one point of a
// track at phone size in quiet WebKit, turns the head through a grid of yaw × pitch offsets (radians, the tour's own drag),
// and for each heading saves a still and records which baked area is lit. One point, many headings: the light must not
// change with where the camera looks.
import { createServer } from "node:http";
import { mkdirSync, readFileSync, existsSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";

const [distArg, outArg, ...rest] = process.argv.slice(2);
if (!distArg || !outArg) { console.error("usage: node tools/look-around.mjs <dist> <out dir> [--track id] [--u 0..1] [--yaws a,b] [--pitches a,b]"); process.exit(2); }
const opt = (k, d) => { const i = rest.indexOf(`--${k}`); return i >= 0 ? rest[i + 1] : d; };
const dist = resolve(distArg), out = resolve(outArg);
const track = opt("track", "stage-ring"), u = Number(opt("u", "0.22"));
const yaws = opt("yaws", "-0.9,-0.45,0,0.45").split(",").map(Number), pitches = opt("pitches", "-0.45,0,0.2").split(",").map(Number);
mkdirSync(out, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2", ".png": "image/png", ".jpg": "image/jpeg", ".hdr": "application/octet-stream", ".wasm": "application/wasm", ".bin": "application/octet-stream" };
const server = createServer((req, res) => {
  const p = decodeURIComponent(new URL(req.url, "http://x").pathname);
  let f = join(dist, p === "/" ? "index.html" : p);
  if (!f.startsWith(dist) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  res.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const port = server.address().port;
const { webkit } = await quietBrowser();
const browser = await webkit.launch();
const results = [];
try {
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
  const page = await ctx.newPage();
  await page.goto(`http://127.0.0.1:${port}/?track=${track}&sound=off`);
  await page.waitForFunction(() => (window.__windmill?.loading?.phase ?? "") === "ready", null, { timeout: 240000 });
  await page.waitForFunction(() => window.__windmill?.baked?.()?.prepared === true, null, { timeout: 240000 }).catch(() => {});
  await page.evaluate(([id, at]) => { const W = window.__windmill; W.setTrack(id, true); W.tour.railTo(at); }, [track, u]);
  await page.waitForTimeout(5000);
  await page.evaluate(() => window.__windmill.tour.railRelease());
  // --views u:headingDeg:pitchDeg,… : exact views, held by holdCamera (the heading turned about the vertical from the
  // track's designed pose at u, then pitched), the same views the area sweep tested.
  const views = opt("views", "");
  if (views) {
    await page.evaluate(() => window.__windmill.freeze(true));
    for (const v of views.split(",")) {
      const [vu, vh, vp] = v.split(":").map(Number);
      const area = await page.evaluate(async ([id, vu, vh, vp]) => {
        const W = window.__windmill, V = W.view.camera.position.constructor, Q = W.view.camera.quaternion.constructor;
        const p = W.tour.designedPose(id, vu), up = new V(0, 1, 0);
        const dir = new V(0, 0, -1).applyQuaternion(p.quaternion).applyQuaternion(new Q().setFromAxisAngle(up, (vh * Math.PI) / 180));
        const right = new V().crossVectors(dir, up).normalize();
        dir.applyQuaternion(new Q().setFromAxisAngle(right, (vp * Math.PI) / 180)).normalize();
        const B = (g) => [g.x, -g.z, g.y]; // glTF (Y up) → Blender (Z up)
        const d = B(dir), aspect = innerWidth / innerHeight, fov = W.tour.effectiveFov(p.fov);
        W.holdCamera({ pos: B(p.position), ypr: [(Math.atan2(d[0], d[1]) * 180) / Math.PI, (Math.asin(d[2]) * 180) / Math.PI, 0], f_mm: 36 / aspect / 2 / Math.tan((fov * Math.PI) / 360), aspect });
        await new Promise((ok) => setTimeout(ok, 3000));
        return W.baked()?.status.active ?? null;
      }, [track, vu, vh, vp]);
      const name = `u${vu.toFixed(3)}_h${vh}_p${vp}`.replaceAll("-", "m");
      await page.screenshot({ path: join(out, `${name}.png`) });
      results.push({ u: vu, yaw: vh, pitch: vp, area, still: `${name}.png` });
      console.log(`${name}: lit area ${area}`);
    }
  } else for (const pitch of pitches) for (const yaw of yaws) {
    // Back to the track's own heading, then this offset.
    // Held, as a finger on the screen holds it (released, the look eases home on this branch).
    await page.evaluate(([y, p]) => { const T = window.__windmill.tour; T.yaw.value = 0; T.pitch.value = 0; T.yaw.vel = 0; T.pitch.vel = 0; T.look(y, p); }, [yaw, pitch]);
    await page.waitForTimeout(2500); // the light picks every 10 frames; a new area loads its lit copies
    const area = await page.evaluate(() => window.__windmill.baked?.()?.status.active ?? null);
    const name = `y${yaw.toFixed(2)}_p${pitch.toFixed(2)}`.replaceAll("-", "m");
    await page.screenshot({ path: join(out, `${name}.png`) });
    results.push({ yaw, pitch, area, still: `${name}.png` });
    console.log(`${name}: lit area ${area}`);
  }
} finally {
  await browser.close();
  server.close();
}
writeFileSync(join(out, "look-around.json"), JSON.stringify({ dist, track, u, results }, null, 2) + "\n");
const areas = new Set(results.map((r) => r.area));
console.log(`${track} at u=${u}: ${results.length} headings, lit areas ${[...areas].join(", ")}${areas.size > 1 ? "  ← THE LIGHT CHANGES WITH THE HEADING" : ""}`);
process.exit(areas.size > 1 ? 1 : 0);
