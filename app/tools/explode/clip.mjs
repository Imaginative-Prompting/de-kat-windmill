// The film's opening move as a clip: the mill opens, is held while the camera drifts, and closes again. Drawn frame by
// frame (the machine posed and the amount set for each), in the quiet Chrome for Testing, silent.
//   node tools/explode/clip.mjs <dist> <out.mp4> [--size 1920x1080] [--fps 30] [--rpm 6]   (from app/,

import { createServer } from "node:http";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, extname, join, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { quietBrowser } from "../../../tools/channel.mjs";

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const [dist, out] = [resolve(argv[0]), resolve(argv[1])];
const [W, H] = opt("size", "1920x1080").split("x").map(Number);
const FPS = Number(opt("fps", 30)), RPM = Number(opt("rpm", 6));

// The move (seconds). The camera is the film capture's opened framing, at 10.5° and 30 mm so the sails stay in the frame.
const T = { opened: 3.2, drifted: 7.8, end: 10 };
const CAM = { from: { pos: [-48.18, -53.51, 8], yaw: 42 }, to: { pos: [-33.8, -63.57, 8], yaw: 28 }, pitch: 10.5, f_mm: 30 };
const ease = (t) => { const x = Math.min(1, Math.max(0, t)); return x * x * (3 - 2 * x); };
const amountAt = (t) => (t <= T.opened ? ease(t / T.opened) : t <= T.drifted ? 1 : 1 - ease((t - T.drifted) / (T.end - T.drifted)));
const camAt = (t) => {
  const k = ease((t - T.opened) / (T.drifted - T.opened));
  return {
    pos: CAM.from.pos.map((v, i) => v + (CAM.to.pos[i] - v) * k),
    ypr: [CAM.from.yaw + (CAM.to.yaw - CAM.from.yaw) * k, CAM.pitch, 0],
    f_mm: CAM.f_mm,
    aspect: W / H,
  };
};

const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const server = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" });
  r.end(readFileSync(f));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
mkdirSync(dirname(out), { recursive: true });
const frames = mkdtempSync(join(tmpdir(), "explode-clip-"));
const { chromium } = await quietBrowser();
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto(`http://127.0.0.1:${server.address().port}/?sim=off&sound=off&rpm=0&track=water`);
  await page.waitForFunction(() => window.__windmill?.loading?.phase === "ready" && window.__windmill.loading.allReady(), null, { timeout: 300000 });
  await page.evaluate(() => document.body.classList.add("clean"));
  // One frame drawn at `t`: posed, held, opened; two animation frames so the picture is the new one.
  const at = (t) => page.evaluate(({ a, cam, sailDeg }) => new Promise((ok) => {
    const M = window.__windmill;
    M.pose({ sailDeg, capYawDeg: -101 });
    M.holdCamera(cam);
    M.explode.set(a);
    requestAnimationFrame(() => requestAnimationFrame(ok));
  }), { a: amountAt(t), cam: camAt(t), sailDeg: 20 + RPM * 6 * t });
  // Settle: the light's views at this camera, and the pieces cut and compiled, before the first frame is taken.
  await at(T.opened);
  await page.waitForTimeout(1500);
  await at(0);
  await page.waitForTimeout(2500);
  const total = Math.round(T.end * FPS) + 1, t0 = Date.now();
  for (let i = 0; i < total; i++) {
    await at(i / FPS);
    await page.screenshot({ path: join(frames, `f${String(i).padStart(4, "0")}.jpg`), type: "jpeg", quality: 94 });
  }
  console.log(`${total} frames in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  console.log(errors.length ? `page errors:\n  ${[...new Set(errors)].slice(0, 8).join("\n  ")}` : "no page errors");
  execFileSync("ffmpeg", ["-hide_banner", "-loglevel", "error", "-y", "-framerate", String(FPS), "-i", join(frames, "f%04d.jpg"), "-an", "-c:v", "libx264", "-crf", "17", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], { stdio: "inherit" });
  console.log(`wrote ${out}`);
} finally {
  await browser.close();
  server.close();
  rmSync(frames, { recursive: true, force: true }); // this run's own temporary frames
}
