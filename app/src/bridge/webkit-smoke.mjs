// Run from the project root: node app/src/bridge/webkit-smoke.mjs (see BRIDGE.md).
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { cpus, release } from "node:os";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { quietBrowser } from "../../../tools/browser.mjs";

const { webkit } = await quietBrowser();

const app = fileURLToPath(new URL("../../", import.meta.url));
const entry = fileURLToPath(new URL("./client.ts", import.meta.url));
const bundle = await build({ root: app, configFile: false, publicDir: false, logLevel: "warn",
  worker: { format: "es" }, build: { write: false, target: "safari17", modulePreload: false,
    rolldownOptions: { input: entry, preserveEntrySignatures: "strict", output: { entryFileNames: "client.js" } } } });
const assets = new Map(bundle.output.map(file => ["/" + file.fileName, file.type === "chunk" ? file.code : file.source]));
assert.ok(assets.has("/client.js") && assets.size >= 2, "production build must emit a separate worker");
const server = createServer((req, res) => {
  if (req.url === "/") {
    res.setHeader("Content-Type", "text/html");
    res.end('<!doctype html><meta name="viewport" content="width=device-width, initial-scale=1"><title>Mill worker check</title>');
  } else if (assets.has(req.url)) {
    res.setHeader("Content-Type", "text/javascript");
    res.end(assets.get(req.url));
  } else { res.statusCode = 404; res.end(); }
});
let browser, timeout;
try {
  await new Promise((resolve, reject) => { server.once("error", reject); server.listen(0, "127.0.0.1", resolve); });
  browser = await webkit.launch();
  timeout = setTimeout(() => { void browser.close(); }, 75_000);
  const context = await browser.newContext({ viewport: { width: 390, height: 844 },
    isMobile: true, hasTouch: true, deviceScaleFactor: 3 });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.goto("http://127.0.0.1:" + server.address().port);
  const trials = await page.evaluate(async () => {
    const { MillClient } = await import("/client.js");
    const results = [];
    for (const [mode, hz] of [["miller", 60], ["tour", 30]]) {
      const client = new MillClient({ mode, paused: true, displayHz: hz,
        mill: { initialRpm: 8, brakeRope: 1, chopping: true, engaged: { n: true, s: true },
          cloth: Array(4).fill(mode === "miller" ? "vol" : "lange halve") },
        weather: { mode: "manual", manual: { speed10: 9, fromDeg: 90, turbulence: 0, meanderDeg: 0, gusts: [] } } });
      try {
        await client.ready;
        for (const target of ["n", "s", "tub"]) {
          for (let i = 0; i < 4; i++) await client.send({ type: "feed", target, kg: 3 });
        }
        await client.send({ type: "step", ticks: 8 * 240 });
        const start = client.poses.latest;
        let compute = 0, passes = 0, strikes = 0, delivered = 0;
        const unsubscribe = client.onFrame(f => {
          delivered++;
          compute += f.timing.computeMs;
          for (const event of f.events) {
            if (event.type === "chisel-strike") strikes += event.count;
            else if (event.type === "sail-pass") passes++;
          }
        });
        // One full snapshot per display interval, driven as fast as replies arrive. Each
        // round trip includes both message queues, cloning, delivery and a main-thread pose read.
        const costs = [], seconds = 16;
        const started = performance.now();
        for (let frame = 0; frame < hz * seconds; frame++) {
          const sent = performance.now();
          await client.send({ type: "step", ticks: 240 / hz });
          client.poses.sample();
          costs.push(performance.now() - sent);
        }
        const elapsed = performance.now() - started;
        const end = client.poses.latest;
        unsubscribe();
        // Separately exercise the self-paced worker and requestAnimationFrame interpolation.
        await client.send({ type: "resume" });
        let raf = 0, blended = 0, publications = 0, droppedS = 0;
        const unlive = client.onFrame(f => { publications++; droppedS += f.timing.droppedWallS; });
        const liveStart = performance.now();
        await new Promise(resolve => {
          function draw(t) {
            const sample = client.poses.sample(t);
            if (sample && sample.timeS < client.poses.latest.mill.timeS) blended++;
            raf++;
            if (performance.now() - liveStart < 2000) requestAnimationFrame(draw); else resolve();
          }
          requestAnimationFrame(draw);
        });
        unlive();
        await client.send({ type: "pause" });
        const paused = client.poses.latest;
        results.push({ mode, hz, simulatedS: end.mill.timeS - start.mill.timeS, delivered, passes, strikes,
          computeMsPerSimS: compute / seconds, roundTripMsPerSimS: elapsed / seconds,
          p95RoundTripMs: costs.sort((a, b) => a - b)[Math.ceil(costs.length * .95) - 1],
          northWorkJ: end.mill.bedWorkJ.n - start.mill.bedWorkJ.n,
          southWorkJ: end.mill.bedWorkJ.s - start.mill.bedWorkJ.s, cutJ: end.tub.cutJ - start.tub.cutJ,
          liveHz: publications * 1000 / (performance.now() - liveStart), liveSimS: paused.mill.timeS - end.mill.timeS,
          raf, blended, droppedS });
      } finally { client.close(); }
    }
    return results;
  });
  console.log(JSON.stringify({ hardware: cpus()[0].model, darwin: release(), webkit: browser.version(),
    viewport: "390x844 @3x", trials }, null, 2));
  assert.deepEqual(errors, []);
  for (const s of trials) {
    assert.equal(s.delivered, s.hz * s.simulatedS);
    assert.ok(s.passes && s.strikes && s.northWorkJ > 0 && s.southWorkJ > 0 && s.cutJ > 0, "mill and tub must do work");
    assert.ok(s.liveSimS >= 1.8 && s.liveHz >= .85 * s.hz && s.blended > 0, "self-paced worker and renderer");
    // Reserve 4x end-to-end headroom on the desktop WebKit proxy. Hardware acceptance is a separate observation.
    assert.ok(s.roundTripMsPerSimS < 250, "fourfold real-time headroom");
  }
} finally {
  clearTimeout(timeout);
  try { await browser?.close(); }
  finally { server.closeAllConnections(); await new Promise(resolve => server.close(resolve)); }
}
