// node tools/sound-check.mjs <dist> : the app's sound (src/ui/sound.ts), checked WITHOUT making a sound. An init script
// gives every AudioContext a destination that is an analyser into a gain of exactly 0, so the speakers get zeros while
// the level is measured. Checks: nothing is created or fetched before the first tap; the first tap starts the mix
// (level > 0); the mute silences it and unmuting brings it back; the choice survives a reload; a first tap on the mute
// starts it silent; ?sound=off makes nothing; no page errors. Exit code 1 on any FAIL. Its browsers are
// muted (tools/browser.mjs): sound is checked by measuring levels, never by listening.
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";
const { webkit } = await quietBrowser();
const dist = resolve(process.argv[2] ?? "dist-check");
const srv = createServer((q, r) => { const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html")); if (!existsSync(f) || !statSync(f).isFile()) { r.writeHead(404); return r.end(); } r.writeHead(200, { "content-type": { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".wav": "audio/wav" }[extname(f)] ?? "application/octet-stream" }); r.end(readFileSync(f)); });
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const SILENT = () => {
  const Real = window.AudioContext;
  window.__sinks = [];
  window.AudioContext = class extends Real {
    constructor(o) {
      super(o);
      const an = super.createAnalyser(); an.fftSize = 4096;
      const zero = super.createGain(); zero.gain.value = 0;
      an.connect(zero); zero.connect(super.destination);
      this.__an = an; window.__sinks.push({ an, zero, ctx: this });
    }
    get destination() { return this.__an; }
  };
  window.__level = () => { const s = window.__sinks[0]; if (!s) return null; const d = new Float32Array(s.an.fftSize); s.an.getFloatTimeDomainData(d); let e = 0, pk = 0; for (const x of d) { e += x * x; pk = Math.max(pk, Math.abs(x)); } return { rms: Math.sqrt(e / d.length), peak: pk, zeroGain: s.zero.gain.value, state: s.ctx.state }; };
};
const b = await webkit.launch();
const url = (extra = "") => `http://127.0.0.1:${srv.address().port}/?weather=filmed&time=11:47&track=runners-open${extra}`;
const fresh = async () => { const ctx = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true }); await ctx.addInitScript(SILENT); return ctx; };
const ok = (c, m) => { console.log((c ? "PASS " : "FAIL ") + m); if (!c) process.exitCode = 1; };
const level = async (page, ms = 1500) => { let mx = 0, pk = 0, st; const t0 = Date.now(); while (Date.now() - t0 < ms) { const l = await page.evaluate(() => window.__level()); if (l) { mx = Math.max(mx, l.rms); pk = Math.max(pk, l.peak); st = l; } await page.waitForTimeout(100); } return { rms: +mx.toFixed(5), peak: +pk.toFixed(4), zeroGain: st?.zeroGain, state: st?.state }; };

// 1. Before a tap: no context, nothing fetched; the button is there.
const ctx1 = await fresh();
const page = await ctx1.newPage();
const audioReqs = []; page.on("request", (r) => { if (/\/audio\//.test(r.url())) audioReqs.push(r.url()); });
const errors = []; page.on("pageerror", (e) => errors.push(e.message)); page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
await page.goto(url());
await page.waitForFunction(() => window.__windmill?.sim?.() && window.__windmill.library?.status?.firstViewAt != null && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
await page.waitForTimeout(2000);
const before = await page.evaluate(() => ({ status: window.__windmill.sound.status, contexts: window.__sinks.length, button: !document.getElementById("sound-btn").hidden, pressed: document.getElementById("sound-btn").getAttribute("aria-pressed") }));
ok(before.status === "waiting" && before.contexts === 0 && audioReqs.length === 0 && before.button && before.pressed === "false", `before the first tap: ${JSON.stringify(before)}, audio requests ${audioReqs.length}`);
// 2. The first tap (on the view) starts it.
await page.touchscreen.tap(195, 500);
await page.waitForFunction(() => window.__windmill.sound.status === "playing" || window.__windmill.sound.status === "failed", null, { timeout: 30000 });
const st = await page.evaluate(() => window.__windmill.sound.status);
const on = await level(page, 3000);
ok(st === "playing" && on.rms > 1e-4 && on.state === "running" && on.zeroGain === 0, `after the first tap: ${st}, ${audioReqs.length} samples fetched, level ${JSON.stringify(on)} (silent at the speakers: gain ${on.zeroGain})`);
// 3. The mute.
await page.click("#sound-btn");
await page.waitForTimeout(800);
const off = await level(page, 1500);
const pressed = await page.evaluate(() => document.getElementById("sound-btn").getAttribute("aria-pressed"));
ok(off.rms < on.rms / 100 && pressed === "true", `muted: level ${JSON.stringify(off)}, aria-pressed ${pressed}`);
await page.click("#sound-btn");
await page.waitForTimeout(800);
const back = await level(page, 1500);
ok(back.rms > on.rms / 10, `unmuted: level ${JSON.stringify(back)}`);
// 4. The choice is remembered.
await page.click("#sound-btn");
await page.reload();
await page.waitForFunction(() => window.__windmill?.sound, null, { timeout: 180000 });
const kept = await page.evaluate(() => ({ pressed: document.getElementById("sound-btn").getAttribute("aria-pressed"), muted: window.__windmill.sound.muted }));
ok(kept.pressed === "true" && kept.muted === true, `muted after a reload: ${JSON.stringify(kept)}`);
ok(errors.length === 0, `page errors: ${errors.length} ${errors.slice(0, 2).join(" | ")}`);
await ctx1.close();

// 5. A first tap on the mute itself: it starts, silent.
const ctx2 = await fresh();
const p2 = await ctx2.newPage();
await p2.goto(url());
await p2.waitForFunction(() => window.__windmill?.sim?.() && window.__windmill.library?.status?.firstViewAt != null && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
await p2.evaluate(() => { try { localStorage.removeItem("dekat.sound"); } catch {} });
await p2.click("#sound-btn");
await p2.waitForFunction(() => ["playing", "failed"].includes(window.__windmill.sound.status), null, { timeout: 30000 });
const firstMute = await level(p2, 2000);
ok(firstMute.rms < 1e-5, `first tap on the mute: silent from the start (${JSON.stringify(firstMute)})`);
await ctx2.close();

// 6. ?sound=off (the checks): no button, no context, whatever is tapped.
const ctx3 = await fresh();
const p3 = await ctx3.newPage();
await p3.goto(url("&sound=off"));
await p3.waitForFunction(() => window.__windmill?.sim?.() && window.__windmill.library?.status?.firstViewAt != null && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
await p3.touchscreen.tap(195, 500);
await p3.waitForTimeout(1500);
const offq = await p3.evaluate(() => ({ status: window.__windmill.sound.status, contexts: window.__sinks.length, hidden: document.getElementById("sound-btn").hidden }));
ok(offq.status === "off" && offq.contexts === 0 && offq.hidden, `?sound=off: ${JSON.stringify(offq)}`);
await ctx3.close();
await b.close(); srv.close();
