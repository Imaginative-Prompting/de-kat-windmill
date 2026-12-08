// node tools/no-audio-check.mjs <dist> : a build without the sound bank (public/audio is local media, so a clean checkout
// has only SOURCES.md there): the sound control hidden, nothing fetched from audio/, no AudioContext, no 404s or console
// errors, even after taps. Any AudioContext would be counted (and silenced: a gain of exactly 0 before the speakers).
// Set up (sandbox off): git worktree add --detach local/wt-noaudio HEAD; clone app/node_modules and every app/public/*
// but audio into it (cp -c -R); npx vite build --outDir dist-check in its app/; run this through
// on local/wt-noaudio/app/dist-check; git worktree remove --force local/wt-noaudio after. Exit 1 on any FAIL.
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";
const { webkit } = await quietBrowser();
const dist = resolve(process.argv[2]);
const types = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const misses = [];
const srv = createServer((q, r) => {
  const f = join(dist, decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html"));
  if (!existsSync(f) || !statSync(f).isFile()) { misses.push(q.url); r.writeHead(404); return r.end(); }
  r.writeHead(200, { "content-type": types[extname(f)] ?? "application/octet-stream" }); r.end(readFileSync(f));
});
await new Promise((ok) => srv.listen(0, "127.0.0.1", ok));
const b = await webkit.launch();
const ctx = await b.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, hasTouch: true, isMobile: true });
await ctx.addInitScript(() => {
  const Real = window.AudioContext;
  window.__contexts = 0;
  window.AudioContext = class extends Real {
    constructor(o) { super(o); window.__contexts++; const z = super.createGain(); z.gain.value = 0; z.connect(super.destination); this.__z = z; }
    get destination() { return this.__z; }
  };
});
const page = await ctx.newPage();
const errors = [], audioRequests = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
page.on("request", (r) => { if (/\/audio\//.test(r.url())) audioRequests.push(r.url()); });
await page.goto(`http://127.0.0.1:${srv.address().port}/?weather=filmed&time=11:47&track=runners-open`);
await page.waitForFunction(() => window.__windmill?.library?.status?.firstViewAt != null && window.__windmill.sim() && (window.__windmill?.loading?.phase ?? "ready") === "ready", null, { timeout: 180000 });
await page.waitForTimeout(2000);
await page.touchscreen.tap(195, 420); await page.waitForTimeout(800);
await page.touchscreen.tap(120, 300); await page.waitForTimeout(1500);
const r = await page.evaluate(() => ({
  status: window.__windmill.sound.status, buttonHidden: document.getElementById("sound-btn").hidden,
  buttonShown: document.getElementById("sound-btn").getBoundingClientRect().width > 0, contexts: window.__contexts,
  report: window.__windmill.report.filter((l) => /sound/.test(l)),
}));
const ok = (c, m) => { console.log((c ? "PASS " : "FAIL ") + m); if (!c) process.exitCode = 1; };
ok(r.status === "off" && r.buttonHidden && !r.buttonShown, `the sound control is hidden (status ${r.status}, hidden ${r.buttonHidden}, rendered ${r.buttonShown})`);
ok(r.contexts === 0, `no AudioContext after two taps (${r.contexts})`);
ok(audioRequests.length === 0, `nothing fetched from audio/ (${audioRequests.length})`);
ok(misses.filter((u) => /audio/.test(u)).length === 0, `no 404 for audio (${misses.filter((u) => /audio/.test(u)).join(", ")})`);
ok(errors.length === 0, `no console errors (${errors.slice(0, 2).join(" | ")})`);
console.log("the app's own note:", JSON.stringify(r.report), "| all 404s:", misses.length, misses.slice(0, 3).join(", "));
await b.close(); srv.close();
