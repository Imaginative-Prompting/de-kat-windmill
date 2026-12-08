// node tools/coldview.mjs <dist> <out-dir> [--public <dir>] [--mbps 20] [--rtt 50] [--browsers webkit,chromium]
//                         [--visit "name=query|key=value;key=value"]... [--stills]   (after |: what the app remembers)
// A cold visit on a phone-sized touch page over a shared, capped link, counted at the server. The server sends what the
// host sends (site/worker.js): opening packets and models as their .br sidecar, other .glb/.bin gzipped, text Brotli'd, the rest
// raw. For each visit it says which loader ran (the opening packet or the full loader), when the loading screen lifted,
// what had been sent by then, and when the full scene took over. --stills keeps a picture at the lift and at the end.
// Seconds are only comparable between runs made on an equally busy machine; bytes always are.

import { createServer } from "node:http";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { brotliCompressSync, constants, gzipSync } from "node:zlib";
import { quietBrowser } from "../../tools/browser.mjs";

const args = process.argv.slice(2);
const flags = new Set(["--stills"]);
const opt = (name, d) => (args.includes(name) ? args[args.indexOf(name) + 1] : d);
const [distArg, outArg] = args.filter((a, i) => !a.startsWith("--") && !(args[i - 1]?.startsWith("--") && !flags.has(args[i - 1])));
if (!distArg || !outArg) { console.error("usage: node tools/coldview.mjs <dist> <out-dir> [--public <dir>] [--mbps 20] [--rtt 50] [--browsers webkit,chromium] [--visit name=query] [--stills]"); process.exit(2); }
const roots = [resolve(distArg), ...(args.includes("--public") ? [resolve(opt("--public"))] : [])];
const out = resolve(outArg);
const mbps = Number(opt("--mbps", 20)), rtt = Number(opt("--rtt", 50));
const browsers = opt("--browsers", "webkit,chromium").split(",");
const visits = args.flatMap((a, i) => (a === "--visit" ? [args[i + 1]] : [])).map((v) => {
  const [query, kept] = v.slice(v.indexOf("=") + 1).split("|");
  return { name: v.slice(0, v.indexOf("=")), query, store: (kept ?? "").split(";").filter(Boolean).map((p) => p.split("=")) };
});
if (!visits.length) visits.push({ name: "plain", query: "", store: [] });
mkdirSync(out, { recursive: true });

const types = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".glb": "model/gltf-binary", ".ktx2": "image/ktx2" };
const text = new Set([".html", ".js", ".mjs", ".css", ".json", ".wasm", ".svg"]);
const find = (rel) => roots.map((root) => [root, join(root, rel)]).find(([root, p]) => p.startsWith(root) && existsSync(p) && statSync(p).isFile())?.[1];
const packed = new Map();
const encoded = (file, coding) => {
  const key = coding + file;
  if (!packed.has(key)) {
    const body = readFileSync(file);
    packed.set(key, coding === "br" ? brotliCompressSync(body, { params: { [constants.BROTLI_PARAM_QUALITY]: 5 } }) : gzipSync(body, { level: 6 }));
  }
  return packed.get(key);
};
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
let chunks = [], missing = [], freeAt = 0;
const server = createServer(async (q, r) => {
  const rel = decodeURIComponent(new URL(q.url, "http://x").pathname).replace(/^\/$/, "/index.html");
  const file = find(rel);
  await sleep(rtt);
  if (!file) { missing.push(rel); r.writeHead(404); return r.end(); }
  const accepts = q.headers["accept-encoding"] ?? "";
  const ext = extname(file), packet = /^\/openings\/.+\/scene-[0-9a-f]+\.bin$/.test(rel);
  const headers = { "content-type": types[ext] ?? "application/octet-stream", "cache-control": "no-store" };
  let body;
  // The host's connection is HTTPS, where every phone takes Brotli; this one is plain HTTP, where WebKit only offers
  // gzip, so the packet goes as gzip of the same size class if Brotli is not offered (the report says which).
  if ((packet || ext === ".glb") && /\bbr\b/.test(accepts) && existsSync(file + ".br")) { body = readFileSync(file + ".br"); headers["content-encoding"] = "br"; }
  else if ((text.has(ext) || ext === ".glb" || ext === ".bin") && /\b(br|gzip)\b/.test(accepts)) {
    const coding = text.has(ext) && /\bbr\b/.test(accepts) ? "br" : "gzip";
    body = encoded(file, coding);
    headers["content-encoding"] = coding;
  } else body = readFileSync(file);
  headers["content-length"] = body.length;
  r.writeHead(200, headers);
  const perMs = (mbps * 1e6) / 8 / 1000;
  for (let i = 0; i < body.length; i += 16384) {
    const chunk = body.subarray(i, i + 16384);
    const now = performance.now();
    freeAt = Math.max(freeAt, now) + chunk.length / perMs;
    if (freeAt > now) await sleep(freeAt - now);
    if (r.destroyed) return;
    r.write(chunk);
    chunks.push({ file: rel, bytes: chunk.length, at: Date.now(), coding: headers["content-encoding"] ?? "none" });
  }
  r.end();
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));

const upTo = (at) => {
  const files = new Map();
  for (const c of chunks) if (c.at <= at) files.set(c.file, (files.get(c.file) ?? 0) + c.bytes);
  const folders = {};
  for (const [file, bytes] of files) { const f = file.split("/").length > 2 ? file.split("/")[1] : "page"; folders[f] = (folders[f] ?? 0) + bytes; }
  return {
    megabytes: +([...files.values()].reduce((a, b) => a + b, 0) / 1e6).toFixed(2), requests: files.size,
    folders: Object.fromEntries(Object.entries(folders).sort((a, b) => b[1] - a[1]).map(([k, v]) => [k, +(v / 1e6).toFixed(3)])),
    largest: [...files].sort((a, b) => b[1] - a[1]).slice(0, 12).map(([file, bytes]) => [file, +(bytes / 1e6).toFixed(3)]),
    files: Object.fromEntries([...files].sort()),
  };
};

const engines = await quietBrowser();
const report = { dist: roots[0], mbps, rttMs: rtt, visits: [] };
for (const kind of browsers) {
  const browser = await engines[kind].launch(kind === "chromium" ? { args: ["--use-angle=metal", "--enable-gpu"] } : {});
  for (const visit of visits) {
    chunks = []; missing = []; freeAt = 0;
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
    const page = await context.newPage();
    const said = [];
    page.on("pageerror", (e) => said.push("pageerror: " + e.message));
    page.on("console", (m) => { if (["error", "warning"].includes(m.type())) said.push(`${m.type()}: ${m.text().slice(0, 300)}`); });
    if (visit.store.length) await page.addInitScript((kept) => { for (const [k, v] of kept) localStorage.setItem(k, v); }, visit.store);
    await page.addInitScript(() => {
      const seen = (window.__cold = {});
      const watch = () => {
        const el = document.getElementById("loading");
        if (!el) { requestAnimationFrame(watch); return; }
        const note = () => {
          if (!seen.liftAt && el.classList.contains("done")) {
            seen.liftAt = Date.now();
            requestAnimationFrame(() => requestAnimationFrame(() => Promise.all(el.getAnimations().map((a) => a.finished.catch(() => {}))).then(() => { seen.clearAt = Date.now(); })));
          }
        };
        new MutationObserver(note).observe(el, { attributes: true, attributeFilter: ["class"] });
        note();
      };
      watch();
    });
    const url = `http://127.0.0.1:${server.address().port}/${visit.query ? "?" + visit.query : ""}`;
    const t0 = Date.now();
    await page.goto(url, { waitUntil: "commit" });
    await page.waitForFunction(() => window.__cold?.clearAt, null, { timeout: 240000, polling: 50 });
    const seen = await page.evaluate(() => ({ ...window.__cold, packet: !!window.__millPacket, opening: !!window.__millOpening }));
    const name = `${kind}-${visit.name}`;
    if (args.includes("--stills")) await page.screenshot({ path: join(out, `${name}-lift.png`) });
    // The full scene: the packet's hand-over, or the full loader's last phase.
    const full = await page.waitForFunction(() => {
      const o = window.__millOpening;
      if (o) return o.active === false ? Date.now() : false;
      return window.__windmill?.loading.phase === "ready" ? Date.now() : false;
    }, null, { timeout: 240000, polling: 100 }).then((h) => h.jsonValue()).catch(() => null);
    if (full && args.includes("--stills")) { await page.waitForTimeout(1500); await page.screenshot({ path: join(out, `${name}-full.png`) }); }
    const row = {
      browser: kind, visit: visit.name, query: visit.query, store: visit.store,
      loader: seen.opening ? "opening packet" : seen.packet ? "packet asked, fell back to full loader" : "full loader",
      liftS: +((seen.liftAt - t0) / 1000).toFixed(2), clearS: +((seen.clearAt - t0) / 1000).toFixed(2),
      beforeLift: upTo(seen.liftAt),
      fullS: full ? +((full - t0) / 1000).toFixed(2) : null, beforeFull: full ? upTo(full) : null,
      packetCoding: [...new Set(chunks.filter((c) => c.file.startsWith("/openings/")).map((c) => c.coding))],
      missing: [...new Set(missing)], said: [...new Set(said)].slice(0, 12),
    };
    report.visits.push(row);
    console.log(`${kind} ${visit.name}: ${row.loader}; screen lifts ${row.liftS} s after ${row.beforeLift.megabytes} MB in ${row.beforeLift.requests} requests; full scene ${row.fullS ?? "never"} s (${row.beforeFull?.megabytes ?? "?"} MB)${row.said.length ? " · " + row.said[0] : ""}`);
    await context.close();
    writeFileSync(join(out, "coldview.json"), JSON.stringify(report, null, 1));
  }
  await browser.close();
}
server.close();
