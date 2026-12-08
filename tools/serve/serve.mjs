#!/usr/bin/env node
/**
 * The review's preview server for the phone (WP-04). Read-only, static, bound to 127.0.0.1, exposed only through
 * `tailscale serve`. It replaces `python3 -m http.server`: on 30 Nov the 1.4 MB GLB never finished arriving on the iPhone
 * over the tailnet ("TypeError: Load failed"), though every local fetch worked.
 *
 *   node tools/serve/serve.mjs --root local/release/current [--port 7479]
 *
 * - Serves the folder `--root` points at, resolved on every request, so a release swaps atomically by re-pointing the
 *   `current` symlink (never serve app/dist itself: a rebuild empties it).
 * - HTTP/1.1 keep-alive, exact Content-Length, gzip for text and GLB when the client accepts it (precomputed per file
 *   and mtime), byte ranges, correct MIME types (model/gltf-binary for .glb).
 * - Logs one JSON line per request: path, status, bytes sent, encoding, ms, and whether the client aborted mid-body.
 */
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { GZIP, acceptsGzip, gzipBody } from "./encoding.mjs";

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const ROOT = arg("--root");
const PORT = Number(arg("--port", "7479"));
if (!ROOT) { console.error("usage: serve.mjs --root <release dir or symlink> [--port 7479]"); process.exit(2); }

const MIME = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8", ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json", ".bin": "application/octet-stream", ".wasm": "application/wasm", ".png": "image/png",
  ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".ktx2": "image/ktx2", ".hdr": "application/octet-stream",
  ".wav": "audio/wav", ".ogg": "audio/ogg", ".mp3": "audio/mpeg", ".txt": "text/plain; charset=utf-8",
};
const gzCache = new Map(); // abs path -> { mtimeMs, buf }

function resolve(urlPath) {
  const root = fs.realpathSync(ROOT);
  let rel = decodeURIComponent(urlPath.split("?")[0]);
  if (rel.endsWith("/")) rel += "index.html";
  const abs = path.resolve(root, "." + rel);
  if (abs !== root && !abs.startsWith(root + path.sep)) return null;
  try { return fs.statSync(abs).isFile() ? abs : null; } catch { return null; }
}

function gz(abs, stat) {
  const c = gzCache.get(abs);
  if (c && c.mtimeMs === stat.mtimeMs) return c.buf;
  const buf = gzipBody(fs.readFileSync(abs));
  gzCache.set(abs, { mtimeMs: stat.mtimeMs, buf });
  return buf;
}

const server = http.createServer((req, res) => {
  const t0 = Date.now();
  const log = { t: new Date().toISOString(), m: req.method, p: req.url, ua: (req.headers["user-agent"] || "").slice(0, 60) };
  let sent = 0;
  const origWrite = res.write.bind(res), origEnd = res.end.bind(res);
  res.write = (chunk, ...a) => { if (chunk) sent += chunk.length; return origWrite(chunk, ...a); };
  res.end = (chunk, ...a) => { if (chunk && typeof chunk !== "function") sent += chunk.length; return origEnd(chunk, ...a); };
  res.on("close", () => {
    log.status = res.statusCode; log.bytes = sent; log.ms = Date.now() - t0; log.aborted = !res.writableFinished;
    console.log(JSON.stringify(log));
  });

  if (req.url === "/health") { res.writeHead(200, { "Content-Type": "application/json" }); res.end('{"ok":true}'); return; }
  if (req.method !== "GET" && req.method !== "HEAD") { res.writeHead(405); res.end(); return; }
  const abs = resolve(req.url || "/");
  if (!abs) { res.writeHead(404, { "Content-Type": "text/plain" }); res.end("not found"); return; }
  const stat = fs.statSync(abs);
  const ext = path.extname(abs).toLowerCase();
  const headers = {
    "Content-Type": MIME[ext] || "application/octet-stream",
    "Cache-Control": ext === ".html" || ext === ".json" ? "no-cache" : "public, max-age=300",
    "Last-Modified": stat.mtime.toUTCString(),
    "Accept-Ranges": "bytes",
    "Vary": "Accept-Encoding",
  };

  const range = req.headers.range;
  if (range) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(range);
    let start = m && m[1] ? Number(m[1]) : NaN, end = m && m[2] ? Number(m[2]) : stat.size - 1;
    if (m && !m[1] && m[2]) { start = Math.max(0, stat.size - Number(m[2])); end = stat.size - 1; }
    if (!m || !(start >= 0) || start > end || end >= stat.size) {
      res.writeHead(416, { "Content-Range": `bytes */${stat.size}` }); res.end(); return;
    }
    res.writeHead(206, { ...headers, "Content-Range": `bytes ${start}-${end}/${stat.size}`, "Content-Length": end - start + 1 });
    if (req.method === "HEAD") { res.end(); return; }
    fs.createReadStream(abs, { start, end }).pipe(res);
    log.enc = "range";
    return;
  }

  if (GZIP.has(ext) && acceptsGzip(req.headers["accept-encoding"])) {
    const buf = gz(abs, stat);
    res.writeHead(200, { ...headers, "Content-Encoding": "gzip", "Content-Length": buf.length });
    log.enc = "gzip";
    res.end(req.method === "HEAD" ? undefined : buf);
    return;
  }
  res.writeHead(200, { ...headers, "Content-Length": stat.size });
  if (req.method === "HEAD") { res.end(); return; }
  fs.createReadStream(abs).pipe(res);
});
server.keepAliveTimeout = 65_000;
server.headersTimeout = 70_000;
server.requestTimeout = 0;
server.listen(PORT, "127.0.0.1", () => console.log(JSON.stringify({ listening: `127.0.0.1:${PORT}`, root: ROOT })));
