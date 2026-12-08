// What the release server compresses (tools/serve/serve.mjs) and how, shared with the perf gate (tools/perf/check.mjs)
// so the gate counts the bytes a phone receives (the review, 2 Dec: "the gate measures what a phone gets").
import zlib from "node:zlib";

/** Extensions served gzip when the client accepts it. KTX2 and images go as they are (already compressed). */
export const GZIP = new Set([".html", ".js", ".mjs", ".css", ".json", ".glb", ".gltf", ".bin", ".svg", ".txt", ".hdr"]);
/** The client takes gzip (its Accept-Encoding says so). */
export const acceptsGzip = (header) => /\bgzip\b/.test(header || "");
/** The served body: gzip level 9, as serve.mjs precomputes it. */
export const gzipBody = (buf) => zlib.gzipSync(buf, { level: 9 });
