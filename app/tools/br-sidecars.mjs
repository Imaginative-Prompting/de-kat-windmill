#!/usr/bin/env node
// node tools/br-sidecars.mjs <dist>: a Brotli copy (quality 11) beside every GLB under models/, which the site's worker
// serves to browsers that take it (site/worker.js), as build-openings.mjs makes the opening packets'. The GLBs
// themselves are not touched (the bake is stamped with the model's hash). Run it last: a sidecar older than its GLB would
// be served in its place (site/check.mjs compares them on the wire).
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { brotliCompressSync, constants } from "node:zlib";

const dist = resolve(process.argv[2] ?? "dist"), models = join(dist, "models");
const files = readdirSync(models, { recursive: true }).filter((f) => f.endsWith(".glb")).sort();
if (!files.length) throw new Error(`no GLB under ${models}`);
for (const file of files) {
  const raw = readFileSync(join(models, file));
  const br = brotliCompressSync(raw, { params: { [constants.BROTLI_PARAM_QUALITY]: 11, [constants.BROTLI_PARAM_SIZE_HINT]: raw.length } });
  writeFileSync(join(models, file + ".br"), br);
  console.log(`models/${file}.br  ${(br.length / 1e6).toFixed(2)} MB of ${(raw.length / 1e6).toFixed(2)}`);
}
