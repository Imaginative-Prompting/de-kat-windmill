// Attribute minified bytes by original source line. Compare the shipped entry graph
// with the same opening renderer as the only entry, retaining its openPacket export.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { join, resolve, basename } from "node:path";
import { pathToFileURL } from "node:url";
import { brotliCompressSync, constants, gzipSync } from "node:zlib";
const [root, dist, out] = process.argv.slice(2).map(p => resolve(p));
const require = createRequire(join(root, "package.json"));
const { build } = await import(pathToFileURL(require.resolve("vite")));
const { SourceMapConsumer } = require("source-map-js");
const br = raw => brotliCompressSync(raw, {params:{[constants.BROTLI_PARAM_QUALITY]:5}}).length;
function measure(code) {
  return {raw:Buffer.byteLength(code),gzip:gzipSync(code,{level:9}).length,br5:br(code)};
}
function mapped(chunk) {
  const lines = chunk.code.split("\n"), offsets = [0];
  for (const line of lines) offsets.push(offsets.at(-1) + line.length + 1);
  const consumer = new SourceMapConsumer(chunk.map);
  const parts = [];
  consumer.eachMapping(m => {
    const src = (m.source || "(unmapped)").replace(/^.*?node_modules\//,"node_modules/").replace(/^.*?\/src\//,"src/");
    parts.push({pos:offsets[m.generatedLine-1]+m.generatedColumn,src,line:m.originalLine});
  });
  return parts.map((p,i) => ({...p, bytes:Buffer.byteLength(chunk.code.slice(p.pos,parts[i+1]?.pos ?? chunk.code.length))}));
}
const opts = { write:false,sourcemap:"hidden",target:"es2022",outDir:join(out,"map-build") };
const full = await build({root,configFile:join(root,"vite.config.ts"),build:opts,logLevel:"error"});
const single = await build({root,configFile:false,logLevel:"error",build:{...opts,copyPublicDir:false,
  rolldownOptions:{input:join(root,"src/opening/scene.mjs"),preserveEntrySignatures:"strict"}}});
const chunks = (Array.isArray(full)?full[0]:full).output.filter(c=>c.type==="chunk");
const isolated = (Array.isArray(single)?single[0]:single).output.filter(c=>c.type==="chunk");
if (!isolated.some(c=>c.exports.includes("openPacket"))) throw Error("Isolated build lost the opening renderer");
const needed = new Set(isolated.flatMap(c=>mapped(c).map(p=>p.src+":"+p.line)));
const tour=chunks.find(c=>c.name==="tour-camera");
if (!tour) throw Error("Shipped camera chunk missing");
const originalName=readdirSync(join(dist,"assets")).find(f=>/^tour-camera-.*\.js$/.test(f));
const original=readFileSync(join(dist,"assets",originalName),"utf8");
const normalize=s=>s.replace(/-[\w-]{8}\.(js|css)\b/g,"-HASH.$1").trim();
const bySource={};
for(const p of mapped(tour)){
  const row=bySource[p.src]??={raw:0,alsoInOpening:0};
  row.raw+=p.bytes;
  if(needed.has(p.src+":"+p.line))row.alsoInOpening+=p.bytes;
}
const result={originalName,shipped:measure(original),mapBuild:measure(tour.code),
  sameCodeIgnoringImportHashes:normalize(original)===normalize(tour.code),
  tourImports:tour.imports.map(basenameSafe),sources:Object.entries(bySource).sort((a,b)=>b[1].raw-a[1].raw),
  isolatedChunks:isolated.map(c=>({file:c.fileName,...measure(c.code),exports:c.exports})),
  isolatedEntry:"src/opening/scene.mjs",note:"Mapped original lines retained by a build of openPacket alone. Unmapped wrapper bytes are outside source totals. Compressed source contributions are not additive."};
function basenameSafe(p){return basename(p);}
writeFileSync(join(out,"tour-camera.json"),JSON.stringify(result,null,2)+"\n");
