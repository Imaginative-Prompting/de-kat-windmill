// An opening pack and the canonical model must come from the same build. The pack may
// change when a texture, bake, or camera changes without changing the model GLB.
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";
import { brotliDecompressSync } from "node:zlib";

const sha = (file) => createHash("sha256").update(readFileSync(file)).digest("hex");

function member(root, name) {
  const file = resolve(root, name);
  if (!relative(root, file) || !file.startsWith(resolve(root) + sep)) throw new Error(`Invalid opening member ${name}`);
  return file;
}

export function checkOpeningPack(dist, packDir, expectedTrack, modelSha) {
  const pack = JSON.parse(readFileSync(join(packDir, "manifest.json"), "utf8"));
  if (pack.sha256 !== modelSha || pack.track !== expectedTrack) throw new Error(`Stale opening model or track for ${expectedTrack}`);
  if (!pack.inputs?.length || !pack.files?.length || !pack.maps?.length) throw new Error(`Incomplete opening pack for ${expectedTrack}`);
  for (const input of [...pack.inputs, ...pack.maps.map((m) => ({ path: m.url, sha256: m.sourceSha256 }))]) {
    if (sha(member(dist, input.path)) !== input.sha256) throw new Error(`Stale opening input ${input.path} for ${expectedTrack}`);
  }
  for (const file of pack.files) {
    if (sha(member(packDir, file.path)) !== file.sha256) throw new Error(`Corrupt opening member ${file.path} for ${expectedTrack}`);
    if (file.encoding === "br") {
      const scene = pack.files[0];
      const decoded = brotliDecompressSync(readFileSync(member(packDir,file.path)));
      if (file.path !== scene.path + ".br" || createHash("sha256").update(decoded).digest("hex") !== scene.sha256)
        throw new Error("Brotli opening differs from identity for "+expectedTrack);
    }
  }
  return pack;
}


// The catalog embedded in the served HTML must point to the checked files.
export function checkOpeningRoutes(dist, tracks, modelSha) {
  const html=readFileSync(join(dist,"index.html"),"utf8");
  const tagged=html.match(/<script type="application\/json" id="opening-routes">([\s\S]*?)<\/script>/);
  const packs=existsSync(join(dist,"openings"));
  if(!packs && !tagged && !html.includes("data-mill-openings"))return;
  if(!packs || !tagged)throw new Error("Missing public opening catalog or packets");
  const catalog=JSON.parse(tagged[1]);
  if(catalog.model!==modelSha || Object.keys(catalog.tracks).length!==tracks.length)throw new Error("Stale public opening catalog");
  for(const {id} of tracks){
    const dir=join(dist,"openings",modelSha,id), pack=checkOpeningPack(dist,dir,id,modelSha);
    const url=catalog.tracks[id]?.url;
    if (existsSync(member(dir,pack.files[0].path+".br")) !== pack.files.some(f=>f.encoding==="br"))
      throw new Error("Unverified Brotli opening for "+id);
    const extra=pack.files.slice(1).filter(f=>f.encoding!=="br");
    if(extra.length>1 || extra.some(f=>f.path!=="light-"+f.sha256.slice(0,20)+".bin") ||
       url!==`openings/${modelSha}/${id}/${pack.files[0].path}`)throw new Error("Stale public opening URL for "+id);
  }
}
