// Run after the dist has been built. A separate
// quiet WebKit run captures the material bindings once for all the opening eyes.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { brotliCompressSync, constants } from "node:zlib";
import { checkOpeningPack } from "../../tools/perf/opening-integrity.mjs";
import { atlasChoice, atlasVariants, coverageKey, nativeAtlasHash } from "./opening-atlas.mjs";
const opt=name=>process.argv.find(a=>a.startsWith("--"+name+"="))?.split("=").slice(1).join("=");
const screen=opt("screen"), trial=opt("variant"), shared=opt("reuse-work");
if((trial || shared) && !screen)throw Error("Trial overrides are only available in the offline atlas comparison");
if(trial && !atlasVariants.includes(trial))throw Error("Unknown atlas candidate");
const [source,recipeRoot,output,scratch,mode]=process.argv.slice(2);
if(!scratch)throw new Error("Expected DIST RECIPES OUTPUT WORK");
const dist=resolve(source), work=resolve(scratch), out=resolve(output);
const json=p=>JSON.parse(readFileSync(p));
const hash=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
const run=(name,...args)=>execFileSync(process.execPath,[fileURLToPath(new URL("./"+name,import.meta.url)),...args],{maxBuffer:8*1024*1024});
const sha=hash(join(dist,"models/mill-grey.glb")), tracks=json(join(dist,"models/mill-grey.tracks.json"));
if(tracks.sha256!==sha)throw new Error("Fitted tracks do not match the model");
const lighting=json(join(dist,"env/lighting.json"));
const sky=lighting.presets.find(p=>p.id===lighting.default_preset).threejs.hdri_url.replace(/^\//,"");
mkdirSync(work,{recursive:true});
const compactHdr=join(work,"sky.hdr");
run("opening-hdr.mjs",join(dist,sky),compactHdr);
const requested=screen ?? opt("update");
const planPath=opt("atlas-plan") ?? process.env.WINDMILL_OPENING_ATLAS_PLAN;
const plan=planPath && json(planPath);
const selected=requested ? new Set(requested.split(",")) : null;
const previous=selected && !screen && json(join(out,"index.json"));
if(selected && ((previous && previous.model!==sha) || [...selected].some(id=>!tracks.tracks.some(t=>t.id===id))))
  throw Error("Targeted rebuild requires an existing catalog for the same model and fitted tracks");
const builds=previous ? {...previous.tracks} : {};
for(const {id,section} of tracks.tracks) {
  if(selected && !selected.has(id)){
    if(screen)continue;
    checkOpeningPack(dist,join(out,sha,id),id,sha);
    if(!builds[id])throw Error("Missing existing packet for "+id);
    continue;
  }
  const recipePath=join(resolve(recipeRoot),sha,id+".json"), recipe=json(recipePath);
  if(recipe.modelSha256!==sha || recipe.track!==id)throw new Error("Stale material recipe for "+id);
  const geomRoot=join(shared??work,"geometry"), geom=join(geomRoot,sha,id,"manifest.json"), native=join(work,"native",id);
  if(mode==="--prepared"){
    if(plan || trial)throw Error("Atlas selection requires freshly built mip levels");
    // Geometry and mip selection depend on the fitted eyes, model and source
    // maps. They can finish while the canonical lighting runtime is being built.
    const checked=checkOpeningPack(dist,join(geomRoot,sha,id),id,sha);
    const maps=json(join(native,"native.json"));
    const sources=new Map(checked.maps.map(m=>[m.url,m.sourceSha256]));
    if(checked.area!==recipe.recipe.area || maps.area!==checked.area || maps.files.length!==sources.size ||
      maps.files.some(m=>sources.get(m.url)!==m.sourceSha256))throw Error("Stale prepared opening for "+id);
  }else{
    if(!shared)run("opening-pack.mjs",dist,id,recipe.recipe.area,geomRoot,"--triangles","--quantize","--recipe",recipePath);
    const g=checkOpeningPack(dist,join(geomRoot,sha,id),id,sha);
    const light=g.maps.find(m=>m.url.startsWith("bake/"));
    if(!light || recipe.recipe.area!==g.area)throw Error("Wrong opening atlas for "+id);
    const choice=trial ?? atlasChoice(plan,id,sha,light.sourceSha256,!["outside","stage"].includes(section),coverageKey(g),process.argv.includes("--measure-misses"));
    const [size,codec]=choice.split("-");
    run("opening-mips.mjs",dist,geom,native,size,codec,join(shared??work,"atlas-cache"),...(shared?[join(shared,"native",id)]:[]));
  }
  const packetDir=join(work,"packets");
  run("opening-packet.mjs",dist,geom,recipePath,native,packetDir,compactHdr);
  const src=join(packetDir,sha,id), stats=json(join(src,"packet.json"));
  const g=json(geom), dst=join(out,sha,id), file="scene-"+stats.sha256.slice(0,20)+".bin";
  mkdirSync(dst,{recursive:true});
  copyFileSync(join(src,"scene.bin"),join(dst,file));
  const maps=json(join(native,"native.json")),files=[{path:file,sha256:stats.sha256}];
  const encoded = brotliCompressSync(readFileSync(join(dst,file)), {params:{[constants.BROTLI_PARAM_QUALITY]:11}});
  writeFileSync(join(dst,file+".br"),encoded);
  files.push({path:file+".br",sha256:createHash("sha256").update(encoded).digest("hex"),encoding:"br"});
  if(plan?.tracks?.[id]){
    const atlas=maps.files.find(f=>f.url.startsWith("bake/"));
    if(!atlas || nativeAtlasHash(readFileSync(join(native,"native.bin")),atlas)!==plan.tracks[id].nativeAtlasSha)
      throw Error("Rebuilt atlas differs from the measured level for "+id);
  }
  if(maps.refinement){
    const {path,sha256}=maps.refinement;
    copyFileSync(join(native,path),join(dst,path));
    files.push({path,sha256});
  }
  const manifest={sha256:sha,track:id,area:recipe.recipe.area,inputs:[...g.inputs,{path:sky,sha256:hash(join(dist,sky))}],
    maps:maps.files.map(({url,sourceSha256,sourceWidth,sourceHeight,width,height,format})=>({
      url,sourceSha256,sourceWidth,sourceHeight,width,height,format,firstMip:Math.round(Math.log2(Math.max(sourceWidth,sourceHeight)/Math.max(width,height))),
      sampling:recipe.recipe.sampling?.[url]})),files};
  writeFileSync(join(dst,"manifest.json"),JSON.stringify(manifest)+"\n");
  checkOpeningPack(dist,dst,id,sha);
  builds[id]={inputs:coverageKey(g),url:`openings/${sha}/${id}/${file}`,bytes:encoded.length,gzipBytes:stats.wire};
  console.log(id,stats.wire,JSON.stringify(stats.files));
}
writeFileSync(join(out,"index.json"),JSON.stringify({model:sha,tracks:builds})+"\n");
