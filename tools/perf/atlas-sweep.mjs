// The detached runner queues the CPU packer and quiet WebKit under their own classes.
// Only the native lightmap varies between the four
// packets for a route. The first frozen canonical capture supplies its masks and reference.
import { spawnSync } from "node:child_process";
import { mkdirSync,readFileSync,writeFileSync } from "node:fs";
import { join,resolve } from "node:path";
import { atlasVariants,digest,nativeAtlasHash } from "../../app/tools/opening-atlas.mjs";
import { openingHTML } from "../../app/tools/opening-html.mjs";
import { sectionName,trackTitle } from "../../app/src/ui/labels.ts";
import { chooseAtlas } from "./atlas-selection.mjs";

const [outArg,light,engine,mat,materials,only]=process.argv.slice(2);
const out=resolve(outArg),base=join(out,"base"),start=Date.now();
const read=p=>JSON.parse(readFileSync(p));
const write=(p,obj)=>writeFileSync(p,JSON.stringify(obj,null,2)+"\n");
function run(kind,minutes,label,file,args,score=false){
  const result=spawnSync("python3",["../../../pipelines/lyric-video/tools/gpu.py","run","--mac","--class",kind,
    "--est",String(minutes),"--who","the load work","--label","windmill atlas "+label,"--",process.execPath,file,...args],{stdio:"inherit"});
  if(result.error || !(result.status===0 || (score && result.status===1)))throw result.error??Error(file+" exit "+(result.status??result.signal));
}
run("cpu-heavy",1,"assemble checked bake and surface inputs","tools/perf/opening-release.mjs",["prepare-atlas",out,light,engine,mat,materials]);
const inputs=read(join(out,"control-inputs.json"));
const all=read(join(base,"models/mill-grey.tracks.json")).tracks;
const routes=all.filter(t=>!["outside","stage"].includes(t.section) && (!only || t.id===only));
if(routes.length!==(only?1:8))throw Error("Expected all eight fitted interiors or one named smoke route");
const ids=routes.map(t=>t.id).join(",");
const recipes=join(out,"recipes");
run("stills",only?0.3:0.6,"capture interior material bindings","app/tools/opening-recipes.mjs",[base,recipes,ids]);
const scene=digest(JSON.stringify([inputs,...routes.map(t=>digest(readFileSync(join(recipes,inputs.model,t.id+".json"))))]));
const variants={};
for(const [i,variant] of atlasVariants.entries()){
  const folder=join(out,variant),packets=join(folder,"packets"),work=join(folder,"work");
  const catalogFile=join(packets,"index.json"),proof=join(folder,"proof");
  mkdirSync(folder);
  run("cpu-heavy",only?1:(i?3:5),"build "+variant,"app/tools/build-openings.mjs",[base,recipes,packets,work,"--screen="+ids,"--variant="+variant,
    ...(i?["--reuse-work="+join(out,atlasVariants[0],"work")]:[])]);
  const catalog=read(catalogFile),links={};
  for(const t of routes){
    links[t.id]={url:catalog.tracks[t.id].url,labels:Object.fromEntries(["en","nl"].map(lang=>
      [lang,{title:trackTitle(t,lang),section:sectionName(t.section,lang)}]))};
  }
  writeFileSync(join(packets,"screen.html"),openingHTML(readFileSync(join(base,"index.html"),"utf8"),inputs.model,links));
  write(join(packets,"screen-inputs.json"),{scene});
  run("stills",only?0.5:(i?1:2),"compare "+variant,"app/tools/opening-proof/check.mjs",[base,base,proof,ids,"--appearance","--screen-catalog="+catalogFile,
    ...(i?["--reuse-reference="+join(out,atlasVariants[0],"proof")]:[])],true);
  const report=read(join(proof,"report.json"));
  if(report.errors.length || report.scene!==scene || report.rows.length!==routes.length)throw Error("Incomplete browser comparison for "+variant);
  variants[variant]={};
  for(const {id} of routes){
    const entry=catalog.tracks[id], row=report.rows.find(r=>r.id===id);
    if(!row?.appearance || row.poseError>1e-4 || (i===0 && row.native.endVsCanonical.p99>3))throw Error("Frozen reference or measurement invalid for "+id);
    const maps=read(join(work,"native",id,"native.json")).files;
    const atlas=maps.find(m=>m.url.startsWith("bake/"));
    const [size,codec]=variant.split("-");
    if(atlas.sourceSha256!==inputs.atlas || atlas.width!==Number(size) || atlas.format!==(codec==="etc1s"?37492:37808))throw Error("Unexpected first atlas level or format for "+id);
    variants[variant][id]={variant,inputs:entry.inputs,packetBr:entry.bytes,atlasNative:atlas.bytes,
      nativeAtlasSha:nativeAtlasHash(readFileSync(join(work,"native",id,"native.bin")),atlas),
      first:join(proof,id,"first-native.png"),final:join(out,atlasVariants[0],"proof",id,"final-native.png"),...row.appearance};
  }
  write(join(out,"candidates.json"),variants);
}
const choices={};
for(const {id} of routes)choices[id]=chooseAtlas(atlasVariants.map(v=>variants[v][id]));
const passed=Object.values(choices).every(r=>r.passed);
write(join(out,"atlas-plan.json"),{model:inputs.model,atlas:inputs.atlas,scene,lighting:light,material:mat,passed,tracks:choices});
const lines=["# Interior first-view atlas comparison","",
  "Cold packet sizes use the signed Brotli-11 body. Estimated reveal adds a representative measured interior bootstrap (242,893 B on all twelve JS-only links in startup-levers-r2), divides by 375,000 B/s and adds 0.85 s. The final timing gate measures the actual reveal.","",
  "| Track | First tier | Packet br (B) | Estimated reveal (s) | Worst block ΔL* / ΔE00 | Worst region ΔL* / ΔE00 | Same look |",
  "|---|---|---:|---:|---|---|---|"];
const pair=x=>x.meanAbsL.value.toFixed(2)+" ("+x.meanAbsL.name+") / "+x.de2000p95.value.toFixed(2)+" ("+x.de2000p95.name+")";
for(const {id} of routes)for(const v of atlasVariants){
  const c=variants[v][id],estimated=(c.packetBr+242893)/375000+.85;
  const first=v+"/proof/"+id+"/first.png",final=atlasVariants[0]+"/proof/"+id+"/final.png";
  lines.push(`| ${id} | [${v}](${first}) · [final](${final}) | ${c.packetBr} | ${estimated.toFixed(3)} | ${pair(c.worstBlock)} | ${pair(c.worstRegion)} | ${c.passed?"pass":"fail"} |`);
}
lines.push("","## Per-route result","");
for(const [id,c] of Object.entries(choices)){
  const predicted=(c.packetBr+242893)/375000+.85,miss=Math.max(0,predicted-5);
  lines.push(`- ${id} — ${c.passed?"smallest passing packet":"all four miss; closest measured look"} ${c.variant}. Worst block ${pair(c.worstBlock)}. Worst region ${pair(c.worstRegion)}. Estimated time above 5 s: ${miss.toFixed(3)} s. ${miss?"The timed run must recover about "+Math.ceil(miss*375000).toLocaleString("en-US")+" more wire bytes at this throughput.":""} ${c.passed?"":"Test the next full-resolution source mip on the failing surface alone to separate atlas error from material or geometry error."}`);
}
lines.push("",`Elapsed time including Forge waits: ${((Date.now()-start)/60000).toFixed(1)} min.`);
writeFileSync(join(out,"atlas-report.md"),lines.join("\n")+"\n");
process.exitCode=passed?0:1;
