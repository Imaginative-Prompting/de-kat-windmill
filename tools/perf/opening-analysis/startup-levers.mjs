// node tools/perf/opening-analysis/startup-levers.mjs NEW_OUTPUT
// Two independent factors on the same twelve model-keyed packets and Cloudflare profile.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { brotliCompressSync, constants, gzipSync } from "node:zlib";
import { selectOpeningProbes } from "../../../app/tools/opening-probes.mjs";
import { checkOpeningPack } from "../opening-integrity.mjs";

const lane=resolve("."), node=process.execPath, self=fileURLToPath(import.meta.url);
const [arg,dest,ticket]=process.argv.slice(2);
const read=p=>JSON.parse(readFileSync(p));
const save=(p,x)=>writeFileSync(p,JSON.stringify(x,null,2)+"\n");
const hash=b=>createHash("sha256").update(b).digest("hex");
const clone=(from,to)=>execFileSync("/bin/cp",["-cR",from,to]);
const variants=["all","js","probes","both"], previous="f4d7e88";
const root=resolve("review/load-r12"), frozen=join(root,"surface-corrections"), base=join(root,"roof-v6-comparison");
const br=b=>brotliCompressSync(b,{params:{[constants.BROTLI_PARAM_QUALITY]:11}});
const run=(cmd,args,opts={})=>execFileSync(cmd,args,{stdio:"inherit",...opts});
const short=p=>p.replaceAll("\\","/").replace(/^.*?node_modules\//,"node_modules/").replace(/^(?!node_modules).*?\bsrc\//,"src/");

if(!arg?.startsWith("--")){
  if(!arg || existsSync(arg))throw Error("Pass a fresh output directory");
  const out=resolve(arg), job=mkdtempSync(join(tmpdir(),"windmill-startup-")),label="com.imaginativeprompting.windmill-startup-"+basename(job);
  const script=join(job,"run.sh");
  mkdirSync(out,{recursive:true});
  writeFileSync(script,[
    '#!/bin/bash','set -u','label=$1 job=$2 lane=$3 script=$4 out=$5 node=$6',
    'export PATH="/opt/homebrew/opt/node@24/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"',
    'q=../../../pipelines/lyric-video/tools/gpu.py',
    'forge(){ local kind=$1 estimate=$2 desc=$3; shift 3; python3 "$q" run --mac --class "$kind" --est "$estimate" --who the load work --label "windmill $desc" -- "$@"; }',
    'measure(){ local name=$1; python3 "$q" run --mac --class cpu --timing --est 1.2 --who the load work --label "windmill twelve phone links $name" -- "$node" tools/perf/check.mjs "$out/$name" --profile phone-cdn --public-openings-only --opening-breakdown --browsers webkit --out "$out/timing-$name"; local status=$?; [[ $status -le 1 && -s "$out/timing-$name/public-openings.json" ]]; }',
    'work(){ cd "$lane" || return 2; forge cpu-heavy 3 "build isolated startup factors" "$node" "$script" --prepare "$out" "$job" || return 2;',
    '  for name in all js probes both; do measure "$name" || return 3; done',
    '  forge cpu 0.1 "report route bytes and time" "$node" "$script" --report "$out" || return 4',
    '  forge stills 1 "compare frozen opening pixels through six directions" "$node" "$script" --pixels "$out" || return 5; }',
    'if [[ ! -e "$job/DONE" ]]; then work; status=$?; echo "$status" > "$job/DONE.tmp" && mv "$job/DONE.tmp" "$job/DONE"; fi',
    '/bin/launchctl remove "$label"',''].join("\n"));
  execFileSync("/bin/launchctl",["submit","-l",label,"-o",join(job,"run.log"),"-e",join(job,"run.log"),"--","/bin/bash",script,label,job,lane,self,out,node]);
  console.log(join(job,"DONE"));
}else if(arg==="--prepare")await prepare(dest,ticket);
else if(arg==="--report")report(dest);
else if(arg==="--pixels")await pixels(dest);
else throw Error("Unknown step "+arg);

async function build(app,dist) {
  const require=createRequire(join(app,"package.json"));
  const {build}=await import(pathToFileURL(require.resolve("vite")));
  const {SourceMapConsumer}=require("source-map-js");
  const modules={};
  const built=await build({root:app,configFile:join(app,"vite.config.ts"),logLevel:"warn",build:{outDir:dist,sourcemap:"hidden"}});
  const chunks=(Array.isArray(built)?built[0]:built).output;
  for(const c of chunks){
    if(c.type!=="chunk")continue;
    if(!c.map){ // a plugin-emitted chunk can come back without a map: count it whole, and say so
      console.warn("[startup-levers] no source map for "+c.fileName+" ("+Buffer.byteLength(c.code)+" B), counted as one unmapped block");
      modules["/"+c.fileName]={entry:c.facadeModuleId && short(c.facadeModuleId),bySource:{"(no source map)":Buffer.byteLength(c.code)}};
      continue;
    }
    const bySource={}, lines=c.code.split("\n"), starts=[0], segments=[];
    for(const line of lines)starts.push(starts.at(-1)+line.length+1);
    new SourceMapConsumer(c.map).eachMapping(m=>segments.push({
      pos:starts[m.generatedLine-1]+m.generatedColumn,source:m.source?short(m.source):"(unmapped)"}));
    for(const [i,s] of segments.entries()){
      const bytes=Buffer.byteLength(c.code.slice(s.pos,segments[i+1]?.pos??c.code.length));
      bySource[s.source]=(bySource[s.source]??0)+bytes;
    }
    modules["/"+c.fileName]={entry:c.facadeModuleId && short(c.facadeModuleId),bySource};
  }
  return modules;
}

async function prepare(out,scratch){
  const catalog=read(join(frozen,"packets/index.json")),model=catalog.model;
  const dist0=join(frozen,"candidate"),oldSrc=join(scratch,"source");
  mkdirSync(oldSrc);
  const archive=join(scratch,"sources.tar");
  run("git",["archive","--format=tar","--output",archive,previous,"app/src","app/tools","app/index.html","app/lab.html","app/package.json","app/vite.config.ts","spec","blender/dimensions.json","blender/bake/areas.json"]);
  run("/usr/bin/tar",["-xf",archive,"-C",oldSrc]);clone(resolve("app/node_modules"),join(oldSrc,"app/node_modules"));
  process.env.WINDMILL_SHIP_ROOT=join(base,"ship");
  run("npm",["run","typecheck"],{cwd:resolve("app")});
  run("npm",["test"],{cwd:resolve("app")});
  const before=await build(join(oldSrc,"app"),join(out,"all"));
  const after=await build(resolve("app"),join(out,"js"));
  save(join(out,"modules.json"),{before,after});
  clone(join(out,"all"),join(out,"probes"));clone(join(out,"js"),join(out,"both"));
  const packetStats={};
  for(const factor of ["full","selected"]){
    const output=join(out,"packets-"+factor);
    clone(join(frozen,"packets"),output);
    const entries={};
    for(const [id,old] of Object.entries(catalog.tracks)){
      const folder=join(output,model,id), manifest=checkOpeningPack(dist0,folder,id,model);
      const raw=readFileSync(join(dist0,old.url)), start=4+raw.readUInt32LE(), meta=JSON.parse(raw.subarray(4,start));
      if(meta.track.id!==id || meta.modelSha256!==model || !meta.packedProbes || meta.probes.length)throw Error("Unexpected packet for "+id);
      const [offset,n]=meta.ranges.probeAtlas;
      const before=raw.subarray(start+offset,start+offset+n);
      let data=raw;
      if(factor==="selected"){
        const path=join(out,id+"-coverage.json");
        const corrected=join(frozen,"recipes",model,id+".json");
        const recipe=existsSync(corrected)?corrected:join(base,"recipes",model,id+".json");
        run(node,["app/tools/opening-pack.mjs",dist0,id,meta.area,path,"--recipe",recipe,"--probe-witness"]);
        const selection=read(path);
        if(selection.model!==model || selection.track!==id)throw Error("Wrong probe witness");
        const selected=selectOpeningProbes(meta.packedProbes,before,meta.shared,selection.probeGrids);
        meta.packedProbes=selected.packedProbes;meta.shared=selected.shared;
        for(const [key,range] of Object.entries(meta.ranges)){
          if(key==="probeAtlas")range[1]=selected.bytes.length;
          else if(range[0]>=offset+n)range[0]+=selected.bytes.length-n;
        }
        const header=Buffer.from(JSON.stringify(meta)),len=Buffer.alloc(4);len.writeUInt32LE(header.length);
        data=Buffer.concat([len,header,raw.subarray(start,start+offset),selected.bytes,raw.subarray(start+offset+n)]);
        packetStats[id].kept=selected.packedProbes.grids.map(g=>g.name);
        packetStats[id].selectedProbeRaw=selected.bytes.length;
        packetStats[id].selectedProbeBr=br(selected.bytes).length;
      }else packetStats[id]={available:meta.packedProbes.grids.map(g=>g.name),fullProbeRaw:n,fullProbeBr:br(before).length};
      const sha=hash(data),file="scene-"+sha.slice(0,20)+".bin",encoded=br(data);
      writeFileSync(join(folder,file),data);writeFileSync(join(folder,file+".br"),encoded);
      manifest.files=[{path:file,sha256:sha},{path:file+".br",encoding:"br",sha256:hash(encoded)},
        ...manifest.files.slice(1).filter(f=>!f.encoding)];
      save(join(folder,"manifest.json"),manifest);
      entries[id]={...old,url:`openings/${model}/${id}/${file}`,bytes:encoded.length,gzipBytes:gzipSync(data).length};
      packetStats[id][factor+"PacketBr"]=encoded.length;
    }
    save(join(output,"index.json"),{model,tracks:entries});
    for(const name of factor==="full"?["all","js"]:["probes","both"])
      run(node,["app/tools/install-openings.mjs",join(out,name),output]);
  }
  save(join(out,"packets.json"),packetStats);
  save(join(out,"revisions.json"),{before:previous,after:execFileSync("git",["rev-parse","HEAD"],{encoding:"utf8"}).trim(),model});
}

function report(out){
  const packets=read(join(out,"packets.json")),maps=read(join(out,"modules.json"));
  const rows=Object.fromEntries(variants.map(v=>[v,read(join(out,"timing-"+v,"public-openings.json")).rows]));
  const lines=["# Startup costs on the frozen phone build","",
    "Each cell gives seconds to the complete, touch-responsive view and total encoded bytes. Each route opens in a fresh WebKit context at 3 Mbit/s and 60 ms RTT. All four variants use Brotli-11 packets. One timed observation per cell includes frame scheduling jitter.","",
    "| Track | All probes, old JS | All probes, deferred JS | Selected probes, old JS | Both changes | JS saving (B / ms) | Probe saving (packet B / ms) | Grids kept |",
    "|---|---:|---:|---:|---:|---:|---:|---|"];
  for(const [id,p] of Object.entries(packets)){
    const [a,b,c,d]=variants.map(v=>rows[v].find(r=>r.id===id));
    for(const r of [a,b,c,d])if(!r?.inventory || !r.ready || !r.looked || r.failures.length)throw Error("Incomplete public opening "+id);
    const fmt=r=>(r.ms/1000).toFixed(3)+" / "+r.bytes;
    lines.push(`| ${id} | ${[a,b,c,d].map(fmt).join(" | ")} | ${a.jsBytes-b.jsBytes} / ${Math.round(a.ms-b.ms)} | ${p.fullPacketBr-p.selectedPacketBr} / ${Math.round(a.ms-c.ms)} | ${p.kept.map(n=>n.replace("probes:whole-mill","main")).join(", ")} |`);
  }
  const moduleBytes={}, chunkRows=[];
  for(const [v,m] of [["all",maps.before],["js",maps.after]]){
    const diag=read(join(out,"timing-"+v,"water-breakdown.json")), cold=diag.atPacket.paths.filter(p=>p.path.endsWith(".js"));
    const totals={};
    for(const {path,bytes} of cold){
      const chunk=m[path];if(!chunk)throw Error("Unmapped critical chunk "+path);
      chunkRows.push(`| ${v} | ${basename(path)} | ${bytes} |`);
      for(const [src,size] of Object.entries(chunk.bySource))totals[src]=(totals[src]??0)+size;
    }
    moduleBytes[v]=totals;
  }
  save(join(out,"first-draw-module-bytes.json"),moduleBytes);
  lines.push("","## JavaScript needed to draw water","","The ledger counts Brotli bytes per complete chunk before packet decoding starts. The route table also counts canonical JS downloaded during the loading overlay fade.","","| Build | Chunk | Encoded bytes |","|---|---|---:|",...chunkRows,
    "","The source-map columns count minified bytes inside those chunks. Compression applies to the whole chunk. The last four rows account for features that may already be deferred in the control.","",
    "| Module or feature | Before (raw B) | After (raw B) |","|---|---:|---:|");
  for(const [name,re] of [["Material shader and streaming controller",/\/render\/library(-shader)?\.ts$/],["Material selection",/\/render\/library-map\.ts$/],
    ["Stand-in model and layout",/\/model\/(standin|layout)\.ts$/],["GLB fetch and retry",/\/model\/fetch\.ts$/],
    ["Legacy probes",/LightProbeGridWebGL|legacy-probes/],["Room lightmap and mip refinement",/\/opening\/(lightmap|refine)\.mjs$/],
    ["Drive and rotor rig",/\/drive\/drive\.ts$|\/model\/rig\.ts$/],["Tour camera and its axes",/\/tour\/(tour-camera|soft)\.ts$/],
    ["Simulation lab",/\/lab\//],["Weather and physics worker",/\/simview\/|\/sim\/(?!sails)/],["Captions and tour panel",/\/ui\/labels\.ts$/],["Full free-camera input",/\/tour\/(free-camera|input)\.ts$/]]){
    const bytes=Object.values(moduleBytes).map(s=>Object.entries(s).reduce((n,[k,v])=>n+(re.test(k)?v:0),0));
    lines.push(`| ${name} | ${bytes.join(" | ")} |`);
  }
  lines.push("","The route’s native geometry, surface textures, lightmap and camera track are identical in all four variants. Probe slab sizes and the marginal saving in the complete compressed packet are in packets.json. Full-resolution canonical lighting still streams after reveal. The 512² and 1024² atlas comparison uses the later visibility-weighted bake.");
  writeFileSync(join(out,"report.md"),lines.join("\n")+"\n");
}

// Capture the native drawing buffer synchronously after setting a frozen opening pose.
// The live renderer never reaches the handoff during this before/after comparison.
async function pixels(out){
  const {quietBrowser}=await import("../../channel.mjs");
  const {openingServer}=await import("../../../app/tools/opening-server.mjs");
  const browser=await (await quietBrowser()).webkit.launch();
  const servers=await Promise.all(["all","both"].map(v=>openingServer(join(out,v))));
  const counts=read(join(out,"packets.json")), pixelDir=join(out,"pixels");mkdirSync(pixelDir);
  const stats=[];
  try{
    const modules=read(join(out,"modules.json"));
    for(const id of Object.keys(counts)){
      const contexts=[],pages=[];
      try{
        for(const [i,s] of servers.entries()){
          const ctx=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
          contexts.push(ctx);
          const page=await ctx.newPage();pages.push(page);page.setDefaultTimeout(25000);
          // Hold the canonical dynamic entry itself so it cannot mutate shared shader state.
          const files=modules[i?"after":"before"];
          const canonical=Object.entries(files).find(([,c])=>c.entry==="src/main.ts");
          if(!canonical)throw Error("Cannot identify canonical entry");
          await page.route("**"+canonical[0],route=>route.fulfill({contentType:"text/javascript",body:"export {};"}));
          await page.goto("http://127.0.0.1:"+s.address().port+"/?track="+id+"&rpm=0&sim=off&sound=off");
          await page.waitForFunction(()=>window.__millOpening?.active);
          const actual=await page.evaluate(()=>window.__millOpening.inventory.probes);
          if(actual!==(i?counts[id].kept:counts[id].available).length)throw Error("Wrong probe inventory for "+id);
        }
        for(const [name,yaw,pitch,rail] of [["forward",0,0,0],["back",180,0,0],["right",90,0,0],["left",-90,0,0],["up",0,80,0],["down",0,-80,0],["rail",0,0,1.3]]){
          const files=[];
          for(const [i,page] of pages.entries()){
            const png=await page.evaluate(({yaw,pitch,rail})=>{
              const scene=window.__millOpening.scene;
              const angle=Math.PI/180;
              scene.sample({yaw:yaw*angle,pitch:pitch*angle,rail});
              // Give material visibility and view-dependent reed geometry a second frame.
              scene.sample({yaw:yaw*angle,pitch:pitch*angle,rail});
              return scene.view.renderer.domElement.toDataURL("image/png").split(",")[1];
            },{yaw,pitch,rail});
            const file=join(pixelDir,[id,name,i?"after":"before"].join("-")+".png");
            writeFileSync(file,Buffer.from(png,"base64"));files.push(file);
          }
          stats.push({id,name,files});
        }
      }finally{for(const ctx of contexts)await ctx.close();}
    }
  }finally{await browser.close();await Promise.all(servers.map(s=>new Promise(done=>s.close(done))));}
  save(join(pixelDir,"frames.json"),stats);
  run("python3",["tools/perf/opening-analysis/score-startup-pixels.py","--score",out]);
}
