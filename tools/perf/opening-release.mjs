// Input assembly for the review’s detached comparison. The control uses only
// the lighting and material commits. The candidate uses the checked-out loader.
import {execFileSync,spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {constants,copyFileSync,existsSync,mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {dirname,join,resolve} from "node:path";
import {registerWetStage} from "../../app/tools/register-wet-stage.mjs";
import {checkOpeningPack} from "./opening-integrity.mjs";

const [step,outArg,lighting,engineArg,material,roofArg]=process.argv.slice(2);
const root=resolve(outArg),engine=resolve(engineArg),roof=resolve(roofArg);
const base=join(root,"base"),ship=join(root,"ship"),control=join(root,"control");
const read=p=>JSON.parse(readFileSync(p)),hash=b=>createHash("sha256").update(b).digest("hex");
const sha=p=>hash(readFileSync(p)),clone=(src,dst)=>execFileSync("/bin/cp",["-cR",src,dst]);
const cp=(src,dst)=>{mkdirSync(dirname(dst),{recursive:true});copyFileSync(src,dst,constants.COPYFILE_FICLONE);};
const tool=(file,...args)=>execFileSync(process.execPath,[join("app/tools",file),...args],{maxBuffer:32*1024*1024});
const git=(...args)=>execFileSync("git",args);
const vite=(cwd,dst)=>execFileSync(process.execPath,["node_modules/vite/bin/vite.js","build","--outDir",dst],{cwd,stdio:"inherit"});

if(step==="prepare" || step==="prepare-atlas"){
  for(const ref of step==="prepare" ? [lighting,material] : [material])git("merge-base","--is-ancestor",ref,"HEAD");
  clone(engine,ship);
  const bakeIndex="models/bake/index.json",manifest="bake/whole-mill/manifest.json";
  const areas=read(join(ship,bakeIndex)).areas;
  if(areas.length!==1 || areas[0].area!=="whole-mill" || areas[0].left!==0 || !areas[0].units.length)throw Error("Incomplete whole-mill release index");
  if(hash(git("show",lighting+":app/public/"+manifest))!==sha(join(ship,manifest)))throw Error("Lighting commit and dist use different bake manifests");
  const bake=read(join(ship,manifest));
  for(const p of [bake.lightmap.phone_1k,bake.probes,...(bake.extra_probes??[])]){
    const data=readFileSync(join(ship,p.url));
    if(data.length!==p.bytes)throw Error("Bake input size differs from its stamped manifest: "+p.url);
    if(p===bake.probes || bake.extra_probes?.includes(p)){
      if(hash(git("show",lighting+":app/public/"+p.url))!==hash(data))throw Error("Probe data differ from the lighting revision: "+p.url);
    }
  }
  const model=sha(join(ship,"models/mill-grey.glb"));
  if(model!==read(join(ship,"models/mill-grey.tracks.json")).sha256 || !model.startsWith(read(join(ship,"models/mill-grey.gate.json")).model))throw Error("Stale fitted tracks or gates in lighting release");
  const isTexture=p=>p.startsWith("textures/") || p.startsWith("textures-");
  const list=read(join(ship,"textures/ship.json")).files.filter(p=>!isTexture(p));
  for(const p of read(join(roof,"textures/ship.json")).files.filter(isTexture)){
    if(p==="textures/ship.json")continue;
    cp(join(roof,p),join(ship,p));list.push(p);
  }
  // The rolled roof/plinth catalog, wet deck and mint boarding were signed separately.
  const catalogPath=join(ship,"textures/library.json"),catalog=read(catalogPath);
  const wetRevision="42381799294f60fa68dd88fc7e5902476a398ff3";
  const addWet=spawnSync("git",["merge-base","--is-ancestor",wetRevision,material]).status===0 &&
    !catalog.materials["ext-stage-deck"].variants["chevron-wet"].clearcoat;
  // f8b7001 baked the board's reflected light before its material registration landed.
  const boardBake="f8b7001f16744f81784c25cdd42c5b385442dd49";
  const addBoards=spawnSync("git",["merge-base","--is-ancestor",boardBake,lighting]).status===0 ||
    spawnSync("git",["cat-file","-e",material+":app/tools/register-boarding.mjs"]).status===0;
  if(addWet){
    const wetRoot=resolve("../mat-r12/local/wet-stage-v4/src/app/public/textures/wet-stage");
    const wetFiles={
      "grain-phone-basecolor.ktx2":"a3fbec33679cfd4aea2a946682cc748455aa3d14febe2adfdc351299a395aa30",
      "grain-phone-normal.ktx2":"d4d3ebaaac87e829af49225bb808d7368e27249bc2672ec4270eb0bce3ba3bae",
      "grain-phone-orm.ktx2":"277b81d868937726360fc1623e988f957f8c6805c80022eefec30d4eff22de29",
      "grain-preview-basecolor.ktx2":"a7821e50cd7336ba92741cc3df120815bbbd6b9e1af82485c2f2ba7609dff199",
      "grain-preview-orm.ktx2":"8e9dc9ddf6b87d5f915eb968a15aed374547fdfc5553cea175cc4af3037988d9",
      "index.json":"aaac8eb3b6348f790888a423e7d5bdfb254d9599b9184781a57ddc69c2c0709f",
    };
    for(const [name,digest] of Object.entries(wetFiles)){
      const src=join(wetRoot,name);
      if(sha(src)!==digest)throw Error("Wet v4 input changed: "+name);
      cp(src,join(ship,"textures/wet-stage",name));
    }
    list.push(...registerWetStage(ship,catalog));
  }
  if(addBoards){
    const {registerBoarding}=await import("../../app/tools/register-boarding.mjs");
    const dir="textures/boarding",boardRoot=resolve("../mat-r12/local/boarding-engine-v2-src/app/public",dir);
    const boardFiles={
      "1k-basecolor.ktx2":"a38e9f83cb76a0e6132ccb5e1ba816dbf7ef3e098d4560c5b7d38c57195711e2",
      "1k-orm.ktx2":"b14c25d0a89e927f2c504e4e29647eb5dbc75c5393e33e48d7f7bb4ba359676c",
      "phone-basecolor.ktx2":"4b880fd6be1d7d7c420adc3928846d0a06611b7cf79c0e80be466f9f18e8ceae",
      "phone-orm.ktx2":"6c9f6039aead329fdc732ca59a97408925ab19fa36848917fb68867ca05d7292",
      "preview-basecolor.ktx2":"2481f60be127312608f55bda426e3798ae564d0e939e904f2dad1daf4bb660a8",
      "preview-orm.ktx2":"e6e7b3957ec749640dcd50e5b278a805e2fc77f3b64db15ed3192c9c36d568bf",
      "index.json":"1fa9996f4a3571e076479a2839c8b035b829af2eee937eb73e908158a61857ca",
    };
    for(const [name,digest] of Object.entries(boardFiles)){
      const dst=join(ship,dir,name);
      cp(join(boardRoot,name),dst);
      if(sha(dst)!==digest)throw Error("Board v2 input changed: "+name);
    }
    list.push(dir+"/index.json",...registerBoarding(ship,catalog));
  }
  if(addWet || addBoards)writeFileSync(catalogPath,JSON.stringify(catalog)+"\n");
  writeFileSync(join(ship,"textures/ship.json"),JSON.stringify({files:[...new Set(list)].sort()})+"\n");
  const card=read(join(ship,"textures/library.json")),reed=card.reedPhoto;
  if(!reed || !existsSync(join(ship,reed)))throw Error("The accepted material atlas is missing");
  if(step==="prepare-atlas"){
    process.env.WINDMILL_SHIP_ROOT=ship;vite(resolve("app"),base);
    const atlas=read(join(ship,manifest)).lightmap.phone_1k.url;
    const inputs=[bakeIndex,manifest,atlas,areas[0].glb,"textures/library.json",reed,"models/mill-grey.glb","models/mill-grey.tracks.json","models/mill-grey.gate.json"];
    for(const p of inputs)if(sha(join(base,p))!==sha(join(ship,p)))throw Error("Missing or modified atlas input "+p);
    writeFileSync(join(root,"control-inputs.json"),JSON.stringify({lighting,material,model,loader:git("rev-parse","HEAD").toString().trim(),
      atlas:sha(join(base,atlas)),files:Object.fromEntries(inputs.map(p=>[p,sha(join(base,p))]))},null,2)+"\n");
    process.exit(0);
  }
  const merged=spawnSync("git",["merge-tree","--write-tree","--name-only","--messages",lighting,material],{encoding:"utf8"});
  const [tree,...conflicts]=merged.stdout.trim().split("\n\n")[0].split("\n");
  const src=join(root,"control-src"),app=join(src,"app");
  if(!/^[a-f0-9]{40}$/.test(tree) || ![0,1].includes(merged.status) ||
     conflicts.some(f=>f!=="app/src/render/library.ts"))throw Error("Independent control merge requires review: "+merged.stdout);
  mkdirSync(src,{recursive:true});
  const tar=join(src,"sources.tar");
  git("archive","--format=tar","--output",tar,tree,"app/src","app/index.html","app/lab.html","app/package.json","app/tsconfig.json","app/vite.config.ts","spec","blender/dimensions.json","blender/bake/areas.json");
  execFileSync("/usr/bin/tar",["-xf",tar,"-C",src]);
  if(conflicts.length){
    const p=join(app,"src/render/library.ts"),text=readFileSync(p,"utf8");
    const fixed=text.replace(/^<<<<<<< [^\n]+\n(import \{ [^\n]+? \} from "three";\nimport type \{ [^\n]+? \} from "three";)\n=======\n(import \{ [^\n]+? \} from "three";\nimport type \{ [^\n]+? \} from "three";)\n>>>>>>> [^\n]+$/m,(_,a,b)=>{
      const declarations=(s,i)=>s.split("\n")[i].match(/\{ (.+?) \}/)[1].split(", ");
      return ["import","import type"].map((prefix,i)=>prefix+" { "+[...new Set([...declarations(a,i),...declarations(b,i)])].sort().join(", ")+' } from "three";').join("\n");
    });
    if(fixed===text || /^<{7}|^>{7}|^={7}/m.test(fixed))throw Error("Unresolved independent control shader changes");
    writeFileSync(p,fixed);
  }
  clone(resolve("app/node_modules"),join(app,"node_modules"));clone(ship,join(app,"public"));
  vite(app,control);
  process.env.WINDMILL_SHIP_ROOT=ship;vite(resolve("app"),base);
  const inputs=["models/mill-grey.glb","models/mill-grey.tracks.json","models/mill-grey.gate.json",bakeIndex,areas[0].glb,manifest,
    "bake/whole-mill/lightmap_1k.ktx2","textures/library.json",reed,"env/lighting.json"];
  for(const p of inputs)if(sha(join(base,p))!==sha(join(control,p)) || sha(join(base,p))!==sha(join(ship,p)))throw Error("Release input mismatch: "+p);
  writeFileSync(join(root,"control-inputs.json"),JSON.stringify({lighting,material,model,units:areas[0].units.length,
    controlSourceTree:tree,resolvedImports:conflicts,files:Object.fromEntries(inputs.map(p=>[p,sha(join(base,p))]))},null,2)+"\n");
}else if(step==="pack"){
  const tracks=read(join(base,"models/mill-grey.tracks.json")),model=tracks.sha256;
  const selection=process.argv[8];
  const work=join(root,"assembly-1024"),packets=join(root,"packets-final"),dist=join(root,"public-final");
  console.log(tool("build-openings.mjs",base,join(root,"recipes"),packets,work,...(selection?["--atlas-plan="+selection,"--measure-misses"]:[])).toString());
  for(const {id} of tracks.tracks)checkOpeningPack(control,join(packets,model,id),id,model);
  clone(base,dist);tool("install-openings.mjs",dist,packets);
  writeFileSync(join(root,"assembled.json"),JSON.stringify(read(join(packets,"index.json")),null,2)+"\n");
}else throw Error("Expected prepare or pack");
