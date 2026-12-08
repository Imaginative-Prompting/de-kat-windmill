// Publish matching packets into an already-built release. Enable the route only
// after all twelve inputs and payload digests pass, including when re-installing.
import { createHash } from "node:crypto";
import { constants, copyFileSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { openingHTML } from "./opening-html.mjs";
import { sectionName, trackTitle } from "../src/ui/labels.ts";
import { checkOpeningPack } from "../../tools/perf/opening-integrity.mjs";
const [source,buildRoot]=process.argv.slice(2);
const dist=resolve(source), out=resolve(buildRoot), json=p=>JSON.parse(readFileSync(p));
const model=createHash("sha256").update(readFileSync(join(dist,"models/mill-grey.glb"))).digest("hex");
const catalog=json(join(out,"index.json")), fitted=json(join(dist,"models/mill-grey.tracks.json"));
if(catalog.model!==model || fitted.sha256!==model)throw new Error("Stale opening bundle");
const tracks={};
for(const track of fitted.tracks){
  const {id,section}=track;
  const dir=join(out,model,id), pack=checkOpeningPack(dist,dir,id,model), entry=catalog.tracks[id];
  if(!entry || entry.url!==`openings/${model}/${id}/${pack.files[0].path}` || !/^[\w-]+$/.test(id))throw new Error("Invalid route packet for "+id);
  const dest=join(dist,entry.url);
  mkdirSync(dirname(dest),{recursive:true});
  for(const file of [...pack.files.map(f=>f.path),"manifest.json"])copyFileSync(join(dir,file),join(dirname(dest),file),constants.COPYFILE_FICLONE);
  tracks[id]={url:entry.url,labels:Object.fromEntries(["en","nl"].map(lang=>[lang,{title:trackTitle(track,lang),section:sectionName(section,lang)}]))};
}
const path=join(dist,"index.html");
writeFileSync(path+".tmp",openingHTML(readFileSync(path,"utf8"),model,tracks));renameSync(path+".tmp",path);
