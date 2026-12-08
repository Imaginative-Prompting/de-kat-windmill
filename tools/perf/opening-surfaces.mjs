// Join the measured colour-ID frame to the network ledger using exact material variant URLs.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
const [dist,ledgerFile,frameFile,output]=process.argv.slice(2);
const json=p=>JSON.parse(readFileSync(p)), ledger=json(ledgerFile), frame=json(frameFile);
const catalog=json(join(dist,"textures/library.json")).materials;
if(frame.track!==ledger.track || frame.modelSha256!==json(join(dist,"models/mill-grey.tracks.json")).sha256)throw new Error("Unmatched frame");
function subject(key) {
  if (/env-zaan-water/.test(key)) return "Water";
  if (/thatch/.test(key)) return "Thatch";
  if (/ext-stage-deck|exterior-projected\/stage|ext-mill-paint\/(rail-white|stage-door)/.test(key)) return "Deck, skirt and railing";
  if (/sailcloth|sail-lattice/.test(key)) return "Sailcloth and lattice";
  if (/env-skyline|env-dyke|foreground-reeds|env-quay/.test(key)) return "Far skyline, banks and quay";
  if (/ext-shed|exterior-projected\/shed|red-pantiles/.test(key)) return "Shed walls and roofs";
  return "Other mill surfaces and hardware";
}
const uses=new Map(), groups=new Map();
function group(id) {
  if(!groups.has(id)) groups.set(id,{subject:id,pixels:0,wire:0,files:[]});
  return groups.get(id);
}
for(const row of frame.rows){
  const [mat,variant]=row.key.split("/"), card=catalog[mat].variants[variant], label=subject(row.key);
  group(label).pixels+=row.counts.reduce((a,b)=>a+b,0);
  const detail=card.detail && catalog[card.detail.material]?.variants[card.detail.variant];
  const urls=[...Object.values(card.maps.phone??card.maps["1k"]),...Object.values(card.maps.preview??{})];
  if(mat.endsWith("-projected")&&detail)urls.push((detail.maps.phone??detail.maps["1k"]).basecolor);
  for(const url of urls){
    if(!uses.has(url))uses.set(url,new Set());
    uses.get(url).add(label);
  }
}
const pixels=frame.width*frame.height;
const nonLibrary=pixels-[...groups.values()].reduce((n,r)=>n+r.pixels,0);
group("Sky and other unlabelled fragments").pixels=nonLibrary;
for(const req of ledger.requests.filter(r=>r.bytesAtReveal>0)) {
  const names=uses.get(req.path.slice(1));
  let label="Shared geometry, programs, lighting and metadata";
  if(req.category.startsWith("textures-")){
    label=names?.size===1?[...names][0]:names?.size?"Maps shared across subjects":"Other maps (no direct frame colour ID)";
  }else if(req.path.endsWith(".hdr"))label="Sky and other unlabelled fragments";
  const r=group(label);r.wire+=req.bytesAtReveal;r.files.push(req.path);
}
writeFileSync(output,JSON.stringify({model:frame.modelSha256,track:frame.track,pixels,groups:[...groups.values()]},null,2)+"\n");
for(const row of groups.values()) console.log(`| ${row.subject} | ${row.pixels.toLocaleString("en-US")} | ${row.wire.toLocaleString("en-US")} |`);
