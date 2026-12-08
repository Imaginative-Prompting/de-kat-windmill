// Assemble a single transfer from a model-keyed geometry build, measured texture blocks, and a canonical render recipe.
// node app/tools/opening-packet.mjs DIST GEOMETRY_MANIFEST COVERAGE_JSON NATIVE_DIR OUTPUT_DIR [HDR]
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { gzipBody } from "../../tools/serve/encoding.mjs";
import { checkOpeningPack } from "../../tools/perf/opening-integrity.mjs";
const args=process.argv.slice(2);
const [distArg,geomArg,coverageArg,nativeArg,outArg,hdrArg]=args.filter(a=>!a.startsWith("--"));
const flag=name=>args.find(a=>a.startsWith("--"+name+"="))?.split("=").slice(1).join("=");
const colourDir=flag("radiance"), encoding=flag("encoding")??"lossless";
if(!outArg)throw new Error("Expected DIST GEOMETRY_MANIFEST COVERAGE_JSON NATIVE_DIR OUTPUT_DIR [HDR]");
const dist=resolve(distArg), geomDir=dirname(resolve(geomArg)), nativeDir=resolve(nativeArg);
const json=p=>JSON.parse(readFileSync(p,"utf8")), sha=bytes=>createHash("sha256").update(bytes).digest("hex");
const native=json(join(nativeDir,"native.json")), coverage=json(coverageArg);
const actual=sha(readFileSync(join(dist,"models/mill-grey.glb")));
const geom=checkOpeningPack(dist,geomDir,coverage.track,actual);
if(native.modelSha256!==actual || coverage.modelSha256!==actual || native.track!==geom.track || !coverage.recipe)throw new Error("Stale native maps or render recipe");
const source=coverage.recipe, area=json(join(dist,"bake",geom.area,"manifest.json")), lib=json(join(dist,"textures/library.json"));
if(source.area!==geom.area)throw new Error("Render and geometry area differ");
const colour=colourDir ? json(join(colourDir,"radiance.json")) : null;
if(colour && (colour.modelSha256!==actual || colour.track!==geom.track || colour.area!==geom.area ||
  colour.eye.some((v,i)=>Math.abs(v-source.eye[i])>1e-6)))throw new Error("Stale static radiance");
const staticIndices=Object.fromEntries(["live","bake"].map(k=>[k,new Set(colour?.eligible[k])]));
const mats={},assignment={live:{},bake:{}};
const mirrorSet=source.reflected && Object.fromEntries(Object.entries(source.reflected).map(([kind,ids])=>[kind,new Set(ids)]));
for(const kind of ["live","bake"]) for(const [key,index] of Object.entries(geom.materialIndices[kind])) {
  const value=source[kind][index];
  if(!value) {
    if(native.files.some(f=>f.levels[0]?.whole))throw new Error("Missing canonical surface "+kind+" "+key);
    continue;
  }
  const name=kind==="live"?value:value.material;
  const material=source.materials[name];
  if(!material)throw new Error("Missing original material "+name);
  const outgoing=staticIndices[kind].has(index);
  if(!outgoing && !(name in mats)) {
    const detail=material.detail && lib.materials[material.detail.material]?.variants[material.detail.variant];
    const detailUrl=material.defines?.LIB_REED===undefined ? material.actual?.detail ?? detail?.maps.phone?.basecolor ?? detail?.maps["1k"]?.basecolor : undefined;
    mats[name]={...material,detailUrl,reedUrl:material.actual?.reed};
  }
  assignment[kind][key]=outgoing ? {static:true,side:material.side} : {name};
  if(mirrorSet)assignment[kind][key].reflects=mirrorSet[kind].has(index);
  if(kind==="bake")assignment[kind][key].matrix=value.matrix;
}
const lighting=json(join(dist,"env/lighting.json")), preset=lighting.presets.find(p=>p.id===lighting.default_preset);
const track=json(join(dist,"models/mill-grey.tracks.json")).tracks.find(t=>t.id===geom.track);
const nativeBytes=readFileSync(join(nativeDir,"native.bin"));
if(sha(nativeBytes)!==native.sha256)throw new Error("Corrupt native blocks");
if(native.refinement && sha(readFileSync(join(nativeDir,native.refinement.path)))!==native.refinement.sha256)
  throw new Error("Corrupt remaining room lightmap blocks");
const lightmap=area.lightmap.phone_1k.url, dust=lib.materials["chalk-dust-overlay"]?.variants.default.maps.phone.basecolor;
const usedUrls=new Set([dust]);
for(const [name,m] of Object.entries(mats)){
  for(const url of [...Object.values(m.maps),m.detailUrl,m.reedUrl])if(url)usedUrls.add(url);
  if(name.includes("+bake:"))usedUrls.add(lightmap);
}
if(native.files.some(f=>f.levels[0]?.whole)){
  const available=new Set(native.files.map(f=>f.url));
  for(const url of usedUrls)if(url && !available.has(url))throw new Error("Missing native mip chain: "+url);
}
const pieces=[],textures=[];
let nativeOffset=0;
for(const f of native.files){
  if(colour && !usedUrls.has(f.url))continue;
  const {url,format,blockBytes,width,height,sourceWidth,sourceHeight}=f;
  pieces.push(nativeBytes.subarray(f.offset,f.offset+f.bytes));
  const levels=f.levels.map(l=>({...l,offset:l.offset-f.offset+nativeOffset}));
  textures.push({url,format,blockBytes,levels,width,height,sourceWidth,sourceHeight,sampling:source.sampling?.[url]});
  nativeOffset+=f.bytes;
}
const members={live:readFileSync(join(geomDir,"live.glb")),bake:readFileSync(join(geomDir,"bake.glb")),
  hdr:readFileSync(hdrArg??join(dist,preset.threejs.hdri_url)),native:Buffer.concat(pieces)};
let packedProbes;
if(source.packedProbes){
  const {size,grids,data}=source.packedProbes;
  const bytes=Buffer.from(data,"base64");
  if(bytes.length!==size[0]*size[1]*size[2]*8 || !grids.length)throw Error("Invalid packed probe volume");
  members.probeAtlas=bytes;
  packedProbes={size,grids};
}
const probes=source.probeAtlases?.map(({data,...grid},i)=>{
  const member="probe"+i, bytes=Buffer.from(data,"base64");
  const [w,h,d]=grid.shape;
  if(bytes.length!==w*h*d*8)throw Error("Invalid canonical probe texture "+grid.name);
  members[member]=bytes;
  return {...grid,member};
}) ?? [area.probes,...(area.extra_probes??[])].map(p=>({grid:json(join(dist,p.url)),priority:p.owns_bounds?1:0}));
let faces;
if(colour){
  faces={};
  for(const [kind,items] of Object.entries(colour.faces)){
    faces[kind]=items.map(({versions,...face},i)=>{
      if(!versions)return face;
      const file=versions[encoding],key=kind+i;
      if(!file)throw new Error("Missing radiance encoding "+encoding);
      members[key]=readFileSync(join(colourDir,file.file));
      if(sha(members[key])!==file.sha256)throw new Error("Corrupt radiance face "+key);
      return {...face,member:key};
    });
  }
}
const recipe={modelSha256:actual,track,area:geom.area,preset,probes,packedProbes,materials:mats,assignment,shared:source.shared,
  indoors:source.indoors,skyGain:source.skyGain,shell:source.shell,grids:source.activeGrids,eye:source.eye,quaternion:source.quaternion,fov:source.fov,
  lightmap,dust,textures,faces,canonicalMirror:!!mirrorSet,lightmapRefinement:native.refinement};
const data=[],ranges={};let offset=0;
for(const [name,bytes] of Object.entries(members)){ranges[name]=[offset,bytes.length];data.push(bytes);offset+=bytes.length;}
const header=Buffer.from(JSON.stringify({...recipe,ranges})), size=Buffer.alloc(4);
size.writeUInt32LE(header.length);
const packet=Buffer.concat([size,header,...data]);
const out=resolve(outArg,actual,track.id);mkdirSync(out,{recursive:true});
writeFileSync(join(out,"scene.bin"),packet);
const stats={track:track.id,modelSha256:actual,sha256:sha(packet),wire:gzipBody(packet).length,headerWire:gzipBody(header).length,
  files:Object.fromEntries(Object.entries(members).map(([k,v])=>[k,gzipBody(v).length]))};
writeFileSync(join(out,"packet.json"),JSON.stringify(stats,null,2)+"\n");console.log(JSON.stringify(stats));
