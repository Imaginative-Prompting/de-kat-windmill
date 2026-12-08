// Compare the frozen release and packet representations without changing the output served.
import { join, resolve, extname } from "node:path";
import { readFileSync, writeFileSync, readdirSync } from "node:fs";
import { gzipSync, brotliCompressSync, constants } from "node:zlib";
const [base,out,r11]=process.argv.slice(2).map(p=>resolve(p));
const read=p=>JSON.parse(readFileSync(p));
const gzip=(b,level)=>gzipSync(b,{level}).length;
const br=(b,q)=>brotliCompressSync(b,{params:{[constants.BROTLI_PARAM_QUALITY]:q}}).length;
const dist=join(base,"public-1024");
const html=readFileSync(join(dist,"index.html"));
const oldRows=read(join(base,"timing-1024/public-openings.json")).rows;
const catalog=read(join(base,"packets-1024/index.json"));
const files={}, routes={};
const critical=new Set(["/",...oldRows.flatMap(r=>r.jsTransfers.map(t=>t.path))]);
for(const css of html.toString().matchAll(/href="\.\/(assets\/[^"]+\.css)"/g))critical.add("/"+css[1]);
for(const name of critical) {
  const b=name==="/"?html:readFileSync(join(dist,name));
  files[name]={raw:b.length,gzip9:gzip(b,9),br5:br(b,5),br11:br(b,11)};
}
for(const row of oldRows.filter(row=>!row.pass)) {
  const id=row.id, raw=readFileSync(join(dist,catalog.tracks[id].url)), start=4+raw.readUInt32LE();
  const meta=JSON.parse(raw.subarray(4,start)), geo=read(join(base,"geometry",catalog.model,id,"manifest.json"));
  const forward=new Map(geo.maps.map(m=>[m.url,m.forwardSamples]));
  const groups={metadata:raw.subarray(0,start)};
  for(const [kind,[offset,bytes]] of Object.entries(meta.ranges))groups[kind]=raw.subarray(start+offset,start+offset+bytes);
  const mats=[], light=[], reduced=[], maps=[];
  for(const file of meta.textures) {
    const bytes=file.levels.reduce((s,l)=>s+l.bytes,0), begin=file.levels[0].offset;
    const data=groups.native.subarray(begin,begin+bytes);
    if(file.url===meta.lightmap){light.push(data);continue;}
    mats.push(data);
    const offAxis=forward.get(file.url)===0 && file.levels.length>1;
    reduced.push(offAxis?data.subarray(file.levels[0].bytes):data);
    maps.push({url:file.url,forwardSamples:forward.get(file.url),width:file.width,height:file.height,gzip6:gzip(data,6)});
  }
  groups.lightmap=Buffer.concat(light);groups.material=Buffer.concat(mats);
  if(groups.material.length+groups.lightmap.length!==groups.native.length)throw Error("Native ranges do not partition "+id);
  delete groups.native;
  const compressed={};
  for(const level of [6,9]){
    const g=Object.fromEntries(Object.entries(groups).map(([k,b])=>[k,gzip(b,level)]));
    g.gzipTogetherAdjustment=gzip(raw,level)-Object.values(g).reduce((a,b)=>a+b,0);
    compressed[level]=g;
  }
  const top=maps.sort((a,b)=>b.gzip6-a.gzip6).slice(0,12);
  routes[id]={timing:row,components:compressed,packetGzip9:gzip(raw,9),packetGzip6:gzip(raw,6),
    packetBr11:br(raw,11),offAxisOneMipBytes:gzip(groups.material,6)-gzip(Buffer.concat(reduced),6),topMaps:top};
}
const model=readFileSync(join(r11,"models/mill-grey.glb"));
const edgeCalibration={historicalR11Gzip:1563646,r11ModelGzip6:gzip(model,6),r11ModelGzip9:gzip(model,9)};
writeFileSync(join(out,"bytes.json"),JSON.stringify({files,routes,edgeCalibration},null,2)+"\n");
