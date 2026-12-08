// Transcode complete mip levels from the canonical phone maps offline.
// Physical materials, cutout coverage and the baked UV atlas all keep their original coordinates.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { transcoder } from "./opening-transcoder.cjs";
import { blockRuns } from "./opening-block-runs.cjs";
import { lightmapBlocks, lightmapTriangles, splitLightmapBlocks } from "./opening-lightmap.mjs";
import { etcLightLevel, firstMip } from "./opening-atlas.mjs";

const [distArg, geometry, output, mode="1024", codec="uastc", cache=join(output,"atlas-cache"), reuseMaterials] = process.argv.slice(2);
if(!["full","1024","512","frustum"].includes(mode) || !["etc1s","uastc"].includes(codec))throw Error("Unknown interior lightmap mode: "+mode);
const dist=resolve(distArg), manifest=JSON.parse(readFileSync(geometry));
const basis=await transcoder(dist), chunks=[], files=[];
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");
const tracks=JSON.parse(readFileSync(join(dist,"models/mill-grey.tracks.json")));
const section=tracks.tracks.find(t=>t.id===manifest.track)?.section;
if(!section || tracks.sha256!==manifest.sha256)throw Error("Lightmap selection requires matching fitted tracks");
const atlasUV=manifest.area==="whole-mill" ? await lightmapTriangles(join(dirname(geometry),"bake.glb")) : null;
const inside=!["outside","stage"].includes(section), deferred=[],deferredLevels=[];
let deferredOffset=0;
let offset=0;
const previous=reuseMaterials && JSON.parse(readFileSync(join(reuseMaterials,"native.json")));
const materialBytes=previous && readFileSync(join(reuseMaterials,"native.bin"));
if(previous && (previous.track!==manifest.track || previous.modelSha256!==manifest.sha256 || sha(materialBytes)!==previous.sha256))
  throw Error("Stale material mip cache");
for (const {url,sourceSha256,forwardSamples,mirrorMinSize=0} of manifest.maps) {
  const raw=readFileSync(join(dist,url));
  if (sha(raw)!==sourceSha256) throw new Error("Material changed during build: "+url);
  const lightmap=url.startsWith("bake/");
  if(previous && !lightmap){
    const f=previous.files.find(m=>m.url===url && m.sourceSha256===sourceSha256);
    if(!f)throw Error("Different material input for "+url);
    chunks.push(materialBytes.subarray(f.offset,f.offset+f.bytes));
    files.push({...f,offset,levels:f.levels.map(l=>({...l,offset:offset+l.offset-f.offset}))});
    offset+=f.bytes;
    continue;
  }
  const k=new basis.KTX2File(raw);
  try {
    if (!k.isValid() || k.getFaces()!==1 || k.getLayers()>1 || !k.startTranscoding()) throw new Error("Unsupported map "+url);
    const isBase=url.includes("basecolor"), isWater=url.includes("env-zaan-water");
    let limit=isBase?64:32;
    if(/skyline|sailcloth|foreground-reed/.test(url) || isWater)limit=128;
    if(isBase && forwardSamples>=200)limit=Math.max(limit,128);
    if(isBase && forwardSamples>=1800)limit=Math.max(limit,256);
    if(isWater && url.endsWith("/normal.ktx2") && forwardSamples>=3000)limit=512;
    if(url==="textures/relief/reed.ktx2")limit=forwardSamples>=200?512:256;
    // Keep every occupied UV island around the eye at the chosen atlas level.
    if(lightmap){
      const interiorSize=["1024","512"].includes(mode)?Number(mode):2048;
      limit=atlasUV ? (inside?interiorSize:512) : 256;
    }
    const useEtc=lightmap && inside && codec==="etc1s";
    const target=useEtc?0:k.isUASTC()?10:k.getHasAlpha()?1:0;
    const format=target===10?37808:target===1?37496:37492;
    const blockBytes=target===0?8:16, levels=[], start=offset;
    const begin=firstMip(k.getWidth(),k.getHeight(),k.getLevels(),limit,!lightmap && forwardSamples===0,mirrorMinSize);
    for(let mip=begin;mip<k.getLevels();mip++) {
      const width=Math.max(1,k.getWidth()>>mip),height=Math.max(1,k.getHeight()>>mip);
      const data=useEtc ? etcLightLevel(basis,k,sourceSha256,mip,cache) : Buffer.alloc(k.getImageTranscodedSizeInBytes(mip,0,0,target));
      if (data.length!==Math.ceil(width/4)*Math.ceil(height/4)*blockBytes ||
          (!useEtc && !k.transcodeImage(data,mip,0,0,target,0,-1,-1))) throw new Error("Invalid mip for "+url);
      if(lightmap && atlasUV && width>32){
        let mask=lightmapBlocks(atlasUV,width,height);
        if(inside && mode==="frustum" && width>256){
          const {front,rest}=splitLightmapBlocks(mask,width,height,manifest.forwardLightmapTiles);
          const extra=blockRuns(data,rest,blockBytes).data;
          deferredLevels.push({mip,offset:deferredOffset,bytes:extra.length,width,height,blocks:mask.length});
          deferred.push(extra);deferredOffset+=extra.length;
          mask=front;
        }
        const sparse=blockRuns(data,mask,blockBytes);
        if(sparse.data.length<data.length){
          levels.push({offset,bytes:sparse.data.length,width,height,blocks:mask.length,stored:sparse.stored});
          chunks.push(sparse.data);offset+=sparse.data.length;
          continue;
        }
      }
      levels.push({offset,bytes:data.length,width,height,whole:true});
      offset+=data.length;chunks.push(data);
    }
    files.push({url,format,sourceSha256,sourceWidth:k.getWidth(),sourceHeight:k.getHeight(),blockBytes,width:levels[0].width,height:levels[0].height,offset:start,bytes:offset-start,levels});
  } finally { k.close();k.delete(); }
}
const bytes=Buffer.concat(chunks);
mkdirSync(output,{recursive:true});
writeFileSync(join(output,"native.bin"),bytes);
let refinement;
if(deferredLevels.length){
  const extra=Buffer.concat(deferred), sha256=sha(extra), path="light-"+sha256.slice(0,20)+".bin";
  writeFileSync(join(output,path),extra);
  refinement={path,sha256,rows:manifest.forwardLightmapTiles,coarseWidth:256,levels:deferredLevels};
}
writeFileSync(join(output,"native.json"),JSON.stringify({modelSha256:manifest.sha256,track:manifest.track,area:manifest.area,sha256:sha(bytes),refinement,files})+"\n");
