// All opening tiers are tails of the same phone lightmap. The ETC1S candidate
// encodes each existing mip separately so the encoder cannot generate another filter chain.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const atlasVariants=["1024-uastc","512-uastc","1024-etc1s","512-etc1s"];
export const digest=bytes=>createHash("sha256").update(bytes).digest("hex");

export function firstMip(width,height,count,limit,coarser,mirrorFloor=0){
  const side=m=>Math.max(1,width>>m,height>>m);
  let mip=0;
  while(mip+1<count && side(mip)>limit && side(mip+1)>=mirrorFloor)mip++;
  if(coarser && mip+1<count && side(mip+1)>=mirrorFloor)mip++;
  return mip;
}

export function etcLightLevel(basis,source,sourceHash,mip,cache){
  const w=Math.max(1,source.getWidth()>>mip), h=Math.max(1,source.getHeight()>>mip);
  mkdirSync(cache,{recursive:true});
  const key=join(cache,sourceHash+"-etc1s-q192-v1-m"+mip+".bin");
  const length=Math.ceil(w/4)*Math.ceil(h/4)*8;
  if(existsSync(key)){
    const saved=readFileSync(key);
    if(saved.length!==length+32 || digest(saved.subarray(32))!==saved.subarray(0,32).toString("hex"))throw Error("Corrupt cached ETC lightmap level");
    return saved.subarray(32);
  }
  const dir=mkdtempSync(join(cache,"encode-"));
  try{
    const rgba=Buffer.alloc(w*h*4);
    if(!source.transcodeImage(rgba,mip,0,0,13,0,-1,-1))throw Error("Cannot decode canonical lightmap mip "+mip);
    const png=join(dir,"level.png"),ktx=join(dir,"level.ktx2");
    execFileSync("python3",["-c","import sys; from PIL import Image; Image.frombytes('RGBA',(int(sys.argv[1]),int(sys.argv[2])),sys.stdin.buffer.read()).convert('RGB').save(sys.argv[3])",String(w),String(h),png],{input:rgba});
    execFileSync("basisu",["-file",png,"-ktx2","-q","192","-srgb","-no_alpha","-max_threads","1","-output_file",ktx],{cwd:dir});
    const k=new basis.KTX2File(readFileSync(ktx));
    try{
      const bytes=Buffer.alloc(length);
      if(!k.isValid() || k.isUASTC() || k.getLevels()!==1 || k.getWidth()!==w || k.getHeight()!==h || !k.startTranscoding() ||
        k.getImageTranscodedSizeInBytes(0,0,0,0)!==length || !k.transcodeImage(bytes,0,0,0,0,0,-1,-1))throw Error("Invalid ETC1S lightmap mip "+mip);
      const tmp=join(dir,"native.bin");
      writeFileSync(tmp,Buffer.concat([Buffer.from(digest(bytes),"hex"),bytes]));renameSync(tmp,key);
      return bytes;
    }finally{k.close();k.delete();}
  }finally{rmSync(dir,{recursive:true,force:true});}
}

export function atlasChoice(plan,id,model,source,interior,inputs,allowMiss=false){
  if(!plan || !interior)return "1024-uastc";
  if(plan.model!==model || plan.atlas!==source)throw Error("Atlas plan belongs to different model or bake");
  const row=plan.tracks?.[id];
  if(!row || !atlasVariants.includes(row.variant) || row.inputs!==inputs)throw Error("Missing or stale atlas choice for "+id);
  if(row.passed!==true && !(allowMiss && row.passed===false))throw Error("Atlas choice did not pass the appearance proof for "+id);
  return row.variant;
}
export function coverageKey(g){
  return digest(JSON.stringify([g.inputs,g.maps.map(({url,sourceSha256,forwardSamples,mirrorMinSize})=>[url,sourceSha256,forwardSamples,mirrorMinSize]),g.files.map(f=>f.sha256)]));
}

export function nativeAtlasHash(payload,atlas){
  if(!Number.isSafeInteger(atlas.offset) || !Number.isSafeInteger(atlas.bytes) || atlas.offset<0 ||
    atlas.bytes<=0 || atlas.offset+atlas.bytes>payload.length)throw Error("Invalid native atlas range");
  return digest(payload.subarray(atlas.offset,atlas.offset+atlas.bytes));
}
