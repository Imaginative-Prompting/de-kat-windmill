import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { brotliCompressSync } from "node:zlib";
import test from "node:test";
// @ts-expect-error Standalone JS is also used by the build tools without a TS loader.
import { checkOpeningRoutes } from "../../tools/perf/opening-integrity.mjs";
// @ts-expect-error Shared by the browser and the offline diagnostic.
import { applyBlockRuns, nativeMipmaps } from "./opening-native-view.mjs";
// @ts-expect-error Node-only geometry build helper.
import { lightmapBlocks, splitLightmapBlocks } from "./opening-lightmap.mjs";
// @ts-expect-error Binary format shared by the two native texture packers.
import { blockRuns } from "./opening-block-runs.cjs";

test("lightmap UV islands keep canonical blocks through the filter border, including clamped edges",()=>{
  const n=256, side=n/4;
  const triangles=new Float32Array([0,0,.5,0,0,.5,.99,.99,1,.99,1,1]);
  const mask=lightmapBlocks(triangles,n,n);
  const data=Buffer.from(Array.from({length:side*side*16},(_,i)=>(Math.floor(i/16)+i%16)%251));
  const packed=blockRuns(data,mask,16).data;
  const level={offset:0,bytes:packed.length,width:n,height:n,blocks:mask.length};
  const tex={url:"bake/test",format:37808,blockBytes:16,levels:[level]};
  const buffer=Uint8Array.from(packed).buffer;
  const restored=nativeMipmaps(tex,buffer)[0].data;
  const at=(x:number,y:number)=>Math.floor(y/4)*side+Math.floor(x/4);
  for(const [x,y] of [[0,0],[64,64],[69,64],[255,255]]){
    const b=at(x,y);assert.equal(mask[b],1);
    assert.deepEqual(restored.slice(b*16,b*16+16),Uint8Array.from(data.subarray(b*16,b*16+16)));
  }
  const unused=at(128,128);assert.equal(mask[unused],0);
  assert.deepEqual(Array.from(restored.slice(unused*16,unused*16+16)),[252,253,255,255,255,255,255,255,0,0,0,0,0,0,255,255]);
});

test("a native mip level retains every block and rejects an out-of-range slice",()=>{
  const bytes=Uint8Array.from({length:36},(_,i)=>i).buffer;
  const level={offset:4,bytes:32,width:8,height:4,whole:true};
  const texture={url:"test",blockBytes:16,levels:[level]};
  assert.deepEqual([...nativeMipmaps(texture,bytes)[0].data],[...new Uint8Array(bytes,4)]);
  assert.throws(()=>nativeMipmaps({...texture,levels:[{...level,bytes:16}]},bytes),/Invalid whole mip/);
  assert.throws(()=>nativeMipmaps({...texture,levels:[{...level,offset:8}]},bytes),/Invalid whole mip/);
});

test("the first frustum and its complement restore exactly the complete room blocks",()=>{
  const mask=new Uint8Array(64*64).fill(1),rows=new Uint32Array(32);rows[2]=1<<31;
  const {front,rest}=splitLightmapBlocks(mask,256,256,rows);
  assert.equal(front[4*64+62],1);assert.equal(front[4*64+60],1);
  assert.equal(front[63*64],0);assert.equal(rest[63*64],1);
  const data=Buffer.from(Array.from({length:mask.length*16},(_,i)=>i%253)),dst=new Uint8Array(data.length);
  for(const subset of [front,rest]){
    const payload=Uint8Array.from(blockRuns(data,subset,16).data);
    applyBlockRuns(dst,payload.buffer,{offset:0,bytes:payload.length,blocks:mask.length},16);
  }
  assert.deepEqual(dst,Uint8Array.from(data));
});

test("the public opening URL must resolve to the verified packet from the same model",()=>{
  const root=mkdtempSync(join(tmpdir(),"windmill-gate-")), id="water", model="test-model";
  try{
    const dir=join(root,"openings",model,id);mkdirSync(dir,{recursive:true});
    const hash=createHash("sha256").update("fixture").digest("hex");
    const file="scene-fixture.bin";
    writeFileSync(join(root,"source"),"fixture");writeFileSync(join(dir,file),"fixture");
    const files: {path:string;sha256:string;encoding?:string}[]=[{path:file,sha256:hash}];
    const pack={sha256:model,track:id,inputs:[{path:"source",sha256:hash}],maps:[{url:"source",sourceSha256:hash}],files};
    writeFileSync(join(dir,"manifest.json"),JSON.stringify(pack));
    const publish=(url:string)=>writeFileSync(join(root,"index.html"),`<script type="application/json" id="opening-routes">${JSON.stringify({model,tracks:{water:{url}}})}</script>`);
    publish(`openings/${model}/${id}/${file}`);checkOpeningRoutes(root,[{id}],model);
    publish("previous.bin");assert.throws(()=>checkOpeningRoutes(root,[{id}],model),/Stale public opening URL/);
    publish(`openings/${model}/${id}/${file}`);
    const sidecar={path:file+".br",sha256:"",encoding:"br"};
    for(const source of ["fixture","wrong scene"]){
      const encoded=brotliCompressSync(Buffer.from(source));
      writeFileSync(join(dir,sidecar.path),encoded);
      if(!files.includes(sidecar)){
        assert.throws(()=>checkOpeningRoutes(root,[{id}],model),/Unverified Brotli/);
        files.push(sidecar);
      }
      sidecar.sha256=createHash("sha256").update(encoded).digest("hex");
      writeFileSync(join(dir,"manifest.json"),JSON.stringify(pack));
      if(source==="fixture")checkOpeningRoutes(root,[{id}],model);
      else assert.throws(()=>checkOpeningRoutes(root,[{id}],model),/Brotli opening differs/);
    }
  }finally{rmSync(root,{recursive:true,force:true});}
});
