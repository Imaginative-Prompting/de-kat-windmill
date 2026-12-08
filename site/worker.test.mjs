import assert from "node:assert/strict";
import test from "node:test";
import { brotliCompressSync, brotliDecompressSync, gunzipSync } from "node:zlib";
import worker from "./worker.js";

const path = "/openings/"+"a".repeat(64)+"/water/scene-"+"b".repeat(20)+".bin";
const raw = Buffer.from("a complete and textured opening");
const br = brotliCompressSync(raw);
function fixture(available=true) {
  const requests=[];
  return {requests,ASSETS:{async fetch(req){
    const name=new URL(req.url).pathname;requests.push(name);
    if(name.endsWith(".br") && !available)return new Response(null,{status:404});
    const body=name.endsWith(".br")?br:raw;
    return new Response(req.method==="HEAD"?null:body,{headers:{"Content-Length":String(body.length),"ETag":'"asset"'}});
  }}};
}
async function get(encoding,env,extra={},method="GET"){
  return worker.fetch(new Request("https://windmill.example"+path,{method,headers:{"Accept-Encoding":encoding,...extra}}),env);
}
test("an opening prefers the offline Brotli body and preserves the decoded scene",async()=>{
  const env=fixture(),res=await get("br, gzip",env);
  assert.deepEqual(env.requests,[path+".br"]);
  assert.equal(res.headers.get("content-encoding"),"br");
  assert.match(res.headers.get("vary"),/accept-encoding/i);
  assert.equal(res.headers.get("content-type"),"application/octet-stream");
  const body=Buffer.from(await res.arrayBuffer());
  assert.deepEqual(body,br);assert.deepEqual(brotliDecompressSync(body),raw);
  const head=await get("br",env,{},"HEAD");
  assert.equal(head.headers.get("content-length"),String(br.length));assert.equal(head.body,null);
});
test("gzip is available for older clients and for packets without a sidecar",async()=>{
  for(const [encoding,available,paths] of [["gzip",true,[path]],["br;q=0, gzip",true,[path]],["br, gzip",false,[path+".br",path]]]){
    const env=fixture(available),res=await get(encoding,env);
    assert.deepEqual(env.requests,paths);assert.equal(res.headers.get("content-encoding"),"gzip");
    assert.deepEqual(gunzipSync(Buffer.from(await res.arrayBuffer())),raw);
  }
});
test("identity and byte-range requests address the original representation",async()=>{
  for(const [encoding,headers] of [["identity",{}],["br, gzip",{"Range":"bytes=0-3"}]]){
    const env=fixture(),res=await get(encoding,env,headers);
    assert.deepEqual(env.requests,[path]);assert.equal(res.headers.get("content-encoding"),null);
    assert.match(res.headers.get("vary"),/accept-encoding/i);
  }
});

test("a model goes as its offline Brotli body, still revalidating; without a sidecar as gzip",async()=>{
  for(const model of ["/models/mill-grey.glb","/models/bake/whole-mill.static.glb"]){
    const ask=(env)=>worker.fetch(new Request("https://windmill.example"+model,{headers:{"Accept-Encoding":"br, gzip"}}),env);
    const env=fixture(),res=await ask(env);
    assert.deepEqual(env.requests,[model+".br"]);
    assert.equal(res.headers.get("content-encoding"),"br");
    assert.equal(res.headers.get("content-type"),"model/gltf-binary");
    assert.equal(res.headers.get("cache-control"),"no-cache");
    assert.deepEqual(brotliDecompressSync(Buffer.from(await res.arrayBuffer())),raw);
    const bare=fixture(false),plain=await ask(bare);
    assert.deepEqual(bare.requests,[model+".br",model]);
    assert.equal(plain.headers.get("content-encoding"),"gzip");
    assert.deepEqual(gunzipSync(Buffer.from(await plain.arrayBuffer())),raw);
  }
});
