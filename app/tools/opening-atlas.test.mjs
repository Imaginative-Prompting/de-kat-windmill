import assert from "node:assert/strict";
import test from "node:test";
import { firstMip, atlasChoice, nativeAtlasHash, digest } from "./opening-atlas.mjs";
import { chooseAtlas } from "../../tools/perf/atlas-selection.mjs";
import { openingHTML } from "./opening-html.mjs";

test("drop one actual material mip, respecting the last mip and the reflected preview floor",()=>{
  assert.equal(firstMip(1024,256,11,128,false),3);
  assert.equal(firstMip(1024,256,11,128,true),4);
  assert.equal(firstMip(64,32,7,128,true),1);
  assert.equal(firstMip(64,32,7,128,true,64),0);
  assert.equal(firstMip(1024,256,11,128,true,128),3);
  assert.equal(firstMip(300,150,9,128,true,128),1);
  assert.equal(firstMip(1,1,1,128,true),0);
});
test("choose the smallest actual passing wire packet, and label the closest failure",()=>{
  const score=(passed,packetBr,l,e)=>({passed,packetBr,inputs:"a",worstBlock:{meanAbsL:{value:l},de2000p95:{value:e}},
    worstRegion:{meanAbsL:{value:l},de2000p95:{value:e}}});
  const a=score(true,920,1.7,2.7),b=score(true,840,1.9,2.9),c=score(false,400,2.2,3.1),d=score(false,300,1,4);
  assert.equal(chooseAtlas([a,c,b]),b);
  assert.equal(chooseAtlas([d,c]),c);
  assert.throws(()=>chooseAtlas([a,{...b,inputs:"b"}]),/different/);
});
test("atlas plans require the matching bake, geometry, material inputs and a passing tier for release",()=>{
  const tracks={room:{inputs:"c",variant:"512-etc1s",passed:false}},plan={model:"m",atlas:"l",tracks};
  assert.throws(()=>atlasChoice(plan,"room","m","changed",true,"c"),/different/);
  assert.throws(()=>atlasChoice(plan,"room","m","l",true,"changed"),/stale/);
  assert.throws(()=>atlasChoice(plan,"room","m","l",true,"c"),/did not pass/);
  assert.equal(atlasChoice(plan,"room","m","l",true,"c",true),"512-etc1s");
  tracks.room.passed=true;
  assert.equal(atlasChoice(plan,"room","m","l",true,"c"),"512-etc1s");
  assert.equal(atlasChoice(plan,"water","m","l",false,"x"),"1024-uastc");
});
test("the measured native atlas digest covers its own complete byte range",()=>{
  const bytes=Buffer.from("maps-atlas");
  assert.equal(nativeAtlasHash(bytes,{offset:5,bytes:5}),digest("atlas"));
  assert.throws(()=>nativeAtlasHash(bytes,{offset:5,bytes:6}),/range/);
});
test("screening and release inject the same replacing route bootstrap",()=>{
  const h="<html><head></head></html>",a=openingHTML(h,"model",{a:{url:"first.bin"}});
  assert.equal(openingHTML(a,"model",{b:{url:"second.bin"}}),openingHTML(h,"model",{b:{url:"second.bin"}}));
  assert.throws(()=>openingHTML("<body/>","model",{}),/head/);
});


test("the two painted stone faces keep separate identities on shared GPU geometry",async()=>{
  const {GLTFLoader}=await import("three/examples/jsm/loaders/GLTFLoader.js");
  const {writeGlb}=await import("../../tools/pack/glb.mjs");
  const {sourcePrimitive}=await import("../src/opening/primitive.mjs");
  const positions=Buffer.from(new Float32Array([0,0,0,1,0,0,0,1,0]).buffer);
  const bytes=writeGlb({asset:{version:"2.0"},buffers:[{byteLength:positions.length}],
    bufferViews:[{buffer:0,byteLength:positions.length}],accessors:[{componentType:5126,count:3,type:"VEC3",bufferView:0,min:[0,0,0],max:[1,1,0]}],
    meshes:["207/0","209/0"].map(openingPrimitive=>({primitives:[{attributes:{POSITION:0},extras:{openingPrimitive}}]})),
    nodes:[{mesh:0},{mesh:1}],scenes:[{nodes:[0,1]}],scene:0},positions);
  const gltf=await new GLTFLoader().parseAsync(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),"");
  const [north,south]=gltf.scene.children;
  assert.equal(north.geometry,south.geometry);
  assert.deepEqual([north,south].map(m=>sourcePrimitive(gltf.parser,m)),["207/0","209/0"]);
  assert.throws(()=>sourcePrimitive(gltf.parser,{}),/no source/);
});
