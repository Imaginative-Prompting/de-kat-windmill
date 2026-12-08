import assert from "node:assert/strict";
import test from "node:test";
import { Vector3 } from "three";
import { openingProbeCoverage, selectOpeningProbes } from "./opening-probes.mjs";

test("removed grids preserve the exact SH slab, its priority and shader array indices",()=>{
  const grids=["main","bed","drive"].map((name,i)=>({name,min:[i,0,0],max:[i+1,1,1],res:[1,1,1],z0:21*i,owns:i>0}));
  const shared={uLibProbeN:3,uLibProbeAtlas:[1,1,63],uLibProbeMin:grids.map(g=>g.min),uLibProbeMax:grids.map(g=>g.max),
    uLibProbeRes:grids.map(g=>g.res),uLibProbeZ0:grids.map(g=>g.z0),uLibProbeOwns:[0,1,1]};
  const atlas={grids,size:[1,1,63]}, data=Buffer.alloc(63*8);
  for(let z=0;z<63;z++)data.fill(z,z*8,(z+1)*8);
  const selected=selectOpeningProbes(atlas,data,shared,["drive","main"]);
  assert.deepEqual(selected.bytes,Buffer.concat([data.subarray(0,168),data.subarray(336)]));
  assert.deepEqual(selected.packedProbes.grids.map(g=>[g.name,g.z0]),[["main",0],["drive",21]]);
  assert.deepEqual(selected.shared.uLibProbeMin,[[0,0,0],[2,0,0],[0,0,0]]);
  assert.deepEqual(selected.shared.uLibProbeOwns,[0,1,0]);
  assert.deepEqual(selected.shared.uLibProbeAtlas,[1,1,42]);
  assert.equal(shared.uLibProbeN,3);
  assert.throws(()=>selectOpeningProbes(atlas,data,shared,["unknown"]));
});

test("grid blend extends outside the bounds and includes the ray footprint",()=>{
  const p=openingProbeCoverage([{name:"room",min:[0,0,0],max:[1,1,1]}],new Set(),null);
  p.hit(new Vector3(2.8,0,0),0.1);
  assert.deepEqual(p.names(),[]);
  p.hit(new Vector3(2.8,0,0),0.2);
  assert.deepEqual(p.names(),["room"]);
});
