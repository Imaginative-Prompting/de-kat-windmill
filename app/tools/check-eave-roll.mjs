import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {MeshoptDecoder} from "meshoptimizer/decoder";
await MeshoptDecoder.ready;
export function shell(file) {
  const bytes=readFileSync(file), length=bytes.readUInt32LE(12), g=JSON.parse(bytes.subarray(20,20+length));
  const bin=bytes.subarray(28+length);
  const node=g.nodes.find(n=>n.name==="part:thatch");
  const p=g.meshes[node.mesh].primitives.find(p=>g.materials[p.material].extras?.library?.variant==="thatch-body");
  function attribute(index) {
    const a=g.accessors[index], v=g.bufferViews[a.bufferView], c=v.extensions?.EXT_meshopt_compression;
    if(a.componentType!==5126) throw Error("Expected floating exported surface field");
    let data=bin.subarray(v.byteOffset??0,(v.byteOffset??0)+v.byteLength);
    if(c) {
      data=new Uint8Array(c.count*c.byteStride);
      MeshoptDecoder.decodeGltfBuffer(data,c.count,c.byteStride,bin.subarray(c.byteOffset,c.byteOffset+c.byteLength),c.mode,c.filter);
    }
    const n={VEC2:2,VEC3:3}[a.type],stride=v.byteStride??n*4, view=new DataView(data.buffer,data.byteOffset,data.byteLength);
    return Array.from({length:a.count},(_,i)=>Array.from({length:n},(_,k)=>view.getFloat32(i*stride+(a.byteOffset??0)+k*4,true)));
  }
  const positions=attribute(p.attributes.POSITION),uv2=attribute(p.attributes.TEXCOORD_2);
  return {hash:createHash("sha256").update(bytes).digest("hex"),positions,uv2};
}

import assert from 'node:assert/strict';
import {writeFileSync} from 'node:fs';
import {BufferGeometry,Float32BufferAttribute} from 'three';
import {hasRolledEave} from '../src/render/reed-courses.ts';
const files=process.argv.slice(2,4);
assert.equal(files.length,2);
const [rolled,flat]=files.map(file=>{
  const {hash,positions,uv2}=shell(file), mesh=new BufferGeometry();
  mesh.setAttribute("position",new Float32BufferAttribute(positions.flat(),3));
  mesh.setAttribute("uv2",new Float32BufferAttribute(uv2.flat(),2));
  return {file,hash,positions,uv2,detected:hasRolledEave(mesh)};
});
assert.equal(rolled.detected,true);
assert.equal(flat.detected,false);
const stations=Object.values(JSON.parse(readFileSync(new URL("../../spec/eave-roll.json",import.meta.url),"utf8")).stations);
const [P1,P7]=[stations[0],stations[6]];
const rings=new Map();
for (let i=0;i<rolled.uv2.length;i++){
  const v=rolled.uv2[i][1],y=rolled.positions[i][1];
  if(v<P1.v || v>P7.v+.001 || y<P7.z-.002 || y>P1.z+.002) continue;
  if(!rings.has(v))rings.set(v,{v,y,count:0,arc_m:(v-1)*1.6});
  rings.get(v).count++;
  assert.ok(Math.abs(y-rings.get(v).y)<0.0001);
}
// The six doorway reveal vertices in this window have a linear wall chart.
const auxiliary=[...rings.values()].filter(p=>p.count<20);
for (const p of auxiliary)assert.ok(Math.abs(P1.z-p.arc_m-p.y)<.0001);
const profile=[...rings.values()].filter(p=>p.count>=20).sort((a,b)=>a.v-b.v);
assert.equal(profile.length,13);
assert.ok(profile.every(p=>p.count>=20));
for(const [i,p] of profile.entries()){
  p.net_periods_from_P1=p.arc_m/.0135;
  if(i)assert.ok(p.arc_m>profile[i-1].arc_m);
}
stations.forEach((s,i)=>assert.ok(Math.abs(profile[i*2].y-s.z)<.001 && Math.abs(profile[i*2].v-s.v)<.001));
const length=profile[10].arc_m-profile[4].arc_m;           // P3 round the belly to P6
assert.ok(Math.abs(length-(stations[5].v-stations[2].v)*1.6)<.002);
const result={source:rolled.file,sha256:rolled.hash,flat_control:flat.hash,flat_uses_roll:flat.detected,wire_pitch_m:.0135,belly_to_tuck_m:length,belly_to_tuck_periods:length/.0135,auxiliary,profile};
writeFileSync(process.argv[4],JSON.stringify(result,null,2)+'\n');
console.log('13 stations; P3 to P6',length.toFixed(5),'m;',result.belly_to_tuck_periods.toFixed(2),'wire pitches.');
