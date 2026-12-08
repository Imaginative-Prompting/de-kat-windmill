// Revisit the bake-selection rays on the same geometry, changing only the rail and target height.
import {readFileSync,writeFileSync} from "node:fs";
import {join} from "node:path";
import {Box3,Vector3} from "three";
import {GLTFLoader} from "three/examples/jsm/loaders/GLTFLoader.js";
import {MeshoptDecoder} from "three/examples/jsm/libs/meshopt_decoder.module.js";
import {indexMill} from "../src/model/mill.ts";
import {makeProbe} from "../src/model/probe.ts";
import {Rig} from "../src/model/rig.ts";
import {TourCamera} from "../src/tour/tour-camera.ts";
import {BakedLighting} from "../src/render/baked.ts";
import {headingToYaw} from "../src/drive/drive.ts";
import {START_HEADING_DEG} from "../src/config.ts";
import {openingWitnesses} from "../../tools/perf/opening-witnesses.mjs";

const [dist,trackId,deltaArg,out]=process.argv.slice(2);
if(!out || !Number.isFinite(Number(deltaArg)))throw new Error("Expected DIST TRACK HEIGHT_DELTA_IN_METRES OUTPUT_JSON");
const json=p=>JSON.parse(readFileSync(p,"utf8"));
const raw=readFileSync(join(dist,"models/mill-grey.glb"));
globalThis.self??=globalThis;
const root=(await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length),"")).scene;
const mill=indexMill(root,"glb"), rig=new Rig(mill,json(new URL("../../spec/drive.json",import.meta.url)));
rig.drive.capYaw=rig.drive.targetCapYaw=headingToYaw(START_HEADING_DEG);rig.apply();root.updateMatrixWorld(true);
const probe=makeProbe(mill), tracks=json(join(dist,"models/mill-grey.tracks.json"));
const track=tracks.tracks.find(t=>t.id===trackId);
if(!track || track.look.mode!=="target")throw new Error("Expected an installed target rail");
const areas=Object.values(json(join(dist,"bake/index.json")).areas).map(a=>{
  const m=json(join(dist,a.manifest));
  const box=p=>new Box3(new Vector3(...p.bounds_min),new Vector3(...p.bounds_max)).expandByScalar(.5);
  const bounds=box(m.probes);
  for(const p of m.extra_probes??[])if(p.owns_bounds)bounds.union(box(p));
  const s=bounds.getSize(new Vector3());
  return {id:m.area,bounds,volume:s.x*s.y*s.z};
});
// The production selector uses its prepared area bounds. This control only needs those bounds and volumes.
const baked=Object.assign(Object.create(BakedLighting.prototype),{areas});
const cases=[];
for(const offset of [0,Number(deltaArg)]) {
  const t=structuredClone(track);
  for(const p of t.points)p[1]+=offset;
  t.look.target[1]+=offset;
  const tour=new TourCamera([t],{cap:()=>rig.capFrame()},(a,b)=>probe.blocked(a,b));
  tour.setTrack(t.id,{instant:true});
  const witnesses=openingWitnesses({tour,probe,baked:()=>baked,indoorsAt:p=>{
    // With each sampled eye inside a known bake, areaFor resolves before reaching its indoors fallback.
    if(!areas.some(a=>a.bounds.containsPoint(p)))throw new Error("Eye outside bake bounds");
    return true;
  }});
  cases.push({offset,witnesses});
}
writeFileSync(out,JSON.stringify({model:tracks.sha256,track:trackId,cases},null,2)+"\n");
console.log(JSON.stringify(cases));
