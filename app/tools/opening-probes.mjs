// Grid selection uses the same spherical and mirror rays as the opening geometry.
// Lightmapped copies do not use probe irradiance. Moving draws need their whole sweep.
import { Box3, Matrix4, Vector3 } from "three";

import { probeNormalOffset, probeOuterFade } from "../src/render/probe-atlas.ts";

export function openingProbeCoverage(grids, movers, fixedCap) {
  const boxes=grids.map(grid=>new Box3(new Vector3(...grid.min),new Vector3(...grid.max))
    .expandByScalar(probeOuterFade + probeNormalOffset)); // shader's outer blend distance and normal offset
  const covered=grids.map(()=>false);
  const pointBox=new Box3(), margin=new Vector3();
  function hit(point,radius){
    margin.setScalar(radius);
    pointBox.min.copy(point).sub(margin);
    pointBox.max.copy(point).add(margin);
    boxes.forEach((box,i)=>{if(!covered[i] && box.intersectsBox(pointBox))covered[i]=true;});
  }
  function animated(mesh) {
    mesh.geometry.computeBoundingBox();
    const bounds=mesh.geometry.boundingBox.clone();
    // Keep the final swept box in its pivot's coordinates; world-aligning it
    // first would put a tilted sail disc inside rooms it can never reach.
    const moving=[];
    for(let node=mesh;node;node=node.parent)if(movers.has(node) && node!==fixedCap)moving.push(node);
    if(!moving.length)return; // the rig holds cap heading during the opening
    const outer=moving.at(-1);
    let lift=0;
    for(let node=mesh;node;node=node.parent){
      if(moving.includes(node)){
        if(/^part:chisel-/.test(node.userData.name ?? node.name)){
          lift+=Math.max(Math.abs(node.userData.cam_radius_m??0),Math.abs(node.userData.lift_m??0.4));
        }else{
          const radius=Math.hypot(Math.max(Math.abs(bounds.min.x),Math.abs(bounds.max.x)),
            Math.max(Math.abs(bounds.min.z),Math.abs(bounds.max.z)));
          bounds.min.x=bounds.min.z=-radius;
          bounds.max.x=bounds.max.z=radius;
        }
      }
      if(node===outer)break;
      bounds.applyMatrix4(node.matrix);
    }
    const inverse=new Matrix4().copy(outer.matrixWorld).invert();
    boxes.forEach((box,i)=>{
      if(covered[i])return;
      const test=box.clone();
      test.min.y-=lift;test.max.y+=lift;
      if(test.applyMatrix4(inverse).intersectsBox(bounds))covered[i]=true;
    });
  }
  return {hit,animated,names:()=>grids.filter((_,i)=>covered[i]).map(g=>g.name)};
}

// Copy whole z slabs, including every SH padding slice and repeated edge texel.
// The shader indexes packed arrays by priority, so preserve their original order.
export function selectOpeningProbes(atlas, bytes, shared, names) {
  const {size:[w,h,d],grids}=atlas, stride=w*h*8;
  if(bytes.length!==stride*d || !grids.length || shared.uLibProbeN!==grids.length)
    throw Error("Invalid packed opening probes");
  if(!names)return {packedProbes:{size:atlas.size,grids},bytes,shared};
  const selected=new Set(names);
  if([...selected].some(name=>!grids.some(g=>g.name===name)))throw Error("Opening refers to an unknown probe grid");
  if(!selected.size)selected.add(grids[0].name); // renderer's complete-lighting witness
  const keep=[], chunks=[], indices=[];
  let originalZ=0,z=0;
  for(const [i,g] of grids.entries()){
    const depth=7*(g.res[2]+2);
    if(g.z0!==originalZ || depth<1 || g.z0+depth>d)throw Error("Invalid probe grid slab "+g.name);
    originalZ+=depth;
    if(!selected.has(g.name))continue;
    keep.push({...g,z0:z});indices.push(i);
    chunks.push(bytes.subarray(g.z0*stride,(g.z0+depth)*stride));z+=depth;
  }
  if(originalZ!==d)throw Error("Probe slabs do not span atlas");
  const size=[w,h,z], uniforms={...shared,uLibProbeN:keep.length,uLibProbeAtlas:size};
  for(const k of ["Min","Max","Res","Owns","Z0"]){
    const name="uLibProbe"+k;
    if(!Array.isArray(shared[name]) || shared[name].length<grids.length)throw Error("Missing probe uniforms "+name);
    uniforms[name]=shared[name].map((_,i)=>i<keep.length ? (k==="Z0"?keep[i].z0:shared[name][indices[i]]) :
      (k==="Res"?[1,1,1]:k==="Min"||k==="Max"?[0,0,0]:0));
  }
  return {packedProbes:{size,grids:keep},bytes:Buffer.concat(chunks),shared:uniforms};
}
