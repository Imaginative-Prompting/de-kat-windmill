import { Vector3 } from "three";
import { LightProbeGridWebGL } from "three/examples/jsm/lighting/LightProbeGridWebGL.js";
import { packedProbeAtlas, probeAtlas } from "../render/probe-atlas.ts";

export function installLegacyProbes(view, probes, member) {
  for(const p0 of probes) {
    if(p0.member){
      const grid=new LightProbeGridWebGL(...p0.size,...p0.resolution);
      grid.name=p0.name;grid.priority=p0.priority;grid.intensity=p0.intensity;
      grid.position.fromArray(p0.position);grid.updateBoundingBox();
      grid.texture=packedProbeAtlas(new Uint16Array(member(p0.member)),...p0.shape);
      view.scene.add(grid);
      continue;
    }
    const {grid:p,priority}=p0;
    const lo=new Vector3(...p.bounds_min), hi=new Vector3(...p.bounds_max), span=hi.clone().sub(lo);
    const grid=new LightProbeGridWebGL(span.x,span.y,span.z,...p.resolution);
    grid.position.copy(lo).add(hi).multiplyScalar(.5);grid.updateBoundingBox();
    grid.texture=probeAtlas(p);grid.priority=priority;view.scene.add(grid);
  }
}
