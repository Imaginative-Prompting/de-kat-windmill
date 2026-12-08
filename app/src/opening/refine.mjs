// Both renderers use the very same KTX2 mip chain. Once a canonical texture arrives,
// bind it at the opening's mip, then continuously lower its minimum LOD to full detail (render/mip-ramp.ts).
import { mipRamps } from "../render/mip-ramp.ts";

export function refinement(renderer, materials) {
  const sources=new Map(), installed=new Set(), ramps=mipRamps(renderer);
  const slots=["tBase","tOrm","tNormal","tDetailMap","tDust","tReedPhoto"];
  let scene, scannedAt=-Infinity, sinceScan=0, previous;
  function step(now) {
    if(!scene)return;
    if(now-scannedAt>400){
      scene.traverse(o=>{
        for(const m of [o.material].flat()) if(m?.u && materials.has(m.name))sources.set(m.name,m);
      });
      scannedAt=now;sinceScan=0;
    }
    // A full-resolution upload can cost a frame on a phone. Split uploads over frames.
    let uploaded=0;
    function upgrade(old,full) {
      if(!old?.isCompressedTexture || !full?.isCompressedTexture || full===old || !full.mipmaps.length)return old;
      if(full.userData.lent)return old; // this view's own map, out on loan to the app
      if(installed.has(full))return full;
      if(uploaded>=2 || full.image.width<old.image.width || full.image.height<old.image.height)return old;
      renderer.initTexture(full);
      if(!renderer.properties.get(full).__webglTexture)return old;
      installed.add(full);
      ramps.add(full,old.image.width,Math.max(.75,.3*Math.log2(full.image.width/old.image.width)));
      uploaded++;
      return full;
    }
    if(sinceScan<sources.size){
      for(const [name,src] of [...sources].slice(sinceScan)){
        const m=materials.get(name);
        for(const slot of slots)if(m.u[slot] && src.u[slot]?.value)m.u[slot].value=upgrade(m.u[slot].value,src.u[slot].value);
        if(m.lightMap && src.lightMap && !m.lightMap.userData.openingRoom)m.lightMap=upgrade(m.lightMap,src.lightMap);
        if(uploaded>=2)break;
        sinceScan++;
      }
    }
    ramps.step(previous===undefined?0:(now-previous)/1000);
    previous=now;
  }
  return {attach(s){scene=s;},step,get installed(){return installed.size;}};
}
