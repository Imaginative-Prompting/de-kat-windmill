// The first frame samples full-resolution native blocks in the fitted opening
// and complete coarser mips in every other direction. Both live in one texture.
import {ShaderChunk} from "three";
import {applyBlockRuns} from "../../tools/opening-native-view.mjs";

export function openingLightmap(plan,packetURL,format) {
  if(!plan)return null;
  if(plan.rows.length!==32 || !format || !packetURL)throw Error("Missing opening lightmap data");
  const uniforms={
    uOpeningLightTiles:{value:Uint32Array.from(plan.rows)},
    uOpeningLightMix:{value:0},
    uOpeningCoarseLod:{value:Math.log2(format.width/plan.coarseWidth)}
  };
  let startTime=null,elapsed=0;
  function bind(material) {
    const compile=material.onBeforeCompile;
    material.onBeforeCompile=(shader,r)=>{
      compile.call(material,shader,r);
      Object.assign(shader.uniforms,uniforms);
      const chunk=ShaderChunk.lights_fragment_maps.replace("vec3 lightMapIrradiance =", `
        ivec2 lightCell=clamp(ivec2(floor(vLightMapUv*32.0)),ivec2(0),ivec2(31));
        uint row=uOpeningLightTiles[lightCell.y/4][lightCell.y%4];
        vec2 pixels=vLightMapUv*vec2(textureSize(lightMap,0));
        float lod=log2(max(1e-6,max(length(dFdx(pixels)),length(dFdy(pixels)))));
        if(((row >> uint(lightCell.x)) & 1u)==0u && uOpeningLightMix<1.0){
          vec4 coarse=textureLod(lightMap,vLightMapUv,max(lod,uOpeningCoarseLod));
          lightMapTexel=mix(coarse,lightMapTexel,uOpeningLightMix);
        }
        vec3 lightMapIrradiance =`);
      shader.fragmentShader=shader.fragmentShader.replace("#include <common>",`#include <common>
        uniform highp uvec4 uOpeningLightTiles[8];
        uniform float uOpeningLightMix;
        uniform float uOpeningCoarseLod;`).replace("#include <lights_fragment_maps>",chunk);
    };
    const key=material.customProgramCacheKey.bind(material);
    material.customProgramCacheKey=()=>key()+"-opening-lightmap";
  }
  async function complete(texture,signal){
    const url=new URL(plan.path,new URL(packetURL,location.href));
    const response=await fetch(url,{signal});
    if(!response.ok)throw Error("Room lightmap response "+response.status);
    const bytes=await response.arrayBuffer();
    if(globalThis.crypto?.subtle){
      const digest=await crypto.subtle.digest("SHA-256",bytes);
      if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("")!==plan.sha256)
        throw Error("Room lightmap digest mismatch");
    }
    if(signal.aborted)return;
    for(const level of plan.levels){
      const target=texture.mipmaps[level.mip];
      if(target.width!==level.width || target.height!==level.height)throw Error("Wrong room lightmap level");
      applyBlockRuns(target.data,bytes,level,format.blockBytes);
    }
    texture.needsUpdate=true;
    startTime=performance.now();
  }
  function step(now){
    if(startTime===null || uniforms.uOpeningLightMix.value===1)return;
    elapsed+=Math.min(1000/30,Math.max(0,now-startTime));
    startTime=now;
    uniforms.uOpeningLightMix.value=Math.min(1,elapsed/1500);
  }
  return {bind,complete,step};
}
