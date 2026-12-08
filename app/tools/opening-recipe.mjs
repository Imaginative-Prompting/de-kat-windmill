// Record the canonical shader settings and the material of each original drawable at this opening.
export function openingRecipe(W) {
  const materials={}, live={}, bake={}, shared={}, sampling={};
  function value(x) {
    if (typeof x==="number" || typeof x==="boolean") return x;
    if (Array.isArray(x)) return x.map(value);
    if (x && !x.isTexture && typeof x.toArray==="function") return x.toArray();
  }
  const globals=new Set();
  function describe(m) {
    if (!m.u || !m.args || materials[m.name]) return;
    const [lib,variant,...args]=m.args;
    const params={};
    for (const [name,uniform] of Object.entries(m.u)) {
      if (name.startsWith("u")) params[name]=value(uniform.value);
    }
    const shader={uniforms:{},vertexShader:"",fragmentShader:""};
    m.onBeforeCompile(shader,W.view.renderer);
    for(const [key,uniform] of Object.entries(shader.uniforms)) {
      if (key.startsWith("u") && !(key in m.u) && !globals.has(key)) {
        shared[key]=value(uniform.value);globals.add(key);
      }
    }
    const card=variant.maps.phone??variant.maps["1k"]??{};
    const actual={};
    for(const [kind,key] of [["basecolor","tBase"],["normal","tNormal"],["orm","tOrm"],["detail","tDetailMap"],["reed","tReedPhoto"],["dust","tDust"],["light","lightMap"]]){
      const tex=key==="lightMap"?m.lightMap:shader.uniforms[key]?.value;
      if(!tex?.userData.sourceUrl)continue;
      const url=tex.userData.sourceUrl.replace(/^\//,"");
      actual[kind]=url;
      sampling[url]=Object.fromEntries(["colorSpace","wrapS","wrapT","anisotropy","minFilter","magFilter","flipY","channel"].map(k=>[k,tex[k]]));
    }
    if(m.defines?.LIB_REED!==undefined && (!actual.reed || !m.u.tReedSurface.value || !m.u.uReedPhotoReady.value))
      throw Error("Incomplete settled reed material: "+m.name);
    if(variant.boarding){
      // Capture the canonical mesh's measured top and pitch before the opening
      // geometry is quantized or cropped. The renderer restores this Vector2.
      const courses=params.uBoardCourses;
      if(m.defines?.LIB_STAGE_BOARD===undefined || !Array.isArray(courses) || courses.length!==2 ||
         !courses.every(Number.isFinite) || courses[1]<=0 || !actual.basecolor || !actual.orm)
        throw Error("Incomplete settled boarding material: "+m.name);
    }
    for(const [kind,url] of Object.entries(card)){
      if(actual[kind] && actual[kind]!==url)throw new Error("Settled texture differs from catalog: "+m.name+" "+kind);
    }
    materials[m.name]={lib:{scale_m:lib.scale_m,normal_strength:lib.normal_strength,roughness:lib.roughness,metallic:lib.metallic,double_sided:lib.double_sided},
      variant:{color:variant.color,alpha:variant.alpha,alpha_cutoff:variant.alpha_cutoff,boarding:variant.boarding,
        roughness:variant.roughness,orm_height_mm:variant.orm_height_mm,faceTileM:variant.faceTileM,plankGrain:variant.plankGrain,plankSizeM:variant.plankSizeM,
        clearcoat:variant.clearcoat,clearcoatRoughness:variant.clearcoatRoughness,clearcoatIor:variant.clearcoatIor},args,params,defines:m.defines,
      pick:m.userData.library,actual,maps:{basecolor:card.basecolor,normal:card.normal,orm:card.orm},detail:variant.detail,
      lightMapIntensity:m.lightMapIntensity,side:m.side,opacity:m.opacity,alphaTest:m.alphaTest,transparent:m.transparent,depthWrite:m.depthWrite};
  }
  W.view.scene.traverse(o=>{
    const m=o.material;
    if(!o.isMesh || !m?.u) return;
    describe(m);
    if(Number.isInteger(o.userData.meshIndex)) live[o.userData.meshIndex]=m.name;
    if(o.userData.area===W.baked().status.active && Number.isInteger(o.userData.copyIndex)) {
      bake[o.userData.copyIndex]={material:m.name,matrix:o.matrixWorld.toArray()};
    }
  });
  // A canonical batch may span a window and its reveal. Use what actually
  // draws into the water target, including static copies and batch remainders.
  const mirrorLive=new Set(),mirrorBake=new Set();
  W.view.scene.traverseVisible(o=>{
    if(!o.isMesh || !o.layers.isEnabled(2) || ![].concat(o.material).some(m=>m?.visible))return;
    for(const mesh of o.userData.members??[o]){
      if(mesh.userData.area===W.baked().status.active && Number.isInteger(mesh.userData.copyIndex))
        mirrorBake.add(mesh.userData.copyIndex);
      else if(Number.isInteger(mesh.userData.meshIndex))mirrorLive.add(mesh.userData.meshIndex);
    }
  });
  // The bake attaches the active room volumes beneath the scene root. Record
  // the actual half-float textures, including pads and the renderer’s priority order.
  function atlasData(texture) {
    const data=texture?.image?.data;
    if(!(data instanceof Uint16Array))throw Error("Missing half-float probe atlas");
    const bytes=new Uint8Array(data.buffer,data.byteOffset,data.byteLength);
    let encoded="";
    for(let i=0;i<bytes.length;i+=16384)encoded+=String.fromCharCode(...bytes.subarray(i,i+16384));
    return btoa(encoded);
  }
  const lighting=W.baked(), active=lighting.areas.find(a=>a.id===lighting.status.active)?.probes;
  const packedProbes=active?.texture ? {size:active.size,grids:active.grids,data:atlasData(active.texture)} : undefined;
  const probeAtlases=[];
  W.view.scene.traverseVisible(g=>{
    if(!g.isLightProbeGrid) return;
    const image=g.texture?.image;
    if(!(image?.data instanceof Uint16Array))throw Error("Missing half-float probe atlas "+g.name);
    probeAtlases.push({name:g.name,priority:g.priority,intensity:g.intensity,
      position:g.getWorldPosition(g.position.clone()).toArray(),size:[g.width,g.height,g.depth],
      resolution:g.resolution.toArray(),shape:[image.width,image.height,image.depth],data:atlasData(g.texture)});
  });
  if(!probeAtlases.length && !packedProbes?.grids.length)throw Error("No active probe volumes in canonical opening");
  return {materials,live,bake,reflected:{live:[...mirrorLive],bake:[...mirrorBake]},shared,sampling,probeAtlases,packedProbes,indoors:W.view.scene.getObjectByName("light-shafts")?.visible,area:lighting.status.active,shell:W.visible.shell(),skyGain:W.outdoor.current,
    eye:W.view.camera.position.toArray(),quaternion:W.view.camera.quaternion.toArray(),fov:W.view.camera.fov,
    activeGrids:(packedProbes?.grids??probeAtlases).map(g=>g.name)};
}
