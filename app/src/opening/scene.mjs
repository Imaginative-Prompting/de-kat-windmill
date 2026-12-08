// Render one complete, model-keyed opening. The canonical geometry, material shaders,
// drive rig, camera track, HDR, probes, wind and planar reflection are shared with the app.
import { Box3, ClampToEdgeWrapping, CompressedTexture, Group, LinearFilter, LinearMipmapLinearFilter,
  Matrix4, RepeatWrapping, SRGBColorSpace, UnsignedByteType, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import driveSpec from "../../../spec/drive.json";
import { indexMill, nodeName } from "../model/mill-index.ts";
import { Rig } from "../model/rig.ts";
import { Swings } from "../model/swings.ts";
import { headingToYaw } from "../drive/drive.ts";
import { START_HEADING_DEG, START_RPM } from "../config.ts";
import { createView } from "../render/scene.ts";
import { FILMED_MIRROR_LIFT, FILMED_SKY_LIGHT, Sky } from "../render/sky.ts";
import { follower } from "./follow.mjs";
import { installLighting } from "../render/environment.ts";
import { packedProbeAtlas } from "../render/probe-atlas.ts";
import { NOT_CARRIED } from "./flags.mjs";
import { Mirror, REFLECT_LAYER } from "../render/mirror.ts";
import { SailCloth } from "../render/cloth.ts";
import { fullCloth } from "../sim/sails.ts";
import { Triplanar, libraryMirror, libraryWind } from "../render/library-shader.ts";
import { TourCamera } from "../tour/tour-camera.ts";
import { LightShafts } from "../render/shafts.ts";
import { reedSurface } from "../render/reed-surface.ts";
import { courseLod } from "../render/reed-courses.ts";
import { modelThatch } from "../render/thatch.ts";
import { sourcePrimitive } from "./primitive.mjs";
import { nativeMipmaps } from "../../tools/opening-native-view.mjs";

function owner(mesh, prefix) {
  for (let n=mesh;n;n=n.parent) if (nodeName(n).startsWith(prefix)) return nodeName(n).slice(prefix.length).split("|")[0];
  return "";
}
function setUniform(uniform,value) {
  if(!uniform || value===undefined || value===null)return;
  if(Array.isArray(value) && uniform.value?.fromArray) uniform.value.fromArray(value);
  else if(Array.isArray(value) && Array.isArray(uniform.value)){
    uniform.value=value.map((item,i)=>Array.isArray(item) && uniform.value[i]?.clone
      ? uniform.value[i].clone().fromArray(item) : item);
  }
  else uniform.value=value;
}
export async function openPacket(canvas,bytes,options={}) {
  performance.mark("opening:packet");
  const start=new DataView(bytes).getUint32(0,true);
  const meta=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,4,start)));
  const member=name=>{
    const [offset,size]=meta.ranges[name], begin=4+start+offset;
    if(size<1 || offset<0 || begin+size>bytes.byteLength) throw new Error("Invalid opening member "+name);
    return bytes.slice(begin,begin+size);
  };
  const staticMaterial=meta.faces ? await options.projectedRadiance(meta.faces,member) : null;
  performance.mark("opening:header");
  const view=createView(canvas, false), renderer=view.renderer;
  if(options.model && (meta.modelSha256!==options.model || meta.track.id!==options.track))throw new Error("Opening packet does not match route");
  const source=member("native"), stored=new Map(meta.textures.map(t=>[t.url,t])), textures=new Map();
  const roomLight=meta.lightmapRefinement
    ? (await import("./lightmap.mjs")).openingLightmap(meta.lightmapRefinement,options.packetURL,stored.get(meta.lightmap)) : null;
  function texture(url,role) {
    if(!url) return null;
    if(!stored.has(url))throw Error("Opening is missing a bound texture: "+url);
    if(textures.has(url)) return textures.get(url);
    const file=stored.get(url);
    if(file.format===37808 && !renderer.extensions.has("WEBGL_compressed_texture_astc")) throw new Error("Device needs the canonical Basis texture path");
    const t=new CompressedTexture(nativeMipmaps(file,source),file.width,file.height,file.format,UnsignedByteType);
    if(role==="base" || role==="detail" || role==="light") t.colorSpace=SRGBColorSpace;
    t.minFilter=LinearMipmapLinearFilter;t.magFilter=LinearFilter;
    t.wrapS=role==="light"?ClampToEdgeWrapping:RepeatWrapping;t.wrapT=t.wrapS;
    if(role==="light")t.channel=1;
    else t.anisotropy=4;
    Object.assign(t,file.sampling);
    t.needsUpdate=true;textures.set(url,t);return t;
  }
  performance.mark("opening:environment");
  installLighting(view,true,meta.preset,member("hdr"));
  performance.mark("opening:probes");
  const capturedLighting={};
  const atlas=meta.packedProbes && packedProbeAtlas(new Uint16Array(member("probeAtlas")),...meta.packedProbes.size);
  if(atlas)capturedLighting.tLibProbes={value:atlas};
  if(meta.probes.length) {
    const { installLegacyProbes }=await import("./legacy-probes.mjs");
    installLegacyProbes(view,meta.probes,member);
  }
  const loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  performance.mark("opening:glb");
  const [live,bake]=await Promise.all(["live","bake"].map(kind=>loader.parseAsync(member(kind),"")));
  performance.mark("opening:geometry-ready");
  const mill=indexMill(live.scene,"glb"), rig=new Rig(mill,driveSpec), swings=new Swings(mill);
  // A turning mill has its brake off: the lever up, as the live mill holds it, or the swap would show two levers.
  swings.set("brake-lever",1);
  rig.drive.capYaw=rig.drive.targetCapYaw=headingToYaw(START_HEADING_DEG);
  rig.drive.setTargetRpm(options.rpm??START_RPM);rig.drive.sailRate=rig.drive.targetRpm*2*Math.PI/60;rig.apply();
  new SailCloth(mill.parts).apply(fullCloth);
  const sceneRoot=new Group(), bakedMeshes=new Group(), materials=new Map(), water=[];
  const roofSurfaces=new Map([["thatch",[]],["cap",[]]]);
  sceneRoot.add(live.scene,bakedMeshes);view.scene.add(sceneRoot);
  function material(name) {
    if(materials.has(name))return materials.get(name);
    const p=meta.materials[name],m=new Triplanar(p.lib,p.variant,...p.args);
    m.name=name;m.userData.library=p.pick;m.defines={...p.defines};m.side=p.side;
    m.opacity=p.opacity;m.transparent=p.transparent;m.alphaTest=p.alphaTest;m.depthWrite=p.depthWrite;
    const shader={uniforms:{},vertexShader:"",fragmentShader:""};
    m.onBeforeCompile(shader,renderer);
    if(p.variant.boarding && !shader.uniforms.uBoardCourses)throw Error("Opening requires the board-course shader: "+name);
    if(atlas){
      if(!shader.uniforms.tLibProbes)throw Error("Model requires the packed probe shader");
      for(const key of Object.keys(meta.shared).filter(k=>k.startsWith("uLibProbe") || k.startsWith("uBakeTint") || k==="uOutdoorGain" || k==="uWhiteBalance")){
        if(!capturedLighting[key] && shader.uniforms[key]){
          const initial=shader.uniforms[key].value;
          capturedLighting[key]={value:initial?.clone?.() ?? initial};
          setUniform(capturedLighting[key],meta.shared[key]);
        }
      }
      const compile=m.onBeforeCompile;
      m.onBeforeCompile=(sh,r)=>{compile.call(m,sh,r);Object.assign(sh.uniforms,capturedLighting);};
      Object.assign(shader.uniforms,capturedLighting);
    }
    // Not the flags of maps the packet doesn't carry (flags.mjs): the full app sets each itself once its map is in.
    for(const [key,val] of Object.entries({...meta.shared,...p.params})) if(!NOT_CARRIED.has(key))setUniform(shader.uniforms[key],val);
    // The projection detail shader compares screen coverage with the fitted source
    // atlas. A downsample changes the fetched mip, not that physical detail scale.
    const base=stored.get(p.maps.basecolor);
    if(base?.sourceWidth)m.u.uProjectionMapSize.value.set(base.sourceWidth,base.sourceHeight);
    const card=["BLEND","MASK"].includes(p.variant.alpha);
    for(const [slot,flag,url,role] of [
      ["tBase","uHasBase",p.maps.basecolor,"base"],["tOrm","uHasOrm",p.maps.orm,"orm"],["tNormal","uHasNormal",p.maps.normal,"normal"],
      ["tDetailMap","uHasDetailMap",p.detailUrl,"detail"],["tDust","uHasDust",meta.dust,"base"]
    ]) {
      const t=texture(url,role);
      if(t && !stored.get(url)?.sampling && card && slot!=="tDust" && slot!=="tDetailMap") t.wrapT=ClampToEdgeWrapping;
      if(shader.uniforms[slot]) shader.uniforms[slot].value=t;
      if(shader.uniforms[flag])shader.uniforms[flag].value=t?1:0;
    }
    if(name.includes("+bake:")) {
      m.lightMap=texture(meta.lightmap,"light");m.lightMapIntensity=p.lightMapIntensity;
      if(roomLight){roomLight.bind(m);m.lightMap.userData.openingRoom=true;}
    }
    if(m.defines.LIB_REED!==undefined){
      const photo=texture(p.reedUrl,"base");
      if(!photo)throw Error("Missing the photographed reed atlas");
      m.u.tReedPhoto.value=photo;m.u.uReedPhotoReady.value=1;m.u.tReedSurface.value=reedSurface();
    }
    m.u.uDetail.value=1;m.u.uNormalFade.value=1;m.visible=true;
    materials.set(name,m);return m;
  }
  for(const [kind,gltf] of [["live",live],["bake",bake]]) {
    const draw=[];
    gltf.scene.traverse(o=>{if(o.isMesh)draw.push(o);});
    for(const obj of draw) {
      const part=owner(obj,kind==="live"?"part:":"unit:");
      const key=part+"|"+sourcePrimitive(gltf.parser,obj);
      const assignment=meta.assignment[kind][key];
      if(!assignment){
        // A glTF mesh can be instanced by owners outside the selected opening.
        // Those instances retain their pivots but must never draw the GLB's grey carrier material.
        // Its children can have their own visible assignments on this instance.
        obj.layers.disableAll();continue;
      }
      if(assignment){
        obj.material=assignment.static ? staticMaterial(assignment.side) : material(assignment.name);
        if(assignment.reflects)obj.layers.enable(REFLECT_LAYER);
        if(kind==="bake"){
          bakedMeshes.add(obj);obj.matrix.fromArray(assignment.matrix);
          obj.matrix.decompose(obj.position,obj.quaternion,obj.scale);
        }
      }
      if(part==="water")water.push(obj);
      if(obj.material.defines?.LIB_REED!==undefined)roofSurfaces.get(part)?.push(obj);
    }
  }
  sceneRoot.updateMatrixWorld(true);
  const courses=courseLod(sceneRoot), reedBox=new Box3();
  const roofMeshes=[...roofSurfaces.values()].flat();
  let updateReeds;
  const sky=new Sky();sky.gain.value=meta.skyGain;sky.mesh.layers.enable(REFLECT_LAYER);view.scene.add(sky.mesh);view.scene.background=null;
  const mirror=water.length?new Mirror(water,.25):null;
  // Captured with the city in, the app's filmed sky is its blue-grey, not the HDR's near white (main.ts).
  if(meta.shared.uHasCity){
    sky.level.value.copy(FILMED_SKY_LIGHT);sky.mirrorLevel.value.copy(FILMED_SKY_LIGHT).multiplyScalar(FILMED_MIRROR_LIFT);
    sky.mirrorTarget=mirror?.target??null;
  }
  if(mirror && meta.shell && !meta.canonicalMirror){
    const s=meta.shell;
    Mirror.tag(sceneRoot,new Set(water),{centre:new Vector3(s.cx,0,s.cz),radius:s.r+.35,boxRadius:s.r-.05,topY:s.top},mirror.planeY);
  }
  const shafts=new LightShafts(mill.parts.get("cap")??null);
  view.scene.add(shafts.mesh);shafts.setIndoors(meta.indoors??(meta.area!=="stage-exterior"));shafts.snap();
  const tour=new TourCamera([meta.track],{cap:()=>rig.capFrame()},()=>false);
  tour.aspect=view.camera.aspect;tour.setTrack(meta.track.id,{instant:true});tour.idleSeconds=1e9;
  // The rail before the whole mill is here. A packet holds what its start eye can see: outside, about a metre either
  // way still shows a whole scene; indoors it opens holes (the red room lost its window wall), so the camera stays.
  // Either way the point asked for is remembered, and the app goes there.
  const startS=(meta.track.start??0)*tour.length,loop=meta.track.kind==="loop";
  const reach=(meta.indoors??(meta.area!=="stage-exterior"))?0:1.3;
  const progress=()=>loop?(((tour.s.value/tour.length)%1)+1)%1:Math.min(1,Math.max(0,tour.s.value/tour.length));
  let asked=null;
  let refine;
  let yaw=0,pitch=0,free=0,held=false,follow=null,bound=null,settled=true;
  function attachCanonical(w, makeRefinement) {
    refine=makeRefinement(renderer,materials);
    refine.attach(w.view.scene);
    const moving=new Set([...rig.movers(),...swings.nodes()]),pairs=[];
    for(const [id,part] of mill.parts){
      const src=w.mill.parts.get(id);
      if(src && moving.has(part))pairs.push({id,part,src});
    }
    bound=follower(pairs,rig.drive.sailRate);settled=false;
  }
  const controller=new AbortController();
  const {signal}=controller;
  window.addEventListener("resize",()=>{view.resize();tour.aspect=view.camera.aspect;},{signal});
  function render(dt,elapsed=dt) {
    const now=performance.now();
    if(bound && !held)settled=bound(elapsed);
    else if(!held){rig.update(dt);libraryWind.time.value+=dt;}
    refine?.step(now);
    roomLight?.step(now);
    tour.update(dt);tour.apply(view.camera);view.camera.translateZ(-free);view.camera.rotateY(yaw);view.camera.rotateX(pitch);
    if(follow){
      view.camera.position.copy(follow.view.camera.position);
      view.camera.quaternion.copy(follow.view.camera.quaternion);
      view.camera.fov=follow.view.camera.fov;
      view.camera.updateProjectionMatrix();
    }
    view.camera.updateMatrixWorld(true);sky.follow(view.camera);
    const restoreCourses=courses(view.camera.position,true);
    if(!updateReeds && roofMeshes.some(m=>{
      if(!m.geometry.boundingBox)m.geometry.computeBoundingBox();
      return reedBox.copy(m.geometry.boundingBox).applyMatrix4(m.matrixWorld).distanceToPoint(view.camera.position)<4.5;
    })){
      // The silhouette anchors come from the registered, undressed triangles.
      restoreCourses();updateReeds=modelThatch(mill,roofSurfaces);courses(view.camera.position,true);
    }
    updateReeds?.(view.camera.position,true);
    if(mirror){
      const on=mirror.wanted(view.camera);libraryMirror.on.value=on?1:0;
      if(on) {mirror.render(renderer,view.scene,view.camera);libraryMirror.texture.value=mirror.target.texture;libraryMirror.matrix.value.copy(mirror.textureMatrix);}
    }
    renderer.render(view.scene,view.camera);
    restoreCourses();
  }
  const pointer={id:null,x:0,y:0};
  canvas.addEventListener("pointerdown",e=>{pointer.id=e.pointerId;pointer.x=e.clientX;pointer.y=e.clientY;canvas.setPointerCapture(e.pointerId);},{signal});
  canvas.addEventListener("pointermove",e=>{
    if(e.pointerId!==pointer.id)return;
    const scale=tour.effectiveFov()*Math.PI/180/canvas.clientHeight;
    tour.yaw.set(tour.yaw.value-(e.clientX-pointer.x)*scale);
    tour.pitch.set(Math.max(-Math.PI*.46,Math.min(Math.PI*.46,tour.pitch.value-(e.clientY-pointer.y)*scale)));
    pointer.x=e.clientX;pointer.y=e.clientY;
  },{signal});
  for(const e of ["pointerup","pointercancel"])canvas.addEventListener(e,()=>pointer.id=null,{signal});
  let frame, last=performance.now(),frames=0;
  const tick=now=>{render(Math.min(.1,(now-last)/1000),Math.max(0,(now-last)/1000));last=now;frames++;frame=requestAnimationFrame(tick);};
  performance.mark("opening:draw");
  tick(last);
  performance.mark("opening:submitted");
  return {view,rig,tour,track:meta.track.id,model:meta.modelSha256,get yaw(){return tour.yaw.value;},
    inventory:{materials:materials.size,textures:textures.size,lightmap:textures.has(meta.lightmap),probes:meta.packedProbes?.grids.length??meta.probes.length,
      water:water.length,sails:[...mill.parts.keys()].filter(k=>k.startsWith("sail")).length},
    completeRoom(){return roomLight?.complete(textures.get(meta.lightmap),signal);},
    attachCanonical,followCanonical(w){follow=w;},get settled(){return settled;},
    get progress(){return progress();},get asked(){return asked;},get railMoves(){return reach>0;},
    railTo(u){
      asked=Math.min(1,Math.max(0,u));
      let gap=asked*tour.length-startS;
      if(loop)gap-=Math.round(gap/tour.length)*tour.length;
      tour.s.set(startS+Math.max(-reach,Math.min(reach,gap)));
    },
    // Its normal maps by material slot, copies that outlive this view, for the full app to show until its own arrive.
    get normals(){
      const out=new Map();
      for(const [name,m] of materials){
        const key=name.replace(/^lib:/,"").replace(/\+bake:.*$/,"");
        if(!m.u.uHasNormal.value || out.has(key))continue;
        const copy=m.u.tNormal.value.clone();
        copy.userData.lent=true;out.set(key,copy);
      }
      return out;
    },get refinedMaps(){return refine?.installed ?? 0;},get frames(){return frames;},
    sample(p) {
      // The proof compares with the app at rest (sim off): the brake on.
      held=true;rig.drive.sailAngle=0;rig.drive.sailRate=0;rig.apply();swings.set("brake-lever",0);libraryWind.time.value=0;
      yaw=p.yaw??0;pitch=p.pitch??0;free=p.free??0;tour.s.set((meta.track.start??0)*tour.length+(p.rail??0));
      render(0);
    },stop(){
      cancelAnimationFrame(frame);controller.abort();
      const geometries=new Set(), allMaterials=new Set(), ownedTextures=new Set(textures.values());
      view.scene.traverse(o=>{
        if(o.geometry)geometries.add(o.geometry);
        for(const m of [o.material].flat())if(m)allMaterials.add(m);
        if(o.texture)ownedTextures.add(o.texture);
      });
      for(const item of [...geometries,...allMaterials,...ownedTextures])item.dispose();
      atlas?.dispose();mirror?.target.dispose();renderer.dispose();renderer.forceContextLoss();
    }};
}
