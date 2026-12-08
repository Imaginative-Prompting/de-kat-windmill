// Read the actual distorted reflection coordinate, then intersect the meshes eligible for
// that pass. Use the same frozen eye/drive as opening-proof. No network clock runs here.
import { mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { quietBrowser } from "../../channel.mjs";
import { openingServer } from "../../../app/tools/opening-server.mjs";
const [dist,out]=process.argv.slice(2).map(p=>resolve(p));
mkdirSync(out,{recursive:true});
const server=await openingServer(dist,{"/__trace/three.core.js":resolve("app/node_modules/three/build/three.core.js")});
const browser=await (await quietBrowser()).webkit.launch();
async function sample({id,early}) {
  const {Raycaster,Vector2}=await import("/__trace/three.core.js");
  const W=early?window.__millOpening.scene:window.__windmill;
  const {renderer:r,camera,scene}=W.view;
  if(early)W.sample({yaw:0,pitch:0,rail:0});
  else {
    W.pose({sailDeg:0,capYawDeg:-101});W.wind.time.value=0;W.setTrack(id,true);
    const t=W.tour;t.idleSeconds=1e9;t.idle=0;t.s.set(t.track.start*t.length);t.yaw.set(0);t.pitch.set(0);t.fov.set(t.track.fovDefault??t.track.fov[1]);
    W.highlighter.clear();
  }
  const frame=()=>new Promise(ok=>requestAnimationFrame(ok));
  for(let i=0;i<36;i++)await frame();
  if(!early){W.eye?.()?.snap();if(W.outdoor?.auto)W.outdoor.apply(W.outdoor.target);}
  const gl=r.getContext(), meshes=[], waters=new Set(), patches=[];
  scene.traverseVisible(o=>{
    if(!o.isMesh)return;
    meshes.push(o);
    for(const m of [].concat(o.material))if(m?.defines?.LIB_WATER!==undefined)waters.add(m);
  });
  const points=id==="water"?[[584,1928],[592,1936],[600,1944]]:[[912,2160],[904,2152],[920,2168],[176,1108],[355,1230],[230,936]];
  function hits(cam,ndc,mirror) {
    const ray=new Raycaster();
    ray.layers.mask=cam.layers.mask;
    // Mirror.render clips z obliquely at water level. Its x/y projective
    // coordinates are the main lens; Raycaster unprojects at a fixed clip z
    // that can be behind this virtual eye. Use the unclipped lens for the ray.
    const lens=mirror?cam.clone(false):cam;
    if(mirror)lens.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    ray.setFromCamera(new Vector2(...ndc),lens);
    const found=[];
    for(const h of ray.intersectObjects(meshes,false)){
      if(mirror && h.point.y < (cam.position.y + camera.position.y)/2 - 0.01) continue;
      const obj=h.object,m=Array.isArray(obj.material)?obj.material[h.face?.materialIndex??0]:obj.material;
      if(!m?.visible || found.some(e=>e.name===m.name && Math.abs(e.distance-h.distance)<0.0005))continue;
      const base=m.u?.tBase?.value;
      let part=obj;
      while(part && !/^(unit|part):/.test(part.name) && !part.userData?.name?.startsWith?.("part:"))part=part.parent;
      found.push({name:m.name,part:part?.name,object:obj.name,uv:h.uv?.toArray(),uv1:h.uv1?.toArray(),point:h.point.toArray(),
        distance:h.distance,face:h.faceIndex,transparent:m.transparent,side:m.side,defines:Object.keys(m.defines??{}),
        base:base?{url:base.userData.sourceUrl,width:base.image?.width,height:base.image?.height}:null,
        lightmap:m.lightMap?.image?.width});
      if(found.length===6)break;
    }
    return found;
  }
  const direct=points.map(([x,y])=>hits(camera,[2*x/1170-1,1-2*y/2532],false));
  let reflected=[];
  if(id==="water"){
    if(!waters.size)throw Error("Missing water shader");
    for(const m of waters){
      const compile=m.onBeforeCompile,key=m.customProgramCacheKey;
      patches.push(()=>{m.onBeforeCompile=compile;m.customProgramCacheKey=key;m.needsUpdate=true;});
      m.customProgramCacheKey=()=>key.call(m)+"-reflection-uv-readback";
      m.onBeforeCompile=function(sh,renderer){
        compile.call(this,sh,renderer);
        const original="vec3 refl = texture2DProj( tMirror, mc ).rgb;";
        if(!sh.fragmentShader.includes(original))throw Error("Water shader lost its projection");
        sh.fragmentShader=sh.fragmentShader.replace(original,`
          vec2 encoded = floor(clamp(mc.xy/mc.w,0.0,1.0)*4095.0+0.5);
          gl_FragColor=vec4(floor(encoded.x/16.0),floor(encoded.y/16.0),16.0*mod(encoded.x,16.0)+mod(encoded.y,16.0),255.0)/255.0;
          return;
          ${original}`);
      };
      m.needsUpdate=true;
    }
    const render=r.render;let mirrorCamera;
    try{
      reflected=await new Promise((ok,fail)=>{
        const timeout=setTimeout(()=>fail(Error("No reflected camera draw within 10 s")),10000);
        r.render=function(sc,c){
          if(r.getRenderTarget() && c.layers.mask===4)mirrorCamera=c;
          const result=render.call(this,sc,c);
          if(c!==camera || r.getRenderTarget() || !mirrorCamera)return result;
          r.render=render;clearTimeout(timeout);
          ok(points.map(([x,y])=>{
            const bytes=new Uint8Array(4);
            gl.readPixels(Math.floor(x*gl.drawingBufferWidth/1170),gl.drawingBufferHeight-1-Math.floor(y*gl.drawingBufferHeight/2532),1,1,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
            const uv=[(bytes[0]*16+(bytes[2]>>4))/4095,(bytes[1]*16+(bytes[2]&15))/4095];
            return {uv,hits:hits(mirrorCamera,uv.map(s=>s*2-1),true)};
          }));return result;
        };
      });
    }finally{r.render=render;for(const restore of patches)restore();}
  }
  return {id,points,direct,reflected,camera:camera.position.toArray(),angles:W.rig?.readAngles?.()??null,capRestYaw:W.rig?.drive.capRestYaw};
}
try{
  for(const id of ["water","runners-open"]){
    const page=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
    await page.addInitScript(()=>{
      // Keep the real opening and final renderers alive for one-factor tests.
      for(const name of ["mill-streaming","mill-refined"])
        window.addEventListener(name,e=>{e.stopImmediatePropagation();if(name==="mill-refined")window.__traceRefined=true;},{capture:true});
    });
    let release;
    const held=new Promise(ok=>{release=ok;});
    try {
      await page.route("**/models/mill-grey.glb", async route=>{await held;await route.continue();});
      await page.goto("http://127.0.0.1:"+server.address().port+"/?track="+id+"&rpm=0&sim=off&sound=off");
      await page.waitForFunction(()=>window.__millOpening?.active,null,{timeout:45000});
      const first=await page.evaluate(sample,{id,early:true});
      release();
      await page.waitForFunction(()=>window.__traceRefined && window.__windmill?.loading.allReady(),null,{timeout:180000});
      const final=await page.evaluate(sample,{id,early:false});
      writeFileSync(join(out,id+"-surface.json"),JSON.stringify({first,final},null,2)+"\n");
      const modes=id==="water"?["baseline","mirror-base","water-normal","all-materials"]:["baseline","runner-base-256","runner-base-512","runner-base","lightmap","all-materials"];
      for(const mode of modes){
        const result=await page.evaluate(({mode})=>{
          const o=window.__millOpening.scene,w=window.__windmill, sources=new Map(),saved=new Map(),changed=[],owned=[];
          w.view.scene.traverse(obj=>{for(const m of [].concat(obj.material??[]))if(m.u)sources.set(m.name,m);});
          o.view.scene.traverseVisible(obj=>{
            for(const m of [].concat(obj.material??[])){
              const full=sources.get(m.name);
              if(!full?.u)continue;
              if(mode==="lightmap" && m.lightMap && full.lightMap && !saved.has(m)){
                saved.set(m,m.lightMap);m.lightMap=full.lightMap;changed.push(m.name);continue;
              }
              let slots=[];
              if(mode.startsWith("runner-base") && m.name.includes("runner-projected/runner-s-"))slots=["tBase"];
              if(mode==="mirror-base" && obj.layers.isEnabled(2))slots=["tBase"];
              if(mode==="water-normal" && m.defines.LIB_WATER!==undefined)slots=["tNormal"];
              if(mode==="all-materials")slots=["tBase","tNormal","tOrm","tDetailMap","tReedPhoto"];
              for(const slot of slots){
                const uniform=m.u[slot],tex=full.u[slot]?.value;
                if(!uniform || !tex || saved.has(uniform))continue;
                let replacement=tex;
                if(/^runner-base-[0-9]+$/.test(mode)){
                  const max=Number(mode.slice("runner-base-".length));
                  const levels=tex.mipmaps.filter(l=>Math.max(l.width,l.height)<=max);
                  if(!levels.length)throw Error("No canonical mip tail available");
                  replacement=new tex.constructor(levels,levels[0].width,levels[0].height,tex.format,tex.type);
                  for(const key of ["colorSpace","minFilter","magFilter","wrapS","wrapT","flipY","anisotropy","channel"])replacement[key]=tex[key];
                  replacement.needsUpdate=true;owned.push(replacement);
                }
                saved.set(uniform,uniform.value);uniform.value=replacement;changed.push(m.name+"/"+slot);
              }
            }
          });
          try{
            o.sample({yaw:0,pitch:0,rail:0});
            const gl=o.view.renderer.getContext(),width=gl.drawingBufferWidth,height=gl.drawingBufferHeight;
            const bytes=new Uint8Array(width*height*4);
            gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
            const c=document.createElement("canvas");c.width=width;c.height=height;
            const ctx=c.getContext("2d"),im=ctx.createImageData(width,height),stride=width*4;
            for(let y=0;y<height;y++)im.data.set(bytes.subarray(y*stride,(y+1)*stride),(height-y-1)*stride);
            ctx.putImageData(im,0,0);return {changed,png:c.toDataURL().split(",")[1]};
          }finally{for(const [target,old] of saved){if(target.isMaterial)target.lightMap=old;else target.value=old;}for(const t of owned)t.dispose();}
        },{mode});
        writeFileSync(join(out,id+"-"+mode+".png"),Buffer.from(result.png,"base64"));
        writeFileSync(join(out,id+"-"+mode+".json"),JSON.stringify(result.changed)+"\n");
      }
    } finally {release();await page.close();}
  }
} finally {await browser.close();await new Promise(ok=>server.close(ok));}
