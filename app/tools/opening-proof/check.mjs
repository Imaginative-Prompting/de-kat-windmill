// Freeze a real public opening before its normal refinement, then compare it at
// the identical fitted pose to the settled release and the pinned canonical app.
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { quietBrowser } from "../../../tools/channel.mjs";
import { surfaceMasks } from "../surface-masks.mjs";
import { openingServer } from "../opening-server.mjs";
const args=process.argv.slice(2), [controlPath,testPath,outArg,selection]=args.filter(arg=>!arg.startsWith("--"));
const flag=name=>args.find(arg=>arg.startsWith("--"+name+"="))?.slice(name.length+3);
const catalog=flag("screen-catalog"),refDir=flag("reuse-reference");
const read=p=>JSON.parse(readFileSync(p));
const cached=refDir && read(join(refDir,"report.json"));
if(refDir && (!catalog || args.includes("--around") || !args.includes("--appearance")))throw Error("Reference reuse is limited to the frozen atlas comparison");
const poses=[{name:"forward",yaw:0,pitch:0,rail:0}];
if(args.includes("--around")){
  for(const [name,yaw,pitch,rail] of [["right",90,0,0],["back",180,0,0],["left",-90,0,0],["up",0,80,0],["down",0,-80,0],["rail-1s",0,0,1.3]]){
    poses.push({name,yaw:yaw*Math.PI/180,pitch:pitch*Math.PI/180,rail});
  }
}
const out=resolve(outArg);
const tracks=p=>JSON.parse(readFileSync(join(p,"models/mill-grey.tracks.json")));
const canonical=tracks(controlPath);
if(tracks(testPath).sha256!==canonical.sha256)throw new Error("Different model SHAs");
const aliases={};
let sceneKey;
if(catalog){
  const {tracks,model}=read(catalog);
  if(model!==canonical.sha256)throw Error("Stale atlas comparison catalog");
  aliases["/"]=join(dirname(catalog),"screen.html");
  const {scene}=read(join(dirname(catalog),"screen-inputs.json"));
  sceneKey=scene;
  for(const {url} of Object.values(tracks))aliases["/"+url]=join(dirname(catalog),url.slice("openings/".length));
  if(cached && (cached.scene!==sceneKey || cached.errors.length))throw Error("Different canonical scene for cached frame");
}
const [base,test]=await Promise.all([openingServer(controlPath),openingServer(testPath,aliases)]);
const browser=await (await quietBrowser()).webkit.launch();
const errors=[],rows=[];
const regions={}, seen=new Set();
const definitions=JSON.parse(readFileSync(new URL("../../../spec/surface-regions.json",import.meta.url)));
for(const [camera,entry] of Object.entries(definitions.cameras))for(const [name,spec] of Object.entries(entry.regions)){
  const signature=JSON.stringify(spec);if(seen.has(signature))continue;
  seen.add(signature);regions[camera+"-"+name]=spec;
}
Object.assign(regions,{
  "exterior-thatch":{material:"exterior-projected/thatch-body|ext-reed-thatch"},
  "reedPhoto":{define:"LIB_REED",sampler:"tReedPhoto"},
  "shed-roof":{material:"exterior-projected/shed-roof|red-pantiles"},
  "sailcloth-and-lattice":{material:"ext-sailcloth-brown|sail-lattice-wood"},
  "water":{material:"env-zaan-water"}
});
const opts={viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true};
const url=(server,id)=>`http://127.0.0.1:${server.address().port}/?track=${encodeURIComponent(id)}&rpm=0&sim=off&sound=off`;
async function freeze(page,id,early,pose){
  await page.evaluate(async ({early,id,pose})=>{
    if(early)window.__millOpening.scene.sample(pose);
    else{
      const w=window.__windmill,t=w.tour;
      w.pose({sailDeg:0,capYawDeg:-101});w.wind.time.value=0;w.setTrack(id,true);
      t.idleSeconds=1e9;t.idle=0;t.s.set(t.track.start*t.length+pose.rail);t.yaw.set(0);t.pitch.set(0);
      t.fov.set(t.track.fovDefault??t.track.fov[1]);
      if(!window.__proofPose){
        const apply=t.apply.bind(t);
        t.apply=camera=>{apply(camera);camera.rotateY(window.__proofPose.yaw);camera.rotateX(window.__proofPose.pitch);camera.updateMatrixWorld(true);};
      }
      window.__proofPose=pose;
      w.highlighter.pulse=()=>{};w.highlighter.set=()=>{};w.highlighter.clear();
    }
    for(let n=0;n<36;n++)await new Promise(done=>requestAnimationFrame(done));
    if(!early){
      const w=window.__windmill;
      w.eye?.()?.snap();
      if(w.outdoor?.auto)w.outdoor.apply(w.outdoor.target);
    }
  },{early,id,pose});
}
async function capture(page,path,early,disable=null){
  const shot=await page.evaluate(async ({early,disable})=>{
    const view=(early?window.__millOpening.scene:window.__windmill).view,r=view.renderer;
    const orig=r.render;
    const observed={};
    return new Promise(done=>{
      r.render=function(scene,camera){
        const saved=new Map();
        if(disable){
          const keys={mirror:["uHasMirror"],normal:["uHasNormal"],colour:["uHasBase","uHasBasePrev","uHasDetailMap","uHasDust"],probes:["uLibProbeN"]};
          scene.traverseVisible(obj=>{
            if(!obj.isMesh)return;
            for(const mat of [].concat(obj.material??[])){
              const uniforms=r.properties.get(mat).uniforms;
              if(disable==="lightmap" && mat.lightMap && !saved.has(mat)){
                (observed.lightMapIntensity??=new Set()).add(mat.lightMapIntensity);
                saved.set(mat,mat.lightMapIntensity);mat.lightMapIntensity=0;
              }
              for(const key of keys[disable]??[]){
                const u=uniforms?.[key];
                if(!u || saved.has(u))continue;
                (observed[key]??=new Set()).add(u.value);
                saved.set(u,u.value);u.value=0;
              }
            }
          });
        }
        let result;
        try { result=orig.call(this,scene,camera); }
        finally { for(const [obj,val] of saved){if(obj.isMaterial)obj.lightMapIntensity=val;else obj.value=val;} }
        if(camera!==view.camera || r.getRenderTarget())return result;
        r.render=orig;
        const gl=r.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight,buf=new Uint8Array(w*h*4);
        gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,buf);
        const canvas=document.createElement("canvas");canvas.width=w;canvas.height=h;
        const ctx=canvas.getContext("2d"),im=ctx.createImageData(w,h),stride=w*4;
        for(let y=0;y<h;y++)im.data.set(buf.subarray(y*stride,(y+1)*stride),(h-y-1)*stride);
        ctx.putImageData(im,0,0);
        done({pose:[...camera.position.toArray(),...camera.quaternion.toArray(),camera.fov],png:canvas.toDataURL().split(",")[1],
          observed:Object.fromEntries(Object.entries(observed).map(([k,v])=>[k,[...v]]))});
        return result;
      };
    });
  },{early,disable});
  writeFileSync(path,Buffer.from(shot.png,"base64"));
  if(disable)writeFileSync(path+".json",JSON.stringify(shot.observed)+"\n");
  return shot.pose;
}
try {
  for(const {id} of canonical.tracks.filter(t=>!selection||selection.split(",").includes(t.id))){
    const dir=join(out,id);mkdirSync(dir,{recursive:true});
    const [a,b]=await Promise.all([cached ? null : browser.newPage(opts),browser.newPage(opts)]);
    const repeat=args.includes("--independent-repeat") ? await browser.newPage(opts) : null;
    b.on("console",msg=>{
      if(msg.type()==="error" || /Using the full loader/.test(msg.text()))console.error(id,msg.text().slice(0,800));
    });
    let release;
    const held=new Promise(ok=>{release=ok;});
    for(const page of [a,b,repeat].filter(Boolean))page.on("pageerror",e=>errors.push(id+" "+e.message));
    await b.route("**/models/mill-grey.glb",async route=>{await held;if(!b.isClosed())await route.continue().catch(e=>{if(!cached)throw e;});});
    // Freeze the true first frame, including turns toward its coarse but lit
    // room surfaces, before the separate high-resolution UV tiles arrive.
    await b.route("**/light-*.bin",async route=>{await held;if(!b.isClosed())await route.continue().catch(e=>{if(!cached)throw e;});});
    try{
      await Promise.all([a?.goto(url(base,id)),b.goto(url(test,id)),repeat?.goto(url(base,id))]);
      await b.waitForFunction(()=>window.__millOpening?.active || window.__windmill?.loading?.allReady(),null,{timeout:45000});
      if(!await b.evaluate(()=>window.__millOpening?.active))throw new Error("Public opening fell back: "+id);
      const place=p=>p.name==="forward"?dir:join(dir,p.name);
      const firsts=new Map();
      const controls=args.includes("--explain-blocks") ? (id==="water"?["mirror","normal"]:["colour","probes","lightmap"]) : [];
      for(const pose of poses){
        const d=place(pose);mkdirSync(d,{recursive:true});
        await freeze(b,id,true,pose);
        firsts.set(pose.name,await capture(b,join(d,"first-native.png"),true));
        for(const control of controls)await capture(b,join(d,"first-without-"+control+".png"),true,control);
      }
      if(cached){
        const reference=cached.rows.find(r=>r.id===id && r.pose==="forward");
        if(!reference?.camera || reference.poseError>1e-4 || reference.native.endVsCanonical.p99>3)throw Error("Unverified canonical frame for "+id);
        const poseError=Math.max(...firsts.get("forward").map((v,i)=>Math.abs(v-reference.camera[i])));
        const appearance=JSON.parse(execFileSync("python3",[fileURLToPath(new URL("./appearance.py",import.meta.url)),dir,join(refDir,id)],{encoding:"utf8"}));
        rows.push({id,pose:"forward",model:canonical.sha256,camera:reference.camera,poseError,appearance,reference:join(refDir,id,"final-native.png")});
        console.log(id,"atlas first vs cached final",appearance.passed);
        continue;
      }
      release();
      await Promise.all([a.waitForFunction(()=>window.__windmill?.loading?.allReady(),null,{timeout:180000}),
        repeat?.waitForFunction(()=>window.__windmill?.loading?.allReady(),null,{timeout:180000}),
        b.waitForFunction(()=>!window.__millOpening.active && window.__windmill?.loading?.allReady(),null,{timeout:180000})]);
      for(const pose of poses){
        const d=place(pose), first=firsts.get(pose.name);
        await Promise.all([freeze(a,id,false,pose),freeze(b,id,false,pose),repeat && freeze(repeat,id,false,pose)]);
        const [ref,final]=await Promise.all([capture(a,join(d,"reference-native.png"),false),capture(b,join(d,"final-native.png"),false)]);
        for(const control of controls)await capture(b,join(d,"final-without-"+control+".png"),false,control);
        const repeated=await capture(repeat??a,join(d,"repeat-native.png"),false);
        const diffs=JSON.parse(execFileSync("python3",[fileURLToPath(new URL("./frames.py",import.meta.url)),d],{encoding:"utf8"}));
        const poseError=Math.max(...ref.map((v,i)=>Math.max(Math.abs(v-first[i]),Math.abs(v-final[i]),Math.abs(v-repeated[i]))));
        const withinRepeat=diffs.native.endVsCanonical.max<=diffs.native.canonicalRepeat.max && diffs.native.endVsCanonical.p99<=diffs.native.canonicalRepeat.p99;
        let appearance;
        if(args.includes("--appearance") && pose.name==="forward"){
          const masks=join(d,"masks");mkdirSync(masks,{recursive:true});
          const css=await a.addStyleTag({content:"body > :not(#stage), #stage > :not(#view) { display:none !important; }"});
          await surfaceMasks(a,regions,masks,id);
          await css.evaluate(el=>el.remove());
          appearance=JSON.parse(execFileSync("python3",[fileURLToPath(new URL("./appearance.py",import.meta.url)),d],{encoding:"utf8"}));
        }
        rows.push({id,pose:pose.name,model:canonical.sha256,camera:ref,poseError,withinRepeat,...diffs,appearance});
        console.log(id,pose.name,"first p99",diffs.phone.firstVsFinal.p99,"final p99",diffs.native.endVsCanonical.p99,"pose",poseError.toFixed(6));
      }
    }finally{release();await Promise.all([a?.close(),b.close(),repeat?.close()]);}
  }
  const passed=!errors.length && rows.length>0 && rows.every(r=>(cached || r.native.endVsCanonical.p99<=3) && (!args.includes("--independent-repeat") || r.withinRepeat) && r.poseError<=1e-4 && r.appearance?.passed!==false);
  writeFileSync(join(out,"report.json"),JSON.stringify({passed,scene:sceneKey,rows,errors},null,2)+"\n");
  process.exitCode=passed?0:1;
}finally{await browser.close();base.close();test.close();}
