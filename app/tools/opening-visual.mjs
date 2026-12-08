// Compare an actual opening texture replacement to the canonical WebKit render at the same pose.
// Both sides use the same scene instance, reflection pass, shaders, visibility, lights and motion.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, join } from "node:path";
import { fileURLToPath } from "node:url";
import { quietBrowser } from "../../tools/channel.mjs";
import { openingServer } from "./opening-server.mjs";

const [distArg, trialArg, track, outArg] = process.argv.slice(2);
if (!outArg) throw new Error("Expected DIST NATIVE_DIR TRACK OUT");
const dist=resolve(distArg), trial=resolve(trialArg), out=resolve(outArg);
const [radianceBundle, encoding="lossless"] = process.argv.slice(6);
const radiance = Boolean(radianceBundle);
const specName = radiance ? "radiance.json" : "native.json";
const spec=JSON.parse(readFileSync(join(trial,specName)));
const sha=p=>createHash("sha256").update(readFileSync(p)).digest("hex");
if (spec.modelSha256!==sha(join(dist,"models/mill-grey.glb")) || spec.track!==track) throw new Error("Stale trial");
const alias={"/__opening/spec.json":join(trial,specName)};
if (radiance) {
  alias["/__opening/render.mjs"] = resolve(radianceBundle);
  alias["/__opening/trial.mjs"] = fileURLToPath(new URL("./opening-radiance-trial.mjs",import.meta.url));
  for (const face of Object.values(spec.faces).flat()) {
    if (!face.versions) continue;
    const v=face.versions[encoding];
    if (!v || sha(join(trial,v.file))!==v.sha256) throw new Error("Corrupt or missing radiance face");
    alias["/__opening/faces/"+v.file]=join(trial,v.file);
  }
} else {
  if (spec.sha256!==sha(join(trial,"native.bin"))) throw new Error("Corrupt native payload");
  alias["/__opening/blocks.bin"]=join(trial,"native.bin");
  alias["/__opening/decoder.mjs"]=fileURLToPath(new URL("./opening-native-view.mjs",import.meta.url));
}
const server=await openingServer(dist,alias);
const browser=await (await quietBrowser()).webkit.launch();
try {
  mkdirSync(out,{recursive:true});
  const page=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",m=>{if(m.type()==="error" && /webgl|shader|texture/i.test(m.text())) errors.push(m.text().slice(0,1200));});
  await page.goto("http://127.0.0.1:"+server.address().port+"/?rpm=0&sim=off&sound=off&track="+encodeURIComponent(track));
  await page.waitForFunction(()=>window.__windmill?.loading?.allReady(),null,{timeout:180000});
  const info=await page.evaluate(async ({track,radiance,encoding})=>{
    const W=window.__windmill,T=W.tour;
    W.pose({sailDeg:0,capYawDeg:-101});W.wind.time.value=0;W.setTrack(track,true);
    T.idleSeconds=1e9;T.idle=0;T.yaw.set(0);T.pitch.set(0);T.s.set((T.track.start??0)*T.length);T.fov.set(T.track.fovDefault??T.track.fov[1]);
    W.highlighter.clear(); W.highlighter.set=()=>{};W.highlighter.pulse=()=>{};
    const spec=await fetch("/__opening/spec.json").then(r=>r.json());
    let trial;
    if (radiance) {
      const mod=await import("/__opening/trial.mjs");
      trial=await mod.installRadianceTrial(W,spec,encoding);
    } else {
      const [payload,catalog,mod]=await Promise.all([
        fetch("/__opening/blocks.bin").then(r=>r.arrayBuffer()),
        fetch("textures/library.json").then(r=>r.json()),import("/__opening/decoder.mjs"),
      ]);
      trial=await mod.installNativeTrial(W,spec,payload,catalog.materials);
    }
    const r=W.view.renderer,gl=r.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight;
    function frame() {
      return new Promise((ok,no)=>{
        const orig=r.render;
        const timer=setTimeout(()=>{r.render=orig;no(new Error("Main frame timeout"));},5000);
        r.render=function(scene,camera) {
          const result=orig.call(this,scene,camera);
          if(camera===W.view.camera && !r.getRenderTarget()) {
            r.render=orig;clearTimeout(timer);
            const pixels=new Uint8Array(w*h*4);
            gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,pixels);ok(pixels);
          }
          return result;
        };
      });
    }
    function diff(a,b,pixels=w*h) {
      const histogram=new Uint32Array(256);let max=0,over3=0,over8=0;
      for(let i=0;i<a.length;i+=4){
        const d=Math.max(Math.abs(a[i]-b[i]),Math.abs(a[i+1]-b[i+1]),Math.abs(a[i+2]-b[i+2]));
        max=Math.max(max,d);histogram[d]++;if(d>3)over3++;if(d>8)over8++;
      }
      let n=0,p99=0;for(let d=0;d<256;d++){n+=histogram[d];if(n>=pixels*.99){p99=d;break;}}
      return {p99,max,over3:over3/pixels,over8:over8/pixels};
    }
    // An additional CSS-pixel metric for the phone; the native-frame gate still judges the full framebuffer.
    function phone(bytes) {
      const width=w/2,height=h/2,out=new Uint8Array(4*width*height);
      if(!Number.isInteger(width)||!Number.isInteger(height))throw new Error("Expected a 2x phone framebuffer");
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const i=4*(2*y*w+2*x),o=4*(y*width+x);
        for(let c=0;c<3;c++)out[o+c]=Math.round((bytes[i+c]+bytes[i+c+4]+bytes[i+c+4*w]+bytes[i+c+4*w+4])/4);
      }
      return out;
    }
    const pose={yaw:0,pitch:0,free:0,strafe:0};
    const apply=T.apply.bind(T);
    T.apply=function(camera) {
      apply(camera);camera.translateX(pose.strafe);camera.translateZ(-pose.free);camera.rotateY(pose.yaw);camera.rotateX(pose.pitch);camera.updateMatrixWorld(true);
    };
    window.__sampleOpening=async sample=>{
      Object.assign(pose,sample);
      if(radiance)W.pose({sailDeg:sample.sail,capYawDeg:-101});
      T.s.set((T.track.start??0)*T.length+sample.rail);
      trial.set(false);
      for(let i=0;i<30;i++) await new Promise(ok=>requestAnimationFrame(ok));
      const a=await frame(), aa=await frame();
      trial.set(true); await frame(); const b=await frame();
      trial.set(false); await frame(); const restored=await frame();
      let direct,reflection;
      if(radiance) {
        trial.set("main");await frame();direct=diff(a,await frame());
        trial.set("mirror");await frame();reflection=diff(a,await frame());
        trial.set(false);
      }
      const phoneHandoff=radiance?diff(phone(b),phone(restored),w*h/4):undefined;
      if(radiance && sample.label==="forward")window.__openingAtRest={a,b};
      const movement=sample.sail?{canonical:diff(window.__openingAtRest.a,a),opening:diff(window.__openingAtRest.b,b)}:undefined;
      function png(bytes) {
        const c=document.createElement("canvas");c.width=w;c.height=h;
        const ctx=c.getContext("2d"), im=ctx.createImageData(w,h);
        for(let y=0;y<h;y++)im.data.set(bytes.subarray(4*w*y,4*w*(y+1)),4*w*(h-1-y));
        ctx.putImageData(im,0,0);return c.toDataURL("image/png").split(",")[1];
      }
      return {images:sample.save?{opening:png(b),canonical:png(restored)}:null,pose:W.view.camera.position.toArray(),area:W.baked()?.status.active,floor:diff(a,aa),opening:diff(a,b),handoff:diff(b,restored),direct,reflection,phoneHandoff,restored:diff(a,restored),movement};
    };
    return {staticDraws:trial.staticDraws,maps:trial.maps,differingFormat:trial.differingFormat,freeSpeed:W.free.speed,width:w,height:h};
  },{track,radiance,encoding});
  const samples=[["forward",0,0,0,0],["right",90,0,0,0],["back",180,0,0,0],["left",-90,0,0,0],["up",0,80,0,0],["down",0,-80,0,0]];
  if(radiance) {
    for(const yaw of [-18,-8,8,18,45,-45,135,-135])samples.push(["yaw "+yaw,yaw,0,0,0]);
    if(process.argv.includes("--near"))for(const yaw of [.05,.1,.25,.5,1])samples.push(["yaw "+yaw,yaw,0,0,0]);
    for(const pitch of [-16,12,30])samples.push(["pitch "+pitch,0,pitch,0,0]);
    samples.push(["sails 36 degrees",0,0,0,0,0,36]);
  }
  const seconds=radiance && process.argv.includes("--near") ? [1/60,1/30,.1,.25,.5,1] : [.25,.5,1];
  for(const t of seconds) {
    samples.push(["rail "+t+"s",0,0,t*1.3,0],["free "+t+"s",0,0,0,t*info.freeSpeed]);
    if(radiance)samples.push(["strafe "+t+"s",0,0,0,0,t*info.freeSpeed]);
  }
  const rows=[];
  for(const [label,yaw,pitch,rail,free,strafe=0,sail=0] of samples) {
    const save=radiance && ["forward","yaw 8","rail 1s","strafe 1s"].includes(label);
    const {images,...row}=await page.evaluate(p=>window.__sampleOpening(p),{label,yaw:yaw*Math.PI/180,pitch:pitch*Math.PI/180,rail,free,strafe,sail,save});
    if(images)for(const [kind,png] of Object.entries(images))writeFileSync(join(out,label.replaceAll(" ","-")+"-"+kind+".png"),Buffer.from(png,"base64"));
    rows.push({label,...row});
    console.log(label,row.opening.p99,row.opening.max,row.handoff.p99);
  }
  const passed=!errors.length && rows.every(row=>row.opening.p99<=3 && row.handoff.p99<=3 &&
    row.restored.p99<=row.floor.p99 && row.restored.max<=row.floor.max &&
    (!row.movement || (row.movement.opening.over8>0 && row.movement.canonical.over8>0)));
  writeFileSync(join(out,"report.json"),JSON.stringify({track,model:spec.modelSha256,scope:radiance?"static radiance on canonical geometry":"native texture replacement, canonical geometry",encoding:radiance?encoding:undefined,info,rows,errors,passed},null,2)+"\n");
  process.exitCode=passed?0:1;
} finally {await browser.close();server.close();}
