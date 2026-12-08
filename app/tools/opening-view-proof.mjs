// Frozen canonical camera frames against a separately built, fully interactive packet renderer.
// A second canonical frame at each pose records the local repeat floor.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { quietBrowser } from "../../tools/browser.mjs";
import { openingServer } from "./opening-server.mjs";
const [distArg,viewerArg,packetArg,outArg]=process.argv.slice(2);
if(!outArg)throw new Error("Expected CANONICAL_DIST VIEWER_DIST PACKET_DIR OUT");
const dist=resolve(distArg),viewer=resolve(viewerArg),packet=resolve(packetArg),out=resolve(outArg);
const meta=JSON.parse(readFileSync(join(packet,"packet.json")));
const control=await openingServer(dist),candidate=await openingServer(viewer,{"/scene.bin":join(packet,"scene.bin")});
const browser=await (await quietBrowser()).webkit.launch();
try{
  mkdirSync(out,{recursive:true});
  const ctx=await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
  const [a,b]=await Promise.all([ctx.newPage(),ctx.newPage()]);
  const errors=[];
  for(const p of [a,b]){
    p.on("pageerror",e=>errors.push(e.message));
    p.on("console",m=>{if(m.type()==="error" && /webgl|shader|texture/i.test(m.text()))errors.push(m.text().slice(0,1200));});
  }
  await Promise.all([
    a.goto("http://127.0.0.1:"+control.address().port+"/?rpm=0&sim=off&sound=off&track="+meta.track),
    b.goto("http://127.0.0.1:"+candidate.address().port),
  ]);
  await Promise.all([
    a.waitForFunction(()=>window.__windmill?.loading?.allReady(),null,{timeout:180000}),
    b.waitForFunction(()=>window.__windmillOpening?.frames>0 || document.body.dataset.failure,null,{timeout:90000})
  ]);
  const failure=await b.evaluate(()=>document.body.dataset.failure);if(failure)throw new Error(failure);
  await a.evaluate(id=>{
    const W=window.__windmill,T=W.tour;
    W.pose({sailDeg:0,capYawDeg:-101});W.wind.time.value=0;W.setTrack(id,true);W.highlighter.pulse=()=>{};W.highlighter.set=()=>{};W.highlighter.clear();
    T.idleSeconds=1e9;T.idle=0;T.yaw.set(0);T.pitch.set(0);T.fov.set(T.track.fovDefault??T.track.fov[1]);
    const apply=T.apply.bind(T),p={yaw:0,pitch:0,free:0};
    T.apply=function(cam){apply(cam);cam.translateZ(-p.free);cam.rotateY(p.yaw);cam.rotateX(p.pitch);cam.updateMatrixWorld(true);};
    window.__sampleOpening=sample=>{Object.assign(p,sample);T.s.set((T.track.start??0)*T.length+sample.rail);};
  },meta.track);
  const shot=async (p,sample)=>p.evaluate(async sample=>{
    (window.__sampleOpening??window.__windmillOpening.sample)(sample);
    for(let i=0;i<20;i++)await new Promise(ok=>requestAnimationFrame(ok));
    const view=(window.__windmill??window.__windmillOpening).view,r=view.renderer;
    return new Promise(ok=>{
      const orig=r.render;
      r.render=function(scene,cam){
        const result=orig.call(this,scene,cam);
        if(cam!==view.camera || r.getRenderTarget())return result;
        r.render=orig;
        const gl=r.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight,bytes=new Uint8Array(w*h*4);
        gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,bytes);
        const c=document.createElement("canvas");c.width=w;c.height=h;
        const g=c.getContext("2d"),data=g.createImageData(w,h),stride=w*4;
        for(let y=0;y<h;y++)data.data.set(bytes.subarray(y*stride,(y+1)*stride),(h-y-1)*stride);
        g.putImageData(data,0,0);
        ok({png:c.toDataURL("image/png").split(",")[1],eye:cam.position.toArray(),quaternion:cam.quaternion.toArray(),fov:cam.fov});
        return result;
      };
    });
  },sample);
  const compare=(a0,b0)=>a.evaluate(async ([a,b])=>{
    const load=async s=>createImageBitmap(await(await fetch("data:image/png;base64,"+s)).blob());
    const first=await load(a),second=await load(b);
    if(first.width!==second.width||first.height!==second.height)throw new Error("Frame sizes differ");
    const c=new OffscreenCanvas(first.width,first.height),g=c.getContext("2d",{willReadFrequently:true});
    const pixels=i=>{g.drawImage(i,0,0);return g.getImageData(0,0,c.width,c.height).data;};
    const x=pixels(first),y=pixels(second),histogram=new Uint32Array(256);
    let max=0,over8=0;
    for(let i=0;i<x.length;i+=4){
      const d=Math.max(Math.abs(x[i]-y[i]),Math.abs(x[i+1]-y[i+1]),Math.abs(x[i+2]-y[i+2]));
      histogram[d]++;max=Math.max(max,d);if(d>8)over8++;
    }
    let total=0,p99=0;for(let i=0;i<256;i++){total+=histogram[i];if(total>=c.width*c.height*.99){p99=i;break;}}
    return {p99,max,over8:over8/(c.width*c.height)};
  },[a0,b0]);
  const samples=[["forward",0,0,0,0],["right",90,0,0,0],["back",180,0,0,0],["left",-90,0,0,0],["up",0,80,0,0],["down",0,-80,0,0]];
  for(const s of [.25,.5,1])samples.push(["rail-"+s,0,0,1.3*s,0],["free-"+s,0,0,0,2.2*s]);
  const rows=[];
  for(const [label,yaw,pitch,rail,free] of samples){
    const sample={yaw:yaw*Math.PI/180,pitch:pitch*Math.PI/180,rail,free};
    const [ref,test]=await Promise.all([shot(a,sample),shot(b,sample)]);
    const repeat=await shot(a,sample);
    const [change,floor]=await Promise.all([compare(ref.png,test.png),compare(ref.png,repeat.png)]);
    const error=Math.max(...["eye","quaternion"].flatMap(k=>ref[k].map((v,i)=>Math.abs(v-test[k][i]))),Math.abs(ref.fov-test.fov));
    rows.push({label,change,floor,poseError:error,eye:ref.eye});
    if(label==="forward" || change.p99>3) {
      writeFileSync(join(out,label+"-canonical.png"),Buffer.from(ref.png,"base64"));
      writeFileSync(join(out,label+"-opening.png"),Buffer.from(test.png,"base64"));
    }
    console.log(label,"p99",change.p99,"max",change.max,"pose error",error);
  }
  const passed=!errors.length&&rows.every(r=>r.change.p99<=3&&r.poseError<1e-5);
  writeFileSync(join(out,"report.json"),JSON.stringify({track:meta.track,model:meta.modelSha256,wire:meta.wire,rows,errors,passed},null,2)+"\n");
  process.exitCode=passed?0:1;
} finally{await browser.close();control.close();candidate.close();}
