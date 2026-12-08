// Capture static outgoing colour from the opening eye. Live and reflected views get separate sources.
// The packet maps these cropped faces onto the same model triangles in three dimensions.
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { quietBrowser } from "../../tools/channel.mjs";
import { openingServer } from "./opening-server.mjs";

const [distArg,track,outArg,scaleArg="1"] = process.argv.slice(2);
if(!outArg)throw new Error("Expected DIST TRACK OUT [resolution scale]");
const dist=resolve(distArg), out=resolve(outArg);
const sha=bytes=>createHash("sha256").update(bytes).digest("hex");
const modelSha256=sha(readFileSync(join(dist,"models/mill-grey.glb")));
const server=await openingServer(dist);
const browser=await (await quietBrowser()).webkit.launch();
try {
  mkdirSync(out,{recursive:true});
  const page=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  await page.goto("http://127.0.0.1:"+server.address().port+"/?rpm=0&sim=off&sound=off&track="+encodeURIComponent(track));
  await page.waitForFunction(()=>window.__windmill?.loading?.allReady(),null,{timeout:180000});
  await page.evaluate(track=>{
    const W=window.__windmill,T=W.tour;
    W.pose({sailDeg:0,capYawDeg:-101});W.wind.time.value=0;W.setTrack(track,true);
    T.idleSeconds=1e9;T.idle=0;T.s.set((T.track.start??0)*T.length);T.yaw.set(0);T.pitch.set(0);T.fov.set(T.track.fovDefault??T.track.fov[1]);
    W.highlighter.set=()=>{};W.highlighter.pulse=()=>{};W.highlighter.clear();
  },track);
  await page.waitForTimeout(750);
  const data=await page.evaluate(({scale,aligned})=>{
    const W=window.__windmill,{scene,camera,renderer:r}=W.view,gl=r.getContext(),mirror=W.mirror();
    if(W.library.status.failed.length || W.baked().status.failed.length)throw new Error("Incomplete canonical lighting");
    const movers=new Set([...W.rig.movers(),...W.swings.nodes()]);
    const moves=o=>{for(;o;o=o.parent)if(movers.has(o))return true;return false;};
    const offsets={live:new Set(),bake:new Set()},draws=[];
    scene.traverseVisible(o=>{
      if(!o.isMesh){if(!o.isLine && !o.isPoints && !o.isSprite){o.layers.enable(29);o.layers.enable(30);}return;}
      const m=o.material, pick=m?.userData?.library;
      if(!pick || o.isSkinnedMesh || m.transparent || m.defines?.LIB_ALPHA!==undefined || pick.material.startsWith("env-") || moves(o))return;
      const originals=o.userData.members??[o];
      if(!o.layers.isEnabled(0) || originals.some(moves))return;
      const refs=originals.map(x=>Number.isInteger(x.userData.meshIndex)?["live",x.userData.meshIndex]:
        x.userData.area===W.baked().status.active && Number.isInteger(x.userData.copyIndex)?["bake",x.userData.copyIndex]:null);
      if(refs.some(x=>!x))return;
      for(const [kind,index] of refs)offsets[kind].add(index);
      o.layers.enable(29);if(o.layers.isEnabled(2))o.layers.enable(30);
      draws.push(o.name);
    });
    const eligible=Object.fromEntries(Object.entries(offsets).map(([key,v])=>[key,[...v].sort((a,b)=>a-b)]));
    const eye=camera.position.clone(), cam=camera.clone(), originalHeight=gl.drawingBufferHeight;
    const mainRotation=camera.quaternion.clone(), mirrorRotation=mirror?.camera.quaternion.clone();
    const masterFov=camera.fov, dims=[gl.drawingBufferWidth,gl.drawingBufferHeight];
    const reflectedDims=mirror ? [mirror.target.width,mirror.target.height] : [0,0];
    const baseSize=Math.min(r.capabilities.maxTextureSize,Math.ceil(scale*originalHeight/Math.tan(camera.fov*Math.PI/360)));
    cam.aspect=1;cam.fov=90;cam.updateProjectionMatrix();
    const direction=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
    const rt=mirror?.target.clone();
    scene.background=null;r.setClearColor(0xff00ff,1);
    const render=r.render.bind(r);
    // Suppress the ordinary animation loop while taking the twelve fixed renders.
    r.render=()=>{};
    window.__face=(index,reflected)=>{
      const [x,y,z]=direction[index], [w0,h0]=reflected?reflectedDims:dims;
      const focal=scale*h0/(2*Math.tan(masterFov*Math.PI/360));
      const size=aligned ? Math.min(r.capabilities.maxTextureSize,2*Math.ceil(focal)) : Math.ceil(baseSize*(reflected ? 0.25 : 1));
      cam.position.copy(eye);if(reflected)cam.position.y=2*mirror.planeY-eye.y;
      const axis=cam.position.clone().set(x,y,z);
      cam.up.set(0,y?0:1,y?-y:0);
      cam.updateProjectionMatrix();
      if(aligned) {
        const rotation=reflected ? mirrorRotation : mainRotation;
        axis.applyQuaternion(rotation);cam.up.applyQuaternion(rotation);
        const e=cam.projectionMatrix.elements;
        e[0]=e[5]=2*focal/size;
        // Match the opening framebuffer's texel centres, including the odd width of the reflected view.
        e[8]=-(Math.round(scale*w0)%2)/size;e[9]=-(Math.round(scale*h0)%2)/size;
        cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
      }
      cam.lookAt(axis.add(cam.position));cam.updateMatrixWorld();
      cam.layers.set(reflected?30:29);
      r.setPixelRatio(1);r.setSize(size,size,false);
      if(reflected){rt.setSize(size,size);r.setRenderTarget(rt);}else r.setRenderTarget(null);
      const read=(colour)=>{
        r.setClearColor(colour,1);r.clear();render(scene,cam);
        const buf=new Uint8Array(size*size*4);
        if(reflected)r.readRenderTargetPixels(rt,0,0,size,size,buf);else gl.readPixels(0,0,size,size,gl.RGBA,gl.UNSIGNED_BYTE,buf);
        return buf;
      };
      const buf=read(aligned?0:0xff00ff);
      if(aligned) {
        const white=read(0xffffff);
        for(let i=0;i<buf.length;i+=4) {
          // Resolve the true surface colour from the hardware MSAA coverage against two known backgrounds.
          const alpha=255-Math.max(0,Math.min(255,white[i]-buf[i]));
          buf[i+3]=alpha;
          if(alpha>0 && alpha<255)for(let c=0;c<3;c++)buf[i+c]=Math.min(255,Math.round(255*buf[i+c]/alpha));
        }
      }
      r.setRenderTarget(null);
      const background=i=>aligned ? buf[i+3]===0 : buf[i]===255&&buf[i+1]===0&&buf[i+2]===255;
      let x0=size,y0=size,x1=-1,y1=-1;
      for(let j=0;j<size;j++)for(let i=0;i<size;i++)if(!background(4*(j*size+i))){
        x0=Math.min(x0,i);x1=Math.max(x1,i);y0=Math.min(y0,j);y1=Math.max(y1,j);
      }
      const vp=cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse).toArray();
      if(x1<0)return {size,eye:cam.position.toArray(),matrix:vp};
      x0=Math.max(0,x0-2);y0=Math.max(0,y0-2);x1=Math.min(size-1,x1+2);y1=Math.min(size-1,y1+2);
      const w=x1-x0+1,h=y1-y0+1,c=document.createElement("canvas");c.width=w;c.height=h;
      const g=c.getContext("2d"),pixels=g.createImageData(w,h);
      for(let j=0;j<h;j++)for(let i=0;i<w;i++){
        const at=4*((y0+j)*size+x0+i),to=4*((h-1-j)*w+i);
        let src=at;
        if(background(at)){
          src=-1;
          // Copy nearby surface colour into the bilinear guard. The real triangle supplies the outline.
          for(let dy=-2;dy<=2 && src<0;dy++)for(let dx=-2;dx<=2;dx++){
            if(x0+i+dx<0 || x0+i+dx>=size || y0+j+dy<0 || y0+j+dy>=size)continue;
            const k=at+4*(dy*size+dx);if(!background(k)){src=k;break;}
          }
        }
        if(src>=0){pixels.data[to]=buf[src];pixels.data[to+1]=buf[src+1];pixels.data[to+2]=buf[src+2];}
        pixels.data[to+3]=255;
      }
      g.putImageData(pixels,0,0);
      return {size,eye:cam.position.toArray(),matrix:vp,rect:[x0,y0,w,h],png:c.toDataURL("image/png").split(",")[1]};
    };
    return {area:W.baked().status.active,eye:eye.toArray(),baseSize,eligible,staticDraws:draws.length,mirror:!!mirror};
  },{scale:Number(scaleArg),aligned:process.argv.includes("--aligned")});
  const faces={main:[],mirror:[]};
  for(const kind of ["main","mirror"]){
    if(kind==="mirror"&&!data.mirror)continue;
    for(let i=0;i<6;i++){
      const {png,...face}=await page.evaluate(({i,mirror})=>window.__face(i,mirror),{i,mirror:kind==="mirror"});
      if(png){
        const file=kind+i;
        writeFileSync(join(out,file+".png"),Buffer.from(png,"base64"));
        face.versions={};
        for(const [name,opts] of [["lossless",["-lossless"]],["q97",["-q","97"]],["q89",["-q","89"]]]){
          const path=file+"-"+name+".webp";
          const proc=spawnSync("cwebp",["-quiet",...opts,"-m","5",join(out,file+".png"),"-o",join(out,path)],{encoding:"utf8"});
          if(proc.status!==0)throw new Error(proc.stderr);
          const bytes=readFileSync(join(out,path));face.versions[name]={file:path,bytes:bytes.length,sha256:sha(bytes)};
        }
      }
      faces[kind].push(face);console.log(kind,i,face.rect??"empty",face.versions?.lossless?.bytes??0);
    }
  }
  if(errors.length)throw new Error(errors.join("\n"));
  writeFileSync(join(out,"radiance.json"),JSON.stringify({modelSha256,track,aligned:process.argv.includes("--aligned"),...data,faces})+"\n");
} finally{await browser.close();server.close();}
