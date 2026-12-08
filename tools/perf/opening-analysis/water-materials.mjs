// Single stills-lease analysis of the frozen, corrected water packet. No build or deploy.
// node tools/perf/opening-analysis/water-materials.mjs FRESH_OUTPUT
import {brotliCompressSync,brotliDecompressSync,constants,gzipSync} from "node:zlib";
import {mkdirSync,readFileSync,writeFileSync} from "node:fs";
import {execFileSync} from "node:child_process";
import {join,resolve} from "node:path";
import {openingServer} from "../../../app/tools/opening-server.mjs";
import {quietBrowser} from "../../browser.mjs";
const out=resolve(process.argv[2]),root=resolve("review/load-r12");
mkdirSync(out);
const fixed=join(root,"surface-corrections"),dist=join(fixed,"candidate"),proof=join(fixed,"colour/water");
const read=p=>JSON.parse(readFileSync(p)),save=(p,x)=>writeFileSync(join(out,p),JSON.stringify(x,null,2)+"\n");
const br=b=>brotliCompressSync(b,{params:{[constants.BROTLI_PARAM_QUALITY]:11}}).length;
const printed=read(join(fixed,"packets/index.json")),route=join(dist,printed.tracks.water.url);
const data=readFileSync(route),start=4+data.readUInt32LE(0),meta=JSON.parse(data.subarray(4,start));
const native=data.subarray(start+meta.ranges.native[0],start+meta.ranges.native[0]+meta.ranges.native[1]);
const maps=meta.textures.filter(t=>t.url!==meta.lightmap).map(t=>{
  const begin=t.levels[0].offset,bytes=t.levels.reduce((s,l)=>s+l.bytes,0),payload=native.subarray(begin,begin+bytes);
  return {url:t.url,raw:bytes,br:br(payload),width:t.width,height:t.height,sourceWidth:t.sourceWidth,sourceHeight:t.sourceHeight,
    firstMip:Math.round(Math.log2(t.sourceWidth/t.width)),payload};
}).sort((a,b)=>b.br-a.br);
const materialTotal=br(Buffer.concat(meta.textures.filter(t=>t.url!==meta.lightmap).map(t=>maps.find(m=>m.url===t.url).payload)));
// Rebuild a valid in-memory packet for each one-mip ablation. Header lengths,
// texture offsets and later member ranges all change as they would in a build.
function oneMipLess(url){
  const m=structuredClone(meta),file=m.textures.find(t=>t.url===url);
  if(file.levels.length<2)return 0;
  const removed=file.levels.shift(),n=removed.bytes;
  file.width=file.levels[0].width;file.height=file.levels[0].height;
  for(const f of m.textures)for(const l of f.levels)if(l.offset>=removed.offset+n)l.offset-=n;
  const first=m.ranges.native[0]+removed.offset,nativeEnd=m.ranges.native[0]+m.ranges.native[1];
  m.ranges.native[1]-=n;
  for(const [key,range] of Object.entries(m.ranges))if(key!=="native" && range[0]>=nativeEnd)range[0]-=n;
  const header=Buffer.from(JSON.stringify(m)),len=Buffer.alloc(4);len.writeUInt32LE(header.length);
  return printed.tracks.water.bytes-br(Buffer.concat([len,header,data.subarray(start,start+first),data.subarray(start+first+n)]));
}
const top=maps.slice(0,10).map(({payload,...m})=>({...m,coarserPacketSaving:oneMipLess(m.url)}));
const past=read(join(root,"roof-v6-diagnosis/edge/public-openings.json")),now=read(join(fixed,"timing/public-openings.json"));
const ledger={};
for(const {id,bytes,ms,bootstrapBytes} of now.rows){
  const entry=printed.tracks[id],bin=readFileSync(join(dist,entry.url)),side=readFileSync(join(dist,entry.url)+".br");
  const old=past.rows.find(r=>r.id===id),oldFile=read(join(root,"roof-v6-comparison/packets-1024/index.json")).tracks[id].url;
  const oldBin=readFileSync(join(root,"roof-v6-comparison/public-1024",oldFile));
  if(!brotliDecompressSync(side).equals(bin) || bytes-bootstrapBytes!==side.length ||
      old.bytes-old.bootstrapBytes!==gzipSync(oldBin).length)throw Error("Packet does not match cold ledger for "+id);
  const oldBr=br(oldBin);
  ledger[id]={oldMs:old.ms,ms,gainedMs:old.ms-ms,oldBytes:old.bytes,bytes,savedBytes:old.bytes-bytes,
    oldGzip:old.bytes-old.bootstrapBytes,oldBr,correctedGzip:gzipSync(bin).length,correctedBr:side.length,
    sameEncodingGrowth:side.length-oldBr,bootstrapChange:bootstrapBytes-old.bootstrapBytes};
}
save("wire.json",{ledger,materialTotal,top});
const py=String.raw`
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont
import cv2,numpy as np
SIZE=(1170,2532)
src,out=map(Path,sys.argv[1:3])
mask=np.asarray(Image.open(src/"masks/water-mask-shed-roof.png").convert("L"))>200
ys,xs=np.where(mask)
box=(max(0,int(xs.min())-22),max(0,int(ys.min())-22),min(SIZE[0],int(xs.max())+23),min(SIZE[1],int(ys.max())+23))
def frame(path):
    return Image.fromarray(cv2.resize(np.asarray(Image.open(path).convert("RGB")),SIZE,interpolation=cv2.INTER_LINEAR))
w,h=box[2]-box[0],box[3]-box[1]
sheet=Image.new("RGB",(2*w+48,h+64),"#faf9f5"); draw=ImageDraw.Draw(sheet)
for i,(name,title) in enumerate([("first","First complete view"),("final","Fully streamed")]):
    x=16+i*(w+16);draw.text((x,8),title,fill="#172630",font=ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf",20))
    sheet.paste(frame(src/(name+"-native.png")).crop(box),(x,39))
sheet.save(out/"shed-roof-first-final.png")

`;
execFileSync("python3",["-c",py,proof,out]);
const server=await openingServer(dist);
let browser;
try{
  browser=await (await quietBrowser()).webkit.launch();
  const page=await browser.newPage({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("console",msg=>{if(msg.type()==="error" && /shader|webgl|compile/i.test(msg.text()))errors.push(msg.text().slice(0,4000));});
  await page.goto("http://127.0.0.1:"+server.address().port+"/?track=water&sound=off&sim=off&rpm=0");
  await page.waitForFunction(()=>window.__windmill?.loading.allReady() && window.__millOpening?.active===false,null,{timeout:180000});
  await page.evaluate(async()=>{
    const w=window.__windmill,t=w.tour;
    w.pose({sailDeg:0,capYawDeg:-101});w.wind.time.value=0;w.setTrack("water",true);
    t.idleSeconds=1e9;t.idle=0;t.s.set(t.track.start*t.length);t.yaw.set(0);t.pitch.set(0);t.fov.set(t.track.fovDefault??t.track.fov[1]);
    w.highlighter.clear();for(let n=0;n<36;n++)await new Promise(ok=>requestAnimationFrame(ok));
    w.eye?.()?.snap();if(w.outdoor?.auto)w.outdoor.apply(w.outdoor.target);
  });
  const density=await page.evaluate(measureDensity,top);
  if(errors.length)throw Error(errors.join("\n"));
  save("density.json",density);
}finally{await browser?.close();await new Promise(ok=>server.close(ok));}

async function measureDensity(maps){
  const w=window.__windmill,{renderer:r,scene,camera}=w.view,gl=r.getContext();
  const mirror=w.mirror();if(!mirror?.wanted(camera))throw Error("Water mirror is inactive");
  const width=gl.drawingBufferWidth,height=gl.drawingBufferHeight;
  const target=mirror.target.clone();target.texture.colorSpace="";target.setSize(width,height);
  mirror.target.dispose();mirror.target.texture.colorSpace="";r.setClearColor(0,1);
  const states=new Map(),buffer=new Uint8Array(width*height*4),rows=[];
  const keys=["tBase","tOrm","tNormal","tDetailMap","tReedPhoto"];
  // Float channels carry the full phone texture's required mip index. Keep the
  // original shader's coordinates, explicit gradients, cutouts and water warp.
  const helpers=`
    uniform vec2 wmDimensions;
    uniform vec3 wmMain;
    uniform vec2 wmExtra;
    uniform float wmAniso;
    float wmFinest=99.0;
    float wmReflected=0.0;
    void wmGrad(vec2 dx,vec2 dy,float bias){
      dx*=wmDimensions; dy*=wmDimensions;
      float d=abs(dx.x*dy.y-dx.y*dy.x), t=dot(dx,dx)+dot(dy,dy);
      float major=sqrt(max(0.0,0.5*(t+sqrt(max(t*t-4.0*d*d,0.0)))));
      float rho=max(d/max(major,1e-6),major/max(wmAniso,1.0));
      wmFinest=min(wmFinest,max(0.0,log2(max(rho,1e-6))+bias));
    }
    void wmUv(vec2 uv,float bias){wmGrad(dFdx(uv),dFdy(uv),bias);}
    vec4 wmNormal(sampler2D t,vec2 uv,float weight){
      if(wmMain.z>0.5 && weight>0.001)wmUv(uv,0.0);
      return texture2D(t,uv);
    }
    vec4 wmExplicit(float flag,sampler2D t,vec2 uv,vec2 dx,vec2 dy){
      if(flag>0.5)wmGrad(dx,dy,0.0);
      return textureGrad(t,uv,dx,dy);
    }
  `;
  const baseProbe=`
    if((wmMain.x>0.5 && uHasBase>0.5) || (wmMain.y>0.5 && uHasOrm>0.5)){
      #ifdef LIB_UV
        wmUv(libParallaxUv,uMipBias);
      #else
        if(tw.x>0.001)wmUv(tp.zy,0.0);
        if(tw.y>0.001)wmUv(tp.xz,0.0);
        if(tw.z>0.001)wmUv(tp.xy,0.0);
      #endif
    }
    float code=wmFinest<98.0?(1.0+min(floor(wmFinest),14.0))/16.0:0.0;
    gl_FragColor=vec4(code,wmReflected,0.0,1.0);
  `;
  const mirrorProbe=`
    ivec2 sz=textureSize(tMirror,0);
    vec2 coords=mc.xy/mc.w*vec2(sz)-0.5, f=fract(coords);
    for(int j=0;j<2;j++)for(int i=0;i<2;i++){
      float weight=(i==0?1.0-f.x:f.x)*(j==0?1.0-f.y:f.y);
      float code=texelFetch(tMirror,clamp(ivec2(floor(coords))+ivec2(i,j),ivec2(0),sz-1),0).r;
      if(weight>0.001 && code>0.025 && (wmReflected==0.0 || code<wmReflected))wmReflected=code;
    }
  `;
  scene.traverse(o=>{for(const m of [].concat(o.material??[])){
    if(states.has(m))continue;
    const state={main:{value:[0,0,0]},extra:{value:[0,0]},dim:{value:[1,1]},aniso:{value:1}};
    states.set(m,state);
    const old=m.onBeforeCompile,key=m.customProgramCacheKey();
    m.customProgramCacheKey=()=>key+"-water-mip-measure-"+(m.u?"lib":"other");
    m.blending=0;
    m.onBeforeCompile=function(shader,renderer){
      old.call(this,shader,renderer);
      let f=shader.fragmentShader;
      if(m.u){
        Object.assign(shader.uniforms,{wmMain:state.main,wmExtra:state.extra,wmDimensions:state.dim,wmAniso:state.aniso});
        f=f.replace(/void\s+main\s*\(/,helpers+"\nvoid main(")
          .replaceAll("textureGrad(tReedPhoto,","wmExplicit(wmExtra.y,tReedPhoto,")
          .replaceAll("textureGrad(tDetailMap,","wmExplicit(wmExtra.x,tDetailMap,")
          .replace(/texture2D\(\s*tNormal\s*,\s*([\w.]+)\s*\)/g,(_,uv)=>{
            const weights={"tp.zy":"tw.x*libRipple","tp.xz":"tw.y*libRipple","tp.xy":"tw.z*libRipple",luv:"libRipple"};
            return "wmNormal(tNormal,"+uv+","+(weights[uv]??"libWaveFade")+")";
          }).replace("vec3 refl = texture2DProj( tMirror, mc ).rgb;",mirrorProbe+"\nvec3 refl = texture2DProj( tMirror, mc ).rgb;");
      }
      const end=f.lastIndexOf("}");if(end<0)throw Error("Malformed shader "+m.name);
      shader.fragmentShader=f.slice(0,end)+(m.u?baseProbe:"\ngl_FragColor=vec4(0.,0.,0.,1.);\n")+f.slice(end);
    };
    m.needsUpdate=true;
  }});
  const capture=()=>new Promise((resolve,reject)=>{
    const orig=r.render,watch=setTimeout(()=>{r.render=orig;reject(Error("No canonical eye draw"));},12000);
    r.render=function(s,c){
      if(c!==camera || r.getRenderTarget())return orig.call(this,s,c);
      clearTimeout(watch);r.render=orig;
      try{
        r.setRenderTarget(target);r.clear();orig.call(r,s,c);
        r.readRenderTargetPixels(target,0,0,width,height,buffer);
        resolve();
      }catch(e){reject(e);}
      finally{r.setRenderTarget(null);}
    };
  });
  for(const map of maps){
    const bindings=[];
    for(const [m,state] of states){
      const active=keys.map(k=>(m.u?.[k]?.value?.userData.sourceUrl??"").replace(/^\//,"")===map.url?1:0);
      state.main.value=active.slice(0,3);state.extra.value=active.slice(3);state.dim.value=[map.sourceWidth,map.sourceHeight];
      if(active.some(Boolean)){
        const slot=keys[active.indexOf(1)],tex=m.u[slot].value;
        state.aniso.value=Math.max(1,Math.min(r.capabilities.getMaxAnisotropy(),tex.anisotropy));
        bindings.push({name:m.name,slots:keys.filter((_,i)=>active[i]),anisotropy:state.aniso.value});
      }
    }
    // Reuse the normal frame loop so course LOD, visibility, cutouts and the quarter-size mirror pass are identical.
    await capture();await capture();
    const direct=new Array(16).fill(0),reflected=new Array(16).fill(0);
    for(let i=0;i<buffer.length;i+=4){
      const d=Math.round(buffer[i]*16/255)-1,m=Math.round(buffer[i+1]*16/255)-1;
      if(d>=0 && d<16)direct[d]++;if(m>=0 && m<16)reflected[m]++;
    }
    const total=direct.map((n,i)=>n+reflected[i]),samples=total.reduce((a,b)=>a+b,0);
    let n=0;const p99=samples?total.findIndex(k=>(n+=k)>samples*.01):null;
    rows.push({url:map.url,bindings,direct,reflected,samples,minMip:samples?total.findIndex(x=>x>0):null,p99Mip:p99});
  }
  if(!rows.some(m=>m.direct[0]>0 || m.direct.some(Boolean)) || !rows.some(m=>m.reflected.some(Boolean)))throw Error("Empty direct or reflected footprint");
  target.dispose();return {width,height,mirror:[mirror.target.width,mirror.target.height],rows};
}

const roof=read(join(proof,"appearance.json")).regions["shed-roof"],density=read(join(out,"density.json"));
const lines=["# Water opening on the corrected packet","",
  "| Cold route | Old → corrected (s) | Actual saving | Reveal bytes saved | Old packet gzip → br11 | Corrected packet gzip → br11 | Change at equal br11 | Bootstrap change |",
  "|---|---:|---:|---:|---:|---:|---:|---:|"];
for(const [id,x] of Object.entries(ledger).sort((a,b)=>b[1].gainedMs-a[1].gainedMs))
  lines.push(`| ${id} | ${(x.oldMs/1000).toFixed(3)} → ${(x.ms/1000).toFixed(3)} | ${(x.gainedMs/1000).toFixed(3)} s | ${x.savedBytes} | ${x.oldGzip} → ${x.oldBr} | ${x.correctedGzip} → ${x.correctedBr} | ${x.sameEncodingGrowth} | ${x.bootstrapChange} |`);
lines.push("","The two stopwatch differences cover compression, changed packet contents and bootstrap together. Gzip and Brotli columns compare the same identity bytes offline with the encodings used by the gate. The other routes have no corrected cold measurement in this run.","","## Shed roof","",
  `The recorded roof region scores ${roof.meanAbsL.toFixed(2)} mean |ΔL*| and ${roof.de2000p95.toFixed(2)} p95 ΔE00. Compare this region again on the bake with separated roof faces. [First and final crop](shed-roof-first-final.png)`, "", "## Ten largest material maps","",
  `Joint material-only br11 body: ${materialTotal.toLocaleString("en-US")} B. The packet uses one compression dictionary; rows rank independently encoded br11 bodies and do not add to the wire total. The earlier 705,819 B used grouped gzip on a different packet.`,"",
  `Mip 0 is the source. At the actual ${density.width} × ${density.height} drawing buffer and ${density.mirror.join(" × ")} mirror, the shader measures UV derivatives with the bound anisotropy and mip bias. Water normals include both wind-wave coordinates. Reed and detail taps use the shader’s explicit gradients. Reflected counts include only texels used by the distorted water sample. The finest mip covers every recorded sample; the 99% mip can miss small highlights and silhouettes. A dash means zero forward demand; all-direction coverage still applies.`,"",
  "| Native material | br11 B | Native B | Shipped | Finest needed | Needed for 99% | Main / reflected samples |","|---|---:|---:|---|---|---|---:|");
for(const m of top){
  const d=density.rows.find(r=>r.url===m.url),fmt=i=>i==null?"—":`L${i} (${Math.max(1,m.sourceWidth>>i)}×${Math.max(1,m.sourceHeight>>i)})`;
  lines.push(`| ${m.url} | ${m.br} | ${m.raw} | ${fmt(m.firstMip)} | ${fmt(d.minMip)} | ${fmt(d.p99Mip)} | ${d.direct.reduce((a,b)=>a+b)}/${d.reflected.reduce((a,b)=>a+b)} |`);
}
lines.push("","## Measured byte levers","","The figures below come from dropping exactly one leading mip in a valid copy of the current packet and re-encoding that packet at br11. Each cut is independent. Only the combined cold-route changes above have measured seconds. Density alone does not establish visual or all-direction acceptance.","",
  "| Map | Packet bytes saved by one mip | Coverage of that change in the forward view |","|---|---:|---|");
for(const m of [...top].sort((a,b)=>b.coarserPacketSaving-a.coarserPacketSaving)){
  const d=density.rows.find(r=>r.url===m.url);
  const cover=d.minMip===null?"No recorded forward samples":d.minMip>m.firstMip?"All recorded samples":d.p99Mip>m.firstMip?"At least 99%, some need finer":"Visible samples need finer";
  lines.push(`| ${m.url} | ${m.coarserPacketSaving} | ${cover} |`);
}
writeFileSync(join(out,"report.md"),lines.join("\n")+"\n");
