// Paired cap-orbit diagnostic on the actual built app. Run with Forge --timing.
import {createServer} from "node:http";
import {createReadStream, mkdirSync, statSync, writeFileSync} from "node:fs";
import {dirname, extname, resolve, sep} from "node:path";
import {quietBrowser} from "../browser.mjs";

const dist = resolve(process.argv[2]), out = resolve(process.argv[3]);
const types = {".html":"text/html",".js":"text/javascript",".css":"text/css",".json":"application/json",
  ".wasm":"application/wasm",".ktx2":"image/ktx2",".glb":"model/gltf-binary"};
const server = createServer((req,res) => {
  const path = new URL(req.url,"http://localhost").pathname;
  const file = resolve(dist, "."+(path === "/" ? "/index.html" : path));
  if (!file.startsWith(dist+sep) || !statSync(file,{throwIfNoEntry:false})?.isFile()) {
    res.writeHead(404).end(); return;
  }
  res.setHeader("Content-Type",types[extname(file)] ?? "application/octet-stream");
  createReadStream(file).pipe(res);
});
await new Promise(done => server.listen(0,"127.0.0.1",done));
const {webkit} = await quietBrowser();
const browser = await webkit.launch();
try {
  const ctx = await browser.newContext({viewport:{width:390,height:844},deviceScaleFactor:3,isMobile:true,hasTouch:true});
  const page = await ctx.newPage();
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto("http://127.0.0.1:"+server.address().port+"/?rpm=6&track=water&sound=off");
  await page.waitForFunction(()=>window.__windmill?.loading.allReadyAt!=null,null,{timeout:180000});
  const results = await page.evaluate(async () => {
    const W=window.__windmill, r=W.view.renderer, mats=new Set();
    const frame=()=>new Promise(requestAnimationFrame);
    W.holdCamera({pos:[90,90,45],ypr:[0,0,0],f_mm:16,aspect:16/9});
    for (let i=0;i<15;i++) await frame();
    let mode="full", rays=0, rayMs=0, solids=0, receivers=0, instancedLayers=0;
    W.mill.root.traverse(m=>{
      if (!m.isMesh) return;
      if (m.name==="green net binding" || m.name==="cut reed bundles"){
        instancedLayers++;
        let visible=m.visible;
        Object.defineProperty(m,"visible",{get(){return visible && mode!=="instances-off"},set(v){visible=v},configurable:true});
      }
      if (m.material.defines?.LIB_REED===undefined) return;
      receivers++;
      mats.add(m.material);
      const flat=m.geometry, original=m.raycast;
      if(flat.hasAttribute("reedOffset")) throw new Error("Far camera failed to restore collision surface");
      let display=flat, query=false;
      Object.defineProperty(m,"geometry",{get(){return query || mode==="courses-off" ? flat : display},
        set(v){display=v},configurable:true});
      if(W.mill.solids.includes(m)) solids++;
      m.raycast=function(ray,hits){
        const start=performance.now();
        query=mode==="coarse-raycast";
        try { original.call(this,ray,hits); }
        finally { query=false;rayMs+=performance.now()-start;rays++; }
      };
    });
    W.holdCamera(null);
    W.tour.idleSeconds=600;
    W.setTrack("cap-orbit",true);
    const logs=[];
    for(const key of ["full","coarse-raycast","shader-off","instances-off","courses-off","full"]){
      mode=key;
      for(const mat of mats){
        if(mode==="shader-off") delete mat.defines.LIB_REED;
        else mat.defines.LIB_REED="";
        mat.needsUpdate=true;
      }
      W.tour.s.set(0); W.tour.s.vel=0;
      for(let i=0;i<20;i++) await frame();
      const dt=[],cpu=[],rayTimes=[],tri=[],draw=[];
      let prev=await frame();
      rays=0;rayMs=0;
      for(let i=0;i<120;i++){
        W.tour.s.set(Math.min(1,(i%60)/59)*W.tour.length); W.tour.s.vel=0;
        const now=await frame();
        dt.push(now-prev);prev=now;
        rayTimes.push(rayMs);rayMs=0;
        cpu.push(W.stats.cpu.at(-1));tri.push(r.info.render.triangles);draw.push(r.info.render.calls);
      }
      const p95=arr=>arr.slice().sort((a,b)=>a-b)[Math.ceil(.95*arr.length)-1];
      logs.push({mode:key,frames:dt.length,rafP95:p95(dt),cpuP95:p95(cpu),reedRayP95:p95(rayTimes),
        totalReedRayMs:rayTimes.reduce((a,b)=>a+b,0),reedRayTests:rays,peakCalls:Math.max(...draw),peakTriangles:Math.max(...tri),
        over20:dt.filter(v=>v>20).length,rawRafMs:dt,reedRayMs:rayTimes});
    }
    return {receivers,solids,instancedLayers,logs};
  });
  mkdirSync(dirname(out),{recursive:true});
  writeFileSync(out,JSON.stringify({dist,errors,...results},null,1)+"\n");
  console.table(results.logs.map(({rawRafMs,reedRayMs,...m})=>m));
  if(errors.length)throw Error(errors.join("\n"));
} finally {await browser.close(); await new Promise(done=>server.close(done));}
