// Measure the native phone base-map footprint in a settled release frame, including real cutouts and baked batches.
// Usage: node app/tools/opening-coverage.mjs DIST TRACK PACK_MANIFEST OUTPUT_JSON (quiet WebKit through gpu.py).
import { openingServer } from "./opening-server.mjs";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { quietBrowser } from "../../tools/browser.mjs";
import { gzipBody } from "../../tools/serve/encoding.mjs";

const [distArg, track, packPath, out] = process.argv.slice(2);
if (!out) throw new Error("Expected DIST TRACK PACK_MANIFEST OUTPUT_JSON");
const dist = resolve(distArg);
const materialsOnly = packPath === "--materials-only";
const pack = materialsOnly ? {track, sha256: JSON.parse(readFileSync(join(dist,"models/mill-grey.tracks.json"))).sha256} : JSON.parse(readFileSync(packPath));
const liveDir=process.argv.find(a=>a.startsWith("--live-for="))?.slice("--live-for=".length);
const radiance=liveDir ? JSON.parse(readFileSync(join(liveDir,"radiance.json"))) : null;
if(radiance && (radiance.track!==track || radiance.modelSha256!==pack.sha256 || !process.argv.includes("--sphere")))throw new Error("Stale live footprint input");
if (pack.track !== track || pack.sha256 !== JSON.parse(readFileSync(join(dist,"models/mill-grey.tracks.json"))).sha256) {
  throw new Error("Pack and track must match the measured build");
}
const materials = JSON.parse(readFileSync(join(dist, "textures/library.json"))).materials;
const catalog = {};
for (const [mat, definition] of Object.entries(materials)) {
  for (const [variant, authored] of Object.entries(definition.variants)) {
    for(const [part,card] of [["",authored],...Object.entries(authored.byPart??{})]){
      const maps = card.maps.phone ?? card.maps["1k"];
      if (!maps?.basecolor || !existsSync(join(dist, maps.basecolor))) continue;
      const k = readFileSync(join(dist, maps.basecolor));
      const key = [mat,variant,part].filter(Boolean).join("/");
      catalog[key] = { size: [k.readUInt32LE(20), k.readUInt32LE(24)], maps };
    }
  }
}
const server = await openingServer(dist,{
  "/__opening/recipe.mjs":fileURLToPath(new URL("./opening-recipe.mjs",import.meta.url)),
  "/__opening/trial.mjs":fileURLToPath(new URL("./opening-radiance-trial.mjs",import.meta.url))
});
const browser = await (await quietBrowser()).webkit.launch();
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (msg) => { if (msg.type() === "error" && /shader|webgl/i.test(msg.text())) errors.push(msg.text().slice(0,1600)); });
  await page.goto("http://127.0.0.1:" + server.address().port + "/?sim=off&sound=off&track=" + encodeURIComponent(track));
  await page.waitForFunction(() => window.__windmill?.loading.phase === "ready" && window.__windmill.loading.allReady(), null, {timeout:180000});
  await page.evaluate((track) => {
    const W = window.__windmill, T = W.tour;
    W.pose({sailDeg:0, capYawDeg:-101}); W.wind.time.value = 0; W.setTrack(track, true);
    T.idleSeconds = 1e9; T.idle = 0; T.s.set((T.track.start ?? 0)*T.length);
    T.yaw.set(0); T.pitch.set(0); T.fov.set(T.track.fovDefault ?? T.track.fov[1]); W.highlighter.clear();
  }, track);
  await page.waitForTimeout(1500);
  const result = await page.evaluate(async ({catalog, sphere,radiance}) => {
    const W = window.__windmill, {scene, camera, renderer:r} = W.view;
    if (W.library.status.failed.length || W.baked()?.status.failed.length) throw new Error("Incomplete scene");
    const recipe = sphere ? (await import("/__opening/recipe.mjs")).openingRecipe(W) : undefined;
    if(radiance) {
      const {staticDraws}=await import("/__opening/trial.mjs");
      if(recipe.area!==radiance.area)throw new Error("Live footprint bake changed");
      // Static triangles still occlude the live ones, but no longer need any material or lightmap texels.
      for(const obj of staticDraws(W,radiance)) {
        const replacement=W.makeFlat(0);
        replacement.side=obj.material.side;
        obj.material=replacement;
      }
    }
    const gl = r.getContext(), width = gl.drawingBufferWidth, height = gl.drawingBufferHeight;
    const target = W.mirror().target.clone();
    target.texture.colorSpace = ""; target.samples = 0; target.setSize(width,height);
    const keys = [null], touched = new Set(), sampledFormats = {};
    let lightmapPass = false, footprintPass = false, cardEnvelope = false;
    scene.traverseVisible((o) => {
      if (!o.isMesh) { if (o.isSprite || o.isLine || o.isPoints) o.visible = false; return; }
      for (const m of [o.material].flat()) {
        if (touched.has(m)) continue;
        touched.add(m);
        const pick = m.userData.library, baseKey = pick && pick.material + "/" + pick.variant;
        const bound = m.u?.tBase?.value?.userData.sourceUrl?.replace(/^\//,"");
        const key = bound && catalog[baseKey]?.maps.basecolor !== bound
          ? Object.keys(catalog).find(k=>k.startsWith(baseKey+"/") && catalog[k].maps.basecolor===bound) ?? baseKey
          : baseKey;
        let id = 0;
        if (catalog[key] && m.u?.tBase) {
          if (!keys.includes(key)) keys.push(key);
          id = keys.indexOf(key);
          const t = m.u.tBase.value;
          if (t) sampledFormats[key] = {format:t.format, width:t.image?.width, height:t.image?.height};
        }
        if (id > 254) throw new Error("Material ID overflow");
        const hook = m.onBeforeCompile.bind(m), originalKey = m.customProgramCacheKey();
        const [w,h] = catalog[key]?.size ?? [1,1];
        m.customProgramCacheKey = () => originalKey + "-covered-" + id + "-" + lightmapPass + "-" + footprintPass + "-" + cardEnvelope;
        m.blending = 0;
        m.onBeforeCompile = (shader, renderer) => {
          hook(shader, renderer);
          const alphaCard = m.defines?.LIB_ALPHA !== undefined;
          const fragment = cardEnvelope && alphaCard ? shader.fragmentShader.replace("#include <alphatest_fragment>", "") : shader.fragmentShader;
          const end = fragment.lastIndexOf("}");
          if (end < 0) throw new Error("Malformed fragment shader");
          const active = lightmapPass ? m.lightMap : cardEnvelope && !alphaCard ? 0 : id;
          const dimensions = lightmapPass && m.lightMap ? [m.lightMap.image.width, m.lightMap.image.height] : [w,h];
          const uv = lightmapPass ? "vec2 uvCoverage = vLightMapUv;" : `
#ifdef LIB_UV
  vec2 uvCoverage = vLibUv;
#else
  vec3 na = abs(vObjNormal);
  vec2 uvCoverage = uTile * (na.x > na.y && na.x > na.z ? vObjPos.zy : (na.y > na.z ? vObjPos.xz : vObjPos.xy));
#endif`;
          const slotId = lightmapPass ? 1 : id;
          const output = footprintPass ? `
  vec2 dx = dFdx(scaled), dy = dFdy(scaled);
  float trace = dot(dx,dx)+dot(dy,dy), area = abs(dx.x*dy.y - dx.y*dy.x);
  float major = sqrt(max(0.0,0.5*(trace+sqrt(max(0.0,trace*trace-4.0*area*area)))));
  float minor = area/max(major,1e-6);
  float lod = clamp(floor(log2(max(1e-6,max(minor,major/4.0))) + ${Number(lightmapPass ? 0 : m.u?.uMipBias?.value ?? 0).toFixed(4)}),0.0,15.0);
  vec2 tile = min(floor(32.0*vec2(fract(uvCoverage.x), ${lightmapPass || m.transparent || m.defines?.LIB_ALPHA !== undefined ? "clamp(uvCoverage.y,0.0,1.0)" : "fract(uvCoverage.y)"})), vec2(31.0));
  gl_FragColor = vec4(${slotId}.0,lod+1.0,tile.x,tile.y)/255.0;` : `
  float p = 1.0 / max(0.000001, max(length(dFdx(scaled)),length(dFdy(scaled))));
  float bucket = p < 0.5 ? 0.0 : p < 1.0 ? 1.0 : p < 2.0 ? 2.0 : p < 4.0 ? 3.0 : 4.0;
  vec2 tile = floor(fract(uvCoverage)*16.0);
  gl_FragColor = vec4(${slotId}.0, bucket+1.0, tile.x + 16.0*tile.y, 255.0)/255.0;`;
          const mask = active ? `${uv}
vec2 scaled = uvCoverage * vec2(${dimensions[0]}.0, ${dimensions[1]}.0);
${output}` : "gl_FragColor = vec4(0.,0.,0.,1.);";
          const testAlpha = cardEnvelope && alphaCard ? "\n" : "\nif (gl_FragColor.a < 0.5) discard;\n";
          shader.fragmentShader = fragment.slice(0,end) + testAlpha + mask + "\n" + fragment.slice(end);
        };
        m.needsUpdate = true;
      }
    });
    r.setRenderTarget(target); scene.background = null; r.setClearColor(0,1); r.clear();
    function readCoverage() {
      r.render(scene,camera);
      const px = new Uint8Array(width*height*4);
      r.readRenderTargetPixels(target,0,0,width,height,px);
      const rows = new Map();
      for (let i=0; i<px.length; i+=4) {
        if (!px[i]) continue;
        const key = lightmapPass ? "lightmap" : keys[px[i]], bucket = px[i+1]-1;
        if (!key || bucket < 0 || bucket > 4) throw new Error("Invalid diagnostic colour");
        if (!rows.has(key)) rows.set(key, { counts:[0,0,0,0,0], tiles:new Set() });
        const row = rows.get(key); row.counts[bucket]++; row.tiles.add(px[i+2]);
      }
      if (!rows.size) throw new Error("Empty coverage render for " + (lightmapPass ? "lightmap" : "base colour"));
      return [...rows].map(([key,row]) => ({key,counts:row.counts,tiles:row.tiles.size}));
    }
    const rows = readCoverage();
    lightmapPass = true;
    for (const mat of touched) mat.needsUpdate = true;
    const lightmap = readCoverage()[0];
    const footprints = {};
    if (sphere) {
      footprintPass = true;
      const faceSize = Math.min(r.capabilities.maxTextureSize, Math.ceil(height / Math.tan(camera.fov*Math.PI/360)));
      const dir = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
      const cam = camera.clone();
      cam.fov=90; cam.aspect=1; cam.updateProjectionMatrix();
      for (const layer of ["base","light","whole cards"]) {
        const lighting = layer === "light";
        lightmapPass = lighting;
        cardEnvelope = layer === "whole cards";
        for (const mat of touched) mat.needsUpdate = true;
        for (const reflection of [false,true]) {
          const mirror = W.mirror();
          if (reflection && (!mirror || camera.position.y <= mirror.planeY)) continue;
          const size = Math.max(64,Math.ceil(faceSize*(reflection ? 0.25 : 1)));
          cam.layers.mask = reflection ? mirror.camera.layers.mask : camera.layers.mask;
          cam.position.copy(camera.position);
          if (reflection) cam.position.y = 2*mirror.planeY-cam.position.y;
          target.setSize(size,size); r.setRenderTarget(target);
          const bytes = new Uint8Array(size*size*4);
          for (const [x,y,z] of dir) {
            cam.up.set(0,y ? 0 : 1,y ? -y : 0);
            cam.lookAt(cam.position.x+x,cam.position.y+y,cam.position.z+z); cam.updateMatrixWorld();
            r.clear(); r.render(scene,cam);
            r.readRenderTargetPixels(target,0,0,size,size,bytes);
            for (let i=0; i<bytes.length; i+=4) {
              if (!bytes[i]) continue;
              const key = lighting ? "lightmap" : keys[bytes[i]];
              const level=bytes[i+1]-1, tile=bytes[i+2]+32*bytes[i+3];
              if (!key || level<0 || level>15 || tile>=1024) throw new Error("Invalid footprint readback");
              let cells=footprints[key];
              if (!cells) footprints[key]=cells=Array(1024).fill(16);
              if (level < cells[tile]) cells[tile]=level;
            }
          }
        }
      }
    }
    r.setRenderTarget(null);
    return {width,height,eye:camera.position.toArray(),fov:camera.fov,rows,lightmap,sampledFormats,...(sphere ? {footprints, recipe, wholeCards:true} : {})};
  }, {catalog, sphere:process.argv.includes("--sphere"),radiance});
  if (errors.length) throw new Error(errors.join("\n"));
  if (materialsOnly) {
    writeFileSync(out, JSON.stringify({track, modelSha256:pack.sha256, width:result.width, height:result.height, rows:result.rows},null,2)+"\n");
  } else {
  const mapData = readFileSync(join(resolve(packPath, ".."),"maps.bin"));
  function wireFor(rows) {
    const urls = new Set(rows.flatMap(({key}) => ["basecolor","normal","orm"].map((kind) => catalog[key].maps[kind])));
    const slices = pack.maps.filter(m => urls.has(m.url)).map(m => mapData.subarray(m.offset,m.offset+m.bytes));
    return slices.length ? gzipBody(Buffer.concat(slices)).length : 0;
  }
  result.rows.sort((a,b) => b.counts.reduce((x,y)=>x+y)-a.counts.reduce((x,y)=>x+y));
  result.counts = Array.from({length:5}, (_,i) => result.rows.reduce((n,row) => n + row.counts[i],0));
  result.cohorts = [0.5,1,2,4].map((ppx,i) => {
    const below = result.rows.filter(row => row.counts.slice(i+1).every(n=>n===0));
    return {belowPixelsPerTexel:ppx,pixels:result.counts.slice(0,i+1).reduce((x,y)=>x+y),
      materialsEntirelyBelow:below.map(row=>row.key),wireOfTheirPackMapUnion:wireFor(below)};
  });
  result.allVisibleMaterialsPackWire = wireFor(result.rows);
  result.track = track; result.modelSha256 = pack.sha256;
  writeFileSync(out, JSON.stringify(result,null,2)+"\n");
  console.log(JSON.stringify({width:result.width,height:result.height,counts:result.counts,wire:result.allVisibleMaterialsPackWire,cohorts:result.cohorts.map(({materialsEntirelyBelow,...rest})=>rest)}));
  }
} finally {
  await browser.close(); server.close();
}
