// Build exactly the compressed phone GPU blocks sampled from the measured opening.
// node app/tools/opening-native.cjs DIST PACK_MANIFEST SPHERICAL_FOOTPRINT OUTPUT_DIR
const { readFileSync, writeFileSync, mkdirSync } = require("node:fs");
const { resolve, join, dirname } = require("node:path");
const { createHash } = require("node:crypto");
const { gzipSync } = require("node:zlib");
const { transcoder } = require("./opening-transcoder.cjs");

const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const json = name => JSON.parse(readFileSync(name,"utf8"));
const {blockRuns} = require("./opening-block-runs.cjs");
const GRID = 32;
const UNSEEN = 16;

function blockMask(w,h,cells,mip) {
  const nx = Math.ceil(w / 4), ny = Math.ceil(h / 4);
  const keep = new Uint8Array(nx*ny);
  // The entire tiny mip tail also covers derivatives across a visibility or texture seam.
  if (Math.max(w,h) <= 32) return keep.fill(1);
  for (let tile=0;tile<cells.length;tile++) {
    if (cells[tile] > mip) continue;
    const tx=tile%GRID, ty=Math.floor(tile/GRID);
    // Include the anisotropic and bilinear neighbours at this mip. Repeat addressing covers UV seams.
    const x0=Math.floor(tx*w/(GRID*4))-2, x1=Math.ceil((tx+1)*w/(GRID*4))+2;
    const y0=Math.floor(ty*h/(GRID*4))-2, y1=Math.ceil((ty+1)*h/(GRID*4))+2;
    for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++) {
      keep[((y%ny+ny)%ny)*nx + (x%nx+nx)%nx]=1;
    }
  }
  return keep;
}

async function main() {
  const [distArg,packPath,coveragePath,out] = process.argv.slice(2);
  if (!out) throw new Error("Expected DIST PACK_MANIFEST SPHERICAL_FOOTPRINT OUTPUT_DIR");
  const dist=resolve(distArg), pack=json(packPath), coverage=json(coveragePath);
  const materials=json(join(dist,"textures/library.json")).materials;
  if (coverage.modelSha256 !== pack.sha256 || coverage.track !== pack.track || !coverage.footprints) throw new Error("Expected matching spherical coverage");
  const basis=await transcoder(dist);
  const inputs=new Map(), protectedUrls=new Set();
  function request(url,size,cells,protect=false) {
    if (!url) return;
    if (protect) protectedUrls.add(url);
    if (!inputs.has(url)) inputs.set(url,[]);
    inputs.get(url).push({size,cells});
  }
  for (const [key,cells] of Object.entries(coverage.footprints)) {
    if (key==="lightmap") {
      const light=json(join(dist,"bake",pack.area,"manifest.json")).lightmap.phone_1k;
      request(light.url,light.resolution,cells); continue;
    }
    const [mat,variant]=key.split("/"), card=materials[mat].variants[variant], maps=card.maps.phone??card.maps["1k"];
    const file=readFileSync(join(dist,maps.basecolor)), size=[file.readUInt32LE(20),file.readUInt32LE(24)];
    // Cutout coverage, sway and moving water samples extend outside the base-map ID fragments.
    const protect=(!coverage.wholeCards && ["MASK","BLEND"].includes(card.alpha)) || mat==="env-zaan-water";
    for(const name of ["basecolor","normal","orm"]) request(maps[name],size,cells,protect);
    if (mat.endsWith("-projected") && card.detail) {
      const d=materials[card.detail.material]?.variants[card.detail.variant];
      request((d?.maps.phone??d?.maps["1k"])?.basecolor,size,cells,true);
    }
  }
  const dust="chalk-dust-overlay";
  for(const m of pack.maps) if (m.url.includes("/"+dust+"/") && !inputs.has(m.url)) {
    // The dust pattern is globally sampled independently of a surface's base UVs.
    request(m.url,[m.width,m.width],Array(GRID*GRID).fill(0),true);
  }
  const files=[],chunks=[];
  let offset=0, originalBytes=0;
  for (const [url,uses] of inputs) {
    const raw=readFileSync(join(dist,url)), k=new basis.KTX2File(raw);
    try {
      if (!k.isValid() || !k.startTranscoding() || k.getFaces()!==1 || k.getLayers()>1) throw new Error("Unsupported KTX2: "+url);
      const w=k.getWidth(),h=k.getHeight(),target=k.isUASTC()?10:k.getHasAlpha()?1:0;
      const format=target===10?37808:target===1?37496:37492, blockBytes=target===0?8:16;
      const cells=new Int8Array(GRID*GRID).fill(UNSEEN);
      for (const use of uses) {
        const shift=Math.floor(Math.log2(Math.max(w/use.size[0],h/use.size[1])));
        use.cells.forEach((level,index) => {
          if(level<UNSEEN) cells[index]=Math.min(cells[index],Math.max(0,level+shift));
        });
      }
      if (protectedUrls.has(url)) cells.fill(0);
      const start=offset, levels=[];
      for(let mip=0;mip<k.getLevels();mip++) {
        const width=Math.max(1,w>>mip),height=Math.max(1,h>>mip);
        const full=Buffer.alloc(k.getImageTranscodedSizeInBytes(mip,0,0,target));
        if (!k.transcodeImage(full,mip,0,0,target,0,-1,-1)) throw new Error("Transcode failed: "+url);
        const mask=blockMask(width,height,cells,mip);
        if (mask.length*blockBytes !== full.length) throw new Error("Wrong native block count: "+url);
        const {data,stored}=blockRuns(full,mask,blockBytes);
        levels.push({offset,bytes:data.length,width,height,blocks:mask.length,stored});
        chunks.push(data);offset+=data.length;
      }
      originalBytes+=raw.length;
      files.push({url,sourceSha256:hash(raw),format,blockBytes,width:w,height:h,offset:start,bytes:offset-start,levels});
    } finally { k.close(); k.delete(); }
  }
  mkdirSync(out,{recursive:true});
  const bytes=Buffer.concat(chunks);
  const manifest={modelSha256:pack.sha256,track:pack.track,area:pack.area,sourceMapBytes:originalBytes,
    protected:[...protectedUrls],files,sha256:hash(bytes),wire:gzipSync(bytes,{level:9}).length};
  writeFileSync(join(out,"native.bin"),bytes);
  writeFileSync(join(out,"native.json"),JSON.stringify(manifest)+"\n");
  console.log(JSON.stringify({track:pack.track,maps:files.length,wire:manifest.wire,sourceMapBytes:originalBytes,
    manifestWire:gzipSync(Buffer.from(JSON.stringify(manifest)),{level:9}).length}));
}
main().catch(error=>{console.error(error);process.exitCode=1;});
