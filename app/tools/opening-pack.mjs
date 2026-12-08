// Measure an actual track-start geometry and texture pack from a release. The spherical samples
// are a candidate visibility set. Coverage, animation and handoff still require image proofs.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Box3, BufferGeometry, DoubleSide, Float32BufferAttribute, Ray, Triangle, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { read, write } from "three/examples/jsm/libs/ktx-parse.module.js";
import { MeshBVH } from "three-mesh-bvh";
import { indexMeshes } from "../src/render/visible.ts";
import { indexMill, nodeName } from "../src/model/mill.ts";
import { Rig } from "../src/model/rig.ts";
import { TourCamera } from "../src/tour/tour-camera.ts";
import { SailCloth } from "../src/render/cloth.ts";
import { fullCloth } from "../src/sim/sails.ts";
import { headingToYaw } from "../src/drive/drive.ts";
import { START_HEADING_DEG } from "../src/config.ts";
import { dress, DUST, MAPS, variantForPart } from "../src/render/library-map.ts";
import { gzipBody } from "../../tools/serve/encoding.mjs";
import { checkOpeningPack } from "../../tools/perf/opening-integrity.mjs";
import { openingProbeCoverage } from "./opening-probes.mjs";
import { geometrySubset } from "./opening-geometry.mjs";

const [distArg, trackId, areaId, outArg] = process.argv.slice(2);
const probeWitness=process.argv.includes("--probe-witness");
const triangles = process.argv.includes("--triangles");
const recipeIndex = process.argv.indexOf("--recipe");
const snapshot = recipeIndex<0 ? null : JSON.parse(readFileSync(process.argv[recipeIndex+1]));
if (!outArg) throw new Error("Use: node app/tools/opening-pack.mjs DIST TRACK AREA OUTPUT_DIR");
const dist = resolve(distArg);
const readJson = (name) => JSON.parse(readFileSync(join(dist, name), "utf8"));
const hash = (bytes) => createHash("sha256").update(bytes).digest("hex");
const source = readFileSync(join(dist, "models/mill-grey.glb"));
const sha256 = hash(source);
const tracks = readJson("models/mill-grey.tracks.json");
if (tracks.sha256 !== sha256) throw new Error("Camera tracks are stale for these model bytes");
const track = tracks.tracks.find((t) => t.id === trackId);
const area = readJson("models/bake/index.json").areas.find((a) => a.area === areaId);
if (!track || !area) throw new Error("Unknown track or bake area");
if(snapshot && (snapshot.track!==trackId || snapshot.modelSha256!==sha256 || snapshot.recipe.area!==areaId || (!snapshot.recipe.reflected && !probeWitness)))
  throw Error("Mirror coverage requires a matching canonical snapshot");
const mirrorSet=snapshot?.recipe.reflected && Object.fromEntries(Object.entries(snapshot.recipe.reflected).map(([kind,ids])=>[kind,new Set(ids)]));
const bakeBytes = readFileSync(join(dist, area.glb));
const load = (b) => new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), "");
const [live, baked] = await Promise.all([load(source), load(bakeBytes)]);
indexMeshes(live.scene);
indexMeshes(baked.scene);
const mill = indexMill(live.scene, "glb");
const rig = new Rig(mill, JSON.parse(readFileSync(fileURLToPath(new URL("../../spec/drive.json", import.meta.url)), "utf8")));
rig.drive.capYaw = rig.drive.targetCapYaw = headingToYaw(START_HEADING_DEG);
rig.apply();
new SailCloth(mill.parts).apply(fullCloth);
mill.root.updateMatrixWorld(true);
baked.scene.updateMatrixWorld(true);
const tour = new TourCamera(tracks.tracks, { cap: () => rig.capFrame() }, () => false);
tour.aspect = 390 / 844;
tour.setTrack(trackId, { instant: true });
const pose = tour.designedPose(track.id, track.start ?? 0);
const focalPx = 1688 / (2 * Math.tan(tour.effectiveFov(pose.fov) * Math.PI / 360));
const catalog=readJson("textures/library.json"),lib=catalog.materials;
const units = new Set(area.units), movers = new Set(rig.movers());
const probeCoverage=probeWitness && snapshot?.recipe.packedProbes && openingProbeCoverage(snapshot.recipe.packedProbes.grids,movers,mill.parts.get("cap"));
const meshes = [], v = new Vector3();
const underMover = (n) => { for (let p = n; p; p = p.parent) if (movers.has(p)) return true; return false; };
function owner(mesh, prefix) {
  for (let p = mesh; p; p = p.parent) if (nodeName(p).startsWith(prefix)) return nodeName(p).slice(prefix.length);
  return "";
}
for (const [kind, gltf] of [["live", live], ["bake", baked]]) {
  gltf.scene.traverseVisible((m) => {
    if (!m.isMesh) return;
    const assoc = gltf.parser.associations.get(m);
    if (assoc?.meshes === undefined || assoc.primitives === undefined) throw new Error("Drawable missing its source primitive");
    const part = kind === "live" ? owner(m, "part:") : owner(m, "unit:").split("|")[0];
    const moving = kind === "live" ? underMover(m) : underMover(mill.parts.get(part));
    const box = new Box3().setFromObject(m);
    const dressed = dress({ part, material: m.material.name, extras: m.material.userData, hasUv0: !!m.geometry.attributes.uv }, box.getCenter(v).y < 3.5);
    const pick = kind === "bake" ? owner(m, "unit:").split("|")[1] : dressed.pick && `${dressed.pick.material}/${dressed.pick.variant}`;
    if (kind === "bake" ? moving : !moving && units.has(`${part}|${pick}`)) return;
    const [mat, variant] = (pick ?? "").split("/");
    const material = lib[mat], authored = material?.variants[variant];
    const card = authored && variantForPart(authored, part);
    if(pick && !card)throw Error("Missing shipped material "+pick+" for "+part);
    const permeable = moving || m.material.transparent || card?.alpha === "MASK" || card?.alpha === "BLEND" || mat.endsWith("-glass");
    const mirrorEligible=mirrorSet ? mirrorSet[kind].has(m.userData.meshIndex) : true;
    meshes.push({ kind, id: `${assoc.meshes}/${assoc.primitives}`, part, pick, card, material, moving, permeable, mesh: m, mirrorEligible, seen: false, faces: new Set(), width: 0 });
  });
}
const tris = meshes.reduce((n, r) => n + r.mesh.geometry.index.count / 3, 0);
const xyz = new Float32Array(tris * 9), owners = new Uint32Array(tris);
let offset = 0;
for (const [id, row] of meshes.entries()) {
  const g = row.mesh.geometry;
  for (let i = 0; i < g.index.count; i++) {
    v.fromBufferAttribute(g.attributes.position, g.index.getX(i)).applyMatrix4(row.mesh.matrixWorld).toArray(xyz, offset);
    owners[Math.floor(offset / 9)] = id;
    offset += 3;
  }
}
const world = new BufferGeometry();
world.setAttribute("position", new Float32BufferAttribute(xyz, 3));
const bvh = new MeshBVH(world, { indirect: true });
const ray = new Ray(), eye = pose.position, nd = 192;
const uvA = new Vector3(), uvB = new Vector3(), uvC = new Vector3();
const pa = new Vector3(), pb = new Vector3(), pc = new Vector3();
const lightTiles=new Uint32Array(32), bary=new Vector3();
const surfaceScale = new Float32Array(tris).fill(-1);
function sample(direction, origin, reflected, forward = false) {
  ray.set(origin, direction.normalize());
  const hits = bvh.raycast(ray, DoubleSide, 0.04, 500).sort((a,b) => a.distance - b.distance);
  let seesWater=false;
  for (const h of hits) {
    const row = meshes[owners[h.faceIndex]];
    if (reflected && (!row.mirrorEligible || row.part === "water" || h.point.y < waterY)) continue;
    if (reflected) row.mirrorSeen=true;
    if (row.part==="water")seesWater=true;
    // Include every sampled unbaked surface, even a stationary surface seen
    // only in the mirror. Enlarge each hit by its spherical ray-bin footprint.
    if(probeCoverage && row.kind==="live") {
      const sway=row.pick?.startsWith("env-foreground-reeds/") ? 1 : 0;
      probeCoverage.hit(h.point,0.02 + sway + h.distance*2*Math.SQRT2/nd);
    }
    row.seen = true;
    if(forward)row.forwardSamples=(row.forwardSamples??0)+1;
    row.faces.add(h.faceIndex - row.firstFace);
    // Conservative surface texel demand from the longest world-space distance per unit UV.
    const geom = row.mesh.geometry, uv = geom.attributes.uv;
    if(forward && row.kind==="bake" && geom.attributes.uv1){
      const face=h.faceIndex*9, faceIndex=(h.faceIndex-row.firstFace)*3;
      pa.fromArray(xyz,face);pb.fromArray(xyz,face+3);pc.fromArray(xyz,face+6);
      if(Triangle.getBarycoord(h.point,pa,pb,pc,bary)){
        const a=geom.index.getX(faceIndex),b=geom.index.getX(faceIndex+1),c=geom.index.getX(faceIndex+2),t=geom.attributes.uv1;
        const cell=v=>Math.max(0,Math.min(31,Math.floor(v*32)));
        const x=cell(t.getX(a)*bary.x+t.getX(b)*bary.y+t.getX(c)*bary.z);
        const y=cell(t.getY(a)*bary.x+t.getY(b)*bary.y+t.getY(c)*bary.z);
        lightTiles[y]|=1<<x;
      }
    }
    if (uv && surfaceScale[h.faceIndex] < 0) {
      surfaceScale[h.faceIndex] = 0;
      const i = h.faceIndex * 9;
      pa.fromArray(xyz, i); pb.fromArray(xyz, i+3).sub(pa); pc.fromArray(xyz, i+6).sub(pa);
      const local = h.faceIndex - row.firstFace;
      const indices = [0,1,2].map((j) => geom.index.getX(local * 3 + j));
      for (const [k,q] of [uvA,uvB,uvC].entries()) q.set(uv.getX(indices[k]),uv.getY(indices[k]),0);
      uvB.sub(uvA); uvC.sub(uvA);
      const det = uvB.x * uvC.y - uvC.x * uvB.y;
      if (Math.abs(det) > 1e-10) {
        const du = pb.clone().multiplyScalar(uvC.y).addScaledVector(pc,-uvB.y).length() / Math.abs(det);
        const dv = pc.clone().multiplyScalar(uvB.x).addScaledVector(pb,-uvC.x).length() / Math.abs(det);
        surfaceScale[h.faceIndex] = Math.max(du,dv);
      }
    }
    const metres = uv ? surfaceScale[h.faceIndex] : Math.max(...(row.material?.scale_m ?? [1]));
    row.width = Math.max(row.width, focalPx * metres / h.distance);
    // Historical comparison packets predate the recorded mirror layer. A
    // surface outside that layer cannot hide probe receivers farther along the ray.
    if (!row.permeable && !(probeWitness && reflected && !mirrorSet)) break;
  }
  return seesWater;
}
let first = 0;
for (const row of meshes) { row.firstFace = first; first += row.mesh.geometry.index.count / 3; }
const water = mill.parts.get("water");
const waterY = water ? new Box3().setFromObject(water).max.y : -Infinity;
const mirrorEye = eye.clone(); mirrorEye.y = 2 * waterY - eye.y;
const d = new Vector3();
for (let face = 0; face < 6; face++) for (let y = 0; y < nd; y++) for (let x = 0; x < nd; x++) {
  const u = (x+0.5)*2/nd-1, w = (y+0.5)*2/nd-1;
  const axis = face >> 1, sign = face % 2 ? -1 : 1;
  d.set(0,0,0).setComponent(axis, sign).setComponent((axis+1)%3,u).setComponent((axis+2)%3,w);
  sample(d, eye, false);
  if (water && mirrorEye.y < waterY && d.y > 0) sample(d, mirrorEye, true);
}
// A dense forward pass resolves the thin sail lattice and the skyline at actual portrait framing.
for (let y = 0; y < 844; y++) for (let x = 0; x < 390; x++) {
  d.set((2*x+1-390)/focalPx, (844-2*y-1)/focalPx,-1).applyQuaternion(pose.quaternion);
  if(sample(d, eye, false, true) && d.y<0 && mirrorEye.y<waterY){
    d.y=-d.y;
    sample(d,mirrorEye,true,true);
  }
}
if(probeWitness){
  if(!probeCoverage)throw Error("Probe witness requires a captured atlas");
  for(const r of meshes)if(r.kind==="live" && r.seen && r.moving)probeCoverage.animated(r.mesh);
  const probeGrids=probeCoverage.names();
  writeFileSync(outArg,JSON.stringify({model:sha256,track:trackId,probeGrids})+"\n");
  process.exit(0);
}
const out = join(resolve(outArg), sha256, trackId);
mkdirSync(out, { recursive: true });
const files = [], counts = {};
for (const [kind, bytes] of [["live", source], ["bake", bakeBytes]]) {
  const selected = new Map();
  for (const r of meshes.filter((r)=>r.kind===kind && r.seen)) {
    if (!triangles || r.moving) { selected.set(r.id,null); continue; }
    if (selected.has(r.id) && selected.get(r.id)===null) continue;
    const idx=r.mesh.geometry.index, vertices=new Set();
    for (const face of r.faces) for (let j=0;j<3;j++) vertices.add(idx.getX(face*3+j));
    const faces=selected.get(r.id)??new Set();
    // Keep a topology ring around the samples for thin edges and between-pixel coverage.
    for(let i=0;i<idx.count;i+=3) if (vertices.has(idx.getX(i)) || vertices.has(idx.getX(i+1)) || vertices.has(idx.getX(i+2))) faces.add(i/3);
    selected.set(r.id,faces);
  }
  const subset = await geometrySubset(bytes, selected, process.argv.includes("--quantize"));
  const name = kind + ".glb";
  writeFileSync(join(out,name),subset);
  files.push({ path:name, sha256:hash(subset), bytes:subset.length, wire:gzipBody(subset).length });
  counts[kind] = selected.size;
}
const need = new Map(), forwardSamples=new Map();
const mirrorSize=new Map(),previewSize=new Map();
function use(url,width,samples=0) {
  if (!url)return;
  need.set(url,Math.max(need.get(url)??0,width));
  forwardSamples.set(url,(forwardSamples.get(url)??0)+samples);
}
for (const row of meshes.filter((r) => r.seen && r.card)) {
  const size = Math.max(32,row.width);
  const keep = row.part === "water" || ["BLEND","MASK"].includes(row.card.alpha);
  const tier = row.card.maps.phone ?? row.card.maps["1k"] ?? {};
  for (const kind of MAPS) {
    const url=tier[kind];
    use(url, keep ? Infinity : size,row.forwardSamples);
    if(row.mirrorSeen && url && ["basecolor","orm"].includes(kind)){
      const preview=row.card.maps.preview?.[kind];
      if(preview && !previewSize.has(preview)){
        const k=readFileSync(join(dist,preview));
        previewSize.set(preview,Math.max(k.readUInt32LE(20),k.readUInt32LE(24)));
      }
      mirrorSize.set(url,Math.max(mirrorSize.get(url)??0,previewSize.get(preview)??128));
    }
  }
  const partner = row.card.detail;
  const reed=row.pick==="exterior-projected/thatch-body" || row.pick.startsWith("ext-reed-thatch/");
  if(reed && catalog.reedPhoto)use(catalog.reedPhoto,size,row.forwardSamples);
  else if (partner && row.pick.split("/")[0].endsWith("-projected")) use(lib[partner.material]?.variants[partner.variant]?.maps.phone?.basecolor,size,row.forwardSamples);
}
const dust=lib[DUST.material]?.variants[DUST.variant]?.maps.phone?.basecolor;
use(dust,128);
const manifest = readJson(`bake/${areaId}/manifest.json`);
use(manifest.lightmap.phone_1k.url,1024);
const maps = [], textures = [];
for (const [url,width] of need) {
  const original = readFileSync(join(dist,url)), k = read(original);
  let drop = 0;
  while (drop+1 < k.levels.length && Math.max(k.pixelWidth,k.pixelHeight) / 2**(drop+1) >= width) drop++;
  if (drop) {
    k.pixelWidth = Math.max(1,k.pixelWidth >> drop); k.pixelHeight = Math.max(1,k.pixelHeight >> drop);
    k.levels = k.levels.slice(drop); k.levelCount = k.levels.length;
    if (k.globalData) k.globalData.imageDescs = k.globalData.imageDescs.slice(drop);
  }
  const b = drop ? Buffer.from(write(k)) : original;
  maps.push({url, forwardSamples:url===dust ? undefined : forwardSamples.get(url)??0, mirrorMinSize:mirrorSize.get(url), sourceSha256: hash(original), width:k.pixelWidth, bytes:b.length, offset:textures.reduce((n,x)=>n+x.length,0)});
  textures.push(b);
}
const tex = Buffer.concat(textures);
writeFileSync(join(out,"maps.bin"),tex);
files.push({path:"maps.bin",sha256:hash(tex),bytes:tex.length,wire:gzipBody(tex).length});
const inputs = ["models/mill-grey.tracks.json", "models/bake/index.json", area.glb, "textures/library.json", "env/lighting.json",
  `bake/${areaId}/manifest.json`, manifest.probes.url, ...(manifest.extra_probes ?? []).map((p) => p.url)]
  .map((path) => ({ path, sha256: hash(readFileSync(join(dist, path))) }));
const observedTriangles = surfaceScale.reduce((n, scale) => n + Number(scale >= 0), 0);
const wholePrimitiveTriangles = meshes.filter((r) => r.seen).reduce((n, r) => n + r.mesh.geometry.index.count / 3, 0);
const materialIndices = {live:{},bake:{}};
for(const row of meshes.filter(r=>r.seen)) {
  materialIndices[row.kind][row.part+"|"+row.id] = row.mesh.userData.meshIndex;
}
const report = {sha256,inputs,materialIndices,forwardLightmapTiles:Array.from(lightTiles),observedTriangles,wholePrimitiveTriangles,track:trackId,area:areaId,bakeSha256:hash(bakeBytes),eye:eye.toArray(),sphericalFacePixels:nd,denseForward:[390,844],counts,files,maps,wire:files.reduce((n,f)=>n+f.wire,0)};
writeFileSync(join(out,"manifest.json"),JSON.stringify(report,null,1)+"\n");
checkOpeningPack(dist, out, trackId, sha256);
console.log(JSON.stringify({...report,inputs:inputs.length,maps:maps.length}));
