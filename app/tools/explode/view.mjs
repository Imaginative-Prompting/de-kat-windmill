// Does any layer of the opened mill stand before another, seen from the film's camera? Rasterises each layer's outline at
// 640×360 and says, for every two, how much of the smaller one shares pixels with the other; and where each layer sits in
// the frame.   node tools/explode/view.mjs <mill.glb> [--a 1] [--sail 20] [--cam x,y,z,yaw,pitch,mm]   (from app/)
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { PerspectiveCamera, Vector3 } from "three";
import { loadModel, setState } from "../clash/analyze.ts";
import { piecesOf, windshaftOf } from "./pieces.mjs";
import { fadeKey, opacityOf, placeOf } from "../../src/render/explode-plan.ts";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const file = argv.find((a, i) => !a.startsWith("--") && !argv[i - 1]?.startsWith("--"));
const a = Number(opt("a", 1)), sailDeg = Number(opt("sail", 20)), heading = 191;
const [cx, cy, cz, yaw, pitch, mm] = opt("cam", "-48.18,-53.51,8,42,10.5,30").split(",").map(Number);
const W = 640, H = 360, RAD = Math.PI / 180;

const model = await loadModel(resolve(file), join(app, "../spec/drive.json"));
setState(model, { sailDeg, capYawDeg: 90 - heading, label: "" });
const pose = { windshaft: windshaftOf(model)() };
const cam = new PerspectiveCamera((2 * Math.atan(36 / (W / H) / 2 / mm)) / RAD, W / H, 0.5, 2000);
cam.position.set(cx, cz, -cy);
cam.lookAt(cam.position.clone().add(new Vector3(Math.sin(yaw * RAD) * Math.cos(pitch * RAD), Math.sin(pitch * RAD), -Math.cos(yaw * RAD) * Math.cos(pitch * RAD))));
cam.updateMatrixWorld();

// The ground and what lies round the mill are the stage the layers stand on, not a layer.
const SCENERY = /^(ground|quay|skyline-backdrop|reeds-north|reeds-south|dock|crane|weeg|shed)$/;
const layers = new Map();
const v = [new Vector3(), new Vector3(), new Vector3()];
for (const p of piecesOf(model, 90 - heading)) {
  if (opacityOf(fadeKey(p.group), a) < 0.5 || (p.group === "stay" && SCENERY.test(p.part))) continue;
  const name = p.group.startsWith("thatch:") ? "thatch" : p.group.startsWith("wall:") ? "walls+stage" : p.group.startsWith("roof:") ? "roof" : p.group === "stay" ? "ground floor" : p.group;
  let l = layers.get(name);
  if (!l) layers.set(name, (l = { mask: new Uint8Array(W * H), box: [1e9, 1e9, -1e9, -1e9] }));
  p.matrix.multiplyMatrices(placeOf(p.group, a, pose), p.m.mesh.matrixWorld);
  const pos = p.geometry.attributes.position;
  for (let i = 0; i < pos.count; i += 3) {
    const s = v.map((u, k) => { u.fromBufferAttribute(pos, i + k).applyMatrix4(p.matrix).project(cam); return [(u.x + 1) * W / 2, (1 - u.y) * H / 2]; });
    for (const [x, y] of s) { l.box[0] = Math.min(l.box[0], x); l.box[1] = Math.min(l.box[1], y); l.box[2] = Math.max(l.box[2], x); l.box[3] = Math.max(l.box[3], y); }
    const x0 = Math.max(0, Math.floor(Math.min(s[0][0], s[1][0], s[2][0]))), x1 = Math.min(W - 1, Math.ceil(Math.max(s[0][0], s[1][0], s[2][0])));
    const y0 = Math.max(0, Math.floor(Math.min(s[0][1], s[1][1], s[2][1]))), y1 = Math.min(H - 1, Math.ceil(Math.max(s[0][1], s[1][1], s[2][1])));
    const area = (s[1][0] - s[0][0]) * (s[2][1] - s[0][1]) - (s[1][1] - s[0][1]) * (s[2][0] - s[0][0]);
    if (Math.abs(area) < 1e-9) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((s[1][0] - px) * (s[2][1] - py) - (s[1][1] - py) * (s[2][0] - px)) / area;
      const w1 = ((s[2][0] - px) * (s[0][1] - py) - (s[2][1] - py) * (s[0][0] - px)) / area;
      if (w0 >= 0 && w1 >= 0 && 1 - w0 - w1 >= 0) l.mask[y * W + x] = 1;
    }
  }
}
const names = [...layers.keys()].sort((p, q) => layers.get(p).box[1] - layers.get(q).box[1]);
console.log(`a = ${a}: each layer's span of the frame (0 left/top, 100 right/bottom) and drawn pixels`);
for (const n of names) {
  const l = layers.get(n), px = l.mask.reduce((s, x) => s + x, 0);
  console.log(`  ${n.padEnd(14)} x ${(l.box[0] / W * 100).toFixed(0).padStart(4)}..${(l.box[2] / W * 100).toFixed(0).padEnd(4)} y ${(l.box[1] / H * 100).toFixed(0).padStart(4)}..${(l.box[3] / H * 100).toFixed(0).padEnd(4)} ${px} px`);
}
console.log("shared pixels (percent of the smaller layer):");
const found = [];
for (let i = 0; i < names.length; i++) for (let j = i + 1; j < names.length; j++) {
  const A = layers.get(names[i]).mask, B = layers.get(names[j]).mask;
  let both = 0, na = 0, nb = 0;
  for (let k = 0; k < W * H; k++) { na += A[k]; nb += B[k]; both += A[k] & B[k]; }
  const share = both / Math.max(1, Math.min(na, nb));
  if (share > 0.03) found.push([share, `${names[i]} × ${names[j]}`]);
}
for (const [s, n] of found.sort((p, q) => q[0] - p[0])) console.log(`  ${(s * 100).toFixed(0).padStart(3)} %  ${n}`);
if (!found.length) console.log("  none over 3 %");
