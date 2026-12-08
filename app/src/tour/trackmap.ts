// node src/tour/trackmap.ts --out <dir> [--glb <file.glb>]  (no browser, no GPU)
// For each track, a top-down clearance map at the track's height: white = open (≥1 m to the nearest surface), black =
// solid, with the track's curve (orange), its control points (blue), its look target (vermillion) and the tightest spot
// (circled). The way to fit the tracks to a new export of the model.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { deflateSync } from "node:zlib";
import { CatmullRomCurve3, Group, Vector3 } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { indexMill, standinMill } from "../model/mill.ts";
import type { Mill } from "../model/mill.ts";
import { makeProbe } from "../model/probe.ts";
import { phasedClearance, phasedRoom } from "../model/phased.ts";
import { Rig } from "../model/rig.ts";
import type { DriveSpec } from "../drive/drive.ts";
import { buildTracks } from "./tracks.ts";
import type { Track } from "./types.ts";

const args = Object.fromEntries(process.argv.slice(2).reduce<[string, string][]>((a, x, i, all) => (x.startsWith("--") ? [...a, [x.slice(2), all[i + 1] ?? ""]] : a), []));
if (!args.out) { console.error("usage: node src/tour/trackmap.ts --out <dir> [--glb <file.glb>] [--track <id>]"); process.exit(2); }
const out = resolve(args.out);
mkdirSync(out, { recursive: true });

let mill: Mill;
if (args.glb) {
  const buf = readFileSync(args.glb);
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), "");
  const root = new Group();
  root.add(gltf.scene);
  mill = indexMill(root, "glb", args.glb);
} else mill = standinMill();
mill.root.updateMatrixWorld(true);
const probe = makeProbe(mill);
const rig = new Rig(mill, JSON.parse(readFileSync(new URL("../../../spec/drive.json", import.meta.url), "utf8")) as DriveSpec);
const room = phasedRoom(rig, probe, 8);
const tb = performance.now();
const tracks = buildTracks(mill, { room });
console.log(`tracks built and fitted in ${Math.round(performance.now() - tb)} ms (node)`);

const OKABE = { orange: [230, 159, 0], blue: [0, 114, 178], verm: [213, 94, 0], sky: [86, 180, 233] } as const;

for (const t of tracks) {
  if (args.track && t.id !== args.track) continue;
  const curve = new CatmullRomCurve3(t.points.map((p) => new Vector3(...p)), t.kind === "loop", "centripetal");
  const samples = curve.getSpacedPoints(400);
  const target = t.look.target ? new Vector3(...t.look.target) : null;
  const xs = samples.map((p) => p.x).concat(target ? [target.x] : []);
  const zs = samples.map((p) => p.z).concat(target ? [target.z] : []);
  const pad = 2.5;
  const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, z0 = Math.min(...zs) - pad, z1 = Math.max(...zs) + pad;
  // About 220 px across whatever the track's size (6 cm a pixel for the interior ones).
  const RES = Math.min(0.5, Math.max(0.06, Math.max(x1 - x0, z1 - z0) / 220));
  const W = Math.ceil((x1 - x0) / RES), H = Math.ceil((z1 - z0) / RES);
  const y = samples.reduce((a, p) => a + p.y, 0) / samples.length;
  const spiral = Math.max(...samples.map((p) => p.y)) - Math.min(...samples.map((p) => p.y)) > 1.5;
  const img = new Uint8Array(W * H * 3);
  const p = new Vector3();
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    p.set(x0 + (i + 0.5) * RES, y, z0 + (j + 0.5) * RES);
    // For a spiral, the slice follows the nearest point of the track's height.
    if (spiral) {
      let best = Infinity;
      for (const s of samples) { const d = (s.x - p.x) ** 2 + (s.z - p.z) ** 2; if (d < best) { best = d; p.y = s.y; } }
    }
    const c = probe.clearance(p, 1.0);
    const g = Math.round(255 * Math.min(1, c / 1.0) ** 0.7);
    img.set([g, g, g], (j * W + i) * 3);
  }
  const plot = (q: Vector3, col: readonly number[], r: number, ring = false) => {
    const ci = (q.x - x0) / RES, cj = (q.z - z0) / RES;
    for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
      const d = Math.hypot(di, dj);
      if (ring ? Math.abs(d - r) > 1 : d > r) continue;
      const i = Math.round(ci + di), j = Math.round(cj + dj);
      if (i >= 0 && j >= 0 && i < W && j < H) img.set(col, (j * W + i) * 3);
    }
  };
  let worst = samples[0], worstC = Infinity;
  for (const s of samples) {
    const c = phasedClearance(rig, probe, s, 1.5, 8);
    if (c < worstC) { worstC = c; worst = s; }
    plot(s, OKABE.orange, 1);
  }
  for (const q of t.points) plot(new Vector3(...q), OKABE.blue, 3);
  if (target) plot(target, OKABE.verm, 4);
  plot(worst, OKABE.sky, 9, true);
  const file = join(out, `${t.id}.png`);
  writeFileSync(file, png(W, H, img));
  console.log(`${t.id.padEnd(18)} ${t.kind.padEnd(4)} ${String(t.points.length).padStart(2)} pts  y ${y.toFixed(2)}${spiral ? " (spiral)" : ""}  tightest ${worstC.toFixed(2)} m at (${worst.x.toFixed(2)}, ${worst.y.toFixed(2)}, ${worst.z.toFixed(2)})  ${W}×${H}px, 1 px = ${(RES * 100).toFixed(0)} cm`);
}

function png(w: number, h: number, rgb: Uint8Array): Buffer {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let j = 0; j < h; j++) { raw[j * (w * 3 + 1)] = 0; Buffer.from(rgb.buffer, j * w * 3, w * 3).copy(raw, j * (w * 3 + 1) + 1); }
  const chunk = (type: string, data: Buffer) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td) >>> 0);
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

function crc32(b: Buffer): number {
  let c = ~0;
  for (let i = 0; i < b.length; i++) { c ^= b[i]; for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1)); }
  return ~c;
}

void ({} as Track);
