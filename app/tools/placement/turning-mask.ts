// node tools/placement/turning-mask.ts <shipped.glb> <camera> <out.png> [--sheets <review/placement>] [--scale 0.25]
// Where anything that TURNS could be in a camera's view, at any phase (release 10, the review, 2 Dec: a canonical
// track pose of the open pair renders the runners and their frames at rest, the frame at whatever phase they were in,
// so the two disagree there without any camera error). The drive is swept through a full turn of its slowest shaft
// (the spindles, 0.38× the sails: 0–960° of sail in 8° steps) and every mesh that moves with it (shafts, wheels, runner
// frames and runners, chisels, wervelbalken, the brake lever; not the cap, whose yaw is part of the camera's state) is
// projected through the camera as solved (<sheets>/<camera>/objects.json) and depth-tested against everything static
// (a turning part behind a wall turns unseen): white = something turning could be in view there.
// Compare a camera on everything else. Writes only <out.png>.
import { readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { deflateSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { Vector3 } from "three";
import type { BufferGeometry, Mesh } from "three";
import { loadModel, setState } from "../clash/analyze.ts";
import { nodeName } from "../../src/model/mill.ts";

const args = process.argv.slice(2), opt = (k: string, d: string) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : d; };
const [glb, cam, out] = args.filter((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
if (!glb || !cam || !out) { console.error("usage: node tools/placement/turning-mask.ts <shipped.glb> <camera> <out.png> [--sheets <dir>] [--scale 0.25]"); process.exit(2); }
const app = fileURLToPath(new URL("../..", import.meta.url));
const meta = JSON.parse(readFileSync(join(resolve(opt("sheets", join(app, "../review/placement"))), cam, "objects.json"), "utf8"));
const c = meta.camera as { pos: number[]; ypr: number[]; f_mm: number };
const FW = 3840, FH = 2160, scale = Number(opt("scale", "0.25")), W = Math.round(FW * scale), H = Math.round(FH * scale);
const model = await loadModel(resolve(glb), join(app, "../spec/drive.json"));
const turns = (m: (typeof model.meshes)[number]) => !!m.motion && nodeName(m.motion) !== "part:cap";
const turning = model.meshes.filter(turns).map((m) => m.mesh as Mesh), still = model.meshes.filter((m) => !turns(m)).map((m) => m.mesh as Mesh);
// The camera as pixelRay builds it (Blender, Z up), the other way: a world point (glTF) to the pixel.
const [yaw, pitch, roll] = c.ypr.map((d) => (d * Math.PI) / 180);
const fwd = new Vector3(Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch));
const r0 = new Vector3().crossVectors(fwd, new Vector3(0, 0, 1)).normalize(), u0 = new Vector3().crossVectors(r0, fwd);
const right = r0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(u0, Math.sin(roll));
const up = u0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(r0, -Math.sin(roll));
const fpx = (c.f_mm / 36) * FW, pos = new Vector3(...c.pos), NEAR = 0.05;
const camOf = (g: Vector3) => { const d = new Vector3(g.x, -g.z, g.y).sub(pos); return [d.dot(right), d.dot(up), d.dot(fwd)] as [number, number, number]; };
const mask = new Uint8Array(W * H), depth = new Float32Array(W * H).fill(Infinity);
let pass: "static" | "turning" = "static";
// Fill a convex polygon (screen x, y, camera depth z), perspective-correct depth: the static pass keeps the nearest
// depth, the turning pass marks pixels where it's nearer than anything static.
const fill = (P: [number, number, number][]) => {
  for (let k = 1; k + 1 < P.length; k++) {
    const [a, b, d] = [P[0], P[k], P[k + 1]];
    const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0], d[0]))), x1 = Math.min(W - 1, Math.ceil(Math.max(a[0], b[0], d[0])));
    const y0 = Math.max(0, Math.floor(Math.min(a[1], b[1], d[1]))), y1 = Math.min(H - 1, Math.ceil(Math.max(a[1], b[1], d[1])));
    if (x0 > x1 || y0 > y1) continue;
    const area = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]);
    if (Math.abs(area) < 1e-9) continue;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((b[0] - px) * (d[1] - py) - (b[1] - py) * (d[0] - px)) / area, w1 = ((d[0] - px) * (a[1] - py) - (d[1] - py) * (a[0] - px)) / area;
      if (w0 < -1e-6 || w1 < -1e-6 || w0 + w1 > 1 + 1e-6) continue;
      const z = 1 / (w0 / a[2] + w1 / b[2] + (1 - w0 - w1) / d[2]), i = y * W + x;
      if (pass === "static") { if (z < depth[i]) depth[i] = z; } else if (z < depth[i] - 0.02) mask[i] = 255;
    }
  }
};
const v = [new Vector3(), new Vector3(), new Vector3()];
let tris = 0;
const draw = (meshes: Mesh[]) => {
  for (const m of meshes) {
    const g = m.geometry as BufferGeometry, P = g.attributes.position, I = g.index;
    const n = I ? I.count : P.count;
    for (let t = 0; t < n; t += 3) {
      for (let j = 0; j < 3; j++) v[j].fromBufferAttribute(P, I ? I.getX(t + j) : t + j).applyMatrix4(m.matrixWorld);
      // Clip against the near plane, then project (a frame passing next to the lens still masks).
      const cs = v.map(camOf); const poly: [number, number, number][] = [];
      for (let j = 0; j < 3; j++) {
        const p = cs[j], q = cs[(j + 1) % 3];
        if (p[2] >= NEAR) poly.push(p);
        if ((p[2] >= NEAR) !== (q[2] >= NEAR)) { const k = (NEAR - p[2]) / (q[2] - p[2]); poly.push([p[0] + k * (q[0] - p[0]), p[1] + k * (q[1] - p[1]), NEAR]); }
      }
      if (poly.length < 3) continue;
      fill(poly.map((p) => [(FW / 2 + (fpx * p[0]) / p[2]) * scale, (FH / 2 - (fpx * p[1]) / p[2]) * scale, p[2]]));
      tris++;
    }
  }
};
setState(model, { sailDeg: 0, capYawDeg: meta.camera.capYawDeg ?? 0, label: "static" });
draw(still);
pass = "turning";
for (let s = 0; s <= 960; s += 8) { setState(model, { sailDeg: s, capYawDeg: meta.camera.capYawDeg ?? 0, label: "sweep" }); draw(turning); }
// An 8-bit greyscale PNG.
const raw = Buffer.alloc((W + 1) * H);
for (let y = 0; y < H; y++) { raw[y * (W + 1)] = 0; Buffer.from(mask.buffer, y * W, W).copy(raw, y * (W + 1) + 1); }
const crcT = Array.from({ length: 256 }, (_, n) => { let c2 = n; for (let k = 0; k < 8; k++) c2 = c2 & 1 ? 0xedb88320 ^ (c2 >>> 1) : c2 >>> 1; return c2 >>> 0; });
const crc = (b: Buffer) => { let c2 = 0xffffffff; for (const x of b) c2 = crcT[(c2 ^ x) & 0xff] ^ (c2 >>> 8); return (c2 ^ 0xffffffff) >>> 0; };
const chunk = (type: string, data: Buffer) => { const l = Buffer.alloc(4); l.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]); const cr = Buffer.alloc(4); cr.writeUInt32BE(crc(td)); return Buffer.concat([l, td, cr]); };
const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(W, 0); ihdr.writeUInt32BE(H, 4); ihdr[8] = 8; ihdr[9] = 0;
writeFileSync(out, Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]));
const share = mask.reduce((a, x) => a + (x ? 1 : 0), 0) / mask.length;
console.log(`${cam}: ${turning.length} turning meshes over 121 drive phases (and ${still.length} static ones in front), ${tris} triangles drawn; ${(share * 100).toFixed(1)}% of the frame could be turning -> ${out} (${W}x${H})`);
