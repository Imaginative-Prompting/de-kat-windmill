// node tools/uv-density.ts <file.glb> : the UV density of every material the model dressed, as the app loads it (three's
// GLTFLoader with the meshopt decoder, so a pack's quantized UVs are measured as they'll be sampled), and the contract's
// verdict (src/render/uv-density.ts). The asset step runs the same on the packed GLB and fails the build on any failure.

import { readFileSync } from "node:fs";
import { Group, Vector3 } from "three";
import type { BufferAttribute, Mesh } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { modelPick } from "../src/render/library-map.ts";
import { DensityTally, densityFailures, triangleGradient } from "../src/render/uv-density.ts";
import type { MaterialDensity } from "../src/render/uv-density.ts";

(globalThis as { self?: unknown }).self ??= globalThis;

export async function uvDensities(file: string): Promise<MaterialDensity[]> {
  const b = readFileSync(file);
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, "");
  const root = new Group();
  root.add(gltf.scene);
  root.updateMatrixWorld(true);
  const tally = new DensityTally();
  const p = [new Vector3(), new Vector3(), new Vector3()];
  // Grain UVs (TEXCOORD_2) per material: meshes with and without, and whether the model gave their size.
  const grain = new Map<string, { with: number; without: number; sized: boolean; projected: boolean }>();
  // One UV set's triangles into the tally.
  const measure = (m: Mesh, uv: BufferAttribute, key: string, scaleM: [number, number] | undefined, uvSet?: 2) => {
    const g = m.geometry, pos = g.attributes.position as BufferAttribute, idx = g.index;
    const n = idx ? idx.count : pos.count;
    for (let i = 0; i + 2 < n; i += 3) {
      const v = [0, 1, 2].map((k) => (idx ? idx.getX(i + k) : i + k));
      v.forEach((vi, k) => p[k].fromBufferAttribute(pos, vi).applyMatrix4(m.matrixWorld));
      const t = v.map((vi) => [uv.getX(vi), uv.getY(vi)] as const);
      const grad = triangleGradient([p[0].x, p[0].y, p[0].z], [p[1].x, p[1].y, p[1].z], [p[2].x, p[2].y, p[2].z], t[0], t[1], t[2]);
      if (grad) tally.add(key, scaleM, grad, uvSet);
    }
  };
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    for (const mat of [m.material].flat()) {
      const pick = modelPick(mat.userData);
      if (!pick || pick === "malformed") continue;
      const g = m.geometry, uv = g.attributes.uv as BufferAttribute | undefined, uv2 = g.attributes.uv2 as BufferAttribute | undefined;
      const key = `${pick.material}/${pick.variant}`;
      const projected = /-projected$/.test(pick.material);
      if (uv2 || pick.uv2ScaleM || projected) {
        const gr = grain.get(key) ?? { with: 0, without: 0, sized: false, projected };
        if (uv2) gr.with++; else gr.without++;
        gr.sized ||= !!pick.uv2ScaleM;
        grain.set(key, gr);
        if (uv2) measure(m, uv2, `${key} TEXCOORD_2`, pick.uv2ScaleM, 2);
      }
      if (!uv) continue; // the materials check reports a model pick without TEXCOORD_0
      measure(m, uv, key, pick.uvScaleM);
    }
  });
  const findings: MaterialDensity[] = [];
  for (const [key, gr] of grain) {
    const f = gr.with && gr.without ? "partial" : gr.with && !gr.sized ? "unsized" : !gr.with && gr.sized ? "unused" : !gr.with && gr.projected ? "absent" : null;
    if (f) findings.push({ key: `${key} TEXCOORD_2`, uvSet: 2, grain: f, triangles: 0, area: 0, u: 0, v: 0, degenerateShare: 0 });
  }
  return [...tally.results(), ...findings];
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const file = process.argv[2];
  if (!file) { console.error("usage: node tools/uv-density.ts <file.glb>"); process.exit(2); }
  const list = await uvDensities(file);
  for (const d of list) {
    if (d.grain) { console.log(`${d.key.padEnd(36)} grain UVs: ${d.grain}`); continue; }
    const want = d.scaleM ? `wants ${(1 / d.scaleM[0]).toFixed(3)}, ${(1 / d.scaleM[1]).toFixed(3)}` : "0..1 chart";
    console.log(`${d.key.padEnd(36)} u ${d.u.toFixed(3)}  v ${d.v.toFixed(3)}  (${want}; ${d.triangles} tris, ${d.area.toFixed(1)} m², degenerate ${Math.round(d.degenerateShare * 100)}%)`);
  }
  const f = densityFailures(list);
  console.log(f.length ? `FAIL:\n  ${f.join("\n  ")}` : "uv density: ok");
  process.exit(f.length ? 1 : 0);
}
