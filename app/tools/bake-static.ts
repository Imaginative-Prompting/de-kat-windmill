// node tools/bake-static.ts <area-dir> <shipped.glb> <out.glb> [--report <file.json>]
// WP-23: from one of the bake's baked areas (app/public/bake/<area>/: manifest.json and mill-<area>.glb, a
// whole mill with lightmap UVs on that area's static meshes), keep what the app lights with that area's lightmap: for
// each static part the manifest lists, its meshes grouped by the library material they wear (extras.library), with
// their material UVs (TEXCOORD_0), lightmap UVs (TEXCOORD_1) and, on a camera-projected part, its grain UVs
// (TEXCOORD_2, contract faf953c: the detail blend's), as float. A unit (part, material) is kept only when the
// shipped model (the packed GLB the app loads) has the same unit and the two surfaces match both ways within 1 mm (at
// points 2 cm apart over each, not just the vertices: a cut opening moves no vertex off the other surface;
// tools/bake-surface.ts): the
// geometry the clash gate checked is the geometry shown. A unit that doesn't match, or has no lightmap UVs, is left out
// and named (the app keeps lighting it live); a bake that lags a model change degrades to unbaked, never to wrong.
// Output: one node per unit, named `unit:<part>|<material>/<variant>`, in the GLB scene's frame, meshopt-packed.

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Document, NodeIO } from "@gltf-transform/core";
import { Group, Matrix3, Vector3 } from "three";
import type { BufferAttribute, Mesh, Object3D } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { offSurface } from "./bake-surface.ts";

(globalThis as { self?: unknown }).self ??= globalThis;

const args = process.argv.slice(2);
const [areaDir, shippedFile, outFile] = args.filter((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--"));
const reportFile = args.includes("--report") ? args[args.indexOf("--report") + 1] : null;
if (!areaDir || !shippedFile || !outFile) { console.error("usage: node tools/bake-static.ts <area-dir> <shipped.glb> <out.glb> [--report <file.json>]"); process.exit(2); }
const manifest = JSON.parse(readFileSync(join(areaDir, "manifest.json"), "utf8")) as { area: string; static_objects: string[]; glb: { url: string } };
/**
 * How far a baked surface may lie from the shipped one: 1 mm, or the pack's own guarantee if that is looser. The packer
 * (tools/pack) promises every corner within half a cell diagonal of the 16-bit grid over the largest mesh, sqrt(3)
 * extent / (2 * 65535) (tools/pack/fidelity.mjs): with the shore's 119 m quay that is 1.57 mm, and a fixed 1 mm left the
 * quay lit live at 1.1 mm (1 Dec, release 3) though the pack had placed it within its contract. Set from the bake's
 * meshes once loaded.
 */
let TOL = 0.001;

const load = async (file: string) => {
  const b = readFileSync(file);
  const g = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer, "");
  const root = new Group();
  root.add(g.scene);
  root.updateMatrixWorld(true);
  return root;
};
const nameOf = (o: Object3D) => (o.userData?.name as string | undefined) ?? o.name;
const partOf = (o: Object3D) => { for (let p: Object3D | null = o; p; p = p.parent) { const n = nameOf(p); if (n?.startsWith("part:")) return n.slice(5); } return ""; };
const pickOf = (m: Mesh) => { const l = (m.material as { userData?: { library?: { material?: string; variant?: string } } }).userData?.library; return l?.material && l.variant ? `${l.material}/${l.variant}` : null; };

/** Meshes by unit key `<part>|<pick>`, for the given parts. */
function units(root: Object3D, parts: Set<string>): Map<string, Mesh[]> {
  const out = new Map<string, Mesh[]>();
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh) return;
    const part = partOf(m), pick = pickOf(m);
    if (!parts.has(part) || !pick) return;
    const k = `${part}|${pick}`;
    out.set(k, [...(out.get(k) ?? []), m]);
  });
  return out;
}

const statics = new Set(manifest.static_objects.map((n) => n.replace(/^part:/, "")));
const area = await load(join(areaDir, manifest.glb.url.split("/").pop()!));
{
  let extent = 0;
  area.traverse((o) => { const m = o as Mesh; if (!m.isMesh) return; m.geometry.computeBoundingBox(); const s = m.geometry.boundingBox!.getSize(new Vector3()); extent = Math.max(extent, s.x, s.y, s.z); });
  TOL = Math.max(0.001, (Math.sqrt(3) * extent) / (2 * 65535));
}
const shipped = await load(shippedFile);
const baked = units(area, statics), live = units(shipped, statics);

const kept: { key: string; meshes: Mesh[]; worst: number }[] = [];
const notes: string[] = [];
const left: string[] = [];
for (const [key, meshes] of baked) {
  if (!meshes.every((m) => m.geometry.attributes.uv1 && m.geometry.attributes.uv)) { left.push(`${key}: no lightmap or material UVs in the bake`); continue; }
  const target = live.get(key);
  if (!target) { left.push(`${key}: not in the shipped model`); continue; }
  // The shipped unit's grain UVs (the detail blend's) not in the bake yet: it stays baked (its light matters more), and
  // its lit copy's detail falls back to the object-space plane (baked.ts) until a re-bake carries them. Noted.
  if (target.every((m) => m.geometry.attributes.uv2) && !meshes.every((m) => m.geometry.attributes.uv2)) notes.push(`${key}: baked without its grain UVs (TEXCOORD_2): re-bake with them`);
  const off = Math.max(offSurface(meshes, target, TOL * 10), offSurface(target, meshes, TOL * 10));
  if (off > TOL) { left.push(`${key}: the bake's surface is ${(off * 1000).toFixed(1)} mm off the shipped model's (re-bake)`); continue; }
  kept.push({ key, meshes, worst: off });
}
for (const key of live.keys()) if (!baked.has(key)) left.push(`${key}: not baked in this area`);

// ── Write the kept units: positions and normals in the GLB scene's frame, the UV sets as float ─────
const doc = new Document();
const buffer = doc.createBuffer();
const scene = doc.createScene(manifest.area);
const nm = new Matrix3(), v = new Vector3();
for (const u of kept) {
  const [part, pick] = u.key.split("|");
  const [material, variant] = pick.split("/");
  const mat = doc.createMaterial(`bake:${u.key}`).setExtras({ library: { material, variant } });
  const mesh = doc.createMesh(u.key);
  for (const m of u.meshes) {
    const g = m.geometry, P = g.attributes.position as BufferAttribute, N = g.attributes.normal as BufferAttribute;
    const T0 = g.attributes.uv as BufferAttribute, T1 = g.attributes.uv1 as BufferAttribute;
    const T2 = u.meshes.every((x) => x.geometry.attributes.uv2) ? g.attributes.uv2 as BufferAttribute : null;
    const t2 = T2 ? new Float32Array(T2.count * 2) : null;
    nm.getNormalMatrix(m.matrixWorld);
    const pos = new Float32Array(P.count * 3), nor = new Float32Array(P.count * 3), t0 = new Float32Array(P.count * 2), t1 = new Float32Array(P.count * 2);
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i).applyMatrix4(m.matrixWorld); pos.set([v.x, v.y, v.z], i * 3);
      v.fromBufferAttribute(N, i).applyMatrix3(nm).normalize(); nor.set([v.x, v.y, v.z], i * 3);
      t0.set([T0.getX(i), T0.getY(i)], i * 2);
      t1.set([T1.getX(i), T1.getY(i)], i * 2);
      if (T2) t2!.set([T2.getX(i), T2.getY(i)], i * 2);
    }
    const prim = doc.createPrimitive().setMaterial(mat)
      .setAttribute("POSITION", doc.createAccessor().setType("VEC3").setArray(pos).setBuffer(buffer))
      .setAttribute("NORMAL", doc.createAccessor().setType("VEC3").setArray(nor).setBuffer(buffer))
      .setAttribute("TEXCOORD_0", doc.createAccessor().setType("VEC2").setArray(t0).setBuffer(buffer))
      .setAttribute("TEXCOORD_1", doc.createAccessor().setType("VEC2").setArray(t1).setBuffer(buffer));
    if (t2) prim.setAttribute("TEXCOORD_2", doc.createAccessor().setType("VEC2").setArray(t2).setBuffer(buffer));
    // A mirrored mesh (the stage windows) baked into its vertices would face inward: each of its triangles is turned back.
    const mirrored = m.matrixWorld.determinant() < 0;
    if (g.index || mirrored) {
      const corner = (i: number) => { const k = mirrored ? i + [0, 1, -1][i % 3] : i; return g.index ? g.index.getX(k) : k; };
      prim.setIndices(doc.createAccessor().setType("SCALAR").setArray(new Uint32Array(Array.from({ length: g.index ? g.index.count : P.count }, (_, i) => corner(i)))).setBuffer(buffer));
    }
    mesh.addPrimitive(prim);
  }
  scene.addChild(doc.createNode(`unit:${u.key}`).setMesh(mesh).setExtras({ part, area: manifest.area }));
}
const raw = await new NodeIO().writeBinary(doc);
// meshopt for the phone; UVs stay float (-vtf: these materials carry no textures, so a quantized UV's transform has no home).
const tmp = mkdtempSync(join(tmpdir(), "bake-static-"));
let bytes: Uint8Array;
try {
  writeFileSync(join(tmp, "raw.glb"), raw);
  execFileSync(process.execPath, [fileURLToPath(new URL("../node_modules/gltfpack/cli.js", import.meta.url)), "-i", join(tmp, "raw.glb"), "-o", join(tmp, "packed.glb"), "-cc", "-kn", "-km", "-ke", "-kv", "-vtf", "-vpf", "-vp", "16"], { stdio: ["ignore", "ignore", "pipe"] });
  bytes = new Uint8Array(readFileSync(join(tmp, "packed.glb")));
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
// The written bytes, as the app will load them: every unit there, and still on the shipped surface.
writeFileSync(outFile, bytes);
const back = new Map<string, Mesh[]>();
(await load(outFile)).traverse((o) => {
  const m = o as Mesh;
  if (!m.isMesh) return;
  for (let p: Object3D | null = m; p; p = p.parent) {
    const n = nameOf(p);
    if (n?.startsWith("unit:")) { const k = n.slice(5); back.set(k, [...(back.get(k) ?? []), m]); break; }
  }
});
const lost = kept.map((u) => u.key).filter((k) => !back.has(k));
if (lost.length || back.size !== kept.length) { console.error(`bake-static ${manifest.area}: the packed file has ${back.size} units, ${kept.length} were written (lost: ${lost.join(", ")})`); rmSync(outFile); process.exit(1); }
let worst = 0;
for (const [key, meshes] of back) {
  const off = Math.max(offSurface(meshes, live.get(key)!, TOL * 10), offSurface(live.get(key)!, meshes, TOL * 10));
  worst = Math.max(worst, off);
  if (off > TOL) { console.error(`bake-static ${manifest.area}: ${key} is ${(off * 1000).toFixed(1)} mm off after packing`); rmSync(outFile); process.exit(1); }
}
const report = { area: manifest.area, kept: kept.map((u) => u.key), left, notes, worstMm: +(worst * 1000).toFixed(2), tolMm: +(TOL * 1000).toFixed(2), bytes: bytes.length };
if (reportFile) writeFileSync(reportFile, JSON.stringify(report, null, 1) + "\n");
console.log(`bake-static ${manifest.area}: ${kept.length} units lit by the bake (${(bytes.length / 1e3).toFixed(0)} kB, surfaces within ${report.worstMm} mm), ${left.length} left live${left.length ? `: ${left.slice(0, 3).join("; ")}${left.length > 3 ? "; …" : ""}` : ""}${notes.length ? `; ${notes.length} baked without their grain UVs (re-bake with them)` : ""}`);
