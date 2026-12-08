// node src/model/inspect-glb.ts <file.glb>: the GLB against the contract and the drive spec, without a browser.
// Prints missing names, the rig's geometry checks (mesh velocities, rolling), anchors, extras and triangle count.
// GLTFLoader looks for `self` (a browser global); its textures are skipped in node, the geometry is what counts.
(globalThis as { self?: unknown }).self ??= globalThis;
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Group, Vector3 } from "three";
import type { Mesh } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { indexMill, nodeName } from "./mill.ts";
import { Rig, axisWorld } from "./rig.ts";
import type { DriveSpec } from "../drive/drive.ts";

const file = process.argv[2];
if (!file) { console.error("usage: node src/model/inspect-glb.ts <file.glb>"); process.exit(2); }
const spec = JSON.parse(readFileSync(fileURLToPath(new URL("../../../spec/drive.json", import.meta.url)), "utf8")) as DriveSpec;
const buf = readFileSync(file);
const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), "");
const root = new Group();
root.add(gltf.scene);
const mill = indexMill(root, "glb", file);
const rig = new Rig(mill, spec);
let tris = 0, meshes = 0;
root.traverse((o) => {
  const m = o as Mesh;
  if (!m.isMesh) return;
  meshes++;
  const g = m.geometry;
  const n = (g.index ? g.index.count : g.attributes.position.count) / 3;
  tris += n * ((m as unknown as { count?: number }).count ?? 1);
});
const f = (v: Vector3) => `(${v.x.toFixed(2)}, ${v.y.toFixed(2)}, ${v.z.toFixed(2)})`;
console.log(`${file}: ${mill.parts.size} parts, ${mill.anchors.size} anchors, ${meshes} meshes, ${Math.round(tris)} triangles`);
console.log(`\nreport (${mill.report.length + rig.report.length}):`);
for (const r of [...mill.report, ...rig.report]) console.log(`  ${r}`);
console.log("\ngeometry checks:");
for (const c of rig.checks) console.log(`  ${c.ok ? "ok  " : "BAD "} ${c.mesh.padEnd(28)} cos ${c.cos.toFixed(3)}${c.speedRatio !== null ? `  speed ratio ${c.speedRatio.toFixed(3)}` : ""}`);
console.log(`\ncap rest yaw ${(rig.drive.capRestYaw * 180 / Math.PI).toFixed(1)}° (heading ${rig.heading.toFixed(1)}°), capToUpright ${rig.drive.capToUpright}`);
console.log("\nrotating parts (world position, spin axis):");
for (const id of ["cap", "windshaft", "upright-shaft", "spindle-n", "spindle-s", "camshaft", "runner-n-1", "runner-n-2", "runner-s-1", "runner-s-2", "winding-wheel"]) {
  const n = mill.parts.get(id);
  if (n) console.log(`  ${id.padEnd(16)} ${f(n.getWorldPosition(new Vector3()))} axis ${f(axisWorld(n))}  extras ${JSON.stringify(n.userData).slice(0, 160)}`);
}
console.log("\nanchors:");
for (const [id, a] of mill.anchors) console.log(`  ${id.padEnd(22)} ${f(a.getWorldPosition(new Vector3()))}`);
const chisels = [...mill.parts.keys()].filter((k) => k.startsWith("chisel-"));
console.log(`\nchisels: ${chisels.length} (${chisels.join(", ")})`);
const others = [...mill.parts.keys()].filter((k) => !/^(chisel-|sail-|runner-|floor-)/.test(k));
console.log(`\nall parts: ${others.sort().join(", ")}`);
void nodeName;
