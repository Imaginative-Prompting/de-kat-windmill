// node src/tour/bake-tracks.ts <file.glb> <out.json>: fits the tracks to a GLB once, in node, so the app doesn't spend
// seconds fitting on a phone. The asset step runs it for every model it copies. The app uses the bake only when its key
// (the GLB's sha-256) matches the file it loaded; otherwise it fits at load as before.
import { createHash } from "node:crypto";
// GLTFLoader looks for `self` (a browser global); its textures are skipped in node, the geometry is what counts.
(globalThis as { self?: unknown }).self ??= globalThis;
import { readFileSync, writeFileSync } from "node:fs";
import { Group } from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { indexMill } from "../model/mill.ts";
import { makeProbe } from "../model/probe.ts";
import { PHASES, phasedRoom } from "../model/phased.ts";
import { Rig } from "../model/rig.ts";
import type { DriveSpec } from "../drive/drive.ts";
import { buildTracks } from "./tracks.ts";

const [file, out] = process.argv.slice(2);
if (!file || !out) { console.error("usage: node src/tour/bake-tracks.ts <file.glb> <out.json>"); process.exit(2); }
const buf = readFileSync(file);
const sha256 = createHash("sha256").update(buf).digest("hex");
const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), "");
const root = new Group();
root.add(gltf.scene);
const mill = indexMill(root, "glb", file);
const probe = makeProbe(mill);
const spec = JSON.parse(readFileSync(new URL("../../../spec/drive.json", import.meta.url), "utf8")) as DriveSpec;
const rig = new Rig(mill, spec);
const t0 = performance.now();
// Fitted against every phase of the machine's motion (runner frames, sweeps, arms and chisels where they swing).
const tracks = buildTracks(mill, { room: phasedRoom(rig, probe, PHASES), sees: (e, a, r) => probe.sees(e, a, r), hit: (p, d, far) => probe.hit(p, d, far, true) });
writeFileSync(out, JSON.stringify({ sha256, baked: new Date().toISOString(), tracks }) + "\n");
console.log(`tracks: ${tracks.length} fitted to ${file.split("/").pop()} in ${Math.round(performance.now() - t0)} ms → ${out.split("/").pop()}`);
