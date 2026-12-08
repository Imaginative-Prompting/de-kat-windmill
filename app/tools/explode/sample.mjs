// The exploded view's clash sampler (r13): does anything pass through anything at any amount of opening?
//   node tools/explode/sample.mjs <mill.glb> [--step 0.01] [--out ../review/explode-r13/sample.json]      (from app/)
// The model is cut into the same pieces the app draws (src/render/explode-cut.ts), each placed by the same choreography
// (explode-plan.ts). At every amount, with the sails at several angles, the cap at several yaws, and at fully open
// through a whole turn of the sails at every yaw, every two pieces that have moved relative to each other are tested
// triangle against triangle. Pieces that meet at rest (a board on its joist) may still meet until they have moved
// FREE_M apart; nothing may meet that didn't, and nothing that did may still meet once further apart. A piece that has
// faded out (below 5 %) isn't there. Exit 1 on any clash.

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Box3, BufferAttribute, BufferGeometry, Line3, Matrix4, Plane, Quaternion, Vector3 } from "three";
import { MeshBVH } from "three-mesh-bvh";
import { exclusive, loadModel, setState } from "../clash/analyze.ts";
import { deriveAllGateZones } from "../gate-zones.ts";
import { piecesOf, windshaftOf } from "./pieces.mjs";
import { fadeKey, opacityOf, placeOf } from "../../src/render/explode-plan.ts";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : d; };
const file = argv.find((a, i) => !a.startsWith("--") && !argv[i - 1]?.startsWith("--"));
if (!file) { console.error("usage: node tools/explode/sample.mjs <mill.glb> [--step 0.01] [--out <json>]"); process.exit(2); }
const STEP = Number(opt("step", 0.01)); // (at 0.05, short overlaps of the parting shed fell between samples)
const FREE_M = 0.3;
const out = resolve(opt("out", join(app, "../review/explode-r13/sample.json")));
const t0 = Date.now();
const log = (s) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0).padStart(4)} s] ${s}`);

const model = await loadModel(resolve(file), join(app, "../spec/drive.json"));
// The stage gates swing out of the sails' and the tail's way with the cap's yaw: posed by that rule, as the app does.
model.gates = deriveAllGateZones(model);
const pose = (sailDeg, capYawDeg) => setState(model, { sailDeg, capYawDeg, label: "" });
pose(0, 0);

// ── The pieces ───────────────────────────────────────────────────────────────────────────────────
const pieces = piecesOf(model, 0); // posed at rest above
for (const p of pieces) p.bvh = new MeshBVH(p.geometry);
const groups = [...new Set(pieces.map((p) => p.group))].sort();
log(`${model.meshes.length} meshes in ${pieces.length} pieces, ${groups.length} groups: ${groups.join(" ")}`);

const windshaft = windshaftOf(model);

function place(a) {
  const p = { windshaft: windshaft() };
  const cache = new Map();
  for (const piece of pieces) {
    let g = cache.get(piece.group);
    if (!g) cache.set(piece.group, (g = placeOf(piece.group, a, p)));
    piece.place.copy(g);
    piece.matrix.multiplyMatrices(g, piece.m.mesh.matrixWorld);
    piece.box.copy(piece.geometry.boundingBox).applyMatrix4(piece.matrix);
    const key = fadeKey(piece.group);
    piece.gone = !!key && opacityOf(key, a) < 0.05;
  }
}

const line = new Line3(), n1 = new Vector3(), n2 = new Vector3(), plane = new Plane(), bToA = new Matrix4(), mid = new Vector3();
/** Do the two pieces' surfaces cross where they stand? Count and a place, or null. Surfaces only touching don't. */
function crossing(A, B, limit = 8) {
  bToA.copy(A.matrix).invert().multiply(B.matrix);
  let n = 0;
  const at = new Vector3();
  A.bvh.bvhcast(B.bvh, bToA, {
    intersectsTriangles(t1, t2) {
      if (!t1.intersectsTriangle(t2, line, true)) return false;
      if (line.distance() < 2e-3) return false; // a touch at an edge or a point
      // Two faces lying on each other is contact, not one passing through the other.
      t1.getNormal(n1); t2.getNormal(n2);
      if (Math.abs(n1.dot(n2)) > 0.999 && Math.abs(t1.getPlane(plane).distanceToPoint(t2.a)) < 2e-3) return false;
      n++;
      at.add(line.getCenter(mid));
      return n >= limit;
    },
  });
  return n ? { n, at: at.divideScalar(n).applyMatrix4(A.matrix) } : null;
}

// Every pair that meets at rest, over the machine's angles used below.
const key = (i, j) => i * 100000 + j;
const atRest = new Set();
const FILMED = -101, SAILS = [0, 17, 34, 51, 68], YAWS = [0, 45, 90, 135, 180, 225, 270, 315];
const comparable = (A, B) => A.group !== B.group && !A.gone && !B.gone && !exclusive(A.m, B.m);
function overlapping(visit) {
  // Sweep along x: only pieces whose boxes overlap.
  const order = pieces.map((_, i) => i).filter((i) => !pieces[i].gone).sort((a, b) => pieces[a].box.min.x - pieces[b].box.min.x);
  for (let a = 0; a < order.length; a++) {
    const A = pieces[order[a]];
    for (let b = a + 1; b < order.length; b++) {
      const B = pieces[order[b]];
      if (B.box.min.x > A.box.max.x) break;
      if (!comparable(A, B) || !A.box.intersectsBox(B.box)) continue;
      const [i, j] = order[a] < order[b] ? [order[a], order[b]] : [order[b], order[a]];
      visit(i, j);
    }
  }
}

// A wheel or a sail drawn along the shaft it's mounted on stays round it (the nose through the stocks' straps).
const MOUNTED = [["sails", "windshaft"], ["wallower", "upright-shaft"], ["stone-wheel-n", "spindle-n"], ["stone-wheel-s", "spindle-s"],
  ["spindle-wrap-n", "spindle-n"], ["spindle-wrap-s", "spindle-s"], ["cam-wheel", "camshaft"],
  ["spindle-n", "spindle-n"], ["spindle-s", "spindle-s"]]; // (a spindle's bearing at the floor, up it with the floor)
const is = (p, name) => p.group === name || p.part === name;
const mounted = (A, B) => MOUNTED.some(([wheel, shaft]) => (is(A, wheel) && B.part === shaft) || (is(B, wheel) && A.part === shaft));

const near = new Vector3(), nearA = new Vector3(), nearB = new Vector3();
const found = new Map();
function test(a, sailDeg, capYawDeg, only) {
  pose(sailDeg, capYawDeg);
  place(a);
  overlapping((i, j) => {
    const A = pieces[i], B = pieces[j];
    if (only && !only(A, B)) return;
    // How far they've moved relative to each other, measured where they were nearest at rest.
    A.rest.copy(A.geometry.boundingBox).applyMatrix4(A.m.mesh.matrixWorld);
    B.rest.copy(B.geometry.boundingBox).applyMatrix4(B.m.mesh.matrixWorld);
    A.rest.intersect(B.rest).isEmpty() ? near.copy(B.rest.getCenter(nearB)).clamp(A.box.min, A.box.max) : A.rest.getCenter(near);
    const apart = nearA.copy(near).applyMatrix4(A.place).distanceTo(nearB.copy(near).applyMatrix4(B.place));
    if (apart < 0.02) return; // they haven't moved relative to each other: as at rest
    if (mounted(A, B) || (atRest.has(key(i, j)) && apart < FREE_M)) return;
    const c = crossing(A, B);
    if (!c) return;
    const id = `${A.group}|${A.part}|${A.obj}|${B.group}|${B.part}|${B.obj}`;
    let f = found.get(id);
    if (!f) found.set(id, (f = { a: A.group, partA: A.part, objA: A.obj, b: B.group, partB: B.part, objB: B.obj, from: a, to: a, crossings: 0, at: [], states: 0 }));
    f.from = Math.min(f.from, a); f.to = Math.max(f.to, a); f.states++;
    if (c.n > f.crossings) { f.crossings = c.n; f.at = [c.at.x, -c.at.z, c.at.y].map((x) => Math.round(x * 100) / 100); f.worst = { a, sailDeg, capYawDeg }; }
  });
}

// Rest contacts, at each machine pose used.
for (const sailDeg of SAILS) {
  for (const capYawDeg of [FILMED]) {
    pose(sailDeg, capYawDeg);
    place(0);
    for (const p of pieces) p.gone = false;
    overlapping((i, j) => { if (!atRest.has(key(i, j)) && crossing(pieces[i], pieces[j], 1)) atRest.add(key(i, j)); });
  }
}
log(`at rest: ${atRest.size} pairs of different groups meet`);

// The cap at the filmed heading (compass 191: FILMED degrees of yaw from the model's rest) through every amount.
const amounts = [];
for (let k = 1; k * STEP < 1 - 1e-9; k++) amounts.push(Number((k * STEP).toFixed(4)));
amounts.push(1);
for (const a of amounts) {
  for (const sailDeg of SAILS) test(a, sailDeg, FILMED);
  log(`a ${a}: ${found.size} clashing part pairs so far`);
}
// Any heading: whatever hangs on the cap against the rest, at every amount.
const onCap = (A, B) => /^(cap|sails|roof:[lr])$/.test(A.group) !== /^(cap|sails|roof:[lr])$/.test(B.group);
for (const a of amounts) for (const capYawDeg of YAWS) test(a, 0, capYawDeg, onCap);
log(`all headings: ${found.size} clashing part pairs so far`);
// Fully open: the sails and the wheels through a whole turn.
for (let sailDeg = 0; sailDeg < 360; sailDeg += 4) test(1, sailDeg, FILMED);
for (const capYawDeg of YAWS) for (let sailDeg = 0; sailDeg < 90; sailDeg += 6) test(1, sailDeg, capYawDeg, onCap);
log(`fully open, a whole turn: ${found.size} clashing part pairs`);

const list = [...found.values()].sort((x, y) => y.states - x.states);
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify({ glb: file, when: new Date().toISOString(), step: STEP, freeM: FREE_M, pieces: pieces.length, groups, atRest: atRest.size, clashes: list }, null, 1));
for (const f of list.slice(0, 80)) console.log(`  ${f.a} ${f.partA}/${f.objA}  ×  ${f.b} ${f.partB}/${f.objB}   a ${f.from}..${f.to} (${f.states}) at ${f.at.join(", ")}`);
log(`${list.length} clashing part pairs; ${out}`);
process.exit(list.length ? 1 : 0);
