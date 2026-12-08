import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { completeClearances, matchesGeometry, referenceGeometry } from "./fidelity.mjs";
import { meshLocalInput, readGlb, restoreContract, taggedSource, withoutTextures, writeGlb } from "./glb.mjs";
import { pack as gltfpack } from "../../app/node_modules/gltfpack/library.js";

function triangle() {
  const bin = Buffer.from(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer);
  const json = {
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ name: "pivot", translation: [0, 3.700000047683716, 0], extras: { teeth: 4 }, children: [1] },
      { name: "body", mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
    materials: [{ name: "wood", extras: { label: "oak" } }],
    buffers: [{ byteLength: bin.length }], bufferViews: [{ buffer: 0, byteLength: bin.length }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3", min: [0, 0, 0], max: [1, 1, 0] }],
  };
  return { json, bin };
}

test("keeps source decimals exactly and rejects pivot, hierarchy and extras drift", () => {
  const { json, bin } = triangle();
  const packed = taggedSource(json);
  packed.nodes[0].translation[1] = 3.70000005;
  assert.deepEqual(readGlb(restoreContract(json, { json: packed, bin }).bytes).json.nodes, json.nodes);
  for (const mutate of [
    j => { j.nodes[0].translation[1] += 0.1; }, j => { j.nodes[0].children = []; },
    j => { j.nodes[0].extras.teeth = 3; }, j => { delete j.materials[0].extras; },
    j => { j.nodes.pop(); }, j => { j.scenes[0].nodes = [1]; },
  ]) {
    const j = taggedSource(json);
    mutate(j);
    assert.throws(() => restoreContract(json, { json: j, bin }));
  }
});

test("a per-mesh grid scales only geometry, including instances with separate pivots", async () => {
  const { json, bin } = triangle();
  bin.writeFloatLE(4, 12);
  json.accessors[0].max[0] = 4;
  json.nodes.push({ name: "body", mesh: 0, translation: [3, 0, 0] });
  json.nodes[0].children.push(2);
  const ref = await referenceGeometry(writeGlb(json, bin), json);
  const local = readGlb(meshLocalInput(taggedSource(json), bin));
  const { bytes, nodeIds } = restoreContract(json, local);
  assert.deepEqual(local.json.nodes[3].scale, [4, 4, 4]);
  assert.ok(await matchesGeometry(bytes, nodeIds, ref));
});

test("detects collapsed, reversed, duplicated and missing triangles in the decoded geometry", async () => {
  const { json, bin } = triangle();
  const bytes = writeGlb(json, bin), ids = new Map([[0, 0], [1, 1]]);
  const ref = await referenceGeometry(bytes, json);
  assert.ok(await matchesGeometry(bytes, ids, ref));
  const moved = Buffer.from(bin);
  moved.writeFloatLE(ref.budget / 2, 0);
  assert.ok(await matchesGeometry(writeGlb(json, moved), ids, ref));
  moved.writeFloatLE(ref.budget * 2, 0);
  assert.equal(await matchesGeometry(writeGlb(json, moved), ids, ref), false);
  const rotated = Buffer.concat([bin.subarray(12), bin.subarray(0, 12)]);
  assert.ok(await matchesGeometry(writeGlb(json, rotated), ids, ref));
  const reversed = Buffer.concat([bin.subarray(0, 12), bin.subarray(24), bin.subarray(12, 24)]);
  assert.equal(await matchesGeometry(writeGlb(json, reversed), ids, ref), false);
  assert.equal(await matchesGeometry(writeGlb(json, Buffer.alloc(bin.length)), ids, ref), false);
  json.meshes[0].primitives.push(structuredClone(json.meshes[0].primitives[0]));
  assert.equal(await matchesGeometry(writeGlb(json, bin), ids, ref), false);
  delete json.nodes[1].mesh;
  assert.equal(await matchesGeometry(writeGlb(json, bin), ids, ref), false);
});

test("all four gear clearances and each camera clearance must be finite", () => {
  const report = { counts: { motionStates: 1525 }, cameras: [{ minClearanceM: 0.2, neededM: 0.08, ok: true }],
    gears: ["brake-wheel/wallower", "lantern/stone-wheel-n", "lantern/stone-wheel-s", "lower-wallower/cam-wheel"]
      .map(pair => ({ pair, minClearanceM: 0.001, samples: 1366 })) };
  assert.ok(completeClearances(report));
  for (const invalid of [null, Infinity, NaN, 0, -0.001]) {
    const copy = structuredClone(report);
    copy.gears[0].minClearanceM = invalid;
    assert.equal(completeClearances(copy), false);
  }
  assert.equal(completeClearances({ ...report, gears: report.gears.slice(1) }), false);
  report.cameras[0].minClearanceM = null;
  assert.equal(completeClearances(report), false);
});

test("an unresolvable physical clash leaves an existing destination intact", () => {
  const { json, bin } = triangle();
  json.nodes.push({ name: "crossing", mesh: 0, rotation: [Math.SQRT1_2, 0, 0, Math.SQRT1_2],
    translation: [0, 0.25, -0.25] });
  json.nodes[0].children.push(2);
  const work = mkdtempSync(join(tmpdir(), "windmill-pack-test-"));
  try {
    const src = join(work, "bad.glb"), dst = join(work, "destination.glb");
    writeFileSync(src, writeGlb(json, bin));
    writeFileSync(dst, "existing artifact");
    const run = spawnSync(process.execPath, [fileURLToPath(new URL("./pack.mjs", import.meta.url)), src, dst],
      { encoding: "utf8" });
    assert.equal(run.status, 1, run.stderr + run.stdout);
    assert.match(run.stderr, /None of \d+ candidates passed the clash gate/);
    assert.equal(readFileSync(dst, "utf8"), "existing artifact");
  } finally { rmSync(work, { recursive: true, force: true }); }
});

// The pack's contract (2 Dec): the source's materials carry no textures; a source that embeds images packs to none.
function texturedTriangle() {
  const { json, bin } = triangle();
  // A 1×1 PNG, embedded: the image in the BIN after the positions.
  const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==", "base64");
  const padded = Buffer.concat([bin, png, Buffer.alloc((4 - png.length % 4) % 4)]);
  const uv = Buffer.from(new Float32Array([0, 0, 1, 0, 0, 1]).buffer), all = Buffer.concat([padded, uv]);
  json.buffers[0].byteLength = all.length;
  json.bufferViews.push({ buffer: 0, byteOffset: bin.length, byteLength: png.length }, { buffer: 0, byteOffset: padded.length, byteLength: uv.length });
  json.accessors.push({ bufferView: 2, componentType: 5126, count: 3, type: "VEC2" });
  json.meshes[0].primitives[0].attributes.TEXCOORD_0 = 1;
  json.images = [{ bufferView: 1, mimeType: "image/png", name: "wood_basecolor_1k" }];
  json.samplers = [{}];
  json.textures = [{ source: 0, sampler: 0 }];
  json.materials[0].pbrMetallicRoughness = { baseColorTexture: { index: 0, texCoord: 0 }, metallicRoughnessTexture: { index: 0 } };
  json.materials[0].normalTexture = { index: 0, scale: 0.9 };
  json.materials[0].extensions = { KHR_materials_transmission: { transmissionFactor: 1, transmissionTexture: { index: 0, extensions: { KHR_texture_transform: { scale: [2, 2] } } } } };
  json.materials[0].extras = { label: "oak", lightmapTexture: { index: 7 } };
  json.extensionsUsed = ["KHR_materials_transmission", "KHR_texture_transform"];
  return { json, bin: all };
}

test("withoutTextures drops images, textures, samplers and every material reference, keeping names, extras and factors", () => {
  const { json } = texturedTriangle();
  const out = withoutTextures(json);
  assert.equal(out.images, undefined); assert.equal(out.textures, undefined); assert.equal(out.samplers, undefined);
  const m = out.materials[0];
  assert.deepEqual(m.pbrMetallicRoughness, {});
  assert.equal(m.normalTexture, undefined);
  assert.deepEqual(m.extensions, { KHR_materials_transmission: { transmissionFactor: 1 } });
  assert.deepEqual(m.extras, { label: "oak", lightmapTexture: { index: 7 } }); // extras are the model's contract: untouched
  assert.equal(m.name, "wood");
  assert.deepEqual(out.extensionsUsed, ["KHR_materials_transmission"]);
  assert.ok(json.images && json.materials[0].normalTexture, "the source itself is not changed");
});

test("a source with an embedded image packs to a GLB with no images, its UVs kept", async () => {
  const { json, bin } = texturedTriangle();
  let out;
  const input = writeGlb(taggedSource(withoutTextures(json)), bin);
  await gltfpack(["-i", "in.glb", "-o", "out.glb", "-kn", "-km", "-ke", "-kv", "-vtf"], {
    read: () => input, write: (_p, data) => { out = Buffer.from(data); } });
  const packed = readGlb(out).json;
  assert.equal(packed.images, undefined);
  assert.equal(packed.textures, undefined);
  assert.ok(packed.meshes[0].primitives[0].attributes.TEXCOORD_0 !== undefined, "UVs kept for the library's maps");
  // And restoreContract accepts it against the stripped source (material extras unchanged).
  assert.ok(restoreContract(withoutTextures(json), readGlb(out)).bytes.length > 0);
});
