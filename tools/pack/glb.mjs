// A pack may add mesh-only children for dequantization. Every source node remains an independently
// addressable pivot with the same parent, rest transform, scene membership and extras.
import { isDeepStrictEqual as equal } from "node:util";

export function readGlb(bytes) {
  if (bytes.toString("ascii", 0, 4) !== "glTF" || bytes.readUInt32LE(4) !== 2 ||
      bytes.readUInt32LE(8) !== bytes.length || bytes.toString("ascii", 16, 20) !== "JSON") {
    throw new Error("Expected a glTF 2.0 binary file");
  }
  const end = 20 + bytes.readUInt32LE(12);
  if (end + 8 > bytes.length || bytes.toString("ascii", end + 4, end + 8) !== "BIN\0" ||
      end + 8 + bytes.readUInt32LE(end) !== bytes.length) throw new Error("Expected an embedded BIN chunk");
  return { json: JSON.parse(bytes.toString("utf8", 20, end)), bin: bytes.subarray(end + 8) };
}

export function writeGlb(json, bin) {
  const data = Buffer.from(JSON.stringify(json));
  const jsonSize = Math.ceil(data.length / 4) * 4;
  const binSize = Math.ceil(bin.length / 4) * 4;
  const out = Buffer.alloc(28 + jsonSize + binSize);
  out.write("glTF"); out.writeUInt32LE(2, 4); out.writeUInt32LE(out.length, 8);
  out.writeUInt32LE(jsonSize, 12); out.write("JSON", 16);
  data.copy(out, 20); out.fill(32, 20 + data.length, 20 + jsonSize);
  out.writeUInt32LE(binSize, 20 + jsonSize); out.write("BIN\0", 24 + jsonSize);
  bin.copy(out, 28 + jsonSize);
  return out;
}

/**
 * The pack's contract: the source's materials carry no textures, because the app supplies every one (the library's KTX2,
 * dressed by windmill_material_id). 2 Dec, release 9: the exporter began embedding 1K PNGs (43 images, 41.8 MB, on 14
 * library-tagged materials). They passed through the pack into the shipped GLB (3.5 → 46.1 MB) and were downloaded and
 * never shown, so every opening reveal went from ~30 MB to 75–79 MB. The pack now enforces it: images, textures and
 * samplers are dropped, along with every material's reference to one (any "…Texture" textureInfo, core or extension,
 * outside extras) and the texture extensions in extensionsUsed/Required. Material names and extras are kept.
 */
export function withoutTextures(source) {
  const json = structuredClone(source);
  const isRef = v => v !== null && typeof v === "object" && !Array.isArray(v) && Number.isInteger(v.index);
  const strip = o => {
    for (const [k, v] of Object.entries(o)) {
      if (k === "extras") continue;
      if (/Texture$/.test(k) && isRef(v)) delete o[k];
      else if (v !== null && typeof v === "object") strip(v);
    }
  };
  for (const m of json.materials ?? []) strip(m);
  delete json.images; delete json.textures; delete json.samplers;
  for (const key of ["extensionsUsed", "extensionsRequired"]) {
    if (!json[key]) continue;
    json[key] = json[key].filter(e => !/^(KHR|EXT|MSFT)_texture_/.test(e));
    if (!json[key].length) delete json[key];
  }
  return json;
}

export function taggedSource(source) {
  const json = structuredClone(source);
  // Unique names let -kn preserve unnamed nodes and distinguish duplicate names.
  json.nodes.forEach((n, i) => { n.name = `wp31-node-${i}`; });
  return json;
}

// Give each rigid mesh its own fixed-point grid. A power-of-two unit conversion is exact in
// float32. A mesh-only child converts back to metres without changing the part pivot or its children.
// Unsupported layouts still take part in the ordinary whole-scene and floating-point searches.
export function meshLocalInput(tagged, bin) {
  const j = structuredClone(tagged);
  if (j.buffers.length !== 1 || j.skins?.length || j.animations?.length ||
      j.nodes.some(n => n.extensions || n.weights) ||
      j.meshes.some(m => m.primitives.some(p => p.targets || p.extensions))) return;
  const chunks = [bin];
  let length = bin.length;
  const scales = [];
  for (const mesh of j.meshes) {
    const ids = [...new Set(mesh.primitives.map(p => p.attributes.POSITION))];
    let largest = 0;
    for (const id of ids) {
      const a = j.accessors[id];
      if (!a || a.type !== "VEC3" || a.componentType !== 5126 || a.sparse || !a.min || !a.max) return;
      largest = Math.max(largest, ...a.min.map(Math.abs), ...a.max.map(Math.abs));
    }
    const scale = 2 ** Math.ceil(Math.log2(largest || 1));
    scales.push(scale);
    for (const id of ids) {
      const a = j.accessors[id], v = j.bufferViews[a.bufferView];
      if (!v || v.buffer !== 0 || v.extensions) return;
      const xyz = Buffer.alloc(a.count * 12);
      const start = (v.byteOffset ?? 0) + (a.byteOffset ?? 0);
      for (let i = 0; i < a.count; i++) {
        const at = start + i * (v.byteStride ?? 12);
        for (let k = 0; k < 3; k++) xyz.writeFloatLE(bin.readFloatLE(at + 4 * k) / scale, i * 12 + 4 * k);
      }
      const bufferView = j.bufferViews.push({ buffer: 0, byteOffset: length, byteLength: xyz.length, target: 34962 }) - 1;
      const newId = j.accessors.push({ ...a, bufferView, byteOffset: 0,
        min: a.min.map(x => x / scale), max: a.max.map(x => x / scale) }) - 1;
      for (const p of mesh.primitives) if (p.attributes.POSITION === id) p.attributes.POSITION = newId;
      chunks.push(xyz);
      length += xyz.length;
    }
  }
  for (const node of j.nodes.slice()) {
    if (node.mesh === undefined) continue;
    const scale = scales[node.mesh];
    const child = { mesh: node.mesh, name: `wp31-scale-${j.nodes.length}`, scale: [scale, scale, scale] };
    delete node.mesh;
    (node.children ??= []).push(j.nodes.push(child) - 1);
  }
  j.buffers[0].byteLength = length;
  return writeGlb(j, Buffer.concat(chunks, length));
}

// Collect extras with their owners, including primitive/material/scene extras and nested properties.
// Keep array indices where there is no stable unique name. Ambiguous changes fail closed.
function extras(object, path = [], result = new Map()) {
  if (!object || typeof object !== "object") return result;
  if (Array.isArray(object)) {
    const names = object.map(item => item?.name);
    const unique = names.every(name => name !== undefined) && new Set(names).size === names.length;
    object.forEach((item, i) => extras(item, [...path, unique ? names[i] : i], result));
  } else {
    for (const [key, value] of Object.entries(object)) {
      if (key === "extras") result.set(JSON.stringify(path), value);
      else extras(value, [...path, key], result);
    }
  }
  return result;
}

const defaults = {
  translation: [0, 0, 0], rotation: [0, 0, 0, 1], scale: [1, 1, 1],
  matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
};

export function restoreContract(source, packed) {
  const j = packed.json;
  const original = new Map();
  for (const [index, n] of j.nodes.entries()) {
    const match = /^wp31-node-(\d+)$/.exec(n.name);
    if (!match) {
      if (n.extras !== undefined) throw new Error("Additional node with extras");
      continue;
    }
    const id = Number(match[1]);
    if (!source.nodes[id] || original.has(id)) throw new Error("Unrecognized or duplicate source pivot");
    original.set(id, index);
  }
  if (original.size !== source.nodes.length) throw new Error("Missing source pivot");
  const indices = array => (array ?? []).map(id => original.get(id)).sort((a, b) => a - b);
  const sourceIndices = new Set(original.values());
  const retained = array => (array ?? []).filter(id => sourceIndices.has(id)).sort((a, b) => a - b);
  for (const [id, index] of original) {
    const a = source.nodes[id], b = j.nodes[index];
    if (!equal(indices(a.children), retained(b.children)) || !equal(a.extras, b.extras)) {
      throw new Error(`Changed children or extras at ${a.name ?? id}`);
    }
    for (const [key, identity] of Object.entries(defaults)) {
      // gltfpack serializes a float32 as a short round-tripping decimal. Keep the source JSON
      // numbers exactly (the app reads doubles), after proving the packer kept the float32 pivot.
      const before = a[key] ?? identity, after = b[key] ?? identity;
      if (before.length !== after.length || !before.every((n, k) => Math.fround(n) === Math.fround(after[k]))) {
        throw new Error(`Changed ${key} at ${a.name ?? id}`);
      }
      if (a[key] === undefined) delete b[key];
      else b[key] = a[key];
    }
    if (a.name === undefined) delete b.name;
    else b.name = a.name;
  }
  for (const [index, n] of j.nodes.entries()) if (!sourceIndices.has(index)) delete n.name;
  if (j.scene !== source.scene || j.scenes.length !== source.scenes.length || !j.scenes.every((s, i) =>
    equal(retained(s.nodes), indices(source.scenes[i].nodes)))) throw new Error("Changed scene roots");
  // Node extras were checked by original identity above. Buffer/mesh/material repacking is permitted
  // only where every other occurrence of extras still belongs to the same owner.
  if (!equal(extras({ ...source, nodes: undefined }), extras({ ...j, nodes: undefined }))) {
    throw new Error("Changed non-node extras");
  }
  return { bytes: writeGlb(j, packed.bin), nodeIds: new Map([...original].map(([id, index]) => [index, id])) };
}
