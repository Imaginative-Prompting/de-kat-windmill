// Compare the loader's decoded triangles in each original node's coordinate system. This includes
// ground and water, which are intentionally excluded from the clash check.
import { Matrix4, Vector3 } from "../../app/node_modules/three/build/three.module.js";
import { GLTFLoader } from "../../app/node_modules/three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "../../app/node_modules/three/examples/jsm/libs/meshopt_decoder.module.js";

async function visitGeometry(bytes, ids, visit) {
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder)
    .parseAsync(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength), "");
  for (const [sceneId, scene] of gltf.scenes.entries()) scene.traverse(mesh => {
    if (!mesh.isMesh) return;
    const transform = new Matrix4();
    let node = mesh;
    while (node && !ids.has(gltf.parser.associations.get(node)?.nodes)) {
      transform.premultiply(node.matrix);
      node = node.parent;
    }
    if (!node) throw new Error("Geometry has no source pivot");
    const id = ids.get(gltf.parser.associations.get(node).nodes);
    visit(JSON.stringify([sceneId, id, mesh.material.name]), mesh.geometry, transform);
  });
}

function visitTriangles(g, transform, visit) {
  const pos = g.attributes.position;
  const points = Array.from({ length: pos.count }, (_, i) => new Vector3().fromBufferAttribute(pos, i).applyMatrix4(transform));
  const at = i => points[g.index ? g.index.getX(i) : i];
  const count = g.index?.count ?? points.length;
  for (let i = 0; i < count; i += 3) {
    const a = at(i), b = at(i + 1), c = at(i + 2);
    // gltfpack removes already-degenerate source faces with coincident corners.
    if (!a.equals(b) && !b.equals(c) && !c.equals(a)) visit([a, b, c]);
  }
}

function cell(face, budget) {
  const [a, b, c] = face;
  return [Math.floor((a.x + b.x + c.x) / (3 * budget)), Math.floor((a.y + b.y + c.y) / (3 * budget)),
    Math.floor((a.z + b.z + c.z) / (3 * budget))];
}

export async function referenceGeometry(bytes, source) {
  // The half cell diagonal of the existing 16-bit scene grid bounds its rounding error.
  // A cheaper profile may use fewer bits locally only if it fits that same positional budget.
  let extent = 0;
  for (const mesh of source.meshes) for (const p of mesh.primitives) {
    const a = source.accessors[p.attributes.POSITION];
    extent = Math.max(extent, ...a.max.map((x, i) => x - a.min[i]));
  }
  const budget = Math.max(Number.EPSILON, Math.sqrt(3) * extent / (2 * 65535));
  const groups = new Map();
  await visitGeometry(bytes, new Map(source.nodes.map((_, i) => [i, i])), (key, g, transform) => {
    const group = groups.get(key) ?? { faces: [], cells: new Map() };
    groups.set(key, group);
    visitTriangles(g, transform, face => {
      const id = group.faces.push(face) - 1;
      const bucket = cell(face, budget).join(",");
      if (!group.cells.has(bucket)) group.cells.set(bucket, []);
      group.cells.get(bucket).push(id);
    });
  });
  return { groups, budget };
}

// gltfpack may reorder triangles and rotate their starting corner. Match all three corners,
// preserving winding. Nearby source vertices can be closer to one another than the packing error.
function matchingFaces(face, group, budget) {
  const [x, y, z] = cell(face, budget);
  const limit = budget ** 2, matches = [];
  for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
    const bucket = group.cells.get(`${x + dx},${y + dy},${z + dz}`);
    if (!bucket) continue;
    for (const id of bucket) {
      const f = group.faces[id];
      for (let i = 0; i < 3; i++) {
        if (face[0].distanceToSquared(f[i]) <= limit && face[1].distanceToSquared(f[(i + 1) % 3]) <= limit &&
            face[2].distanceToSquared(f[(i + 2) % 3]) <= limit) { matches.push(id); break; }
      }
    }
  }
  return matches;
}

// A one-to-one assignment matters for repeated/nearby faces: duplicating one face must not
// disguise the loss of another. Most faces have exactly one possible source.
function assign(matches, occupied, seen) {
  for (const id of matches) {
    if (seen.has(id)) continue;
    seen.add(id);
    if (!occupied.has(id) || assign(occupied.get(id), occupied, seen)) {
      occupied.set(id, matches);
      return true;
    }
  }
  return false;
}

export async function matchesGeometry(bytes, nodeIds, { groups, budget }) {
  const consumed = new Map();
  const mismatch = Symbol("geometry mismatch");
  try {
    await visitGeometry(bytes, nodeIds, (key, g, transform) => {
      const group = groups.get(key);
      if (!group) throw mismatch;
      const occupied = consumed.get(key) ?? new Map();
      consumed.set(key, occupied);
      visitTriangles(g, transform, face => {
        const matches = matchingFaces(face, group, budget);
        if (!assign(matches, occupied, new Set())) throw mismatch;
      });
    });
  } catch (e) {
    if (e === mismatch) return false;
    throw e;
  }
  return [...groups].every(([key, group]) => consumed.get(key)?.size === group.faces.length);
}

const requiredGears = ["brake-wheel/wallower", "lantern/stone-wheel-n", "lantern/stone-wheel-s", "lower-wallower/cam-wheel"];

export function completeClearances(report) {
  return report.counts.motionStates > 0 && requiredGears.every(pair => report.gears.some(g => g.pair === pair)) &&
    report.gears.every(g => Number.isFinite(g.minClearanceM) && g.minClearanceM > 0 && g.samples > 0) &&
    report.cameras.length > 0 && report.cameras.every(c => c.ok && Number.isFinite(c.minClearanceM) &&
      Number.isFinite(c.neededM) && c.minClearanceM >= c.neededM);
}

// The gate casts rays only inside meshes it considers closed. Preserve its inventory for each part
// and material so quantization cannot hide a containment test by changing that classification.
export function clashInventory(model) {
  const counts = new Map();
  for (const m of model.meshes) {
    const key = JSON.stringify([m.part, m.mesh.material.name, m.closed]);
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return counts;
}
