// A BVH reorders its geometry's index buffer in place (three-mesh-bvh's default), and GLTFLoader gives sibling meshes
// with identical topology one SHARED index buffer (Blender's exporter de-duplicates the accessor: the split props, the
// paired stairs and windows). Building a second BVH then scrambles the first one's triangle order and every query on the
// first mesh returns the wrong triangles (the bake, 1 Dec: false 85–289 mm errors in bake-static). Each
// geometry gets its own index before its BVH is built, so a BVH only ever reorders a buffer no one else holds.
import type { BufferAttribute, BufferGeometry, InterleavedBufferAttribute } from "three";

const owner = new WeakMap<BufferAttribute | InterleavedBufferAttribute, BufferGeometry>();

/** Give `g` an index buffer of its own if another geometry already holds the same one. Returns `g`. */
export function ownIndex<G extends BufferGeometry>(g: G): G {
  const idx = g.index;
  if (!idx) return g;
  const held = owner.get(idx);
  if (held && held !== g) {
    const copy = idx.clone();
    g.setIndex(copy);
    owner.set(copy, g);
  } else owner.set(idx, g);
  return g;
}
