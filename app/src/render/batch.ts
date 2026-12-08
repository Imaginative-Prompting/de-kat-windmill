// Load-time batching (3e): one draw per material per rigid group instead of one per glTF primitive. The model has ~300
// primitives (the four sails alone are 148) and a phone's budget is 150 draws. Meshes that move together (the same
// nearest moving node: a shaft, a runner, a chisel, the cap, a hinge; or the static mill) and wear the same material
// are merged into one mesh under that node, their vertices baked into its frame, so the batch moves exactly as its parts
// did. The originals stay in the scene, moved to a layer no camera draws (HIDDEN_LAYER) rather than made invisible: a
// glTF node can be a mesh AND a parent (part:windshaft carries the sails and their batches), and `visible = false` would
// hide its whole subtree (30 Nov: the sails vanished). The raycasters (picking, the camera probe, the stream planner)
// test every layer, so they still meet the real parts (picks skip batches, see labels.ts), and a highlighted part draws
// its own meshes again over the batch (labels.ts). The clash gate reads the GLB itself, so it's untouched.
//
// The machinery goes further (30 Nov: 145 of the phone's 150 draws on the dyke, 76 of them moving parts): with
// `skinnable`, the moving groups' meshes of one material are merged ACROSS groups into one rigidly skinned mesh, each
// vertex bound to its own group's node (a bone with weight 1), so all the wrought iron on the runners, frames,
// wervelbalks, cap and windshaft is one draw. `zone` splits a merge where something downstream must tell the parts apart
// (the mirror: what the water reflects).

import { BufferAttribute, BufferGeometry, Matrix3, Matrix4, Mesh, Skeleton, SkinnedMesh, Uint16BufferAttribute, Vector3 } from "three";
import type { Bone, Material, Object3D } from "three";

/** The layer batched originals move to: no camera draws it; raycasters enable all layers. */
export const HIDDEN_LAYER = 31;

export interface Batches {
  /** The merged meshes (each under its group's node). */
  meshes: Mesh[];
  /** Draws before and after (visible meshes). */
  before: number;
  after: number;
  /** Batches on (originals hidden) or off (originals shown: the grey comparison). */
  enable(on: boolean): void;
}

/** The nearest node at or above `o` that moves (or the root: the static mill). */
export function anchorOf(o: Object3D, movers: Set<Object3D>, root: Object3D): Object3D {
  for (let p: Object3D | null = o; p && p !== root; p = p.parent) if (movers.has(p)) return p;
  return root;
}

export interface BatchOptions {
  /** Materials whose moving meshes may merge across moving groups as one skinned mesh (their shader must read the
   * skinned position: the library's UV-mapped materials). Without it, every group batches on its own. */
  skinnable?: (material: Material) => boolean;
  /** Splits the cross-group merges: meshes of different zones never share a skinned batch (the mirror's reflected / not
   * reflected), which carries its zone as userData.zone. A batch under one node needs none: its bounds say. */
  zone?: (m: Mesh) => string;
  /** Meshes drawn on their own, never merged: the sails' cloth alternatives (cloth.ts), shown one at a time by their
   * visibility. */
  alone?: (m: Mesh) => boolean;
}

/**
 * Merges the visible meshes under `root` by (nearest mover, material), and with `opts.skinnable` the moving ones by
 * material across movers. A group of one is left alone. Meshes with an array material, instancing, morphs or skinning
 * are left alone too, as are groups whose members don't share the same vertex attributes.
 */
export function batchMeshes(root: Object3D, movers: Iterable<Object3D>, opts: BatchOptions = {}): Batches {
  root.updateMatrixWorld(true);
  const moving = new Set(movers);
  const zoneOf = (m: Mesh) => opts.zone?.(m) ?? "";
  const groups = new Map<string, { anchor: Object3D; material: Material; members: Mesh[] }>();
  const skinned = new Map<string, { material: Material; zone: string; members: Mesh[]; anchors: Set<Object3D> }>();
  let before = 0;
  root.traverse((o) => {
    const m = o as Mesh;
    if (!m.isMesh || !drawn(m)) return;
    before++;
    if (opts.alone?.(m)) return;
    if (Array.isArray(m.material) || (m as { isInstancedMesh?: boolean }).isInstancedMesh || (m as { isSkinnedMesh?: boolean }).isSkinnedMesh || m.morphTargetInfluences) return;
    const anchor = anchorOf(m, moving, root);
    if (anchor !== root && opts.skinnable?.(m.material) && !m.material.transparent) {
      const zone = zoneOf(m), key = `${m.material.uuid}|${zone}`;
      let s = skinned.get(key);
      if (!s) { s = { material: m.material, zone, members: [], anchors: new Set() }; skinned.set(key, s); }
      s.members.push(m);
      s.anchors.add(anchor);
      return;
    }
    const key = `${anchor.uuid}|${m.material.uuid}`;
    let g = groups.get(key);
    if (!g) { g = { anchor, material: m.material, members: [] }; groups.set(key, g); }
    g.members.push(m);
  });
  // A skinned merge that would only span one mover is that mover's plain batch, as it was (whatever the zones).
  for (const s of skinned.values()) {
    if (s.anchors.size > 1) continue;
    const anchor = [...s.anchors][0], key = `${anchor.uuid}|${s.material.uuid}`;
    let g = groups.get(key);
    if (!g) { g = { anchor, material: s.material, members: [] }; groups.set(key, g); }
    g.members.push(...s.members);
    s.members = [];
  }

  const made: Mesh[] = [];
  const hidden: Mesh[] = [];
  const adopt = (batch: Mesh, members: Mesh[], zone?: string) => {
    for (const m of members) { m.layers.set(HIDDEN_LAYER); m.userData.batchedInto = batch; hidden.push(m); }
    if (opts.zone && zone !== undefined) batch.userData.zone = zone;
    // Never picked or probed (those test the hidden originals): a skinned mesh would skin every vertex on the CPU for a
    // ray it then ignores.
    batch.raycast = () => {};
    made.push(batch);
  };
  for (const g of groups.values()) {
    if (g.members.length < 2) continue;
    const batch = mergeInto(g.anchor, g.material, g.members);
    if (batch) adopt(batch, g.members);
  }
  for (const s of skinned.values()) {
    if (s.members.length < 2) continue;
    const batch = mergeSkinned(root, s.material, s.members, (m) => anchorOf(m, moving, root));
    if (batch) adopt(batch, s.members, s.zone);
    else {
      // Attributes differ: back to one batch per mover.
      const byAnchor = new Map<Object3D, Mesh[]>();
      for (const m of s.members) { const a = anchorOf(m, moving, root); byAnchor.set(a, [...(byAnchor.get(a) ?? []), m]); }
      for (const [a, ms] of byAnchor) if (ms.length > 1) { const b = mergeInto(a, s.material, ms); if (b) adopt(b, ms); }
    }
  }
  let after = 0;
  root.traverse((o) => { if ((o as Mesh).isMesh && drawn(o)) after++; });
  return {
    meshes: made, before, after,
    enable(on: boolean) {
      for (const b of made) b.visible = on;
      for (const m of hidden) m.layers.set(on ? HIDDEN_LAYER : 0);
    },
  };
}

/**
 * One mesh of `members` (same material), its vertices baked into `anchor`'s frame, added under `anchor`; null when the
 * members don't share the same vertex attributes. The members aren't touched (the caller hides them).
 */
/**
 * The vertex attributes a merge keeps: position, normal and the UV sets, but TEXCOORD_2 (a projected part's grain UVs,
 * contract faf953c) only for a material that reads it (the library's LIB_GRAIN_UV, set on a slot before anything
 * batches). Release 10 (the material library's finding, 2 Dec): units under a parent with a projected slot carry an unused
 * TEXCOORD_2, and members with and without it never merged: ~20 draws more on the outdoor tracks, for an attribute no
 * shader read. Proved on two loads posed alike (tools/two-load-proof.mjs, ?uv2merge=off for the old rule).
 */
// On since the mirror's interior rule is the whole box (1f7c5f4): proved invisible on all 12 tracks on two posed loads.
export const mergeRules = { /** ?uv2merge=off: every member the same TEXCOORD_2, as through release 9. */ strictUv2: false };
export function attrsRead(material: Material): string[] {
  const grain = mergeRules.strictUv2 || (material as Material & { defines?: Record<string, unknown> }).defines?.LIB_GRAIN_UV !== undefined;
  return ["position", "normal", "uv", "uv1", ...(grain ? ["uv2"] : [])];
}

/**
 * One member's triangles into a batch's index. A mirrored member (its transform into the batch has a negative
 * determinant) would come out inside-out once that transform is baked into the vertices: three.js reverses the winding
 * for a mirrored object, never for a batch. So its triangles are reversed here (the stage windows, flats 0, 3 and 5,
 * drew their far faces until 7 December).
 */
function addTriangles(index: Uint16Array | Uint32Array, io: number, geo: BufferGeometry, vo: number, toBatch: Matrix4): number {
  const mirrored = toBatch.determinant() < 0;
  const count = geo.index ? geo.index.count : geo.attributes.position.count;
  for (let i = 0; i < count; i++) {
    const k = mirrored ? i + [0, 1, -1][i % 3] : i; // corners 0, 2, 1
    index[io + i] = (geo.index ? geo.index.getX(k) : k) + vo;
  }
  return count;
}

export function mergeInto(anchor: Object3D, material: Material, members: Mesh[]): Mesh | null {
  const toAnchor = new Matrix4(), nm = new Matrix3(), v = new Vector3();
  const ATTRS = attrsRead(material);
  const names = ATTRS.filter((a) => members.every((m) => m.geometry.attributes[a]));
  if (!names.includes("position") || members.some((m) => Object.keys(m.geometry.attributes).some((a) => !names.includes(a) && ATTRS.includes(a)))) return null;
  let vertices = 0, indices = 0;
  for (const m of members) {
    vertices += m.geometry.attributes.position.count;
    indices += m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count;
  }
  const pos = new Float32Array(vertices * 3);
  const nor = names.includes("normal") ? new Float32Array(vertices * 3) : null;
  const uv = names.includes("uv") ? new Float32Array(vertices * 2) : null;
  const uv1 = names.includes("uv1") ? new Float32Array(vertices * 2) : null;
  const uv2 = names.includes("uv2") ? new Float32Array(vertices * 2) : null;
  const index = vertices > 65535 ? new Uint32Array(indices) : new Uint16Array(indices);
  anchor.updateWorldMatrix(true, false);
  const inv = new Matrix4().copy(anchor.matrixWorld).invert();
  let vo = 0, io = 0;
  for (const m of members) {
    const geo = m.geometry;
    m.updateWorldMatrix(true, false);
    toAnchor.multiplyMatrices(inv, m.matrixWorld);
    nm.getNormalMatrix(toAnchor);
    const P = geo.attributes.position, N = geo.attributes.normal, T = geo.attributes.uv, T1 = geo.attributes.uv1, T2 = geo.attributes.uv2;
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i).applyMatrix4(toAnchor);
      pos[(vo + i) * 3] = v.x; pos[(vo + i) * 3 + 1] = v.y; pos[(vo + i) * 3 + 2] = v.z;
      if (nor) {
        v.fromBufferAttribute(N, i).applyMatrix3(nm).normalize();
        nor[(vo + i) * 3] = v.x; nor[(vo + i) * 3 + 1] = v.y; nor[(vo + i) * 3 + 2] = v.z;
      }
      if (uv) { uv[(vo + i) * 2] = T.getX(i); uv[(vo + i) * 2 + 1] = T.getY(i); }
      if (uv1) { uv1[(vo + i) * 2] = T1.getX(i); uv1[(vo + i) * 2 + 1] = T1.getY(i); }
      if (uv2) { uv2[(vo + i) * 2] = T2.getX(i); uv2[(vo + i) * 2 + 1] = T2.getY(i); }
    }
    io += addTriangles(index, io, geo, vo, toAnchor);
    vo += P.count;
  }
  const geo = new BufferGeometry();
  geo.setAttribute("position", new BufferAttribute(pos, 3));
  if (nor) geo.setAttribute("normal", new BufferAttribute(nor, 3));
  if (uv) geo.setAttribute("uv", new BufferAttribute(uv, 2));
  if (uv1) geo.setAttribute("uv1", new BufferAttribute(uv1, 2));
  if (uv2) geo.setAttribute("uv2", new BufferAttribute(uv2, 2));
  geo.setIndex(new BufferAttribute(index, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  const batch = new Mesh(geo, material);
  batch.name = `batch:${material.name}`;
  batch.userData.batch = true;
  batch.userData.members = members;
  batch.castShadow = members.some((m) => m.castShadow);
  batch.receiveShadow = members.some((m) => m.receiveShadow);
  anchor.add(batch);
  batch.updateMatrixWorld(true);
  return batch;
}

/**
 * One rigidly skinned mesh of `members` (same material) that may sit under different moving nodes: its vertices in
 * `root`'s frame as they are now, each bound with weight 1 to its member's node (a bone; its inverse is the node's
 * matrix now), so each piece follows its own node exactly. Added under `root`, never frustum-culled (its pieces move
 * apart: the bind-pose bounds don't hold). Null when the members don't share the same vertex attributes.
 */
export function mergeSkinned(root: Object3D, material: Material, members: Mesh[], anchorOfMember: (m: Mesh) => Object3D): SkinnedMesh | null {
  const toRoot = new Matrix4(), nm = new Matrix3(), v = new Vector3();
  const ATTRS = attrsRead(material);
  const names = ATTRS.filter((a) => members.every((m) => m.geometry.attributes[a]));
  if (!names.includes("position") || members.some((m) => Object.keys(m.geometry.attributes).some((a) => !names.includes(a) && ATTRS.includes(a)))) return null;
  root.updateMatrixWorld(true);
  const bones: Object3D[] = [];
  const boneOf = new Map<Object3D, number>();
  let vertices = 0, indices = 0;
  for (const m of members) {
    const a = anchorOfMember(m);
    if (!boneOf.has(a)) { boneOf.set(a, bones.length); bones.push(a); }
    vertices += m.geometry.attributes.position.count;
    indices += m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count;
  }
  const pos = new Float32Array(vertices * 3);
  const nor = names.includes("normal") ? new Float32Array(vertices * 3) : null;
  const uv = names.includes("uv") ? new Float32Array(vertices * 2) : null;
  const uv1 = names.includes("uv1") ? new Float32Array(vertices * 2) : null;
  const uv2 = names.includes("uv2") ? new Float32Array(vertices * 2) : null;
  const skinIndex = new Uint16Array(vertices * 4), skinWeight = new Float32Array(vertices * 4);
  const index = vertices > 65535 ? new Uint32Array(indices) : new Uint16Array(indices);
  const inv = new Matrix4().copy(root.matrixWorld).invert();
  let vo = 0, io = 0;
  for (const m of members) {
    const geo = m.geometry, bone = boneOf.get(anchorOfMember(m))!;
    toRoot.multiplyMatrices(inv, m.matrixWorld);
    nm.getNormalMatrix(toRoot);
    const P = geo.attributes.position, N = geo.attributes.normal, T = geo.attributes.uv, T1 = geo.attributes.uv1, T2 = geo.attributes.uv2;
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i).applyMatrix4(toRoot);
      pos[(vo + i) * 3] = v.x; pos[(vo + i) * 3 + 1] = v.y; pos[(vo + i) * 3 + 2] = v.z;
      if (nor) {
        v.fromBufferAttribute(N, i).applyMatrix3(nm).normalize();
        nor[(vo + i) * 3] = v.x; nor[(vo + i) * 3 + 1] = v.y; nor[(vo + i) * 3 + 2] = v.z;
      }
      if (uv) { uv[(vo + i) * 2] = T.getX(i); uv[(vo + i) * 2 + 1] = T.getY(i); }
      if (uv1) { uv1[(vo + i) * 2] = T1.getX(i); uv1[(vo + i) * 2 + 1] = T1.getY(i); }
      if (uv2) { uv2[(vo + i) * 2] = T2.getX(i); uv2[(vo + i) * 2 + 1] = T2.getY(i); }
      skinIndex[(vo + i) * 4] = bone;
      skinWeight[(vo + i) * 4] = 1;
    }
    io += addTriangles(index, io, geo, vo, toRoot);
    vo += P.count;
  }
  const geo = new BufferGeometry();
  geo.setAttribute("position", new BufferAttribute(pos, 3));
  if (nor) geo.setAttribute("normal", new BufferAttribute(nor, 3));
  if (uv) geo.setAttribute("uv", new BufferAttribute(uv, 2));
  if (uv1) geo.setAttribute("uv1", new BufferAttribute(uv1, 2));
  if (uv2) geo.setAttribute("uv2", new BufferAttribute(uv2, 2));
  geo.setAttribute("skinIndex", new Uint16BufferAttribute(skinIndex, 4));
  geo.setAttribute("skinWeight", new BufferAttribute(skinWeight, 4));
  geo.setIndex(new BufferAttribute(index, 1));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  const batch = new SkinnedMesh(geo, material);
  batch.name = `batch:${material.name}:skinned`;
  batch.userData.batch = true;
  batch.userData.skinned = true;
  batch.userData.members = members;
  batch.castShadow = members.some((m) => m.castShadow);
  batch.receiveShadow = members.some((m) => m.receiveShadow);
  batch.frustumCulled = false;
  root.add(batch);
  batch.updateMatrixWorld(true);
  // The nodes are bones only in name: the skeleton reads their world matrices (its inverses are taken now, at bind).
  batch.bind(new Skeleton(bones as Bone[]), batch.matrixWorld);
  return batch;
}

/** Does the main camera draw this object: it and every ancestor visible, and on layer 0? */
export function drawn(o: Object3D): boolean {
  for (let p: Object3D | null = o; p; p = p.parent) if (!p.visible) return false;
  return o.layers.isEnabled(0);
}

/**
 * The parts that have geometry but no drawn triangles: none of their meshes is drawn, directly or through a drawn batch.
 * A part must never silently vanish (the app check fails on any).
 */
export function undrawnParts(parts: ReadonlyMap<string, Object3D>, standIn?: (m: Mesh) => boolean): string[] {
  const out: string[] = [];
  for (const [id, node] of parts) {
    let has = false, shown = false;
    node.traverse((o) => {
      const m = o as Mesh;
      if (!m.isMesh || m.userData.batch) return;
      const idx = m.geometry.index, tris = idx ? idx.count / 3 : (m.geometry.attributes.position?.count ?? 0) / 3;
      if (tris < 1) return;
      has = true;
      const b = m.userData.batchedInto as Mesh | undefined;
      // Drawn itself, through its batch, or by a stand-in (a baked area's lit copy of it or the remainder of its batch,
      // baked.ts).
      if (drawn(m) || (b && drawn(b)) || standIn?.(m)) shown = true;
    });
    if (has && !shown) out.push(id);
  }
  return out;
}
