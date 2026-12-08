// A highlight's glow over meshes something else draws (a batch, batch.ts, or a baked area's lit copy, baked.ts): one
// overlay per moving group instead of drawing every original again. The highlighter (ui/labels.ts) used to put each
// such original back on layer 0 over its stand-in, a draw per mesh: a caption's pulse on the shed and the stage drew 14
// more for 1.4 s, the dyke's peak of 151 against the phone's 150 (30 Nov). An overlay is the originals' triangles merged
// in their mover's frame (so it moves with them), drawn additively a hair in front of the stand-in: the same uniform
// glow the emissive tint adds to a drawn mesh, and never picked, reflected or shadowed.

import { AdditiveBlending, BufferAttribute, BufferGeometry, Color, Matrix4, Mesh, MeshBasicMaterial, Vector3 } from "three";
import type { Object3D } from "three";

/** The glow's look: additive, in front of what it lies on, fading by opacity. */
export function glowMaterial(color: Color | number, strength: number): MeshBasicMaterial {
  return new MeshBasicMaterial({
    color, transparent: true, opacity: strength, blending: AdditiveBlending, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2, fog: false,
  });
}

/**
 * The overlays for `meshes`: grouped by `anchorOf` (the nearest moving node), each group's triangles merged into one
 * mesh in its anchor's frame and added under it. The caller removes them (and disposes their geometry) when done.
 */
export function glowOverlays(meshes: Iterable<Mesh>, anchorOf: (o: Object3D) => Object3D, material: MeshBasicMaterial): Mesh[] {
  const groups = new Map<Object3D, Mesh[]>();
  for (const m of meshes) {
    if (!m.geometry?.attributes.position) continue;
    const a = anchorOf(m);
    let g = groups.get(a);
    if (!g) groups.set(a, (g = []));
    g.push(m);
  }
  const out: Mesh[] = [];
  const v = new Vector3(), toAnchor = new Matrix4();
  for (const [anchor, members] of groups) {
    anchor.updateWorldMatrix(true, false);
    const inv = new Matrix4().copy(anchor.matrixWorld).invert();
    let vertices = 0, indices = 0;
    for (const m of members) {
      vertices += m.geometry.attributes.position.count;
      indices += m.geometry.index ? m.geometry.index.count : m.geometry.attributes.position.count;
    }
    const pos = new Float32Array(vertices * 3);
    const index = vertices > 65535 ? new Uint32Array(indices) : new Uint16Array(indices);
    let vo = 0, io = 0;
    for (const m of members) {
      m.updateWorldMatrix(true, false);
      toAnchor.multiplyMatrices(inv, m.matrixWorld);
      const p = m.geometry.attributes.position;
      for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i).applyMatrix4(toAnchor);
        pos[(vo + i) * 3] = v.x; pos[(vo + i) * 3 + 1] = v.y; pos[(vo + i) * 3 + 2] = v.z;
      }
      const ix = m.geometry.index;
      if (ix) for (let i = 0; i < ix.count; i++) index[io++] = ix.getX(i) + vo;
      else for (let i = 0; i < p.count; i++) index[io++] = i + vo;
      vo += p.count;
    }
    const geo = new BufferGeometry();
    geo.setAttribute("position", new BufferAttribute(pos, 3));
    geo.setIndex(new BufferAttribute(index, 1));
    geo.computeBoundingSphere();
    const overlay = new Mesh(geo, material);
    overlay.name = "glow";
    overlay.renderOrder = 3;
    overlay.raycast = () => {}; // light, not a thing: never picked
    overlay.userData.noReflect = true;
    overlay.castShadow = overlay.receiveShadow = false;
    anchor.add(overlay);
    out.push(overlay);
  }
  return out;
}
