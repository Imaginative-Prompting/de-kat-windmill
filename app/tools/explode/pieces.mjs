// The model cut into the pieces the app draws (src/render/explode-cut.ts), for the clash sampler and the view check.
// Pose the model first: the cuts and the groups are worked out where the parts stand.
import { Box3, BufferAttribute, BufferGeometry, Matrix4, Quaternion, Vector3 } from "three";
import { partition } from "../../src/render/explode-cut.ts";
import { intoCapFrame } from "../../src/render/explode-plan.ts";
import { nodeName } from "../../src/model/mill.ts";

/**
 * Which way the windshaft points now (out through the nose, tilted up as it is), in the model's frame: a function to
 * call after each pose. Found as explode.ts finds it.
 */
export function windshaftOf(model) {
  const shaft = model.mill.parts.get("windshaft"), sails = model.mill.parts.get("sails");
  const axisNow = () => new Vector3(0, 1, 0).applyQuaternion(shaft.getWorldQuaternion(new Quaternion()));
  // Which way along its axis the sails hang (the same at every angle and yaw).
  const sign = new Box3().setFromObject(sails).getCenter(new Vector3()).sub(shaft.getWorldPosition(new Vector3())).dot(axisNow()) < 0 ? -1 : 1;
  return () => { const a = axisNow().multiplyScalar(sign).normalize(); return [a.x, -a.z, a.y]; };
}

/** `capYawDeg`: the pose the model stands in (the windshaft's heading counter-clockwise from east). */
export function piecesOf(model, capYawDeg) {
  const pieces = [];
  const v = new Vector3();
  for (const m of model.meshes) {
    const parts = [];
    let obj = "";
    for (let p = m.mesh; p; p = p.parent) { const n = nodeName(p); if (n.startsWith("part:")) parts.push(n.slice(5)); if (!obj && n.startsWith("obj:")) obj = n.slice(4); }
    const geo = m.mesh.geometry, P = geo.attributes.position;
    const local = new Float64Array(P.count * 3), world = new Float64Array(P.count * 3);
    for (let i = 0; i < P.count; i++) {
      v.fromBufferAttribute(P, i);
      local.set([v.x, v.y, v.z], i * 3);
      v.applyMatrix4(m.mesh.matrixWorld);
      world.set([v.x, -v.z, v.y], i * 3); // three's frame into the model's
    }
    const index = geo.index ? Array.from(geo.index.array) : Array.from({ length: P.count }, (_, i) => i);
    const told = parts.includes("cap") ? world.slice() : world;
    if (parts.includes("cap")) intoCapFrame(told, (capYawDeg * Math.PI) / 180);
    for (const [group, tris] of partition(told, index, parts)) {
      const position = new Float32Array(tris.length * 9);
      tris.forEach((t, i) => t.forEach((c, k) => {
        for (let a = 0; a < 3; a++) position[i * 9 + k * 3 + a] = c.w[0] * local[c.v[0] * 3 + a] + c.w[1] * local[c.v[1] * 3 + a] + c.w[2] * local[c.v[2] * 3 + a];
      }));
      const geometry = new BufferGeometry();
      geometry.setAttribute("position", new BufferAttribute(position, 3));
      geometry.computeBoundingBox();
      pieces.push({ m, parts, part: parts[0] ?? "", obj: obj || m.name, group, geometry, matrix: new Matrix4(), place: new Matrix4(), box: new Box3(), rest: new Box3() });
    }
  }
  return pieces;
}
