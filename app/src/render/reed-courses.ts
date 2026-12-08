// Refine the SAME opaque receiver as the model and its lightmaps. A baked copy
// interpolates every UV channel through its parent triangle, including UV1.
import { Box3, BufferGeometry, Float32BufferAttribute, Vector3 } from "three";
import type { Mesh, Object3D } from "three";
import eave from "../../../spec/eave-roll.json" with { type: "json" };

const PI2 = 2 * Math.PI;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** The rolled export anchors its metric grain chart at P1 and P5 (spec/eave-roll.json,
 * which the model's gate checks the export against). The flat predecessor uses the same
 * library pick and its grain V is 1 at the lip. */
export function hasRolledEave(geometry: BufferGeometry): boolean {
  const position = geometry.getAttribute("position"), chart = geometry.getAttribute("uv2");
  if (!position || !chart) return false;
  const { P1, P5 } = eave.stations;
  let shoulder = false, lip = false;
  for (let i = 0; i < position.count; i++) {
    const y = position.getY(i), v = chart.getY(i);
    if (Math.abs(y - P1.z) < 0.002 && Math.abs(v - P1.v) < 0.002) shoulder = true;
    if (Math.abs(y - P5.z) < 0.002 && Math.abs(v - P5.v) < 0.002) lip = true;
    if (shoulder && lip) return true;
  }
  return false;
}

export function courseGeometry(source: BufferGeometry, cap: boolean, rolled = hasRolledEave(source)): BufferGeometry {
  const attrs = ["position", "normal", "uv", "uv1", "uv2"].filter((k) => source.hasAttribute(k));
  const data = attrs.map((k) => {
    const attr = source.getAttribute(k),
      array: number[] = [];
    for (let i = 0; i < attr.count; i++)
      for (let c = 0; c < attr.itemSize; c++) array.push(attr.getComponent(i, c));
    return { key: k, size: attr.itemSize, array };
  });
  const pos = data[0].array,
    indices: number[] = [],
    mids = new Map<string, number>();
  const metric = (a: number, b: number) => {
    a *= 3;
    b *= 3;
    return (
      ((pos[a] - pos[b]) / 0.21) ** 2 +
      ((pos[a + 1] - pos[b + 1]) / 0.066) ** 2 +
      ((pos[a + 2] - pos[b + 2]) / 0.21) ** 2
    );
  };
  const midpoint = (a: number, b: number) => {
    const key = a < b ? a + "," + b : b + "," + a,
      known = mids.get(key);
    if (known !== undefined) return known;
    const id = pos.length / 3;
    for (const { size, array } of data)
      for (let c = 0; c < size; c++) array.push((array[a * size + c] + array[b * size + c]) * 0.5);
    mids.set(key, id);
    return id;
  };
  // Longest-edge bisection makes the same dyadic subdivisions on both sides
  // of each edge (also at a material/lightmap seam with duplicated vertices).
  const tri = (a: number, b: number, c: number) => {
    const ab = metric(a, b),
      bc = metric(b, c),
      ca = metric(c, a);
    if (Math.max(ab, bc, ca) <= 1) {
      indices.push(a, b, c);
      return;
    }
    if (bc >= ab && bc >= ca) {
      const d = midpoint(b, c);
      tri(b, d, a);
      tri(d, c, a);
    } else if (ca >= ab) {
      const d = midpoint(c, a);
      tri(c, d, b);
      tri(d, a, b);
    } else {
      const d = midpoint(a, b);
      tri(a, d, c);
      tri(d, b, c);
    }
  };
  const index = source.index;
  for (let i = 0; i < (index?.count ?? source.attributes.position.count); i += 3)
    tri(index?.getX(i) ?? i, index?.getX(i + 1) ?? i + 1, index?.getX(i + 2) ?? i + 2);
  const offset = new Float32Array(pos.length);
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i],
      y = pos[i + 1],
      z = pos[i + 2],
      r = Math.hypot(x, z);
    const theta = Math.atan2(z, x);
    // A dress-cut face: close sublayers of reeds carried in broader horizontal
    // courses. The face is best packed just under a course's dressed butt.
    const t = (y + 0.027 * Math.sin(13 * theta + 0.7 * y) + 0.016 * Math.cos(21 * theta - y)) / 0.3;
    const row = Math.floor(t),
      phase = t - row;
    const bundle =
      (0.5 + 0.5 * Math.cos(PI2 * ((theta / PI2) * 166 + 0.41 * row + 0.22 * Math.sin(theta * 9 + y)))) ** 2;
    const lap = (1 - smooth(0.08, 0.91, phase)) * smooth(0, 0.095, phase);
    const exposed = cap ? 1 : 0.065 + 0.935 * smooth(9.53,9.72,y);
    let depth = 0.003 + exposed * (0.008 + 0.006 * bundle) * lap;
    if (!cap) {
      // The sheared, rolled bottom lip is thicker than the dressed body.
      const lip = rolled ? 0 : 1 - smooth(0.016, 0.115, Math.abs(y - 8.265));
      depth += 0.026 * lip;
      offset[i + 1] = -0.006 * lip;
      // The original two colour slots leave a four-millimetre opening at
      // z=9.20. The dressed exterior net spans it, including on baked copies.
      const seam = y - 9.20;
      if (Math.abs(Math.abs(seam) - 0.002) < 0.0006) offset[i + 1] -= seam;
    } else {
      // The shell already has its sloped crest and openings. Dress the
      // opposing bundles over the ridge and round the cap's overhanging lip.
      const crest = (1 - smooth(0.02, 0.22, Math.abs(z))) * smooth(2.2, 2.7, y);
      const roll = 1 - smooth(0.03, 0.17, Math.abs(y - 0.31));
      depth += 0.024 * roll;
      offset[i + 1] = crest * (0.016 + 0.009 * Math.cos(x * 23));
    }
    if (r > 1e-5) {
      offset[i] = (x / r) * depth;
      offset[i + 2] = (z / r) * depth;
    }
  }
  const g = new BufferGeometry();
  for (const { key, size, array } of data) g.setAttribute(key, new Float32BufferAttribute(array, size));
  for (let i = 0; i < pos.length; i++) g.attributes.position.array[i] += offset[i];
  g.setAttribute("reedOffset", new Float32BufferAttribute(offset, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  g.computeBoundingBox();
  g.boundingBox!.expandByScalar(0.05);
  g.computeBoundingSphere();
  g.boundingSphere!.radius += 0.05;
  return g;
}

export function courseLod(root: Object3D) {
  let groups = -1;
  const receivers = new Map<Mesh, { flat: BufferGeometry; near?: BufferGeometry; cap: boolean; rolled: boolean }>();
  const cache = new WeakMap<BufferGeometry, BufferGeometry>(),
    box = new Box3();
  const restore = () => {
    for (const [m,s] of receivers) m.geometry=s.flat;
  };
  return (eye: Vector3, enabled: boolean) => {
    if (groups !== root.children.length) {
      groups = root.children.length;
      root.traverse((o) => {
        const m = o as Mesh;
        if (!m.isMesh || Array.isArray(m.material) || receivers.has(m) || m.userData.batchedInto) return;
        const p = m.material.userData.library;
        if (
          p?.material === "ext-reed-thatch" ||
          (p?.material === "exterior-projected" && p.variant === "thatch-body")
        ) {
          const flat = m.geometry, raycast = m.raycast;
          receivers.set(m, { flat, cap: p.material === "ext-reed-thatch", rolled: m.material.defines?.LIB_REED_ROLL !== undefined });
          // The tour, streaming and picking probes use the model's registered
          // collision surface and its BVH, including while the fine skin draws.
          m.raycast = function (ray, hits) {
            const drawn = this.geometry;
            this.geometry = flat;
            try { raycast.call(this, ray, hits); }
            finally { this.geometry = drawn; }
          };
        }
      });
    }
    for (const [m, s] of receivers) {
      if (!enabled || !m.layers.isEnabled(0) || !m.parent?.visible || !m.visible) {
        m.geometry = s.flat;
        continue;
      }
      // An eye inside the tower below the roof cannot see its opaque exterior.
      // The tight skirt is still visible from the stage walkway outside it.
      if (Math.hypot(eye.x, eye.z) < 2.8 && eye.y < 19) {
        m.geometry = s.flat;
        continue;
      }
      if (!s.flat.boundingBox) s.flat.computeBoundingBox();
      box.copy(s.flat.boundingBox!).applyMatrix4(m.matrixWorld);
      if (box.distanceToPoint(eye) > 10) {
        m.geometry = s.flat;
        continue;
      }
      if (!s.near) {
        s.near = cache.get(s.flat) ?? courseGeometry(s.flat, s.cap, s.rolled);
        cache.set(s.flat, s.near);
      }
      m.geometry = s.near;
    }
    return restore;
  };
}
