import { Box3, Vector3 } from '../../app/node_modules/three/build/three.module.js';
import { nodeName } from '../../app/src/model/mill.ts';
import { pixelRay } from '../../app/tools/placement/check.ts';

export const round = (v, digits = 4) => +v.toFixed(digits);
export const meanXY = (pts) =>
  pts.length ? [0, 1].map((i) => pts.reduce((n, p) => n + p[i], 0) / pts.length) : null;

export function floorHeight(model, floor) {
  const name = { stage: 'stage-floor', exterior: 'ground-floor' }[floor] ?? floor;
  const anchor = model.mill.anchors.get(name);
  if (!anchor) throw Error('Missing floor datum anchor:' + name);
  return anchor.getWorldPosition(new Vector3()).y;
}

// The footage can show a wall outside the current floor mesh. Its measured base still intersects
// the level plane at the floor datum. Never snap these observations to the model wall under audit.
export function floorContact(c, px, z) {
  // The track stores native COLMAP RADIAL intrinsics. Remove the measured distortion
  // and shift its half-integer pixel centres before using the placement gate's pinhole ray.
  if (c.camera_model === 'RADIAL') {
    const [f, cx, cy, k1, k2] = c.params,
      u = (px[0] + 0.5 - cx) / f,
      v = (px[1] + 0.5 - cy) / f;
    const rd = Math.hypot(u, v);
    let radius = rd;
    for (let i = 0; i < 15; i++) {
      const r2 = radius * radius,
        derivative = 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2;
      if (derivative <= 0) return null;
      const step = (radius * (1 + k1 * r2 + k2 * r2 * r2) - rd) / derivative;
      radius -= step;
      if (Math.abs(step) < 1e-11) break;
    }
    const scale = rd === 0 ? 1 : radius / rd;
    px = [
      c.width / 2 + (u * scale * c.f_mm * c.width) / 36,
      c.height / 2 + (v * scale * c.f_mm * c.width) / 36
    ];
  }
  const { origin, dir } = pixelRay(c, ...px, c.width, c.height);
  const t = (z - origin.y) / dir.y;
  if (!Number.isFinite(t) || t <= 0 || Math.abs(dir.y) < 1e-8) return null;
  return [origin.x + t * dir.x, -(origin.z + t * dir.z), z];
}

// World-space Blender XYZ. Actual triangle intersections preserve holes, concavity and wall thickness.
export function triangles(mesh) {
  const g = mesh.geometry,
    p = g.attributes.position,
    idx = g.index;
  const vertices = [],
    v = new Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).applyMatrix4(mesh.matrixWorld);
    vertices.push([v.x, -v.z, v.y]);
  }
  const points = [];
  for (let i = 0, n = idx?.count ?? p.count; i < n; i += 3) {
    points.push([0, 1, 2].map((k) => vertices[idx ? idx.getX(i + k) : i + k]));
  }
  return points;
}

export function section(faces, z) {
  const lines = [];
  for (const tri of faces) {
    const pts = [];
    for (let i = 0; i < 3; i++) {
      const a = tri[i],
        b = tri[(i + 1) % 3];
      if (a[2] > z === b[2] > z) continue;
      const t = (z - a[2]) / (b[2] - a[2]);
      pts.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
    if (pts.length === 2 && Math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1]) > 1e-7) lines.push(pts);
  }
  return lines;
}

export function fixedSection(model, z) {
  const lines = [];
  for (const { mesh, part, motion } of model.meshes) {
    if (motion || /^(skyline-backdrop|reeds-|water$|ground$)/.test(part)) continue;
    const b = new Box3().setFromObject(mesh, true);
    if (z >= b.min.y && z <= b.max.y) lines.push(...section(triangles(mesh), z));
  }
  return lines;
}

export function indexNodes(model) {
  const nodes = new Map();
  model.root.traverse((o) => {
    const n = nodeName(o);
    if (n) nodes.set(n, o);
  });
  return nodes;
}
export function resolveNode(nodes, id) {
  return id && (nodes.get(id) ?? nodes.get('obj:' + id) ?? nodes.get('part:' + id));
}

export function outline(node, sheetBox) {
  if (node) {
    const faces = [];
    node.traverse((o) => {
      if (o.isMesh) for (const t of triangles(o)) faces.push(t);
    });
    if (!faces.length) return null;
    const b = new Box3().setFromObject(node, true);
    return { faces, lo: b.min.y, hi: b.max.y, center: [(b.min.x + b.max.x) / 2, -(b.min.z + b.max.z) / 2] };
  }
  if (sheetBox) {
    const { lo, hi } = sheetBox;
    const corners = [
      [lo[0], -lo[2]],
      [hi[0], -lo[2]],
      [hi[0], -hi[2]],
      [lo[0], -hi[2]]
    ];
    return { lines: corners.map((p, i) => [p, corners[(i + 1) % 4]]), center: meanXY(corners) };
  }
  return null;
}

// The horizontal distance from each seen contact to the corresponding node at the same elevation.
// Clamp into the node at its foot/top for floor gaps or hanging parts. Near-horizontal meshes have
// no vertical section; their actual triangle edges still locate them.
export function nearestModelPoints(shape, xyz) {
  if (!shape) return [];
  const cache = new Map();
  return xyz.map((p) => {
    let lines = shape.lines;
    if (!lines) {
      const inset = Math.min(0.001, (shape.hi - shape.lo) / 2);
      const z = Math.max(shape.lo + inset, Math.min(shape.hi - inset, p[2]));
      if (!cache.has(z)) {
        let cut = section(shape.faces, z);
        if (!cut.length) cut = shape.faces.flatMap((t) => t.map((a, i) => [a, t[(i + 1) % 3]]));
        cache.set(z, cut);
      }
      lines = cache.get(z);
    }
    let best = null,
      lowest = Infinity;
    for (const [a, b] of lines) {
      const dx = b[0] - a[0],
        dy = b[1] - a[1];
      const t = Math.max(
        0,
        Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1))
      );
      const q = [a[0] + t * dx, a[1] + t * dy],
        dist = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (dist < lowest) {
        best = q;
        lowest = dist;
      }
    }
    return best;
  });
}

export function comparison(points, matches, center) {
  const f = meanXY(points),
    m = matches.length ? meanXY(matches) : center;
  const out = {
    footage_xy_m: f?.map((v) => round(v)) ?? null,
    model_xy_m: m?.map((v) => round(v)) ?? null,
    offset_cm: null,
    bearing_deg: null,
    direction: null,
    max_contact_offset_cm: null
  };
  if (!matches.length) return out;
  const [e, n] = f.map((v, i) => v - m[i]),
    d = Math.hypot(e, n),
    deg = ((Math.atan2(e, n) * 180) / Math.PI + 360) % 360;
  out.offset_cm = round(100 * d, 2);
  out.max_contact_offset_cm = round(
    100 * Math.max(...points.map((p, i) => Math.hypot(p[0] - matches[i][0], p[1] - matches[i][1]))),
    2
  );
  if (d >= 0.0001) {
    out.bearing_deg = round(deg, 1) % 360;
    out.direction = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(deg / 45) % 8];
  }
  return out;
}
