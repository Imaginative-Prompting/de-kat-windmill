// The city's shapes that aren't houses: the other mills (De Kat's neighbours), the bridges and the tall landmarks,
// as vertex-coloured geometry. Mills are built with their windward side towards +x and their ground at y = 0.
// Each mill's type and paint come from tools/city/build_city.py's list (from photographs; estimates where it says so).

import { BoxGeometry, BufferAttribute, BufferGeometry, Color, CylinderGeometry, Euler, Float32BufferAttribute, Matrix4, Quaternion, Vector3 } from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { CityBridge, CityLandmark, CityMill } from "./city-data.ts";

const C = {
  black: 0x24211f, white: 0xbfbaad, green: 0x2e6a4a, greenDark: 0x22493a, timber: 0x5e4e3c, darkTimber: 0x32281f,
  brick: 0x6f4b40, brickDark: 0x56392f, roofDark: 0x34363a, glass: 0x1a2228,
  concrete: 0x8d8a83, steel: 0x6f757a, silo: 0xb9b8b1, tank: 0xc9c8c2, deck: 0x55565a,
};
// Winter-wet thatch, as dark as the frames show the neighbours (2065, 2068), darker than a summer photo's.
const BODY = { "thatch-dark": 0x2f2a27, thatch: 0x453b32, "thatch-pale": 0x6e604a, green: 0x2f6848, black: 0x262220 } as const;
const CAP = { "thatch-dark": 0x1f1c1a, thatch: 0x2a2521, "thatch-pale": 0x54483a, green: 0x28503a, black: 0x201c1a } as const;
/** Sail stocks, lattice, and the leading boards along them. */
const SAIL = {
  dark: { stock: 0x2c241d, lath: 0x3a3027, edge: 0x6f695e },
  green: { stock: 0x2a5a40, lath: 0x4a4238, edge: 0xaaa597 },
  pale: { stock: 0x4a463f, lath: 0x7d786d, edge: 0x9b968a },
  red: { stock: 0x2c241d, lath: 0x7a3d24, edge: 0xb4afa2 },
  ochre: { stock: 0x2c241d, lath: 0x3a3027, edge: 0xb4afa2 }, // two of the four under their tan cloths (IMG_2068)
} as const;
export type MillBody = keyof typeof BODY;
export type MillSail = keyof typeof SAIL;

function paint(g: BufferGeometry, hex: number): BufferGeometry {
  const flat = g.index ? g.toNonIndexed() : g;
  const n = flat.attributes.position.count;
  const col = new Float32Array(n * 3);
  const c = new Color(hex);
  for (let i = 0; i < n; i++) { col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b; }
  flat.setAttribute("color", new BufferAttribute(col, 3));
  flat.deleteAttribute("uv");
  return flat;
}

const E = new Euler(), M = new Matrix4(), Q = new Quaternion(), ONE = new Vector3(1, 1, 1), UP = new Vector3(0, 1, 0);
const v3 = (x: number, y: number, z: number) => new Vector3(x, y, z);

/** A box w (x) × h (y) × d (z) centred at (x, y, z). */
function box(w: number, h: number, d: number, hex: number, x: number, y: number, z: number, yaw = 0): BufferGeometry {
  const g = new BoxGeometry(w, h, d);
  Q.setFromAxisAngle(UP, yaw);
  g.applyMatrix4(M.compose(v3(x, y, z), Q, ONE));
  return paint(g, hex);
}

/** A beam of square section from a to b. */
function beam(a: Vector3, b: Vector3, t: number, hex: number): BufferGeometry {
  const d = b.clone().sub(a), len = d.length();
  const g = new BoxGeometry(t, len, t);
  Q.setFromUnitVectors(UP, d.normalize());
  g.applyMatrix4(M.compose(a.clone().add(b).multiplyScalar(0.5), Q, ONE));
  return paint(g, hex);
}

/** An upright frustum with `sides` faces, from y0 to y1; a face (not an edge) looks +x. `open`: no caps, where both are
 * hidden. */
function frustum(r0: number, r1: number, y0: number, y1: number, sides: number, hex: number, x = 0, z = 0, open = false): BufferGeometry {
  const g = new CylinderGeometry(r1, r0, y1 - y0, sides, 1, open, Math.PI / 2 - Math.PI / sides);
  g.translate(x, (y0 + y1) / 2, z);
  const flat = g.toNonIndexed();
  flat.computeVertexNormals();
  return paint(flat, hex);
}

/** Cross-sections (in z, y) lofted along x: the boat-shaped cap and other rounded roofs. */
function loft(sections: { x: number; pts: [number, number][] }[], hex: number): BufferGeometry {
  const pos: number[] = [];
  const tri = (a: Vector3, b: Vector3, c: Vector3) => pos.push(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z);
  const at = (s: number, i: number) => v3(sections[s].x, sections[s].pts[i][1], sections[s].pts[i][0]);
  const n = sections[0].pts.length;
  for (let s = 0; s + 1 < sections.length; s++) for (let i = 0; i + 1 < n; i++) {
    tri(at(s, i), at(s + 1, i), at(s + 1, i + 1));
    tri(at(s, i), at(s + 1, i + 1), at(s, i + 1));
  }
  for (const s of [0, sections.length - 1]) for (let i = 1; i + 1 < n; i++) tri(at(s, 0), at(s, i), at(s, i + 1));
  const g = new BufferGeometry();
  g.setAttribute("position", new Float32BufferAttribute(pos, 3));
  g.computeVertexNormals();
  return paint(g, hex);
}

/** The cap: `len` along the windshaft, `w` across, `h` high, its sill at y0. */
function cap(len: number, w: number, h: number, y0: number, hex: number): BufferGeometry {
  const profile = (sw: number, sh: number): [number, number][] =>
    [[-0.5, 0], [-0.47, 0.46], [-0.31, 0.8], [0, 1], [0.31, 0.8], [0.47, 0.46], [0.5, 0]].map(([z, y]) => [z * w * sw, y0 + y * h * sh]);
  return loft([
    { x: -len * 0.5, pts: profile(0.72, 0.72) }, { x: -len * 0.28, pts: profile(0.96, 0.95) },
    { x: len * 0.12, pts: profile(1, 1) }, { x: len * 0.5, pts: profile(0.86, 0.94) },
  ], hex);
}

/** A gabled block: w along x, d along z, eaves at y0 + h, ridge (along x) `rise` above them, with white barge boards. */
function gabled(w: number, d: number, y0: number, h: number, rise: number, walls: number, roof: number, x = 0, z = 0): BufferGeometry[] {
  const out = [box(w, h, d, walls, x, y0 + h / 2, z)];
  const section = (px: number): { x: number; pts: [number, number][] } => ({ x: px, pts: [[z - d / 2, y0 + h], [z, y0 + h + rise], [z + d / 2, y0 + h]] });
  out.push(loft([section(x - w / 2), section(x + w / 2)], walls));
  const slope = Math.hypot(d / 2, rise), tilt = Math.atan2(rise, d / 2);
  for (const side of [1, -1]) {
    const g = new BoxGeometry(w + 0.35, 0.12, slope + 0.2);
    g.rotateX(side * tilt);
    g.translate(x, y0 + h + rise / 2 + 0.07, z + (side * d) / 4);
    out.push(paint(g, roof));
  }
  for (const end of [-1, 1]) for (const side of [-1, 1]) {
    out.push(beam(v3(x + end * (w / 2 + 0.2), y0 + h, z + side * d / 2), v3(x + end * (w / 2 + 0.2), y0 + h + rise + 0.1, z), 0.14, C.white));
  }
  return out;
}

export interface MillShape {
  /** What never turns. */
  fixed: BufferGeometry | null;
  /** What turns with the wind (the cap and tail; a paltrok's or a wip mill's whole house), about the mill's axis. */
  turning: BufferGeometry | null;
  /** The sails' hub: metres windward of the axis and above the ground. Null: no sails. */
  hub: { x: number; y: number } | null;
  span: number;
}

/** A sail cross of the given span, in the y-z plane, hub at the origin, turning about +x. */
export function sails(span: number, style: MillSail = "dark"): BufferGeometry {
  const col = SAIL[style];
  const parts: BufferGeometry[] = [];
  const half = span / 2, t = Math.max(0.05, span * 0.0045);
  for (let arm = 0; arm < 4; arm++) {
    const a = (arm * Math.PI) / 2;
    const dir = v3(0, Math.cos(a), Math.sin(a));
    const across = v3(0, -Math.sin(a), Math.cos(a));
    const at = (r: number, w: number, out = 0) => dir.clone().multiplyScalar(r).addScaledVector(across, w).setX((arm % 2 ? 0.14 : 0) + out);
    // The stock (whipping through the head), thinner towards the tip.
    parts.push(beam(at(0, 0), at(half * 0.55, 0), t * 3.6, col.stock));
    parts.push(beam(at(half * 0.55, 0), at(half, 0), t * 2.4, col.stock));
    const wide = span * 0.095, narrow = span * 0.022, from = half * 0.2;
    // The sail frame trails the stock; the narrow wind board leads it. Both twist a little (the sail's weathering).
    parts.push(beam(at(from, wide, 0.12), at(half, wide * 0.92), t * 0.9, col.lath));
    parts.push(beam(at(from, wide * 0.5, 0.06), at(half, wide * 0.46), t * 0.7, col.lath));
    parts.push(beam(at(from, -narrow), at(half, -narrow), t * 1.3, col.edge));
    if (style === "ochre" && arm % 2 === 1) parts.push(box(0.05, half - from, wide, 0x9a7a64, 0.04, (from + half) / 2, wide / 2).rotateX(a));
    const bars = Math.round(span * 0.85);
    for (let k = 0; k <= bars; k++) {
      const f = k / bars, r = from + (half - from) * f;
      parts.push(beam(at(r, -narrow), at(r, wide * (1 - 0.08 * f), 0.12 * (1 - f)), t * 0.75, col.lath));
    }
  }
  parts.push(box(t * 9, t * 9, t * 9, C.darkTimber, 0.18, 0, 0));
  parts.push(box(t * 3, t * 3, t * 3, C.white, 0.18 + t * 5.5, 0, 0));
  return mergeGeometries(parts)!;
}

/** The stage: an eight-sided gallery at height y round a body of radius `inner`, with its struts and green rail. */
function stage(y: number, inner: number, outer: number): BufferGeometry[] {
  const out = [frustum(outer, outer, y - 0.16, y, 8, C.darkTimber)];
  const p = (k: number, r: number, py: number) => { const a = ((k + 0.5) / 8) * Math.PI * 2; return v3(Math.cos(a) * r, py, Math.sin(a) * r); };
  for (let k = 0; k < 8; k++) {
    out.push(beam(p(k, outer * 0.99, y), p(k + 1, outer * 0.99, y), 0.16, C.greenDark));
    for (const h of [0.55, 1.05]) out.push(beam(p(k, outer * 0.97, y + h), p(k + 1, outer * 0.97, y + h), 0.08, C.green));
    for (let j = 0; j < 4; j++) {
      const q = p(k, outer * 0.97, y).lerp(p(k + 1, outer * 0.97, y), j / 4);
      out.push(beam(q, q.clone().setY(y + 1.08), j === 0 ? 0.13 : 0.07, C.green));
    }
    out.push(beam(p(k, inner * 1.02, y - 2.1), p(k, outer * 0.93, y - 0.18), 0.17, C.greenDark));
  }
  return out;
}

export function millShape(m: CityMill): MillShape {
  const span = m.span || 14;
  const body = (m.body ?? "thatch") as MillBody;

  if (m.kind === "paltrok") {
    // A sawing mill that turns whole: a tall tapering boarded house on a low ring of brick, its gallery, and the open
    // saw floors under their own roofs to each side.
    const turning: BufferGeometry[] = [];
    // Tall enough that Poelenburg's upper sail clears De Kat's shed roof, as in IMG_2058 (its tip ~24 m up).
    const w0 = span * 0.4, d0 = span * 0.36, w1 = span * 0.22, d1 = span * 0.17, h = span * 0.62, y0 = 0.7;
    const taper = loft([
      { x: -w0 / 2, pts: [[-d0 / 2, y0], [-d0 / 2, y0 + h * 0.32], [d0 / 2, y0 + h * 0.32], [d0 / 2, y0]] },
      { x: w0 / 2, pts: [[-d0 / 2, y0], [-d0 / 2, y0 + h * 0.32], [d0 / 2, y0 + h * 0.32], [d0 / 2, y0]] },
    ], BODY[body]);
    turning.push(taper);
    turning.push(frustum(Math.SQRT1_2 * d0 * 1.12, Math.SQRT1_2 * d1 * 1.12, y0 + h * 0.32, y0 + h, 4, BODY[body]));
    turning.push(cap(w1 * 1.35, d1 * 1.2, span * 0.1, y0 + h, CAP[body]));
    turning.push(box(0.16, span * 0.07, d1 * 0.9, C.white, w1 * 0.7, y0 + h + span * 0.035, 0));
    // The gallery round the house.
    const gy = y0 + h * 0.34, gx = w0 * 0.62, gz = d0 * 0.66;
    turning.push(box(gx * 2, 0.18, gz * 2, C.darkTimber, 0, gy, 0));
    for (const [ax, az, bx, bz] of [[1, 1, 1, -1], [1, -1, -1, -1], [-1, -1, -1, 1], [-1, 1, 1, 1]]) {
      const a = v3(ax * gx, gy + 1, az * gz), b = v3(bx * gx, gy + 1, bz * gz);
      turning.push(beam(a, b, 0.09, C.green));
      for (let j = 0; j <= 6; j++) { const q = a.clone().lerp(b, j / 6); turning.push(beam(q.clone().setY(gy), q, 0.08, C.green)); }
    }
    for (const side of [-1, 1]) turning.push(...gabled(w0 * 1.55, d0 * 0.4, y0, 2.1, 1.5, C.black, C.roofDark, -w0 * 0.14, side * d0 * 0.74));
    // Windows: a pale frame and dark glass, on the front and both sides of the saw floor, and one up the tower.
    for (const z of [-d0 * 0.24, d0 * 0.24]) turning.push(box(0.08, 1.1, 0.8, C.white, w0 / 2 + 0.02, y0 + h * 0.18, z), box(0.1, 0.92, 0.62, C.glass, w0 / 2 + 0.03, y0 + h * 0.18, z));
    for (const x of [-w0 * 0.28, 0, w0 * 0.28]) for (const side of [-1, 1]) turning.push(box(0.8, 1.0, 0.08, C.white, x, y0 + h * 0.2, side * (d0 / 2 + 0.02)), box(0.62, 0.84, 0.1, C.glass, x, y0 + h * 0.2, side * (d0 / 2 + 0.03)));
    // The boarded tower's corner trims.
    const c0 = d0 * 0.56, c1 = d1 * 0.56;
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) turning.push(beam(v3(sx * c0, y0 + h * 0.32, sz * c0), v3(sx * c1, y0 + h, sz * c1), 0.16, C.greenDark));
    const fixed = frustum(span * 0.34, span * 0.33, 0, y0, 16, C.brickDark);
    return { fixed, turning: mergeGeometries(turning)!, hub: { x: w1 * 0.7 + span * 0.05, y: y0 + h + span * 0.045 }, span };
  }

  if (m.kind === "wip") {
    // A hollow post mill: the tarred pyramid, and the little house with the sails on top.
    const h = span * 0.36;
    const fixed = [frustum(span * 0.26, span * 0.09, 0, h, 4, C.black), frustum(span * 0.1, span * 0.1, h, h + span * 0.07, 8, C.green)];
    const y = h + span * 0.07;
    const turning = gabled(span * 0.24, span * 0.17, y, span * 0.19, span * 0.1, BODY[body], C.black);
    turning.push(beam(v3(-span * 0.12, y + 0.4, 0), v3(-span * 0.42, 0.4, 0), 0.2, C.white));
    return { fixed: mergeGeometries(fixed)!, turning: mergeGeometries(turning)!, hub: { x: span * 0.15, y: y + span * 0.2 }, span };
  }

  if (m.kind === "toy") {
    // De Windhond: a little green mill standing on the roof of a tarred hut.
    const hut = 4.6;
    const fixed = [box(3.6, hut, 3.6, C.black, 0, hut / 2, 0), ...stage(hut + 0.1, 1.5, 2.6), frustum(1.5, 0.85, hut, hut + 2.6, 8, C.green)];
    for (const z of [-1, 1]) fixed.push(box(0.9, 1.0, 0.1, C.white, 0.3, hut * 0.62, z * 1.82), box(0.7, 0.8, 0.12, C.glass, 0.3, hut * 0.62, z * 1.82));
    const turning = [cap(1.9, 1.6, 0.9, hut + 2.6, CAP.green)];
    return { fixed: mergeGeometries(fixed)!, turning: mergeGeometries(turning)!, hub: { x: 1.25, y: hut + 3.0 }, span };
  }

  // A smock mill: the base (under a stage if it is tall), the eight-sided body with its flared skirt, the cap and tail.
  const onStage = m.stage;
  const fixed: BufferGeometry[] = [];
  const baseR = span * 0.215, topR = span * 0.108;
  const baseH = onStage > 0 ? onStage : Math.max(1.0, span * 0.08);
  fixed.push(frustum(baseR * 1.07, baseR * 1.02, 0, baseH, 8, onStage > 0 ? C.black : C.brick));
  fixed.push(frustum(baseR * 1.05, baseR * 1.02, baseH - 0.9, baseH + 0.5, 8, C.green));
  fixed.push(frustum(baseR * 1.07, baseR * 1.07, baseH + 0.5, baseH + 0.66, 8, C.white));
  const bodyH = span * (onStage > 0 ? 0.43 : 0.48);
  const top = baseH + bodyH;
  const profile = (f: number) => (f < 0.3 ? baseR + (baseR * 0.76 - baseR) * (f / 0.3) : baseR * 0.76 + (topR - baseR * 0.76) * ((f - 0.3) / 0.7));
  const reach = m.kind === "stump" ? 0.92 : 1;
  for (const [a, b] of [[0, 0.14], [0.14, 0.3], [0.3, 0.65], [0.65, reach]]) fixed.push(frustum(profile(a), profile(b), baseH + 0.6 + (bodyH - 0.6) * a, baseH + 0.6 + (bodyH - 0.6) * b, 8, BODY[body]));
  // The eight corners, darker, so the faces read; and a few small windows.
  for (let k = 0; k < 8; k++) {
    const a = ((k + 0.5) / 8) * Math.PI * 2;
    for (const [f0, f1] of [[0, 0.3], [0.3, reach]]) {
      const p = (f: number) => v3(Math.cos(a) * profile(f) * 1.005, baseH + 0.6 + (bodyH - 0.6) * f, Math.sin(a) * profile(f) * 1.005);
      fixed.push(beam(p(f0), p(f1), span * 0.006, CAP[body]));
    }
  }
  for (const [face, f] of [[0, 0.16], [2, 0.45], [4, 0.16], [6, 0.45]] as const) {
    const a = (face / 8) * Math.PI * 2, r = profile(f) * Math.cos(Math.PI / 8) + 0.05, y = baseH + 0.6 + (bodyH - 0.6) * f;
    fixed.push(box(0.1, 0.95, 0.7, C.white, Math.cos(a) * r, y, Math.sin(a) * r, -a));
    fixed.push(box(0.14, 0.75, 0.5, C.glass, Math.cos(a) * r, y, Math.sin(a) * r, -a));
  }
  if (m.kind === "stump") {
    // De Os: the sails, cap and stage gone; a flat tarred top and a little vent.
    const y = baseH + 0.6 + (bodyH - 0.6) * reach;
    fixed.push(frustum(profile(reach) * 1.1, profile(reach) * 1.05, y, y + 0.45, 8, C.black));
    fixed.push(frustum(profile(reach) * 1.12, profile(reach) * 1.12, y + 0.45, y + 0.6, 8, C.white));
    fixed.push(box(1.0, 0.9, 1.0, C.greenDark, 0, y + 1.0, 0), frustum(0.85, 0.05, y + 1.45, y + 2.0, 4, C.black));
    return { fixed: mergeGeometries(fixed)!, turning: null, hub: null, span };
  }
  if (onStage > 0) fixed.push(...stage(onStage + 0.1, baseR, baseR + Math.max(1.5, span * 0.095)));

  const turning: BufferGeometry[] = [];
  const cl = span * 0.27, cw = span * 0.2, ch = span * 0.14;
  turning.push(frustum(topR * 1.14, topR * 1.14, top - 0.12, top + 0.22, 16, C.white));
  turning.push(cap(cl, cw, ch, top + 0.2, CAP[body]));
  // The breast: green boards edged white round the windshaft, and the beard under it.
  turning.push(box(0.14, ch * 0.58, cw * 0.62, C.green, cl / 2 + 0.04, top + ch * 0.4, 0));
  turning.push(box(0.18, ch * 0.09, cw * 0.74, C.white, cl / 2 + 0.06, top + ch * 0.16, 0));
  turning.push(box(0.18, ch * 0.07, cw * 0.5, C.white, cl / 2 + 0.06, top + ch * 0.72, 0));
  // The tail pole and its long and short braces, down to the stage or the ground.
  const foot = v3(-(baseR + Math.max(1.6, span * 0.1)), onStage > 0 ? onStage + 0.7 : 0.6, 0);
  const trim = m.sail === "green" ? C.green : C.greenDark;
  turning.push(beam(v3(-cl * 0.4, top + 0.35, 0), foot, Math.max(0.18, span * 0.013), trim));
  for (const side of [-1, 1]) {
    turning.push(beam(v3(cl * 0.12, top + 0.2, side * cw * 0.95), foot.clone().setY(foot.y + 0.35), Math.max(0.13, span * 0.009), trim));
    turning.push(beam(v3(-cl * 0.42, top + 0.2, side * cw * 0.55), foot.clone().lerp(v3(-cl * 0.4, top, 0), 0.42), Math.max(0.1, span * 0.007), trim));
    turning.push(beam(v3(cl * 0.12, top + 0.2, side * cw * 0.95), v3(cl * 0.12, top + 0.2, 0), Math.max(0.14, span * 0.01), trim));
  }
  return { fixed: mergeGeometries(fixed)!, turning: mergeGeometries(turning)!, hub: { x: cl / 2 + span * 0.028, y: top + ch * 0.5 }, span };
}

/** OpenStreetMap cuts a bridge into several ways. Those that run on from one another (one shared end, the same width)
 * are joined, so a span rises from one bank and falls to the other once. */
export function joinBridges(bridges: CityBridge[]): CityBridge[] {
  const key = ([e, n]: [number, number], w: number) => `${Math.round(e)},${Math.round(n)},${w}`;
  const ends = new Map<string, number[]>();
  bridges.forEach((b, i) => {
    for (const p of [b.pts[0], b.pts[b.pts.length - 1]]) {
      const k = key(p, b.w);
      ends.set(k, [...(ends.get(k) ?? []), i]);
    }
  });
  const used = new Set<number>();
  const out: CityBridge[] = [];
  bridges.forEach((b, i) => {
    if (used.has(i)) return;
    used.add(i);
    let pts = b.pts, len = b.len;
    for (let side = 0; side < 2; side++) {
      for (;;) {
        const tip = pts[pts.length - 1];
        const meet = ends.get(key(tip, b.w)) ?? [];
        const next = meet.find((j) => !used.has(j));
        if (meet.length !== 2 || next === undefined) break; // a fork, or the bank
        used.add(next);
        const way = bridges[next];
        const on = key(way.pts[0], b.w) === key(tip, b.w) ? way.pts : [...way.pts].reverse();
        pts = [...pts, ...on.slice(1)];
        len += way.len;
      }
      pts = [...pts].reverse(); // now the other end
    }
    out.push({ name: b.name, w: b.w, len, pts });
  });
  return out;
}

/** Past this a shape is drawn plainer (m from the mill). */
const FAR_SHAPES_R = 1500;

/** Bridges and landmarks as one geometry, in world coordinates (x east, z south). `waterY`: the river's level. */
export function bridgesAndLandmarks(bridges: CityBridge[], landmarks: CityLandmark[], waterY: number): BufferGeometry {
  const parts: BufferGeometry[] = [];
  for (const b of joinBridges(bridges)) {
    const pts = b.pts.map(([e, n]) => v3(e, 0, -n));
    const long = b.len > 45;
    // Past 1.5 km a short bridge's deck and any hand rail are under a pixel.
    const off = Math.min(...b.pts.map(([e, n]) => Math.hypot(e, n)));
    if (!long && off > FAR_SHAPES_R) continue;
    const total = pts.slice(1).reduce((s, p, i) => s + p.distanceTo(pts[i]), 0);
    const lift = long ? 3.2 : 0.7;
    const heightAt = (d: number) => waterY + 0.35 + lift * Math.min(1, Math.min(d, total - d) / Math.max(6, total * 0.22));
    let along = 0, pier = 12;
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], c = pts[i], seg = a.distanceTo(c);
      const steps = Math.max(1, Math.ceil(seg / (off > FAR_SHAPES_R ? 24 : 8)));
      for (let k = 0; k < steps; k++) {
        const p = a.clone().lerp(c, k / steps), q = a.clone().lerp(c, (k + 1) / steps);
        const d0 = along + (seg * k) / steps, d1 = along + (seg * (k + 1)) / steps;
        p.y = heightAt(d0); q.y = heightAt(d1);
        const dir = q.clone().sub(p), len = dir.length();
        const g = new BoxGeometry(len + 0.05, long ? 0.55 : 0.3, b.w);
        dir.normalize();
        // Turned to its heading, then tipped up its slope: never rolled, so the deck stays level from side to side.
        Q.setFromEuler(E.set(0, Math.atan2(-dir.z, dir.x), Math.asin(dir.y), "YZX"));
        g.applyMatrix4(M.compose(p.clone().add(q).multiplyScalar(0.5), Q, ONE));
        parts.push(paint(g, C.deck));
        const side = v3(-dir.z, 0, dir.x).normalize().multiplyScalar(b.w / 2 - 0.1);
        for (const s of off > FAR_SHAPES_R ? [] : [1, -1]) {
          const r0 = p.clone().addScaledVector(side, s), r1 = q.clone().addScaledVector(side, s);
          parts.push(beam(r0.setY(r0.y + 1.05), r1.setY(r1.y + 1.05), 0.12, long ? C.white : C.steel));
        }
        if (long && d0 >= pier && d0 < total - 8) {
          pier = d0 + 18;
          parts.push(box(1.6, p.y - waterY, Math.max(1.2, b.w * 0.8), C.concrete, p.x, (p.y + waterY) / 2 - 0.2, p.z, Math.atan2(-dir.z, dir.x)));
        }
      }
      along += seg;
    }
  }
  for (const l of landmarks) {
    const x = l.e, z = -l.n, y = waterY;
    const round = Math.hypot(l.e, l.n) > FAR_SHAPES_R ? 6 : 12; // sides of a silo or tank
    if (l.kind === "chimney") {
      parts.push(frustum(l.r * 1.25, l.r * 0.85, y, y + l.h, 10, C.brickDark, x, z));
      parts.push(frustum(l.r * 0.95, l.r * 0.95, y + l.h - 1.2, y + l.h, 10, C.black, x, z));
    } else if (l.kind === "silo" || l.kind === "storage_tank") {
      const col = l.kind === "silo" ? C.silo : C.tank;
      parts.push(frustum(l.r, l.r, y, y + l.h, round, col, x, z, true)); // the ground below it, the roof above
      parts.push(frustum(l.r, l.r * 0.15, y + l.h, y + l.h + l.r * 0.35, round, col, x, z));
    } else if (l.kind === "water_tower") {
      parts.push(frustum(l.r * 0.5, l.r * 0.45, y, y + l.h * 0.68, 10, C.brick, x, z));
      parts.push(frustum(l.r, l.r, y + l.h * 0.68, y + l.h * 0.92, 12, C.brick, x, z));
      parts.push(frustum(l.r * 1.05, 0.4, y + l.h * 0.92, y + l.h, 12, C.roofDark, x, z));
    } else if (l.kind === "church") {
      parts.push(frustum(l.r * 1.2, l.r * 1.2, y, y + l.h * 0.62, 4, C.brick, x, z));
      parts.push(frustum(l.r * 1.25, 0.1, y + l.h * 0.62, y + l.h, 4, C.roofDark, x, z));
    } else if (l.kind === "mast") {
      parts.push(frustum(l.r, l.r * 0.5, y, y + l.h, 4, C.steel, x, z));
    } else if (l.kind === "pylon") {
      const top = v3(x, y + l.h, z);
      for (const [dx, dz] of [[1, 1], [1, -1], [-1, 1], [-1, -1]]) parts.push(beam(v3(x + dx * l.r, y, z + dz * l.r), top, 0.28, C.steel));
      for (const k of [0.72, 0.86, 0.98]) parts.push(box(l.r * 4.2, 0.25, 0.25, C.steel, x, y + l.h * k, z));
    } else {
      parts.push(frustum(l.r, l.r * 0.8, y, y + l.h, Math.min(8, round), C.concrete, x, z));
    }
  }
  return mergeGeometries(parts)!;
}
