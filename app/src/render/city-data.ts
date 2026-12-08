// The city's files (tools/city/build_city.py writes them), decoded. Pure: no three, no DOM, so node can test it.
// Positions are metres east and north of the model's origin (site.origin_rd); the app's world is x = east, z = -north.

export interface CityMill {
  name: string | null; e: number; n: number; kind: "smock" | "paltrok" | "wip" | "stump" | "toy"; span: number; stage: number;
  /** Paint (city-shapes.ts BODY and SAIL). */
  body?: string; sail?: string;
}
export interface CityLandmark { e: number; n: number; kind: string; h: number; r: number }
export interface CityBridge { name: string | null; w: number; len: number; pts: [number, number][] }

export interface CityHead {
  version: number;
  origin_rd: [number, number];
  credit: string[];
  ground: Record<"near" | "far", { url: string; half: number }>;
  bin: { url: string; bytes: number; sections: Record<"rects" | "polys" | "trees", { offset: number; count: number }> };
  mills: CityMill[];
  landmarks: CityLandmark[];
  bridges: CityBridge[];
}

/** A rectangular building: centre, direction of its ridge (radians from east, counter-clockwise), half length along the
 * ridge, half width, eave height, roof rise (0 = flat), style byte (palette index | ROOF_RED | ROOF_FLAT). */
export interface Rects {
  count: number;
  e: Float32Array; n: Float32Array; angle: Float32Array;
  hl: Float32Array; hw: Float32Array; eave: Float32Array; rise: Float32Array;
  style: Uint8Array;
}
export interface Poly { style: number; height: number; pts: [number, number][] }
export interface Trees { count: number; e: Float32Array; n: Float32Array; h: Float32Array }

export const ROOF_RED = 0x40;
export const ROOF_FLAT = 0x80;
export const NEAR_R = 1500;

export function decodeCity(head: CityHead, bytes: ArrayBuffer): { rects: Rects; polys: Poly[]; trees: Trees } {
  if (head.version !== 1) throw new Error(`city: version ${head.version}, this app reads 1`);
  if (bytes.byteLength !== head.bin.bytes) throw new Error(`city: ${bytes.byteLength} bytes, the header says ${head.bin.bytes}`);
  const view = new DataView(bytes);
  const s = head.bin.sections;

  const rn = s.rects.count;
  let o = s.rects.offset;
  const i16 = (n: number, scale: number) => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = view.getInt16(o + i * 2, true) * scale;
    o += n * 2;
    return out;
  };
  const u8 = (n: number, scale: number) => {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = view.getUint8(o + i) * scale;
    o += n;
    return out;
  };
  const e = i16(rn, 0.25), n = i16(rn, 0.25);
  const angle = u8(rn, Math.PI / 256), hl = u8(rn, 0.25), hw = u8(rn, 0.25), eave = u8(rn, 0.2), rise = u8(rn, 0.2);
  const style = new Uint8Array(bytes.slice(o, o + rn));

  const polys: Poly[] = [];
  o = s.polys.offset;
  for (let i = 0; i < s.polys.count; i++) {
    const count = view.getUint16(o, true), st = view.getUint8(o + 2), height = view.getUint8(o + 3) * 0.2;
    o += 4;
    const pts: [number, number][] = [];
    for (let k = 0; k < count; k++) { pts.push([view.getInt16(o, true) * 0.25, view.getInt16(o + 2, true) * 0.25]); o += 4; }
    polys.push({ style: st, height, pts });
  }

  const tn = s.trees.count;
  o = s.trees.offset;
  const te = i16(tn, 0.25), tz = i16(tn, 0.25), th = u8(tn, 0.2);

  return { rects: { count: rn, e, n, angle, hl, hw, eave, rise, style }, polys, trees: { count: tn, e: te, n: tz, h: th } };
}

/** Past this a phone keeps only the very big and tall, and a repeatable share of the rest (specks in the haze by then; the
 * triangles are the phone's budget). */
export const PHONE_THIN_R = 2500;

/** A phone draws chimneys only this close to the mill, and its water mirrors little beyond it (m). */
export const MIRROR_R = 700;

/** The rectangles as the app draws them: those by the mill (within MIRROR_R), the rest of the near ring, and the far
 * ring. A phone drops the far ring's small ones, and past PHONE_THIN_R seven in ten of what is left. */
export function chunkRects(r: Rects, phone: boolean): { inner: number[]; near: number[]; far: number[] } {
  const inner: number[] = [], near: number[] = [], far: number[] = [];
  for (let i = 0; i < r.count; i++) {
    const d = Math.hypot(r.e[i], r.n[i]);
    if (d <= MIRROR_R) inner.push(i);
    else if (d <= NEAR_R) near.push(i);
    else if (!phone) far.push(i);
    else {
      const area = 4 * r.hl[i] * r.hw[i], high = r.eave[i] + r.rise[i];
      if ((high >= 9 || area >= 90) && (d <= PHONE_THIN_R || high >= 14 || area >= 900 || hash01(i, 41) < 0.3)) far.push(i);
    }
  }
  return { inner, near, far };
}

/** A repeatable 0..1 from an index (the same on every machine, so captures never differ). */
export function hash01(i: number, salt = 0): number {
  let v = (Math.imul(i, 0x9e3779b1) + Math.imul(salt, 0x165667b1)) >>> 0;
  v = (v ^ (v >>> 15)) >>> 0;
  v = Math.imul(v, 0x85ebca77) >>> 0;
  v = (v ^ (v >>> 13)) >>> 0;
  return (v & 0xffffff) / 0x1000000;
}
