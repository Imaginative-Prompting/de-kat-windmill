// The sky HDR's arithmetic, shared by tools/sky-colours.mjs (measure) and tools/sky-stops.mjs (derive the dome and the
// preset's air from it): read an equirect Radiance file (row 0 the zenith, as Radiance stores it), average it over
// azimuth by elevation, and show a linear colour as the screen does (x gain, x toneMappingExposure, Khronos PBR Neutral as
// three's NeutralToneMapping, sRGB). Pure arithmetic, no browser.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { FloatType } from "three";
import { HDRLoader } from "three/examples/jsm/loaders/HDRLoader.js";

export function readHdr(file) {
  const buf = readFileSync(resolve(file));
  const hdr = new HDRLoader().setDataType(FloatType).parse(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  return { width: hdr.width, height: hdr.height, data: hdr.data, sha256: createHash("sha256").update(buf).digest("hex") };
}

/** Khronos PBR Neutral, as three's NeutralToneMapping. */
export function neutral(c) {
  const start = 0.8 - 0.04, desat = 0.15;
  const x = Math.min(...c), off = x < 0.08 ? x - 6.25 * x * x : 0.04;
  let v = c.map((y) => y - off);
  const peak = Math.max(...v);
  if (peak < start) return v;
  const d = 1 - start, np = 1 - (d * d) / (peak + d - start);
  v = v.map((y) => (y * np) / peak);
  const g = 1 - 1 / (desat * (peak - np) + 1);
  return v.map((y) => y * (1 - g) + np * g);
}
/** Linear 0..1 to sRGB 0..255. */
export const srgb = (y) => { y = Math.min(1, Math.max(0, y)); return 255 * (y <= 0.0031308 ? 12.92 * y : 1.055 * y ** (1 / 2.4) - 0.055); };
/** sRGB 0..255 to linear 0..1. */
export const linear = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
/** A linear colour as the screen shows it: x gain x exposure, Neutral, sRGB 0..255. */
export const display = (lin, gain, exposure) => neutral(lin.map((y) => y * gain * exposure)).map(srgb);
export const hexOf = (rgb) => `#${rgb.map((v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0")).join("")}`;
export const rgbOf = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
export const ratios = (c) => ({ BR: +(c[2] / c[0]).toFixed(3), GR: +(c[1] / c[0]).toFixed(3) });

/** The mean linear radiance over azimuth of the rows whose elevation (degrees) lies in [a, b), weighted by solid angle. */
export function bandMean(hdr, a, b) {
  const { width: W, height: H, data } = hdr, s = [0, 0, 0];
  let w = 0;
  for (let row = 0; row < H; row++) {
    const el = 90 - ((row + 0.5) * 180) / H;
    if (el < a || el >= b) continue;
    const dw = Math.cos((el * Math.PI) / 180);
    for (let col = 0; col < W; col++) { const k = 4 * (row * W + col); for (let i = 0; i < 3; i++) s[i] += data[k + i] * dw; }
    w += dw * W;
  }
  if (w === 0) throw new Error(`sky-hdr: no rows between ${a} and ${b} degrees (${H} rows)`);
  return s.map((v) => v / w);
}

/** The up-facing hemisphere's cosine-weighted mean radiance (irradiance / pi): what a HemisphereLight's sky colour is. */
export function upIrradiance(hdr) {
  const { width: W, height: H, data } = hdr, s = [0, 0, 0];
  let w = 0;
  for (let row = 0; row < H; row++) {
    const el = (Math.PI / 2) - ((row + 0.5) * Math.PI) / H;
    if (el <= 0) continue;
    const dw = Math.cos(el) * Math.sin(el);
    for (let col = 0; col < W; col++) { const k = 4 * (row * W + col); for (let i = 0; i < 3; i++) s[i] += data[k + i] * dw; }
    w += dw * W;
  }
  return s.map((v) => v / w);
}

/** The brightest `frac` (by solid angle) of the upper hemisphere: its mean colour and mean direction (file azimuth u). */
export function brightest(hdr, frac = 0.01) {
  const { width: W, height: H, data } = hdr, px = [];
  for (let row = 0; row < H; row++) {
    const el = 90 - ((row + 0.5) * 180) / H;
    if (el <= 0) continue;
    const dw = Math.cos((el * Math.PI) / 180);
    for (let col = 0; col < W; col++) {
      const k = 4 * (row * W + col), c = [data[k], data[k + 1], data[k + 2]];
      px.push({ lum: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2], c, dw, az: ((col + 0.5) / W) * 360, el });
    }
  }
  px.sort((a, b) => b.lum - a.lum);
  const total = px.reduce((t, p) => t + p.dw, 0), s = [0, 0, 0], az = [0, 0];
  let w = 0, el = 0;
  for (const p of px) {
    if (w > total * frac) break;
    w += p.dw; el += p.el * p.dw;
    for (let i = 0; i < 3; i++) s[i] += p.c[i] * p.dw;
    az[0] += Math.cos((p.az * Math.PI) / 180) * p.dw; az[1] += Math.sin((p.az * Math.PI) / 180) * p.dw;
  }
  return { linear: s.map((v) => v / w), azimuth_u_deg: ((Math.atan2(az[1], az[0]) * 180) / Math.PI + 360) % 360, elevation_deg: el / w };
}

/** A light's colour from a linear radiance: the hue at full strength (max channel 1), as sRGB hex (three's Color.set). */
export const lightHex = (lin) => hexOf(lin.map((v) => v / Math.max(...lin)).map(srgb));
