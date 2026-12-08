import { Data3DTexture, DataUtils, HalfFloatType, LinearFilter, RGBAFormat } from "three";

// Bounds used by the fragment shader and the offline opening visibility pass.
export const probeNormalOffset = 0.4;
export const probeOuterFade = 1.25;

export interface Probes { resolution: [number, number, number]; bounds_min: [number, number, number]; bounds_max: [number, number, number]; probes: [number, number, number][][] }

/** The probes of one grid as LightProbeGridWebGL's atlas: 7 RGBA sub-volumes of the 27 SH floats, padded along z. */
export function probeAtlas(p: Probes): Data3DTexture {
  const [nx, ny, nz] = p.resolution;
  const padded = nz + 2, depth = 7 * padded;
  const data = new Uint16Array(nx * ny * depth * 4);
  const put = (x: number, y: number, z: number, t: number, f: number[]) => {
    const o = (x + nx * (y + ny * z)) * 4;
    for (let c = 0; c < 4; c++) data[o + c] = DataUtils.toHalfFloat(f[4 * t + c] ?? 0);
  };
  for (let iz = 0; iz < nz; iz++) for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    const f = p.probes[ix + nx * (iy + ny * iz)].flat();
    for (let t = 0; t < 7; t++) {
      put(ix, iy, t * padded + 1 + iz, t, f);
      if (iz === 0) put(ix, iy, t * padded, t, f); // padding: a copy of the first and last data slices
      if (iz === nz - 1) put(ix, iy, t * padded + nz + 1, t, f);
    }
  }
  return packedProbeAtlas(data, nx, ny, depth);
}

/** Restore the same half-float coefficients from the opening packet. */
export function packedProbeAtlas(data: Uint16Array, nx: number, ny: number, depth: number): Data3DTexture {
  if (data.length !== nx * ny * depth * 4) throw new Error("Invalid packed probe atlas dimensions");
  const tex = new Data3DTexture(data, nx, ny, depth);
  tex.format = RGBAFormat;
  tex.type = HalfFloatType;
  tex.minFilter = tex.magFilter = LinearFilter;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}
