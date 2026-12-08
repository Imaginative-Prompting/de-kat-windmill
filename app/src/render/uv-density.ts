// The UV density check (docs/contract.md, materials: "the asset step fails when a material's median UV density is more
// than 10% off 1 / uv_scale_m, or degenerate"). TEXCOORD_0 is glTF's own coordinate (1 = one repeat), so on a tileable the
// UV gradient along the surface, per metre, is 1 / tile size: measured per triangle and for u and v apart (tiles needn't
// be square), then an area-weighted median per material, so seams and a few stretched triangles don't decide it.

export interface Gradient {
  /** World area of the triangle, m². */
  area: number;
  /** |∇u| and |∇v| along the triangle's plane: UV units per metre. */
  gu: number;
  gv: number;
  /** The triangle has area in the world but none in UV space. */
  degenerate: boolean;
}

type V3 = readonly [number, number, number];
type V2 = readonly [number, number];

/** The UV gradients of one triangle (world positions in metres, its UVs). Null for a sliver with no world area. */
export function triangleGradient(p0: V3, p1: V3, p2: V3, t0: V2, t1: V2, t2: V2): Gradient | null {
  const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
  const a = e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2], b = e1[0] * e2[0] + e1[1] * e2[1] + e1[2] * e2[2];
  const c = e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
  const det = a * c - b * b; // |e1 × e2|²
  if (det < 1e-12) return null;
  const area = Math.sqrt(det) / 2;
  // The gradient g of a coordinate lies in the plane, g = x e1 + y e2, with g·e1 = Δ1 and g·e2 = Δ2; |g|² = Δᵀ G⁻¹ Δ.
  const norm = (d1: number, d2: number) => Math.sqrt(Math.max(0, (c * d1 * d1 - 2 * b * d1 * d2 + a * d2 * d2) / det));
  const du1 = t1[0] - t0[0], du2 = t2[0] - t0[0], dv1 = t1[1] - t0[1], dv2 = t2[1] - t0[1];
  const uvArea = Math.abs(du1 * dv2 - du2 * dv1) / 2;
  return { area, gu: norm(du1, du2), gv: norm(dv1, dv2), degenerate: uvArea < 1e-9 * Math.max(1, area) };
}

/** Area-weighted median. */
export function weightedMedian(values: number[], weights: number[]): number {
  const order = values.map((_, i) => i).sort((i, j) => values[i] - values[j]);
  const total = weights.reduce((s, w) => s + w, 0);
  let acc = 0;
  for (const i of order) {
    acc += weights[i];
    if (acc >= total / 2) return values[i];
  }
  return values[order[order.length - 1]] ?? NaN;
}

export interface MaterialDensity {
  /** material/variant */
  key: string;
  /** The tile size the model declared (uv_scale_m), or none for a 0..1 chart. */
  scaleM?: [number, number];
  triangles: number;
  area: number;
  /** Area-weighted medians, UV units per metre. */
  u: number;
  v: number;
  /** Share of the area whose triangles have no UV area. */
  degenerateShare: number;
  /** 2: this entry measures TEXCOORD_2, a camera-projected part's grain UV (contract faf953c; its size is uv2_scale_m);
   * otherwise TEXCOORD_0. */
  uvSet?: 2;
  /** A grain UV finding, not a measure: "absent" (a projected material none of whose meshes has TEXCOORD_2 yet: listed,
   * the detail blend samples it on the object-space plane), "partial" (on some of its meshes only), "unsized"
   * (TEXCOORD_2 without uv2_scale_m), "unused" (uv2_scale_m without TEXCOORD_2): the last three fail. */
  grain?: "absent" | "partial" | "unsized" | "unused";
}

/** Folds triangles into per-material densities. */
export class DensityTally {
  private by = new Map<string, { scaleM?: [number, number]; uvSet?: 2; gu: number[]; gv: number[]; w: number[]; deg: number; area: number }>();

  add(key: string, scaleM: [number, number] | undefined, g: Gradient, uvSet?: 2): void {
    let t = this.by.get(key);
    if (!t) { t = { scaleM, ...(uvSet ? { uvSet } : {}), gu: [], gv: [], w: [], deg: 0, area: 0 }; this.by.set(key, t); }
    t.area += g.area;
    if (g.degenerate) { t.deg += g.area; return; }
    t.gu.push(g.gu); t.gv.push(g.gv); t.w.push(g.area);
  }

  results(): MaterialDensity[] {
    return [...this.by].map(([key, t]) => ({
      key, scaleM: t.scaleM, ...(t.uvSet ? { uvSet: t.uvSet } : {}), triangles: t.w.length, area: t.area,
      u: t.w.length ? weightedMedian(t.gu, t.w) : 0, v: t.w.length ? weightedMedian(t.gv, t.w) : 0,
      degenerateShare: t.area > 0 ? t.deg / t.area : 1,
    })).sort((a, b) => a.key.localeCompare(b.key));
  }
}

/** Every material whose UVs break the contract: degenerate (over half its area), or a tileable more than `tol` off. */
export function densityFailures(list: MaterialDensity[], tol = 0.1): string[] {
  const out: string[] = [];
  const pct = (x: number) => `${x >= 0 ? "+" : ""}${Math.round(x * 100)}%`;
  for (const d of list) {
    if (d.grain === "partial") { out.push(`${d.key}: TEXCOORD_2 (grain UVs) on some of its meshes only`); continue; }
    if (d.grain === "unsized") { out.push(`${d.key}: TEXCOORD_2 (grain UVs) without extras.library.uv2_scale_m`); continue; }
    if (d.grain === "unused") { out.push(`${d.key}: extras.library.uv2_scale_m without TEXCOORD_2`); continue; }
    if (d.grain) continue; // "absent": listed by the asset step, not a failure
    const set = d.uvSet === 2 ? "TEXCOORD_2" : "TEXCOORD_0", field = d.uvSet === 2 ? "uv2_scale_m" : "uv_scale_m";
    if (d.degenerateShare > 0.5) { out.push(`${d.key}: degenerate ${set} (${Math.round(d.degenerateShare * 100)}% of its area has no UV area)`); continue; }
    if (!d.scaleM) continue;
    const [su, sv] = d.scaleM;
    const offU = d.u * su - 1, offV = d.v * sv - 1;
    if (Math.abs(offU) > tol || Math.abs(offV) > tol) {
      out.push(`${d.key}: ${d.uvSet === 2 ? "TEXCOORD_2" : "UV"} density u ${d.u.toFixed(3)}/m, v ${d.v.toFixed(3)}/m; ${field} [${su}, ${sv}] wants ${(1 / su).toFixed(3)}, ${(1 / sv).toFixed(3)} (${pct(offU)}, ${pct(offV)})`);
    }
  }
  return out;
}
