// The Zaan's reflectance by view angle (release 13, docs/decisions.md#release-13-light §3). Rippled water reflects less than a flat
// mirror at grazing angles: the eye sees only the wave facets turned towards it (the rest are hidden behind crests), and
// those meet the eye less obliquely. With the waves' measured slope statistics (σ, below) the reflectance a grazing eye
// sees is the Fresnel averaged over the VISIBLE facets (Gaussian slopes, back-facing facets excluded, each weighted by
// its projected area): at 85° from the normal 0.41 where a flat surface gives 0.64; at 60–70° the two agree. The 1 Dec
// constant 0.6 on the fresnel (fitted at the grazing 2058/2065) was this factor at those angles, and starved the water
// seen from the stage (2052) where it is ~1.
//
// The shader takes two tables over cos θ (θ: the view from the water's flat normal), 32 entries from cos θ = 0 to 1:
//   vis:  the visible-facet mean Fresnel (what the eye sees on average)
//   mean: the plain mean of the facets' Fresnel (every facet, as the per-pixel wave normal samples them)
// and sets each pixel's reflectance to vis × (its facet's own Fresnel ÷ mean): the average over the resolved waves is the
// visible-facet one, and each facet still shows lighter or darker. Where the waves are under a pixel and fade out, the
// pixel's facet is the flat one, and the shader uses vis directly.

/** Schlick's Fresnel for water (F0 0.02, IOR 1.333). */
export const schlick = (c: number) => 0.02 + 0.98 * Math.pow(1 - Math.min(Math.max(c, 0), 1), 5);

/**
 * The waves' slope rms per axis at the default wave slope (0.9): the ripple map measured (env-zaan-water normal_1k.png,
 * tex − 0.5 rms x 0.028, y 0.127), two samples summed (one turned), × 0.9: 0.165 total, Cox–Munk's 0.155 for clean
 * water at the replay's 4.1 m/s. Per axis, as an isotropic Gaussian: 0.165 / √2.
 */
export const waveSlopeSigma = (waveSlope = 0.9) => (0.165 / Math.SQRT2) * (waveSlope / 0.9);

export const FRESNEL_STEPS = 32;

/** The two tables for slope σ per axis, by quadrature over the slope Gaussian (±4σ, n × n nodes). */
export function waterFresnelTables(sigma: number, n = 64): { vis: number[]; mean: number[] } {
  const vis: number[] = [], mean: number[] = [];
  const nodes: { m: [number, number, number]; w: number }[] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const sx = (-4 + (8 * (i + 0.5)) / n) * sigma, sy = (-4 + (8 * (j + 0.5)) / n) * sigma;
    const w = Math.exp(-(sx * sx + sy * sy) / (2 * sigma * sigma));
    const len = Math.hypot(sx, sy, 1);
    nodes.push({ m: [-sx / len, -sy / len, 1 / len], w });
  }
  for (let k = 0; k < FRESNEL_STEPS; k++) {
    const c = k / (FRESNEL_STEPS - 1), s = Math.sqrt(1 - c * c);
    let fv = 0, wv = 0, fm = 0, wm = 0;
    for (const { m, w } of nodes) {
      const vm = m[0] * s + m[2] * c;               // the eye along (sin θ, 0, cos θ)
      const f = schlick(vm);
      fm += w * f; wm += w;
      if (vm > 0) { const a = (w * vm) / m[2]; fv += a * f; wv += a; }
    }
    vis.push(wv > 0 ? fv / wv : schlick(c));
    mean.push(fm / wm);
  }
  return { vis, mean };
}
