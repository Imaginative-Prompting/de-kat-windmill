// node --test src/render/uv-density.test.ts : the UV density check's maths and verdicts.
import { test } from "node:test";
import assert from "node:assert/strict";
import { DensityTally, densityFailures, triangleGradient, weightedMedian } from "./uv-density.ts";

const close = (a: number, b: number, eps = 1e-9) => assert.ok(Math.abs(a - b) < eps, `${a} vs ${b}`);

test("a flat triangle: the gradient is the repeats per metre along u and v, apart", () => {
  const g = triangleGradient([0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0], [2, 0], [0, 0.5])!;
  close(g.gu, 2);
  close(g.gv, 0.5);
  close(g.area, 0.5);
  assert.equal(g.degenerate, false);
});

test("orientation and a rotated texture don't change it; a sheared world triangle is measured along its plane", () => {
  // The same 2/m mapping, the triangle tilted in 3D and the texture turned 30° in its plane.
  const a = (30 * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  const ex = [0.6, 0.8, 0], ey = [0, 0, 1]; // orthonormal axes of the plane
  const P = (x: number, y: number) => [ex[0] * x + ey[0] * y, ex[1] * x + ey[1] * y, ex[2] * x + ey[2] * y] as const;
  const T = (x: number, y: number) => [2 * (c * x - s * y), 2 * (s * x + c * y)] as const;
  const g = triangleGradient(P(0, 0), P(1.3, 0.2), P(0.4, 0.9), T(0, 0), T(1.3, 0.2), T(0.4, 0.9))!;
  close(g.gu, 2, 1e-9);
  close(g.gv, 2, 1e-9);
});

test("no world area: no gradient; no UV area: degenerate", () => {
  assert.equal(triangleGradient([0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0], [1, 0], [0, 1]), null);
  assert.equal(triangleGradient([0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3], [0.3, 0.3], [0.3, 0.3])!.degenerate, true);
});

test("the median is weighted by area", () => {
  assert.equal(weightedMedian([1, 2, 3], [1, 1, 10]), 3);
  assert.equal(weightedMedian([1, 2, 3], [10, 1, 1]), 1);
});

test("verdicts: within ±10% passes, beyond fails per axis, degenerate fails, 0..1 charts aren't scaled", () => {
  const t = new DensityTally();
  const tri = (gu: number, gv: number, area = 1, degenerate = false) => ({ area, gu, gv, degenerate });
  t.add("ok/a", [2, 2], tri(0.47, 0.53));
  t.add("off/a", [0.5, 0.5], tri(1, 2));
  t.add("rope/indoor", [0.25, 0.25], tri(4, 4, 0.1));
  t.add("rope/indoor", [0.25, 0.25], tri(0, 0, 0.9, true));
  t.add("chart/a", undefined, tri(0.3, 3));
  const f = densityFailures(t.results());
  assert.equal(f.length, 2, f.join("\n"));
  assert.match(f[0], /^off\/a: UV density u 1\.000\/m, v 2\.000\/m; uv_scale_m \[0\.5, 0\.5\] wants 2\.000, 2\.000 \(-50%, \+0%\)/);
  assert.match(f[1], /^rope\/indoor: degenerate TEXCOORD_0 \(90% of its area/);
});

test("grain UVs (TEXCOORD_2): measured against uv2_scale_m; unsized, unused or partial fail; absent is only listed", () => {
  const base = { triangles: 10, area: 4, degenerateShare: 0 };
  const ok = { ...base, key: "exterior-projected/stage-deck TEXCOORD_2", uvSet: 2 as const, scaleM: [2.2, 2.2] as [number, number], u: 1 / 2.2, v: 1 / 2.2 };
  assert.deepEqual(densityFailures([ok]), []);
  const off = densityFailures([{ ...ok, u: 0.6 }]);
  assert.equal(off.length, 1);
  assert.match(off[0], /TEXCOORD_2 density u 0\.600\/m.*uv2_scale_m \[2\.2, 2\.2\]/);
  assert.match(densityFailures([{ ...ok, degenerateShare: 0.8 }])[0], /degenerate TEXCOORD_2/);
  const finding = (grain: "absent" | "partial" | "unsized" | "unused") => ({ ...base, key: "x/y TEXCOORD_2", uvSet: 2 as const, u: 0, v: 0, grain });
  assert.deepEqual(densityFailures([finding("absent")]), []);
  assert.match(densityFailures([finding("partial")])[0], /some of its meshes only/);
  assert.match(densityFailures([finding("unsized")])[0], /without extras\.library\.uv2_scale_m/);
  assert.match(densityFailures([finding("unused")])[0], /uv2_scale_m without TEXCOORD_2/);
});
