// node --test src/render/water-fresnel.test.ts
import { test } from "node:test";
import assert from "node:assert/strict";
import { FRESNEL_STEPS, schlick, waterFresnelTables, waveSlopeSigma } from "./water-fresnel.ts";

const at = (t: number[], deg: number) => {
  const x = Math.cos((deg * Math.PI) / 180) * (FRESNEL_STEPS - 1), i = Math.min(Math.floor(x), FRESNEL_STEPS - 2), f = x - i;
  return t[i] * (1 - f) + t[i + 1] * f;
};

test("the waves' slope matches Cox–Munk for clean water at the replay's 4.1 m/s", () => {
  const total = waveSlopeSigma() * Math.SQRT2, coxMunk = Math.sqrt(0.003 + 0.00512 * 4.1);
  assert.ok(Math.abs(total / coxMunk - 1) < 0.1, `${total} vs ${coxMunk}`);
});

test("rippled water: as a flat mirror seen from above, much less at grazing (Monte Carlo, 400k facets, 5 Dec)", () => {
  const { vis } = waterFresnelTables(waveSlopeSigma());
  // The independent Monte Carlo (Gaussian slopes, projected-area weighted, back-facing excluded) gave these.
  for (const [deg, mc] of [[60, 0.058], [70, 0.141], [80, 0.307], [85, 0.408], [87, 0.448]] as const) {
    assert.ok(Math.abs(at(vis, deg) - mc) < 0.012, `${deg}°: ${at(vis, deg).toFixed(3)} vs ${mc}`);
  }
  assert.ok(Math.abs(at(vis, 60) / schlick(Math.cos(Math.PI / 3)) - 1) < 0.2, "steep: about the flat value");
  assert.ok(at(vis, 85) / schlick(Math.cos((85 * Math.PI) / 180)) < 0.7, "grazing: well under the flat value");
});

test("the tables run from grazing to straight down, monotone where it matters", () => {
  const { vis, mean } = waterFresnelTables(waveSlopeSigma());
  assert.equal(vis.length, FRESNEL_STEPS);
  assert.equal(mean.length, FRESNEL_STEPS);
  assert.ok(Math.abs(vis[FRESNEL_STEPS - 1] - 0.02) < 0.005 && Math.abs(mean[FRESNEL_STEPS - 1] - 0.02) < 0.005, "straight down: F0");
  for (let k = 1; k < FRESNEL_STEPS; k++) assert.ok(vis[k] <= vis[k - 1] + 1e-9, `vis falls as the view steepens (${k})`);
});
