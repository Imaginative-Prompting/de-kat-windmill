// The shed's tar and tile gains live in one file (shed-calibration.json, from the videos): the app's materials and the
// bake's both take them from it.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import calibration from "./shed-calibration.json" with { type: "json" };
import { albedoGainFragment, shedDefines, shedDefinesWith } from "./shed-surface.ts";

const repo = (path: string) => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const source = (path: string) => readFileSync(repo(path), "utf8");
const probe = { tar: [1.11, 2.22, 3.33], roof: [4.44, 5.55, 6.66] };

test("the walls, the roof and the drying shed take their gains from the calibration file", () => {
  const of = shedDefinesWith(probe);
  assert.deepEqual(of("shed-walls"), { LIB_ALBEDO_GAIN: "vec3(1.1100,2.2200,3.3300)" });
  assert.deepEqual(of("shed-roof"), { LIB_ALBEDO_GAIN: "vec3(4.4400,5.5500,6.6600)" });
  assert.deepEqual(of("drying-shed"), { LIB_ALBEDO_GAIN: "vec3(1.1100,2.2200,3.3300)", LIB_ALBEDO_GAIN_DARK: "" });
  assert.deepEqual(of("stage-skirt"), {});
  for (const variant of ["shed-walls", "shed-roof", "drying-shed"]) assert.deepEqual(shedDefines(variant), shedDefinesWith(calibration)(variant));
});

test("the library's materials get those defines and its shader applies them to the fetched albedo", () => {
  assert.match(source("app/src/render/library.ts"), /pick\.material === "exterior-projected"\) slot\.material\.defines = \{ \.\.\.slot\.material\.defines, \.\.\.shedDefines\(pick\.variant\) \};/);
  assert.match(albedoGainFragment, /#ifdef LIB_ALBEDO_GAIN[\s\S]*diffuseColor\.rgb \*= LIB_ALBEDO_GAIN;/);
  const shader = source("app/src/render/library-shader.ts");
  const fetched = shader.indexOf("diffuseColor.rgb = libBase.rgb;"), gained = shader.indexOf("${albedoGainFragment}");
  assert.ok(fetched > 0 && gained > fetched, "the gain follows the albedo's fetch");
});

test("the bake gives Cycles the same gains from the same file", () => {
  const reader = repo("blender/bake/shed_calibration.py");
  const gains = (...args: string[]) => {
    const run = spawnSync("python3", [reader, ...args], { encoding: "utf8" });
    assert.equal(run.status, 0, run.stderr);
    return JSON.parse(run.stdout) as Record<string, number[]>;
  };
  const variants = (g: typeof probe) => ({ "shed-walls": g.tar, "drying-shed": g.tar, "shed-roof": g.roof });
  const dir = mkdtempSync(join(tmpdir(), "shed-"));
  try {
    writeFileSync(join(dir, "probe.json"), JSON.stringify(probe));
    assert.deepEqual(gains(join(dir, "probe.json")), variants(probe));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  assert.deepEqual(gains(), variants(calibration));
  const bake = source("blender/bake/bake_area.py");
  assert.match(bake, /shed = shed_gains\(\)\.get\(vid\) if mid == SHED_LIBRARY else None\n\s+if shed:\n\s+apply_shed_gain\(nt, bc_inp, shed, vid in DARK_ONLY\)/);
});
