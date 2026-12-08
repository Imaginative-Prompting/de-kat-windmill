// The bake's --outdoor-los (blender/bake/outdoor_sight.py): its own tests, and that without the flag the bake takes the
// same path as before.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const repo = (path: string) => fileURLToPath(new URL(`../../../${path}`, import.meta.url));

test("outdoor sight: what is seen, how it is charted and where it may be packed", () => {
  const run = spawnSync("python3", [repo("blender/bake/test_outdoor_sight.py")], { encoding: "utf8", env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" } });
  assert.equal(run.status, 0, run.stderr);
});

test("the bake relights outdoor faces only with --outdoor-los, before it hashes the atlas, and keeps them out of the HDR scale", () => {
  const bake = readFileSync(repo("blender/bake/bake_area.py"), "utf8");
  assert.match(bake, /add_argument\("--outdoor-los", action="store_true"/);
  assert.equal(bake.match(/relight_outdoor_faces\(/g)?.length, 2, "defined once, called once");
  assert.match(bake, /outdoor_mask: np\.ndarray \| None = None\n    if args\.outdoor_los:[\s\S]{0,300}outdoor_mask = relight_outdoor_faces\(/);
  assert.ok(bake.indexOf("outdoor_mask = relight_outdoor_faces(") < bake.indexOf('uv_stats["layout_sha256"] = uv_layout_sha256('));
  assert.match(bake, /scale_mask = opaque_valid_mask if new_texels is None else opaque_valid_mask & ~new_texels\n    hdr_scale = choose_hdr_scale\(combined_raw, valid_mask=scale_mask,/);
});

test("the new charts are denoised and spread apart from the rest, which is treated as without the flag", () => {
  const bake = readFileSync(repo("blender/bake/bake_area.py"), "utf8");
  assert.match(bake, /new_texels = None if outdoor_mask is None else \(valid_mask \| glass_mask\) & outdoor_mask/);
  assert.match(bake, /apart = \[opaque_valid_mask\] if new_texels is None else \[opaque_valid_mask & ~new_texels, opaque_valid_mask & new_texels\]/);
  assert.match(bake, /old_texels = valid_mask if new_texels is None else valid_mask & ~new_texels\n    combined_lin = dilate_atlas_rgb\(combined_raw, old_texels, iterations=margin_2k\)\n    if new_texels is not None:\n        combined_lin = lay_over\(/);
});
