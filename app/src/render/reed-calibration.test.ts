// The tower thatch's gains live in one file (reed-calibration.json). The app's shader and the bake's bounce light both
// read it: if either stops, or writes a gain of its own, the two can drift apart without anything looking broken.
import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { reedFragment, reedFragmentWith } from "./reed-surface.ts";
import calibration from "./reed-calibration.json" with { type: "json" };

const repo = (path: string) => new URL(`../../../${path}`, import.meta.url).pathname;
const source = (path: string) => readFileSync(repo(path), "utf8");
// Numbers no calibration would hold, to see them arrive.
const probe = { bare: [0.111, 0.222, 0.333], net: [0.444, 0.555, 0.666], west: [0.777, 0.888, 0.999] };

test("the app's tower reed takes its gains from the calibration file", () => {
  assert.ok(reedFragmentWith(probe).includes("diffuseColor.rgb *= mix(vec3(0.1110,0.2220,0.3330),vec3(0.4440,0.5550,0.6660),onBand*(1.0-reedStraw));"));
  assert.ok(reedFragmentWith(probe).includes("bound*=mix(vec3(1.0),vec3(0.7770,0.8880,0.9990),westWrap);"));
  assert.equal(reedFragment, reedFragmentWith(calibration.tower));
  const shader = source("app/src/render/reed-surface.ts");
  assert.match(shader, /^import calibration from "\.\/reed-calibration\.json"/m);
  assert.match(shader, /^export const reedFragment = reedFragmentWith\(calibration\.tower\);$/m);
  assert.match(shader, /diffuseColor\.rgb \*= mix\(\$\{vec3\(tower\.bare\)\},\$\{vec3\(tower\.net\)\},onBand\*\(1\.0-reedStraw\)\);/);
  assert.match(shader, /bound\*=mix\(vec3\(1\.0\),\$\{vec3\(tower\.west\)\},westWrap\);/);
});

test("the bake gives Cycles the same gains from the same file", () => {
  const reader = repo("blender/bake/reed_calibration.py");
  const gains = (...args: string[]) => {
    const run = spawnSync("python3", [reader, ...args], { encoding: "utf8" });
    assert.equal(run.status, 0, run.stderr);
    return JSON.parse(run.stdout) as Record<string, number[]>;
  };
  const bands = (tower: typeof probe) => ({
    "north-green-net": tower.net,
    "west-wire-over-straw": tower.bare,
    "upper-bare-reed": tower.bare,
    "north-bare-reed": tower.bare,
  });
  const dir = mkdtempSync(join(tmpdir(), "reed-"));
  try {
    writeFileSync(join(dir, "c.json"), JSON.stringify({ tower: probe }));
    assert.deepEqual(gains(join(dir, "c.json")), bands(probe));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  assert.deepEqual(gains(), bands(calibration.tower)); // left to itself, the app's own file
  const bake = source("blender/bake/bake_area.py");
  assert.match(bake, /^from reed_calibration import tower_gains$/m);
  assert.match(bake, /^ {4}gains = tower_gains\(\)/m);
  assert.match(bake, /arr = arr \* np\.array\(gains\[k\], dtype=np\.float32\)/);
});

test("the reed is laid by where it stood, so it goes with the thatch in the exploded view", () => {
  const live = reedFragment.split("\n").filter((line) => line.includes("vWPos") && !line.trim().startsWith("//"));
  assert.equal(live.length, 1, `only the camera-distance fade may read the live position:\n${live.join("\n")}`);
  assert.match(live[0], /reedNear.*cameraPosition/);
  const shader = readFileSync(new URL("./library-shader.ts", import.meta.url), "utf8");
  assert.match(shader, /libRestPos = vWPos; vLibRest = libRestPos;/);
});
