// The opening restores the full app's shader values from a capture. A "this map is in" flag it cannot back with a map
// draws black, so every such flag in the library shader has to be listed in src/opening/flags.mjs.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import test from "node:test";
import { NOT_CARRIED, SET_BY_OPENING } from "../src/opening/flags.mjs";

const render = new URL("../src/render/", import.meta.url);
const flags = new Set(readdirSync(render)
  .filter((name) => name.endsWith(".ts") && !name.endsWith(".test.ts"))
  .flatMap((name) => [...readFileSync(new URL(name, render), "utf8").matchAll(/uniform\s+float\s+(uHas[A-Z]\w*|u\w+Ready)\b/g)].map((m) => m[1])));

test("every map flag in the library shader is decided for the opening", () => {
  assert.ok(flags.has("uReliefReady") && flags.has("uHasCity"), "the scan finds the flags it is for");
  const undecided = [...flags].filter((flag) => !NOT_CARRIED.has(flag) && !SET_BY_OPENING.has(flag));
  assert.deepEqual(undecided, [], "add each to src/opening/flags.mjs: bind its map, or never restore it");
});

test("the opening restores no flag it has no map for", () => {
  const scene = readFileSync(new URL("../src/opening/scene.mjs", import.meta.url), "utf8");
  assert.match(scene, /if\(!NOT_CARRIED\.has\(key\)\)setUniform\(shader\.uniforms\[key\],val\)/);
});
