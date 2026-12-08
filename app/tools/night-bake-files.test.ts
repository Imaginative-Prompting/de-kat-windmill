// node --test tools/night-bake-files.test.ts : a build ships a night bake whole and only when it fits the day bake.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { isNightFile, nightBakeFiles } from "./night-bake-files.ts";

test("the night bake is shipped whole beside its day bake, or not at all", () => {
  const pub = mkdtempSync(join(tmpdir(), "night-"));
  const put = (name: string, body: string | object = "x") => { mkdirSync(dirname(join(pub, name)), { recursive: true }); writeFileSync(join(pub, name), typeof body === "string" ? body : JSON.stringify(body)); };
  const day = { source_glb_sha256: "glb", uv_atlas: { layout_sha256: "atlas" } };
  const night = {
    ...day, lamps_only: true, probes: { url: "bake/m-lamps/probes.json" }, extra_probes: [{ url: "bake/m-lamps/probes_room.json" }],
    lightmap: { phone_1k: { url: "bake/m-lamps/lightmap_1k.ktx2" }, desktop_2k: { url: "bake/m-lamps/lightmap_2k.ktx2" } },
  };
  const said: string[] = [];
  try {
    put("bake/m/manifest.json", day);
    assert.deepEqual(nightBakeFiles(pub, "m", (s) => said.push(s)), []);
    assert.equal(said.length, 0, "no folder is nothing to say");
    put("bake/m-lamps/manifest.json", night);
    for (const f of ["probes.json", "probes_room.json", "lightmap_1k.ktx2"]) put(`bake/m-lamps/${f}`);
    assert.deepEqual(nightBakeFiles(pub, "m", (s) => said.push(s)), []);
    assert.match(said.at(-1)!, /lightmap_2k\.ktx2 missing/);
    put("bake/m-lamps/lightmap_2k.ktx2");
    const files = nightBakeFiles(pub, "m", (s) => said.push(s));
    assert.equal(files.length, 5);
    assert.ok(files.every(isNightFile));
    assert.ok(!isNightFile("bake/m/manifest.json") && !isNightFile("textures/lamps/x.json"));
    put("bake/m-lamps/manifest.json", { ...night, uv_atlas: { layout_sha256: "moved" } });
    assert.deepEqual(nightBakeFiles(pub, "m", (s) => said.push(s)), []);
    assert.match(said.at(-1)!, /atlas/);
    put("bake/m-lamps/manifest.json", { ...night, source_glb_sha256: "old" });
    assert.deepEqual(nightBakeFiles(pub, "m", (s) => said.push(s)), []);
  } finally {
    rmSync(pub, { recursive: true, force: true });
  }
});
