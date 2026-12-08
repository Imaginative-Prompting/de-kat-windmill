// node --test tools/public-guard.test.ts : the asset step writes only into its own checkout's public/.
import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeTargetProblems } from "./public-guard.ts";

/** A checkout's app/ with its own public/ folders, and another checkout to link into. */
function checkouts() {
  const root = mkdtempSync(join(tmpdir(), "public-guard-"));
  const mine = join(root, "lane/app"), main = join(root, "main/app");
  for (const app of [mine, main]) for (const d of ["models", "textures", "env", "basis"]) mkdirSync(join(app, "public", d), { recursive: true });
  return { root, mine, main };
}

test("its own folders: nothing to refuse", () => {
  const { root, mine } = checkouts();
  assert.deepEqual(writeTargetProblems(mine), []);
  rmSync(root, { recursive: true });
});

test("a written folder linked into another checkout (2 Dec: textures/ into main's) is refused; a read-only one isn't checked", () => {
  const { root, mine, main } = checkouts();
  rmSync(join(mine, "public/textures"), { recursive: true });
  symlinkSync(join(main, "public/textures"), join(mine, "public/textures"));
  mkdirSync(join(main, "public/textures-phone"), { recursive: true });
  symlinkSync(join(main, "public/textures-phone"), join(mine, "public/textures-phone")); // read only: fine
  const p = writeTargetProblems(mine);
  assert.equal(p.length, 1);
  assert.match(p[0], /^public\/textures is a link/);
  rmSync(root, { recursive: true });
});

test("public/ itself a link, a written file a link, or a folder whose parent is a link: each refused", () => {
  const { root, mine, main } = checkouts();
  writeFileSync(join(main, "public/textures/library.json"), "{}");
  symlinkSync(join(main, "public/textures/library.json"), join(mine, "public/textures/library.json"));
  assert.match(writeTargetProblems(mine).join("; "), /public\/textures\/library\.json is a link/);
  rmSync(join(mine, "public/models"), { recursive: true });
  symlinkSync(join(main, "public/models"), join(mine, "public/models"));
  mkdirSync(join(main, "public/models/bake"), { recursive: true });
  const p = writeTargetProblems(mine).join("; ");
  assert.match(p, /public\/models is a link/);
  assert.match(p, /public\/models\/bake resolves outside public\//);
  const other = join(root, "other/app");
  mkdirSync(other, { recursive: true });
  symlinkSync(join(main, "public"), join(other, "public"));
  assert.match(writeTargetProblems(other).join("; "), /^public\/ is a link/);
  rmSync(root, { recursive: true });
});

test("the materials writers' targets under the checkout: assets/materials or a texture tier linked elsewhere is refused (the CLI too)", async () => {
  const { MATERIAL_TARGETS, linkProblems } = await import("./public-guard.ts");
  const { spawnSync } = await import("node:child_process");
  const root = mkdtempSync(join(tmpdir(), "public-guard-mat-"));
  const lane = join(root, "lane"), main = join(root, "main");
  for (const c of [lane, main]) for (const d of MATERIAL_TARGETS.dirs) mkdirSync(join(c, d), { recursive: true });
  assert.deepEqual(linkProblems(lane, MATERIAL_TARGETS.dirs, MATERIAL_TARGETS.files), []);
  const cli = (r: string) => spawnSync(process.execPath, [new URL("./public-guard.ts", import.meta.url).pathname, "--materials", "--root", r], { encoding: "utf8" });
  assert.equal(cli(lane).status, 0);
  rmSync(join(lane, "app/public/textures-phone"), { recursive: true });
  symlinkSync(join(main, "app/public/textures-phone"), join(lane, "app/public/textures-phone"));
  assert.match(linkProblems(lane, MATERIAL_TARGETS.dirs, MATERIAL_TARGETS.files).join("; "), /app\/public\/textures-phone is a link/);
  const r = cli(lane);
  assert.equal(r.status, 1);
  assert.match(r.stderr, /refusing to write: app\/public\/textures-phone is a link/);
  rmSync(root, { recursive: true });
});

test("a file-level link inside a real written folder is refused (2 Dec: a worktree's assets/materials held 1,257), at any depth", async () => {
  const { MATERIAL_TARGETS, linkProblems } = await import("./public-guard.ts");
  const root = mkdtempSync(join(tmpdir(), "public-guard-files-"));
  const lane = join(root, "lane"), main = join(root, "main");
  for (const c of [lane, main]) for (const d of MATERIAL_TARGETS.dirs) mkdirSync(join(c, d), { recursive: true });
  mkdirSync(join(main, "assets/materials/kapperij-timber"), { recursive: true });
  writeFileSync(join(main, "assets/materials/kapperij-timber/wall-boards_basecolor_1k.png"), "png");
  mkdirSync(join(lane, "assets/materials/kapperij-timber"), { recursive: true });
  writeFileSync(join(lane, "assets/materials/kapperij-timber/material.json"), "{}"); // its own file: fine
  assert.deepEqual(linkProblems(lane, MATERIAL_TARGETS.dirs, MATERIAL_TARGETS.files), []);
  symlinkSync(join(main, "assets/materials/kapperij-timber/wall-boards_basecolor_1k.png"), join(lane, "assets/materials/kapperij-timber/wall-boards_basecolor_1k.png"));
  const p = linkProblems(lane, MATERIAL_TARGETS.dirs, MATERIAL_TARGETS.files, "").join("; ");
  assert.match(p, /assets\/materials holds 1 link \(assets\/materials\/kapperij-timber\/wall-boards_basecolor_1k\.png\)/);
  rmSync(root, { recursive: true });
});
