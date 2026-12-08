// The media archive: every file the app needs in app/public that git doesn't track and the asset step doesn't make.
//   node tools/media/pack.mjs --public app/public --out <dir> --manifest media/manifest.json --name <archive name>
// Run it in a checkout whose asset step has just run (npm run assets), so textures/ship.json is the build's own list.
// It takes:
//   - the packed model (models/mill-grey.glb) and its visible set (models/mill-grey.visible.json, made by a browser run of
//     app/tools/visible-set.mjs, so not by the asset step);
//   - each baked area in bake/index.json: its area GLB and its two lightmaps, and its night bake's lightmaps;
//   - every sky the lighting preset names (assets/env/lighting.json);
//   - every file textures/ship.json lists (the 128 px previews, the phone tier and the 1K tier the model wears), and the
//     indexes of the registered surfaces (textures/*/index.json).
// It leaves out what git tracks and what the asset step regenerates (models/index.json, tracks, gate, models/bake/,
// basis/, env/lighting.json, textures/library.json, textures/ship.json). The 2K texture tier is not carried: no build
// ships it unless WINDMILL_SHIP_2K is set, and docs/BUILDING.md rebuilds it.
// Writes <out>/<name>.tar.gz (gzip saves about a tenth: the KTX2 maps are Zstd-supercompressed already) and the
// manifest: every file's path, bytes and sha256, and the archive's own size and sha256. Both targets are explicit.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { nightBakeFiles } from "../../app/tools/night-bake-files.ts";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const args = Object.fromEntries(process.argv.slice(2).reduce((a, x, i, all) => (x.startsWith("--") ? [...a, [x.slice(2), all[i + 1]]] : a), []));
for (const k of ["public", "out", "manifest", "name"]) {
  if (!args[k]) {
    console.error("usage: node tools/media/pack.mjs --public app/public --out <dir> --manifest media/manifest.json --name <archive name>");
    process.exit(2);
  }
}
const pub = resolve(args.public), out = resolve(args.out), manifestFile = resolve(args.manifest);
if (!/^[a-z0-9][a-z0-9._-]*$/.test(args.name)) { console.error(`pack: archive name ${args.name}: use a-z, 0-9, . _ -`); process.exit(2); }
const read = (p) => JSON.parse(readFileSync(join(pub, p), "utf8"));
const sha256 = (f) => createHash("sha256").update(readFileSync(f)).digest("hex");

const want = new Set(["models/mill-grey.glb", "models/mill-grey.visible.json"]);
// The baked areas the asset step cuts down, and their night bakes.
for (const area of Object.keys(read("bake/index.json").areas)) {
  const m = read(`bake/${area}/manifest.json`);
  want.add(m.glb.url);
  for (const u of [m.lightmap?.phone_1k?.url, m.lightmap?.desktop_2k?.url, m.probes?.url, ...(m.extra_probes ?? []).map((e) => e.url)]) if (u) want.add(u);
  for (const u of nightBakeFiles(pub, area, (line) => console.log(`pack: ${line.replace(/^assets: /, "")}`))) want.add(u);
}
// The skies.
for (const p of JSON.parse(readFileSync(join(repo, "assets/env/lighting.json"), "utf8")).presets) want.add(p.threejs.hdri_url.replace(/^\//, ""));
// The textures the build ships, and the registered surfaces' indexes.
const ship = read("textures/ship.json").files;
for (const u of ship) want.add(u);
// And every byte-identical copy of a shipped texture. The asset step lists identical maps once, under the first path (in
// sort order) among the copies it finds, so a download without the other copies would keep names whose files it lacks.
const TEXTURE_DIRS = ["textures", "textures-phone", "textures-preview"];
const walk = (dir) => readdirSync(join(pub, dir), { withFileTypes: true })
  .flatMap((d) => d.isDirectory() ? walk(`${dir}/${d.name}`) : d.isFile() ? [`${dir}/${d.name}`] : []);
const byHash = new Map();
for (const p of TEXTURE_DIRS.filter((d) => existsSync(join(pub, d))).flatMap(walk)) {
  const h = sha256(join(pub, p));
  byHash.set(h, [...(byHash.get(h) ?? []), p]);
}
let copies = 0;
for (const u of ship) {
  if (!TEXTURE_DIRS.some((d) => u.startsWith(`${d}/`))) continue;
  for (const p of byHash.get(sha256(join(pub, u))) ?? []) if (!want.has(p)) { want.add(p); copies++; }
}
console.log(`pack: ${copies} byte-identical copies of shipped textures included`);
for (const dir of readdirSync(join(pub, "textures"), { withFileTypes: true }).filter((d) => d.isDirectory())) {
  if (existsSync(join(pub, "textures", dir.name, "index.json"))) want.add(`textures/${dir.name}/index.json`);
}

const REGENERATED = [/^models\/index\.json$/, /^models\/[^/]+\.(tracks|gate)\.json$/, /^models\/bake\//, /^basis\//, /^env\/lighting\.json$/,
  /^textures\/(library|ship)\.json$/];
const tracked = new Set(execFileSync("git", ["-C", repo, "ls-files", "-z", "--", relative(repo, pub)], { encoding: "utf8" })
  .split("\0").filter(Boolean).map((p) => relative(pub, join(repo, p))));
const files = [...want].filter((p) => !tracked.has(p) && !REGENERATED.some((r) => r.test(p))).sort();
const missing = files.filter((p) => !existsSync(join(pub, p)));
if (missing.length) { console.error(`pack: ${missing.length} files missing in ${pub}, e.g. ${missing.slice(0, 5).join(", ")}`); process.exit(1); }

mkdirSync(out, { recursive: true });
const list = join(out, `${args.name}.list`), tar = join(out, `${args.name}.tar.gz`);
writeFileSync(list, files.join("\n") + "\n");
// Owner and group 0, and on macOS no extended attributes or ._ files: the same archive whoever packs it.
const bsd = /bsdtar/.test(execFileSync("tar", ["--version"], { encoding: "utf8" }));
const owner = bsd ? ["--no-xattrs", "--no-mac-metadata", "--uid", "0", "--gid", "0"] : ["--owner=0", "--group=0", "--numeric-owner"];
execFileSync("tar", [...owner, "-czf", tar, "-C", pub, "-T", list], { env: { ...process.env, COPYFILE_DISABLE: "1" }, stdio: "inherit" });
const entries = files.map((p) => ({ path: p, bytes: statSync(join(pub, p)).size, sha256: sha256(join(pub, p)) }));
const head = (() => { try { return execFileSync("git", ["-C", repo, "rev-parse", "HEAD"], { encoding: "utf8" }).trim(); } catch { return null; } })();
const groups = {};
for (const e of entries) {
  const g = e.path.startsWith("textures-preview/") ? "textures: 128 px previews" : e.path.startsWith("textures-phone/") ? "textures: phone tier"
    : e.path.startsWith("textures/") ? "textures: 1K tier and surface indexes" : e.path.startsWith("bake/") ? "baked light" : e.path.startsWith("env/") ? "skies (HDRI)" : "model";
  groups[g] = (groups[g] ?? 0) + e.bytes;
}
const manifest = {
  schema: "windmill-media-v1",
  name: args.name,
  about: "The app's media: unpack into app/public (npm run media). Made by tools/media/pack.mjs; rebuilt from source by docs/BUILDING.md.",
  packed_from_commit: head,
  archive: { file: `${args.name}.tar.gz`, url: null, bytes: statSync(tar).size, sha256: sha256(tar) },
  bytes: entries.reduce((a, e) => a + e.bytes, 0),
  groups,
  files: entries,
};
// Keep a published URL that is already set for this same archive.
if (existsSync(manifestFile)) {
  const old = JSON.parse(readFileSync(manifestFile, "utf8"));
  if (old.archive?.sha256 === manifest.archive.sha256 && old.archive?.url) manifest.archive.url = old.archive.url;
}
mkdirSync(dirname(manifestFile), { recursive: true });
writeFileSync(manifestFile, JSON.stringify(manifest, null, 1) + "\n");
const mb = (b) => (b / 1e6).toFixed(1);
console.log(`pack: ${files.length} files, ${mb(manifest.bytes)} MB -> ${relative(process.cwd(), tar)} (${mb(manifest.archive.bytes)} MB, sha256 ${manifest.archive.sha256.slice(0, 12)})`);
for (const [g, b] of Object.entries(groups)) console.log(`  ${g}: ${mb(b)} MB`);
