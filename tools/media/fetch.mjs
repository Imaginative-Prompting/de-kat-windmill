// The media download: the archive media/manifest.json names, checked, unpacked into app/public.
//   npm run media                          (from app/) the published archive (media/manifest.json "archive.url")
//   npm run media -- --from <file|https>   an archive you already have, or another address
//   options: --public <dir> (default: this checkout's app/public), --keep (keep the archive in media/cache/)
// Checks the archive's size and sha256 before unpacking, that it holds exactly the files the manifest lists (no absolute
// paths, no ..), and every unpacked file's sha256 after. Files are given the current time (tar -m), so the asset step
// rebuilds whatever it made from an older download. Nothing outside app/public is written but media/cache/.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { constants, copyFileSync, createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync } from "node:fs";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const argv = process.argv.slice(2);
const opt = (k) => { const i = argv.indexOf(`--${k}`); return i >= 0 ? argv[i + 1] : undefined; };
const manifest = JSON.parse(readFileSync(join(repo, "media/manifest.json"), "utf8"));
const pub = resolve(opt("public") ?? join(repo, "app/public"));
const cache = join(repo, "media/cache");
const mb = (b) => (b / 1e6).toFixed(1);
const where = (p) => { const r = relative(process.cwd(), p); return r.startsWith("..") ? p : r || "."; };
const fail = (msg) => { console.error(`media: ${msg}`); process.exit(1); };

const hashFile = (f) => new Promise((ok, no) => {
  const h = createHash("sha256");
  createReadStream(f).on("data", (d) => h.update(d)).on("error", no).on("end", () => ok(h.digest("hex")));
});
async function current() {
  for (const e of manifest.files) {
    const f = join(pub, e.path);
    if (!existsSync(f) || statSync(f).size !== e.bytes || (await hashFile(f)) !== e.sha256) return false;
  }
  return true;
}

if (await current()) {
  console.log(`media: ${manifest.name} is already in ${where(pub)} (${manifest.files.length} files checked)`);
  process.exit(0);
}

// The archive, into media/cache/ (a partial download never takes the final name).
const from = opt("from") ?? manifest.archive.url;
if (!from) {
  fail(`${manifest.name} has no published address yet (media/manifest.json "archive.url" is empty). If you have the archive ` +
    `(${manifest.archive.file}, ${mb(manifest.archive.bytes)} MB), run: npm run media -- --from <path to it>`);
}
mkdirSync(cache, { recursive: true });
const archive = join(cache, manifest.archive.file);
const good = async () => existsSync(archive) && statSync(archive).size === manifest.archive.bytes && (await hashFile(archive)) === manifest.archive.sha256;
if (!(await good())) {
  const part = `${archive}.part`;
  if (/^https:\/\//.test(from)) {
    console.log(`media: downloading ${manifest.archive.file} (${mb(manifest.archive.bytes)} MB) from ${new URL(from).host}`);
    const res = await fetch(from, { redirect: "follow" });
    if (!res.ok || !res.body) fail(`download failed: HTTP ${res.status} from ${from}`);
    let got = 0, said = 0;
    const counted = Readable.fromWeb(res.body).on("data", (d) => {
      got += d.length;
      if (got - said >= manifest.archive.bytes / 10) { said = got; console.log(`media: ${mb(got)} of ${mb(manifest.archive.bytes)} MB`); }
    });
    await pipeline(counted, createWriteStream(part));
  } else if (/^[a-z]+:\/\//i.test(from)) {
    fail(`only https addresses or local files: ${from}`);
  } else {
    const src = resolve(from);
    if (!existsSync(src)) fail(`no such file: ${src}`);
    copyFileSync(src, part, constants.COPYFILE_FICLONE);   // a clone where the disk can, else a copy
  }
  renameSync(part, archive);
  if (!(await good())) {
    const size = statSync(archive).size;
    rmSync(archive);
    fail(`${from} is not ${manifest.archive.file}: ${size} bytes against ${manifest.archive.bytes}, or a different sha256`);
  }
}
console.log(`media: ${manifest.archive.file} checked (sha256 ${manifest.archive.sha256.slice(0, 12)})`);

// Exactly the manifest's files, all inside app/public.
const members = execFileSync("tar", ["-tzf", archive], { encoding: "utf8", maxBuffer: 64 << 20 }).split("\n").filter((p) => p && !p.endsWith("/"));
const bad = members.filter((p) => isAbsolute(p) || p.split(/[\\/]/).includes(".."));
if (bad.length) fail(`the archive holds paths outside app/public: ${bad.slice(0, 3).join(", ")}`);
const listed = new Set(manifest.files.map((e) => e.path));
const extra = members.filter((p) => !listed.has(p)), absent = [...listed].filter((p) => !members.includes(p));
if (extra.length || absent.length) fail(`the archive's files are not the manifest's (${extra.length} extra, ${absent.length} missing)`);

mkdirSync(pub, { recursive: true });
execFileSync("tar", ["-xzmf", archive, "-C", pub], { stdio: "inherit" });
const wrong = [];
for (const e of manifest.files) {
  const f = join(pub, e.path);
  if (!existsSync(f) || statSync(f).size !== e.bytes || (await hashFile(f)) !== e.sha256) wrong.push(e.path);
}
if (wrong.length) fail(`${wrong.length} unpacked files don't match the manifest, e.g. ${wrong[0]}`);
if (!argv.includes("--keep")) rmSync(archive);
console.log(`media: ${manifest.files.length} files, ${mb(manifest.bytes)} MB, unpacked into ${where(pub)} and checked`);
for (const [g, b] of Object.entries(manifest.groups)) console.log(`  ${g}: ${mb(b)} MB`);
