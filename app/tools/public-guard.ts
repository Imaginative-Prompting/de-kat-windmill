// The asset step writes only into this checkout's own public/ (release 10; the review, 2 Dec). On 2 Dec a second
// worktree whose public/textures* were symlinks into the main checkout's ran the asset step: its library.json and
// ship.json went through the links into main, and a build of main would have shipped without the baked light.
// linkProblems lists every way a write could leave a checkout: the root itself a link, a written folder that is a link
// or resolves outside the root, a written file that is a link, and ANY link anywhere inside a written folder (2 Dec, the
// review: a worktree's assets/materials held 1,257 file-level links into main inside real folders, and a writer
// opening one of them follows it into main). The asset step (writeTargetProblems, under app/public)
// and the materials writers (MATERIAL_TARGETS, under the checkout: the review, 2 Dec) refuse to run while any is listed.
//
// From any writer (Python too):  node app/tools/public-guard.ts --materials [--root <checkout>]
//                                node app/tools/public-guard.ts --root <dir> --dirs a,b [--files c,d]
// prints each problem and exits 1, or exits 0 silently. --root defaults to the checkout this file is in.
import { existsSync, lstatSync, readdirSync, realpathSync } from "node:fs";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** The folders (under public/) the asset step writes into, and the fixed files it writes. */
export const WRITE_DIRS = ["models", "models/bake", "textures", "env", "basis"];
export const WRITE_FILES = ["models/index.json", "textures/library.json", "textures/ship.json", "env/lighting.json"];

/** The materials writers' targets, under the checkout root (the material library's pipeline writes the maps and the cards). */
export const MATERIAL_TARGETS = { dirs: ["assets/materials", "app/public/textures", "app/public/textures-phone", "app/public/textures-preview"], files: ["assets/materials/catalog.json"] };

/** The asset step's targets, under app/public. */
export function writeTargetProblems(app: string, dirs: readonly string[] = WRITE_DIRS, files: readonly string[] = WRITE_FILES): string[] {
  return linkProblems(join(app, "public"), dirs, files, "public/");
}

/** Every way a write into these folders and files under `root` would land outside it. */
export function linkProblems(root: string, dirs: readonly string[], files: readonly string[] = [], label = `${root}/`): string[] {
  if (!existsSync(root)) return [];
  const out: string[] = [];
  if (lstatSync(root).isSymbolicLink()) out.push(`${label} is a link (to ${realpathSync(root)})`);
  const realRoot = realpathSync(root);
  const outside = (p: string) => { const rel = relative(realRoot, realpathSync(p)); return rel.startsWith("..") || isAbsolute(rel); };
  for (const d of dirs) {
    const p = join(root, d);
    if (!existsSync(p) && !isLink(p)) continue; // made fresh, inside the root
    if (isLink(p)) out.push(`${label}${d} is a link (to ${existsSync(p) ? realpathSync(p) : "nowhere"})`);
    else if (outside(p)) out.push(`${label}${d} resolves outside ${label} (${realpathSync(p)})`);
    else {
      // Every entry under it, never following a link: a link at any depth is a way out.
      const links: string[] = [];
      const walk = (dir: string, rel: string) => {
        for (const e of readdirSync(dir, { withFileTypes: true })) {
          if (e.isSymbolicLink()) links.push(`${rel}/${e.name}`);
          else if (e.isDirectory()) walk(join(dir, e.name), `${rel}/${e.name}`);
        }
      };
      walk(p, `${label}${d}`);
      if (links.length) out.push(`${label}${d} holds ${links.length} link${links.length > 1 ? "s" : ""} (${links.slice(0, 3).join(", ")}${links.length > 3 ? ", …" : ""})`);
    }
  }
  for (const f of files) {
    const p = join(root, f);
    if (isLink(p)) out.push(`${label}${f} is a link (to ${existsSync(p) ? realpathSync(p) : "nowhere"})`);
  }
  return out;
}

function isLink(p: string): boolean {
  try { return lstatSync(p).isSymbolicLink(); } catch { return false; }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2), opt = (k: string) => (args.includes(`--${k}`) ? args[args.indexOf(`--${k}`) + 1] : null);
  const root = resolve(opt("root") ?? join(dirname(fileURLToPath(import.meta.url)), "../.."));
  const list = (k: string) => (opt(k) ?? "").split(",").filter(Boolean);
  const t = args.includes("--materials") ? MATERIAL_TARGETS : { dirs: list("dirs"), files: list("files") };
  if (!t.dirs.length && !t.files.length) { console.error("usage: node app/tools/public-guard.ts --materials | --dirs a,b [--files c,d] [--root <checkout>]"); process.exit(2); }
  const problems = linkProblems(root, t.dirs, t.files, "");
  for (const p of problems) console.error(`refusing to write: ${p}`);
  process.exit(problems.length ? 1 : 0);
}
