// The night bake's files for a build (src/render/baked.ts loads them, at night only): bake/<area>-lamps/ beside a day bake,
// made by bake_area.py --lamps-only. It is not in bake/index.json, so the asset step has to ask for it by name here, and
// its small JSON stays out of the build's startup bundle (vite.config.ts), or every visit would download it by day.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

interface Manifest {
  lamps_only?: boolean;
  source_glb_sha256?: string;
  uv_atlas?: { layout_sha256?: string };
  lightmap?: { phone_1k?: { url: string }; desktop_2k?: { url: string } };
  probes?: { url: string } | null;
  extra_probes?: { url: string }[];
}

/** Is this shipped path the night bake's (fetched when the sky asks, never at startup)? */
export const isNightFile = (name: string): boolean => /^bake\/[^/]+-lamps\//.test(name);

/** The public/ paths a build ships for `area`'s night bake: all of them, or none (said why, unless there is no folder). */
export function nightBakeFiles(publicDir: string, area: string, say: (line: string) => void = console.log): string[] {
  const dir = `bake/${area}-lamps`, file = join(publicDir, dir, "manifest.json");
  if (!existsSync(file)) return [];
  const m = JSON.parse(readFileSync(file, "utf8")) as Manifest, day = JSON.parse(readFileSync(join(publicDir, `bake/${area}/manifest.json`), "utf8")) as Manifest;
  const files = [`${dir}/manifest.json`, m.lightmap?.phone_1k?.url, m.lightmap?.desktop_2k?.url, m.probes?.url, ...(m.extra_probes ?? []).map((e) => e.url)].filter((f): f is string => !!f);
  const missing = files.filter((f) => !existsSync(join(publicDir, f)));
  const why = !m.lamps_only ? "not a lamps-only bake"
    : m.source_glb_sha256 !== day.source_glb_sha256 ? "baked from another export than the day bake"
    : !m.uv_atlas?.layout_sha256 || m.uv_atlas.layout_sha256 !== day.uv_atlas?.layout_sha256 ? "its lightmap atlas is not the day bake's"
    : missing.length ? `${missing.join(", ")} missing` : null;
  if (why) { say(`assets: night bake ${dir} NOT shipped: ${why}`); return []; }
  say(`assets: night bake ${dir} shipped (${files.length} files, fetched at night only)`);
  return files;
}
