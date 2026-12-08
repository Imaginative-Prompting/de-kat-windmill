// Replace the smeared cylindrical projection only when its metric paint and
// packed board profiles have been generated. The library pick stays stable.
import { existsSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

export function registerBoarding(publicDir, library) {
  const index = join(publicDir, "textures/boarding/index.json");
  if (!existsSync(index)) return [];
  const { maps } = JSON.parse(readFileSync(index, "utf8"));
  const variant = library.materials["exterior-projected"].variants["stage-skirt"];
  const files = [...new Set(Object.values(maps).flatMap((tier) => Object.values(tier)))];
  for (const file of files) {
    const path = join(publicDir, file);
    library.sizes[file] = statSync(path).size;
    if (library.widths) library.widths[file] = readFileSync(path).readUInt32LE(20);
  }
  // Keep the authored projection available for the roof-only comparison.
  variant.originalBoarding ??= { maps: variant.maps, detail: variant.detail };
  variant.maps = maps;
  delete variant.detail;
  variant.boarding = true;
  return files;
}

export function restoreBoarding(library) {
  const variant = library.materials["exterior-projected"].variants["stage-skirt"];
  if (!variant.originalBoarding) return;
  variant.maps = variant.originalBoarding.maps;
  if (variant.originalBoarding.detail) variant.detail = variant.originalBoarding.detail;
  delete variant.boarding;
  delete variant.originalBoarding;
}
