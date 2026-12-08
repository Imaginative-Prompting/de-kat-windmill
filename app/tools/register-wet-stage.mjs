// Register the checked rain finish on both the projected gallery and its
// authored grain tile. Wet color, pores and AO share the grain-aligned chart.
import {readFileSync, statSync} from "node:fs";
import {join} from "node:path";

export function registerWetStage(publicDir, library) {
  const index = JSON.parse(readFileSync(join(publicDir, "textures/wet-stage/index.json"), "utf8"));
  const {profiles, ...finish} = index;
  const added = new Set();
  for (const [family, key, profile] of [
    ["exterior-projected", "stage-deck", profiles.projection],
    ["ext-stage-deck", "chevron-wet", profiles.timber],
  ]) {
    const variant = library.materials[family].variants[key];
    Object.assign(variant, finish);
    if (finish.plankGrain) delete variant.detail;
    for (const [tier, maps] of Object.entries(profile.maps)) {
      variant.maps[tier] = {...variant.maps[tier], ...maps};
      // AO and roughness are already in the same linear KTX2 as height.
      delete variant.maps[tier].roughness;
      delete variant.maps[tier].ao;
      for (const path of Object.values(maps)) added.add(path);
    }
  }
  for (const file of added) {
    const path = join(publicDir, file);
    library.sizes[file] = statSync(path).size;
    if (library.widths) library.widths[file] = readFileSync(path).readUInt32LE(20);
  }
  return [...added];
}
