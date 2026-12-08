// The final GLB gives the gallery kickboard and shed walls the same tarred
// boarding pick. This measured swatch belongs to the gallery alone.
import {existsSync, readFileSync, statSync} from "node:fs";
import {join} from "node:path";

export function registerPlinth(publicDir, library) {
  const index = join(publicDir, "textures/plinth/index.json");
  if (!existsSync(index)) return [];
  const finish = JSON.parse(readFileSync(index, "utf8"));
  const tar = library.materials["ext-shed-cladding"].variants["tarred-boarding"];
  tar.byPart = { ...tar.byPart, weeg: {
    color: finish.color, maps: finish.maps, roughness: finish.roughness,
    faceTileM: finish.tile_m, orm_height_mm: finish.height_mm,
  }};
  const files = [...new Set(Object.values(finish.maps).flatMap(Object.values))];
  for (const file of files) {
    const path = join(publicDir, file);
    library.sizes[file] = statSync(path).size;
    if (library.widths) library.widths[file] = readFileSync(path).readUInt32LE(20);
  }
  return files;
}
