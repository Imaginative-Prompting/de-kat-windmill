// The turning cap's outside is never lit by a room's probe grid (library.ts capSkin, library-shader.ts).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { capSkin } from "./library.ts";

const source = (name: string) => readFileSync(new URL(name, import.meta.url), "utf8");

test("the cap's thatch, paint and tar are its skin; its lining, oak and the parts inside it are not", () => {
  for (const material of ["ext-reed-thatch", "ext-mill-paint", "ext-shed-cladding"]) assert.equal(capSkin("cap", material), true, material);
  for (const material of ["cap-interior-thatch", "cap-structural-timber", "wrought-iron"]) assert.equal(capSkin("cap", material), false, material);
  // the same paint on a barrel on the drive floor, or on a part the cap carries, is still lit by its room
  for (const part of ["drive-barrels", "windshaft", "cap-frame", "brake-wheel"]) assert.equal(capSkin(part, "ext-mill-paint"), false, part);
});

test("a skin material skips every grid that owns its bounds, so only the main grid lights it", () => {
  assert.match(source("library-shader.ts"), /#ifdef LIB_CAP_SKIN\n\s*if \( uLibProbeOwns\[ i \] > 0\.5 \) continue;\n\s*#endif/);
  const library = source("library.ts");
  assert.match(library, /if \(skin\) slot\.material\.defines = \{ \.\.\.slot\.material\.defines, LIB_CAP_SKIN: "" \};/);
  assert.match(library, /\$\{skin \? "\/cap-skin" : ""\}/, "a skin never shares a material with the same paint indoors");
});
