// The reed's photo atlas stacks four crops with no gutter. A direct sample bleeds a neighbouring crop in at the coarse
// mips (8 Dec: pale seams in a grid over the tower from across the water), so every read goes through reedCrop.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { reedFragment, reedPars } from "./reed-surface.ts";

test("the reed reads its atlas only through reedCrop, each of the four crops once", () => {
  assert.doesNotMatch(reedFragment, /texture\w*\(\s*tReedPhoto/);
  const strips = [...reedFragment.matchAll(/reedCrop\(tReedPhoto,([0-9.]+),/g)].map((m) => Number(m[1]));
  assert.deepEqual(strips.sort(), [0, 1, 2, 3]);
});

test("reedCrop keeps the filter inside its crop, and the shader declares it where the reed is drawn", () => {
  assert.match(reedPars, /float edge = clamp\(max\(length\(tx\),length\(ty\)\), 0\.002, 0\.5\);/);
  assert.match(reedPars, /\(strip\+clamp\(tile\.y,edge,1\.0-edge\)\)\*0\.25/);
  const shader = readFileSync(new URL("./library-shader.ts", import.meta.url), "utf8");
  assert.match(shader, /#ifdef LIB_REED\s*\n\s*uniform sampler2D tReedSurface;[^\n]*\n\s*\$\{reedPars\}\s*\n\s*#endif/);
});
