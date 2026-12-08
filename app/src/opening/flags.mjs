// The library shader's "this map is in" flags, as the opening treats them. The capture records what the full app had; the
// opening has only what its packet carries. A flag restored without its map samples black: the water vanished that way
// (uHasCity), and every surface with relief lost its light (uReliefReady: the relief's cavity channel multiplies it).
// tools/opening-flags.test.mjs fails when the shader gains a flag that is in neither list.

/** Never restored from the capture: the packet carries no map for these. Each stays off until the full app is in. */
export const NOT_CARRIED = new Set(["uHasCity", "uReliefReady", "uHasBasePrev", "uHasOrmPrev"]);

/** Set by the opening itself, from the maps it binds (and the mirror it renders). */
export const SET_BY_OPENING = new Set(["uHasBase", "uHasOrm", "uHasNormal", "uHasDetailMap", "uHasDust", "uHasMirror", "uReedPhotoReady"]);
