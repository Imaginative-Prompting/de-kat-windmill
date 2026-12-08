# Pass A Footage Audit — Methodology Notes (for `capture-tool`)

Auditor: `the material library` (Pass A across all 4 floors: `ground-floor.json`, `drive-floor.json`, `stage.json`, `exterior.json`; 21 capture files in `data/capture-2026-11-30/`).

## How we watched the footage
1. **End-to-end 2 fps contact sheets first (zero skipping):**
   - Decoded every `.mov` clip at **2 fps** (`ffmpeg -vf fps=2,scale=640:-1`), tiled 12 frames (3×4) per contact sheet with burned-in clip & timestamp labels, and inspected **every single sheet from t=0 to end** (`IMG_2053`: 219 frames / 19 sheets; `IMG_2036`: 20 frames; `IMG_2054`: 13 frames; `IMG_2037`: 37 frames; `IMG_2052`: 184 frames / 16 sheets; `IMG_2040–2046, 2051, 2038, 2039, 2066`: 156 frames).
   - Inspected all 5 high-res `.jpeg` stills upright (`EXIF` transposed; `IMG_2056` and `IMG_2062` carry 90° EXIF rotation tags).
2. **Native-resolution 4K coordinate grids for every measurement frame:**
   - Selected 39 sharp keyframes covering every wall, door, cabinet, bench, stair, fence, machine, and floor prop from clear angles (17 on `IMG_2053`, 12 on `IMG_2037`/`IMG_2052`, 10 on stage & exterior).
   - Drew a native-pixel coordinate grid (`200 px` spacing at `3840×2160` or `4032×3024`, downscaled to `1920px` wide only for viewing while preserving native pixel labels) and read floor-contact / wall-base `[x, y]` coordinates directly off the grid.
3. **Model cross-check only AFTER watching:**
   - Inspected `app/public/models/mill-grey.glb` node names after building the footage-first list to populate `model.node` and spot `extra` nodes present in the model but absent from all footage (`part:shed` untoured room, `ground-rope-coil-1/2`, `runner-rear-fence-2`).

## What was hard (and what `capture-tool` should automate)
1. **Variable Frame Rate (VFR) timestamps vs. zero-based frame ordinals:**
   - iPhone `.mov` clips are VFR (~17.1 fps on `IMG_2053`, ~22.2 fps on `IMG_2052`, ~30 fps on `IMG_2037`). Extracting contact sheets with `ffmpeg -vf fps=2` produces nominal `0.25, 0.75, ...` labels that can land 1–3 frames off from the tracker's decoded frame index if matched by time alone.
   - **Tool rule:** `capture-tool` should decode or index every clip ONCE up front into a canonical `frames.json` (`frame` zero-based ordinal ↔ exact `pts` / `time_s` + sharpness score), and generate contact sheets & measurement grids directly from canonical frame ordinals (burning `f000690 (40.250s)` into every tile). Every `plan_points` entry should always record BOTH `frame` and `time_s`.
2. **Compass orientation traps from lighting cues:**
   - On `IMG_2037`, warm orange incandescent light shines up through the SOUTH runner spindle floor hole, which initially fooled Pass A into labelling the yellow+grey wrapped spindle as NORTH (Red Room) instead of SOUTH. Checking asymmetric fixed landmarks (`drive-hose-reel-1`, `drive-extinguisher-2`, `stair-0-1-up` on SE; `KROMMENIE` & `stair-0-1-down` on NE) immediately resolves the compass side.
   - **Tool rule:** Require every directional/compass claim in an inventory to cite an asymmetric landmark visible in the same frame, never light color or glow.
3. **Contact-sheet resolution vs. small wall details:**
   - At 640px per contact-sheet tile, small signs, garlands (e.g., looped Christmas pine garlands over plain rectangular windows vs. leaded glass), and stacked items (e.g., chalk box on stump pedestal, Delft tile tableau, 9 labelled drive-floor pigment barrels + hanging clogs/dustpan/broom) only become unambiguous on full-4K crops.
   - **Tool rule:** Two-stage viewing works great: 2 fps contact sheets to catch 100% of regions and never miss a pan, followed by full-resolution native-grid crops (auto-picked from the sharpest frame per ~2–3 s window or camera cluster) for reading text, counting small items, and picking `plan_points`.
4. **EXIF orientation on JPEG stills:**
   - Portrait JPEGs (`IMG_2056`, `IMG_2062`) must be EXIF-transposed before grid overlay and pixel picking so `image_size` matches display coordinates.
