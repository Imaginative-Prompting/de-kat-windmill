# Decisions and the evidence behind them

The model's code and data cite the sections below. They condense working records that stay out of this repository
(planning notes, evidence sheets under `review/`, per-day logs). Every number here was measured on the footage or on
the model at the time; the scripts that measured them are in `tools/` and `blender/`.

## The source footage

Everything was filmed during one visit to De Kat, Zaanse Schans, on 30 Nov 2026: 16 iPhone clips (4K H.264, 30 fps
unless noted) and 5 photos. The files are not in this repository. The tools expect them in
`data/capture-2026-11-30/` under their camera names (`IMG_2036.mov` …), and the measurement records refer to them by
those names (`spec/`, `blender/dimensions.json`, the material cards).

| File | What it shows | Used for |
|---|---|---|
| IMG_2036.mov (10 s) | Ground floor: the open pair of edge runners running on their bed, frame, sweeps, rim, info board | The runners' motion; the first photoreal area |
| IMG_2037.mov (19 s) | Drive floor, running: cam wheel on the camshaft, a stone wheel, the lantern on the upright shaft, wrapped bearings | The drive train's look and motion |
| IMG_2038.mov, IMG_2039.mov (portrait) | The stage as the sails sweep past; the sails from below | Sail clearance, lattice and cloth |
| IMG_2040.mov – IMG_2042.mov | The stage looking up: cap, tail beam, struts, winding wheel, brake lever and rope, the winding rope to the stage hooks | Tail and winding gear |
| IMG_2043.mov, IMG_2044.mov | From the stage across the Zaan to the neighboring mills | The backdrop |
| IMG_2045.mov, IMG_2046.mov | The winding wheel close up; the thatch skirt with its netting | Winding wheel and thatch |
| IMG_2051.mov (11 s) | From the stage: body, cap and sails close | Sail and cap details |
| IMG_2052.mov (92 s, variable frame rate) | Walk-through 1: the stage all round, in at the stage door, down to the drive floor | The drive floor and stage, tracked frame by frame |
| IMG_2053.mov (110 s, variable frame rate) | Walk-through 2: the ground floor, both runner pairs (the Red Room's behind glass), the chopping tub | The ground floor, tracked frame by frame |
| IMG_2054.mov | The pigment display: lapis lazuli, ultramarine, malachite | The materials the mill grinds |
| IMG_2056.jpeg | A spare wooden cog wheel on a wall | How cogs sit in a wheel |
| IMG_2058.jpeg, IMG_2065.jpeg | The mill from the land side and from across the water | Exterior proportions, the drying shed |
| IMG_2062.jpeg, IMG_2066.mov, IMG_2068.jpeg | Distant views; IMG_2066 zooms in on the turning sails | The sails' speed: **5–6.5 rpm, counter-clockwise** |

**What the footage cannot show,** so other sources fill it (`docs/research.md`): the cap's inside (windshaft, brake
wheel, wallower, curb), the octagon's upper floors, the slider that engages the stones, the Red Room's inside (seen only
through glass), the sheds' insides, the sails standing still, and anything of known size in shot (scale comes from the
published dimensions: span 21.76 m, stage 7.10 m, the south bed 2.46 m, the spindle 7.5 m).

**Its quality for measuring:** the 0.5× ultra-wide lens (about 835 px focal at 1920 px wide, a ~98° horizontal field, its
distortion already corrected in camera), handheld at walking pace in dim light, so many frames are motion-blurred
(median variance of the Laplacian at 1080p: 30 in IMG_2053, 47 in IMG_2052); the mechanism was running and visitors
walk through, which breaks the static-scene assumption of photogrammetry. Good for proportions, materials, color and
speeds; measurements only where a known size is in frame.

## Per-clip focal lengths

A clip's focal length is never assumed: it is measured, by a structure-from-motion solve of that clip (pycolmap,
`RADIAL`, 1920×1080, one shared camera, k1 ≈ k2 ≈ 0, with an independent run from a different seed as a control) or by
free single-frame landmark solves bounded only to 10–25 mm; stills use their EXIF. A camera is judged by its held-out
controls on settled structure (`app/tools/placement/check.ts`), not by its reprojection error. Values are the horizontal
focal on a 36 mm frame.

| Clip | SfM (`seed 835`) | Control run (`seed 1200`) | Free single-frame | Used | Check |
|---|---|---|---|---|---|
| IMG_2036 | no model (stationary) | no model | 16.583 (f57 + f03) | **16.583** (free) | anchored on the south bed, the 1.8 m runner, the north stair and post c6; rms 41.7 / 31.2 px |
| IMG_2037 | 15.675 (31/40 frames, 0.83 px) | failed (2/30) | 17.581 (`df-2037-camshaft`) | **17.581** (free) | passes `check.ts` at 7.2 cm (4.1 cm at 15.675) |
| IMG_2040 | 15.777 (35/35, 0.47 px) | 17.17 (k1 = +0.030) | 13.446 (`tail`) | **15.777** (SfM) | rotation-only pan; held-out solves pass at 10.8 and 13.7 cm |
| IMG_2041 | 15.582 (21/21, 0.45 px) | 16.99 (k1 = +0.055) | 14.737 (`st-2041-brake`) | **14.737** (free) | passes at 10.4 cm with the exact cap curb (r = 2.81 m) |
| IMG_2042 | 15.795 (10/10, 0.46 px) | 29.55 (k1 = +0.657) | 18.59 (`2042-f93`) | **18.59** (free) | a 3.3 s pan; static landmarks only (rms 67.6 px) |
| IMG_2045 | 15.610 (21/27, 0.68 px) | 19.27 (k1 = +0.167) | 15.255 | **15.610** (SfM) | held-out solve passes the model's corners at 9.1 cm |
| IMG_2046 | 15.774 (24/24, 0.42 px) | 19.79 (k1 = +0.132) | 23.73 | **15.774** (SfM) | held-out solve passes at 5.9 cm |
| IMG_2051 | 15.675 (40/40, 0.52 px) | 15.731 (30/30, 0.50 px) | 16.86 | **15.700** (SfM) | the two runs agree within 0.36%; passes at 6.9 cm |
| IMG_2052 | 15.649 / 15.666 (two models) | — | pinned at the bounds | **15.656** (SfM) | held-out solves pass at 1.7–12.9 cm |
| IMG_2053 | 15.656 (5 models, 823–838 px at 1920) | — | 10.90–24.91 | **15.656** (SfM) | — |
| IMG_2068 (still) | EXIF 120 mm × 1.0033 (4:3 to 36 mm) | — | — | **125.220** (EXIF) | passes at 13.3 cm (rms 28.7 px) |

## Measuring rules

- **Placement controls** sit on sharp features (corners, post feet, rail joints), **spread across the frame**, never
  mid-plane: a point on a flat surface can't show the error along it. Controls are held out: a camera is never solved on
  its own control points. When settled structure fails far beyond a camera's control median, the camera is wrong, and
  it is re-solved before anything is moved. `check.ts` makes the spread mechanical (release 10).
- **Free focal, zero focal prior:** a single-frame solve gets a wide focal bound (10–25 mm) and no prior; a solve pinned
  at a bound takes its clip's measured focal from the table above.

## The interior layout

Settled on 30 Nov from the footage and the Commons interior photos (the check sheets were working files, not in this
repository):

- **The kapperij** (the chopping tub, its frame and the stamping pots) **and the camshaft are WEST,** at 246.4°, on the
  Zaan side beside the west wall (o_w = −5.98 m). The first model had them east (66.4°). The evidence: the kapperij
  windows show grass, the quay and the Zaan; the shop window shows the east wall's shutters; IMG_2053's pan runs from the
  kapperij straight to the open runners; in IMG_2052 the cam wheel is on the right on entering the drive floor; the
  Commons interiors agree; and re-solved cameras fit the kapperij walls at 111 px against 522 and the sills at 82 against
  472, with the gears unchanged at 74 px.
- **The east side** has the shop, the barrels, display cases, the EXIT stair and shuttered windows.
- **The stone wheels differ in height:** stone-wheel-s is the UPPER one (+0.08 m, 5.92 m), stone-wheel-n the lower
  (−0.08 m, 5.76 m). The yellow-and-grey wrap is on the SOUTH spindle.
- **The geometry:** 66.4° → 246.4° is a 180° rotation about the mill's axis, not a mirror, so the gears' meshing and the
  camshaft's turning sense are unchanged.

This check left the two runner pairs' north/south placement as it was. That part was wrong: see the next section.

## The ground-floor swap

Settled on 1 Dec: **the OPEN chalk pair is SOUTH,** under spindle-s (156.4°), and **the RED ROOM is NORTH,** under
spindle-n (336.4°). Two independent lines of evidence:

1. **A free resection:** in IMG_2053 at t = 54.5 s (beside the up ladder), a 2D resection on three bearings (the open
   pair's spindle, the Red Room's window under the Verfwaren board, the down stair seen through the up ladder). The
   swapped layout fits within 1–3°; the old one's best misses by 28–29°. Over 48 variants, the old layout's best is
   21.8° rms and the swapped layout's worst 4.4°.
2. **The walk itself:** there are two staircases. The DOWN stair stands beside the wall with the diamond-window door,
   whose windows look into the room with the ochre stone (IMG_2053 t6 → t8 → t10–14): the Red Room. The down stair is
   NORTH (its EXIT board through the solved drive-floor camera `df-2037-camshaft`, at about 1°). So the Red Room is north.

**Unchanged by the swap:** the whole drive floor (spindles, stone wheels and their heights, the wrap on spindle-s, the
lantern), the kapperij and camshaft west, the shop east, and the part names (`*-n` / `*-s` follow the spindles).

**What it changed:** the Red Room's enclosure (walls, viewing windows, the diamond-window door, the bench, the Verfwaren
board) round the north pair; the open pair's barrier, plaque and DANGER sign round the south pair; chalk on the south
pair and ochre on the north (`pairs.room` in `blender/dimensions.json`; the runners' sizes swap with it: the open pair
1.8 m, the enclosed pair 1.6 m); two ground-floor stairs, `obj:stair-0-1-down` at the north wall and `obj:stair-0-1-up`
(the ladder) to the southeast by the open pair, each with its drive-floor well. The simulation follows `pairs.room`;
every calibration lab (`app/src/sim/CALIBRATION.md`) gave identical results on both layouts.

## The footage audit

**The rule:** build only what the footage tours. Where the footage shows a wall (with the doors to the gift shop), the
model has that wall and those doors, and nothing is invented beyond the toured boundary.

**What it produces, per floor** (ground floor, drive floor, stage, exterior):

1. **An inventory.** Pass A writes `spec/inventory/a/<floor>.json`, pass B `spec/inventory/b/<floor>.json`, and the
   reconciled one is `spec/inventory/<floor>.json`. Each item has an `id` and a `kind` (wall, door, window, cabinet,
   display-case, sign, board, prop, stair, fence, machine or lamp), a one-line description, its evidence (every clip and
   time that shows it, and where in the frame), where it is relative to its neighbors, its size as far as the frames
   show, and `model`: present / missing / misplaced / extra, with the model node. Walls, doors, cabinets and anything on
   the floor carry `plan_points` exactly as the plan tool reads them:
   `{"clip": "IMG_2053", "time_s": 6.0, "frame": 103, "pixels": [[x, y], …], "image_size": [w, h]}` (`frame` is the
   zero-based presentation ordinal: the walk-throughs have a variable frame rate, so a time alone can name the wrong
   frame; `local/track/<clip>/frames.json` maps ordinal to timestamp). Each floor also lists its `boundary`: the walls
   that bound the toured space and what lies beyond each (e.g. "gift shop: doors only").
2. **A floor plan from the footage** (`tools/audit/plan.mjs`): walls, doors, cabinets and object feet ray-cast from
   solved frames onto the floor and drawn top-down, with the model's own plan over it and every difference in centimeters.
3. **The model checked against both,** item by item; the placement gate gets labels for every item it can see.

**The backbone is a camera track of every frame:** each walk-through is decoded in full, every frame's sharpness scored,
the whole clip solved sequentially (`tools/track/`) and put into the model's world through a few anchor cameras.
**The reprojection gate** then projects the model's edges (walls, doors, windows, cabinets) into every sharp solved
keyframe and scores them against that frame's own edges: an object passes when its median p90 over its keyframes is
≤ 10 cm (objects with ≥ 32 edge pixels; image edges counted only within ±15° of the projected edge's orientation).
Failures split into pose suspects (a frame where most objects fail) and geometry (an object failing across many angles).

**The passes:** A and B watch every clip end to end, independently (native video or frames at ≥ 2 fps, every frame
looked at); A is reconciled against B in the frames themselves; then a fresh pass C, given the reconciled inventory,
hunts only for what it lacks, repeated until a pass adds nothing. **A floor is done** when a pass adds nothing, the plan
against the model is within 10 cm on walls and doors, every item is present and placed (or marked "no frame shows it"),
and nothing exists outside the toured boundary except what the footage shows through a doorway.

## The photoreal approach

Photorealism on a phone comes from doing the expensive light work in advance:

1. **Baked lighting:** Cycles bakes each area's light into lightmaps on a second UV set (daylight through the openings,
   bounce off the chalk-white floor, soft shadows, occlusion in every joint); moving parts get baked light probes so
   they pick up the same light as they turn. The phone only reads textures. The light is the filmed day's: overcast,
   soft and even.
2. **Materials from the footage:** where the clips cover a surface well, their frames are projected onto the model
   from the solved cameras; elsewhere tileable materials are made from patches of the frames (rectified with
   `tools/texture/rectify.py`, the directional light and tungsten cast evened out while keeping real wear, chalk, grain and
   painted marks, made seamless, normal and roughness derived), blended with CC0 scans only for the fine grain the
   motion-blurred 4K can't give, with per-map provenance in each `material.json`.
3. **Real geometry detail:** chamfers, wear, pegs, wedges, iron straps and worn stone faces, modeled where it shows and
   baked into normal maps elsewhere.
4. **Air and dust:** light shafts, chalk dust driven by the grinding model, the sails' shadows sweeping the stage.
5. **The budget:** compressed meshes and KTX2 textures, baked light, no live shadows on phones; desktops get the 1K
   tier and the 2K lightmap.

Each area is proven against the footage from the same viewpoint, starting with the open chalk runners (IMG_2036).

## Release 13 light

Each cause fixed at its source, never a gain fitted to the block gate (whose per-frame gain field already takes out
exposure and white balance within one stop per cell). Measured on 5 Dec; color ratios are linear light unless marked.

**1. Window light.** Every daylight fill light (`blender/bake/areas.json` `window_portals[].sky_color`, the default in
`bake_area.py`) and the three kapperij glass lamps carried a hand-picked "sky blue" of B/R 1.25–1.56, while our sky
through a vertical opening (the HDR, cosine-weighted over the outward hemisphere) is B/R 0.94–1.11: the light entering
the mill was 15–60% bluer than the sky outside it. Some openings also counted daylight twice: the bake's opening test
(3×3 rays outward) read a window's own clear glass as solid, so a glazed window got both the real sky through its
transparent glass and a blue fill. **Decision:** (a) the opening test skips transparent window glass, so glazed openings
are portals carrying the world's own light; (b) the kapperij glass lamps go; (c) every fill that stays takes its color
from our sky through that opening, computed at bake time from the HDR, never hand-picked (`blender/bake/sky_light.py`).
The door fills' earlier fit was re-measured after the double count came out (`fit_door_fills.py`).

**2. Sky and paint.** The footage's four cleanly exposed, unclipped frames (2042-f93, 2065, st-2041-brake, st-2051-cap)
give sky G/R 1.106, B/R 1.277 and white paint G/R 0.986, B/R 0.945: sky over paint B/R 1.351. Under an overcast sky of
uniform color, that ratio depends only on the paint's albedo and the ground's share of the light (0.940 of the sky's own
B/R on the lit rail), so the paint's albedo is B/R 1 / (1.351 × 0.940) = 0.79 (0.77–0.83 over the four frames) and
G/R ≈ 0.91: a broken white (gebroken wit), not the cool white the model had (B/R 1.076). With that paint, the measured
paint value follows from a sky of B/R ≈ 1.27, the measured sky: one physical pair meets both numbers. **Decision:** the
white paint's chroma becomes G/R 0.910, B/R 0.790 at its kept luminance (`tools/materials/calibrate_r13_rail_white.py`),
and the HDR's sky chroma becomes the measured G/R 1.106, B/R 1.277, luminance and clouds kept
(`blender/bake/white_balance_hdri.py --physical-zaan --sky-chroma 1.106 1.277`).

**3. The water.** From the stage at 50–68° incidence (IMG_2052 f90–130), the footage's water is 0.57 of the white rail's
luminance; the model's was 0.007. The mirror itself was right; two factors without a physical basis starved it: the
reflection was Schlick Fresnel × 0.6 (fitted at grazing views), and the water's own diffuse light was ~0 (albedo 0.015
× 0.15). The HDR already had the physical Zaan, `F·sky + (1−F)·ρ_peat·E` with ρ_peat = [0.072, 0.064, 0.046] measured
on IMG_2065. **Decision:** the app's water is that same model: its diffuse color is ρ_peat lit by the scene's light, and
its reflectance is the waves' visible-facet Fresnel (`app/src/render/water-fresnel.ts`): Gaussian slopes at the waves'
measured σ (0.165 in all; Cox–Munk gives 0.155 at 4.1 m/s), back-facing facets excluded, projected-area weighted. At
83–88° that is 0.56–0.69 × flat Schlick (what the 0.6 was standing in for); at 60–70° it is 1.0–1.14. On the build, the
stage view's water over rail went from 0.007 to 0.079, its p90/p10 from 7.7 to 1.9 (the footage's 1.5), and IMG_2065's
water luma p10/p50/p90 from 6/95/175 to 24/107/178 (the footage's 18/104/163).

**4. Exposure (a finding).** three.js's Neutral tone mapper (Khronos PBR Neutral) subtracts a 0.04 offset and maps a
grey below 0.08 to 6.25·x², so scene 0.03 shows 5.3× darker; the phone's own SDR rendering lifts darks strongly (its
water over rail is 0.57 on screen where physics allows about 0.1–0.17 in scene light). With 1–3 fixed, the darks still
sit 2–5× under the footage. The alternative is to model the phone's SDR tone response as ours (one global curve,
measured from scene-known pairs). The lighting presets (`assets/env/lighting.json`) still use Neutral.
