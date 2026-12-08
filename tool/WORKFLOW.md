# From a local capture to a tour

Start with the original videos and photos, including the blurry walks and the views through doorways. Keep the originals local. A film of a closed shop door supports modelling the wall and door. It gives no measurement of the shop interior.

## Start a project

For a new furnished room, use the [five-minute phone capture guide](FILM-A-ROOM.md). Keep its scoring photos outside the originals directory until evaluation.

Use a project directory containing `capture.json` and a separate source directory. The executable interface is `node tool/capture.mjs <project> <stage>`. A config filename also works. From the windmill root:

```sh
export CAPTURE_PYTHON="$PWD/local/venv/bin/python"
node tool/capture.mjs tool/projects/de-kat plan
node tool/capture.mjs tool/projects/de-kat ingest
node tool/capture.mjs tool/projects/de-kat frames --clip IMG_2053
```

`plan` checks the config and its references without writing files. On another machine use Node, Python 3.10+ with `jsonschema`, and set `CAPTURE_PYTHON` to that Python. The schema is [capture.schema.json](capture.schema.json). A photo-only example for a new room:

```json
{
  "version": 1, "id": "studio", "mediaRoot": "../originals",
  "clips": [],
  "photos": [{"id": "doorway", "file": "doorway.jpg"}],
  "floors": [{"id": "room", "label": "Studio", "media": ["doorway"]}],
  "anchors": [], "knownDimensions": []
}
```

Paths to originals are relative to `mediaRoot`, which is relative to the config. Use a unique ID for each original. Clips can span several areas. An empty list records that the measurements for that step are still needed. The [De Kat project](projects/de-kat/capture.json) includes the upload hashes of all 21 originals, the light lane's clip-wide SfM or free-landmark measurements where available, two sourced dimensions, and examples of a bearing observation and a separate held-out control. The config is a starting set of evidence. Additional controls across each view are needed for world registration.

On a clip, `focal.horizontal36mm` is the measured horizontal 36 mm fit (`fx_px = width_px × horizontal36mm / 36` on the measurement raster). Retain its method and source. A per-camera fit and its residuals belong to that camera. For a still retain the actual EXIF focal, equivalent focal, crop/orientation and zoom tags separately. A missing focal stays open until measured. For a zooming shot test intrinsics across the shot and split calibration at changes. Keep source times and zero-based presentation ordinals.

Floor IDs include exterior areas. A known dimension names both physical endpoints, its length in metres and the source. Pick a visible length for scale. Give anchors a stable ID for a physical feature and a role. Record native displayed pixel coordinates from top left and, where surveyed, a world position in metres. Use right-handed Z-up project coordinates, east/north/up when georeferenced. Reserve `control` features before fitting. A text-only bearing observation can disambiguate a layout but supplies no 2D–3D point correspondence. The glTF conversion is (x, z, −y).

## Ingest the originals

`ingest` requires ffprobe on PATH and Pillow with EXIF IFD support (Pillow 10+). It writes `.capture/ingest.json` beside the config, after checking every declared file, supplied checksum and discoverable clip/photo against the manifest. Use a dedicated originals folder. Discovery descends into ordinary subdirectories, skipping hidden directories and named archives. It recognizes common video, still and raw extensions; the installed ffprobe/Pillow decoders determine which originals can be read. Add unusual formats explicitly. The report includes native/display raster, lens metadata, source hash, shooting time and its source, and unresolved fields. Missing dates, EXIF and unmeasured focals are valid inventory findings. Geometry relying on them needs separate calibration. Running ingest again atomically updates the inventory only on success.

## Decode every frame

`frames` takes the current ingest report. Omit `--clip` for all clips, or repeat it to select walks. Use NumPy and opencv-python with the FFmpeg backend and software-decoding thread controls (De Kat used OpenCV 5.0). The decoder from `tools/track/decode.py` is adapted to arbitrary IDs, display rotation, native aspect and smaller originals. Each clip produces `.capture/frames/<id>/v1-<source-sha>/` with `frames.json`, quality-95 JPEGs in `frames/`, `thumbs.npy` for matching reference images and `checksums.json`. Retain the exact integer PTS/time base and the seconds elapsed since the first display frame. No frame is dropped for blur. The proxy long edge is at most 1920 pixels.

The command checks the input hash on every run. A cache hit verifies the index, thumbnails and ordered JPEG bytes. An interrupted decode never promotes a partial bundle. After solving, keep the selected native keyframes and the pose/index reports; proxy bundles can be regenerated from the original. The proxy bundle is the input to the sequential solve below.

## Solve a clip

`solve` starts a fresh CPU COLMAP database per run, offers every decoded frame, fits one RADIAL camera, runs sequential and vocabulary-tree loop matching, then global mapping. Use pycolmap 4.2.1 for comparison with De Kat. Supply a local vocabulary with `--vocab`. The default `--overlap 21` covers contiguous offsets 1–20. Each run returns component models, a database and `report.json` in `.capture/solve/<clip>/run-*/`. The report retains unregistered ordinals, registered ordinals per component, intrinsics, point counts, reprojection errors in proxy pixels and stage timings. Components have independent coordinate frames.

To reproduce the first De Kat baseline, use these exact matching settings, vocabulary and full-precision initial focal from the independent clip probe. Read the reference in `tools/track/reference-2053-sift.json`. Parallel feature/mapping results can vary; compare component sizes, unique registrations, errors and calibration separately.

```sh
node tool/capture.mjs tool/projects/de-kat solve --clip IMG_2053 \
  --overlap 20 --quadratic-overlap --threads 14 --focal-px 836.3228 \
  --vocab local/track/vocab_tree_faiss_flickr100K_words32K.bin \
  --vocab-sha256 921e894b7d81f5cf223df824a02b9932660cddf00a815c93fc7c0bd690fc639e
```

## Put one reconstruction component into metric world coordinates

`world` reads `world.json` beside the config, or an explicit `--input <file>`. For each component, pair reconstructed **static 3D points** with the same surveyed `capture.json` anchor IDs and their `worldXYZm`. Mark an asymmetric surveyed feature as `bearing`. Reserve separate `control` points before fitting. Mark photo and clip observations at the exact exposure. Camera positions from a prior single-frame solve cannot substitute for these point correspondences.

Each entry in the input's `components` array supplies:

- `id`, `reconstruction` (a component file relative to the input), its `sha256`, and either direct `points` (one global similarity) or a `segments` array plus `maskedJoins` (for walks crossing doorways, stairs or outdoor-to-indoor transitions where separate segments carry independent transforms).
- Each component or segment supplies `inlierToleranceM`, `controlToleranceM`, `points` of the form `{"anchor":"door-hinge","xyz":[0.8,1.2,0.4]}` and/or structural `planes` (building shell / walking floor planes with `normal`, `offsetM`, `toleranceM`, `samples`) and horizontal `rings` (`center`, `radiusM`, `toleranceM`, `samples`) split into `fit` and reserved `control` roles, plus `up` (`direction`, `source`, `toleranceDeg`) and `scaleCheck` (`dimension`, `endpoints`, `toleranceM`). For segmented components, each certified segment gives `frames` and non-overlapping `reliableFrames`; a segment whose withheld checks fail can be marked `"status": "uncertified"` with a `reason`, which records `metric_use_blocked: true` in `.capture/world.json` and causes downstream metric stages (`geometry`, `project`) to refuse frames from that segment.

RANSAC (point mode) or multi-start Levenberg–Marquardt (structural plane/ring/point mode) fits a proper rotation and positive scale on fit constraints only, then evaluates every reserved control afterwards. **Check the site's reference point (origin, axis or building centre) on two opposite views before trusting any shell plane:** a DSM or point-cloud centroid that includes moving or asymmetric parts (like windmill sails or a tailpole) can shift the shell by ~1 m. The output `.capture/world.json` gives `world_m = scale × rotation × reconstruction_xyz + translation_m`, per-point/ring/plane residuals in cm, scale and gravity discrepancies and the per-component/per-segment verdict. Any failed component or segment makes the command exit nonzero. Inspect outliers and the physical identity of the bearing before adopting the transform. The [De Kat world config](projects/de-kat/world.json) wires `tools/track/reference-2053-world.json` (worked example 1: structural shell-plane + chalk-bed + walking-floor fit without kapperij/tub anchors) and `tools/track/reference-2052-world.json` (worked example 2: 3 segments — `stage`, `stair`, and `drive-floor` certified on `f1052..2041` — with 2 masked joins `f537..679` and `f930..1051`).

### Worked example 2: segment certification by chaining (`IMG_2052` drive floor)

**Never anchor a world alignment to the model you are testing.** On De Kat's second clip (`IMG_2052`, 2,042 frames), the drive-floor segment (`visits/2`, `f979..2041`) was internally rigid and loop-closed (`1.31 px` mean reprojection, `0.41 px` epipolar on 110 stationary matches between `f1528` and `f1972`, and a `1.1 cm` RMS flat walking floor across `6.6 × 7.7 m`), yet remained uncertified when aligned to single-frame model anchors: the external poses disagreed by `139 px` epipolar and failed the held-out `f1261` check (`35 cm / 9°`). The culprit was not the track — it was anchoring to the model's estimated machinery (whose upright-shaft foot sat `80 cm` too high, lower wallower `12–17 cm` too high, and cam wheel `12 cm` too close to the shaft and `9 cm` too high).

To certify a disconnected or gauge-broken segment cleanly:

1. **Test internal rigidity first and mask bad joins.** Check frame-to-frame steps, co-visibility loop closure across time windows, and floor/wall flatness in raw SfM space. Keep close-up transitions (`f979..1051` on the stair timber) masked so only `reliableFrames: [1052, 2041]` (`990` poses) enter certification and downstream clouds.
2. **Constrain only on settled structure — never on the part under test.** Use the walking-floor plane (split into opposite `fit` and reserved `control` quadrants) and the upright shaft's vertical **axis** (`x = y = 0` from body slices `0.3–2.1 m` above the floor, never its foot height).
3. **Chain asymmetric bearing from an already-certified segment.** Match mutual-nearest-neighbour 3D clusters strictly on static architectural structure shared with the certified stair segment (`visits/1`, `f680..929`: Flat-2 stair/WNW wall, ENE/NNE wall, SSW/SSE wall — zero gears), and split those clusters 50/50 into `fit`/`bearing` and reserved `control` anchors.
4. **Reserve independent controls and scale checks.** Hold out opposite floor quadrants, half of the chained architectural clusters, the ground-floor-settled north spindle axis (`spindle-n`), and the inter-spindle baseline (`spindle-to-spindle-span = 3.6288 m`). Avoid reserving distant, low-parallax sparse points (`> 10 m`, `< 8°` parallax) whose nearest-SfM click offset can land on an adjacent surface (as `st2052-ctrl-rail-c5` at `11.1 m` / `7.2°` parallax landed on a deck-level toe-board/cable).
5. **Run `world` and verify on native 4K overlays before measuring the model.** Running `node tool/capture.mjs tool/projects/de-kat world` (`6ffa5b3`) certified `IMG_2052-segmented/drive-floor` with `8/8` fit inliers (`2.5–6.2 cm` on chained walls/stair, `1.0 cm` floor RMS, `3.7–5.2 cm` shaft-axis RMS), `7/7` held-out controls (`2.2–3.5 cm` chained walls/stair, `1.1 cm` held-out floor, `3.1–7.8 cm` held-out `spindle-n`), `0.056°` gravity error, and `+4.29 cm` (`+1.2%`) scale residual (with an unpinned floor-height cross-check landing at `3.692 m` vs `3.70 m`). Projecting the settled octagon corner posts, floor, and shaft axes onto native 4K frames (`f1263`, `f1367`, `f1972`) locked visually before reading off the model's gear, fence, and stair offsets.

## Run an independent inventory

Before watching a clip or photo, generate canonical watching aids in one command per clip (or per floor) directly from `frames.json`:

```sh
node tool/capture.mjs tool/projects/de-kat sheets --clip IMG_2053
node tool/capture.mjs tool/projects/de-kat sheets --clip IMG_2053 --every-frame --cols 5 --rows 5 --no-grids
node tool/capture.mjs tool/projects/de-kat sheets --photo IMG_2056
node tool/capture.mjs tool/projects/de-kat sheets --floor ground-floor
```

`sheets` writes `.capture/sheets/<id>/v1-*/sheets.json`, contact sheets (`sheets/sheet-*.jpg` with burned-in zero-based ordinal, exact `time_s`, integer `pts`, sharpness and Okabe–Ito blur highlight — avoiding `ffmpeg -vf fps=2` VFR drift) and native-resolution coordinate grids (`grids/grid-*.jpg`, 200 px major / 100 px minor native labels, auto-selecting the sharpest unblurred frame per `--grid-window` seconds or explicit `--grid-frames`). Still photos are EXIF-transposed upright before gridding so displayed coordinates match `image_size`.

Give A and B the same complete local media (and generated sheets/grids) for the area, separately. Each reviewer watches the complete route, revisits quick turns at full rate, examines native crops and records how each clip/photo was inspected. Ask each to trace the toured boundary and name every wall, opening, built-in, display, prop, stair, fence, machine and lamp, with its neighbours, visible size, model status and image evidence. A second look at the first reviewer's list is the reconciliation step.

1. Save `inventory/a/<floor>.json` and `inventory/b/<floor>.json` relative to the project (or set `inventoryRoot` in the config). Follow [the floor inventory schema](inventory.schema.json). General sightings (`evidence`) cite the media ID, timestamp(s) within the clip duration and displayed region; model-only `extra` items need no footage sighting. Measured pixel contacts (`plan_points`) on video require a verified zero-based presentation `frame` ordinal and either its integer `pts` or exact `time_s` matching the decoded frame index (`frames.json`). Legacy time-only contacts remain unresolved.
2. Use `plan_points` for floor contacts with pixel pairs and the displayed image size. A point on a ceiling, upper wall, sill or reflection needs its own support geometry. Record the outer wall or fence and what was seen beyond it. Keep the original file hash, crop and scale with each review.
3. Reconcile to `inventory/<floor>.json` with `pass: "reconciled"` (or `"merged"`), reviewer identity, and `inputs: {"a":"<draft SHA-256>","b":"<draft SHA-256>"}`. For a draft ID retired or renamed include a `decisions` entry with `pass`, `id`, `resolved_to` (canonical ID, or null if excluded) and the reason. Unresolved `disputed_items` or `open_disagreements` keep the gate open. Inspect disagreements in the original pixels.
4. Give the reconciled document and original media to a fresh reviewer. Save `inventory/reviews/<floor>/<round>.json` with `floor`, `auditor`, `inventory_sha256`, `clips_audited` (file and method as in a draft), and `additions`. An addition reopens reconciliation. Repeat with a fresh reviewer. An empty findings list on the current hash closes the search once coverage and evidence checks pass.
5. Run `node tool/capture.mjs <project> inventory [--floor <id>]`. Each floor gets a report under `.capture/inventory/` even if its evidence remains incomplete. It validates normalized A/B/C/merged field spellings, source coverage, general sightings vs verified `plan_points` ordinals/PTS, pixel bounds, reconciliation identities, open disputes and the closing review. Observed geometry still proceeds through the placement and reprojection checks.

## Fit walls and openings from the reliable track cloud

`geometry --floor <id>` reads `fit.json` beside `capture.json` ([De Kat wall/opening fit config](projects/de-kat/fit.json)). From one or more published reliable track point clouds (`points.ply`, `.npy` or `.json`, points seen in ≥ 2 reliable views) and `cameras.json`, it filters the floor's height band, fits vertical wall planes by multi-angle Hough + clutter-splitting planar runs + trimmed PCA (with dense and high-contrast sparse passes), classifies parallel cabinet fronts, completes sparse or recessed door-bearing walls via cloud-contact-guided and collinear `contact-inferred` wall passes, computes wall corner intersections, projects non-removed inventory `door`/`window` `plan_points` (using orthogonal floor-contact projection for doors to avoid grazing-angle slide) and optional non-floor `opening_points` onto their host walls, and automatically detects exterior daylight windows on perimeter walls from calibrated frames with foreground-cloud occlusion culling.

```sh
node tool/capture.mjs tool/projects/de-kat geometry --floor ground-floor
```

It publishes `.capture/geometry/<floor>/run-*/{plan.json,plan.png}` with per-wall residuals (RMS and p90 cm), observed vs corner-extended endpoints, optional local `(u, v)` coordinates, corner coordinates, and placed/unplaced opening spans a modeller (or procedural builder) builds directly from.

## Build a starter 3D room shell from the fitted plan

`shell --floor <id>` reads the floor's latest `.capture/geometry/<floor>/run-*/plan.json` (or `--plan <plan.json>` plus optional `shell.json` overrides) and turns the fitted wall planes, corners, cabinet fronts, and verified door/window openings into a watertight, zero-clash glTF 2.0 binary (`shell.glb`) with metric planar UVs (`TEXCOORD_0`, 1 UV unit = 1 m) and scene-tree corner/opening anchors (`anchor:shell-*`) ready to import directly into Blender or Three.js.

```sh
node tool/capture.mjs tool/projects/de-kat shell --floor ground-floor
```

It enforces the metric-certification gate on every track clip referenced by the plan, extrudes every wall strictly outward from its fitted interior face (`0.0 mm` interior plane shift), seals convex corners, subtracts 2D slab overlaps sequentially so no two wall/cabinet/slab solids can interpenetrate, cuts verified doors and windows (filtering out high-residual mis-projections by `max_opening_residual_cm` and logging every skipped opening transparently) via a zero-T-junction watertight grid extrusion, converts Blender Z-up to glTF Y-up `(x, z, −y)`, and runs an independent GLB self-verification pass (half-edge 2-manifold watertight check, positive volume, zero degenerate/flipped faces, pairwise 3D SAT overlap = 0, interior plane error ≤ 1 mm, and ray-through-aperture clearance on every cut opening). Outputs land atomically in `.capture/shell/<floor>/run-*/{shell.glb,shell.json,shell-preview.png}`.

## Check a model against the surveyed space

The entry point has four model inspection steps. Use Node 24 for De Kat and install the package dependencies in `app/`. Each invocation writes to a fresh run directory below `.capture/<stage>/<selection>/`, pins the source and inspected model bytes, and exits nonzero for failed, incomplete or diagnostic gates. `gate.json` contains status and sample count. The detailed report sits beside it.

```sh
node tool/capture.mjs tool/projects/de-kat floorplan --floor ground-floor
node tool/capture.mjs tool/projects/de-kat placement
node tool/capture.mjs tool/projects/de-kat clash
node tool/capture.mjs tool/projects/de-kat reprojection --clip IMG_2053
```

The floor-plan inspector generates the measured contact overlay and checks maximum wall/door offsets, coverage, held-out cameras and surveyed boundaries. Placement runs the engine's label, census freshness, control, footprint and yaw checks. Clash runs the full static and motion sweep against the source GLB without rendering stills and checks finite clearances. Reprojection uses the plan lane's oriented edge scorer on all selected keyframes. For De Kat, each visible architectural object with ≥32 edge pixels is gated on **p90 ≤ 10 cm** per keyframe; the **12 px at 1080p** rule is always reported and gated only beyond the lens crossover $d^* = f_{\text{px}}\cdot 0.10/12$ (**6.96 m** on IMG_2053, scaling naturally with longer lenses). An architectural object **passes** on its median p90 ≤ 10 cm, with its share of keyframes ≤ 10 cm (`frames_le_10cm`, `share_le_10cm`) and median `p50` alongside `p90` reported. `object_summary` groups failing objects into `fail_geometry_p50_ge_10cm` (`median_p50_cm >= 10 cm`, geometry faults) vs `fail_tail_p50_lt_10cm` (`median_p50_cm < 10 cm` with a `p90 > 10 cm` tail — clutter, occlusion, or noise). Every run also reports a companion `masked` block alongside the unmasked numbers (never replacing them): a CPU-only 2-stage Apple Vision person-segmentation mask (`tools/audit/person_mask.swift`, excluded from both image Canny edges and model scored edges) plus a blur floor (`blurred` flag or `sharpness < 7.5`, reporting exact `frames_dropped` and per-object deltas vs unmasked). Pass `--legacy-px-gate` to restore the original strict per-frame cm+px gate (also always recorded as `legacy_verdict` / `legacy_counts`). `--anchors` produces a preliminary diagnostic; missing selected world-space keyframes keep the full gate open.

**Calibrating pixel vs metric gates by camera distance (`tool/reprojection_floor.py`):** A flat 1080p pixel threshold scales inversely with distance ($\Delta u_{1080} = (f_{1080}/d)\,\Delta x$, crossing 10 cm at $d^* = 0.10\,f_{1080}/12$, which is **6.96 m** on De Kat's 15.7 mm / $f_{1080}=835.6$ px lens). At close range ($< 3$ m), 12 px demands 1.4–4.3 cm and measures SfM pose noise rather than model geometry: on De Kat's held-out known-right `IMG_2053` chalk rim (`2053-rim-checks.json` & `ctrl-chalk-bed-rim`, 99–100% within 10 cm), the track's own p90 pixel floor is **29–31 px** at $< 1.5$ m, **24–30 px** at 1.5–3 m, **12.2–23.5 px** at 3–6 m, and drops to **10–14 px** only beyond 6 m (`tool/projects/de-kat/.capture/reprojection/IMG_2053/floor.json`). Held-out 3D rim controls also show a track metric noise floor of **p90 = 10.7–11.1 cm** at 1.5–6 m, so borderline ~10.0–11.5 cm object medians sit at track noise rather than clear model faults. Run `python tool/reprojection_floor.py --project ... --report ... --keyframes ... --cameras ... --out ...` on any new capture to measure its held-out distance-band floor.

**Machinery, dense repeated edges, and rotating assemblies:** Do not accept or reject gears, picket fences, railings, or spoked wheels on the oriented edge score alone. On dense repeated edges (gear teeth, closely spaced pickets), a 10–12 cm shift simply snaps each model edge onto a *neighbouring* real tooth or picket, leaving the edge score deceptively green — on De Kat's `IMG_2052` drive floor, R9's `part:lower-wallower` scored `2.0 / 6.7 cm` (`p50 / p90`) while sitting `12 cm` too high, and R9's `part:cam-wheel` scored `2.9 / 7.8 cm` while sitting `12 cm` too far east and `9 cm` too high. Conversely, moving a wheel to its true position can *worsen* its edge score when newly unoccluded interior face creases or static-phase spokes (`sailDeg = 0`) project onto low-contrast whitewashed wood or shadowed undersides where Canny finds no edges (R10's `part:cam-wheel` locked within `1–2 cm` on thin outlines while its p90 edge score rose `7.8 -> 8.8 cm` on `75/92` frames). Pair machinery reprojection with **direct 3D measured parameters** from the certified track cloud (radii, Z elevations, shaft axes, axial spans) and **thin-outline overlays** on multiple calibrated keyframes. When reading a part's height or span from a 3D bounding box on the cloud, **exclude background or adjacent structure behind it** and verify the clipped points back on calibrated frames with height-coloured overlays: De Kat's `obj:drive-corner-stair-fence` box initially read `0.97 m` because the diagonal wall X-brace behind the hose reel fell inside the box, whereas height-coloured cloud overlays on `f1589`/`f1860` showed the real pickets top out at `0.70–0.72 m`.

The reusable runner reads `geometry.json` beside the config. The [De Kat adapter](projects/de-kat/inspect.mjs) imports the windmill's own model and rig checks. For another scene, specify its `model`, `sourceModel` and a project-owned trusted Node `adapter` exporting `inspect({stage,selection,mode,model,source,modelSHA,sourceSHA,projectDir,config,output})`. It writes measurements to `output` and returns `{model_sha256,samples,verdict,...metrics}`. A passing verdict needs measurements of the configured scene. Scene-specific rules such as which parts move and which contacts are intentional belong in that inspector. The general runner checks model/source identity through the run and publishes outputs atomically.

## Sample material from the original pixels

Run `materials --input <recipe.json>` after ingest and frame indexing. Choose a surface and check its outline and occluders on a native displayed frame. The [floor sample](projects/de-kat/floor-material.json) selects a pixel quad with an estimated physical span. The [runner mark](projects/de-kat/runner-mark.json) selects a world-space rectangle in a pinned distorted-camera solution. A project can use either method for a single patch or a repeated tile. Record dimensions and their source, white balance, the amount of illumination to remove, and estimated roughness and normal relief.

Each run writes the observed RGB patch, albedo, OpenGL normal, packed occlusion/roughness/metallic map and provenance to `.capture/materials/run-*/`. Decode video by ordinal on the CPU with the source colour transform. Photos use display orientation and their ICC profile where present. Supply optional `held_out` entries (an independent exposure from another photo or frame, using `quad_px` or a registered camera for the same `world_quad_m`) to evaluate albedo consistency and luminance correlation across views (`heldout-*-compare.png`); a recipe without `held_out` reports `candidate`, and any held-out mismatch fails with `review`. Inspect the observed patch, the albedo repeated 2×2, and held-out views before adoption.

## Project multi-view wall textures from reliable keyframes

`project --floor <id>` reads `project.json` beside `capture.json` ([De Kat wall projection config](projects/de-kat/project.json)) — or auto-loads fitted walls from the floor's latest `geometry` `plan.json` when `walls` is omitted. For each wall plane, it selects spatially diverse close-range reliable keyframes, culls foreground occluders using both the track's 3D point cloud (`points.ply`) and exact multi-wall ray-quad occlusion, masks detected people (CPU HOG), rejects transient foreground outliers via per-texel linear median, fuses with sharpness/angle/distance best-view weighting and smooth seam feathering, de-lights in linear light (evaluating a freshly baked 3D Three.js L2 SH light-probe grid `probes.json` — auto-discovered from `.capture/bake/<area>/run-*/probes.json` or supplied via `--probes` / `--bake-area` / `bake_probes`, saving `irradiance.png` alongside `albedo.png` — or a 2D `bake_irradiance` map, falling back to normalized convolution when no bake exists yet), and checks the result against a reserved independent held-out keyframe.

```sh
node tool/capture.mjs tool/projects/de-kat project --floor ground-floor [--probes <probes.json>] [--bake-area <area>]
```

Each wall writes `.capture/project/<floor>/run-*/<wall>/{observed.png,albedo.png,coverage.png,views.png,heldout-compare.png}` (plus `irradiance.png` when baked irradiance is wired) and `projection.json` (with per-wall coverage %, multi-view %, `irradiance_source` + SHA-256, held-out `mean_abs_rgb_01`, `luminance_corr`, and `verdict`). Any wall whose held-out check fails marks the run `review` and exits nonzero.

## Calibrate the light in a filmed area

Run `light --input tool/projects/de-kat/drive-light.json` from the project root after ingest and frame indexing. Supply a linear RGB basis from the bake, a native reference at its verified exposure, the IDs of observed sources and the power limits for the fit. The command checks a video reference against the whole clip, holds exposure and the remaining lights fixed, and writes before/after images, the changed light settings and a 6×6 regional comparison under `.capture/light/<area>/run-*/`. A photo reference uses its original file hash. An optional bake directory and source GLB run the bake's lightmap, UV and probe checks and verify `manifest.source_sha256` against the source GLB (`matched`, `missing` or `mismatch`).

For an independent acceptance test, supply `held_out` camera entries on an independent exposure — either a second camera's linear RGB `basis` (evaluated with the fitted powers at fixed exposure, zero refitting) or a `rendered` proof image from the baked model — to measure 6×6 cell agreement, luminance percentiles and named regions (`heldout-*-compare.png`). A fit to one camera without held-out proof produces a `calibration candidate`. The De Kat example uses a historical basis and an existing bake with no recorded source hash. Its fit and the existing asset check describe separate artifacts.

## Bake room lightmaps and irradiance probes in one command

`bake --area <id>` reads `bake.json` beside `capture.json` ([De Kat room bake config](projects/de-kat/bake.json)) and orchestrates the generalized Cycles baker, real-light solver, UASTC KTX2 encoder, and verifier in `tool/bake/` (adapted from `the bake`'s WP-22 pipeline):

```sh
node tool/capture.mjs tool/projects/de-kat bake --area drive-floor --dry-run
node tool/capture.mjs tool/projects/de-kat bake --area drive-floor --steps plan,fit,bake,probes,verify
```

The command pins the source GLB SHA-256, runs the Stage 7 physical light fit and held-out check **on CPU before starting any full GPU bake** (stopping early with `review` if held-out lighting fails), splits heavy GPU work into short `<= 15 min` steps (`basis`, `bake` with `--skip-probes --skip-ktx2`, and `probes` with `--only-probes`), each wrapped in the project's queue if `bake.json` names one (`gpuQueue`), encodes 1K/2K UASTC+Zstd KTX2 lightmaps and runs `tool/bake/verify_bake.py` (`basisu -validate`, GLB node/extras/`TEXCOORD_1`/`TEXCOORD_2`, L2 SH probe validity, and phone KB budget) off-GPU on CPU, and publishes `.capture/bake/<area>/run-*/bake.json` atomically. Use `--dry-run` to inspect the exact bake commands without touching the GPU.

## Validate the tour and package the release

Stage 8 (`tour`) and Stage 9 (`package`) check the visitor experience and phone delivery on the exact pinned model bytes:

```sh
node tool/capture.mjs tool/projects/de-kat tour
node tool/capture.mjs tool/projects/de-kat package --mode static
# Live reveal, switch-tour and perf checks in a muted WebKit:
node tool/capture.mjs tool/projects/de-kat package --mode live
```

`tour` reads `tour.json` beside `capture.json`. For a new space, point it at standalone `tracks` and `content` JSON files plus `languages`; for a custom app like De Kat, supply a project-owned Node `adapter` ([De Kat tour adapter](projects/de-kat/tour.mjs)). It verifies track SHA parity against the GLB, control points, look limits, multilingual captions, non-visitor disclosure on `special` / inside-machine tracks, and evidence provenance (`record`/`measured`/`estimated` or source) on every catalogued part, publishing `.capture/tour/run-*/tour.json`.

`package` reads `delivery.json` beside `capture.json` ([De Kat delivery adapter](projects/de-kat/delivery.mjs)). Default `--mode static` runs purely on the CPU (`nice -n 10`) to verify GLB v2 integrity, gzip size, `tracks.json` SHA parity, shipped library/bake assets and static phone draw/triangle/VRAM ceilings. `--mode live` runs the full quiet-WebKit phone budget (`tools/perf/check.mjs`) and release-8 zero-pop-in loading & switch-tour check (`app/tools/loading.mjs`), and `--mode full` adds the desktop tier-swap invisibility proof (`app/tools/swap-proof.mjs`).

## Run a timed end-to-end dry run and Stage 10 judgment register

Run all configured unattended stages in dependency order and generate a timed Stage 10 judgment register:

```sh
node tool/capture.mjs tool/projects/de-kat run [--skip-slow] [--package-mode static|live|full]
node tool/capture.mjs tool/projects/de-kat checklist
```

`run` reads `pipeline.json` beside `capture.json`, times every stage, distinguishes unattended gates from human/model judgment points, and publishes `.capture/dry-run/run-*/{report.json,report.md,checklist.md}`. `checklist` prints the short, phone-readable Stage 10 checklist (numbered yes/no or A/B decisions separated from the team/machine backlog, with no raw file paths) refreshed from the latest stage outputs. `run` exits nonzero whenever any stage fails or any judgment item remains open.

## Stages and acceptance

Commands below refer to the existing De Kat implementation at the project root unless they start with `node tool/capture.mjs`. Commands that build De Kat's own assets are the windmill's (docs/BUILDING.md). Paths such as `<source.glb>` stand for explicit inputs from the previous step. Record the input hashes, output files, command, elapsed time, open gaps and reviewer verdict with each real run.

| Step | Inputs and existing implementation | Output, acceptance and outstanding extraction |
|---|---|---|
| 1. Ingest | Original clips/photos, project config, upload hashes. [The source footage](../docs/decisions.md#the-source-footage) lists what each clip covers; [per-clip focal lengths](../docs/decisions.md#per-clip-focal-lengths) records each clip's focal solve. Read video stream, display matrix and QuickTime shooting date with ffprobe, stills with EXIF. | Inventory every original including source hash, time source, dimensions, orientation, and intrinsics evidence. Report unclassified files and metadata gaps. Container creation time can be the upload date. Unsupported media or omitted footage must be visible. |
| 2. Frames and sequential solve | The original `tools/track/decode.py 2053` (Python) scores every displayed frame at 1080p using Laplacian variance and flags below the clip's 10th percentile. `tools/track/run.py` runs the whole walk registration (tools/track/README.md). Feed every frame in presentation order to sequential matching with overlap ≥20 and loop detection. | Proxy JPEGs, ordinal/PTS/score index, sparse components and per-frame registration, angle-binned sharp keyframes from each spatial section. Report offered/registered counts, disconnected ranges, reprojection px at the stated resolution, and occupied/missing viewing angles. Bring native pixels back for the chosen frames. A fragmented walk remains fragmented until aligned and checked. |
| 3. World and scale | Camera poses, surveyed lengths, gravity, distinct static landmarks and held-out corners. Windmill sources include `blender/camera_match.py`, `blender/bake/solve_interior_cameras.py`, `local/bake/cameras_coverage.json`, `docs/decisions.md#the-ground-floor-swap`. | Align each connected component to a common metric world with a similarity transform. Report scale, axes, residual cm per anchor and held-out error by camera. Verify the bearing on asymmetric features and signed bearings. Refit a bad camera before moving geometry. The track lane's world-space export is an integration dependency. |
| 4. Inventory and plan | Independent pass A and B watch all clips end to end, plus every still. Each writes its own `spec/inventory/{a,b}/<floor>.json` using [the footage audit](../docs/decisions.md#the-footage-audit)'s schema. Native pixel floor contacts, exact camera, labelled support and model section feed `node tools/audit/plan.mjs <floor>`. | Reconciled items, toured boundary, top-down PNG plus per-item JSON offsets in cm. Resolve disagreements against original frames. A fresh pass hunts for omissions until one adds zero. Require ≤10 cm for walls/doors on De Kat. List every unsolved frame and missing contact. Keep model-only items and unseen space explicit. |
| 5. Geometry | Build fixed boundaries, then apertures, fixed furniture, movable props and mechanisms from solved views. De Kat generates its mesh with `blender/build_mill.py` from `blender/dimensions.json`. Reproject edges into **every sharp solved keyframe** with the plan lane's forthcoming `tools/audit/reproject.mjs`. For De Kat run `npm --prefix app run placement` and `node app/tools/clash/check.mjs <shipped.glb> --reference <source.glb> --out <dir> --no-stills`. | Per-frame and per-object edge errors (px and cm), worst-view overlays and coverage denominator; a labelled placement or evidence-based exception for each item. Require zero unexplained intersections through full motion and all camera tracks. Record exact GLB SHA on reports/census. In release 7 the clash gate passed while 81 placement issues remained. |
| 6. Materials | Register native frames to named surfaces. The windmill uses `blender/projection/`, `tools/projection/fuse*.py` and `tools/projection/verify.py`. Sample a planar patch with `python tools/texture/sample_patch.py <recipe.json> <new-dir>`. Use `tools/materials/` and `assets/materials/*/material.json` for rectification, de-lighting, scale, grain, roughness and phone variants. | Masked projection/coverage, de-lit texture and measured tile scale with source, clip, frame and surface provenance. Review landmarks, occlusion and held-out views at native resolution. Unseen texels receive an identified derived or estimated material. After a mesh or handedness change regenerate the projection. De Kat's catalog gate is `python tools/materials/verify_library.py`. |
| 7. Light | Document each real source, opening, material albedo and the solved exposure reference. `blender/bake/areas.json`, `fit_area_lights.py` and `bake_area.py` in that directory fit and bake per area. Exact queued commands are in `blender/bake/README.md`. | Static-area GLB with second UV, lightmaps for both tiers, probes for moving objects, a calibrated exposure and matched-view measurements. Run `python blender/bake/verify_bake.py --dir <area> --source-glb <source.glb>` and `measure_lighting_dist.py --proof-dir <dir>`. Inspect spatial brightness and shadows on same-camera proofs. Re-bake moved geometry. Record estimated light for unfilmed spaces. |
| 8. Tour | Use the verified world, visitor boundary, collision meshes and evidence-backed object IDs. De Kat's rail definitions and camera controls live in `app/src/tour/`, EN/NL labels, track descriptions and facts in `app/src/content/`. Run `npm --prefix app test`. | Fixed paths with independent look limits, deliberate track switches and readable labels. Check starts and full paths on phone and desktop. Clearly identify inside-machine viewpoints. Every explanatory claim needs a source or an estimate label. Keep guesses about an exhibit out of factual labels. |
| 9. Package | `nice -n 10 node tools/pack/pack.mjs <source.glb> <packed.glb>` (one CPU pack at a time). Asset integration in `app/tools/assets.mjs`. Build the app, then run `node tools/perf/check.mjs <dist>` with nothing else drawing. Release-8 loading proof in `app/tools/loading.mjs`. | Validate decoded triangles, extras, pivots and finite clearances on the exact packed bytes. Measure the cold phone opening and first immediate interior switch through shader/texture warm-up, all tracks and the timing of first reveal. Compare p95 frame time, draws, triangles, bytes and resident textures against `tools/perf/budget.json`; read the progress strip across the reveal. Release-8 loading acceptance and a reusable viewer adapter are pending. |
| 10. Judgment | Run alongside every stage. Use independent reviewers for discovery, reconciliation and held-out checks. Reopen dependent stages when upstream geometry, camera or scale changes. | Save a decision, original clip/frame/time, alternatives, reason, confidence and affected outputs. Mark unresolved captures, camera failures, and unobserved parts. Sign off the worst frame for each wall/object, every tour entrance and immediate first camera switch on the exact package. |

## Questions at the review desk

- **Tracking** — Which static, asymmetric feature breaks this orientation ambiguity? Where did registration or sharp viewing-angle coverage drop out? Test gravity, scale and reserved landmarks across those boundaries.
- **Inventory** — What is visible through this opening? Which objects, doors, cabinets and boards did the other pass miss? Cite the pixels for each addition and disagreement. Draw the last visible surface.
- **Geometry** — Does the mismatch stay with this edge across independent views, or move with the camera? Compare the nearest held-out structural controls. Account for movement between frames.
- **Appearance** — Does projected detail track its physical surface at full size? Can each bright or dark region be explained by a filmed opening, fixture, reflection or shadow? Check a second camera for baked-in illumination.
- **Tour and delivery** — Can a visitor see each evidenced feature from a clean track and understand its label? Is the first revealed image complete on a cold load and on the first interior switch?

## Extraction order

Land portable commands against the committed windmill implementations. Day 1 establishes this interface and the De Kat fixture. Day 2 compares ingest, proxy scores and tracking against the original walks. Day 3 extracts alignment, floor-plan and geometric gates on reconciled evidence. Day 4 follows verified surface and light recipes. Day 5 exercises tour, packaging and a timed end-to-end dry run with all manual decisions recorded. Day numbers describe dependency order. New-space candidate for that run's follow-up is a small furnished room with a doorway, cabinet, distinct corner and one measured length.

Decode all footage and extract frames directly on the CPU at `nice -n 10`, including full-rate proxies and native material frames. The capture entry point sets the priority for its children. Keep renders, bakes, stills batches and browser checks short, one at a time on the GPU. Phone checks use muted WebKit or Chrome for Testing. Capture work stays local, with silent checks.
