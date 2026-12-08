# tools/recon: the video measured, and our model checked against it

Heavy steps (ray casts in Blender, stereo, splat training) take minutes to hours: run them in the background.
Run from the repo root.

## True metres (review, 7 Dec): one factor, one heading, one fixed point

`model = (0, 0, 7.10) + 1.026 × T(2.65°) · (v4 − (0.0546, −0.0019, 7.10))`: scale, a turn about the upright onto map north
(true compass bearing = v4 bearing + 2.65 ± 0.15), and the upright at x = y = 0. `truemetres.py` is the only place the
numbers live. Positions go through `model_from_v4`; **bearings, normals and planes are turned too** (`model_az`,
`model_dir`, `model_plane`): never convert one axis alone. `truemetres.py build` writes
`local/recon/2052-door-drive/v4-true/`, the copy of the clouds, cameras, worlds and splat depths that the compare tool,
the gate and the error maps read; `truemetres.py check` proves no pixel moved. The model is judged as it is: build it in
true metres. The factor is good to ±0.8 % (±3 cm at the wall, ±1.5 cm at floor-1, ±6 cm at the stage's outer edge, where
no horizontal ruler exists); the heading to ±0.15° (±1 cm at the wall).

Drive floor: **5.22 ± 0.03** (review, 7 Dec; model release-12 has 5.29). `drop_check.py --out review/recon/drop` redoes
the check that does not use the join of the two walks and draws `floor1-true.png`.

## True cameras for the app stills and the block gate (every release is scored from these)

Walk 1: `local/recon/2052-door-drive/v4-true/cameras.json` (from `truemetres.py build`). Walk 2: `cameras_true.py`
(`--class cpu --cores 1 --mem-gb 4`) writes `local/recon/2053-ground/true/cameras.json`, each pose fitted to the placed
cloud (4.7 px median, 9.3 px 95th at 1920 wide; turned and scaled alone it is 8.8 / 17.5, over the gate's 8 px). Give
the file to `app/tools/track-render.mjs --cameras` and `tools/track/blocks.py --cameras`.

## Check a build against the video (2052: door, stair head, drive floor, 53 s)

```
local/venv/bin/python tools/recon/compare_build.py \
    --glb blender/out/mill-grey.glb \
    --dist app/dist \
    --out review/compare
```

Build the dist first (`npm run build` in `app/`). The command runs its own steps (ray cast, app stills,
sheets) and takes about a minute. Output: four full-size sheets (the frame | splat of the video | our model | difference),
`compare-overview.png` and `compare.json` (share of each band). In the difference panel colour is our depth minus the real
one (blue: ours sticks out; yellow/vermillion: ours is farther back or missing), white lines are our model's outlines and
hatching means not measured. A pixel is coloured only where the dense stereo points confirm the splat's depth; a turning
part of ours is judged only where something real stands more than 15 cm in front of it.

The shares it prints are only comparable between runs on the same converter: re-run the older build after any change
to `truemetres.py`.

Fixed inputs it reads: the true-metre copy (`local/recon/2052-door-drive/v4-true/`), the people masks and the measured
turning shafts (`review/recon/splat/motion.json`).

## The geometry gate (required to ship; the block gate alone does not see placement)

```
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    local/venv/bin/python tools/recon/geometry_gate.py --config tools/recon/picks/2052-gate.json \
    --glb blender/out/mill-grey.glb --out review/gate      # about 15 min on one core, up to 8 GB
```

`<out>/fit.md` opens with one summary line. Then: the hand-found surfaces (pictures in `patches.png`), every part the
footage sees, worst first (boards in `flat-boards.png`), what is real and missing in ours, and, for the release model,
the list of parts still placed through the old drive cameras. `--reuse-fits` skips the two slow fits when only picks or
patch rules changed.

- It needs headless Blender (`$BLENDER`, else `/Applications/Blender.app` or `blender` on the PATH): `visible_blender.py` ray-casts which faces of ours the cameras
  could see, so a face hidden behind another never counts as matching. CPU only, no rendering.
- The "frames that see it" come from the dense reconstruction's own view lists, written once per cloud:
  `point_views.py --cloud <fused.ply> <ws A> --cloud <fused.ply> <ws B> --check <points.ply> --out <point-views.npz>`
  (v4's is already there: `local/recon/2052-door-drive/v4/point-views.npz`; the path is in the config).

- A part passes only if it is within 3 cm of what stereo (and the splat) measure. FAIL on any part fails the gate.
  UNPROVEN is not a pass: the two estimators disagree, there is no surface to compare, the part was turning while it was
  filmed, or it is a flat board whose outline nobody has picked.
- Adding a flat board: `flat_check.py crops` shows where to pick; add the pick to `picks/2052-flat-picks.json`.
- Adding a hand-found surface: a rule in `picks/2052-gate.json` `patches` that cuts it from the data (view box, plane,
  cylinder, wall flat with an optional lean and gap, floor, red edge), then look at its tile in `patches.png` to see the
  rule picked the right thing. A face that is turned or leans needs its own turn and lean in the rule, or the residuals
  are biased by a few cm.
- Frame and scale: true metres (see above). Release-12 fails it; the current counts are in the state file.

## The re-placement list (parts still placed off the old drive cameras)

```
local/venv/bin/python tools/recon/replace_list.py --config tools/recon/picks/2052-gate.json --gate <gate out dir> \
    --glb <the GLB that gate ran on> --owners tools/recon/picks/2052-replace-owners.json --out review/recon/replace
```

(through the queue, `--class cpu --mem-gb 4`, half a minute). `replace-list.md` gives each part its owner, a starting
position in true metres (the camera-frame move, then floor or board face), the frames that show the spot, what was seen
there, and what is missing in ours; `sheet-*.png` draw as built (blue) and start (orange) on the frames. It stops if the
gate lists a part the owners file does not. A start is a guess, not a measurement.

## Corner posts and the octagon they make

```
local/venv/bin/python tools/recon/posts.py --picks tools/recon/picks/2052-posts.json --out <dir>   # floor-1, v4 metres
local/venv/bin/python tools/recon/posts.py --picks tools/recon/picks/2053-posts.json --out <dir>   # ground floor, walk 2
```

(through the queue, `--class cpu`). Results are in the walk's own units: floor-1 posts through `truemetres.model_from_v4`;
walk 2 posts through `truemetres.py walk2` (it is turned as well as short). A lean fitted under the default prior is the
prior talking: pass `--lean-sigma 0.08` before quoting a lean.

## The body: one leaning octagon

```
local/venv/bin/python tools/recon/walls.py --picks tools/recon/picks/2052-walls.json --out review/recon/walls
```

(through the queue, `--class cpu --mem-gb 4`). Fits centre, radius, lean, turn and board thickness jointly to every wall
face walk 1 measured (inner from floor 1, painted boards from the stage), the floor-1 posts and the stills' lean.
`walls.md` / `shell.json` give the shell to build: centred on the upright (0, 0), face normals 20.5° + 45 k (the 3D BAG
octagon the model already uses, 20.42°), board inside face 4.143 − 0.0324 (z − 6.2), post-centre corners
4.278 − 0.0351 (z − 6.2).

## Walk 2 (the ground floor) in true metres

```
local/venv/bin/python tools/recon/truemetres.py walk2 X Y Z        # one position: where it really is
local/venv/bin/python tools/recon/truemetres.py build2             # (queue) cloud + world.json -> 2053-ground/true/
local/venv/bin/python tools/recon/taper.py --picks tools/recon/picks/outside-taper.json --out review/recon/taper
```

Walk 2's release world is turned 4.1° (true bearing = walk bearing − 4.11 ± 0.6) and reads 0.950 of true size
(true = walk × 1.053 ± 0.014). **Every tool converts a 2053 reading with `truemetres.walk2_place` (CLI `walk2`).**
The ground floor is at **0.76 ± 0.04 m** (`truemetres.W2_FLOOR_Z`, since 7 Dec; it was 0.50): read from outside (still
IMG_2068 against the same window in walk 2) and inside (the cam wheel from both sides), `review/recon/ground/floor0.png`.
`taper.py` is where that comes from: the body's inward lean from two of the outside stills (an angle, so no scale
enters: 3.5 ± 0.4 cm/m), added to floor 1's octagon (walls.py), gives the ground-floor octagon (post corners
4.43 ± 0.05 m, board face flat 4.29), and walk 2's three unboxed posts are fitted to it.
`taper.md` lists the other readings of walk 2's scale, which do not all agree; the overlays show every picked line.

## Map north (the heading) and what was placed from walk 2

```
local/venv/bin/python tools/recon/heading.py --picks tools/recon/picks/2052-heading.json --out review/recon/heading
local/venv/bin/python tools/recon/ground_list.py --glb blender/out/mill-grey.glb --out review/recon/ground
```

(queue both: `--class cpu`, `--mem-gb 2` and `4`). `heading.py` measures `truemetres.HEADING` from mapped things seen from
the stage (2.67 ± 0.13°). `ground_list.py` says which parts and inventory items still stand at walk 2's own coordinates.
For a build made with another ground floor than `W2_FLOOR_Z`, give it with `--build-floor` (default 0.50, release-12):
the cloud is compared at that height, and "belongs" is still in today's true metres.

## The ground-floor up-stair

```
local/venv/bin/python tools/recon/upstair.py                       # picks/2053-upstair.json -> review/recon/ground/
```

(a few seconds; no queue). Fits one stair shape to hand-picked stringer edges in walk 2's frames and checks it on a
frame it did not use. `upstair.json` / `upstair-fit.png`: climbs 332.6° at 65.1°, 57 ± 4 cm clear, centre (3.65, −2.38)
on floor 0 and (2.69, −0.54) at floor-1, ± 11 cm (floor 0 at 0.76: a 4.46 m climb).

## Coloured error maps (plan and the eight walls unrolled)

```
T=local/recon/2052-door-drive/v4-true
local/venv/bin/python tools/recon/error_map.py --points $T/splat-points.ply \
    --glb blender/out/mill-grey.glb --box=-6.228,5.092,-5.143,5.199,4.945,9.049 --out review/errormap \
    --workspace local/recon/2052-door-drive/A/ws --world $T/world-A.json \
    --workspace local/recon/2052-door-drive/B/ws --world $T/world-B.json
```

(through the queue, `--class cpu --mem-gb 6`). `map-ours.png` colours our surfaces by their distance to the real ones where
the cameras saw them; `map-real.png` colours the surfaces by whether anything of ours is there; `map.json` has the shares.
