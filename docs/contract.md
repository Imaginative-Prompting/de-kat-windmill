# The model ↔ app contract (owned by the review)

What the Blender model (lane `model`) hands the web app (lane `engine`). Change it only through the review.

## Files

| What | Path | Owner |
|---|---|---|
| The drive train (teeth, shafts, ratios) | `spec/drive.json` | director (read-only for lanes) |
| Every dimension: value, source, method, confidence | `blender/dimensions.json` → `docs/dimensions.md` (generated) | model |
| Build scripts (the mill is generated, not hand-pushed) | `blender/*.py` (run headless: `blender -b -P …`) | model |
| Exports | `blender/out/mill-grey.glb` (later `mill.glb` + LODs) | model |
| The app | `app/` (Vite + TypeScript + three.js) | engine |
| The camera tracks | `app/src/tour/tracks.ts` | engine (built on the model's anchors) |

The app gets models by an asset step (`app/tools/assets.mjs` copies `blender/out/*.glb` into `app/public/models/`). It
never edits anything in `blender/`.

## Units, axes, origin

- **Units:** metres, true size.
- **Axes:** Blender is Z-up. The glTF export converts to Y-up (+Y up, and Blender −Y becomes glTF +Z).
- **Origin:** the centre of the octagon (the cap's turning axis) at ground-floor level.
- **Orientation:** Blender +Y = true north, +X = east. The mill sits as it really does: the shed, the drying shed and
  the Zaan bank where they are (from the OSM footprint, 3D BAG and AHN, see the model brief).
- **The interior layout (settled by evidence, 30 Nov; docs/handedness-fix.md):** the open chalk pair SOUTH (156.4°, under spindle-s), the Red
  Room NORTH (336.4°, under spindle-n) (corrected 1 Dec, docs/ground-floor-swap.md), the kapperij and camshaft WEST (246.4°, the Zaan side), the shop, barrels and EXIT stair EAST. Stone-wheel-s is
  the upper wheel. The visitor stage door is on flat 2 (WNW 290.4°), a second on flat 4 (SSW 200°) (1 Dec). Bearings: 0° = north, clockwise seen from above.
- **Cap yaw 0:** the sails face **east (+X), toward the land**. This is only a convention; the app turns the `cap` node
  to any heading. The Zaan is **west** of the mill: the river is ~90 m west, the bank 5–15 m west of the octagon (AHN/OSM,
  the model build, 30 Nov). The number is `cap.rest_yaw_deg` in `blender/dimensions.json`.
- **Positive angles:**
  - **Cap yaw and the upright shaft:** counter-clockwise seen from above.
  - **Every other rotating part:** positive about its **own local axis**. That axis is set so that positive is the real
    direction. The spindles' axes point down, because the stone wheels mesh outside the lantern and so turn clockwise
    seen from above.
  - **In the GLB,** each rotating node spins about its own local +Y (Blender local Z after the Y-up export). Its extras
    carry `axis_gltf: [0,1,0]`. The app rotates about that axis, positive, by the `spec/drive.json` ratios, never about
    world up.

## Names (glTF node names)

- **Moving or named parts:** `part:<id>`, ids kebab-case:
  - in the cap: `cap`, `windshaft`, `sails`, `sail-1`…`sail-4`, `brake-wheel`, `brake-blocks`, `brake-lever`,
    `wallower`;
  - down the mill: `upright-shaft`, `lantern`, `lower-wallower`;
  - the runner pairs: `stone-wheel-n`/`-s`, `spindle-n`/`-s`, `runner-frame-n`/`-s`, `runner-n-1`, `runner-n-2`,
    `runner-s-1`, `runner-s-2`, `bed-n`/`-s`, `sweeps-n`/`-s`;
  - the chopping tub: `cam-wheel`, `camshaft`, `chisel-1`…`chisel-k`, `tub`;
  - outside: `tail`, `winding-wheel`.
- **Placed objects** (1 Dec, for the placement gate): every object the footage could place gets its OWN node, `obj:<kind>-<n>`
  (e.g. `obj:drive-barrel-3`, `obj:sign-stage-door-danger`, `obj:door-flat-2`, `obj:window-flat-3`, `obj:drive-fence-1`), its origin at its
  base or hanging point. Group parts stay as their PARENTS (`part:drive-barrels` → `obj:drive-barrel-1…8`), so existing `part:` names,
  content and app references don't change. Props are the material library's; doors, windows, railings, stairs and model-built signs are
  the model build's. The ids are what `spec/placement/<camera>.json` labels name; never renumber one once labelled.
- **Static named parts** use the same scheme (floors: `floor-0`, `floor-1`, `floor-2`, `stage`, …) so the app can label
  them.
- **Anchors:** empties named `anchor:<name>`, for the camera tracks and labels. At least:
  - `anchor:ground-floor`, `anchor:drive-floor`, `anchor:stage-floor`;
  - `anchor:stage-door`, `anchor:cap-centre`;
  - `anchor:runners-n`, `anchor:runners-s`, `anchor:kapperij`;
  - `anchor:winding-wheel`, `anchor:mesh-brake-wallower`, `anchor:mesh-lantern-stone`;
  - `anchor:view-water`, `anchor:view-dyke` (eye height outside).
- **No `part:` or `anchor:` name may change** once the app uses it, without telling the review.

## Hierarchy and pivots (what the app animates)

- **Pivots:** every rotating part's origin sits **on its axis of rotation**. Its **local Z** (Blender) is that axis,
  pointing so that a positive rotation is the real direction (see `spec/drive.json`, `rotation_sense`).
- **At rest (all angles 0):** every meshing pair's teeth interleave correctly. The app only adds rotation from rest:
  angle × ratio, so the teeth stay meshed at every angle.
- **The tree:**
  - `cap` (yaw) → `windshaft` (spin) → `sails`, `brake-wheel`. The `wallower` is NOT under the cap: it sits on the
    `upright-shaft`.
  - `upright-shaft` (spin) → `wallower`, `lantern`, `lower-wallower`.
  - `spindle-n` (spin) → `stone-wheel-n`, `runner-frame-n` → `runner-n-1`, `runner-n-2`, each spinning about its own
    axle. The same for `-s`.
  - `camshaft` (spin) → `cam-wheel`, cams. The chisels translate vertically (not children of the camshaft).
- **Metadata:** Blender custom properties export as glTF `extras`. Every `part:` node carries:

  | Key | What |
  |---|---|
  | `nl` | Dutch name |
  | `en` | English name |
  | `what` | one line on what it does |
  | `teeth` | if it's a wheel |
  | `track_radius_m`, `runner_radius_m` | runners only |
  | `cams_per_rev`, `lift_m` | chisels only |
  | `dims` | key dimensions as text |
  | `confidence` | `record` / `measured` / `estimated` |

## Materials: the model decides, the app follows (director, 30 Nov 16:02)

Why: two places chose materials. `app/src/render/library-map.ts` guessed from the grey name and the part, and Blender
assigned materials too. They disagreed: the 550f499 candidate put weathered oak on the tarred shed wall.

- **The model lane (the model build) assigns every visible mesh its material** in `build_mill.py`, using the material library's
  library (`assets/materials/catalog.json` ids) and the part mappings it hands over (e.g.
  `assets/materials/exterior_part_mapping.json`).
- **The assignment goes out in the GLB** as material `extras.library = { "material": "<material_id>", "variant":
  "<variant_id>" }`, plus `uv_scale_m` when it's a tileable. The material's name stays free text.
- **UVs:** `TEXCOORD_0` is the texture coordinate itself, glTF's own meaning: **1 unit = one repeat** (changed 30 Nov 16:31 from
  "metres", which the GLB never used; the engine measured it). `uv_scale_m` (a number or `[u, v]`) is the tile size in metres, for
  information and checking: the asset step fails when a material's median UV density is more than 10% off `1 / uv_scale_m`,
  or degenerate. 0..1 charts carry no `uv_scale_m`; projected areas use the projection's charts, e.g.
  `blender/materials/apply_runner_projection.py`. `TEXCOORD_1` is the lightmap UV, added by the bake's bake step. **`TEXCOORD_2`** (1 Dec, release 6): on
  `*-projected` parts only, the TILEABLE UV in tile units (the same convention as TEXCOORD_0 on tileables, following the
  part's real grain, e.g. along the deck planks), for the app's detail blend with the projection's tileable partner.
  Its tile size goes in `extras.library.uv2_scale_m` (metres; a number or `[u, v]`; the part's pre-projection
  tileable's `uv_scale_m`). Layer order in Blender: the lightmap MUST land at TEXCOORD_1 and the grain at TEXCOORD_2 (don't
  append the lightmap layer last). The model exports it, the area bakes carry it into their static GLBs, and the
  uv-density check covers it against `uv2_scale_m`.
- **The app (the app)** reads `extras.library` first. `library-map.ts` is only a fallback for meshes without it,
  and it shrinks to nothing as the model lane covers every part.
- **A check fails** (app test plus the asset step) when a visible mesh has neither an `extras.library` nor a fallback
  pick, or names a material or variant the catalog doesn't have, or a tileable lacks `TEXCOORD_0`. Nothing renders at
  default grey by accident.
- **Projected footage beats tileables** wherever its coverage mask is non-zero (the material library's blend). Never
  hand-tune a material in the app to fix a colour: fix it in the library and re-export.

## Sail cloth (1 Dec, release 6)

Under each `part:sail-N`, one node per sim cloth setting: `cloth:vol`, `cloth:duikertje`, `cloth:lange-halve`, `cloth:halve`,
`cloth:hoge-lijn`, `cloth:stormeindje`, `cloth:bare`. Each node is that setting's whole look (spread plus furled; `bare` = the
furled bundle), with covered area ≈ the sim's fractions. The app shows the one node `frame.mill.cloth` sets per sail and keeps
`cloth:*` out of the batches. A missing node fails the app check. New settings exist only if the sim lane adds them.

## The stage gates (1 Dec, release 7)

- EACH GATE is a part carrying `extras.gate` (any id; the engine finds them by the extra, never by name): `part:stage-gate`, the green
  mesh safety gate at the flat-2/3 corner (the IMG_2052 t21–25, 2051), and from drop 2 `part:stage-gate-se` at the SE corner c6 (seen in
  st-2040). Each gate's origin is at its hinge (the weeg end), local +Y up, rest = CLOSED across the deck, and `extras.gate.open_deg` =
  the turn about its local +Y that lays it flush on the weeg (its sign is the gate's own: +106 at c3, −106 at c6).
- Each gate's REACH ZONES (cap yaws where that closed gate would meet the sails' swept disc at any sail angle, or the tail and winding
  wheel) are DERIVED by the engine's asset step from the model (1° steps, the other gates held closed) into `models/mill-grey.gate.json`
  (`{ model, gates: { <id>: zones } }`), never sent as numbers.
- The rule, for each gate on its own zones: open on entering a reach zone widened by a lead (swing time × the sim's fastest winding, plus
  a margin); close a hysteresis band further out; a 1.5 s smootherstep swing. Before a swing, the stage-walk fence takes the quarter-disc
  the gate will sweep, so a camera is eased out first. Each gate is its own fence on the stage paths: with both closed, a camera between
  them keeps the stretch between. The clash gate tests every combination of the gates' states the rules allow.

## The tour cameras (the design, 30 Nov; verbatim in brief.md)

- **Tracks:** a set of **designated camera tracks**, one or more per section of the mill. They follow where a visitor
  can really go, plus special ones where nobody can (inside the gears, up the shaft, in the cap).
- **On a track:** the camera **moves along that track's path** (orbits it) and **looks around independently** within
  that track's limits. It **stays on that track**. Changing tracks is deliberate: a list, next/previous, or tapping a
  hotspot. Never by drifting off.
- **Every track is a designed, clean shot.** They double as the shots for a later video about the app.
- **Controls feel good on both phone and desktop:** momentum and soft limits, so the camera never feels stuck or jerky.
- **When idle,** the camera drifts slowly along its track by itself (attract mode).
- **Free camera** is a secondary option.
- **Track data:** `{ id, section, label, kind: loop|path, points[] (catmull-rom, metres), look: {mode: target|along|orbit-centre,
  target(s)}, yawLimit°, pitchLimit°, fov: [min,max], driftSpeed, start }`.
