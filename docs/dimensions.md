# De Kat: dimension sheet

_Generated from `blender/dimensions.json` by `blender/dims_to_md.py`; edit the JSON, never this file._

143 dimensions: **9 record**, **94 measured**, **40 estimated**. Every value has its source and method; `estimated` ones are reasoned, and say from what.

**Frame:** metres; Blender Z-up, +Y = true north, +X = east (glTF export: +Y up, Blender -Y -> glTF +Z); origin at centre of the octagon (the cap's turning axis) at ground-floor level.

**Sources:**

- `records`: docs/research.md (Molendatabase 06908, the association folder, the operator) and spec/drive.json
- `ahn`: AHN DSM/DTM 0.5 m (PDOK WCS dsm_05m/dtm_05m, AHN5 2023), local/sources/ahn/
- `3dbag`: 3D BAG pand 0479100000002702 (mill + shed) and 0479100000050438 (drying shed), LoD2.2, AHN5, local/sources/3dbag/
- `osm`: OpenStreetMap ways around 52.4750 N 4.8178 E (Overpass, 30 Nov 2026), local/sources/osm/
- `footage`: the footage, data/capture-2026-11-30/ (contact sheets local/frames/)
- `commons`: Wikimedia Commons Category:De Kat, Zaandam, local/sources/commons/ (part close-ups: local/parts_sheet.jpg)

## The site (open data)

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `site.origin_rd` | [116312, 498741] | m (RD New, EPSG:28992) | measured | ahn + footage | Shifted -0.80 m E, -0.37 m N (-0.88 m WSW along mill axis 24.6 deg) from previous AHN 9-19 m DSM radial-symmetry centroid [116313.0, 498741.5], which was biased ENE by the asymmetric sails and tailpole. Shifting the RD origin moves all 3D BAG/AHN surroundings (shed, drying shed, quay, bank, terrain, dyke) +0.88 m ENE relative to the octagon at (0,0), bringing WSW outer shed wall from u=-6.00 to -5.12 m (inner -5.01 m). Independently proved to <=1 cm across four sources: opposite exterior elevations IMG_2058 (N) & IMG_2065 (S) (review/model/origin_rd_shed_offset_proof.png), zero-SfM floorboard ruler on IMG_2053 f001139/f001125 (4.80+-0.14 m vs 5.01 m; review/model/floorboard_ruler_proof.png), and IMG_2053 single-frame shell check (5.01 m chalk-to-WSW, 5.65 m chalk-to-N). |
| `site.ground_nap` | -0.04 | m NAP | measured | 3dbag | 3D BAG b3_h_maaiveld of the mill's pand. Model z = 0 is this level. |
| `site.grid_convergence_deg` | -0.45 | deg | estimated | derived | RD grid north vs true north at 4.818 E is about (4.818 - 5.387) * sin(52.475) = -0.45 deg. Ignored: the model uses RD axes as east/north. |
| `site.water_z` | -0.53 | m | measured | footage | Release-11 Datum A (review/track-2052/vertical-stack.json): Zaan water surface on the capture day locked across 4 exterior clips (2058 -0.50 m, 2065 -0.54 m, ext-2068 -0.52 m, IMG_2066 -0.54 m) at -0.53 +- 0.05 m below the 0.00 m exterior grass quay (+0.02 m NAP), with south dock deck top at +0.35 +- 0.05 m (+0.88 m above water). |
| `site.bank_line` | 13 points (see the JSON) | m (x, y) | measured | ahn | Water's edge west of the mill: per 4 m row, the east-most no-data (water) cell of the AHN DSM. The ends at +-60 m are extended straight. The Zaan is WEST of the mill. Superseded in the build by site.land_polygon (the whole outline); kept as a key. |
| `site.ground_half_extent` | 60 | m | estimated | design | How far the ground plane reaches from the mill (a stage, not a survey). |
| `site.dyke_crest_z` | 0.2 | m | measured | ahn | AHN DSM: the Kalverringdijk's crown is 0.1-0.2 m above the yard level (barely a dyke here). |
| `site.dyke_x` | 22.8 | m | measured | ahn | AHN DSM profiles across the Kalverringdijk every 8 m from y = -56 to +56: the road's crown (0.1-0.2 m) runs at x = 20-24 m east of the octagon; the Zaan's water reaches its west foot (~18 m) south and north of the mill. |
| `site.land_polygon` | 147 points (see the JSON) | m (x, y), the land inside the ground extent | measured | ahn | AHN DSM 0.5 m (local/sources/ahn/dsm_05m_wide.tif, RD 116163-116373 x 498621-498821): no-data cells connected to the tile's west edge are the Zaan; the land is the largest remaining piece, traced on the grid and simplified to 0.4 m by blender/site_from_ahn.py. The mill and its yard stand on a spit into the river: the water reaches the dyke (x ~ +18 m) south and north of it. |
| `site.polder_z` | -0.8 | m | measured | ahn | AHN DSM east of the dyke (x > 26 m): -0.7 to -0.9 m, the polder meadow with its ditches. |

## The shed

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `shed.footprint` | 12 points (see the JSON) | m (x, y) | measured | 3dbag + footage | Ground face of official 3D BAG LoD2.2 pand 0479100000002702 relative to site.origin_rd [116312.2, 498741.13], with the NW corner extended 70 cm north along the WSW wall from official 3D BAG [-6.223, 1.485] (s=-3.849, 25 cm shorter than the east wall because NW sits at r=6.39 m underneath the 8.25 m stage deck overhang, occluded from aerial BGT/3D BAG survey) to [-6.50, 2.12] (s=-4.55 at fixed o_w=-5.106 locked by 2,108 2053 cloud points), matching two orthogonal octagon-only exterior views: 2058 (NNE, 3.8 cm ctrl) and ext-2068 (WSW, 3.0 cm ctrl). |
| `shed.long_axis_bearing_deg` | 156.4 | deg from north | measured | 3dbag | Bearing of the footprint's long sides (21.3 m). |
| `shed.ridge_z` | 8.35 | m | measured | ahn + 3dbag | AHN DSM along the shed's long axis 10-16 m SSE of the octagon: 8.1-8.4 m; 3D BAG b3_h_nok 8.37 m. |
| `shed.ridge_offset` | 1.2 | m (perpendicular to the long axis, + = ENE) | measured | 3dbag + footage | Matches 3D BAG south gable vertex shed[3] (o=+0.32 m ENE of axis) and the south gable peak in camera-matched IMG_2065 and IMG_2068. |
| `shed.eaves_wsw_z` | 3.5 | m | measured | ahn + 3dbag | WSW roof plane (3D BAG azimuth 247 deg, 37.5 deg pitch) extended to the WSW wall 6.0 m from the axis. |
| `shed.eaves_ene_z` | 2.5 | m | measured | ahn + 3dbag | ENE roof plane (azimuth 65-67 deg, 28-37 deg) at the ENE wall 9.3 m from the axis; 3D BAG min roof height 2.43 m. |
| `shed.main_roof_start` | 9 | m along the long axis (SSE) from the octagon centre | measured | ahn | North of this the DSM shows the stage deck at 7.2 m over the shed; the ridge at 8.35 m starts here and runs to the south gable. |
| `shed.under_stage_roof_z` | 6.85 | m | measured | footage | IMG_2058 shows the pitched shed roof continuing north under the stage to a full north gable peaking just below the 7.10 m stage deck (~6.85 m). |
| `shed.east_knee_offset` | 6.78 | m (perpendicular to the long axis, + = ENE) | measured | footage | Perpendicular offset (+ENE from axis) where the symmetric ~38 deg east roof slope breaks into the gentler east lean-to aisle, measured from IMG_2065 and IMG_2058. |
| `shed.east_knee_z` | 3.8 | m | measured | footage | Height of the east roof bell-cast knee at o=+5.90 m, measured from IMG_2065 (u=2620, v=2050) and IMG_2058 north gable. |

## The drying shed

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `drying_shed.footprint` | [[-5.69, -15.99], [-4.09, -15.24], [-2.54, -14.5], [0.6, -21.13], [-0.96, -21.86], [-2.56, -22.62]] | m (x, y) | measured | 3dbag | Ground face of 3D BAG pand 0479100000050438 (3.5 x 7.3 m), the drying shed on the water south-west of the mill (IMG_2065). |
| `drying_shed.eaves_z` | 2.8 | m | measured | 3dbag | 3D BAG b3_h_dak_min 2.78 m. |
| `drying_shed.ridge_z` | 4.04 | m | measured | 3dbag | 3D BAG b3_h_nok 4.04 m. |

## The crane dock

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `dock.centre` | [5.6, -18.83] | m (x, y) | measured | footage + commons | The real unloading wharf and crane stand along the south gable front of the shed (IMG_2065, IMG_2068, Commons kraan, RCE 1960 20364417), between the south door and the drying shed. |
| `dock.size` | [2.6, 10] | m (out from the bank, along the bank) | measured | footage + commons | Timber wharf along the south gable of the shed (IMG_2065 and RCE 20364417): ~2.6 m deep out from the south wall, ~10 m wide across the gable. |
| `dock.crane_height` | 3 | m | measured | footage + commons | Green-and-white jib crane on the south wharf (IMG_2065 4-point features + ext-2068, R11): jib top ~3.0 m above the +0.35 m wharf deck (~3.30 m world), cleanly below the south wall light in ext-2068. |

## The octagon

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `octagon.rotation_deg` | 24.6 | deg (CCW from +X) | estimated | 3dbag | The base's north flat (the footprint's north wall) runs at 24.5 deg from east, so the flats face 24.6 + k*45 deg. |
| `octagon.base_flat_r` | 3.94 | m (axis to flat) | measured | 3dbag | The footprint's north wall is one straight line 3.94 m from the octagon centre (3D BAG vertices (-3.38, 2.78), (0, 4.32), (4.9, 6.56) are collinear, running at 24.5 deg): taken as the base octagon's north flat. The centre is good to about 0.3 m (refit on the thatch band alone: same centre within 0.3 m). GROUND FLOOR ONLY since 7 Dec 2026: from floor-1 up (and flats 2-4 above the WSW shed roof) the walls are the leaning shell, octagon.board_face. |
| `octagon.centre_xy` | [0, 0] | m (x, y of the leaning octagon's centre) | measured | IMG_2052 + stills (recon's shell fit) | One leaning octagon fitted to every wall patch of both walks (review/recon/walls/walls.md, 7 Dec 2026): a free centre reads (0.019, 0.007) +- 0.021 m from the upright shaft, so the shell stands on the upright. |
| `octagon.board_face` | z: 6.2, flat_r: 4.143, in_per_m: 0.0324 | m (flat distance of the wall boards' INSIDE face = flat_r - in_per_m * (height - z)) | measured | IMG_2052 + stills (recon's shell fit) | review/recon/walls/shell.json (7 Dec 2026): 4.136 +- 0.017 m at z 6.2 with a free centre, 4.143 on the upright; the faces lean in 3.17 +- 0.48 cm/m. Flat normals stay at octagon.rotation_deg + 45 k (walk headings put on map north, +2.65 deg). Single patches scatter +- 4 cm. |
| `octagon.board_thickness` | 0.024 | m | estimated | IMG_2052 + stills (recon's shell fit) | Inside face to outside face of the wall boards (outer readings against inner ones, 4.0 +- 2.3 cm; the 2.4 cm board of recon's shell.json). |
| `octagon.post_line` | z: 6.2, corner_r: 4.278, in_per_m: 0.0351 | m (corner radius of the corner-post centres = corner_r - in_per_m * (height - z)) | measured | IMG_2052 (recon's post fit) | review/recon/walls/shell.json (7 Dec 2026): post centres 4.26 +- 0.027 m at z 6.2 free, 4.278 on the upright; the posts lean in 3.5 +- 0.4 cm/m. |
| `octagon.post_section` | [0.36, 0.325] | m [across the corner, in depth] | measured | IMG_2052 (recon's posts.py) | local/recon/2052-door-drive/posts/posts.json (7 Dec 2026): the north-east, east and south-east posts read 0.356 m wide (+- 1 cm); depth 0.316 m (+- 10 cm). |
| `octagon.post_face_offset` | NE: 0.056, E: 0.002, SE: -0.052 | m (that corner post's inside face beyond the post line's, outwards) | measured | IMG_2052 (recon's posts.py) | Inside faces measured post by post (posts.json, re-read with truemetres 5ec8f73): 4.171 (NE), 4.118 (E) and 4.063 (SE) m from the axis at z 6.18, against 4.116 m for the line. |
| `octagon.base_top_z` | 7.1 | m | record | records | The timber base (onderbouw) rises to the stage. |
| `octagon.stage_z` | 7.1 | m | record | Molendatabase (stellinghoogte 7.10 m) | Record. AHN shows the deck surface at 7.16-7.24 m above ground, which agrees within 0.1 m. |
| `octagon.weeg_top_z` | 8.195 | m | measured | footage | The boarded mint weeg above the 7.10 m stage deck: 16 cm tarred plinth (7.10..7.264 m), 4 clapboards at ~22.5 cm pitch (seams near 7.50, 7.71 and 7.96 m), up to the eave roll's inner edge. 7 Dec 2026: the eave's lower edge measured at 8.23 +- 0.04 m in true metres (blender/measured/body-profile.json), so the wall closes at 8.195 m behind the roll (was 8.17 m, read on the pre-gate cameras). |
| `octagon.weeg_corner_r` | 4.487 | m (corner radius of the clapboards' lower edges at the stage deck) | measured | derived (octagon.board_face + board_thickness + 8 mm lip) | KEPT KEY (stage props, deck planks and tools read it). Derived from the leaning shell at z 7.10 m: flat 4.143 - 0.0324 x 0.9 + 0.024 + 0.008 = 4.146 m, corner 4.487 m (build_mill.py verifies it). The wall leans in above: take the face at a height from mill/shell.py, not from this key. |
| `octagon.thatch_profile` | 10 points (see the JSON) | m ([z, corner radius] of the thatch's outer surface) | measured | IMG_2052 stage walk (blender/measured/body-profile.json) | 7 Dec 2026, true metres: the south-west corner's silhouette against the sky in the upward stage frames, the dense faces of the two west flats and the eave edge (flat 4.49 +- 0.04 m at 8.23 m); median residual 0.6 cm, p90 2.2 cm. Converted from raw v4 as points (the upright stands 5.5 cm east of v4's origin, which adds ~4 cm to a south-west corner radius). Above 14.31 m nothing is measured: runs to 2.70 m at the curb (16.05 m). The 9.2 m point keeps the netted eave band's height. |
| `octagon.frame_top_corner_r` | 2.45 | m (corner radius of the timber octagon at the curb) | estimated | footage + commons | Corner radius of the timber octagon posts at the curb (16.05 m), ~0.25 m inside the measured 2.70 m thatch outer corner; RCE 1960 rebuild photos (20365656/20369713) confirm slender upper frame with curved lathing skirt at the bottom. |
| `octagon.thatch_thickness` | 0.35 | m | estimated | estimated | KEPT KEY. Reed thatch near the top of the body. The build no longer uses it: the thatch's inner skin is the straight timber octagon (octagon.weeg_corner_r -> octagon.frame_top_corner_r), so the thatch is thicker at the flared skirt. |

## The stage

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `stage.outer_corner_r` | 8.25 | m | measured | footage + ahn | Outer corner radius of the octagonal stage: 8.25 m matches the outer stage railing corners in camera-matched IMG_2058 and IMG_2068 (AHN/3D BAG reach 7.1-8.7 m). |
| `stage.deck_thickness` | 0.1 | m | estimated | estimated | Planks on joists (chevron deck, IMG_2058). |
| `stage.rail_height` | 0.75 | m | measured | footage | Release-11 measurement across 3 stage cameras (st-2040-deck-e -17.5 cm, 2051-f195 -11..-18 cm, 2042-f93 -5..-13 cm vs old 0.90 m): white top handrail sits ~0.75 m above the 7.10 m deck (~0.62x the 1.20 m mint weeg wall, level with stage-gate-se top rail). |
| `stage.rail_cant_out` | 0.27 | m (horizontal flat-normal outward splay from deck-rim post foot to handrail top) | measured | footage | Release-11 Dutch outward-canted stage railing measured on st-2040-deck-e (+14.4 cm extra outward at near post), 2042-f93 (+12.9 cm), and 2051-f195 (+4..7 cm) relative to R10's 11.4 cm (7.8 deg) splay: ~27 cm flat-normal outward splay over ~0.68 m post rise (~21.6 deg from vertical), placing handrail corners at ~8.397 m radius. |
| `stage.post_section` | 0.2 | m | estimated | footage | IMG_2058: green posts under the stage. |
| `stage.door_bearing_deg` | 290.4 | deg from north | measured | footage + commons | WNW Flat 2 (290.4 deg) visitor stage door confirmed from IMG_2052 (t=21-31 s), IMG_2051, IMG_2058 and IMG_2065/2068 (review/bake/r7_stage_door_evidence.png). Second closed stage door sits on SSW Flat 4 (200.4 deg) below the upper thatch window. |
| `stage.hook_count` | 16 | count | estimated | footage + commons | Iron winding hooks (kruihaken/krammen) recessed in the octagonal stage deck over radial beams (IMG_2042 and Commons kruireep.jpg): 8 corner beams + 8 mid-flat beams = 16 hook positions every 22.5 deg (plus 8 red corner mooring rings on the weeg, Commons weeg.jpg). |

## Floors

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `floors.rel_stage` | floor-1: -1.88, floor-2: 1.6, floor-3: 5.1 | m (top of planks relative to octagon.stage_z) | measured | footage | Final Release-11 Datum A (review/track-2052/vertical-stack.json; stage 7.10 m independently confirmed by non-octagon 3D BAG + AHN exterior solves: ext-2068 7.14 +- 0.02 m, 2065 6.90 +- 0.12 m). Closure residual: raw interior sum 0.40 (ext->fl0) + 4.62 (fl0->fl1, 21 equal rises on stair-0-1-down) + 1.75 (fl1->stage) = 6.77 +- 0.14 m vs stage 7.10 +- 0.07 m -> +0.33 +- 0.16 m (2.09 sigma), split by inverse-variance WLS keeping stage=7.10 m locked: ext->fl0 +0.10 m (floor-0 = +0.50 m), fl0->fl1 +0.17 m (incl. 2053 -1.7% scale +0.08 m -> floor-1 = 5.29 m, hatch slab 25 cm to 5.04 m, main beams 38 cm to 4.91 m; direct 4K IMG_2052 section 0.39 +- 0.03 m -> moerbalk soffit 4.90 +- 0.03 m), fl1->stage +0.06 m (-1.81 m below stage). Upper floors: floor-2 = stage + 1.60 m (8.70 m, beams 8.34 m), floor-3 = stage + 5.10 m (12.20 m, confirmed by cap-anchored c-bovenwiel 12.03 +- 0.15 m & thatch windows 3/7). Estimated floor-4 removed in Release 11: Commons cap-anchored c-vangbalk at z=14.10 m looks straight up unobstructed to the curb, so the tower is open from floor-3 (12.20 m) to the cap. Stage-relative so any future octagon.stage_z shift carries the interior stack automatically. 7 Dec 2026: floor-1 moved to stage - 1.88 m (5.22 +- 0.03 m): recon measured it twice independently in true metres, the joined drive walk at 5.225 and the stage walk alone at 5.19 (review/recon/drop/floor1-true.png). |
| `floors.z` | floor-0: 0.76, floor-1: 5.22, floor-2: 8.7, floor-3: 12.2, cap-floor: 16.05 | m (top of the planks) | measured | footage + records | KEPT KEY (readers use it). Release-11 Datum A (exterior grass yard = 0.00 m): floor-0 = +0.76 m (R13, recon 7 Dec: the same window in still IMG_2068 and walk 2, +-0.04 m; walk 1's cam wheel seen by walk 2 agrees, +-0.11; review/recon/ground/floor0.png); floor-1..3 are derived from octagon.stage_z (7.10 m) + floors.rel_stage (-1.88, +1.60, +5.10 -> 5.22, 8.70, 12.20); floor-4 removed (open from floor-3 to cap per c-vangbalk at 14.10 m); cap-floor = cap.curb_z (16.05 m, locked). build_mill.py verifies exact consistency against octagon.stage_z + floors.rel_stage. |
| `floors.thickness` | 0.08 | m | estimated | estimated | Planks on joists. |
| `floors.beam_section` | [0.28, 0.32] | m (width, height) | estimated | commons | Commons 'onderbouw gebint' / 'achtkantstijl': main beams about a hand-span and a half. |

## The Red Room

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `red_room.walls` | [3.38, 3.1, 2.8] | m (x size, y size, height) around the n pair's bed | measured | operator + footage | Timber-boarded interior room enclosing the north ochre pair (docs/decisions.md#the-ground-floor-swap), measured by overlay on Layout-B frames (gf-2053-runners-ne, gf-2053-rr-corridor, gf-2053-verfwaren, 2036-f57, rr_t11.5, gf-2053-kap-fence/machine): SSE wall at -1.58 m from spindle-n, closing north to Flat 1 (+1.80 m), ENE wall at -1.64 m (outer corner locked on runners-ne & 2036-f57), WSW wall at +1.46 m (locked behind stamperpotten). |

## The runner pairs

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `pairs.room` | n: red-room, s: open | which pair is where | measured | footage | Settled by evidence (docs/decisions.md#the-ground-floor-swap, review/engine/ns-check/verdict.jpg): the OPEN chalk pair is SOUTH under spindle-s (156.4 deg, 1.80 m stones, 2018 renewed hardstone bed); the RED ROOM is NORTH under spindle-n (336.4 deg, 1.60 m ochre stones). Confirmed by free 2D resection on IMG_2053 t54.5 (1-3 deg fit vs 28-29 deg miss) and the two-stair anchor (DOWN stair at N wall beside Red Room's diamond-window door). |

## The cap

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `cap.curb_z` | 16.05 | m | measured | footage | Measured from the red-and-white curb ring (kruivloer) in three camera-matched photos: IMG_2058 (v=1030 -> 16.10 m), IMG_2068 (v=995 -> 16.15 m), IMG_2065 (v=1215 -> 16.15 m), minus ~0.10 m ring height; +-0.10 m. |
| `cap.top_z` | 19.35 | m | measured | ahn + footage | Front cap gable peak above the poll end: AHN DSM 19.3-19.4 m and camera-matched IMG_2068 (v=710 -> 19.35 m). The ridge slopes gently down toward the rear (about 18.80 m at the tail end, IMG_2058 and RCE 20365656). |
| `cap.radius` | 3.05 | m | measured | footage | Cap eaves half-width measured across IMG_2068 (470 px at 76.1 px/m -> 6.18 m wide, 3.09 m half-width) and IMG_2058 (~3.0 m); boat-shaped Zaanse hull narrows smoothly to the ridge. |
| `cap.eaves_z` | 16.55 | m | measured | footage | Measured from the cap thatch eaves in camera-matched IMG_2058 (v=980 -> 16.60 m), IMG_2068 (v=955 -> 16.65 m) and IMG_2065; +-0.10 m. |
| `cap.ridge_half_length` | 1.85 | m | measured | footage + commons | Cap ridge runs from front gable (+1.9 m) to rounded rear slope (-1.7 m), measured from IMG_2065 and RCE 1960 skeleton (20365656). |
| `cap.rest_yaw_deg` | 0 | deg | record | docs/contract.md | Contract convention: at yaw 0 the sails face +X (east). Note: the Zaan is west of the mill, not east. |
| `cap.rear_top_z` | 18.45 | m | measured | footage + commons | Rear end of the cap ridge slopes ~0.90 m lower than the front peak (19.35 m), matched directly to IMG_2058 rear wireframe overlay and RCE 1960 rebuild profile (20365656). |
| `cap.curb_block_radius` | 2.52 | m | measured | footage | Radial distance from the octagon axis to the centre of the 24 greased oak curb blocks (neuten) under the cap, centred on the curb ring inside the camera-matched 2.70 m octagon top corner radius (octagon.thatch_profile[5]). |

## Tail

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `tail.foot` | [-6.22, 8.68] | m (horizontal x at cap yaw 0, z) of the tail beam's foot at the winding wheel | measured | footage | Measured on 4K IMG_2058 (rim-ellipse RMS 4.9 px radial vs 100.4 px tangential), IMG_2042 f93, and IMG_2045 with De Kat's true RADIAL winding-wheel axle (-X_cap, wheel disk in tangential-vertical plane at x=-6.80 m): at (-6.22, 8.68) the 2.60 m wheel + 0.165 m white spaken handles clear the 7.10 m stage deck (+11.5 cm) and outer railing (+37 cm across all 360 deg cap yaw). |
| `tail.section` | [0.3, 0.36] | m | estimated | commons | Commons 'staartbalk'. |
| `tail.struts` | 4 | count | measured | footage | IMG_2058: two struts each side from the cap's sides to the tail's foot (plus the tail beam). |
| `tail.lange_spruit_span` | 9.6 | m | measured | footage | Full width of the front cross-beam (lange spruit) protruding from the cap sides: 9.55 m in IMG_2058 (1020 px) and 9.68 m in IMG_2068 (765 px); +-0.15 m. |
| `tail.korte_spruit_span` | 5.4 | m | measured | footage + commons | Full width of the rear cross-beam (korte spruit) across the tail dormer, measured from IMG_2058 and Commons achterkeuvelens staart kap. |

## Winding wheel

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `winding_wheel.diameter` | 2.6 | m | measured | footage | Measured from the red outer rim in camera-matched IMG_2058 (350 px at 132 px/m -> 2.64 m, rounded to 2.60 m; +-0.08 m). |
| `winding_wheel.spokes` | 24 | count | measured | footage | Counted directly on 4K IMG_2058.jpeg: 24 radial spokes every 15 deg (12 alternating spokes carry white-painted protruding handle tips, spaken, every 30 deg; 7 visible in the upper 180 deg above the stage rail). |
| `winding_wheel.drum_radius` | 0.14 | m | measured | footage | Radius of the wooden windlass drum (kruias) plus coiled kruireep rope passing through the tail beam, measured from IMG_2042 against the 0.30 m tail beam width (~0.24 m bare drum, ~0.28 m over rope -> 0.14 m effective radius). |

## Windshaft

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `windshaft.tilt_deg` | 13 | deg | measured | footage + commons | 3-camera optimization of the sail plane across IMG_2058, IMG_2065, and IMG_2068 gives a clean minimum at 13.0 deg (RMS 20.0 px vs 21.4 at 12 deg, 29.1 at 10 deg, 20.9 at 14 deg), consistent with bare poll end in RCE 1960 photo 20365656; leaves 0.53 m tip clearance above the 7.10 m stage. |
| `windshaft.z_at_axis` | 17.28 | m | measured | footage + records | Calibrated against poll end center in IMG_2068 (v=818 -> z_hub ~18.24 m at hub_x=4.2 m, tilt=12 deg) and IMG_2065; keeps brake wheel top (19.03 m) inside the 19.35 m cap peak and wallower (16.02 m) right at the 16.05 m curb. |
| `windshaft.hub_x` | 4.2 | m (horizontal, from the axis to the stocks) | measured | footage | 3-camera optimization of hub and sail tips across IMG_2058, IMG_2065, and IMG_2068 minimizes residual at hub_x = 4.20 m (z_hub = 18.25 m at tilt 13 deg, z_at_axis 17.28 m). |
| `windshaft.rear_x` | -2.55 | m (horizontal) | estimated | estimated | The tail bearing (pentegel, Commons photo) sits on the cap's rear beam just inside the cap. |
| `windshaft.diameter` | 0.42 | m | estimated | estimated | Cast-iron windshaft (Kon. Ned. Grofsmederij 1909): neck about 0.4 m, poll end larger. |
| `windshaft.poll_end` | [0.85, 1.05] | m (diameter, length) | estimated | commons + footage | The cast-iron poll end (askop) carrying both stocks, IMG_2051. |

## Sails

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `sails.span` | 21.8 | m | record | Molendatabase (2024 stocks, Vaags 640/641) | Record: 21.80 m (2024); the 2012 stocks were 21.76 m. |
| `sails.stock_gap` | 0.5 | m (along the shaft, between the two stocks) | estimated | estimated | Inner and outer stocks cross through the poll end one behind the other. |
| `sails.stock_section_hub` | [0.36, 0.42] | m | estimated | estimated | Steel stocks, box section at the poll end. |
| `sails.stock_section_tip` | [0.16, 0.2] | m | estimated | estimated | Tapered to the tip. |
| `sails.lattice_start_r` | 2 | m from the hub | measured | footage | Innermost sail bar measured from hub center on IMG_2068 (151 px on TR, 158 px on TL at ~77 px/m -> 2.00 m); +-0.08 m. |
| `sails.lattice_end_r` | 10.75 | m from the hub | measured | footage | Outermost sail bar measured on IMG_2068, ~0.15 m short of the 10.90 m stock tip. |
| `sails.leading_width` | 0.36 | m | measured | footage | Measured perpendicular to the stock on face-on IMG_2068 (measure_2068_sails, ~27 px at 76.1 px/m -> 0.36 m, including white windbord trim); +-0.04 m. |
| `sails.trailing_width` | 1.7 | m | measured | footage | Measured perpendicular to the stock on face-on IMG_2068 (~130 px at 76.1 px/m -> 1.70 m; total chord 2.06 m); +-0.06 m. |
| `sails.bar_pitch` | 0.35 | m | measured | footage | Counted 26 cross-bars (heklatten, 25 bays) along the 8.75 m lattice (2.00 to 10.75 m) on full-res 4K frames of IMG_2051 (sail #2 and top sail) and IMG_2039 (sail #3/#4): 8.75 / 25 = 0.35 m. |
| `sails.twist_deg` | [22, 3] | deg (at lattice start, at tip) | measured | footage | Measured edge-on weathering (zeeg) of the upper sail in 4K frame IMG_2039 (t=9.5 s): inner bars angled ~22 deg to the rotation plane, flattening to ~2-3 deg at the outer tip; +-2 deg. |

## Gearing (all wheels)

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `gears.pitch_cap` | 0.14 | m (cog pitch on the pitch circle) | estimated | estimated | Brake wheel 65 + wallower 32 (record counts). 0.14 m gives a 2.90 m brake wheel, the largest that fits the measured cap with the shaft height above. |
| `gears.pitch_stone` | 0.12 | m | estimated | commons | Constrained by the base: both 80-cog stone wheels and the 15-stave lantern must fit inside the base octagon (3.94 m to the flats). 0.12 m gives 3.06 m stone wheels whose cogs reach 3.38 m from the axis and a 0.57 m lantern (0.89 m over its discs), consistent with Commons 'schijfloop onderbonkelaar steenwielen'. |
| `gears.pitch_kap` | 0.135 | m | measured | IMG_2052 certified drive-floor track (6ffa5b3) | Lower wallower 21 + cam wheel 47 (record). Certified IMG_2052 drive-floor measurements (review/track-2052/drive-floor-measurements.json): 0.135 m closes the 21:47 mesh at Rlw=0.451 m, Rcw=1.010 m (R_tip=1.052 m vs measured 1.05 +- 0.03 m). |
| `gears.cog_thickness_frac` | [0.44, 0.24] | fraction of pitch (root, tip) | estimated | commons | Wooden cogs taper to their tips (IMG_2056, Commons close-ups). |
| `gears.cog_height_frac` | 0.62 | fraction of pitch (radial working length, centred on the pitch circle) | estimated | estimated | About 0.3 pitch each side of the pitch circle. |
| `gears.kap_cog_thickness_frac` | [0.4, 0.2] | fraction of pitch (root, tip) | estimated | estimated | Slightly slimmer cogs for the face-wheel pair, for the same reason. |

## Brake wheel

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `brake_wheel.face_width` | 0.2 | m (cog breadth across the rim) | estimated | estimated | Wooden face cogs (kammen) on the rear face. |
| `brake_wheel.rim` | [0.3, 0.24] | m (radial depth, axial thickness) | estimated | commons | Commons 'bovenwiel bovenbonkelaar': a deep built-up rim (velg). |
| `brake_wheel.arms` | 4 | count (2 pairs crossing) | measured | commons | Commons 'bovenwiel bovenbonkelaar (1)': two pairs of arms (kruisarmen) through the shaft. |

## Brake

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `brake.blocks` | 3 | count | record | Molendatabase (stutvang, 3 vangstukken) | Record. |
| `brake.block_section` | [0.5, 0.2] | m (width, thickness) | record | operator (willow hoop 50 x 20 cm, ~4 m) | Record 50 x 20 cm; the ~4 m length is split over the 3 blocks round the upper half of the rim. |

## Wallower

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `wallower.disc` | [0.22, 0.18] | m (rim depth inside the cogs, thickness) | estimated | commons | Commons 'bovenwiel bovenbonkelaar'. |

## Upright shaft

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `upright_shaft.section` | 0.44 | m (across flats, octagonal) | estimated | commons | Commons 'schijfloop onderbonkelaar steenwielen': an eight-sided oak shaft about a hand-span and a half. |
| `upright_shaft.foot_above_floor` | 0.27 | m (iron step bearing above floor-1 top) | estimated | IMG_2052 certified drive-floor track (6ffa5b3) | Certified IMG_2052 f1972 (review/track-2052/drive-floor-measurements.json): iron step bearing sits 0.20 +- 0.03 m above floor-1 top on the spoorbalk crossbeam. 7 Dec 2026: floor-1 dropped 7 cm and the drive stays at its heights (the review, 11:3x) until the whole drive group is re-measured, so the bearing now stands 0.27 m above the floor. |
| `upright_shaft.foot_z` | 5.49 | m | measured | derived | KEPT KEY (readers use it). Derived: floor-1 (5.22 m) + upright_shaft.foot_above_floor (0.27 m); build_mill.py verifies exact match. |

## Lantern

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `lantern.above_floor` | 2.21 | m (mid-height of the staves above floor-1 top) | estimated | IMG_2037 + IMG_2052 + Commons | Measured from IMG_2037 perspective fit and confirmed on IMG_2052 connected/0 (vertical-stack.json): places stone-wheel-n top rim at 7.55 m (+0.45 m above stage deck 7.10 m) and stone-wheel-s top at 7.71 m, clearing lower-wallower by +26 cm. 7 Dec 2026: floor-1 dropped 7 cm and the drive stays at its heights (the review, 11:3x) until the whole drive group is re-measured: +0.07 m above the floor. |
| `lantern.z` | 7.43 | m (mid-height of the staves) | measured | derived | KEPT KEY (readers use it). Derived: floor-1 (5.22 m) + lantern.above_floor (2.21 m); build_mill.py verifies exact match. |
| `lantern.stave` | [0.065, 0.44] | m (diameter, length between discs) | measured | IMG_2037 + Commons | 15 iron staves (record) between iron-hooped wooden discs; stave span measured on IMG_2037. |
| `lantern.disc` | [0.14, 0.1] | m (overhang outside the staves, thickness) | measured | IMG_2037 + Commons | Iron-hooped lantern disc overhang (outer r ~0.43 m) and thickness measured on IMG_2037. |

## Stone wheels

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `stone_wheel.face_width` | 0.16 | m (cog depth, vertical) | measured | IMG_2037 + Commons | Measured on IMG_2037; both staggered stone wheels mesh cleanly inside the 0.44 m lantern staves with 6 cm disc clearance. |
| `stone_wheel.rim` | [0.3, 0.2] | m (radial depth, thickness) | measured | IMG_2037 + Commons | Radial rim depth and thickness measured from IMG_2037 and Commons 'De Kat, Zaandam inside.jpg'. |
| `stone_wheel.z_offset` | n: -0.08, s: 0.08 | m (vertical offset of each stone wheel relative to lantern.z) | measured | IMG_2037 + Commons | Settled by evidence (docs/decisions.md#the-interior-layout, IMG_2037 & Commons 'De Kat, Zaandam inside.jpg'): south stone wheel (Red Room pair, yellow+grey spindle wrap) meshes in the upper half of the lantern staves (5.92 m, +0.08 m) and north stone wheel (open chalk pair) in the lower half (5.76 m, -0.08 m). |
| `stone_wheel.arms` | 4 | count | measured | commons | Commons 'schijfloop onderbonkelaar steenwielen (1)': two pairs of crossing arms. |

## Stone spindles

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `spindles.bearing_deg` | n: 336.4, s: 156.4 | deg from north (direction from the upright shaft to each spindle) | estimated | estimated | The two stone wheels mesh on opposite sides of the lantern (Commons). Laid along the shed's long axis; which pair is north or south is open. |
| `spindles.z_range` | [0.77, 9.11] | m | measured | Molendatabase (steenspil 7.5 m, 2018) | Wood shaft length 7.50 m (record) from bed stone top (1.56 m) to wervelbalk bearing on floor-2 (8.70 m -> 1.56 + 7.50 = 9.06 m). Model spindle mesh spans [floor-0 + 0.01, floor-2 + 0.41] = [0.77, 9.11] m through the bed pedestal eye and floor-2 wervelbalk yoke. |
| `spindles.section` | 0.37 | m (square) | measured | footage | IMG_2052 v4 cameras (which read 0.973 of true): dense stereo of the north spindle's faces above its hood (face pairs 0.360 / 0.368) and a silhouette fit of the south hood's top hem, tight on the timber (0.354) -> 0.374 north / 0.364 south, +-0.01. The north is chamfered below its clamp (~8 cm per face; build_mill.py). |

## Bed stones

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `beds.diameter` | 2.46 | m | record | Molendatabase (south bed renewed 2018: hardstone, 246 cm, 67 cm, 9 t) | Record for the south bed; the north bed is assumed the same. |
| `beds.thickness` | 0.67 | m | record | Molendatabase | Record. |
| `beds.above_floor` | 0.8 | m (bed surface above floor-0 planks) | measured | footage | Pinhole measurement on 4K frame IMG_2036 (t=2.0 s) scaled by the 2.46 m bed diameter (302 px/m) and cross-checked against adult visitor (~1.8 m) beside the bed: cylindrical pedestal puts bed surface 0.80 +- 0.05 m above floor-0. |
| `beds.top_z` | 1.56 | m | measured | derived | KEPT KEY (readers use it). Derived: floor-0 (0.76 m) + beds.above_floor (0.80 m); build_mill.py verifies exact match. |
| `beds.curb` | [0.14, 0.16] | m (thickness, height above the bed) | measured | footage + commons | Measured on IMG_2036: chalk-dusted wooden rim stands ~0.16 m above the bed surface (~0.96 m above ground floor, waist height beside visitor). |

## Runners

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `runners.s` | diameter: 1.8, width: 0.45, track_radii: [0.52, 0.78] | m | measured | footage + records | Open chalk pair (pairs.room = open, SOUTH under spindle-s, docs/decisions.md#the-ground-floor-swap). Measured on IMG_2036 against the 2.46 m bed stone (~1.75-1.85 m diameter) and reconciled with De Kat's own ground-floor plaque in IMG_2036 ("These stones, each weighing 3000 kg, are used to grind chalk"; folder's 5-7 t is the pair combined). Granite at 2.7 t/m3: 1.80 m x 0.45 m = 3,090 kg each. |
| `runners.n` | diameter: 1.6, width: 0.38, track_radii: [0.48, 0.72] | m | estimated | footage + records | Red Room pigment pair (pairs.room = red-room, NORTH under spindle-n, docs/decisions.md#the-ground-floor-swap): De Kat's ground-floor plaque (IMG_2036) calls them "the small pair of stones in an enclosed space". Scaled down from the measured 1.80 m chalk pair (~2,060 kg each). |

## Runner frames

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `runner_frame.height` | 0.45 | m (frame beams above the runners' axle) | estimated | commons | Commons 'kantstenen steenoor': the eye and frame round the spindle. |

## Sweeps

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `sweeps.count` | 2 | count per pair | estimated | commons | Commons 'kantstenen strijkers' (1)-(6): an inner and an outer sweep trailing each pair. |

## Lower wallower

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `lower_wallower.disc` | [0.24, 0.18] | m (rim depth, thickness) | measured | IMG_2037 + Commons | Broad iron-banded lower wallower disc radial depth and thickness measured on IMG_2037. |
| `lower_wallower.cog_breadth` | 0.1 | m (radial breadth of its face cogs = the cam wheel's cog width) | estimated | estimated | A small face wheel (21 cogs, 0.94 m) meshing with a big spur wheel only clears with narrow cogs: wider cogs drift out of step across their breadth (found by blender/check_mesh.py). |
| `lower_wallower.z` | 6.5798 | m (pitch plane of its downward face cogs) | measured | derived | KEPT KEY (readers use it). Derived, not set: floor-1 (5.22) + camshaft.axis_above_floor (0.35) + the cam wheel's pitch radius (47 cogs at gears.pitch_kap 0.135 = 1.0098 m); build_mill.py refuses to run if this value is out of date. |

## Camshaft

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `camshaft.bearing_deg` | 246.4 | deg from north (direction the camshaft runs out from the upright shaft) | measured | footage + commons | Republished IMG_2052 drive-floor track with settled octagon-wall yaw refinement (+2.92 deg CCW, d122ab2): camshaft measures 245.2 +- 1.5 deg, within 1.2 deg of the nominal 246.4 deg perpendicular to the runner-stone/shed axis (held at 246.4 deg). |
| `camshaft.length` | [0.36, 3.65] | m (radial start, end from the upright axis) | measured | IMG_2052 certified drive-floor track (6ffa5b3) | Starts outside the octagonal upright shaft (foot at z = 3.90 m) and runs to the west wall bearing inside the base wall. |
| `camshaft.diameter` | 0.5 | m | estimated | commons | Commons 'wentelas': a thick round oak shaft with iron hoops. |
| `camshaft.axis_above_floor` | 0.35 | m (camshaft axis above the drive floor) | estimated | IMG_2052 certified drive-floor track (6ffa5b3) | Certified IMG_2052 drive-floor track (review/track-2052/drive-floor-measurements.json): camshaft axis z = 3.98 +- 0.03 m (0.28 m above floor-1 at 3.70 m). 7 Dec 2026: floor-1 dropped 7 cm and the drive stays at its heights (the review, 11:3x) until the whole drive group is re-measured: +0.07 m above the floor. |

## Cam wheel

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `cam_wheel.rim` | [0.17, 0.2] | m (radial depth, thickness) | measured | IMG_2052 certified drive-floor track (d122ab2) | Republished IMG_2052 drive-floor measurements (d122ab2, review/track-2052/drive-floor-measurements.json): R_rim_inner = 0.78 m, R_tip = 1.05 m, east cog face s = 0.511 m, mid s = 0.610 m, west rim face s = 0.709 m. |

## Chopping tub (kapperij)

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `kapperij.chisels` | 4 | count | measured | commons | Commons 'Molen De Kat, kapperij': four chisel blades over the tub. (Open question; the research asked for a count.) |
| `kapperij.cams_per_rev` | 2 | lifts per camshaft turn, per chisel | estimated | estimated | Typical for stampers driven by a wentelas; to count from Commons 'wentelas stampers (1)'. |
| `kapperij.lift` | 0.4 | m | estimated | estimated | Chisel drop height; to measure. |
| `kapperij.chisel_radial` | [2.71, 2.93, 3.15, 3.37] | m (along the camshaft from the upright axis) | measured | commons + footage | Measured from dead-on frontal Commons 'Molen De Kat, kapperij.jpg' (0.22 m pitch, 0.66 m span) and refined against certified IMG_2053 frames f1226/f1485/f1629 + 2053/points.ply: centred at r = 3.04 m inside the 1.02 m tub. |
| `kapperij.stamper_section` | [0.13, 0.17] | m | measured | commons | Measured from Commons 'Molen De Kat, kapperij.jpg' (stem width 108/184.7 = 0.585 of chisel pitch -> 0.13 m) and 'wentelas.jpg'. |
| `kapperij.stamper_offset` | 0.78 | m (sideways from the camshaft axis, on the side where the cams rise) | measured | footage | Measured on certified IMG_2053 ground-floor tub/kapperij-frame/chisels (d0488b8, 2.5 cm tub PASS) expressed in the 246.4 deg camshaft frame (d122ab2); stays +95 mm clear of cam tip reach r_cam=0.60 m with 15.3 cm radial pickup. |
| `kapperij.tub` | [1.02, 0.58, 0.19] | m (top rim diameter, stave height, base height above floor) | measured | commons + footage | Measured against certified IMG_2053 frames f1226/f1239/f1485/f1521/f1629 and 2053/points.ply (rim top cliff z=0.77-0.78 m, front stave arc s=0.19 m at centre r=3.04, s=0.70 -> 1.02 m outer rim dia, 0.58 m staves above 0.19 m ratchet ring). |
| `kapperij.chisel_mass` | 400 | kg | record | operator | Record: each chisel 400 kg. |
| `kapperij.cam_radius` | 0.6 | m (cam tip from the camshaft axis) | estimated | estimated | Long lifting cams (heffers) on a 0.50 m shaft. With the 0.40 m lift, 0.60 m makes each chisel's lift window (41.8 deg of camshaft turn) shorter than the spacing between the four chisels (45 deg), so the chisels lift one after another. |
| `kapperij.lift_share` | 0.2323 | share of each cam period spent lifting | estimated | derived | Computed by build_mill.py from the cam geometry: acos(tappet offset / cam radius) / (360 / cams_per_rev) = 41.8 / 180 = 0.232. Written to each chisel's glTF extras (lift_share). |
| `kapperij.ratchet_teeth` | 32 | count | measured | commons + footage | Counted ~18 sawtooth wooden teeth around the visible ~200 deg front arc of the chopping tub base ring in Commons Molen De Kat, kapperij.jpg and IMG_2053 -> 32 teeth full circle. |

## Other

| Key | Value | Unit | Confidence | Source | Method |
|---|---|---|---|---|---|
| `stamperpotten.pots` | 2 | count | measured | commons | Two recessed circular mortar pots with two heavy vertical pestle stampers beside the chopping tub, measured from Commons kantstenen stampers stamperpotten.jpg and wentelas stampers (1).jpg. |
| `stamperpotten.radial` | [1.8, 2.04] | m (along the camshaft from the upright axis) | measured | commons + footage | Measured on certified IMG_2053 f1226/f1485/f1521/f1671 + 2053/points.ply (r=1.70..2.36 m) and cross-checked on IMG_2052 drive-points.ply pestle stems (r=1.59..2.11 m); clears the east kapperij cheek post at r=2.23 m. |
| `stamperpotten.bench` | [0.54, 0.48, 0.78] | m (length along camshaft, depth, mortar block top height) | measured | commons + footage | Measured on certified IMG_2053 f1226/f1485/f1521/f1671 + 2053/points.ply: timber mortar block (stamperblok, z_top=0.78 m) with two recessed mortar pots under the pestles and front catch trough (bak, s=0.19..0.36 m, z=0.52..0.74 m). |
