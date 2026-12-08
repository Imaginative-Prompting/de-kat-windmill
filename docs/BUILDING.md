# Building it from source

Git holds the code, the measurements (`blender/dimensions.json`), the drive train (`spec/drive.json`), the material
cards, the city and every manifest. The media is a separate download: the packed model, the baked light, the skies and
the textures. `npm run media` fetches it, and this page says how each part of it is rebuilt and what each step needs.

Some steps run from a clone. Others need the footage the mill was measured from, which is not published (see
[decisions.md](decisions.md#the-source-footage)). Each step below says which.

## What you need

| Tool | Version | For |
|---|---|---|
| Node.js | 24 or newer | the app, its tests and the tools in `app/tools/` and `tools/` (TypeScript runs through Node's type stripping) |
| Python | 3.12 or newer | the Python tools: `python3 -m venv local/venv && local/venv/bin/pip install -r requirements.txt` |
| Blender | 5.2 (`blender` on the PATH) | the model, its checks and the bake. Scripts under `blender/` run in Blender's own Python |
| Basis Universal | `basisu` 2.x on the PATH | encoding and checking the KTX2 textures and lightmaps |
| Playwright's browsers | `cd app && npm run browsers` | the browser checks, the visible set and the opening packets (Chrome for Testing and WebKit) |
| The measuring tools' extras | `local/venv/bin/pip install -r requirements-recon.txt`, then `tools/track/setup-vendor.sh` | COLMAP, LightGlue and hloc. Read SuperPoint's license first ([LICENSES-AUDIT.md](LICENSES-AUDIT.md)) |

## The chain

```
blender/dimensions.json, spec/  ── blender/build_mill.py ──────────────▶ blender/out/mill-grey.glb ── npm run assets ──▶ app/public/models/
                                └─ blender/build_mill.py --materials pbr ▶ blender/out/mill.glb ── blender/bake/ ──▶ app/public/bake/<area>/
assets/materials/ (cards + source PNGs) ── tools/materials/ ───────────▶ app/public/textures/, textures-phone/, textures-preview/
Poly Haven skies (CC0) ── blender/props/build_lighting.py ─────────────▶ app/public/env/hdri/
OpenStreetMap, 3DBAG, AHN ── tools/city/ ──────────────────────────────▶ app/public/city/   (tracked)
a built app ── app/tools/visible-set.mjs ──────────────────────────────▶ app/public/models/mill-grey.visible.json
app/public ── tools/media/pack.mjs ────────────────────────────────────▶ the media archive and media/manifest.json
```

## 1. Run the app (runs from a clone)

```sh
cd app
npm ci
npm run browsers   # once: Playwright's Chrome for Testing and WebKit
npm run media      # the archive media/manifest.json names, checked and unpacked into public/
                   #   (or an archive you already have: npm run media -- --from <file>)
npm run dev        # the asset step, then http://127.0.0.1:7470
npm run build      # dist/, then the opening packets (rendered in WebKit) and their compressed copies
```

## 2. The model (runs from a clone)

```sh
blender -b --factory-startup -P blender/build_mill.py -- --out blender/out/mill-grey.glb
python3 blender/check_glb.py blender/out/mill-grey.glb
blender -b --factory-startup -P blender/check_mesh.py -- blender/out/mill-grey.glb --connectivity --joinery --json review/check_mesh.json
(cd app && node tools/clash/check.mjs ../blender/out/mill-grey.glb --out ../review/clash --no-stills)
(cd app && npm run assets)
```

- **Inputs.** The model is generated from `blender/dimensions.json` and `spec/drive.json`; the frame, names, pivots
  and extras follow [contract.md](contract.md). `docs/dimensions.md` is generated from the JSON
  (`python3 blender/dims_to_md.py`; `--check` says whether it's current).
- **The asset step.** `npm run assets` packs the GLB into `app/public/models/` with `tools/pack/pack.mjs`, and the
  clash gate runs on the packed bytes. It then fits the twelve camera tracks to the new model.
- **All checks at once.** `tools/interior/gates.sh <checkout> <tag>` runs every check above in order and records each
  exit.
- **A changed model needs a new visible set** (step 6).

## 3. The textures (needs the footage for 39 of the 54 materials)

The material cards are tracked, with every source and its license: `assets/materials/<id>/material.json`, gathered
in `assets/materials/catalog.json`. The source library is not: its 2K PNG maps come to 1.7 GB.

- **What the cards come from.** 35 materials come partly or wholly from the footage. 15 come from CC0 downloads alone
  (Poly Haven, ambientCG). The last 4, inside the cap, are footage-based wood and reed maps re-colored to match
  Wikimedia Commons photographs ([LICENSES-AUDIT.md](LICENSES-AUDIT.md)).
- **No one-command rebuild.** The library was made one release at a time by the scripts in `tools/materials/`. Each
  script is named for the release or work package it belongs to, and each card's `wp` and `batch` fields name the one
  that made it. Most of them read the footage in `data/`.

Given a source library, the shipped tiers come from:

```sh
python3 tools/materials/build_phone_tier.py     # textures-phone/: the phone tier
python3 tools/materials/build_preview_tier.py   # textures-preview/: 128 px previews (the first thing a phone draws)
```

The 1K tier in `app/public/textures/` is written by the pass that builds each material. The 2K tier is built the same
way, but a build carries it only with `WINDMILL_SHIP_2K=1`.

Then clear what the published maps may not carry, and rebuild the surface relief, whose cells come from the normal maps:

```sh
python3 tools/materials/clear_regions.py --library assets/materials --public app/public --sheet review/cleared.png
python3 tools/materials/build_surface_relief.py
```

- **What is cleared.** The footage caught people and other people's pictures: passers-by in the skyline, and a
  screen showing a person, photographs, a painting, a tile picture, two logo signs, prints and a map on the mill's
  walls. Two captions written for a sign, rather than read from it, are cleared too.
  `assets/materials/cleared.json` lists each region and how it is cleared. A region becomes a plain surface in the
  color of the wall or backing around it, or, for a distant passer-by, is filled from its surroundings. No pixel of a
  region is kept.
- **Each map's own encoder.** The tool re-encodes every tier of the maps it changes with the settings that map's
  builder used. `--reproduce` proves this on an uncleared library: it encodes the tiers and compares them with
  `app/public`.

## 4. The baked light (runs from a clone with the media, except the source model)

```sh
blender -b --factory-startup -P blender/build_mill.py -- --materials pbr --out blender/out/mill.glb
blender -b --factory-startup -P blender/bake/bake_area.py -- --area whole-mill --glb blender/out/mill.glb --out app/public/bake/whole-mill
blender -b --factory-startup -P blender/bake/bake_area.py -- --area whole-mill --lamps-only --glb blender/out/mill.glb --out app/public/bake/whole-mill-lamps
python3 blender/bake/verify_bake.py --dir app/public/bake/whole-mill --source-glb blender/out/mill.glb
```

- **The source model.** The bake reads `mill.glb`, the model with its library materials. Building it
  (`--materials pbr`) needs the source library from step 3. The export carries no images, only the material names and
  UVs.
- **Without the source PNGs.** Given `mill.glb`, the bake fills each material from the source PNGs, or, when those are
  missing, from the downloaded 1K KTX2 maps (unpacked with `basisu`). Its lightmaps then come out close to the shipped
  ones, not identical.
- **Hardware.** Cycles with OpenImageDenoise. The bake asks for a Metal GPU (Apple silicon, minutes an area) and falls
  back to the CPU elsewhere, which is far slower.
- **Areas.** They are listed in `blender/bake/areas.json`, and the app ships `whole-mill` and its night lamps. The
  details are in `blender/bake/README.md`.
- **Optional review stills.** `--review-dir` renders stills camera-matched to the footage, so it needs the footage.

## 5. The skies (needs one photo of the footage)

`python3 blender/props/build_lighting.py` downloads two CC0 skies from Poly Haven. It writes the Blender and three.js
copies and `assets/env/lighting.json`, and samples the real sky's color from the photo
`data/capture-2026-11-30/IMG_2065.jpeg`. Without that photo it stops; the shipped skies are in the media.

## 6. The visible set (runs from a clone)

```sh
cd app
npm run build
node tools/visible-set.mjs dist --out public/models/mill-grey.visible.json
```

This is the part of the mill's inside that can be seen from the outdoor tracks, measured and then proved in WebKit at
the phone profile. The app skips drawing the rest outdoors. Rebuild it after any change to the model.

## 7. The city (runs from a clone, with a network)

```sh
python3 tools/city/fetch_city.py local/osm
python3 tools/city/build_city.py --raw local/osm --dims blender/dimensions.json --out app/public/city
```

The output is tracked (1.6 MB). It comes from OpenStreetMap (ODbL), 3DBAG (CC BY 4.0) and AHN (CC0); see
[LICENSES-AUDIT.md](LICENSES-AUDIT.md) and the NOTICE file.

## 8. The sound (needs the footage)

`tools/audio/prepare.py <analysis dir> app/public/audio` builds the sample bank from four measured windows of the
footage and four CC0 recordings from Freesound (`app/public/audio/SOURCES.md`). This release ships without the bank,
as the build it comes from did. The app runs silent and says so in its load report.

## 9. The measuring (needs the footage)

The camera solves, the walk registration, the reconstruction and the projections all read the footage in `data/` and
their working folder `local/`, and neither is published:

- `tool/`: the capture-and-solve workflow (`tool/README.md`, `tool/WORKFLOW.md`);
- `tools/track/`, `tools/recon/`, `tools/projection/`;
- `blender/bake/solve_*.py`.

[decisions.md](decisions.md) records what they settled, with the numbers, and the model reads only those numbers.

## 10. The media archive

```sh
(cd app && npm run assets)
node tools/media/pack.mjs --public app/public --out media/cache --manifest media/manifest.json --name windmill-media-<name>
```

Run the visible set (step 6) first if the model changed.

- **What it carries.** Every file the app needs that git doesn't track and the asset step doesn't make: the packed model
  and its visible set, each baked area's GLB, lightmaps and probes, the skies, and the shipped textures with their
  byte-identical copies. The groups and sizes are in `media/manifest.json`.
- **The archive.** It is reproducible: owner 0 and no macOS metadata.
- **Publishing it.** Publish the archive, then set `archive.url` in `media/manifest.json`. `npm run media` checks the
  archive's size and sha256, its file list and every unpacked file.

## Tests

```sh
(cd app && npx tsc --noEmit && npm test)                     # the app: drive, tour, rig, sim, sound, materials
local/venv/bin/python -m pytest                              # the Python tools (from the repo root)
blender --background --python-exit-code 1 --python blender/test_connectivity.py
python3 -m unittest blender/bake/test_lamps_only.py
python3 blender/bake/test_outdoor_sight.py
python3 blender/surroundings/test_shore.py
```
