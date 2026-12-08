# WP-22 Baked Lighting Pipeline (`blender/bake/`)

Headless Cycles (Metal GPU + OpenImageDenoise) lightmap and spherical-harmonics irradiance probe pipeline for De Kat (Zaanse Schans). Works directly on the exported GLB (`blender/out/mill.glb`) without modifying `blender/build_mill.py`, `blender/sails/`, or `blender/materials/`.

## Baked areas (all one-command re-runnable)

| Area | Anchor | Reference & Solved Camera |
|---|---|---|
| `runners-n` | `anchor:runners-n` | `IMG_2036` (`local/bake/cameras_2036_director.json` f57 & f03, solved via `solve_2036_camera.py`, wireframe proof `review/bake/match-2036-f57.png`) |
| `drive-floor` | `anchor:drive-floor` | `IMG_2037` (`local/bake/cameras_2037_director.json`, solved via `solve_interior_cameras.py`, wireframe proof `review/bake/match-2037.png`) |
| `ground-floor-rest` | `anchor:kapperij` | `IMG_2053` (`local/bake/cameras_2053_director.json`, solved via `solve_interior_cameras.py`, wireframe proof `review/bake/match-2053.png`) |
| `stage-exterior` | `anchor:stage-floor` | `IMG_2065` (`blender/out/match_cameras.json` key `2065`, wireframe proof `review/model/match-2065.png`) |
| `upper-cap` | `anchor:cap-centre` | Upper floors (`shaft-up`) & cap interior (`cap-orbit`, `between-cogs`); exposure marked `estimated`, calibrated to `IMG_2037` drive floor + cap gap light (`review/bake/upper_cap_vs_img2037_cal.png`) |

Run any area through `gpu.py` (queue `windmill`, `--who the bake`, sandbox off, tickets ≤ 15 min):

```bash
python3 ../pipelines/lyric-video/tools/gpu.py run \
  --who the bake \
  --label "windmill wp22 bake <area>" \
  --kind stills --est 2 -- \
  blender -b --factory-startup -P blender/bake/bake_area.py -- \
    --area <area> \
    --glb blender/out/mill.glb \
    --out app/public/bake/<area> \
    --review-dir review/bake
```

Verify outputs (KTX2 validation, phone budget, GLB contract & `TEXCOORD_1`, SH probes):

```bash
python3 blender/bake/verify_bake.py --dir app/public/bake/runners-n --source-glb blender/out/mill.glb
python3 blender/bake/sh_probes.py
```

## Output layout (`app/public/bake/`)

```
app/public/bake/
  index.json                      # Top-level registry of baked areas (tracked in git)
  <area>/
    manifest.json                 # Exact Three.js loader contract & metrics (tracked in git)
    probes.json                   # 3D L2 SH irradiance volume for moving parts (tracked in git)
    lightmap_1k.ktx2              # Phone 1K lightmap (ETC1S q=192, mipmaps, sRGB; media, gitignored)
    lightmap_2k.ktx2              # Desktop 2K lightmap (UASTC+Zstd, mipmaps, sRGB; media, gitignored)
    mill-<area>.glb               # Exported GLB carrying TEXCOORD_1 on area static meshes (media, gitignored)
```

## Three.js (`three@0.187.0`) integration contract

1. **Static meshes (`manifest.static_objects`):**
   - Load `mill-<area>.glb` (preserves all `part:*`/`anchor:*` nodes, hierarchy, pivots, `TEXCOORD_0`, materials, and glTF `extras`; adds `TEXCOORD_1` = `uv1` packed into `[0, 1]`).
   - Load `lightmap_1k.ktx2` (phone) or `lightmap_2k.ktx2` (desktop) via `KTX2Loader` and set `tex.colorSpace = THREE.SRGBColorSpace` and `tex.channel = 1` (Three.js reads `uv1` for `lightMap` by default).
   - Set `material.lightMap = tex` and `material.lightMapIntensity = manifest.lightmap.threejs_lightMapIntensity` (`hdr_scale * Math.PI`, matching Three.js's `irradiance += lightMapTexel * lightMapIntensity` + Lambertian `1/PI`).
2. **Moving meshes (`manifest.moving_objects`):**
   - Load `probes.json` (`coord_space: "gltf_y_up"`, `sh_convention: "threejs_sh3_l2_radiance"`, cell-centered 3D grid in flat order `ix + nx * (iy + ny * iz)` matching `LightProbeGridWebGL`).
   - Each probe stores 9 RGB triples matching `THREE.SphericalHarmonics3.getBasisAt` / `THREE.LightProbeGenerator`.
   - Use `probes.average_sh` for a single `THREE.LightProbe`, or trilinearly interpolate `probes.probes` at each moving part's world position (or upload directly into `LightProbeGridWebGL`).
3. **Tone mapping & exposure:**
   - Use `THREE.AgXToneMapping` with `toneMappingExposure = manifest.exposure.toneMappingExposure` (`0.92`, from `app/public/env/lighting.json` `overcast_30nov`).
   - Baked irradiance is already scaled by `exposure.calibration_scale` to match the `IMG_2036` frame.

## Notes for re-baking when hero geometry lands

- `setup_area_lights()` automatically raycasts outward from every window in `areas.json`: when `the model build` adds real window cutouts in `part:base` / `part:shed`, each window switches automatically from `sky_fill_area` to a Cycles HDRI `PORTAL` (`is_portal = True`).
- Moving parts (`manifest.moving_objects`) are automatically hidden during static lightmap & probe baking to eliminate frozen ghost shadows and probe self-occlusion; any probe landing inside solid geometry is automatically infilled from valid 6-connected neighbors.
