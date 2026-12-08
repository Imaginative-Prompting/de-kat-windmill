# IMG_2036 runner-area projection

The materials handoff is `local/projection/runner-area/manifest.json`. It identifies the source GLB by SHA-256, each selected frame by ordinal and PNG hash, and the files for each mesh. The five 1024 × 1024 atlases cover the exposed granite face of each north runner, the bed and its timber curb, the verified foreground post on `part:base`, and floorboards near the bed. The floor chart spans six metres. Positions hidden by the mechanism or visitors have zero coverage.

## Applying the images

Open `local/projection/runner-area/runner-uv.blend`. It has the rest pose of the imported GLB and an additional `UVMap_Footage` layer on each target. On the corresponding mesh, use that named layer to read its `*-albedo.png` as sRGB with straight alpha and **Clip** extension. Use the alpha to mix filmed colour over the base material. The original UV layer remains available for the base material's tiling. The image coordinates in PNGs start at top left. The Blender UVs already account for that flip.

To apply the chart to a second import of the same GLB, the per-object `*-uv.npz` contains `uv` in mesh-loop order, `loopVertices` and local `vertexPositions`. Compare the vertex coordinates and ordered loop indices before assigning the UVs. A changed mesh or triangulation requires the projection to be regenerated.

| File suffix | Contents |
| --- | --- |
| `-albedo.png` | Masked estimate of surface colour. Broad illumination is levelled within each material chart. Remaining directional light and floor shadows can need finishing. |
| `-observed.png` | Same filmed texels before illumination correction, for comparison. |
| `-coverage.png` | Binary support, identical to the albedo alpha. White has a confirmed, visible sample. Black carries no colour claim. |
| `-views.png` | An 8-bit count of contributing frames at each texel, in the range 0–5. |

On `part:bed-n`, the stone and curb masks are disjoint. The pedestal mask is empty. Other posts, wheel backs, tread and hardware need their own materials. The manifest's coverage denominator counts addressable texels on the object's footage chart.

## Camera and texture checks

The two anchors from `blender/bake/solve_2036_camera.py` use the 1.11 m pedestal at floor level, the curb, runner and foreground post. Frames 3 and 57 reproduce the checked poses at 29.35 and 42.44 px landmark RMS on the 3840 × 2160 frame. Their overlays are `review/projection/match-2036-f03.png` and `match-2036-f57.png`. The modeled stair remains visibly offset. Camera transforms use Blender world metres to OpenCV camera axes (+X right, +Y down, +Z forward) with a centered principal point and zero lens distortion.

Static floor, wall of the bed and rim tracks carry the camera between anchors. The other eight selected frames have 1.92–3.00 px median held-out tracking error. For the texture bake, frames 3 and 57 show runner 2 and frames 237, 252 and 273 show runner 1. Their individual spindle bearings and stone rolls are in `local/projection/2036/motion.json`. A measured spoke and rim constrain a face-only image correction for each stone (14–26 px rim RMS at 4K). This correction accounts for visible differences between the filmed and modeled stone outlines. It does not move the camera.

The baker accepts a sample only inside an eroded photograph trace on the matching surface, at positive incidence, and within 2 mm of the first hit on the posed GLB. The source weight is frame sharpness times the squared incidence cosine. The fusion uses a per-channel weighted median in linear light. The proof renderer displays the result with the mesh occluders present and shades uncovered parts grey. See `review/projection/atlas-f03.png` and `atlas-f273.png`.

## Reproducing the bake

From the project root, with the selected frames and manifest in `local/projection/2036/`, run:

```sh
local/venv/bin/python tools/projection/runner_camera.py local/projection/2036
local/venv/bin/python tools/projection/runner_motion.py local/projection/2036

python3 ../pipelines/lyric-video/tools/gpu.py run --mac --who the grind work \
  --label "windmill runner footage UVs" --kind render --est 8 -- \
  blender -b --factory-startup --python-exit-code 1 -P blender/projection/project.py -- \
  --glb blender/out/mill.glb --out local/projection/runner-area --size 1024

python3 ../pipelines/lyric-video/tools/gpu.py run --mac --who the grind work \
  --label "windmill runner atlas fusion" --kind render --est 3 -- \
  local/venv/bin/python tools/projection/fuse.py local/projection/runner-area

local/venv/bin/python tools/projection/verify.py local/projection/runner-area
local/venv/bin/python -m unittest discover -s tools/projection

python3 ../pipelines/lyric-video/tools/gpu.py run --mac --who the grind work \
  --label "windmill runner atlas proof" --kind render --est 3 -- \
  blender -b local/projection/runner-area/runner-uv.blend --python-exit-code 1 \
  -P blender/projection/proof.py --
```
