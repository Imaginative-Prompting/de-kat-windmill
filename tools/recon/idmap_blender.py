"""Which model part each pixel of a held camera shows: flat object-colour renders (Blender Workbench, no AA).

  Blender -b --factory-startup --python tools/recon/idmap_blender.py -- <source glb> <cameras.json> <a-b> <out dir>

For every reliable frame in a..b of cameras.json writes <out>/f%06d.png (480x270; part index = R/8 + 32*G/8, transparent =
nothing) and <out>/parts.json ({"1": name, ...}). Parts are grouped as tools/recon/glb.py groups them (nearest part:/obj:
ancestor). Camera: pose from rvec/pos, vertical field from f_mm on a 36 mm-wide sensor, as the app holds it. The cap and
sails stand as built (the app turns them; they are only seen from the stage).
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

glb, cams_path, span, out = sys.argv[sys.argv.index("--") + 1:]
lo, hi = map(int, span.split("-"))
out = Path(out)
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
scene = bpy.context.scene


def group(o):
    k = o
    while k:
        name = k.name[:-4] if len(k.name) > 4 and k.name[-4] == "." and k.name[-3:].isdigit() else k.name  # Blender's dupes
        if name.startswith(("part:", "obj:")):
            return name
        k = k.parent
    return o.name


meshes = [o for o in scene.objects if o.type == "MESH"]
names = sorted({group(o) for o in meshes})
index = {n: i + 1 for i, n in enumerate(names)}
for o in meshes:
    i = index[group(o)]
    o.color = ((i % 32) * 8 / 255.0, (i // 32) * 8 / 255.0, 0.0, 1.0)
(out / "parts.json").write_text(json.dumps({str(i): n for n, i in index.items()}, indent=0))

scene.render.engine = "BLENDER_WORKBENCH"
sh = scene.display.shading
sh.light, sh.color_type = "FLAT", "OBJECT"
sh.show_shadows = sh.show_cavity = sh.show_object_outline = sh.show_specular_highlight = False
sh.show_backface_culling = False
scene.display.render_aa = "OFF"
scene.render.film_transparent = True
scene.render.dither_intensity = 0.0
scene.view_settings.view_transform = "Raw"
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.render.image_settings.color_depth = "8"
scene.render.resolution_x, scene.render.resolution_y = 480, 270
scene.render.resolution_percentage = 100

cam_data = bpy.data.cameras.new("held")
cam_data.sensor_fit, cam_data.sensor_width = "HORIZONTAL", 36.0
cam_data.clip_start, cam_data.clip_end = 0.05, 2000.0
cam = bpy.data.objects.new("held", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def rodrigues(r):
    th = math.sqrt(sum(v * v for v in r))
    if th < 1e-12:
        return Matrix.Identity(3)
    return Matrix.Rotation(th, 3, [v / th for v in r])


rows = [r for r in json.loads(Path(cams_path).read_text())["frames"] if lo <= r["frame"] <= hi and r.get("reliable")]
for r in rows:
    R = rodrigues(r["rvec"])                                  # world -> camera, OpenCV axes (x right, y down, z ahead)
    M = (R.transposed() @ Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))).to_4x4()   # Blender camera: y up, looks -z
    M.translation = r["pos"]
    cam.matrix_world = M
    cam_data.lens = r["f_mm"]
    scene.render.filepath = str(out / f"f{r['frame']:06d}.png")
    bpy.ops.render.render(write_still=True)
print(f"IDMAP {len(rows)} frames, {len(names)} parts -> {out}")
