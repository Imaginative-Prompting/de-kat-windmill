#!/usr/bin/env python3
"""Render pixel-aligned Release 2 Pass (a) Drive Floor & Pass (b) Kapperij/Red Room proof sheet
directly against `lanes/model/blender/out/mill-grey.glb` using our staged Release 2 textures in
`local/projection/release2/staged/assets/materials/` (without modifying `main`!).

Output: review/materials/release2_pass_ab_reproj_proof.png
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LANES_GLB = ROOT / "lanes" / "model" / "blender" / "out" / "mill-grey.glb"
STAGED_MAT = ROOT / "local" / "projection" / "release2" / "staged" / "assets" / "materials"
ASSETS_MAT = ROOT / "assets" / "materials"
TMP_DIR = ROOT / "local" / "projection" / "release2" / "_proof_tmp"
REVIEW_DIR = ROOT / "review" / "materials"
AREAS_JSON = ROOT / "blender" / "bake" / "areas.json"


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont
    names = ["Arial Bold.ttf", "Helvetica.ttc"] if bold else ["Arial.ttf", "Helvetica.ttc"]
    for d in (Path("/System/Library/Fonts/Supplemental"), Path("/System/Library/Fonts")):
        for n in names:
            p = d / n
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except Exception:
                    pass
    return ImageFont.load_default()


def compose_sheet() -> None:
    from PIL import Image, ImageDraw

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(LANES_GLB.read_bytes()).hexdigest()[:12]
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(ROOT / "lanes" / "model"), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        rev = "model"

    f_title = _load_font(25, bold=True)
    f_hdr = _load_font(15, bold=True)
    f_sm = _load_font(14, bold=False)

    pw, ph = 960, 540
    pad = 14
    hdr = 68
    rows = [
        ("local/material-refs/ref_2037_drive.png",
         "FOOTAGE IMG_2037 — Drive Floor (WEST cam, cameras_2037_director.json)",
         TMP_DIR / "r2_2037_drive.png",
         f"RELEASE 2 lanes/model {rev} — Pass (a) hero gears + staged drive-projected (7 variants)"),
        ("local/projection/2053/frame-02595.png",
         "FOOTAGE IMG_2053 f2595 — Kapperij WEST 246.4 deg (tub, scalloped frame, iron chisels)",
         TMP_DIR / "r2_2053_kapperij.png",
         f"RELEASE 2 lanes/model {rev} — Pass (b) hero kapperij + staged kapperij-projected (red tub interior)"),
        ("local/material-refs/ref_2053_redroom.png",
         "FOOTAGE IMG_2053 t=11.5s — Red Room through viewing glass (south runners & bed)",
         TMP_DIR / "r2_2053_redroom.png",
         f"RELEASE 2 lanes/model {rev} — Pass (b) Red Room glass, red brace + staged runner-s-1 & bed-s"),
    ]

    W = pad * 3 + pw * 2
    H = hdr + pad + len(rows) * (30 + ph + pad)
    canvas = Image.new("RGB", (W, H), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"Release 2 Staged Projections Proof — lanes/model {rev} (mill-grey.glb {sha})", fill=(242, 240, 232), font=f_title)
    draw.text((pad, 42), "Staged in local/projection/release2/staged/ (main untouched) | Pass (a) Drive Floor + Pass (b) Kapperij & Red Room re-projected on f261967:", fill=(195, 200, 208), font=f_sm)

    for ri, (ref_rel, l_ref, ren_p, l_ren) in enumerate(rows):
        y0 = hdr + pad + ri * (30 + ph + pad)
        for ci, (p, lbl) in enumerate(((ROOT / ref_rel, l_ref), (ren_p, l_ren))):
            x0 = pad + ci * (pw + pad)
            draw.rectangle([x0, y0, x0 + pw, y0 + 28], fill=(38, 40, 48))
            draw.text((x0 + 10, y0 + 5), lbl, fill=(238, 236, 226), font=f_hdr)
            if p.exists():
                im = Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + 28))

    out_p = REVIEW_DIR / "release2_pass_ab_reproj_proof.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p} ({canvas.size[0]}x{canvas.size[1]})")


def run_renders() -> None:
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(ROOT / "blender" / "materials"))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from build_materials import build_single_material
    from bake_area import setup_world_hdri, setup_area_lights, apply_tone_mapping

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    areas = json.loads(AREAS_JSON.read_text())["areas"]
    preset_doc = next(p for p in json.loads((ROOT / "assets/env/lighting.json").read_text())["presets"] if p["id"] == "overcast_30nov")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(LANES_GLB.resolve()))
    bpy.context.view_layer.update()

    # Load all library manifests, overriding drive-projected & kapperij-projected with our STAGED Release 2 manifests!
    manifests = {}
    for mp in sorted(ASSETS_MAT.glob("*/material.json")):
        m = json.loads(mp.read_text())
        manifests[m["id"]] = m
    for staged_id in ("drive-projected", "kapperij-projected"):
        sm = json.loads((STAGED_MAT / staged_id / "material.json").read_text())
        # Redirect png_2k/png_1k file paths to STAGED_MAT so Blender loads staged Release 2 PNGs without touching main!
        for v in sm["variants"]:
            for tier in ("png_2k", "png_1k"):
                for ch, rel in list(v["files"][tier].items()):
                    v["files"][tier][ch] = str((ROOT / "local/projection/release2/staged" / rel).relative_to(ROOT))
        manifests[staged_id] = sm

    cache: dict[tuple[str, str], bpy.types.Material] = {}
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for sl in ob.material_slots:
            if sl.material and "library" in sl.material:
                le = sl.material["library"]
                key = (str(le["material"]), str(le["variant"]))
                if key not in cache:
                    man = manifests[key[0]]
                    var = next(v for v in man["variants"] if v["id"] == key[1])
                    cache[key] = build_single_material(man, var, resolution="2k")
                sl.material = cache[key]

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        used = False
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                used = True
            else:
                d.use = False
        scene.cycles.device = "GPU" if used else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    cam_o = bpy.data.objects.new("R2Cam", bpy.data.cameras.new("R2Cam"))
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    def set_cv_camera(f_entry: dict, K: list[list[float]], width: int) -> None:
        cam_o.data.sensor_fit = "HORIZONTAL"
        cam_o.data.sensor_width = 36.0
        cam_o.data.lens = float(K[0][0]) * 36.0 / float(width)
        cam_o.data.clip_start = 0.05
        cam_o.data.clip_end = 100.0
        rv = Vector(f_entry["rvec"])
        tv = Vector(f_entry["tvec"])
        cvm = Matrix.Rotation(rv.length, 3, rv.normalized()) if rv.length > 1e-12 else Matrix.Identity(3)
        bm = (Matrix.Diagonal(Vector((1.0, -1.0, -1.0))) @ cvm).transposed().to_4x4()
        bm.translation = -(cvm.transposed() @ tv)
        cam_o.matrix_world = bm

    def set_area_light(area_id: str) -> None:
        for ob in list(bpy.data.objects):
            if ob.type == "LIGHT":
                bpy.data.objects.remove(ob, do_unlink=True)
        for col in list(bpy.data.collections):
            if col.name.startswith("WP22_BakeLights"):
                bpy.data.collections.remove(col)
        area_cfg = areas[area_id]
        setup_world_hdri(scene, ROOT / "assets/env/lighting.json", "overcast_30nov")
        setup_area_lights(scene, area_cfg, all_areas=areas)
        apply_tone_mapping(scene, preset_doc, float(area_cfg["bake"]["exposure_scale"]))

    # 1. Drive Floor (IMG_2037)
    c2037 = json.loads((ROOT / "local/bake/cameras_2037_director.json").read_text())
    set_area_light("drive-floor")
    set_cv_camera(c2037["frames"][0], c2037["K"], c2037["width"])
    scene.render.filepath = str((TMP_DIR / "r2_2037_drive.png").resolve())
    bpy.ops.render.render(write_still=True)

    # 2. Kapperij (IMG_2053 f2595)
    c2053 = json.loads((ROOT / "local/projection/kapperij-redroom/cameras.json").read_text())
    f2595 = next(f for f in c2053["frames"] if f["frame"] == 2595)
    set_area_light("ground-floor-rest")
    set_cv_camera(f2595, c2053["K"], c2053["width"])
    scene.render.filepath = str((TMP_DIR / "r2_2053_kapperij.png").resolve())
    bpy.ops.render.render(write_still=True)

    # 3. Red Room (IMG_2053 rr_t11.5)
    rr = next(f for f in c2053["frames"] if f["key"] == "rr_t11.5")
    sp_s = bpy.data.objects.get("part:spindle-s")
    if sp_s:
        sp_s.matrix_basis = sp_s.matrix_basis @ Matrix.Rotation(math.radians(float(rr.get("spindle_s_yaw_deg", 0.0))), 4, "Z")
        bpy.context.view_layer.update()
    set_cv_camera(rr, c2053["K"], c2053["width"])
    scene.render.filepath = str((TMP_DIR / "r2_2053_redroom.png").resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    if "--compose-only" in sys.argv:
        compose_sheet()
    else:
        run_renders()
        try:
            compose_sheet()
        except ImportError:
            pass
