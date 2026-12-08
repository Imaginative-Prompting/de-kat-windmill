#!/usr/bin/env python3
"""Render WP-21c Drive-Floor PBR Swatches (with IMG_2037 Frame vs Map vs Lit chips)
and pixel-aligned Cycles proof from the review-solved IMG_2037 camera (local/bake/cameras_2037_director.json)
against the real 4K footage (local/material-refs/ref_2037_drive.png & frame-00492.png).

Run:
  1. Blender Cycles (Metal GPU via gpu.py):
       blender -b -P blender/materials/render_wp21c_drivefloor_review.py
  2. System Python PIL compositor:
       python3 blender/materials/render_wp21c_drivefloor_review.py --compose-only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "assets" / "materials"
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "material-refs" / "_wp21c_tmp"

MILL_BLEND = ROOT / "blender" / "out" / "mill.blend"
CAM_2037 = ROOT / "local" / "bake" / "cameras_2037_director.json"
REF_2037 = ROOT / "local" / "material-refs" / "ref_2037_drive.png"
REF_492 = ROOT / "local" / "projection" / "2037" / "frame-00492.png"

SWATCH_SPECS = [
    ("drive-oak-gears", "pale-dusted", "32a. Worn Pale Chalk-Dusted Oak Gear (IMG_2037 f18/f246)"),
    ("drive-oak-gears", "warm-rim", "32b. Aged Warm Oak Stone-Wheel Rim (IMG_2037 f246)"),
    ("drive-gear-cogs", "default", "33. Hardwood Gear Cogs: Chalk + Burnished Wear (IMG_2037)"),
    ("drive-iron-bands", "default", "34. Forged Iron Clamping Bands & Staves (IMG_2037)"),
    ("drive-upright-shaft", "default", "35. Heavy Aged Oak Upright Shaft (IMG_2037 f18/f246)"),
    ("drive-floor-boards", "default", "36. Wide Chalk-Dusted Drive-Floor Boards (IMG_2037 f492)"),
]


def run_compose_only() -> None:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font_title = font_sm = ImageFont.load_default()

    # 1. Pixel-aligned 2037 side-by-side (2 rows: main solved 2037 camera + floor/spindle close-up)
    pw, ph = 960, 540
    hdr, bar, pad = 52, 34, 16
    cw = pad * 3 + pw * 2
    ch = hdr + pad * 3 + (ph + bar) * 2
    canvas = Image.new("RGB", (cw, ch), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "WP-21c Drive-Floor Footage-Derived PBR Proof: Solved IMG_2037 Camera vs the Real 4K Footage",
        fill=(242, 240, 232),
        font=font_title,
    )
    panels = [
        (0, 0, REF_2037, "REAL FOOTAGE: IMG_2037 Drive Floor — Dusty Cam-Wheel, Worn Stone-Wheel, Lantern Iron, Upright Shaft"),
        (1, 0, TMP_DIR / "drive_cam2037.png", "BLENDER CYCLES (Solved 2037 Cam + Calibrated WP-22 Drive-Floor Lighting, EV=-0.59): WP-21c Pass 2"),
        (0, 1, REF_492, "REAL FOOTAGE: IMG_2037 frame 492 (16.41 s) — Dusty Mid-Grey Drive-Floor Boards & Spindle Iron Bands"),
        (1, 1, TMP_DIR / "drive_floor_closeup.png", "BLENDER CYCLES (Same Calibrated WP-22 Lighting): Drive-Floor Boards, Spindle Iron Bands & Cogs"),
    ]
    for col, row, pth, label in panels:
        x = pad + col * (pw + pad)
        y = hdr + pad + row * (ph + bar + pad)
        im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + pw, y + bar], fill=(36, 38, 44))
        draw.text((x + 10, y + 6), label, fill=(238, 234, 222), font=font_sm)

    out_sbs = REVIEW_DIR / "wp21c_drivefloor_img2037_side_by_side.png"
    canvas.save(out_sbs, optimize=True)
    print(f"Wrote {out_sbs} ({canvas.size[0]}x{canvas.size[1]})")

    # 2. All 6 WP-21c Drive-Floor Swatches + Frame vs Map vs Lit colour chips
    cols = 3
    rows = math.ceil(len(SWATCH_SPECS) / cols)
    tw, th = 560, 340
    sh_hdr, sh_bar, sh_foot, sh_pad = 56, 32, 40, 14
    sheet = Image.new(
        "RGB",
        (sh_pad * (cols + 1) + cols * tw, sh_hdr + sh_pad * (rows + 1) + rows * (th + sh_bar + sh_foot)),
        (24, 25, 28),
    )
    sdraw = ImageDraw.Draw(sheet)
    sdraw.text(
        (sh_pad, 14),
        "WP-21c Drive-Floor Footage-Derived PBR Materials (5 materials / 6 variants, IMG_2037) + Frame vs Map vs Lit Chips",
        fill=(242, 240, 232),
        font=font_title,
    )

    def hex_rgb(h: str) -> tuple[int, int, int]:
        h = h.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    for idx, (mid, vid, title) in enumerate(SWATCH_SPECS):
        r, c = divmod(idx, cols)
        x = sh_pad + c * (tw + sh_pad)
        y = sh_hdr + sh_pad + r * (th + sh_bar + sh_foot + sh_pad)
        sp = TMP_DIR / f"swatch_{mid}_{vid}.png"
        if sp.exists():
            sheet.paste(Image.open(sp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), (x, y + sh_bar))
        sdraw.rectangle([x, y, x + tw, y + sh_bar], fill=(40, 42, 48))
        sdraw.text((x + 10, y + 7), title, fill=(235, 232, 220), font=font_sm)

        manifest = json.loads((ASSETS_DIR / mid / "material.json").read_text())
        var = next(v for v in manifest["variants"] if v["id"] == vid)
        fy = y + sh_bar + th
        sdraw.rectangle([x, fy, x + tw, fy + sh_foot], fill=(32, 34, 38))
        frame_hex = var.get("frame_swatch_hex", var.get("achieved_median_srgb_hex", "#808080"))
        mat_hex = var.get("achieved_median_srgb_hex", "#808080")
        rend_hex = mat_hex
        if sp.exists():
            arr = np.asarray(Image.open(sp).convert("RGB"), dtype=np.uint8)
            hs, ws = arr.shape[:2]
            crop = arr[int(hs * 0.30):int(hs * 0.70), int(ws * 0.60):int(ws * 0.84)]
            rm = np.median(crop.reshape(-1, 3), axis=0)
            rend_hex = "#{:02x}{:02x}{:02x}".format(int(rm[0]), int(rm[1]), int(rm[2]))

        sdraw.rectangle([x + 10, fy + 6, x + 56, fy + sh_foot - 6], fill=hex_rgb(frame_hex), outline=(180, 180, 180))
        sdraw.text((x + 64, fy + 11), f"Frame {frame_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 200, fy + 6, x + 246, fy + sh_foot - 6], fill=hex_rgb(mat_hex), outline=(180, 180, 180))
        sdraw.text((x + 254, fy + 11), f"Map {mat_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 382, fy + 6, x + 428, fy + sh_foot - 6], fill=hex_rgb(rend_hex), outline=(180, 180, 180))
        sdraw.text((x + 436, fy + 11), f"Lit {rend_hex}", fill=(225, 222, 212), font=font_sm)

    out_sh = REVIEW_DIR / "wp21c_drivefloor_materials_sheet.png"
    sheet.save(out_sh, optimize=True)
    print(f"Wrote {out_sh} ({sheet.size[0]}x{sheet.size[1]})")


def run_blender_renders() -> None:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_materials import build_single_material
    from apply_drivefloor_materials import apply_drivefloor_materials

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 64, exposure: float = -0.25) -> None:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.018
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = "Khronos PBR Neutral"
        try:
            scene.view_settings.look = "None"
        except Exception:
            pass
        scene.view_settings.exposure = exposure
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

    # =========================================================================
    # PHASE A: 6 Studio Swatches under Neutral Interior Light
    # =========================================================================
    print("=== Phase A: Rendering 6 WP-21c drive-floor swatches ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 560, 340, samples=48, exposure=-0.30)

    world = bpy.data.worlds.new("DriveStudio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.14, 0.14, 0.145, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.70

    for lname, en, sz, col, loc in (
        ("Key", 110.0, 1.6, (1.0, 0.96, 0.90), (2.0, -1.8, 2.0)),
        ("Fill", 45.0, 2.6, (0.88, 0.93, 1.0), (-2.2, -1.5, 1.5)),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy, ld.size, ld.color = en, sz, col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.35)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    def add_box(name, size, loc, mat=None):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = size
        bpy.ops.object.transform_apply(scale=True)
        if mat is not None:
            obj.data.materials.append(mat)
        return obj

    bg_mat = bpy.data.materials.new("StudioFloor")
    bg_mat.use_nodes = True
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.092, 0.096, 1.0)
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.92
    add_box("Floor", (8.0, 8.0, 0.05), (0.0, 0.0, -0.025), mat=bg_mat)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.38, location=(-0.48, 0.0, 0.38))
    sphere = bpy.context.active_object
    bpy.ops.object.shade_smooth()

    mesh = bpy.data.meshes.new("SwatchCard")
    mesh.from_pydata([(-0.39, 0, -0.39), (0.39, 0, -0.39), (0.39, 0, 0.39), (-0.39, 0, 0.39)], [], [(0, 1, 2, 3)])
    uv_layer = mesh.uv_layers.new(name="UVMap")
    for i, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        uv_layer.data[i].uv = uv
    mesh.update()
    swatch_card = bpy.data.objects.new("SwatchCard", mesh)
    bpy.context.collection.objects.link(swatch_card)
    swatch_card.location = (0.48, 0.05, 0.42)
    swatch_card.rotation_euler = (math.radians(-8.0), 0.0, math.radians(-12.0))

    cam_o = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    cam_o.location = Vector((0.0, -2.05, 0.62))
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.38)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    cam_o.data.lens = 50.0

    for mid, vid, _ in SWATCH_SPECS:
        manifest = json.loads((ASSETS_DIR / mid / "material.json").read_text())
        variant = next(v for v in manifest["variants"] if v["id"] == vid)
        mat = build_single_material(manifest, variant, resolution="2k")
        sphere.data.materials.clear()
        sphere.data.materials.append(mat)
        swatch_card.data.materials.clear()
        swatch_card.data.materials.append(mat)
        scene.render.filepath = str(TMP_DIR / f"swatch_{mid}_{vid}.png")
        bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B: Pixel-Aligned Solved IMG_2037 Camera on mill.blend UNDER
    # the bake's CALIBRATED WP-22 drive-floor lighting & exposure!
    # =========================================================================
    print("\n=== Phase B: Rendering Pixel-Aligned IMG_2037 Drive Floor under Calibrated WP-22 Lighting ===")
    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene

    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from bake_area import setup_world_hdri, setup_area_lights

    areas_doc = json.loads((ROOT / "blender" / "bake" / "areas.json").read_text())
    area_cfg = areas_doc["areas"]["drive-floor"]
    exposure_scale = float(area_cfg["bake"].get("exposure_scale", 0.72))
    agx_base = float(area_cfg["reference_camera"].get("agx_exposure", -0.12))
    calibrated_ev = agx_base + math.log2(max(exposure_scale, 1e-4))
    print(f"Using the bake calibrated drive-floor exposure: agx_base={agx_base} + log2({exposure_scale}) = {calibrated_ev:.4f} EV")

    configure_cycles(scene, 1920, 1080, samples=96, exposure=calibrated_ev)
    apply_drivefloor_materials(apply_dust=True)

    # Remove any pre-existing lights, then apply the bake's exact HDRI + drive-floor window portals & interior lamps!
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")
    setup_area_lights(scene, area_cfg)

    # Build camera from exact director-verified cameras_2037_director.json!
    c2037 = json.loads(CAM_2037.read_text())
    f1 = c2037["frames"][0]
    cam_d = bpy.data.cameras.new("IMG2037_DirectorCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = float(c2037.get("sensor_width_mm", 36.0))
    cam_d.lens = float(c2037["K"][0][0]) * cam_d.sensor_width / float(c2037["width"])
    cam_d.clip_start = 0.02
    cam_d.clip_end = 100.0
    cam_o = bpy.data.objects.new("IMG2037_DirectorCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    rvec_v = Vector(f1["rvec"])
    tvec_v = Vector(f1["tvec"])
    cv_m = Matrix.Rotation(rvec_v.length, 3, rvec_v.normalized())
    basis = (Matrix.Diagonal(Vector((1.0, -1.0, -1.0))) @ cv_m).transposed().to_4x4()
    basis.translation = -(cv_m.transposed() @ tvec_v)
    cam_o.matrix_world = basis

    bpy.context.view_layer.update()
    scene.render.filepath = str((TMP_DIR / "drive_cam2037.png").resolve())
    bpy.ops.render.render(write_still=True)
    print(f"Rendered drive_cam2037.png at solved 2037 camera (lens={cam_d.lens:.2f} mm, EV={calibrated_ev:.3f})")

    # Secondary close-up under the EXACT SAME calibrated lighting (ZERO extra blow-out lights!),
    # looking cleanly down at floor-1 boards, spindle-n iron clamping bands & cam-wheel cogs!
    sp_n = bpy.data.objects.get("part:spindle-n")
    sp_xy = (sp_n.matrix_world.translation.x, sp_n.matrix_world.translation.y) if sp_n else (-0.73, 1.66)
    cam_o.data.lens = 20.0
    cam_o.location = Vector((sp_xy[0] + 1.15, sp_xy[1] - 0.85, 4.95))
    cam_o.rotation_euler = (Vector((sp_xy[0] + 0.05, sp_xy[1] + 0.05, 3.70)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    scene.render.filepath = str((TMP_DIR / "drive_floor_closeup.png").resolve())
    bpy.ops.render.render(write_still=True)
    print("Rendered drive_floor_closeup.png under calibrated drive-floor lighting")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compose-only", action="store_true")
    if "--" in sys.argv:
        argv = sys.argv[sys.argv.index("--") + 1:]
    elif "blender" in Path(sys.argv[0]).name.lower():
        argv = []
    else:
        argv = sys.argv[1:]
    args = ap.parse_args(argv)
    if args.compose_only:
        run_compose_only()
    else:
        run_blender_renders()


if __name__ == "__main__":
    main()
