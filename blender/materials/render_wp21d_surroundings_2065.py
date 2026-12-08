#!/usr/bin/env python3
"""Render WP-21d Surroundings PBR Swatches (with Frame vs Map vs Lit chips under Khronos PBR Neutral)
and pixel-aligned Cycles proofs from BOTH solved IMG_2065 and IMG_2058 cameras calling the reusable
blender/surroundings/surroundings.py module (`build_surroundings(V, ...)`).

Run:
  1. Blender Cycles (Metal GPU via gpu.py):
       blender -b -P blender/materials/render_wp21d_surroundings_2065.py
  2. System Python PIL compositor:
       python3 blender/materials/render_wp21d_surroundings_2065.py --compose-only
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
TMP_DIR = ROOT / "local" / "material-refs" / "_wp21d_tmp"

MILL_BLEND = ROOT / "blender" / "out" / "mill.blend"
DIMS_JSON = ROOT / "blender" / "dimensions.json"
MATCH_CAMS = ROOT / "blender" / "out" / "match_cameras.json"
REF_2065 = ROOT / "local" / "material-refs" / "wp21b_ext" / "IMG_2065.jpeg"
REF_2058 = ROOT / "local" / "material-refs" / "wp21b_ext" / "IMG_2058.jpeg"

SWATCH_SPECS = [
    ("env-zaan-water", "default", "37. The Zaan Water & Capillary Ripples (IMG_2065/2042)"),
    ("env-foreground-reeds", "default", "38. Foreground Winter Reeds RGBA Cutout (IMG_2065)"),
    ("env-quay-timber", "default", "39. Wet Dark Quay & Dock Timber (IMG_2065/2058)"),
    ("env-dyke-grass-path", "dyke-grass", "40a. Wet Late-Nov Dyke Grass (IMG_2065/2058)"),
    ("env-dyke-grass-path", "dyke-path", "40b. Damp Kalverringdijk Walkway Path (IMG_2043/2065)"),
    ("env-skyline-backdrop", "default", "41. Low Soft Alpha-Keyed Skyline Backdrop (IMG_2065/2058/2042)"),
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

    # 1. Exact 4:3 Side-by-Side (2 rows: Solved 2065 + Solved 2058 via blender/surroundings/surroundings.py!)
    pw, ph = 960, 720
    hdr, bar, pad = 52, 34, 16
    cw = pad * 3 + pw * 2
    ch = hdr + pad * 3 + (ph + bar) * 2
    canvas = Image.new("RGB", (cw, ch), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "WP-21d Surroundings Layout Module (surroundings.py): Solved IMG_2065 & IMG_2058 Cameras (Khronos PBR Neutral)",
        fill=(242, 240, 232),
        font=font_title,
    )
    panels = [
        (0, 0, REF_2065, "REAL PHOTO: IMG_2065.jpeg — Open Left Zaan Water, Right-Bank Reeds, Quay, Low Skyline, Brown-Grey Sails"),
        (1, 0, TMP_DIR / "env_cam2065.png", "BLENDER CYCLES (2065 Cam + Neutral + surroundings.py): Open Water, Right-Bank Reeds, Low Skyline, WB Sails"),
        (0, 1, REF_2058, "REAL PHOTO: IMG_2058.jpeg — North-East Foreground Reeds, Dark Quay Timber, Open Right Zaan Water"),
        (1, 1, TMP_DIR / "env_cam2058.png", "BLENDER CYCLES (2058 Cam + Neutral + surroundings.py): North-Bank Reeds, Quay Timber & Open Zaan Water"),
    ]
    for col, row, pth, label in panels:
        x = pad + col * (pw + pad)
        y = hdr + pad + row * (ph + bar + pad)
        im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + pw, y + bar], fill=(36, 38, 44))
        draw.text((x + 10, y + 6), label, fill=(238, 234, 222), font=font_sm)

    out_sbs = REVIEW_DIR / "wp21d_surroundings_img2065_side_by_side.png"
    canvas.save(out_sbs, optimize=True)
    print(f"Wrote {out_sbs} ({canvas.size[0]}x{canvas.size[1]})")

    # 2. All 6 WP-21d Surroundings Swatches + Frame vs Map vs Lit colour chips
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
        "WP-21d Surroundings Footage-Derived PBR Materials (Khronos PBR Neutral) + Frame vs Map vs Lit Chips",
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
            crop = arr[int(hs * 0.32):int(hs * 0.68), int(ws * 0.60):int(ws * 0.84)]
            rm = np.median(crop.reshape(-1, 3), axis=0)
            rend_hex = "#{:02x}{:02x}{:02x}".format(int(rm[0]), int(rm[1]), int(rm[2]))

        sdraw.rectangle([x + 10, fy + 6, x + 56, fy + sh_foot - 6], fill=hex_rgb(frame_hex), outline=(180, 180, 180))
        sdraw.text((x + 64, fy + 11), f"Frame {frame_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 200, fy + 6, x + 246, fy + sh_foot - 6], fill=hex_rgb(mat_hex), outline=(180, 180, 180))
        sdraw.text((x + 254, fy + 11), f"Map {mat_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 382, fy + 6, x + 428, fy + sh_foot - 6], fill=hex_rgb(rend_hex), outline=(180, 180, 180))
        sdraw.text((x + 436, fy + 11), f"Lit {rend_hex}", fill=(225, 222, 212), font=font_sm)

    out_sh = REVIEW_DIR / "wp21d_surroundings_materials_sheet.png"
    sheet.save(out_sh, optimize=True)
    print(f"Wrote {out_sh} ({sheet.size[0]}x{sheet.size[1]})")


def run_blender_renders() -> None:
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from build_materials import build_all_materials, build_single_material
    from bake_area import setup_world_hdri
    from surroundings.surroundings import build_surroundings

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 64, exposure: float = -0.12) -> None:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.018
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transparent_max_bounces = 16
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
    # PHASE A: 6 Surroundings Swatches under 30 Nov Overcast HDRI (Neutral)
    # =========================================================================
    print("=== Phase A: Rendering 6 WP-21d surroundings swatches (Khronos PBR Neutral) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 560, 340, samples=48, exposure=-0.12)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")

    bg_mat = bpy.data.materials.new("StudioFloor")
    bg_mat.use_nodes = True
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.14, 0.15, 0.16, 1.0)
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.90
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.025))
    fl = bpy.context.active_object
    fl.scale = (10.0, 10.0, 0.05)
    bpy.ops.object.transform_apply(scale=True)
    fl.data.materials.append(bg_mat)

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
    # PHASE B: Pixel-Aligned Solved IMG_2065 & IMG_2058 Cameras via build_surroundings(V)!
    # =========================================================================
    print("\n=== Phase B: Rendering Solved IMG_2065 & IMG_2058 Surroundings Proofs via surroundings.py ===")
    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene
    configure_cycles(scene, 1440, 1080, samples=96, exposure=-0.12)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")

    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    lib = build_all_materials(resolution="2k")
    name_remap = {
        "mat_black_tarred_boarding": "mat_ext_tarred_boarding",
        "mat_red_pantiles": "mat_ext_red_pantiles",
        "mat_reed_thatch": "mat_ext_thatch_mossy",
        "mat_reed_thatch_netted": "mat_ext_thatch_netted",
        "mat_mill_green_dark": "mat_ext_zaans_green",
        "mat_mill_green_light": "mat_ext_skirt_green",
        "mat_mill_white_trim": "mat_ext_rail_white",
        "mat_mill_red_accent": "mat_ext_wheel_red",
        "mat_cotton_sailcloth_brown": "mat_ext_sailcloth_brown",
    }
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if slot.material is None:
                continue
            bk = slot.material.name.split(".")[0]
            tgt = name_remap.get(bk, bk)
            if tgt in lib:
                slot.material = lib[tgt]

    # One-line hook calling our reusable blender/surroundings/surroundings.py module!
    V = {k: v["value"] for k, v in json.loads(DIMS_JSON.read_text())["dims"].items()}
    build_surroundings(V, replace_existing=True, include_skyline=True, resolution="2k", lod=0)

    # Set up camera and save cap/sails rest transforms so we can pose BOTH 2065 and 2058 cleanly!
    cams_doc = json.loads(MATCH_CAMS.read_text())
    cap_obj = bpy.data.objects.get("part:cap")
    sails_obj = bpy.data.objects.get("part:sails") or bpy.data.objects.get("part:windshaft")
    cap_rest = cap_obj.matrix_basis.copy() if cap_obj else None
    sails_rest = sails_obj.matrix_basis.copy() if sails_obj else None

    cam_d = bpy.data.cameras.new("WP21d_SolvedCam")
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.sensor_width = 36.0
    cam_d.clip_start = 0.1
    cam_d.clip_end = 600.0
    cam_o = bpy.data.objects.new("WP21d_SolvedCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    for cam_key, out_name in (("2065", "env_cam2065.png"), ("2058", "env_cam2058.png")):
        cd = cams_doc[cam_key]
        if cap_obj and cap_rest is not None:
            cap_obj.matrix_basis = cap_rest @ Matrix.Rotation(math.radians(float(cd["cap_yaw_deg"])), 4, "Z")
        if sails_obj and sails_rest is not None and "sail_roll_deg" in cd:
            sails_obj.matrix_basis = sails_rest @ Matrix.Rotation(math.radians(float(cd["sail_roll_deg"])), 4, "Z")

        yb = math.radians(float(cd["ypr"][0]))
        pt = math.radians(float(cd["ypr"][1]))
        rl = math.radians(float(cd["ypr"][2]))
        fwd = Vector((math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt))).normalized()
        right0 = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
        up0 = right0.cross(fwd).normalized()
        cr, sr = math.cos(rl), math.sin(rl)
        right = right0 * cr - up0 * sr
        up = right0 * sr + up0 * cr
        cam_o.matrix_world = Matrix((
            (right.x, up.x, -fwd.x, cd["pos"][0]),
            (right.y, up.y, -fwd.y, cd["pos"][1]),
            (right.z, up.z, -fwd.z, cd["pos"][2]),
            (0.0, 0.0, 0.0, 1.0),
        ))
        cam_d.lens = float(cd["f_mm"])
        bpy.context.view_layer.update()
        scene.render.filepath = str((TMP_DIR / out_name).resolve())
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {out_name} (cam={cam_key}, lens={cam_d.lens:.2f} mm, cap_yaw={cd['cap_yaw_deg']:.1f}°)")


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
