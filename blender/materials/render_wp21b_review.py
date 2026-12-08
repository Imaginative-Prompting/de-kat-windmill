#!/usr/bin/env python3
"""Render WP-21b exterior footage-derived PBR swatches (with Frame vs Map vs Lit chips)
and two-row exterior side-by-side comparison vs IMG_2042 & IMG_2065.

Run:
  1. Blender Cycles (Metal GPU via gpu.py):
       blender -b -P blender/materials/render_wp21b_review.py
  2. System Python PIL compositor:
       python3 blender/materials/render_wp21b_review.py --compose-only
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
TMP_DIR = ROOT / "local" / "material-refs" / "_wp21b_tmp"
HDRI_OVERCAST = ROOT / "assets" / "env" / "hdri" / "overcast_30nov_2k.exr"

F_2042_REF = ROOT / "local" / "material-refs" / "wp21b_ext" / "i2042_stage_deck.png"
F_2065_REF = ROOT / "local" / "material-refs" / "wp21b_ext" / "IMG_2065.jpeg"

SWATCH_SPECS = [
    ("ext-stage-deck", "chevron-wet", "26. Wet Long Stage Planks (IMG_2042)"),
    ("ext-mill-paint", "zaans-green", "27a. Zaans Emerald Green Paint (IMG_2040/2045)"),
    ("ext-mill-paint", "skirt-green", "27b. Vivid Zaans Light Green Skirt (IMG_2042)"),
    ("ext-mill-paint", "rail-white", "27c. Weathered Off-White Rail/Grips (IMG_2045)"),
    ("ext-mill-paint", "wheel-red", "27d. Crimson Winding Wheel Rim (IMG_2045)"),
    ("ext-reed-thatch", "mossy", "28a. Close-Up Mossy Reed Thatch (IMG_2046)"),
    ("ext-reed-thatch", "netted", "28b. Green Netted Thatch Band (IMG_2046)"),
    ("ext-shed-cladding", "tarred-boarding", "29a. Black-Tarred Shed Clapboard (IMG_2065)"),
    ("ext-shed-cladding", "red-pantiles", "29b. Weathered Red S-Pantiles (IMG_2058/2065)"),
    ("ext-shed-cladding", "shed-door", "29c. Zaans-Green Shed Door Planks (IMG_2065)"),
    ("ext-shed-cladding", "drying-racks", "29d. Drying Shed White Chalk Racks (IMG_2065)"),
    ("ext-dekat-sign", "default", "30. Rectified 'DE KAT' Fascia Sign (IMG_2065)"),
    ("ext-sailcloth-brown", "default", "31. Russet-Brown Sailcloth (IMG_2038/2065)"),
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

    # 1. Two-row side-by-side comparison vs IMG_2042 (stage) & IMG_2065 (shed/sails)
    pw, ph = 960, 540
    hdr, bar, pad = 52, 34, 16
    cw = pad * 3 + pw * 2
    ch = hdr + pad * 3 + (ph + bar) * 2
    canvas = Image.new("RGB", (cw, ch), (22, 23, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "WP-21b Exterior Footage-Derived PBR Proof vs the 30 Nov Overcast Capture (Stage, Thatch, Shed, Sign, Sails)",
        fill=(242, 240, 232),
        font=font_title,
    )
    panels = [
        (0, 0, F_2042_REF, "REAL FOOTAGE: IMG_2042 @ 3.00 s — Mitred Long-Board Stage, Vivid Green Skirt, Thatch, Wheel"),
        (1, 0, TMP_DIR / "diorama_stage.png", "BLENDER CYCLES (30 Nov HDRI): WP-21b Stage Proof (mitred long planks, vivid light green skirt, thatch)"),
        (0, 1, F_2065_REF, "REAL PHOTO: IMG_2065.jpeg — Tarred Shed, Red Pantiles, Green Doors, 'DE KAT' Sign, White Racks, Sails"),
        (1, 1, TMP_DIR / "diorama_shed.png", "BLENDER CYCLES (30 Nov HDRI): WP-21b Shed & Sail Proof (tarred wall, pantiles, door, 'DE KAT', racks, sail)"),
    ]
    for col, row, pth, label in panels:
        x = pad + col * (pw + pad)
        y = hdr + pad + row * (ph + bar + pad)
        im = Image.open(pth).convert("RGB")
        # Center-crop 4:3 photo IMG_2065 cleanly to 16:9 without squashing!
        iw, ih = im.size
        target_ar = pw / ph
        cur_ar = iw / ih
        if cur_ar < target_ar - 0.02:
            nh = int(round(iw / target_ar))
            y0 = (ih - nh) // 2 + int(ih * 0.05)  # keep mill & shed centered
            y0 = max(0, min(ih - nh, y0))
            im = im.crop((0, y0, iw, y0 + nh))
        im = im.resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + pw, y + bar], fill=(38, 40, 46))
        draw.text((x + 10, y + 6), label, fill=(238, 234, 222), font=font_sm)

    out_sbs = REVIEW_DIR / "wp21b_exterior_side_by_side.png"
    canvas.save(out_sbs, optimize=True)
    print(f"Wrote {out_sbs} ({canvas.size[0]}x{canvas.size[1]})")

    # 2. All 13 WP-21b Exterior Swatches + Frame vs Map vs Lit Render chips!
    cols = 4
    rows = math.ceil(len(SWATCH_SPECS) / cols)
    tw, th = 480, 300
    sh_hdr, sh_bar, sh_foot, sh_pad = 56, 30, 38, 12
    sheet = Image.new(
        "RGB",
        (sh_pad * (cols + 1) + cols * tw, sh_hdr + sh_pad * (rows + 1) + rows * (th + sh_bar + sh_foot)),
        (24, 25, 28),
    )
    sdraw = ImageDraw.Draw(sheet)
    sdraw.text(
        (sh_pad, 14),
        "WP-21b Exterior Footage-Derived PBR Materials (6 materials / 13 variants) + Frame vs Map vs Lit Colour Chips",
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
        sdraw.text((x + 8, y + 6), title, fill=(235, 232, 220), font=font_sm)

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

        sdraw.rectangle([x + 8, fy + 6, x + 52, fy + sh_foot - 6], fill=hex_rgb(frame_hex), outline=(180, 180, 180))
        sdraw.text((x + 58, fy + 10), f"Frame {frame_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 178, fy + 6, x + 222, fy + sh_foot - 6], fill=hex_rgb(mat_hex), outline=(180, 180, 180))
        sdraw.text((x + 228, fy + 10), f"Map {mat_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 336, fy + 6, x + 380, fy + sh_foot - 6], fill=hex_rgb(rend_hex), outline=(180, 180, 180))
        sdraw.text((x + 386, fy + 10), f"Lit {rend_hex}", fill=(225, 222, 212), font=font_sm)

    out_sh = REVIEW_DIR / "wp21b_exterior_materials_sheet.png"
    sheet.save(out_sh, optimize=True)
    print(f"Wrote {out_sh} ({sheet.size[0]}x{sheet.size[1]})")


def run_blender_renders() -> None:
    import bmesh
    import bpy
    from mathutils import Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_materials import build_all_materials, build_single_material

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 64, exposure: float = -0.30) -> None:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Base Contrast"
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

    def setup_overcast_hdri(scene, strength: float = 1.0) -> None:
        world = bpy.data.worlds.new("Overcast30Nov")
        scene.world = world
        world.use_nodes = True
        nt = world.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Strength"].default_value = strength
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        if HDRI_OVERCAST.exists():
            env = nt.nodes.new("ShaderNodeTexEnvironment")
            env.image = bpy.data.images.load(str(HDRI_OVERCAST), check_existing=True)
            nt.links.new(env.outputs["Color"], bg.inputs["Color"])
        else:
            bg.inputs["Color"].default_value = (0.62, 0.65, 0.68, 1.0)

    def aim_camera(cam_obj, pos, target, lens_mm=28.0):
        cam_obj.location = Vector(pos)
        cam_obj.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam_obj.data.lens = lens_mm
        cam_obj.data.clip_start = 0.05
        cam_obj.data.clip_end = 150.0

    def add_box(name, size, loc, rot=(0, 0, 0), mat=None, uv_tile=(1.0, 1.0)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = size
        bpy.ops.object.transform_apply(scale=True)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            n = f.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for loop in f.loops:
                co = loop.vert.co
                if az >= ax and az >= ay:
                    u, v = co.x / uv_tile[0], co.y / uv_tile[1]
                elif ax >= ay:
                    u, v = co.y / uv_tile[0], co.z / uv_tile[1]
                else:
                    u, v = co.x / uv_tile[0], co.z / uv_tile[1]
                loop[uv_layer].uv = (u, v)
        bm.to_mesh(obj.data)
        bm.free()
        if mat is not None:
            obj.data.materials.append(mat)
        return obj

    def add_planar_panel(name, w, h, loc, rot, mat):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(-w / 2, 0, -h / 2), (w / 2, 0, -h / 2), (w / 2, 0, h / 2), (-w / 2, 0, h / 2)], [], [(0, 1, 2, 3)])
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for i, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            uv_layer.data[i].uv = uv
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = rot
        obj.data.materials.append(mat)
        return obj

    # =========================================================================
    # PHASE A: 13 Studio Swatches under 30 Nov Overcast Dutch Daylight
    # =========================================================================
    print("=== Phase A: Rendering 13 WP-21b exterior swatches ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 480, 300, samples=40, exposure=-0.35)

    world = bpy.data.worlds.new("OvercastStudio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.20, 0.21, 0.22, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.85

    for lname, en, sz, col, loc in (
        ("Key", 105.0, 1.8, (0.96, 0.98, 1.0), (2.0, -1.8, 2.0)),
        ("Fill", 45.0, 2.8, (0.90, 0.94, 1.0), (-2.2, -1.5, 1.5)),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy, ld.size, ld.color = en, sz, col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.35)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    bg_mat = bpy.data.materials.new("StudioFloor")
    bg_mat.use_nodes = True
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.10, 0.105, 0.11, 1.0)
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.92
    add_box("Floor", (8.0, 8.0, 0.05), (0.0, 0.0, -0.025), mat=bg_mat)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.38, location=(-0.48, 0.0, 0.38))
    sphere = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    swatch_card = add_planar_panel("SwatchCard", 0.78, 0.78, (0.48, 0.05, 0.42), (math.radians(-8.0), 0.0, math.radians(-12.0)), bg_mat)

    cam_o = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    aim_camera(cam_o, (0.0, -2.05, 0.62), (0.0, 0.0, 0.38), lens_mm=50.0)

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
    # PHASE B1: Stage Proof Diorama under 30 Nov Overcast HDRI (vs IMG_2042)
    # =========================================================================
    print("\n=== Phase B1: Rendering WP-21b Stage Exterior Proof (vs IMG_2042) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 1600, 900, samples=80, exposure=-0.25)
    setup_overcast_hdri(scene, strength=1.15)
    mats = build_all_materials(resolution="2k")

    # Two adjacent octagon stage-deck trapezoids mitred cleanly along the corner diagonal (matching IMG_2042)!
    # Segment A (foreground): boards run along tangent (U) parallel to the skirt wall; Segment B (far): turns 45° at mitre line!
    def add_mitred_stage_deck(mat):
        mesh = bpy.data.meshes.new("StageDeckMitred")
        # Mitre line runs from inner corner (-0.25, 0.95) out to outer corner (2.40, 0.95) -> wait: make it match IMG_2042 diagonal!
        # In camera view (looking +Y): left skirt runs along (-12 deg), foreground deck runs along +Y, turning 45 deg right/back at y=0.95!
        verts = [
            # Seg A (foreground trapezoid, boards along segment direction (-sin12, cos12))
            (-2.6, -2.0, 0.0), (2.6, -2.0, 0.0), (2.6, 0.75, 0.0), (-0.55, 0.75, 0.0),
            # Seg B (adjacent octagon segment meeting at 45° mitre seam along y=0.75 from x=-0.55 to x=2.6)
            (-0.55, 0.75, 0.0), (2.6, 0.75, 0.0), (1.1, 3.8, 0.0), (-2.6, 3.8, 0.0),
        ]
        faces = [(0, 1, 2, 3), (4, 5, 6, 7)]
        mesh.from_pydata(verts, [], faces)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        # Scale = 2.0 m per tile (10 planks per 2 m = 20 cm plank width!)
        # Seg A: U runs along board length (parallel to skirt/rail, ~Y), V runs across boards (~X)
        th_a = math.radians(-12.0)
        ua = Vector((-math.sin(th_a), math.cos(th_a)))
        va = Vector((math.cos(th_a), math.sin(th_a)))
        # Seg B: turns 45° clockwise along next octagon edge!
        th_b = math.radians(33.0)
        ub = Vector((-math.sin(th_b), math.cos(th_b)))
        vb = Vector((math.cos(th_b), math.sin(th_b)))
        for fi, poly in enumerate(mesh.polygons):
            u_dir, v_dir = (ua, va) if fi == 0 else (ub, vb)
            for li in poly.loop_indices:
                vco = mesh.vertices[mesh.loops[li].vertex_index].co
                p2 = Vector((vco.x, vco.y))
                uv_layer.data[li].uv = (p2.dot(u_dir) / 2.0, p2.dot(v_dir) / 2.0)
        mesh.update()
        obj = bpy.data.objects.new("StageDeckMitred", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(mat)
        return obj

    add_mitred_stage_deck(mats["mat_ext_stage_deck_chevron"])
    # Vivid light green horizontal clapboard octagon skirt wall on left + netted thatch band + mossy thatch body above!
    add_box("SkirtWall", (3.2, 0.25, 1.05), (-1.45, 0.9, 0.525), rot=(0, 0, math.radians(-12)), mat=mats["mat_ext_skirt_green"], uv_tile=(1.2, 1.2))
    add_box("NettedThatch", (3.2, 0.30, 1.45), (-1.40, 1.15, 1.72), rot=(math.radians(16), 0, math.radians(-12)), mat=mats["mat_ext_thatch_netted"], uv_tile=(1.6, 1.6))
    add_box("MossyThatch", (3.0, 0.30, 2.20), (-1.30, 1.65, 3.40), rot=(math.radians(16), 0, math.radians(-12)), mat=mats["mat_ext_thatch_mossy"], uv_tile=(1.6, 1.6))

    # Stage railings on right (white top cap + sage-green mid slats + dark Zaans-green posts!)
    for rx in (-0.8, 0.6, 2.0):
        add_box(f"RailPost_{rx}", (0.09, 0.09, 1.05), (rx + 1.1, 0.35 + rx * 0.45, 0.52), mat=mats["mat_ext_zaans_green"], uv_tile=(1.0, 1.0))
    add_box("RailTopCap", (3.6, 0.11, 0.07), (1.85, 0.65, 1.05), rot=(0, 0, math.radians(24)), mat=mats["mat_ext_rail_white"], uv_tile=(1.0, 1.0))
    add_box("RailMidSlat1", (3.6, 0.06, 0.12), (1.85, 0.65, 0.72), rot=(0, 0, math.radians(24)), mat=mats["mat_ext_skirt_green"], uv_tile=(1.0, 1.0))
    add_box("RailMidSlat2", (3.6, 0.06, 0.12), (1.85, 0.65, 0.42), rot=(0, 0, math.radians(24)), mat=mats["mat_ext_skirt_green"], uv_tile=(1.0, 1.0))

    # Emerald Zaans-green tail beam & diagonal winding wheel with crimson-red rim + white grips!
    add_box("TailBeam", (0.28, 0.28, 3.6), (0.25, 0.65, 2.15), rot=(math.radians(-18), math.radians(-14), 0), mat=mats["mat_ext_zaans_green"], uv_tile=(1.0, 1.0))
    # Winding wheel ring (red rim + green spokes + white grip handles!)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.92, minor_radius=0.045, location=(0.88, 0.75, 1.65), rotation=(0, math.radians(90), math.radians(-12)))
    wrim = bpy.context.active_object
    wrim.data.materials.append(mats["mat_ext_wheel_red"])
    for k in range(8):
        th = math.pi * k / 4.0
        add_box(f"Spoke_{k}", (0.04, 0.07, 1.82), (0.88, 0.75, 1.65), rot=(th, 0, math.radians(-12)), mat=mats["mat_ext_zaans_green"], uv_tile=(1.0, 1.0))
        add_box(f"Grip_{k}", (0.05, 0.05, 0.24), (0.88 + 0.14, 0.75 + 0.92 * math.cos(th), 1.65 + 0.92 * math.sin(th)), rot=(0, math.radians(90), math.radians(-12)), mat=mats["mat_ext_rail_white"], uv_tile=(0.5, 0.5))

    cam_o = bpy.data.objects.new("StageCam", bpy.data.cameras.new("StageCam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    aim_camera(cam_o, (0.35, -2.55, 1.55), (0.05, 0.85, 1.25), lens_mm=22.0)
    scene.render.filepath = str(TMP_DIR / "diorama_stage.png")
    bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B2: Shed, Pantiles, 'DE KAT' Sign, Drying Racks & Sail Proof (vs IMG_2065)
    # =========================================================================
    print("\n=== Phase B2: Rendering WP-21b Shed & Sail Proof (vs IMG_2065) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 1600, 900, samples=80, exposure=-0.25)
    setup_overcast_hdri(scene, strength=1.15)
    mats = build_all_materials(resolution="2k")

    # Ground wharf deck + black-tarred shed wall + terracotta red pantile pitched roof + Zaans-green bargeboard trim
    add_box("WharfDeck", (12.0, 6.0, 0.15), (0.0, 0.5, -0.075), mat=mats["mat_ext_stage_deck_chevron"], uv_tile=(2.2, 2.2))
    add_box("ShedWall", (6.8, 0.35, 3.2), (0.8, 1.2, 1.6), mat=mats["mat_ext_tarred_boarding"], uv_tile=(2.0, 2.0))
    add_box("ShedRoof", (7.4, 3.6, 0.16), (0.8, 2.2, 3.95), rot=(math.radians(-34), 0, 0), mat=mats["mat_ext_red_pantiles"], uv_tile=(2.0, 2.0))
    add_box("GableTrim", (7.4, 0.16, 0.18), (0.8, 0.92, 3.15), mat=mats["mat_ext_zaans_green"], uv_tile=(1.0, 1.0))

    # Zaans-green vertical shed door + white trim frame
    add_box("DoorFrame", (1.28, 0.10, 2.15), (2.25, 1.01, 1.08), mat=mats["mat_ext_rail_white"], uv_tile=(1.0, 1.0))
    add_box("ShedDoor", (1.14, 0.08, 2.04), (2.25, 0.98, 1.05), mat=mats["mat_ext_shed_door"], uv_tile=(1.0, 1.2))

    # Real 1:1 perspective-rectified 'DE KAT' fascia sign board!
    add_box("SignBack", (2.15, 0.06, 0.44), (0.15, 0.95, 2.18), mat=mats["mat_ext_zaans_green"], uv_tile=(1.0, 1.0))
    add_planar_panel("DeKatSign", 2.10, 0.40, (0.15, 0.915, 2.18), (0, 0, 0), mats["mat_ext_dekat_sign"])

    # Drying shed annex on left with 1:1 rectified white chalk drying racks!
    add_box("DryRoof", (3.2, 2.4, 0.14), (-3.8, 1.2, 2.55), rot=(math.radians(-22), 0, 0), mat=mats["mat_ext_red_pantiles"], uv_tile=(1.8, 1.8))
    add_box("DryTrim", (3.2, 0.14, 0.14), (-3.8, 0.25, 2.18), mat=mats["mat_ext_zaans_green"], uv_tile=(1.0, 1.0))
    add_planar_panel("DryRacks", 2.85, 1.85, (-3.8, 0.35, 1.10), (0, 0, 0), mats["mat_ext_drying_racks"])

    # Russet-brown weathered sailcloth panel angled above the roof (matching IMG_2065 sail swatch!)
    add_box("SailStock", (0.22, 0.22, 5.2), (-0.8, 1.4, 4.9), rot=(0, math.radians(-38), 0), mat=mats["mat_sail_lattice_wood"], uv_tile=(1.0, 1.0))
    add_planar_panel("SailClothSample", 4.6, 1.45, (-0.3, 1.32, 4.7), (0, math.radians(52), 0), mats["mat_ext_sailcloth_brown"])

    cam_o = bpy.data.objects.new("ShedCam", bpy.data.cameras.new("ShedCam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    aim_camera(cam_o, (-0.45, -6.2, 2.35), (-0.25, 1.0, 2.25), lens_mm=30.0)
    scene.render.filepath = str(TMP_DIR / "diorama_shed.png")
    bpy.ops.render.render(write_still=True)
    print("Finished WP-21b Blender exterior proof renders.")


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
