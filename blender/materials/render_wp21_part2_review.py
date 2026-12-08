#!/usr/bin/env python3
"""Render WP-21 Part 2 review stills:
  - 12 studio swatches (traced runner-granite-red face/face-a/rim + red-room-pigment + chopping-tub + kapperij-timber)
  - Ground-floor Kapperij + Red Room material proof diorama vs IMG_2053 (t=76.0s & t=12.67s)

Run:
  1. Blender Cycles (Metal GPU via gpu.py):
       blender -b -P blender/materials/render_wp21_part2_review.py
  2. System Python PIL compositor:
       python3 blender/materials/render_wp21_part2_review.py --compose-only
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
TMP_DIR = ROOT / "local" / "material-refs" / "_wp21_p2_tmp"

F_TUB_REF = ROOT / "local" / "material-refs" / "wp21_part2" / "i2053_chopping_tub.png"
F_RED_REF = ROOT / "local" / "material-refs" / "wp21_part2" / "i2053_redroom.png"

SWATCH_SPECS = [
    ("runner-granite-red", "face", "16a. Runner B Face — Traced Red X + Axle (IMG_2053/2036)"),
    ("runner-granite-red", "face-a", "16b. Runner A Face — Traced Red X + Axle (IMG_2036)"),
    ("runner-granite-red", "rim", "16c. Runner Rim — Pale Cream-Grey Stone (IMG_2036)"),
    ("red-room-pigment", "runner-ochre", "23a. Red Room Ochre/Red Runner Granite (IMG_2053)"),
    ("red-room-pigment", "bed-ochre", "23b. Red Room Ochre Cracked Bed (IMG_2053)"),
    ("red-room-pigment", "stain-overlay", "23c. Red Room Pigment Stain Overlay RGBA (IMG_2053)"),
    ("chopping-tub", "staves", "24a. Chopping Tub Oak Staves & Hoops (IMG_2053)"),
    ("chopping-tub", "interior-red", "24b. Chopping Tub Terracotta Interior (IMG_2053)"),
    ("chopping-tub", "iron-ratchet", "24c. Chopping Tub Forged Iron Ratchet (IMG_2053)"),
    ("kapperij-timber", "beam", "25a. Kapperij Mortised Oak Stamp Beam (IMG_2053)"),
    ("kapperij-timber", "floor-stained", "25b. Kapperij Red-Splashed Floor Boards (IMG_2053)"),
    ("kapperij-timber", "wall-boards", "25c. Kapperij Interior Wall Boarding (IMG_2053)"),
]


def run_compose_only() -> None:
    from PIL import Image, ImageDraw, ImageFont

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font_title = font_sm = ImageFont.load_default()

    # 1. Side-by-side IMG_2053 (Kapperij chopping tub & timber + Red Room ochre/red stone)
    pw, ph = 960, 540
    hdr, bar, pad = 52, 34, 16
    cw = pad * 3 + pw * 2
    ch = hdr + pad * 3 + (ph + bar) * 2
    canvas = Image.new("RGB", (cw, ch), (22, 23, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "WP-21 Part 2: Remaining Ground-Floor Materials from the 4K IMG_2053 (Kapperij & Red Room)",
        fill=(242, 240, 232),
        font=font_title,
    )
    panels = [
        (0, 0, F_TUB_REF, "REAL FOOTAGE: IMG_2053 @ 76.0 s — Chopping Tub, Mortised Oak Frame & Red-Splashed Floor"),
        (1, 0, TMP_DIR / "diorama_kapperij.png", "BLENDER CYCLES: WP-21 Kapperij Proof (tub staves, red interior, iron ratchet, beam, floor, wall)"),
        (0, 1, F_RED_REF, "REAL FOOTAGE: IMG_2053 @ 12.67 s — Red Room Ochre/Red Encrusted Runner & Cracked Bed"),
        (1, 1, TMP_DIR / "diorama_redroom.png", "BLENDER CYCLES: WP-21 Red Room Proof (ochre/red runner, cracked ochre bed & pigment stain overlay)"),
    ]
    for col, row, pth, label in panels:
        x = pad + col * (pw + pad)
        y = hdr + pad + row * (ph + bar + pad)
        im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + pw, y + bar], fill=(38, 40, 46))
        draw.text((x + 10, y + 6), label, fill=(238, 234, 222), font=font_sm)

    out_sbs = REVIEW_DIR / "wp21_groundfloor_img2053_side_by_side.png"
    canvas.save(out_sbs, optimize=True)
    print(f"Wrote {out_sbs} ({canvas.size[0]}x{canvas.size[1]})")

    # 2. Swatch sheet (12 variants: 3x4) WITH Footage Frame Swatch chip beside rendered material swatch chip!
    cols = 4
    rows = 3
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
        "WP-21 Part 2 Swatches + Frame vs Material Colour Chips (Runner Red X, Red Room, Chopping Tub, Kapperij)",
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

        # Bottom colour comparison strip: [Frame Swatch] beside [Material Render Swatch]
        manifest = json.loads((ASSETS_DIR / mid / "material.json").read_text())
        var = next(v for v in manifest["variants"] if v["id"] == vid)
        fy = y + sh_bar + th
        sdraw.rectangle([x, fy, x + tw, fy + sh_foot], fill=(32, 34, 38))
        frame_hex = var.get("frame_swatch_hex", var.get("achieved_median_srgb_hex", "#808080"))
        mat_hex = var.get("achieved_median_srgb_hex", "#808080")
        # Sample actual rendered card center median from the Cycles swatch still for honest rendered chip!
        rend_hex = mat_hex
        if sp.exists():
            import numpy as np
            arr = np.asarray(Image.open(sp).convert("RGB"), dtype=np.uint8)
            # Right flat swatch card sits around x=[58%..84%], y=[28%..72%]
            h_s, w_s = arr.shape[:2]
            crop = arr[int(h_s * 0.30):int(h_s * 0.70), int(w_s * 0.60):int(w_s * 0.84)]
            rm = np.median(crop.reshape(-1, 3), axis=0)
            rend_hex = "#{:02x}{:02x}{:02x}".format(int(rm[0]), int(rm[1]), int(rm[2]))

        # Draw Footage Frame Swatch chip (left) + Material Albedo & Cycles Render chips (right)
        sdraw.rectangle([x + 8, fy + 6, x + 52, fy + sh_foot - 6], fill=hex_rgb(frame_hex), outline=(180, 180, 180))
        sdraw.text((x + 58, fy + 10), f"Frame {frame_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 178, fy + 6, x + 222, fy + sh_foot - 6], fill=hex_rgb(mat_hex), outline=(180, 180, 180))
        sdraw.text((x + 228, fy + 10), f"Map {mat_hex}", fill=(225, 222, 212), font=font_sm)
        sdraw.rectangle([x + 336, fy + 6, x + 380, fy + sh_foot - 6], fill=hex_rgb(rend_hex), outline=(180, 180, 180))
        sdraw.text((x + 386, fy + 10), f"Lit {rend_hex}", fill=(225, 222, 212), font=font_sm)

    out_sh = REVIEW_DIR / "wp21_part2_materials_sheet.png"
    sheet.save(out_sh, optimize=True)
    print(f"Wrote {out_sh} ({sheet.size[0]}x{sheet.size[1]})")


def run_blender_renders() -> None:
    import bmesh
    import bpy
    from mathutils import Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_materials import build_all_materials, build_single_material

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 64, exposure: float = -0.35) -> None:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transparent_max_bounces = 8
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

    def aim_camera(cam_obj, pos, target, lens_mm=28.0):
        cam_obj.location = Vector(pos)
        cam_obj.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam_obj.data.lens = lens_mm
        cam_obj.data.clip_start = 0.05
        cam_obj.data.clip_end = 100.0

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

    def add_cylinder_uv(name, radius, height, loc, mat, segs=64, tile_m=1.0, cap_mat=None):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=height)
        uv_layer = bm.loops.layers.uv.verify()
        circ = 2.0 * math.pi * radius
        for f in bm.faces:
            if abs(f.normal.z) > 0.7:
                f.material_index = 1 if cap_mat is not None else 0
                for loop in f.loops:
                    co = loop.vert.co
                    loop[uv_layer].uv = (co.x / tile_m + 0.5, co.y / tile_m + 0.5)
            else:
                f.material_index = 0
                f.smooth = True
                for loop in f.loops:
                    co = loop.vert.co
                    th = math.atan2(co.y, co.x)
                    loop[uv_layer].uv = ((th / (2.0 * math.pi)) * (circ / tile_m), (co.z + height / 2) / tile_m)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = loc
        obj.data.materials.append(mat)
        if cap_mat is not None:
            obj.data.materials.append(cap_mat)
        return obj

    # =========================================================================
    # PHASE A: 12 Studio Swatches
    # =========================================================================
    print("=== Phase A: Rendering 12 WP-21 Part 2 studio swatches ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 480, 300, samples=40, exposure=-0.35)

    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.14, 0.145, 0.155, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.75

    for lname, en, sz, col, loc in (
        ("Key", 110.0, 1.4, (1.0, 0.94, 0.86), (2.1, -1.8, 1.9)),
        ("Fill", 38.0, 2.5, (0.85, 0.91, 1.0), (-2.2, -1.5, 1.4)),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy, ld.size, ld.color = en, sz, col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, 0.35)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    bg_mat = bpy.data.materials.new("StudioFloor")
    bg_mat.use_nodes = True
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.095, 0.10, 1.0)
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.92
    add_box("Floor", (8.0, 8.0, 0.05), (0.0, 0.0, -0.025), mat=bg_mat)

    # Underlying oak backdrop card for BLEND overlay swatch visibility!
    oak_under = build_single_material(
        json.loads((ASSETS_DIR / "weathered-oak" / "material.json").read_text()),
        json.loads((ASSETS_DIR / "weathered-oak" / "material.json").read_text())["variants"][0],
        resolution="2k",
    )
    under_card = add_planar_panel("UnderCard", 0.78, 0.78, (0.48, 0.065, 0.42), (math.radians(-8.0), 0.0, math.radians(-12.0)), oak_under)
    under_card.hide_render = True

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
        is_ov = variant.get("alpha_mode", manifest["pbr"]["alpha_mode"]) == "BLEND"
        under_card.hide_render = not is_ov
        sphere.data.materials.clear()
        sphere.data.materials.append(mat)
        swatch_card.data.materials.clear()
        swatch_card.data.materials.append(mat)
        scene.render.filepath = str(TMP_DIR / f"swatch_{mid}_{vid}.png")
        bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B1: Kapperij Chopping Tub & Timber Material Proof (IMG_2053 t=76s)
    # =========================================================================
    print("\n=== Phase B1: Rendering Kapperij Material Proof (IMG_2053) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 1600, 900, samples=96, exposure=-0.52)
    mats = build_all_materials(resolution="2k")

    world = bpy.data.worlds.new("KapperijWorld")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.04, 0.042, 0.048, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.16

    # Floor & walls
    add_box("KapFloor", (5.5, 5.5, 0.08), (0.0, 0.6, -0.04), mat=mats["mat_kapperij_floor"], uv_tile=(1.8, 1.8))
    add_box("KapBackWall", (5.5, 0.2, 3.6), (0.0, 2.5, 1.8), mat=mats["mat_kapperij_wall"], uv_tile=(1.5, 1.5))
    add_box("KapLeftWall", (0.2, 5.5, 3.6), (-2.1, 0.5, 1.8), mat=mats["mat_kapperij_wall"], uv_tile=(1.5, 1.5))

    # Chopping tub: outer oak staves cylinder + recessed vivid terracotta red interior cylinder + flat top red rim + iron ratchet ring!
    tub_x, tub_y = 0.05, 0.55
    # Hollow tub mesh built cleanly with outer staves (mat 0) + inner & rim red-stained wood (mat 1)
    bm = bmesh.new()
    segs = 48
    r_out, r_in, h_tub, z_bot = 0.48, 0.425, 0.78, 0.06
    o_bot, o_top, i_top, i_bot = [], [], [], []
    for k in range(segs):
        th = 2.0 * math.pi * k / segs
        c, s = math.cos(th), math.sin(th)
        o_bot.append(bm.verts.new((r_out * c, r_out * s, z_bot)))
        o_top.append(bm.verts.new((r_out * c, r_out * s, z_bot + h_tub)))
        i_top.append(bm.verts.new((r_in * c, r_in * s, z_bot + h_tub)))
        i_bot.append(bm.verts.new((r_in * c, r_in * s, z_bot + 0.14)))
    for k in range(segs):
        kn = (k + 1) % segs
        f_out = bm.faces.new((o_bot[k], o_bot[kn], o_top[kn], o_top[k]))
        f_out.material_index = 0
        f_out.smooth = True
        f_rim = bm.faces.new((o_top[k], o_top[kn], i_top[kn], i_top[k]))
        f_rim.material_index = 1
        f_in = bm.faces.new((i_top[k], i_top[kn], i_bot[kn], i_bot[k]))
        f_in.material_index = 1
        f_in.smooth = True
    f_fl = bm.faces.new(list(reversed(i_bot)))
    f_fl.material_index = 1
    uv_l = bm.loops.layers.uv.verify()
    circ = 2.0 * math.pi * r_out
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            th = math.atan2(co.y, co.x)
            lp[uv_l].uv = ((th / (2.0 * math.pi)) * (circ / 0.9), (co.z - z_bot) / 0.9)
    m_tub = bpy.data.meshes.new("ChoppingTub")
    bm.to_mesh(m_tub)
    bm.free()
    o_tub = bpy.data.objects.new("ChoppingTub", m_tub)
    bpy.context.collection.objects.link(o_tub)
    o_tub.location = (tub_x, tub_y, 0.0)
    o_tub.data.materials.append(mats["mat_chopping_tub_staves"])
    o_tub.data.materials.append(mats["mat_chopping_tub_interior"])

    # Forged iron toothed ratchet gear ring encircling base of tub!
    add_cylinder_uv("RatchetBase", 0.56, 0.07, (tub_x, tub_y, 0.035), mats["mat_chopping_tub_iron"], segs=48, tile_m=0.5)
    for k in range(36):
        th = 2.0 * math.pi * k / 36
        tx = tub_x + 0.54 * math.cos(th)
        ty = tub_y + 0.54 * math.sin(th)
        add_box(f"Tooth_{k}", (0.04, 0.06, 0.08), (tx, ty, 0.08), rot=(0, 0, th + 0.3), mat=mats["mat_chopping_tub_iron"], uv_tile=(0.3, 0.3))

    # Heavy mortised oak kapperij stamp frame (posts + wide top guide beam + 4 wooden stamp shafts with iron chisels!)
    add_box("KapPostL", (0.28, 0.32, 3.0), (-0.72, tub_y, 1.5), mat=mats["mat_kapperij_beam"], uv_tile=(1.2, 1.2))
    add_box("KapPostR", (0.28, 0.32, 3.0), (0.82, tub_y, 1.5), mat=mats["mat_kapperij_beam"], uv_tile=(1.2, 1.2))
    add_box("KapHeadBeam", (1.85, 0.36, 0.78), (0.05, tub_y, 2.08), mat=mats["mat_kapperij_beam"], uv_tile=(1.2, 1.2))
    for i, sx in enumerate((-0.26, -0.09, 0.09, 0.26)):
        add_box(f"StampWood_{i}", (0.09, 0.09, 1.25), (tub_x + sx, tub_y, 1.55), mat=mats["mat_kapperij_beam"], uv_tile=(0.8, 1.2))
        add_box(f"StampIron_{i}", (0.045, 0.03, 0.58), (tub_x + sx, tub_y, 0.92), mat=mats["mat_chopping_tub_iron"], uv_tile=(0.4, 0.4))

    # Cool Dutch window light from left + subtle warm interior bounce from right (matching moody IMG_2053 t=76s!)
    for lname, en, sz, col, loc, tgt in (
        ("WindowLeft", 210.0, 1.6, (0.88, 0.94, 1.0), (-1.85, -0.4, 1.65), (0.1, 0.6, 0.65)),
        ("InteriorWarm", 95.0, 1.2, (1.0, 0.80, 0.55), (1.7, -0.9, 2.2), (0.0, 0.55, 0.7)),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy, ld.size, ld.color = en, sz, col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()

    cam_o = bpy.data.objects.new("KapCam", bpy.data.cameras.new("KapCam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    aim_camera(cam_o, (-0.18, -1.75, 1.72), (0.04, 0.55, 0.92), lens_mm=24.0)
    scene.render.filepath = str(TMP_DIR / "diorama_kapperij.png")
    bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B2: Red Room Ochre/Red Runner & Cracked Bed Proof (IMG_2053 t=12.67s)
    # =========================================================================
    print("\n=== Phase B2: Rendering Red Room Material Proof (IMG_2053) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 1600, 900, samples=96, exposure=-0.52)
    mats = build_all_materials(resolution="2k")

    world = bpy.data.worlds.new("RedRoomWorld")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.04, 0.032, 0.025, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.16

    # Red Room bed (pale cracked cream-ochre stone) + curb
    add_cylinder_uv("RedBed", 1.22, 0.65, (0.0, 0.85, 0.325), mats["mat_chalk_curb"], segs=64, tile_m=1.5, cap_mat=mats["mat_red_room_bed"])
    # Ochre-yellow crust + dark red iron-oxide band granite runner standing on Red Room bed!
    rr = add_cylinder_uv("RedRunner", 0.78, 0.38, (0.22, 0.85, 0.65 + 0.78), mats["mat_red_room_runner"], segs=64, tile_m=1.4, cap_mat=mats["mat_red_room_runner"])
    rr.rotation_euler = (0.0, math.radians(90.0), math.radians(48.0))
    # Back dark oak timber wall + pigment-stain RGBA overlay layered on the oak timber
    add_box("RedBackWall", (5.5, 0.2, 3.6), (0.0, 2.7, 1.8), mat=mats["mat_weathered_oak"], uv_tile=(1.6, 1.6))
    add_planar_panel("StainOverlayTest", 2.2, 1.8, (-0.35, 2.58, 1.35), (0.0, 0.0, 0.0), mats["mat_red_room_stain_overlay"])
    add_box("RedFloor", (5.5, 5.5, 0.08), (0.0, 0.5, -0.04), mat=mats["mat_kapperij_floor"], uv_tile=(1.8, 1.8))

    # Warm amber Red Room interior lamp (matching IMG_2053 t=12.67s!) + subtle cool glass bounce from right
    for lname, en, sz, col, loc, tgt in (
        ("RedRoomWarm", 240.0, 1.1, (1.0, 0.78, 0.48), (-0.7, -0.6, 2.35), (0.15, 0.85, 0.9)),
        ("WindowCool", 85.0, 1.4, (0.72, 0.86, 1.0), (1.8, -0.8, 1.6), (0.1, 0.85, 1.0)),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy, ld.size, ld.color = en, sz, col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector(tgt) - lo.location).to_track_quat("-Z", "Y").to_euler()

    cam_o = bpy.data.objects.new("RedCam", bpy.data.cameras.new("RedCam"))
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o
    aim_camera(cam_o, (-0.55, -1.55, 1.55), (0.08, 0.85, 1.05), lens_mm=26.0)
    scene.render.filepath = str(TMP_DIR / "diorama_redroom.png")
    bpy.ops.render.render(write_still=True)
    print("Finished WP-21 Part 2 Blender proof renders.")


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
