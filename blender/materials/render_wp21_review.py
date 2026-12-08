#!/usr/bin/env python3
"""Render WP-21 footage-derived runner-area PBR proof & side-by-side comparison against IMG_2036.

Two phases:
  1. Blender Cycles (Metal GPU via gpu.py):
       blender -b -P blender/materials/render_wp21_review.py
     Renders:
       - Studio swatches (sphere + true-scale flat tile) for all 11 WP-21 variants + boosted weathered-oak
       - Ground-floor open chalk runner material proof diorama from two angles matching IMG_2036 f57 & f258
  2. System Python PIL compositor:
       python3 blender/materials/render_wp21_review.py --compose-only
     Outputs:
       - review/materials/wp21_runners_side_by_side_img2036.png
       - review/materials/wp21_materials_sheet.png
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
TMP_DIR = ROOT / "local" / "material-refs" / "_wp21_tmp"

F57_REF = ROOT / "review" / "texture" / "IMG_2036" / "frame-00057.png"
F258_REF = ROOT / "local" / "material-refs" / "ref_2036_f258_redstripe.png"

SWATCH_SPECS = [
    ("runner-granite-red", "face", "16a. Granite Runner Face (red marks, IMG_2036 f258)"),
    ("runner-granite-red", "rim", "16b. Granite Runner Rim (tileable, IMG_2036 f144)"),
    ("chalk-bed-curb", "bed", "17a. Chalk-Buried Bed (IMG_2036 f258)"),
    ("chalk-bed-curb", "curb", "17b. Chalk-Dusted Curb Wall (IMG_2036 f57)"),
    ("runner-floor-boards", "default", "18. Ground-Floor Boards (IMG_2036 f57)"),
    ("runner-post-timber", "default", "19. Rough-Hewn Oak Post (IMG_2036 f57)"),
    ("runner-barrier-rope", "rope", "20a. Hemp Barrier Rope (IMG_2036 f57)"),
    ("runner-barrier-rope", "danger-sign", "20b. Rectified DANGER Sign (IMG_2036 f57)"),
    ("runner-info-plaque", "default", "21. Rectified English Plaque (IMG_2036 f57)"),
    ("runner-lamp", "glass", "22a. Frosted Lantern Glass (emissive, f57)"),
    ("runner-lamp", "brass", "22b. Tarnished Brass Frame (f57)"),
    ("weathered-oak", "default", "Fix: Weathered Oak Clean (boosted normal)"),
    ("weathered-oak", "chalk-dusted", "Fix: Weathered Oak Chalk-Dusted (boosted)"),
]


def run_compose_only() -> None:
    from PIL import Image, ImageDraw, ImageFont

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
        font_sub = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font_title = font_sub = font_sm = ImageFont.load_default()

    # 1. Side-by-side comparison vs IMG_2036 (f57 wide + f258 red runner face)
    pw, ph = 960, 540
    hdr = 52
    bar = 34
    pad = 16
    cw = pad * 3 + pw * 2
    ch = hdr + pad * 3 + (ph + bar) * 2
    canvas = Image.new("RGB", (cw, ch), (22, 23, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "WP-21 Footage-Derived PBR Material Proof vs the 4K IMG_2036 (De Kat Ground-Floor Open Chalk Runners)",
        fill=(242, 240, 232),
        font=font_title,
    )

    panels = [
        (0, 0, F57_REF, "REAL FOOTAGE: IMG_2036 frame 57 (1.90 s) — Runners, Chalk Bed, Floor, Post, Plaque, Rope, Lamp"),
        (1, 0, TMP_DIR / "diorama_f57.png", "BLENDER CYCLES: WP-21 Footage-Derived PBR Proof Diorama (all 7 WP-21 materials + boosted oak)"),
        (0, 1, F258_REF, "REAL FOOTAGE: IMG_2036 frame 258 (8.60 s) — Granite Runner Face with Red Marks & Swept Chalk Bed"),
        (1, 1, TMP_DIR / "diorama_f258.png", "BLENDER CYCLES: WP-21 Close-Up (Granite Face + Red Stripes, Rolling Rim, Chalk Bed, Plaque, Lamp)"),
    ]
    for col, row, pth, label in panels:
        x = pad + col * (pw + pad)
        y = hdr + pad + row * (ph + bar + pad)
        im = Image.open(pth).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, y + bar))
        draw.rectangle([x, y, x + pw, y + bar], fill=(38, 40, 46))
        draw.text((x + 10, y + 6), label, fill=(238, 234, 222), font=font_sm)

    out_sbs = REVIEW_DIR / "wp21_runners_side_by_side_img2036.png"
    canvas.save(out_sbs, optimize=True)
    print(f"Wrote {out_sbs} ({canvas.size[0]}x{canvas.size[1]})")

    # 2. WP-21 Materials Sheet (+ boosted weathered-oak verification)
    cols = 4
    rows = math.ceil(len(SWATCH_SPECS) / cols)
    tw, th = 480, 300
    sh_hdr = 56
    sh_bar = 30
    sh_pad = 12
    sw_w = sh_pad * (cols + 1) + cols * tw
    sw_h = sh_hdr + sh_pad * (rows + 1) + rows * (th + sh_bar)
    sheet = Image.new("RGB", (sw_w, sw_h), (24, 25, 28))
    sdraw = ImageDraw.Draw(sheet)
    sdraw.text(
        (sh_pad, 14),
        "WP-21 Footage-Derived PBR Materials (7 materials / 11 variants) + Fixed Weathered-Oak Normal Relief",
        fill=(242, 240, 232),
        font=font_title,
    )
    for idx, (mid, vid, title) in enumerate(SWATCH_SPECS):
        r, c = divmod(idx, cols)
        x = sh_pad + c * (tw + sh_pad)
        y = sh_hdr + sh_pad + r * (th + sh_bar + sh_pad)
        sp = TMP_DIR / f"swatch_{mid}_{vid}.png"
        if sp.exists():
            im = Image.open(sp).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(im, (x, y + sh_bar))
        sdraw.rectangle([x, y, x + tw, y + sh_bar], fill=(40, 42, 48))
        sdraw.text((x + 8, y + 6), title, fill=(235, 232, 220), font=font_sm)

    out_sheet = REVIEW_DIR / "wp21_materials_sheet.png"
    sheet.save(out_sheet, optimize=True)
    print(f"Wrote {out_sheet} ({sheet.size[0]}x{sheet.size[1]})")


# ---------------------------------------------------------------------------
# Blender Cycles rendering
# ---------------------------------------------------------------------------

def run_blender_renders() -> None:
    import bmesh
    import bpy
    from mathutils import Euler, Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_materials import build_all_materials, build_single_material

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 64, exposure: float = -0.25) -> None:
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

    def set_uv_scale(mat, sx: float, sy: float) -> None:
        for n in mat.node_tree.nodes:
            if n.type == "MAPPING":
                n.inputs["Scale"].default_value = (sx, sy, 1.0)
                break

    def clone_mat_scaled(base_mat, suffix: str, sx: float, sy: float):
        m = base_mat.copy()
        m.name = f"{base_mat.name}_{suffix}"
        set_uv_scale(m, sx, sy)
        return m

    def add_box(name, size, loc, rot=(0, 0, 0), mat=None, uv_tile=(1.0, 1.0)):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
        obj = bpy.context.active_object
        obj.name = name
        obj.scale = size
        bpy.ops.object.transform_apply(scale=True)
        # Box-project UVs scaled to metres
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        uv_layer = bm.loops.layers.uv.verify()
        for f in bm.faces:
            n = f.normal
            ax = abs(n.x)
            ay = abs(n.y)
            az = abs(n.z)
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
        """Single quad facing -Y with exact [0..1] UV (u left->right, v bottom->top) for plaques/signs."""
        mesh = bpy.data.meshes.new(name)
        verts = [(-w / 2, 0.0, -h / 2), (w / 2, 0.0, -h / 2), (w / 2, 0.0, h / 2), (-w / 2, 0.0, h / 2)]
        mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for i, loop in enumerate(mesh.loops):
            uv_layer.data[i].uv = uvs[i]
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = rot
        obj.data.materials.append(mat)
        return obj

    def add_runner_stone(name, loc, rot_z, face_mat, rim_mat, radius=0.825, width=0.42):
        """True-scale Ø 1.65 m x 0.42 m cylindrical granite edge runner with planar disc face UVs & tiled rim UVs."""
        segs = 64
        bm = bmesh.new()
        # Cylinder axis along X (so runner rolls around Y/Z); circular faces at x = -width/2 and +width/2
        ring_l = []
        ring_r = []
        for i in range(segs):
            th = 2.0 * math.pi * i / segs
            y = radius * math.cos(th)
            z = radius * math.sin(th)
            ring_l.append(bm.verts.new((-width / 2, y, z)))
            ring_r.append(bm.verts.new((+width / 2, y, z)))

        # Side rim faces (mat slot 1)
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((ring_l[i], ring_l[j], ring_r[j], ring_r[i]))
            f.material_index = 1
            f.smooth = True

        # Left & right circular disc faces (mat slot 0)
        f_l = bm.faces.new(list(reversed(ring_l)))
        f_l.material_index = 0
        f_r = bm.faces.new(ring_r)
        f_r.material_index = 0

        # Bevel sharp rim edges slightly so light catches real chipped granite edge!
        bm.edges.ensure_lookup_table()
        rim_edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.link_faces[0].material_index != e.link_faces[1].material_index]
        bmesh.ops.bevel(bm, geom=rim_edges, offset=0.025, segments=2, affect="EDGES", clamp_overlap=True)

        uv_layer = bm.loops.layers.uv.verify()
        circ = 2.0 * math.pi * radius
        for f in bm.faces:
            if f.material_index == 0:
                # Planar 1:1 disc UV centered at (0.5, 0.5)
                for loop in f.loops:
                    co = loop.vert.co
                    u = 0.5 + (co.y / (2.0 * radius))
                    v = 0.5 + (co.z / (2.0 * radius))
                    loop[uv_layer].uv = (u, v)
            else:
                # Cylindrical rim UV: 1.0 m tile around circumference
                for loop in f.loops:
                    co = loop.vert.co
                    th = math.atan2(co.z, co.y)
                    u = (th / (2.0 * math.pi)) * circ
                    v = (co.x + width / 2) / 1.0
                    loop[uv_layer].uv = (u, v)

        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (0.0, 0.0, rot_z)
        obj.data.materials.append(face_mat)
        obj.data.materials.append(rim_mat)
        return obj

    def add_cylinder_uv(name, radius, height, loc, mat, segs=64, tile_m=1.5, cap_mat=None):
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

    def aim_camera(cam_obj, pos, target, lens_mm=28.0):
        cam_obj.location = Vector(pos)
        direction = Vector(target) - Vector(pos)
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam_obj.data.lens = lens_mm
        cam_obj.data.clip_start = 0.05
        cam_obj.data.clip_end = 100.0

    # =========================================================================
    # PHASE A: Individual WP-21 + boosted weathered-oak studio swatches
    # =========================================================================
    print("=== Phase A: Rendering 13 studio swatches ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 480, 300, samples=40, exposure=-0.35)

    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.14, 0.145, 0.155, 1.0)
    bg.inputs["Strength"].default_value = 0.75

    # Warm raking key (reveals normal relief clearly!) + soft cool fill
    key_d = bpy.data.lights.new("Key", type="AREA")
    key_d.energy = 110.0
    key_d.size = 1.4
    key_d.color = (1.0, 0.94, 0.86)
    key_o = bpy.data.objects.new("Key", key_d)
    bpy.context.collection.objects.link(key_o)
    key_o.location = (2.1, -1.8, 1.9)
    key_o.rotation_euler = (Vector((0, 0, 0.35)) - key_o.location).to_track_quat("-Z", "Y").to_euler()

    fill_d = bpy.data.lights.new("Fill", type="AREA")
    fill_d.energy = 38.0
    fill_d.size = 2.5
    fill_d.color = (0.85, 0.91, 1.0)
    fill_o = bpy.data.objects.new("Fill", fill_d)
    bpy.context.collection.objects.link(fill_o)
    fill_o.location = (-2.2, -1.5, 1.4)
    fill_o.rotation_euler = (Vector((0, 0, 0.35)) - fill_o.location).to_track_quat("-Z", "Y").to_euler()

    # Neutral studio backdrop floor
    bg_mat = bpy.data.materials.new("StudioFloor")
    bg_mat.use_nodes = True
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.095, 0.10, 1.0)
    bg_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.92
    add_box("Floor", (8.0, 8.0, 0.05), (0.0, 0.0, -0.025), mat=bg_mat)

    # Sphere (left) + Flat 1:1 swatch card (right)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.38, location=(-0.48, 0.0, 0.38))
    sphere = bpy.context.active_object
    bpy.ops.object.shade_smooth()

    swatch_card = add_planar_panel("SwatchCard", 0.78, 0.78, (0.48, 0.05, 0.42), (math.radians(-8.0), 0.0, math.radians(-12.0)), bg_mat)

    cam_d = bpy.data.cameras.new("Cam")
    cam_o = bpy.data.objects.new("Cam", cam_d)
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
        # For non-tiled plaques/signs/glass, make card face camera straighter & hide sphere distortion or show both cleanly
        out_p = TMP_DIR / f"swatch_{mid}_{vid}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)

    # =========================================================================
    # PHASE B: Ground-Floor Open Chalk Runner Material Proof Diorama (IMG_2036)
    # =========================================================================
    print("\n=== Phase B: Rendering WP-21 Runner Proof Diorama (f57 + f258 views) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 1600, 900, samples=96, exposure=-0.38)

    mats = build_all_materials(resolution="2k")

    # Dark enclosed mill interior world with subtle cool overcast doorway fill
    world = bpy.data.worlds.new("DeKatInterior")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.06, 0.065, 0.075, 1.0)
    bg.inputs["Strength"].default_value = 0.22

    # 1. Ground floor chalk-dusted boards (6 m x 6 m, 2.0 m physical tile)
    add_box("GroundFloor", (7.0, 7.0, 0.08), (0.0, 0.5, -0.04), mat=mats["mat_runner_floor_boards"], uv_tile=(2.0, 2.0))

    # 2. Chalk-buried runner bed + plastered chalk-dusted curb pedestal (Ø 2.55 m, height 0.72 m)
    add_cylinder_uv(
        "RunnerBedAndCurb",
        radius=1.28,
        height=0.72,
        loc=(-0.35, 1.35, 0.36),
        mat=mats["mat_chalk_curb"],
        segs=72,
        tile_m=1.5,
        cap_mat=mats["mat_chalk_bed"],
    )
    # Wooden outer curb rim lip (chalk-dusted oak ring)
    add_cylinder_uv(
        "CurbWoodRim",
        radius=1.30,
        height=0.06,
        loc=(-0.35, 1.35, 0.73),
        mat=mats["mat_weathered_oak_dusted"],
        segs=72,
        tile_m=1.2,
        cap_mat=mats["mat_chalk_bed"],
    )

    # 3. Central vertical king-shaft (koningspil) + iron hub + two Ø 1.65 m granite runners!
    add_cylinder_uv("KingShaft", radius=0.22, height=3.8, loc=(-0.35, 1.35, 2.45), mat=mats["mat_weathered_oak_dusted"], segs=16, tile_m=1.5)
    # Horizontal iron axle beam carrying both runners
    add_box("RunnerAxle", (1.65, 0.14, 0.14), (-0.35, 1.35, 1.56), rot=(0, 0, math.radians(-18)), mat=mats["mat_cast_iron"], uv_tile=(0.5, 0.5))
    # Wooden sweeper arm dragging along chalk bed
    add_box("SweepArm", (0.09, 1.15, 0.10), (-0.35, 0.80, 0.80), rot=(0, 0, math.radians(22)), mat=mats["mat_weathered_oak_dusted"], uv_tile=(1.0, 1.0))

    # Primary foreground runner (angled ~18 deg like IMG_2036 so both face with red marks and rolling rim show!)
    add_runner_stone(
        "RunnerStone_Front",
        loc=(-0.82, 1.18, 0.75 + 0.825),
        rot_z=math.radians(32.0),
        face_mat=mats["mat_runner_granite_face_red"],
        rim_mat=mats["mat_runner_granite_rim"],
    )
    # Second runner opposite on the bed (Runner A face!)
    add_runner_stone(
        "RunnerStone_Back",
        loc=(0.14, 1.54, 0.75 + 0.825),
        rot_z=math.radians(212.0),
        face_mat=mats["mat_runner_granite_face_a"],
        rim_mat=mats["mat_runner_granite_rim"],
    )
    # Iron axle nut cap on front runner face
    add_cylinder_uv("AxleHubCap", radius=0.11, height=0.52, loc=(-0.82, 1.18, 1.575), mat=mats["mat_cast_iron"], segs=24, tile_m=0.4)
    bpy.data.objects["AxleHubCap"].rotation_euler = (0.0, math.radians(90.0), math.radians(32.0))

    # 4. Right foreground heavy rough-hewn oak post + REAL rectified English info plaque!
    post_loc = (1.18, -0.35, 1.75)
    add_box("RightForegroundPost", (0.34, 0.34, 3.5), post_loc, rot=(0, 0, math.radians(-14)), mat=mats["mat_runner_post_timber"], uv_tile=(0.8, 1.2))
    # Wooden plaque backing board + 1:1 perspective-rectified plaque face facing camera
    pl_rot = (0.0, 0.0, math.radians(-22.0))
    add_box("PlaqueBack", (0.56, 0.03, 0.69), (1.02, -0.50, 1.24), rot=pl_rot, mat=mats["mat_weathered_oak"], uv_tile=(0.6, 0.6))
    add_planar_panel("PlaqueFace", 0.55, 0.68, (1.01, -0.518, 1.24), pl_rot, mats["mat_runner_info_plaque"])

    # Additional structural timber posts & background mill walls (shows boosted weathered-oak normal relief!)
    add_box("BackWall", (8.0, 0.25, 4.0), (0.0, 3.8, 2.0), mat=mats["mat_weathered_oak_dusted"], uv_tile=(2.0, 2.0))
    add_box("LeftWall", (0.25, 7.0, 4.0), (-2.9, 1.0, 2.0), mat=mats["mat_weathered_oak_dusted"], uv_tile=(2.0, 2.0))
    add_box("RightWall", (0.25, 7.0, 4.0), (3.0, 1.0, 2.0), mat=mats["mat_weathered_oak"], uv_tile=(2.0, 2.0))
    add_box("CeilingBeam1", (7.0, 0.28, 0.32), (0.0, 0.4, 3.15), mat=mats["mat_weathered_oak_dusted"], uv_tile=(2.0, 0.8))
    add_box("CeilingBeam2", (7.0, 0.28, 0.32), (0.0, 1.9, 3.15), mat=mats["mat_weathered_oak"], uv_tile=(2.0, 0.8))
    add_box("LeftBackPost", (0.30, 0.30, 3.5), (-1.95, 2.35, 1.75), mat=mats["mat_runner_post_timber"], uv_tile=(0.8, 1.2))
    add_box("RightBackPost", (0.30, 0.30, 3.5), (1.65, 2.55, 1.75), mat=mats["mat_runner_post_timber"], uv_tile=(0.8, 1.2))

    # 5. Foreground visitor barrier rope + wooden stanchions + REAL rectified DANGER placard!
    add_cylinder_uv("RopePostL", radius=0.055, height=0.95, loc=(-1.35, -0.60, 0.475), mat=mats["mat_runner_post_timber"], segs=16, tile_m=0.8)
    add_cylinder_uv("RopePostM", radius=0.055, height=0.95, loc=(0.05, -0.58, 0.475), mat=mats["mat_runner_post_timber"], segs=16, tile_m=0.8)

    # Catenary barrier rope mesh (smooth tube with proper tileable UVs)
    rope_pts = [(-1.35, -0.60, 0.82), (-0.65, -0.65, 0.72), (0.05, -0.58, 0.82), (0.55, -0.49, 0.74), (1.02, -0.38, 0.82)]
    curve_data = bpy.data.curves.new("BarrierRopeCurve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.022
    curve_data.bevel_resolution = 8
    spline = curve_data.splines.new("NURBS")
    spline.points.add(len(rope_pts) - 1)
    for i, (rx, ry, rz) in enumerate(rope_pts):
        spline.points[i].co = (rx, ry, rz, 1.0)
    spline.use_endpoint_u = True
    rope_obj = bpy.data.objects.new("BarrierRope", curve_data)
    bpy.context.collection.objects.link(rope_obj)
    rope_mat = clone_mat_scaled(mats["mat_runner_barrier_rope"], "rope", 12.0, 2.0)
    rope_obj.data.materials.append(rope_mat)

    # Hanging DANGER skull-and-crossbones sign on left rope span (clearly visible bottom-left like IMG_2036!)
    dg_rot = (math.radians(4.0), 0.0, math.radians(14.0))
    add_box("DangerBack", (0.31, 0.012, 0.165), (-0.82, -0.64, 0.67), rot=dg_rot, mat=mats["mat_weathered_oak"], uv_tile=(0.4, 0.4))
    add_planar_panel("DangerSign", 0.30, 0.16, (-0.82, -0.648, 0.67), dg_rot, mats["mat_runner_danger_sign"])

    # 6. Hanging Antique Brass & Glowing Frosted-Glass Lantern (upper right, matching IMG_2036!)
    lx, ly, lz = 0.78, 0.45, 2.38
    # Hanging chain/rod
    add_cylinder_uv("LampRod", radius=0.012, height=0.80, loc=(lx, ly, lz + 0.56), mat=mats["mat_runner_lamp_brass"], segs=12, tile_m=0.3)
    # Brass pyramidal cap & base
    add_box("LampCap", (0.24, 0.24, 0.06), (lx, ly, lz + 0.16), mat=mats["mat_runner_lamp_brass"], uv_tile=(0.3, 0.3))
    add_box("LampBase", (0.22, 0.22, 0.04), (lx, ly, lz - 0.16), mat=mats["mat_runner_lamp_brass"], uv_tile=(0.3, 0.3))
    # 4 Brass corner posts
    for sx in (-0.095, 0.095):
        for sy in (-0.095, 0.095):
            add_box(f"LampPost_{sx}_{sy}", (0.022, 0.022, 0.30), (lx + sx, ly + sy, lz), mat=mats["mat_runner_lamp_brass"], uv_tile=(0.3, 0.3))
    # 4 Emissive Frosted Glass panes (1:1 UV)
    add_planar_panel("LampGlass_Front", 0.175, 0.27, (lx, ly - 0.092, lz), (0, 0, 0), mats["mat_runner_lamp_glass"])
    add_planar_panel("LampGlass_Back", 0.175, 0.27, (lx, ly + 0.092, lz), (0, 0, math.pi), mats["mat_runner_lamp_glass"])
    add_planar_panel("LampGlass_Left", 0.175, 0.27, (lx - 0.092, ly, lz), (0, 0, -math.pi / 2), mats["mat_runner_lamp_glass"])
    add_planar_panel("LampGlass_Right", 0.175, 0.27, (lx + 0.092, ly, lz), (0, 0, math.pi / 2), mats["mat_runner_lamp_glass"])

    # Warm 2700K tungsten light emanating from the hanging lantern!
    lamp_pt = bpy.data.lights.new("LanternWarmLight", type="POINT")
    lamp_pt.energy = 320.0
    lamp_pt.color = (1.0, 0.77, 0.48)
    lamp_pt.shadow_soft_size = 0.18
    lamp_pt_o = bpy.data.objects.new("LanternWarmLight", lamp_pt)
    bpy.context.collection.objects.link(lamp_pt_o)
    lamp_pt_o.location = (lx, ly - 0.18, lz - 0.05)

    # Secondary overhead warm work-lamp above the runner bed (matches warm yellow pool on bed & runner in IMG_2036)
    warm2 = bpy.data.lights.new("BedWarmLight", type="AREA")
    warm2.energy = 240.0
    warm2.size = 0.75
    warm2.color = (1.0, 0.80, 0.54)
    warm2_o = bpy.data.objects.new("BedWarmLight", warm2)
    bpy.context.collection.objects.link(warm2_o)
    warm2_o.location = (-0.55, 0.15, 2.75)
    warm2_o.rotation_euler = (Vector((-0.45, 1.15, 0.90)) - warm2_o.location).to_track_quat("-Z", "Y").to_euler()

    # Soft cool overcast daylight entering from doorway behind/left of camera (balances shadows authentically!)
    day_d = bpy.data.lights.new("DoorwayOvercast", type="AREA")
    day_d.energy = 280.0
    day_d.size = 2.6
    day_d.color = (0.86, 0.92, 1.0)
    day_o = bpy.data.objects.new("DoorwayOvercast", day_d)
    bpy.context.collection.objects.link(day_o)
    day_o.location = (-1.6, -2.9, 1.85)
    day_o.rotation_euler = (Vector((0.1, 1.0, 1.0)) - day_o.location).to_track_quat("-Z", "Y").to_euler()

    cam_d = bpy.data.cameras.new("MainCam")
    cam_o = bpy.data.objects.new("MainCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o

    # View 1: Wide visitor POV matching IMG_2036 frame 57 (runners, chalk bed/curb, floor, rope+DANGER, post+plaque, lamp)
    aim_camera(cam_o, (-0.18, -2.72, 1.44), (0.04, 0.88, 1.22), lens_mm=22.0)
    scene.render.filepath = str(TMP_DIR / "diorama_f57.png")
    bpy.ops.render.render(write_still=True)

    # View 2: Closer hero view of the granite runner face with red marks + rolling rim + swept chalk bed (matching IMG_2036 f258)
    aim_camera(cam_o, (-1.18, -0.78, 1.46), (-0.42, 1.25, 1.38), lens_mm=34.0)
    scene.render.filepath = str(TMP_DIR / "diorama_f258.png")
    bpy.ops.render.render(write_still=True)
    print("Finished Blender WP-21 proof renders.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compose-only", action="store_true", help="Composite review PNGs with PIL (run under system python3)")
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
