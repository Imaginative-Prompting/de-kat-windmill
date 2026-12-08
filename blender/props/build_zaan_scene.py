#!/usr/bin/env python3
"""Build Blender Zaan environment library (water + grass + reed card clusters with LOD0/LOD1),
export app/public/env/foliage/reed_clusters.glb, and render a side-by-side diorama vs IMG_2065/2058.

Run via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill wp15 zaan water+reeds+grass" --kind stills -- \
    blender -b -P blender/props/build_zaan_scene.py
  python3 blender/props/build_zaan_scene.py --compose-only
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ZAAN_JSON = ROOT / "assets" / "env" / "zaan.json"
LIGHTING_JSON = ROOT / "assets" / "env" / "lighting.json"
BLEND_OUT = Path(__file__).resolve().parent / "zaan_env.blend"
REEDS_GLB = ROOT / "app" / "public" / "env" / "foliage" / "reed_clusters.glb"
REVIEW_DIR = ROOT / "review" / "env"


def compose_side_by_side() -> None:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    im_ref = ImageOps.exif_transpose(Image.open(ROOT / "data" / "capture-2026-11-30" / "IMG_2065.jpeg")).convert("RGB")
    rw, rh = im_ref.size
    # Bottom water + reeds + bank strip from IMG_2065
    ref_crop = im_ref.crop((int(0.02 * rw), int(0.68 * rh), int(0.98 * rw), rh))
    im_ren = Image.open(REVIEW_DIR / "zaan_diorama.png").convert("RGB")

    pw, ph = 840, 480
    canvas = Image.new("RGB", (pw * 2 + 32, ph + 120), (18, 20, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    except Exception:
        f_title = f_sub = ImageFont.load_default()

    draw.text((16, 12), "WP-15 Batch 2 — The Zaan: Water, Bank Reeds (CC0 Card Clusters, LOD0/LOD1) & Polder Grass", fill=(242, 244, 246), font=f_title)
    draw.text((16, 42), "Left: IMG_2065.jpeg bank/water/reeds crop  |  Right: Blender Cycles (overcast_30nov HDRI) water shader + crossed-card reeds + CC0 withered_grass", fill=(185, 195, 205), font=f_sub)

    ref_r = ref_crop.resize((pw, ph), Image.Resampling.LANCZOS)
    ren_r = im_ren.resize((pw, ph), Image.Resampling.LANCZOS)
    canvas.paste(ref_r, (12, 74))
    canvas.paste(ren_r, (pw + 20, 74))
    draw.rectangle((12, 74, 12 + pw - 1, 74 + ph - 1), outline=(80, 84, 90))
    draw.rectangle((pw + 20, 74, pw + 20 + pw - 1, 74 + ph - 1), outline=(80, 84, 90))
    draw.text((16, 74 + ph + 10), "footage (30 Nov) (IMG_2065.jpeg): murky Zaan water (#262619 shadow / #97a0af sky) + winter reeds", fill=(230, 235, 240), font=f_sub)
    draw.text((pw + 24, 74 + ph + 10), "WP-15 Zaan shader + reed_clusters.glb (18-36 tris LOD0 / 4-8 tris LOD1) + CC0 polder grass", fill=(230, 235, 240), font=f_sub)

    out_p = REVIEW_DIR / "zaan_water_reeds_side_by_side.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p}")


if "--compose-only" in sys.argv:
    compose_side_by_side()
    sys.exit(0)

import bmesh
import bpy
from mathutils import Matrix, Vector


def _img(rel_path: str, colorspace: str) -> bpy.types.Image:
    im = bpy.data.images.load(str((ROOT / rel_path).resolve()), check_existing=True)
    im.colorspace_settings.name = colorspace
    return im


def build_zaan_water_material(cfg: dict) -> bpy.types.Material:
    wb = cfg["water"]["blender"]
    wf = cfg["water"]["files"]["png_1k"]
    mat = bpy.data.materials.new(wb["material_name"])
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*wb["base_color_linear"], 1.0)
    bsdf.inputs["Roughness"].default_value = float(wb["roughness"])
    bsdf.inputs["IOR"].default_value = float(wb["ior"])
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(wb["specular_ior_level"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Two-scale wind-ripple normal maps blended cleanly (UV in metres)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    mp1 = nt.nodes.new("ShaderNodeMapping")
    mp1.inputs["Scale"].default_value = (1.0 / wb["normal_tile_m"][0], 1.0 / wb["normal_tile_m"][1], 1.0)
    nt.links.new(tc.outputs["UV"], mp1.inputs["Vector"])
    n1_tex = nt.nodes.new("ShaderNodeTexImage")
    n1_tex.image = _img(wf["normal"], "Non-Color")
    nt.links.new(mp1.outputs["Vector"], n1_tex.inputs["Vector"])

    mp2 = nt.nodes.new("ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (1.0 / wb["detail_tile_m"][0], 1.0 / wb["detail_tile_m"][1], 1.0)
    mp2.inputs["Rotation"].default_value = (0.0, 0.0, 0.62)
    nt.links.new(tc.outputs["UV"], mp2.inputs["Vector"])
    n2_tex = nt.nodes.new("ShaderNodeTexImage")
    n2_tex.image = _img(wf["detail_normal"], "Non-Color")
    nt.links.new(mp2.outputs["Vector"], n2_tex.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    mix.inputs[0].default_value = 0.42
    nt.links.new(n1_tex.outputs["Color"], mix.inputs[6])
    nt.links.new(n2_tex.outputs["Color"], mix.inputs[7])

    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = float(wb["normal_strength"]) + float(wb["detail_strength"]) * 0.45
    nt.links.new(mix.outputs[2], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    mat.use_fake_user = True
    return mat


def build_polder_grass_material(cfg: dict) -> bpy.types.Material:
    g = cfg["grass"]
    gf = g["files"]["png_2k"]
    mat = bpy.data.materials.new(g["blender_material"])
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0 / g["scale_m"][0], 1.0 / g["scale_m"][1], 1.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    bc = nt.nodes.new("ShaderNodeTexImage")
    bc.image = _img(gf["basecolor"], "sRGB")
    nt.links.new(mp.outputs["Vector"], bc.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeTexImage")
    ao.image = _img(gf["ao"], "Non-Color")
    nt.links.new(mp.outputs["Vector"], ao.inputs["Vector"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.35
    nt.links.new(bc.outputs["Color"], mix.inputs[6])
    nt.links.new(ao.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    r = nt.nodes.new("ShaderNodeTexImage")
    r.image = _img(gf["roughness"], "Non-Color")
    nt.links.new(mp.outputs["Vector"], r.inputs["Vector"])
    nt.links.new(r.outputs["Color"], bsdf.inputs["Roughness"])

    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = _img(gf["normal"], "Non-Color")
    nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.9
    nt.links.new(n.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    mat.use_fake_user = True
    return mat


def build_reed_card_material(cfg: dict) -> bpy.types.Material:
    r = cfg["reeds"]
    rf = r["files"]["png_1k"]
    mat = bpy.data.materials.new(r["blender_material"])
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bc = nt.nodes.new("ShaderNodeTexImage")
    bc.image = _img(rf["basecolor"], "sRGB")
    nt.links.new(bc.outputs["Color"], bsdf.inputs["Base Color"])

    # Alpha cutoff for crisp cutout leaves & glTF MASK compatibility
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = float(r["alpha_cutoff"])
    nt.links.new(bc.outputs["Alpha"], gt.inputs[0])
    nt.links.new(gt.outputs["Value"], bsdf.inputs["Alpha"])

    rt = nt.nodes.new("ShaderNodeTexImage")
    rt.image = _img(rf["roughness"], "Non-Color")
    nt.links.new(rt.outputs["Color"], bsdf.inputs["Roughness"])

    ntex = nt.nodes.new("ShaderNodeTexImage")
    ntex.image = _img(rf["normal"], "Non-Color")
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.inputs["Strength"].default_value = 0.75
    nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if hasattr(mat, "blend_method"):
        mat.blend_method = "CLIP"
    if hasattr(mat, "alpha_threshold"):
        mat.alpha_threshold = float(r["alpha_cutoff"])
    mat.use_backface_culling = False
    mat.use_fake_user = True
    return mat


def make_reed_cluster_mesh(name: str, n_cards: int, width: float, height: float, bends: int, seed: int, mat: bpy.types.Material) -> bpy.types.Object:
    """Create a phone-friendly crossed/curved reed-card cluster mesh with true UVs."""
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    for c in range(n_cards):
        ang = (math.pi * c / n_cards) + rng.uniform(-0.18, 0.18)
        ca, sa = math.cos(ang), math.sin(ang)
        ox = rng.uniform(-width * 0.14, width * 0.14)
        oy = rng.uniform(-width * 0.14, width * 0.14)
        w_c = width * rng.uniform(0.82, 1.12)
        h_c = height * rng.uniform(0.84, 1.08)
        curve = rng.uniform(-0.16, 0.16) * w_c
        tilt = rng.uniform(-0.12, 0.12) * h_c

        # Create vertical strip with `bends` vertical segments (1 for LOD1, 2-3 for LOD0)
        rows = []
        for r in range(bends + 1):
            v = r / bends
            z = v * h_c
            bow_perp = curve * math.sin(v * math.pi) + tilt * (v * v)
            row = []
            for s_idx, u in enumerate((0.0, 1.0)):
                along = (u - 0.5) * w_c
                x = ox + along * ca - bow_perp * sa
                y = oy + along * sa + bow_perp * ca
                vert = bm.verts.new((x, y, z))
                row.append((vert, u, v))
            rows.append(row)

        for r in range(bends):
            v00, u00, w00 = rows[r][0]
            v10, u10, w10 = rows[r][1]
            v11, u11, w11 = rows[r + 1][1]
            v01, u01, w01 = rows[r + 1][0]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            uvs = ((u00, w00), (u10, w10), (u11, w11), (u01, w01))
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    bmesh.ops.triangulate(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def main() -> None:
    cfg = json.loads(ZAAN_JSON.read_text())
    lighting = json.loads(LIGHTING_JSON.read_text())
    ov = [p for p in lighting["presets"] if p["id"] == "overcast_30nov"][0]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    m_water = build_zaan_water_material(cfg)
    m_grass = build_polder_grass_material(cfg)
    m_reeds = build_reed_card_material(cfg)

    # Build the 3 phone-friendly reed clusters (LOD0 & LOD1) for GLB export & Blender library
    cluster_defs = [
        ("reed_cluster_tall", 1.55, 1.35, 6, 3, 2, 1, 101),
        ("reed_cluster_medium", 1.20, 1.25, 4, 3, 2, 1, 202),
        ("reed_cluster_edge", 0.90, 1.10, 3, 3, 2, 1, 303),
    ]
    reed_objs = []
    for i, (cname, h, w, n0, b0, n1, b1, sd) in enumerate(cluster_defs):
        o0 = make_reed_cluster_mesh(f"{cname}_LOD0", n0, w, h, b0, sd, m_reeds)
        o0.location = (i * 2.2, 0.0, 0.0)
        o0["lod"] = 0
        o0["tris"] = len(o0.data.polygons)
        o1 = make_reed_cluster_mesh(f"{cname}_LOD1", n1, w, h, b1, sd + 10, m_reeds)
        o1.location = (i * 2.2, 2.2, 0.0)
        o1["lod"] = 1
        o1["tris"] = len(o1.data.polygons)
        reed_objs.extend([o0, o1])
        print(f"Built {cname}: LOD0={len(o0.data.polygons)} tris, LOD1={len(o1.data.polygons)} tris")

    # Save Blender Zaan env library (materials + reed clusters)
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    try:
        bpy.ops.file.make_paths_relative()
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    except Exception:
        pass

    # Export reed_clusters.glb for Three.js (phone-friendly!)
    REEDS_GLB.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in reed_objs:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(REEDS_GLB),
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_image_format="WEBP",
        export_image_quality=85,
    )
    print(f"Exported {REEDS_GLB} ({REEDS_GLB.stat().st_size / 1024:.1f} KB)")

    # Now build a quick bank diorama in-memory (don't overwrite zaan_env.blend!) and render under overcast_30nov
    for o in reed_objs:
        o.hide_render = True

    # Zaan river surface (Z = -0.36 m, UVs in metres!)
    bpy.ops.mesh.primitive_plane_add(size=180.0, location=(-60.0, 20.0, -0.36))
    water = bpy.context.active_object
    for loop in water.data.uv_layers.active.data:
        loop.uv.x *= 180.0
        loop.uv.y *= 180.0
    water.data.materials.append(m_water)

    # Sloped grassy bank on the right (rising from -0.45 m in water to +0.18 m grass dyke, UVs in metres!)
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    for iy in range(25):
        y = -10.0 + iy * 2.0
        for ix in range(10):
            x = -2.0 + ix * 1.4
            z = -0.48 + 0.68 * min(1.0, max(0.0, (x + 1.0) / 3.8)) + 0.04 * math.sin(y * 0.45 + x)
            bm.verts.new((x, y, z))
    bm.verts.ensure_lookup_table()
    for iy in range(24):
        for ix in range(9):
            v00 = bm.verts[iy * 10 + ix]
            v10 = bm.verts[iy * 10 + ix + 1]
            v11 = bm.verts[(iy + 1) * 10 + ix + 1]
            v01 = bm.verts[(iy + 1) * 10 + ix]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            for lp in f.loops:
                lp[uv_l].uv = (lp.vert.co.x, lp.vert.co.y)
    bank_me = bpy.data.meshes.new("Bank")
    bm.to_mesh(bank_me)
    bm.free()
    bank_me.materials.append(m_grass)
    bank = bpy.data.objects.new("Bank", bank_me)
    scene.collection.objects.link(bank)

    # Scatter instanced reed clusters along the waterline (x = -1.6 .. +1.8, y = -3 .. +30)
    rng = random.Random(3011)
    proto_meshes = [o.data for o in reed_objs if o.name.endswith("_LOD0")]
    for i in range(62):
        y = rng.uniform(-2.0, 28.0)
        x = rng.uniform(-1.5, 2.2)
        z = -0.40 + 0.35 * min(1.0, max(0.0, (x + 1.0) / 3.5))
        ob = bpy.data.objects.new(f"ReedInst_{i}", rng.choice(proto_meshes))
        ob.location = (x, y, z)
        ob.rotation_euler = (rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(0.0, math.tau))
        s = rng.uniform(0.78, 1.25)
        ob.scale = (s, s, s * rng.uniform(0.85, 1.15))
        scene.collection.objects.link(ob)

    # Setup Cycles Metal GPU + overcast_30nov HDRI
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 16
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = (d.type == "METAL")
        scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = float(ov["blender"]["exposure"])

    world = bpy.data.worlds.new("OvercastZaan")
    scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = float(ov["blender"]["strength"])
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str((ROOT / ov["blender"]["hdri_path"]).resolve()), check_existing=True)
    tint = ov["blender"]["tint_rgb"]
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    mix.inputs["B"].default_value = (*tint, 1.0)
    nt.links.new(env.outputs["Color"], mix.inputs["A"])
    nt.links.new(mix.outputs["Result"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Camera looking along the reed-lined Zaan bank
    cam_d = bpy.data.cameras.new("ZaanCam")
    cam_d.lens = 38.0
    cam = bpy.data.objects.new("ZaanCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = (-4.2, -5.5, 1.45)
    cam.rotation_euler = (Vector((-0.4, 8.0, 0.25)) - cam.location).to_track_quat("-Z", "Y").to_euler()

    scene.render.resolution_x = 1024
    scene.render.resolution_y = 585
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(REVIEW_DIR / "zaan_diorama.png")
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {scene.render.filepath}")


if __name__ == "__main__":
    main()
