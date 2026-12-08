#!/usr/bin/env python3
"""Render WP-15 side-by-side lit test of De Kat against IMG_2065.jpeg.

Opens blender/out/mill-grey.blend (read-only), temporarily maps WP-08 exterior PBR materials
in-memory, poses the exact IMG_2065 camera from match_cameras.json, renders both CC0 HDRI
presets (overcast_30nov + clearer_day) in Cycles Metal GPU, and composites a 3-way side-by-side:
  review/env/lighting_vs_img2065.png

Run via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill wp15 lighting test vs IMG_2065" --kind stills -- \
    blender -b -P blender/props/render_lit_test.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIGHTING_JSON = ROOT / "assets" / "env" / "lighting.json"
MILL_BLEND = ROOT / "blender" / "out" / "mill-grey.blend"
CAMERAS_JSON = ROOT / "blender" / "out" / "match_cameras.json"
IMG_2065 = ROOT / "data" / "capture-2026-11-30" / "IMG_2065.jpeg"
REVIEW_DIR = ROOT / "review" / "env"


def compose_comparison(renders: dict[str, Path], lighting: dict) -> Path:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    im_ref = ImageOps.exif_transpose(Image.open(IMG_2065)).convert("RGB")
    im_ov = Image.open(renders["overcast_30nov"]).convert("RGB")
    im_cl = Image.open(renders["clearer_day"]).convert("RGB")

    pw, ph = 640, 480
    panels = [
        ("photo (30 Nov) (IMG_2065.jpeg)", im_ref.resize((pw, ph), Image.Resampling.LANCZOS)),
        ("CC0 Overcast 30 Nov (kloofendal_misty_morning_puresky)", im_ov.resize((pw, ph), Image.Resampling.LANCZOS)),
        ("CC0 Clearer Dutch Day (kloofendal_48d_partly_cloudy_puresky)", im_cl.resize((pw, ph), Image.Resampling.LANCZOS)),
    ]

    canvas = Image.new("RGB", (pw * 3 + 40, ph + 130), (18, 20, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    except Exception:
        f_title = f_sub = ImageFont.load_default()

    draw.text((16, 12), "WP-15 Lighting Test — CC0 Pure-Sky HDRIs vs IMG_2065.jpeg (matched camera + WP-08 exterior materials)", fill=(242, 244, 246), font=f_title)
    sky = lighting["footage_sky_reference"]
    draw.text(
        (16, 42),
        f"IMG_2065 sampled sky: upper {sky['upper_sky']['srgb_hex']} / horizon {sky['horizon_sky']['srgb_hex']}  |  All HDRIs CC0 1.0 Universal (Poly Haven)  |  2K EXR (Blender) + 1K HDR (Web/Phone)",
        fill=(185, 195, 205),
        font=f_sub,
    )

    for i, (label, pim) in enumerate(panels):
        x = 12 + i * (pw + 8)
        canvas.paste(pim, (x, 76))
        draw.rectangle((x, 76, x + pw - 1, 76 + ph - 1), outline=(80, 84, 90))
        draw.text((x + 6, 76 + ph + 10), label, fill=(230, 235, 240), font=f_sub)

    out_p = REVIEW_DIR / "lighting_vs_img2065.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote 3-way lighting comparison: {out_p}")
    return out_p


if "--compose-only" in sys.argv:
    lighting = json.loads(LIGHTING_JSON.read_text())
    compose_comparison(
        {
            "overcast_30nov": REVIEW_DIR / "lit_overcast_30nov.png",
            "clearer_day": REVIEW_DIR / "lit_clearer_day.png",
        },
        lighting,
    )
    sys.exit(0)

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(ROOT / "blender" / "materials"))
from build_materials import build_all_materials


def cam_R_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    yb = math.radians(yaw_deg)
    pt = math.radians(pitch_deg)
    rl = math.radians(roll_deg)
    fwd = np.array([math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt)])
    world_up = np.array([0.0, 0.0, 1.0])
    right0 = np.cross(fwd, world_up)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    c, s = math.cos(rl), math.sin(rl)
    right = c * right0 + s * up0
    up = -s * right0 + c * up0
    return np.vstack([right, up, -fwd])


def configure_cycles(scene: bpy.types.Scene, samples: int = 48) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3

    used_gpu = False
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            if d.type == "METAL":
                d.use = True
                used_gpu = True
            else:
                d.use = False
        if used_gpu:
            scene.cycles.device = "GPU"
    except Exception:
        scene.cycles.device = "CPU"
    print(f"Cycles device: {'METAL GPU' if used_gpu else 'CPU'} (samples={samples})")

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Base Contrast"
    except Exception:
        pass
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"


def make_box_mapped_copy(mat: bpy.types.Material, scale_m: float = 1.5) -> bpy.types.Material:
    """Switch a WP-08 UV material to Object Box projection in-memory so un-UV'd grey-mill geometry renders cleanly."""
    nt = mat.node_tree
    if not nt:
        return mat
    tc = None
    mp = None
    for n in nt.nodes:
        if n.type == "TEX_COORD":
            tc = n
        elif n.type == "MAPPING":
            mp = n
        elif n.type == "TEX_IMAGE":
            n.projection = "BOX"
            n.projection_blend = 0.15
    if tc and mp:
        for l in list(nt.links):
            if l.to_node == mp and l.to_socket.name == "Vector":
                nt.links.remove(l)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        inv = 1.0 / max(scale_m, 0.1)
        mp.inputs["Scale"].default_value = (inv, inv, inv)
    return mat


def make_zaan_water_test_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("lit_test_zaan_water")
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    # Dark murky Zaan river slate-olive water, Fresnel reflection, wind ripple bump
    bsdf.inputs["Base Color"].default_value = (0.045, 0.052, 0.046, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["IOR"].default_value = 1.333
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.8
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_polder_grass_test_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("lit_test_grass")
    try:
        mat.use_nodes = True
    except AttributeError:
        pass
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.11, 0.14, 0.075, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92
    return mat


def apply_wp08_materials_to_mill() -> None:
    mats = build_all_materials(resolution="1k")
    slot_map = {
        "grey-thatch": (mats["mat_reed_thatch"], 1.62),
        "grey-shed": (mats["mat_black_tarred_boarding"], 2.0),
        "grey-roof": (mats["mat_red_pantiles"], 2.5),
        "grey-paint": (mats["mat_mill_green_dark"], 1.0),
        "grey-paint-light": (mats["mat_mill_green_light"], 1.0),
        "grey-sail": (mats["mat_cotton_sailcloth_brown"], 0.8),
        "grey-wood": (mats["mat_weathered_oak"], 1.2),
        "grey-wood-dark": (mats["mat_sail_lattice_wood"], 1.0),
        "grey-cog": (mats["mat_weathered_oak_dusted"], 1.2),
        "grey-iron": (mats["mat_cast_iron"], 0.5),
        "grey-stone": (mats["mat_granite"], 1.0),
    }
    prepared = {}
    for gname, (m, sc) in slot_map.items():
        prepared[gname] = make_box_mapped_copy(m, sc)
    prepared["grey-water"] = make_zaan_water_test_mat()
    prepared["grey-ground"] = make_polder_grass_test_mat()

    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data:
            continue
        for i, slot in enumerate(obj.material_slots):
            if slot.material and slot.material.name in prepared:
                obj.material_slots[i].material = prepared[slot.material.name]


def setup_hdri_world(scene: bpy.types.Scene, preset: dict) -> None:
    b = preset["blender"]
    world = bpy.data.worlds.new(f"World_{preset['id']}")
    scene.world = world
    try:
        world.use_nodes = True
    except AttributeError:
        pass
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = float(b["strength"])

    env = nt.nodes.new("ShaderNodeTexEnvironment")
    img = bpy.data.images.load(str((ROOT / b["hdri_path"]).resolve()), check_existing=True)
    env.image = img

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(float(b["rotation_z_deg"])))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])

    # Apply subtle colour-temperature tint if specified
    tint = b.get("tint_rgb", [1.0, 1.0, 1.0])
    if tint != [1.0, 1.0, 1.0]:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*tint, 1.0)
        nt.links.new(env.outputs["Color"], mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bg.inputs["Color"])
    else:
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])

    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.view_settings.exposure = float(b["exposure"])


def main() -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    lighting = json.loads(LIGHTING_JSON.read_text())
    cams = json.loads(CAMERAS_JSON.read_text())
    c2065 = cams["2065"]

    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene
    configure_cycles(scene, samples=48)
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100

    cap_obj = bpy.data.objects.get("part:cap")
    if cap_obj is not None:
        cap_obj.matrix_basis = cap_obj.matrix_basis @ Matrix.Rotation(math.radians(c2065["cap_yaw_deg"]), 4, "Z")
    ws_obj = bpy.data.objects.get("part:windshaft")
    if ws_obj is not None:
        ws_obj.matrix_basis = ws_obj.matrix_basis @ Matrix.Rotation(math.radians(c2065["sail_roll_deg"]), 4, "Z")

    apply_wp08_materials_to_mill()

    bpy.ops.mesh.primitive_plane_add(size=800.0, location=(-160.0, 0.0, -0.365))
    ext_water = bpy.context.active_object
    ext_water.name = "LitTestWaterHorizon"
    ext_water.data.materials.append(bpy.data.materials["lit_test_zaan_water"])

    cam_data = bpy.data.cameras.new("Cam2065")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = float(c2065["f_mm"])
    cam_data.clip_start = 0.5
    cam_data.clip_end = 2000.0
    cam = bpy.data.objects.new("Cam2065", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    R_wc = cam_R_from_ypr(*c2065["ypr"])
    R_cw = R_wc.T
    p = c2065["pos"]
    cam.matrix_world = Matrix((
        (R_cw[0, 0], R_cw[0, 1], R_cw[0, 2], p[0]),
        (R_cw[1, 0], R_cw[1, 1], R_cw[1, 2], p[1]),
        (R_cw[2, 0], R_cw[2, 1], R_cw[2, 2], p[2]),
        (0.0, 0.0, 0.0, 1.0),
    ))

    for preset in lighting["presets"]:
        setup_hdri_world(scene, preset)
        out_img = REVIEW_DIR / f"lit_{preset['id']}.png"
        scene.render.filepath = str(out_img)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {out_img}")


if __name__ == "__main__":
    main()
