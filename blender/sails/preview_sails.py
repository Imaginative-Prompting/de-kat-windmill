#!/usr/bin/env python3
"""Render WP-20 WP-20 stage stills of all 8 sail settings + side-by-sides vs IMG_2038/2039/2051.

Exercises the exact integration path (opening mill-grey.blend read-only, replacing part:sails children
with build_sails(dims, ...)), renders all 8 real Dutch sail settings from the stage, renders angle-matched
views for IMG_2038, IMG_2039 and IMG_2051, and verifies LOD0 vs LOD1 GLB export budgets.

Run via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library \
    --label "windmill wp20 sails preview + 8 settings" --kind stills -- \
    blender -b -P blender/sails/preview_sails.py
  python3 blender/sails/preview_sails.py --compose-only
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIMS_JSON = ROOT / "blender" / "dimensions.json"
MILL_BLEND = ROOT / "blender" / "out" / "mill-grey.blend"
LIGHTING_JSON = ROOT / "assets" / "env" / "lighting.json"
REVIEW_DIR = ROOT / "review" / "sails"


def compose_sheets() -> None:
    from PIL import Image, ImageDraw, ImageFont

    SETTINGS = ("vol", "duikertje", "lange_halve", "halve", "hoge_lijn", "stormeindje", "bare", "geknipte_nagels")
    SETTING_LABELS = {
        "vol": ("Vol zeil", "Full sail (~100% cloth)", 1.00),
        "duikertje": ("Duikertje", "Outer corner reefed (~85% cloth)", 0.85),
        "lange_halve": ("Lange halve", "Diagonal long half (~65% cloth)", 0.65),
        "halve": ("Halve", "Half sail (~50% cloth)", 0.50),
        "hoge_lijn": ("Hoge lijn", "Narrow strip for strong wind (~32% cloth)", 0.32),
        "stormeindje": ("Stormeindje", "Small storm tip pocket (~15% cloth)", 0.15),
        "bare": ("Blote benen", "Furled cloth, leading boards on (0% cloth)", 0.00),
        "geknipte_nagels": ("Blote benen & geknipte nagels", "Furled cloth, leading boards removed", 0.00),
    }

    stats = json.loads((REVIEW_DIR / "sails_stats.json").read_text())
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
        f_small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except Exception:
        f_title = f_sub = f_small = ImageFont.load_default()

    # 1. All 8 settings from the stage (4 x 2 grid)
    cw, ch = 540, 360
    sheet = Image.new("RGB", (cw * 4 + 40, ch * 2 + 128), (18, 20, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (16, 12),
        "WP-20 Detailed Oud-Hollands Sails — All 8 Real Dutch Settings Seen From the Stage",
        fill=(242, 244, 246),
        font=f_title,
    )
    l0, l1 = stats["lod0"], stats["lod1"]
    draw.text(
        (16, 42),
        f"Span 21.80 m | 26 instanced bars @ 0.35 m ({l0['instanced_bar_instances']} instances of 1 mesh) | Twist 22->3 deg | "
        f"LOD0 active: {l0['active_tris_4_sails']} tris ({stats['glb_lod0_kb']:.0f} KB GLB) | LOD1: {l1['active_tris_4_sails']} tris ({stats['glb_lod1_kb']:.0f} KB GLB)",
        fill=(185, 195, 205),
        font=f_sub,
    )

    for idx, s in enumerate(SETTINGS):
        r, c = divmod(idx, 4)
        x0 = 8 + c * (cw + 8)
        y0 = 78 + r * (ch + 20)
        im = Image.open(REVIEW_DIR / f"setting_{s}.png").convert("RGB").resize((cw, ch - 34), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0))
        draw.rectangle((x0, y0, x0 + cw - 1, y0 + ch - 35), outline=(74, 78, 84))
        nl, desc, frac = SETTING_LABELS[s]
        draw.text((x0 + 6, y0 + ch - 30), f"{idx + 1}. {s} ({nl}) — {desc}", fill=(235, 238, 242), font=f_small)
    sheet.save(REVIEW_DIR / "all_8_settings_stage.png", optimize=True)
    print(f"Wrote {REVIEW_DIR / 'all_8_settings_stage.png'}")

    # 2. Side-by-side comparisons against IMG_2038, IMG_2039, and IMG_2051
    pairs = [
        ("compare_img2038.png", "local/material-refs/ref_2038_sail_stage.png", "render_2038.png", "IMG_2038.mov (stage passing clearance, sail #3, zwichtlijnen & 3 board dots)"),
        ("compare_img2039.png", "local/material-refs/ref_2039_sail_up.png", "render_2039.png", "IMG_2039.mov (looking up from stage, sail #4, 26 bars, bare inner bays, 4 dots)"),
        ("compare_img2051.png", "local/material-refs/ref_2051_sails_close.png", "render_2051.png", "IMG_2051.mov (close-up sail #2, white numeral + cleat disc, brown cloth, zwichtlijnen)"),
    ]
    for out_name, ref_rel, ren_name, caption in pairs:
        im_ref = Image.open(ROOT / ref_rel).convert("RGB")
        im_ren = Image.open(REVIEW_DIR / ren_name).convert("RGB")
        # Fit both to equal height 560
        th = 560
        rw = int(im_ref.width * th / im_ref.height)
        nw = int(im_ren.width * th / im_ren.height)
        im_ref_r = im_ref.resize((rw, th), Image.Resampling.LANCZOS)
        im_ren_r = im_ren.resize((nw, th), Image.Resampling.LANCZOS)
        comp = Image.new("RGB", (rw + nw + 32, th + 100), (18, 20, 22))
        cd = ImageDraw.Draw(comp)
        cd.text((14, 12), f"WP-20 Sails Side-by-Side — {caption}", fill=(242, 244, 246), font=f_title)
        cd.text((14, 42), "Left: 4K footage (30 Nov)  |  Right: WP-20 blender/sails/sails.py (Cycles Metal GPU, overcast_30nov HDRI, vol setting)", fill=(185, 195, 205), font=f_sub)
        comp.paste(im_ref_r, (12, 70))
        comp.paste(im_ren_r, (rw + 20, 70))
        cd.rectangle((12, 70, 12 + rw - 1, 70 + th - 1), outline=(74, 78, 84))
        cd.rectangle((rw + 20, 70, rw + 20 + nw - 1, 70 + th - 1), outline=(74, 78, 84))
        comp.save(REVIEW_DIR / out_name, optimize=True)
        print(f"Wrote {REVIEW_DIR / out_name}")


if "--compose-only" in sys.argv:
    compose_sheets()
    sys.exit(0)

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(ROOT / "blender" / "sails"))
sys.path.insert(0, str(ROOT / "blender" / "materials"))
from build_materials import build_all_materials  # noqa: E402
from sails import SETTINGS, build_sails, set_sail_setting  # noqa: E402


def configure_cycles(scene: bpy.types.Scene, samples: int = 44) -> None:
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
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


def setup_overcast_world(scene: bpy.types.Scene) -> None:
    lighting = json.loads(LIGHTING_JSON.read_text())
    ov = [p for p in lighting["presets"] if p["id"] == "overcast_30nov"][0]
    world = bpy.data.worlds.new("SailsOvercast")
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
    mix.inputs[0].default_value = 1.0
    mix.inputs[7].default_value = (*tint, 1.0)
    nt.links.new(env.outputs["Color"], mix.inputs[6])
    nt.links.new(mix.outputs[2], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.view_settings.exposure = float(ov["blender"]["exposure"])


def apply_exterior_wp08(wp08: dict) -> None:
    slot_map = {
        "grey-thatch": wp08["mat_reed_thatch"],
        "grey-shed": wp08["mat_black_tarred_boarding"],
        "grey-roof": wp08["mat_red_pantiles"],
        "grey-paint": wp08["mat_mill_green_dark"],
        "grey-paint-light": wp08["mat_mill_green_light"],
        "grey-wood": wp08["mat_weathered_oak"],
        "grey-wood-dark": wp08["mat_sail_lattice_wood"],
        "grey-iron": wp08["mat_cast_iron"],
    }
    for m in slot_map.values():
        if not m.node_tree:
            continue
        tc = mp = None
        for n in m.node_tree.nodes:
            if n.type == "TEX_COORD":
                tc = n
            elif n.type == "MAPPING":
                mp = n
            elif n.type == "TEX_IMAGE":
                n.projection = "BOX"
                n.projection_blend = 0.15
        if tc and mp:
            for l in list(m.node_tree.links):
                if l.to_node == mp and l.to_socket.name == "Vector":
                    m.node_tree.links.remove(l)
            m.node_tree.links.new(tc.outputs["Object"], mp.inputs["Vector"])
            mp.inputs["Scale"].default_value = (0.7, 0.7, 0.7)

    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data:
            continue
        for i, sl in enumerate(obj.material_slots):
            if sl.material and sl.material.name in slot_map:
                obj.material_slots[i].material = slot_map[sl.material.name]


def remove_subtree(obj: bpy.types.Object) -> None:
    for ch in list(obj.children):
        remove_subtree(ch)
    bpy.data.objects.remove(obj, do_unlink=True)


def collect_subtree(obj: bpy.types.Object) -> list[bpy.types.Object]:
    out = [obj]
    for ch in obj.children:
        out.extend(collect_subtree(ch))
    return out


def export_standalone_sails_glbs(dims: dict) -> dict:
    """Verify both LOD0 (with instanced bars + all 8 switchable settings) and LOD1 export cleanly to GLB."""
    stats_out = {}
    for lod in (0, 1):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        res = build_sails(dims, setting="vol", include_all_settings=(lod == 0), lod=lod)
        # Ensure all 8 setting meshes are exported into the LOD0 GLB so the app can switch them live!
        set_sail_setting(res, "vol", for_gltf_export=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in collect_subtree(res["root"]):
            o.select_set(True)
        glb = REVIEW_DIR / f"sails_preview_lod{lod}.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(glb),
            export_format="GLB",
            use_selection=True,
            export_extras=True,
            export_image_format="WEBP",
            export_image_quality=78,
        )
        kb = glb.stat().st_size / 1024.0
        stats_out[f"lod{lod}"] = res["stats"]
        stats_out[f"glb_lod{lod}_kb"] = round(kb, 1)
        print(f"Exported standalone LOD{lod} sails GLB: {glb.name} ({kb:.1f} KB), stats={res['stats']}")
    return stats_out


def main() -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    dims = json.loads(DIMS_JSON.read_text())

    # 1. Verify standalone LOD0 & LOD1 GLBs first
    stats = export_standalone_sails_glbs(dims)
    (REVIEW_DIR / "sails_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    # 2. Open mill-grey.blend (read-only), wire our build_sails() directly onto part:sails!
    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene
    configure_cycles(scene, samples=44)
    setup_overcast_world(scene)

    wp08 = build_all_materials(resolution="1k")
    apply_exterior_wp08(wp08)

    sails_empty = bpy.data.objects["part:sails"]
    for ch in list(sails_empty.children):
        remove_subtree(ch)

    # Note: build fresh UV materials for our detailed sails so box-projection on grey mill doesn't affect sail UVs!
    built = build_sails(dims, setting="vol", parent=sails_empty, include_all_settings=True, lod=0)
    ws_obj = bpy.data.objects["part:windshaft"]
    ws_base = ws_obj.matrix_basis.copy()

    cam_d = bpy.data.cameras.new("StageSailCam")
    cam_d.clip_start = 0.2
    cam_d.clip_end = 500.0
    cam = bpy.data.objects.new("StageSailCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def aim_cam(pos: tuple[float, float, float], target: tuple[float, float, float], lens: float, rx: int, ry: int) -> None:
        cam_d.lens = lens
        cam.location = Vector(pos)
        cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.resolution_x = rx
        scene.render.resolution_y = ry

    # All 8 settings from the stage: sail #4 sweeping diagonally down-left (full length hub-to-tip in frame!)
    # Sail #4 is at base angle 270 deg; roll = -55 deg puts it at 215 deg (sweeping diagonally past the stage!).
    ws_obj.matrix_basis = ws_base @ Matrix.Rotation(math.radians(-55.0), 4, "Z")
    aim_cam((-0.8, 6.4, 8.60), (5.5, 2.2, 13.4), lens=16.5, rx=960, ry=640)

    for s in SETTINGS:
        set_sail_setting(built, s)
        out_p = REVIEW_DIR / f"setting_{s}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)
        print(f"Rendered stage still for setting '{s}': {out_p.name}")

    # 3. Three angle-matched comparison stills against IMG_2038, IMG_2039, IMG_2051 (all in 'vol' setting!)
    set_sail_setting(built, "vol")

    # IMG_2038 match: sail #3 (base 180 deg) at roll = +30 deg -> 210 deg sweeping right beside stage & thatch (body on RIGHT!)
    ws_obj.matrix_basis = ws_base @ Matrix.Rotation(math.radians(30.0), 4, "Z")
    aim_cam((-0.6, 6.2, 8.55), (5.6, 2.2, 12.2), lens=17.0, rx=1024, ry=576)
    scene.render.filepath = str(REVIEW_DIR / "render_2038.png")
    bpy.ops.render.render(write_still=True)

    # IMG_2039 match (portrait!): sail #4 (base 270 deg) at roll = -52 deg -> 218 deg sweeping down-left (body on RIGHT!)
    ws_obj.matrix_basis = ws_base @ Matrix.Rotation(math.radians(-52.0), 4, "Z")
    aim_cam((-0.6, 6.1, 8.55), (5.6, 2.6, 13.0), lens=18.0, rx=576, ry=1024)
    scene.render.filepath = str(REVIEW_DIR / "render_2039.png")
    bpy.ops.render.render(write_still=True)

    # IMG_2051 match: body on LEFT, sail #2 (base 90 deg) extending horizontally right (roll = +188 deg -> 278 deg / horizontal right)
    ws_obj.matrix_basis = ws_base @ Matrix.Rotation(math.radians(172.0), 4, "Z")
    aim_cam((-0.8, -6.4, 8.55), (5.2, -3.2, 16.5), lens=17.5, rx=1024, ry=576)
    scene.render.filepath = str(REVIEW_DIR / "render_2051.png")
    bpy.ops.render.render(write_still=True)
    print("Rendered IMG_2038, IMG_2039, IMG_2051 angle-matched stills.")


if __name__ == "__main__":
    main()
