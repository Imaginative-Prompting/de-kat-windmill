#!/usr/bin/env python3
"""Render pixel-aligned WP-24b proof sheets beside the 4K footage under Khronos PBR Neutral
and the bake's exact calibrated lighting (blender/bake/areas.json + apply_tone_mapping):
  1. review/materials/wp24b_drive_floor_2037_proof.png — IMG_2037 Drive Floor (f246 anchor + f213 tracked)
  2. review/materials/wp24b_kapperij_redroom_2053_proof.png — IMG_2053 Kapperij (f2220 tracked) + Red Room (t=11.5s)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "material-refs" / "_wp24b_tmp"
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


def compose_sheets() -> None:
    from PIL import Image, ImageDraw, ImageOps

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(26, bold=True)
    f_hdr = _load_font(17, bold=True)
    f_sm = _load_font(14, bold=False)

    pw, ph = 960, 540
    pad = 14
    hdr = 68

    # =========================================================================
    # SHEET 1: WP-24b Drive Floor (IMG_2037) Pixel-Aligned Side-by-Side Proof
    # =========================================================================
    W = pad * 3 + pw * 2
    H = hdr + pad + 2 * (30 + ph + pad) + 230 + pad
    c1 = Image.new("RGB", (W, H), (20, 21, 24))
    d1 = ImageDraw.Draw(c1)
    d1.text((pad, 10), "WP-24b Drive Floor Projection Proof (IMG_2037, Khronos PBR Neutral + Calibrated WP-22 Light)", fill=(242, 240, 232), font=f_title)
    d1.text((pad, 42), "Multi-frame BVH visibility projection (5 poses, visitor/apron/railing masks) feathered over WP-21c tileables on mill.glb (ffad4256 / 649f04d5):", fill=(195, 200, 208), font=f_sm)

    pairs1 = [
        ("local/material-refs/ref_2037_drive.png", "FOOTAGE IMG_2037 — Settled Anchor (f246, cameras_2037_director.json)",
         TMP_DIR / "drive_ref2037.png", "WP-24b RENDER — Feathered Projection + Calibrated Drive-Floor Light (+0.143 EV)"),
        ("local/projection/2037/frame-00213.png", "FOOTAGE IMG_2037 — Tracked Multi-Frame Pose (f213, held-out validated)",
         TMP_DIR / "drive_f00213.png", "WP-24b RENDER — Tracked f213 Camera (Stone Wheels, Lantern, Wallower, Cam Wheel, Floor)"),
    ]
    for ri, (ref_rel, l_ref, ren_p, l_ren) in enumerate(pairs1):
        y0 = hdr + pad + ri * (30 + ph + pad)
        for ci, (p, lbl) in enumerate(((ROOT / ref_rel, l_ref), (ren_p, l_ren))):
            x0 = pad + ci * (pw + pad)
            d1.rectangle([x0, y0, x0 + pw, y0 + 28], fill=(38, 40, 48))
            d1.text((x0 + 10, y0 + 5), lbl, fill=(238, 236, 226), font=f_hdr)
            if p.exists():
                c1.paste(Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0 + 28))

    # Bottom atlas strip (5 fused drive-floor atlases)
    ay = hdr + pad + 2 * (30 + ph + pad)
    d1.rectangle([pad, ay, W - pad, ay + 26], fill=(34, 38, 44))
    d1.text((pad + 10, ay + 5), "Fused Multi-Frame Drive-Floor Albedo Atlases (UVMap_Footage, Straight Alpha, Visitor/Apron/Railing Masked):", fill=(220, 226, 235), font=f_sm)
    d1_man = json.loads((ROOT / "local/projection/drive-floor/manifest.json").read_text())["objects"]
    atlases1 = [
        (aid, f"{aid} ({d1_man['part:' + aid]['coveredTexels']//1000}k px)")
        for aid in ("stone-wheel-n", "lower-wallower", "lantern", "cam-wheel", "floor-1")
        if ("part:" + aid) in d1_man
    ]
    asz = 192
    for i, (aid, albl) in enumerate(atlases1):
        ax = pad + i * (asz + 16)
        ap = ROOT / "local/projection/drive-floor" / f"{aid}-albedo.png"
        bg = Image.new("RGB", (asz, asz), (36, 38, 42))
        if ap.exists():
            im = Image.open(ap).convert("RGBA").resize((asz, asz), Image.Resampling.LANCZOS)
            bg.paste(im, (0, 0), im)
        c1.paste(bg, (ax, ay + 32))
        d1.text((ax + 4, ay + 32 + asz - 18), albl, fill=(235, 235, 220), font=f_sm)

    out1 = REVIEW_DIR / "wp24b_drive_floor_2037_proof.png"
    c1.save(out1, optimize=True)
    print(f"Wrote {out1} ({c1.size[0]}x{c1.size[1]})")

    # =========================================================================
    # SHEET 2: WP-24b Kapperij & Red Room (IMG_2053) Pixel-Aligned Side-by-Side Proof
    # =========================================================================
    c2 = Image.new("RGB", (W, H), (20, 21, 24))
    d2 = ImageDraw.Draw(c2)
    d2.text((pad, 10), "WP-24b Kapperij & Red Room Projection Proof (IMG_2053, Khronos PBR Neutral + Calibrated WP-22 Light)", fill=(242, 240, 232), font=f_title)
    d2.text((pad, 42), "Multi-frame BVH visibility projection (rope, model-windmill, glass-mullion & blue-glare masked) feathered over WP-21 tileables + NG_OchreDustOverlay:", fill=(195, 200, 208), font=f_sm)

    pairs2 = [
        ("local/projection/2053/frame-02220.png", "FOOTAGE IMG_2053 — Kapperij Landmark-Refined Pose (f2220, tub+frame aligned)",
         TMP_DIR / "kap_f02220.png", "WP-24b RENDER — Chopping Tub, Frame & Stamperpotten (Feathered Projection + Calibrated Light)"),
        ("local/material-refs/ref_2053_redroom.png", "FOOTAGE IMG_2053 — Red Room Viewing Window (t=11.5s, 3-frame mullion & glare masked)",
         TMP_DIR / "kap_rr_t11.5.png", "WP-24b RENDER — Red Room South Runners & Ochre Bed (Unobstructed Glass-Free Inspection)"),
    ]
    for ri, (ref_rel, l_ref, ren_p, l_ren) in enumerate(pairs2):
        y0 = hdr + pad + ri * (30 + ph + pad)
        for ci, (p, lbl) in enumerate(((ROOT / ref_rel, l_ref), (ren_p, l_ren))):
            x0 = pad + ci * (pw + pad)
            d2.rectangle([x0, y0, x0 + pw, y0 + 28], fill=(38, 40, 48))
            d2.text((x0 + 10, y0 + 5), lbl, fill=(238, 236, 226), font=f_hdr)
            if p.exists():
                c2.paste(Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0 + 28))

    ay = hdr + pad + 2 * (30 + ph + pad)
    d2.rectangle([pad, ay, W - pad, ay + 26], fill=(34, 38, 44))
    d2.text((pad + 10, ay + 5), "Fused Multi-Frame Kapperij & Red Room Albedo Atlases (UVMap_Footage, Rope/Model-Windmill/Mullion/Glare Masked):", fill=(220, 226, 235), font=f_sm)
    d2_man = json.loads((ROOT / "local/projection/kapperij-redroom/manifest.json").read_text())["objects"]
    atlases2 = [
        (aid, f"{aid} ({d2_man['part:' + aid]['coveredTexels']//1000}k px)")
        for aid in ("tub", "kapperij-frame", "stamperpotten", "runner-s-1", "runner-s-2", "bed-s")
        if ("part:" + aid) in d2_man
    ]
    for i, (aid, albl) in enumerate(atlases2):
        ax = pad + i * (asz + 14)
        ap = ROOT / "local/projection/kapperij-redroom" / f"{aid}-albedo.png"
        bg = Image.new("RGB", (asz, asz), (36, 38, 42))
        if ap.exists():
            im = Image.open(ap).convert("RGBA").resize((asz, asz), Image.Resampling.LANCZOS)
            bg.paste(im, (0, 0), im)
        c2.paste(bg, (ax, ay + 32))
        d2.text((ax + 4, ay + 32 + asz - 18), albl, fill=(235, 235, 220), font=f_sm)

    out2 = REVIEW_DIR / "wp24b_kapperij_redroom_2053_proof.png"
    c2.save(out2, optimize=True)
    print(f"Wrote {out2} ({c2.size[0]}x{c2.size[1]})")


def run_blender_renders() -> None:
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from apply_wp24b_projection import apply_wp24b_area
    from bake_area import setup_world_hdri, setup_area_lights, apply_tone_mapping

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    areas = json.loads(AREAS_JSON.read_text())["areas"]
    preset_doc = next(p for p in json.loads((ROOT / "assets/env/lighting.json").read_text())["presets"] if p["id"] == "overcast_30nov")

    def setup_cycles(scene, w=1280, h=720, samples=64) -> None:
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

    def set_cv_camera(scene, cam_o, f_entry: dict, K: list[list[float]], width: int) -> None:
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

    # =========================================================================
    # 1. DRIVE FLOOR (IMG_2037) — Calibrated WP-22 `drive-floor` Neutral Light!
    # =========================================================================
    if "--kapperij-only" not in sys.argv:
        print("=== Rendering WP-24b Drive Floor (IMG_2037) Pixel-Aligned Proof ===")
        bpy.ops.wm.open_mainfile(filepath=str((ROOT / "local/projection/drive-floor/drive-uv.blend").resolve()))
        scene = bpy.context.scene
        setup_cycles(scene, 1280, 720, samples=64)
        apply_wp24b_area("drive-projected", apply_ochre_dust=False)
        for ob in list(bpy.data.objects):
            if ob.type == "LIGHT":
                bpy.data.objects.remove(ob, do_unlink=True)
        area_df = areas["drive-floor"]
        setup_world_hdri(scene, ROOT / "assets/env/lighting.json", "overcast_30nov")
        setup_area_lights(scene, area_df)
        apply_tone_mapping(scene, preset_doc, float(area_df["bake"]["exposure_scale"]))

        cam_o = bpy.data.objects.new("ProofCam2037", bpy.data.cameras.new("ProofCam2037"))
        scene.collection.objects.link(cam_o)
        scene.camera = cam_o
        c2037 = json.loads((ROOT / "local/projection/drive-floor/cameras.json").read_text())
        by_k37 = {f["key"]: f for f in c2037["frames"]}
        for k in ("ref2037", "f00213"):
            if k in by_k37:
                set_cv_camera(scene, cam_o, by_k37[k], c2037["K"], c2037["width"])
                bpy.context.view_layer.update()
                scene.render.filepath = str(TMP_DIR / f"drive_{k}.png")
                bpy.ops.render.render(write_still=True)

    # =========================================================================
    # 2. KAPPERIJ & RED ROOM (IMG_2053) — Calibrated `ground-floor-rest` Neutral Light!
    # =========================================================================
    print("\n=== Rendering WP-24b Kapperij & Red Room (IMG_2053) Pixel-Aligned Proof ===")
    bpy.ops.wm.open_mainfile(filepath=str((ROOT / "local/projection/kapperij-redroom/kapperij-uv.blend").resolve()))
    scene = bpy.context.scene
    setup_cycles(scene, 1280, 720, samples=64)
    apply_wp24b_area("kapperij-projected", apply_ochre_dust=True)
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)
    area_gf = areas["ground-floor-rest"]
    setup_world_hdri(scene, ROOT / "assets/env/lighting.json", "overcast_30nov")
    setup_area_lights(scene, area_gf)
    apply_tone_mapping(scene, preset_doc, float(area_gf["bake"]["exposure_scale"]))

    cam_o = bpy.data.objects.new("ProofCam2053", bpy.data.cameras.new("ProofCam2053"))
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    c2053 = json.loads((ROOT / "local/projection/kapperij-redroom/cameras.json").read_text())
    by_k53 = {f["key"]: f for f in c2053["frames"]}

    # Kapperij shot (f2220 showing full chopping tub, frame, chisels & stamperpotten)
    k_kap = "kap_f02220" if "kap_f02220" in by_k53 else "ref2053_kap"
    set_cv_camera(scene, cam_o, by_k53[k_kap], c2053["K"], c2053["width"])
    bpy.context.view_layer.update()
    scene.render.filepath = str(TMP_DIR / "kap_f02220.png")
    bpy.ops.render.render(write_still=True)

    # Red Room shot (t=11.5s — rotate spindle-s to exact filmed angle & hide red-room glass partition for clear inspection!)
    if "rr_t11.5" in by_k53:
        rr_f = by_k53["rr_t11.5"]
        sp_s = bpy.data.objects.get("part:spindle-s")
        if sp_s:
            sp_s.matrix_basis = sp_s.matrix_basis @ Matrix.Rotation(math.radians(float(rr_f.get("spindle_s_yaw_deg", 0.0))), 4, "Z")
        rr_wall = bpy.data.objects.get("part:red-room")
        if rr_wall:
            rr_wall.hide_render = True
        # Add warm interior Red Room work lamp matching the warm sodium/amber glow inside Red Room
        ld = bpy.data.lights.new("RedRoomLamp", "POINT")
        ld.energy = 65.0
        ld.shadow_soft_size = 0.25
        ld.color = (1.0, 0.80, 0.56)
        lo = bpy.data.objects.new("RedRoomLamp", ld)
        scene.collection.objects.link(lo)
        lo.location = Vector((1.10, -0.60, 2.55))

        set_cv_camera(scene, cam_o, rr_f, c2053["K"], c2053["width"])
        bpy.context.view_layer.update()
        scene.render.filepath = str(TMP_DIR / "kap_rr_t11.5.png")
        bpy.ops.render.render(write_still=True)

    print("WP-24b Blender proof renders complete!")


if __name__ == "__main__":
    if "--compose-only" in sys.argv:
        compose_sheets()
    else:
        run_blender_renders()
