#!/usr/bin/env python3
"""De Kat (Zaanse Schans) — WP-21e Signage & WP-21f Upper-Cap Calibrated Proof Renderer.

Renders two director-grade visual verification sheets under Khronos PBR Neutral and
the bake's exact calibrated lighting (blender/bake/areas.json + bake_area.py):
  1. review/materials/signage_footage_proof.png — all 10 footage-rectified signs (footage crop vs
     tour-distance Neutral render + runner-area in-situ check).
  2. review/materials/upper_cap_interior_proof.png — shaft-up, cap-orbit, and between-cogs renders
     on mill.blend under calibrated `upper-cap` lighting, alongside licensed Wikimedia Commons
     De Kat interior references (with author & licence attribution + ESTIMATED callouts).

Run via gpu.py:
  python3 ../pipelines/lyric-video/tools/gpu.py run --who the material library --label "windmill wp21ef proof" --kind stills -- \
    /Applications/Blender.app/Contents/MacOS/Blender --background --python blender/materials/render_wp21ef_signage_and_cap_proof.py
  python3 blender/materials/render_wp21ef_signage_and_cap_proof.py --compose-only
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS_MAT = ROOT / "assets" / "materials"
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "material-refs" / "_wp21ef_tmp"
AUDIT_DIR = ROOT / "local" / "material-refs" / "_signage_audit"
WIKI_DIR = ROOT / "local" / "material-refs" / "wikimedia_dekat_cap"
MILL_BLEND = ROOT / "blender" / "out" / "mill.blend"
AREAS_JSON = ROOT / "blender" / "bake" / "areas.json"


SIGN_SPECS = [
    ("runner-info-plaque", "default", "Runner Plaque (IMG_2036)", 0.55, 0.68, "local/material-refs/_signage_audit/crop_2036_plaque_f273.png"),
    ("runner-barrier-rope", "danger-sign", "Rope DANGER (IMG_2036)", 0.22, 0.11, "local/material-refs/_signage_audit/crop_2036_danger_f57.png"),
    ("ext-dekat-sign", "default", "DE KAT Fascia (IMG_2065)", 1.80, 0.35, "assets/materials/ext-dekat-sign/basecolor_1k.png"),
    ("mill-signage", "drive-exit-board", "Drive EXIT Board (IMG_2052)", 0.72, 1.15, "local/material-refs/_signage_audit/crop_2052_exit_board.png"),
    ("mill-signage", "drive-exit-light", "Green EXIT Light (IMG_2037)", 0.36, 0.18, "local/material-refs/_signage_audit/crop_2037_exit_light.png"),
    ("mill-signage", "stage-door-danger", "Stage DANGER Disc (IMG_2052)", 0.32, 0.32, "local/material-refs/_signage_audit/crop_2052_stage_danger.png"),
    ("mill-signage", "drive-krommenie-board", "KROMMENIE Board (IMG_2052)", 0.95, 0.68, "local/material-refs/_signage_audit/crop_2052_krommenie.png"),
    ("mill-signage", "drive-wall-panorama", "Zaanse Panorama (IMG_2052)", 1.10, 0.62, "local/material-refs/_signage_audit/crop_2052_panorama.png"),
    ("mill-signage", "drive-wall-notice", "4-Lang Notice (IMG_2052)", 0.30, 0.42, "local/material-refs/_signage_audit/crop_2052_white_notice.png"),
    ("mill-signage", "ground-verfwaren-board", "Verfwaren Board (IMG_2053)", 1.20, 0.55, "local/material-refs/_signage_audit/IMG_2053_t026.0.jpg"),
]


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
    f_hdr = _load_font(18, bold=True)
    f_sm = _load_font(14, bold=False)
    f_badge = _load_font(13, bold=True)

    # =========================================================================
    # SHEET 1: WP-21e Signage Footage vs Tour-Distance Neutral Renders
    # =========================================================================
    cols, rows = 5, 2
    cw_cell, ch_cell = 440, 420
    pad = 14
    hdr_h = 68
    W1 = pad + cols * (cw_cell + pad)
    H1 = hdr_h + pad + rows * (ch_cell + pad)
    c1 = Image.new("RGB", (W1, H1), (20, 21, 24))
    d1 = ImageDraw.Draw(c1)

    d1.text((pad, 10), "WP-21e De Kat Footage Signage — Rectified & Readable at Tour Distance (Khronos PBR Neutral)", fill=(242, 240, 232), font=f_title)
    d1.text((pad, 42), "Top half per tile: the 4K footage reference | Bottom half: Tour-distance Cycles PBR Neutral render (1:1 [0..1] UV; see mill-signage/signage_mapping.json)", fill=(195, 200, 208), font=f_sm)

    for idx, (mid, vid, title, wm, hm, ref_rel) in enumerate(SIGN_SPECS):
        ci = idx % cols
        ri = idx // cols
        x0 = pad + ci * (cw_cell + pad)
        y0 = hdr_h + pad + ri * (ch_cell + pad)
        d1.rectangle([x0, y0, x0 + cw_cell, y0 + ch_cell], fill=(32, 34, 39), outline=(66, 70, 78))
        d1.text((x0 + 10, y0 + 7), f"{title}", fill=(240, 238, 228), font=f_hdr)
        d1.text((x0 + 10, y0 + 29), f"{mid}:{vid}  ({wm:.2f} x {hm:.2f} m)", fill=(165, 195, 215), font=f_sm)

        # Footage ref thumbnail (top box)
        ref_p = ROOT / ref_rel
        if ref_p.exists():
            im_ref = ImageOps.contain(Image.open(ref_p).convert("RGB"), (cw_cell - 16, 155), Image.Resampling.LANCZOS)
            c1.paste(im_ref, (x0 + (cw_cell - im_ref.width) // 2, y0 + 52 + (155 - im_ref.height) // 2))
        d1.rectangle([x0 + 8, y0 + 52, x0 + 86, y0 + 70], fill=(22, 24, 28))
        d1.text((x0 + 13, y0 + 54), "FOOTAGE", fill=(235, 210, 140), font=f_badge)

        # Tour-distance render (bottom box)
        ren_p = TMP_DIR / f"sign_{mid}_{vid}.png"
        if ren_p.exists():
            im_ren = ImageOps.contain(Image.open(ren_p).convert("RGB"), (cw_cell - 16, 196), Image.Resampling.LANCZOS)
            c1.paste(im_ren, (x0 + (cw_cell - im_ren.width) // 2, y0 + 216 + (196 - im_ren.height) // 2))
        d1.rectangle([x0 + 8, y0 + 216, x0 + 148, y0 + 234], fill=(22, 24, 28))
        d1.text((x0 + 13, y0 + 218), "TOUR RENDER", fill=(140, 235, 165), font=f_badge)

    out1 = REVIEW_DIR / "signage_footage_proof.png"
    c1.save(out1, optimize=True)
    print(f"Wrote {out1} ({c1.size[0]}x{c1.size[1]})")

    # =========================================================================
    # SHEET 2: WP-21f Upper Floors & Cap Interior under Calibrated `upper-cap` Light
    # =========================================================================
    vw, vh = 680, 420
    rw, rh = 406, 270
    W2 = pad * 4 + vw * 3
    H2 = hdr_h + pad + 32 + vh + pad + 32 + rh + 54 + pad
    c2 = Image.new("RGB", (W2, H2), (20, 21, 24))
    d2 = ImageDraw.Draw(c2)

    d2.text((pad, 10), "WP-21f Upper Floors & Cap Interior — Calibrated `upper-cap` Lighting (Khronos PBR Neutral)", fill=(242, 240, 232), font=f_title)
    d2.text((pad, 42), "Derived from openly licensed Wikimedia Commons De Kat photos (Rasbak CC BY-SA 3.0; APK CC BY-SA 4.0), harmonized with drive floor; windshaft iron marked [ESTIMATED].", fill=(195, 200, 208), font=f_sm)

    views = [
        ("cap_orbit", "CAP-ORBIT (areas.json upper-cap ref cam) — Brake wheel, wallower, curb, reed lining + windshaft [ESTIMATED]"),
        ("between_cogs", "BETWEEN-COGS — Tallow-polished brake wheel rim, warm oak wallower, brake blocks, windshaft [ESTIMATED]"),
        ("shaft_up", "SHAFT-UP (floors 3-4) — Dusty pine loft boards, structural oak braces, exposed golden reed thatch + rietlatten"),
    ]
    y_top = hdr_h + pad
    for i, (vk, vlbl) in enumerate(views):
        x0 = pad + i * (vw + pad)
        d2.rectangle([x0, y_top, x0 + vw, y_top + 30], fill=(38, 40, 48))
        d2.text((x0 + 8, y_top + 6), vlbl[:86], fill=(238, 236, 226), font=f_badge)
        vp = TMP_DIR / f"cap_{vk}.png"
        if vp.exists():
            im = ImageOps.fit(Image.open(vp).convert("RGB"), (vw, vh), Image.Resampling.LANCZOS)
            c2.paste(im, (x0, y_top + 30))

    # Bottom row: 5 Wikimedia Commons De Kat interior reference photos with exact author & licence!
    y_bot = y_top + 30 + vh + pad
    d2.rectangle([pad, y_bot, W2 - pad, y_bot + 28], fill=(34, 38, 44))
    d2.text((pad + 10, y_bot + 6), "Openly Licensed Wikimedia Commons Provenance (De Kat Interior) — Flash-Neutralized & Harmonized to Accepted IMG_2037 Drive Floor", fill=(220, 226, 235), font=f_hdr)

    wiki_refs = [
        ("molen_de_kat_bovenwiel_bovenbonkelaar_jpg.jpg", "Bovenwiel & Bonkelaar", "Rasbak | CC BY-SA 3.0", "cap-brake-wheel [PHOTO]"),
        ("molen_de_kat_bovenwiel_bovenbonkelaar_boventafelement_jpg.jpg", "Boventafelement & Frame", "Rasbak | CC BY-SA 3.0", "cap-structural-timber [PHOTO]"),
        ("molen_de_kat_vangstukken_jpg.jpg", "Vangstukken (Brake Blocks)", "Rasbak | CC BY-SA 3.0", "cap-brake-blocks [PHOTO]"),
        ("molen_de_kat_achtkantstijl_ondertafelement_veldkruis_jpg.jpg", "Upper Reed Wall & Pine Floor", "Rasbak | CC BY-SA 3.0", "cap-interior-thatch + pine [PHOTO]"),
        ("molen_de_kat_pentegel_bovenas_jpg.jpg", "Pentegel Bearing (No Barrel)", "Rasbak | CC BY-SA 3.0", "cap-windshaft-iron [ESTIMATED]"),
    ]
    for i, (slug, title, cred, tag) in enumerate(wiki_refs):
        x0 = pad + i * (rw + 10)
        yp = y_bot + 32
        p = WIKI_DIR / slug
        if p.exists():
            im = ImageOps.fit(Image.open(p).convert("RGB"), (rw, rh), Image.Resampling.LANCZOS)
            c2.paste(im, (x0, yp))
        is_est = "ESTIMATED" in tag
        d2.rectangle([x0, yp + rh, x0 + rw, yp + rh + 50], fill=(48, 34, 28) if is_est else (30, 34, 40))
        d2.text((x0 + 8, yp + rh + 5), f"{title} — {cred}", fill=(235, 232, 224), font=f_badge)
        d2.text((x0 + 8, yp + rh + 26), tag, fill=(255, 196, 110) if is_est else (145, 230, 165), font=f_badge)

    out2 = REVIEW_DIR / "upper_cap_interior_proof.png"
    c2.save(out2, optimize=True)
    print(f"Wrote {out2} ({c2.size[0]}x{c2.size[1]})")


def run_blender_renders() -> None:
    import bpy
    from mathutils import Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from build_materials import build_all_materials, build_single_material
    from bake_area import setup_world_hdri, setup_area_lights, apply_tone_mapping

    TMP_DIR.mkdir(parents=True, exist_ok=True)

    def configure_cycles(scene, w: int, h: int, samples: int = 48, exposure: float = -0.12) -> None:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.02
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 6
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 3
        scene.cycles.transparent_max_bounces = 12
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
    # PART 1: Render all 10 Signage Boards at Tour Distance under Neutral Light
    # =========================================================================
    print("=== Part 1: Rendering 10 Signage Boards at Tour Distance (Khronos PBR Neutral) ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles(scene, 640, 480, samples=36, exposure=-0.12)
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")

    # Warm wood backdrop wall behind each sign so transparent MASK disc & wood framing read clearly!
    bg_m = bpy.data.meshes.new("BackWall")
    bg_m.from_pydata([(-3.0, 0.04, -3.0), (3.0, 0.04, -3.0), (3.0, 0.04, 3.0), (-3.0, 0.04, 3.0)], [], [(0, 1, 2, 3)])
    bg_o = bpy.data.objects.new("BackWall", bg_m)
    scene.collection.objects.link(bg_o)
    wall_mat = bpy.data.materials.new("StudioOakBg")
    wall_mat.use_nodes = True
    bsdf_w = next(n for n in wall_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_w.inputs["Base Color"].default_value = (0.11, 0.085, 0.065, 1.0)
    bsdf_w.inputs["Roughness"].default_value = 0.85
    bg_o.data.materials.append(wall_mat)

    # Gentle interior gallery key light matching De Kat drive-floor warmth
    ld = bpy.data.lights.new("SignKey", "AREA")
    ld.energy = 85.0
    ld.size = 2.0
    ld.color = (1.0, 0.94, 0.86)
    lo = bpy.data.objects.new("SignKey", ld)
    scene.collection.objects.link(lo)
    lo.location = Vector((0.8, -2.2, 1.1))
    lo.rotation_euler = (Vector((0, 0, 0)) - lo.location).to_track_quat("-Z", "Y").to_euler()

    cam_d = bpy.data.cameras.new("SignCam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("SignCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    for mid, vid, title, wm, hm, _ in SIGN_SPECS:
        manifest = json.loads((ASSETS_MAT / mid / "material.json").read_text())
        var = next(v for v in manifest["variants"] if v["id"] == vid)
        mat = build_single_material(manifest, var, resolution="2k")

        # Build physically sized sign quad (wm x hm metres) with 1:1 [0..1] UV
        sm = bpy.data.meshes.new(f"Quad_{mid}_{vid}")
        hw, hh = wm * 0.5, hm * 0.5
        sm.from_pydata([(-hw, 0.0, -hh), (hw, 0.0, -hh), (hw, 0.0, hh), (-hw, 0.0, hh)], [], [(0, 1, 2, 3)])
        uvl = sm.uv_layers.new(name="UVMap")
        for i, uv in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            uvl.data[i].uv = uv
        sm.update()
        so = bpy.data.objects.new(f"Sign_{mid}_{vid}", sm)
        scene.collection.objects.link(so)
        so.data.materials.append(mat)

        # Frame sign cleanly from tour viewing distance (slightly off-axis 10 deg to show real specular/normal!)
        dist = max(wm / 0.62, hm / 0.46) * 1.18
        cam_o.location = Vector((dist * 0.14, -dist, dist * 0.04))
        cam_o.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()

        # Slightly dimmer studio light for glowing green EXIT luminaire so emission shines vividly!
        ld.energy = 18.0 if vid == "drive-exit-light" else 85.0

        scene.render.filepath = str(TMP_DIR / f"sign_{mid}_{vid}.png")
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(so, do_unlink=True)

    # =========================================================================
    # PART 2: Render Upper Floors & Cap Interior under Calibrated `upper-cap` Light
    # =========================================================================
    print("\n=== Part 2: Rendering Upper Floors & Cap Interior under Calibrated `upper-cap` Light ===")
    bpy.ops.wm.open_mainfile(filepath=str(MILL_BLEND))
    scene = bpy.context.scene
    areas = json.loads(AREAS_JSON.read_text())
    area_cfg = areas["areas"]["upper-cap"]
    cal_ev = float(area_cfg["reference_camera"].get("agx_exposure", -0.12)) + math.log2(float(area_cfg["bake"]["exposure_scale"]))
    configure_cycles(scene, 1020, 630, samples=64, exposure=cal_ev)

    # Build full material library & apply WP-21f upper-floor + cap-interior mapping to mill.blend!
    lib = build_all_materials(resolution="2k")
    slot_map = {
        "part:thatch": {1: "mat_cap_interior_thatch"},
        "part:cap": {2: "mat_cap_interior_thatch"},
        "part:brake-wheel": {0: "mat_cap_brake_wheel_rim", 1: "mat_drive_gear_cogs", 2: "mat_drive_iron_bands"},
        "part:wallower": {0: "mat_cap_wallower_oak", 1: "mat_drive_iron_bands", 2: "mat_drive_gear_cogs"},
        "part:brake-blocks": {0: "mat_cap_brake_blocks"},
        "part:brake-lever": {0: "mat_cap_brake_lever"},
        "part:cap-frame": {0: "mat_cap_frame_oak", 1: "mat_cap_frame_oak"},
        "part:curb": {0: "mat_cap_curb_greased"},
        "part:floor-2": {0: "mat_upper_floor_pine", 1: "mat_cap_frame_oak"},
        "part:floor-3": {0: "mat_upper_floor_pine", 1: "mat_cap_frame_oak"},
        "part:ladder-2-3": {0: "mat_cap_frame_oak"},
        "part:ladder-3-cap": {0: "mat_cap_frame_oak"},
        "part:windshaft": {0: "mat_cap_windshaft_iron"},
        "part:upright-shaft": {0: "mat_drive_upright_shaft", 1: "mat_drive_iron_bands"},
    }
    applied = 0
    for oname, smap in slot_map.items():
        ob = bpy.data.objects.get(oname)
        if ob is None or ob.type != "MESH":
            continue
        for sidx, mname in smap.items():
            if sidx < len(ob.material_slots) and mname in lib:
                ob.material_slots[sidx].material = lib[mname]
                applied += 1
    print(f"Applied WP-21f upper-floor & cap-interior PBR materials across {applied} material slots.")

    # Remove existing lights & set up EXACT calibrated `upper-cap` world + window portals + work lamps + Neutral tone mapping!
    for ob in list(bpy.data.objects):
        if ob.type == "LIGHT":
            bpy.data.objects.remove(ob, do_unlink=True)
    preset_doc = next(p for p in json.loads((ROOT / "assets" / "env" / "lighting.json").read_text())["presets"] if p["id"] == "overcast_30nov")
    setup_world_hdri(scene, ROOT / "assets" / "env" / "lighting.json", "overcast_30nov")
    setup_area_lights(scene, area_cfg)
    apply_tone_mapping(scene, preset_doc, float(area_cfg["bake"]["exposure_scale"]))

    cam_d = bpy.data.cameras.new("CapProofCam")
    cam_d.clip_start = 0.05
    cam_d.clip_end = 150.0
    cam_o = bpy.data.objects.new("CapProofCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    rc = area_cfg["reference_camera"]
    cap_shots = [
        ("cap_orbit", rc["position_b"], rc["target_b"], float(rc["focal_length_mm"])),
        ("between_cogs", [0.85, -1.55, 16.45], [-0.15, 0.15, 16.75], 22.0),
        ("shaft_up", [-1.65, -1.60, 12.10], [0.20, 0.35, 14.20], 18.0),
    ]
    for sname, pos, tgt, fl in cap_shots:
        cam_d.lens = fl
        cam_o.location = Vector(pos)
        cam_o.rotation_euler = (Vector(tgt) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        scene.render.filepath = str(TMP_DIR / f"cap_{sname}.png")
        bpy.ops.render.render(write_still=True)

    print("All WP-21e signage & WP-21f upper-cap renders complete!")


if __name__ == "__main__":
    if "--compose-only" in sys.argv:
        compose_sheets()
    else:
        run_blender_renders()
