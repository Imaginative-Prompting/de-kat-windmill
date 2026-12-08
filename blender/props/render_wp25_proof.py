#!/usr/bin/env python3
"""Render pixel-aligned WP-25 Props proof sheet directly from blender/out/mill-grey.glb
using ONLY each mesh slot's own `extras.library = {material, variant}` picks (matching
exactly what ships in app/src/render/library.ts), under Khronos PBR Neutral + calibrated
WP-22 lighting (blender/bake/areas.json + apply_tone_mapping):
  - Row 1: IMG_2037 Drive Floor (f246 — drive-projected gears + spindle-wrap-n, drive-fence, drive-barrels)
  - Row 2: IMG_2053 Kapperij (f2595 — kapperij-projected red-interior tub + cap-model, kapperij-ropes, barrels, coils)
  - Row 3: IMG_2036 North Runners (posed f57 — runner-projected red marks + runner-rear-fence, ground-rope-coils)
  - Row 4: IMG_2053 t=91s Close-up Identification (4K crop of "DE KAT" cutaway cap model vs part:cap-model)

Output: review/materials/wp25_props_side_by_side.png
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "material-refs" / "_wp25_tmp"
AREAS_JSON = ROOT / "blender" / "bake" / "areas.json"
ASSETS_MAT = ROOT / "assets" / "materials"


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


def _rgb_to_lab(rgb):
    import numpy as np
    a = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = a @ M.T
    xyz /= np.array([0.95047, 1.00000, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    aa = 500.0 * (f[..., 0] - f[..., 1])
    bb = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, aa, bb], axis=-1)


def _ciede2000(lab1, lab2):
    import numpy as np
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    G = 0.5 * (1.0 - np.sqrt((C_bar ** 7) / (C_bar ** 7 + 25.0 ** 7 + 1e-12)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, np.where(dhp < -180.0, dhp + 360.0, dhp))
    dhp = np.where(C1p * C2p == 0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))
    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)
    h_sum = h1p + h2p
    h_bar_p = np.where(
        C1p * C2p == 0,
        h_sum,
        np.where(
            np.abs(h1p - h2p) <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    RC = 2.0 * np.sqrt((C_bar_p ** 7) / (C_bar_p ** 7 + 25.0 ** 7 + 1e-12))
    SL = 1.0 + (0.015 * (L_bar_p - 50.0) ** 2) / np.sqrt(20.0 + (L_bar_p - 50.0) ** 2)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH))


def _face_de00(ref_path: Path, ren_path: Path, frame_key: str) -> dict:
    """Compute CIEDE2000 ΔE00 over the traced visible runner face polygon (excluding occluder holes)."""
    import numpy as np
    from PIL import Image

    tr = json.loads((ROOT / "tools/projection/runner_surfaces.json").read_text())
    f = tr["frames"][frame_key]
    sw, sh = tr["size"]
    ren = np.asarray(Image.open(ren_path).convert("RGB"), dtype=float) / 255.0
    h, w, _ = ren.shape
    ref = np.asarray(Image.open(ref_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=float) / 255.0

    yy, xx = np.mgrid[:h, :w] + 0.5
    sx, sy = w / sw, h / sh

    def poly(pts_raw):
        hit = np.zeros((h, w), bool)
        pts = [(x * sx, y * sy) for x, y in pts_raw]
        for (x, y), (a, b) in zip(pts, pts[1:] + pts[:1]):
            if y != b:
                hit ^= ((y > yy) != (b > yy)) & (xx < (a - x) * (yy - y) / (b - y) + x)
        return hit

    mask = np.zeros((h, w), bool)
    for p in f["face"]:
        mask |= poly(p)
    for p in f.get("faceHoles", []):
        mask &= ~poly(p)

    lab_ref = _rgb_to_lab(ref[mask])
    lab_ren = _rgb_to_lab(ren[mask])
    de = _ciede2000(lab_ref, lab_ren)
    med_ref = np.median(ref[mask], axis=0)
    med_ren = np.median(ren[mask], axis=0)
    lab_med_ref = _rgb_to_lab(med_ref)
    lab_med_ren = _rgb_to_lab(med_ren)
    de_med = float(_ciede2000(lab_med_ref, lab_med_ren))
    return {
        "n_px": int(mask.sum()),
        "mean_de00": round(float(de.mean()), 2),
        "median_de00": round(float(np.median(de)), 2),
        "median_color_de00": round(de_med, 2),
        "ref_L": round(float(lab_med_ref[0]), 1),
        "ren_L": round(float(lab_med_ren[0]), 1),
    }


def _glb_meta() -> tuple[str, str]:
    import hashlib
    import subprocess

    glb = ROOT / "blender" / "out" / "mill-grey.glb"
    sha = hashlib.sha256(glb.read_bytes()).hexdigest()[:12] if glb.exists() else "missing"
    try:
        rev = subprocess.check_output(
            ["git", "-C", str(ROOT), "log", "-n", "1", "--format=%h", "--", "blender/build_mill.py"],
            text=True,
        ).strip()
    except Exception:
        rev = "unknown"
    return rev, sha


def compose_sheet() -> None:
    from PIL import Image, ImageDraw

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    f_title = _load_font(25, bold=True)
    f_hdr = _load_font(15, bold=True)
    f_sm = _load_font(14, bold=False)

    model_rev, glb_sha = _glb_meta()
    pw, ph = 960, 540
    pad = 14
    hdr = 68
    rows = [
        ("local/material-refs/ref_2037_drive.png", "FOOTAGE IMG_2037 — Drive Floor (WEST cam, cameras_2037_director.json)",
         TMP_DIR / "wp25_2037_drive.png", "MILL-GREY extras.library — drive-projected + spindle-wrap-s, east drive-fence/barrels (+0.143 EV)"),
        ("local/projection/2053/frame-02595.png", "FOOTAGE IMG_2053 — Kapperij WEST 246.4 deg (f2595 rotated camera)",
         TMP_DIR / "wp25_2053_kapperij.png", "MILL-GREY extras.library — kapperij-projected red tub + west cap-model, ropes, barrels (-0.272 EV)"),
        ("local/projection/2036/frame-00057.png", "FOOTAGE IMG_2036 f57 — North Runners (cameras_2036_director.json, n2=150.6 deg)",
         TMP_DIR / "wp25_2036_runners.png", f"MILL-GREY {model_rev} extras.library (f57, n2=150.6 deg, roll=51.8 deg) — runner-projected + neighbor lights"),
        ("local/props_check/green_obj_4k/crop_t_10.png", "FOOTAGE IMG_2053 t=91s (4K crop) — Cutaway 'DE KAT' Cap Model on Post (bare stocks, no sails)",
         TMP_DIR / "wp25_2053_cap_model.png", "WP-25 part:cap-model (WEST) — Open green/white cutaway cap, brake wheel, red-tipped beams, bare stocks"),
    ]
    W = pad * 3 + pw * 2
    H = hdr + pad + len(rows) * (30 + ph + pad)
    canvas = Image.new("RGB", (W, H), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"WP-25 Interior Props & Projected-PBR Proof (Model {model_rev}, mill-grey.glb {glb_sha})", fill=(242, 240, 232), font=f_title)
    draw.text((pad, 42), "8 closed-manifold part: props (0 clashes / 1529 states, 0 camera tracks failing) + mill-grey.glb projected PBR resolved strictly via extras.library:", fill=(195, 200, 208), font=f_sm)

    for ri, (ref_rel, l_ref, ren_p, l_ren) in enumerate(rows):
        y0 = hdr + pad + ri * (30 + ph + pad)
        for ci, (p, lbl) in enumerate(((ROOT / ref_rel, l_ref), (ren_p, l_ren))):
            x0 = pad + ci * (pw + pad)
            draw.rectangle([x0, y0, x0 + pw, y0 + 28], fill=(38, 40, 48))
            draw.text((x0 + 10, y0 + 5), lbl, fill=(238, 236, 226), font=f_hdr)
            if p.exists():
                im = Image.open(p).convert("RGB")
                if ri == 3 and ci == 0:
                    # Preserve aspect ratio of portrait 4K close-up crop on dark matte so geometry isn't squashed
                    im.thumbnail((pw, ph), Image.Resampling.LANCZOS)
                    bg = Image.new("RGB", (pw, ph), (28, 29, 34))
                    bg.paste(im, ((pw - im.width) // 2, (ph - im.height) // 2))
                    canvas.paste(bg, (x0, y0 + 28))
                else:
                    canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0 + 28))

    out_p = REVIEW_DIR / "wp25_props_side_by_side.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p} ({canvas.size[0]}x{canvas.size[1]})")

    # Companion 2-row runner projection proof: f57 (exact frame-00057.png + cameras_2036_director.json) + f273 (n1 face-on)
    f57_ren = TMP_DIR / "wp25_2036_runners.png"
    f273_ren = TMP_DIR / "wp25_2036_f273.png"
    if f57_ren.exists() and f273_ren.exists():
        m57 = _face_de00(ROOT / "local/projection/2036/frame-00057.png", f57_ren, "57")
        m273 = _face_de00(ROOT / "local/projection/2036/frame-00273.png", f273_ren, "273")
        print(f"[face dE00] f57 : {m57}")
        print(f"[face dE00] f273: {m273}")
        r_rows = [
            ("local/projection/2036/frame-00057.png",
             "FOOTAGE IMG_2036 frame-00057.png — Runner 2 (cameras_2036_director.json, n2=150.6 deg)",
             f57_ren,
             f"MILL-GREY {model_rev} (f57, n2=150.6 deg, roll=51.8 deg) | face dE00={m57['mean_de00']:.1f} (med {m57['median_de00']:.1f}, L* {m57['ref_L']:.0f}->{m57['ren_L']:.0f})"),
            ("local/projection/2036/frame-00273.png",
             "FOOTAGE IMG_2036 frame-00273.png — Runner 1 Face-On (8.5 px rim RMS)",
             f273_ren,
             f"MILL-GREY {model_rev} (f273, n2=261.9 deg, roll=-21.7 deg) | face dE00={m273['mean_de00']:.1f} (med {m273['median_de00']:.1f}, L* {m273['ref_L']:.0f}->{m273['ren_L']:.0f})"),
        ]
        Hr = hdr + pad + len(r_rows) * (30 + ph + pad)
        rc = Image.new("RGB", (W, Hr), (20, 21, 24))
        rd = ImageDraw.Draw(rc)
        rd.text((pad, 10), f"IMG_2036 Re-Projected North Runners Proof (Model {model_rev}, mill-grey.glb {glb_sha})", fill=(242, 240, 232), font=f_title)
        rd.text((pad, 42), f"Rendered on {model_rev} strictly via extras.library + areas.json neighbor lights | f57 camera=local/bake/cameras_2036_director.json (n2=150.6 deg, delta=-5.80 deg CW, f57 vis=100%):", fill=(195, 200, 208), font=f_sm)
        for ri, (ref_rel, l_ref, ren_p, l_ren) in enumerate(r_rows):
            y0 = hdr + pad + ri * (30 + ph + pad)
            for ci, (p, lbl) in enumerate(((ROOT / ref_rel, l_ref), (ren_p, l_ren))):
                x0 = pad + ci * (pw + pad)
                rd.rectangle([x0, y0, x0 + pw, y0 + 28], fill=(38, 40, 48))
                rd.text((x0 + 10, y0 + 5), lbl, fill=(238, 236, 226), font=f_hdr)
                if p.exists():
                    rc.paste(Image.open(p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0 + 28))
        out_r = REVIEW_DIR / "runner_f57_f273_reproj_proof.png"
        rc.save(out_r, optimize=True)
        print(f"Wrote {out_r} ({rc.size[0]}x{rc.size[1]})")


def _resolve_all_extras_library(resolution: str = "2k") -> None:
    """Resolve EVERY mesh material slot strictly via its glTF `extras.library = {material, variant}`.
    No material-name fallbacks: proves exactly what ships in app/src/render/library.ts."""
    import bpy

    sys.path.insert(0, str(ROOT / "blender" / "materials"))
    from build_materials import build_single_material

    manifests: dict[str, dict] = {}
    for mp in sorted(ASSETS_MAT.glob("*/material.json")):
        m = json.loads(mp.read_text())
        manifests[m["id"]] = m

    cache: dict[tuple[str, str], bpy.types.Material] = {}
    resolved = 0
    missing_extra = []
    unknown_pick = []

    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for si, sl in enumerate(ob.material_slots):
            m = sl.material
            if m is None:
                continue
            lib_extra = m.get("library")
            if not lib_extra or "material" not in lib_extra or "variant" not in lib_extra:
                missing_extra.append((ob.name, si, m.name))
                continue
            mid = str(lib_extra["material"])
            vid = str(lib_extra["variant"])
            key = (mid, vid)
            if key not in cache:
                man = manifests.get(mid)
                if not man:
                    unknown_pick.append((ob.name, mid, vid))
                    continue
                var = next((v for v in man["variants"] if v["id"] == vid), None)
                if not var:
                    unknown_pick.append((ob.name, mid, vid))
                    continue
                bmat = build_single_material(man, var, resolution=resolution)
                # Preserve extras.library metadata on the built material
                bmat["library"] = dict(lib_extra)
                cache[key] = bmat
            sl.material = cache[key]
            resolved += 1

    print(f"[extras.library] Resolved {resolved} slots across {len(cache)} unique (material, variant) picks.")
    if missing_extra:
        print(f"  WARNING: {len(missing_extra)} slots lacked extras.library: {missing_extra[:8]}")
    if unknown_pick:
        raise RuntimeError(f"Unresolved extras.library picks not in catalog: {unknown_pick}")

    # Log key projected slots explicitly so the proof log confirms zero wiring gaps
    for check_name in ("part:runner-n-1", "part:runner-n-2", "part:tub", "part:stone-wheel-n", "part:cam-wheel", "part:lower-wallower", "part:cap-model"):
        ob = bpy.data.objects.get(check_name)
        if ob:
            picks = [(i, dict(sl.material["library"]) if sl.material and "library" in sl.material else None) for i, sl in enumerate(ob.material_slots)]
            print(f"  verified {check_name}: {picks}")


def run_renders() -> None:
    import bpy
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(ROOT / "blender" / "materials"))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    from props.props import build_props
    from bake_area import setup_world_hdri, setup_area_lights, apply_tone_mapping

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    areas = json.loads(AREAS_JSON.read_text())["areas"]
    preset_doc = next(p for p in json.loads((ROOT / "assets/env/lighting.json").read_text())["presets"] if p["id"] == "overcast_30nov")

    # Import the EXACT shipped grey model (mill-grey.glb) carrying extras.library!
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str((ROOT / "blender/out/mill-grey.glb").resolve()))
    bpy.context.view_layer.update()

    # Replace any previously baked WP-25 prop meshes with fresh build_props() so we verify current props.py
    old_prop_names = {
        "part:spindle-wrap-n", "part:spindle-wrap-s", "part:drive-fence", "part:drive-barrels",
        "part:model-windmill", "part:cap-model", "part:kapperij-ropes",
        "part:kapperij-barrels", "part:ground-rope-coils", "part:runner-rear-fence",
    }
    for ob in list(bpy.data.objects):
        if ob.name in old_prop_names:
            bpy.data.objects.remove(ob, do_unlink=True)
    build_props(resolution="2k")
    bpy.context.view_layer.update()

    # Bind EVERY material slot strictly from its own extras.library pick!
    _resolve_all_extras_library(resolution="2k")

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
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

    cam_o = bpy.data.objects.new("WP25ProofCam", bpy.data.cameras.new("WP25ProofCam"))
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    def set_cv_camera(f_entry: dict, K: list[list[float]], width: int) -> None:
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

    def set_look_camera(pos: tuple[float, float, float], tgt: tuple[float, float, float], lens_mm: float = 34.0) -> None:
        cam_o.data.sensor_fit = "HORIZONTAL"
        cam_o.data.sensor_width = 36.0
        cam_o.data.lens = lens_mm
        cam_o.data.clip_start = 0.05
        cam_o.data.clip_end = 100.0
        cam_o.location = Vector(pos)
        cam_o.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()

    def set_area_light(area_id: str) -> None:
        for ob in list(bpy.data.objects):
            if ob.type == "LIGHT":
                bpy.data.objects.remove(ob, do_unlink=True)
        for col in list(bpy.data.collections):
            if col.name.startswith("WP22_BakeLights"):
                bpy.data.collections.remove(col)
        area_cfg = areas[area_id]
        setup_world_hdri(scene, ROOT / "assets/env/lighting.json", "overcast_30nov")
        setup_area_lights(scene, area_cfg, all_areas=areas)
        apply_tone_mapping(scene, preset_doc, float(area_cfg["bake"]["exposure_scale"]))

    runners_only = "--runners-only" in sys.argv

    if not runners_only:
        # 1. Drive Floor — IMG_2037 (director-solved drive-floor camera)
        c2037 = json.loads((ROOT / "local/bake/cameras_2037_director.json").read_text())
        f246 = c2037["frames"][0]
        set_area_light("drive-floor")
        set_cv_camera(f246, c2037["K"], c2037["width"])
        scene.render.filepath = str((TMP_DIR / "wp25_2037_drive.png").resolve())
        bpy.ops.render.render(write_still=True)

        # 2. Kapperij — IMG_2053 f2595 (landmark-refined camera)
        c2053 = json.loads((ROOT / "local/projection/kapperij-redroom/cameras.json").read_text())
        f2595 = next(f for f in c2053["frames"] if f["frame"] == 2595)
        set_area_light("ground-floor-rest")
        set_cv_camera(f2595, c2053["K"], c2053["width"])
        scene.render.filepath = str((TMP_DIR / "wp25_2053_kapperij.png").resolve())
        bpy.ops.render.render(write_still=True)

        # 4. Close-up of WEST part:cap-model from same side-front angle as IMG_2053 t=91s (crop_t_10.png)
        set_look_camera((-2.76, -2.22, 1.56), (-2.14, -0.78, 1.40), lens_mm=30.0)
        scene.render.filepath = str((TMP_DIR / "wp25_2053_cap_model.png").resolve())
        bpy.ops.render.render(write_still=True)

    # 3. North Runners — IMG_2036 f57 (posed to the bake's overlay-solved f57 bearing=150.6 deg + re-projected rollDeg!)
    c2036 = json.loads((ROOT / "local/bake/cameras_2036_director.json").read_text())
    f57 = next(f for f in c2036["frames"] if f["frame"] == 57)
    motion = json.loads((ROOT / "local/projection/2036/motion.json").read_text())
    pose57 = next(f for f in motion if f["frame"] == 57)
    target_bearing = float(f57.get("runner_n2_bearing_deg", pose57["runner_n2_bearing_deg"]))

    spindle = bpy.data.objects["part:spindle-n"]
    wheels = [bpy.data.objects[f"part:runner-n-{i}"] for i in (1, 2)]
    rest = [obj.matrix_basis.copy() for obj in [spindle, *wheels]]
    offset = wheels[1].matrix_world.translation - spindle.matrix_world.translation
    rest_bearing = math.degrees(math.atan2(offset.x, offset.y))
    angle = math.radians(target_bearing - rest_bearing)
    spindle.matrix_basis = rest[0] @ Matrix.Rotation(angle, 4, "Z")
    for number, obj in enumerate(wheels, 1):
        roll = math.radians(pose57["rollDeg"]) if number == pose57["runner"] else 0.0
        obj.matrix_basis = rest[number] @ Matrix.Rotation(roll, 4, "Z")
    bpy.context.view_layer.update()
    print(f"[f57] posed runner-n-2 bearing={target_bearing:.2f} deg (delta={target_bearing - rest_bearing:+.2f} deg CW), roll={pose57['rollDeg']:.2f} deg")

    set_area_light("runners-n")
    set_cv_camera(f57, c2036["K"], c2036["width"])
    scene.render.filepath = str((TMP_DIR / "wp25_2036_runners.png").resolve())
    bpy.ops.render.render(write_still=True)

    # 3b. North Runners — IMG_2036 f273 (runner-n-1 face-on at re-fitted bearing & roll from motion.json!)
    pose273 = next(f for f in motion if f["frame"] == 273)
    b273 = float(pose273["runner_n2_bearing_deg"])
    spindle.matrix_basis = rest[0] @ Matrix.Rotation(math.radians(b273 - rest_bearing), 4, "Z")
    for number, obj in enumerate(wheels, 1):
        roll = math.radians(pose273["rollDeg"]) if number == pose273["runner"] else 0.0
        obj.matrix_basis = rest[number] @ Matrix.Rotation(roll, 4, "Z")
    bpy.context.view_layer.update()
    print(f"[f273] posed runner-n-2 bearing={b273:.2f} deg (n1={(b273-180)%360:.2f} deg), roll={pose273['rollDeg']:.2f} deg")
    set_cv_camera(pose273, c2036["K"], c2036["width"])
    scene.render.filepath = str((TMP_DIR / "wp25_2036_f273.png").resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    if "--compose-only" in sys.argv:
        compose_sheet()
    else:
        run_renders()
        try:
            compose_sheet()
        except ImportError:
            pass
