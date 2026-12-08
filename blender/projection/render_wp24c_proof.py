#!/usr/bin/env python3
"""Render pixel-aligned WP-24c Exterior Camera-Projected PBR proof sheet on 952d695 mill-grey.glb:
  - Row 1: IMG_2065 (water side — shed walls/doors, west roof, drying-shed & chalk racks, thatch)
  - Row 2: IMG_2058 (north-east — east/north shed walls, east/north roof, NE mossy thatch)
  - Row 3: IMG_2051 f195 (SW stage close-up — wet chevron stage deck, mint weeg skirt, netted+mossy thatch)
  - Row 4: IMG_2042 f93 (NE stage close-up — warm wet chevron stage deck, mint skirt, netted thatch)

Applies `wp24c_uv.assign()` + `exterior-projected` materials in-memory onto `blender/out/mill-grey.glb`
(while keeping all other 80+ parts strictly on their own `extras.library` picks!) and renders under
Khronos PBR Neutral + overcast_30nov HDRI (`assets/env/lighting.json`, calibrated stage-exterior EV).

Output: review/materials/wp24c_exterior_projected_side_by_side.png
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = ROOT / "review" / "materials"
TMP_DIR = ROOT / "local" / "projection" / "exterior" / "_proof_tmp"
ASSETS_MAT = ROOT / "assets" / "materials"
CAMS_JSON = ROOT / "local" / "projection" / "exterior" / "cameras.json"
BAKED_MANIFEST = ROOT / "local" / "projection" / "exterior" / "baked" / "manifest.json"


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


def _masked_de00(ref_path: Path, ren_path: Path, mask_npy: Path) -> tuple[float, float]:
    import cv2
    import numpy as np
    from PIL import Image

    ren = np.asarray(Image.open(ren_path).convert("RGB"), dtype=float) / 255.0
    h, w, _ = ren.shape
    ref = np.asarray(Image.open(ref_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=float) / 255.0
    vm = np.load(mask_npy).astype(np.uint8)
    vm_s = cv2.resize(vm, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    if vm_s.sum() < 64:
        return 0.0, 0.0
    de = _ciede2000(_rgb_to_lab(ref[vm_s]), _rgb_to_lab(ren[vm_s]))
    return round(float(de.mean()), 1), round(float(np.median(de)), 1)


def _glb_meta() -> tuple[str, str]:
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
    cams = json.loads(CAMS_JSON.read_text())
    man = json.loads(BAKED_MANIFEST.read_text())
    model_rev, glb_sha = _glb_meta()

    f_title = _load_font(25, bold=True)
    f_hdr = _load_font(15, bold=True)
    f_sm = _load_font(14, bold=False)

    pw, ph = 960, 540
    pad = 14
    hdr = 74

    rows_meta = [
        ("2065", "FOOTAGE IMG_2065.jpeg — Water Side (match_cameras.json 2065, RMS 31.6 px)",
         "EXTERIOR-PROJECTED (shed walls/doors, west roof, drying-shed racks, thatch)"),
        ("2058", "FOOTAGE IMG_2058.jpeg — North-East (match_cameras.json 2058, RMS 24.7 px)",
         "EXTERIOR-PROJECTED (east/north shed walls, east pantile roof, NE mossy thatch)"),
        ("i2051_f0195", "FOOTAGE IMG_2051 f195 — SW Stage Close-Up (RMS 30.6 px, zero people/sails)",
         "EXTERIOR-PROJECTED (wet chevron stage deck, mint weeg skirt, netted+mossy thatch)"),
        ("i2042_f0093", "FOOTAGE IMG_2042 f93 — NE Stage Close-Up (tail/rope/visitors masked)",
         "EXTERIOR-PROJECTED (warm wet chevron stage deck, mint skirt, netted thatch)"),
    ]

    cov_str = " | ".join(f"{k}:{man['objects'][k]['coveragePct']:.0f}%" for k in man["objects"])

    W = pad * 3 + pw * 2
    H = hdr + pad + len(rows_meta) * (30 + ph + pad)
    canvas = Image.new("RGB", (W, H), (20, 21, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"WP-24c Exterior Camera-Projected PBR Proof (Model {model_rev}, mill-grey.glb {glb_sha})", fill=(242, 240, 232), font=f_title)
    draw.text((pad, 44), f"6 exterior-projected variants feathered over tileables (sky/people/reeds/sails/tail/glare masked) | Atlas cov: {cov_str}", fill=(195, 200, 208), font=f_sm)

    for ri, (key, l_ref, l_ren_base) in enumerate(rows_meta):
        y0 = hdr + pad + ri * (30 + ph + pad)
        ref_p = ROOT / cams[key]["file_rel"]
        ren_p = TMP_DIR / f"wp24c_{key}.png"
        mask_p = ROOT / "local" / "projection" / "exterior" / "masks" / f"{key}_valid.npy"
        de_mean, de_med = _masked_de00(ref_p, ren_p, mask_p) if ren_p.exists() else (0.0, 0.0)
        l_ren = f"{l_ren_base} | dE00={de_mean:.1f} (med {de_med:.1f})"
        print(f"[proof {key:11s}] valid-region dE00 mean={de_mean:.1f}, med={de_med:.1f}")
        for ci, (p, lbl) in enumerate(((ref_p, l_ref), (ren_p, l_ren))):
            x0 = pad + ci * (pw + pad)
            draw.rectangle([x0, y0, x0 + pw, y0 + 28], fill=(38, 40, 48))
            draw.text((x0 + 10, y0 + 5), lbl, fill=(238, 236, 226), font=f_hdr)
            if p.exists():
                im = Image.open(p).convert("RGB")
                # Letterbox 4:3 (2065/2058) cleanly into 16:9 panel without distorting aspect ratio!
                if abs(im.width / im.height - pw / ph) > 0.05:
                    im.thumbnail((pw, ph), Image.Resampling.LANCZOS)
                    bg = Image.new("RGB", (pw, ph), (28, 30, 35))
                    bg.paste(im, ((pw - im.width) // 2, (ph - im.height) // 2))
                    canvas.paste(bg, (x0, y0 + 28))
                else:
                    canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x0, y0 + 28))

    out_p = REVIEW_DIR / "wp24c_exterior_projected_side_by_side.png"
    canvas.save(out_p, optimize=True)
    print(f"Wrote {out_p} ({canvas.size[0]}x{canvas.size[1]})")


def run_renders() -> None:
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector

    sys.path.insert(0, str(ROOT / "blender"))
    sys.path.insert(0, str(ROOT / "blender" / "materials"))
    sys.path.insert(0, str(ROOT / "blender" / "bake"))
    sys.path.insert(0, str(ROOT / "blender" / "projection"))
    import wp24c_uv
    from build_materials import build_single_material
    from bake_area import setup_world_hdri, apply_tone_mapping
    from camera_match import cam_R_from_ypr

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    cams = json.loads(CAMS_JSON.read_text())
    areas = json.loads((ROOT / "blender" / "bake" / "areas.json").read_text())["areas"]
    preset_doc = next(p for p in json.loads((ROOT / "assets/env/lighting.json").read_text())["presets"] if p["id"] == "overcast_30nov")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str((ROOT / "blender/out/mill-grey.glb").resolve()))
    bpy.context.view_layer.update()

    # Load all library manifests
    manifests = {}
    for mp in sorted(ASSETS_MAT.glob("*/material.json")):
        m = json.loads(mp.read_text())
        manifests[m["id"]] = m

    # Resolve EVERY existing mesh slot strictly from its own extras.library pick
    cache: dict[tuple[str, str], bpy.types.Material] = {}
    def get_mat(mid: str, vid: str):
        key = (mid, vid)
        if key not in cache:
            man = manifests[mid]
            var = next(v for v in man["variants"] if v["id"] == vid)
            cache[key] = build_single_material(man, var, resolution="2k")
        return cache[key]

    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for sl in ob.material_slots:
            if sl.material and "library" in sl.material:
                le = sl.material["library"]
                sl.material = get_mat(str(le["material"]), str(le["variant"]))

    # Now apply WP-24c exterior-projected UVs + materials onto the 6 target groups (in-memory proof on 952d695!)
    for target_id, (obj_name, slot_tuple) in wp24c_uv.TARGET_SPEC.items():
        ob = bpy.data.objects[obj_name]
        _, uv_proj, groups = wp24c_uv.assign(ob, target_id)
        me = ob.data
        uv0 = me.uv_layers[0].data
        proj_mat = get_mat("exterior-projected", target_id)
        slot_set = set(slot_tuple)
        keep_si = slot_tuple[0]
        for poly in me.polygons:
            if poly.material_index in slot_set and groups[poly.index] != 0:
                for li in poly.loop_indices:
                    uv0[li].uv = (float(uv_proj[li][0]), float(uv_proj[li][1]))
                poly.material_index = keep_si
        me.materials[keep_si] = proj_mat
        ft = me.uv_layers.get(wp24c_uv.LAYER)
        if ft is not None and len(me.uv_layers) > 1:
            me.uv_layers.remove(ft)
        me.update()
        print(f"[wp24c] Bound exterior-projected/{target_id} onto {obj_name} slots {slot_tuple}")

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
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

    setup_world_hdri(scene, ROOT / "assets/env/lighting.json", "overcast_30nov")
    ext_exp = float(areas["stage-exterior"]["bake"]["exposure_scale"])
    apply_tone_mapping(scene, preset_doc, ext_exp)

    cam_o = bpy.data.objects.new("WP24cCam", bpy.data.cameras.new("WP24cCam"))
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    cap = bpy.data.objects.get("part:cap")
    ws = bpy.data.objects.get("part:windshaft")
    cap_rest = cap.matrix_basis.copy() if cap else None
    ws_rest = ws.matrix_basis.copy() if ws else None

    for key in ("2065", "2058", "i2051_f0195", "i2042_f0093"):
        c = cams[key]
        if cap and cap_rest:
            cap.matrix_basis = cap_rest @ Matrix.Rotation(math.radians(float(c.get("cap_yaw_deg", 0.0))), 4, "Z")
        if ws and ws_rest:
            ws.matrix_basis = ws_rest @ Matrix.Rotation(math.radians(float(c.get("sail_roll_deg", 0.0))), 4, "Y")
        bpy.context.view_layer.update()

        W, H = int(c["width"]), int(c["height"])
        rw = 1280
        rh = int(round(rw * H / W))
        scene.render.resolution_x = rw
        scene.render.resolution_y = rh

        cam_o.data.sensor_fit = "HORIZONTAL"
        cam_o.data.sensor_width = 36.0
        cam_o.data.lens = float(c["f_mm"])
        cam_o.data.clip_start = 0.08
        cam_o.data.clip_end = 500.0
        R_wc = cam_R_from_ypr(*c["ypr"])
        bm = Matrix(R_wc.T.tolist()).to_4x4()
        bm.translation = Vector(c["pos"])
        cam_o.matrix_world = bm

        out_img = TMP_DIR / f"wp24c_{key}.png"
        scene.render.filepath = str(out_img.resolve())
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
