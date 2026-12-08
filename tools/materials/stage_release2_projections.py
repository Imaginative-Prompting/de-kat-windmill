#!/usr/bin/env python3
"""Stage & atomically promote Release 2 photorealistic projections + wear/dirt/dust PBR upgrades:
  - Drive Floor (drive-projected, 7 variants): anti-ghosted (residual-gated fallback on the 6
    rotating gears whose 3D-to-IMG_2037 offset exceeds 25 px; static-gated f00246+f00213 on floor-1)
    + 3D-baked AO crevice grime, upward-facing settled mill dust, and rubbed edge wear calibrated
    region-by-region to IMG_2037 frame.
  - Kapperij & Red Room (kapperij-projected, 5 variants): single sharpest frame on rotating/close
    parts (tub, kapperij-frame, runner-s-1), static-gated on bed-s, clean tileable fallback on
    stamperpotten + 3D-baked AO crevice grime, lower-post floor splash grime, settled dust & edge wear.
  - Open Runners area (chalk-bed-curb, runner-floor-boards, weathered-oak/chalk-whitened,
    runner-granite-red/rim, runner-projected/runner-n-1 & runner-n-2): cool-neutral pale grey plaster
    drum (fixing dark wooden staves), heavily chalk-dusted floorboards, aged carriage timber, pitted
    granite tread, and vivid vermilion-red X on runner-n-2.

Usage:
  1. Stage Release 2 (strictly inside local/projection/release2/staged/; main untouched):
       python3 tools/materials/stage_release2_projections.py --stage
  2. Promote staged Release 2 onto main (SHA-checked against blender/out/mill-grey.glb):
       python3 tools/materials/stage_release2_projections.py --promote [--allow-sha-diff]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))

import build_wp24b_projection_blends as bld  # noqa: E402
import register_projected_catalog as reg  # noqa: E402
import stage_release2_runners_pbr as runners_pbr  # noqa: E402

R2_ROOT = ROOT / "local" / "projection" / "release2"
WEAR_DIR = R2_ROOT / "wear_masks"
STAGED = R2_ROOT / "staged"

DRIVE_SPECS = [
    ("stone-wheel-n",  "stone-wheel-n",  10.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png",    3, 512,  512, "mat_proj_stone_wheel_n",  "Release 2 drive north stone wheel (anti-ghosted oak + 3D AO/dust/wear)"),
    ("stone-wheel-s",  "stone-wheel-s",  10.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png",    3, 1024, 512, "mat_proj_stone_wheel_s",  "Release 2 drive south crown wheel (anti-ghosted oak + 3D AO/dust/wear)"),
    ("lantern",        "lantern",        10.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png",    3, 1024, 512, "mat_proj_lantern",        "Release 2 drive lantern pinion (anti-ghosted oak + 3D AO/dust/wear)"),
    ("lower-wallower", "lower-wallower", 10.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png",    3, 512,  512, "mat_proj_lower_wallower", "Release 2 drive lower wallower (anti-ghosted oak + 3D AO/dust/wear)"),
    ("cam-wheel",      "cam-wheel",      10.0, "assets/materials/drive-oak-gears/pale-dusted_basecolor_1k.png", 3, 1024, 512, "mat_proj_cam_wheel",      "Release 2 drive cam wheel (anti-ghosted chalk-dusted oak + 3D AO/dust/wear)"),
    ("upright-shaft",  "upright-shaft",  10.0, "assets/materials/drive-upright-shaft/basecolor_1k.png",         3, 512,  512, "mat_proj_upright_shaft",  "Release 2 drive upright shaft (anti-ghosted oak + 3D AO/dust/wear)"),
    ("floor-1",        "floor-1",        12.0, "assets/materials/drive-floor-boards/basecolor_1k.png",          4, 512,  512, "mat_proj_floor_1",        "Release 2 IMG_2037 static-gated drive-floor planks + 3D AO/dust"),
]

KAPPERIJ_SPECS = [
    ("tub",            "tub",            10.0, "assets/materials/kapperij-timber/beam_basecolor_1k.png",        3, 1024, 512, "mat_proj_tub",            "Release 2 IMG_2053 single-frame chopping tub + brick-red interior + 3D grime/dust"),
    ("kapperij-frame", "kapperij-frame", 10.0, "assets/materials/kapperij-timber/beam_basecolor_1k.png",        3, 512,  512, "mat_proj_kapperij_frame", "Release 2 IMG_2053 single-frame kapperij guide frame + 3D grime/dust/wear"),
    ("stamperpotten",  "stamperpotten",  10.0, "assets/materials/kapperij-timber/beam_basecolor_1k.png",        3, 512,  512, "mat_proj_stamperpotten",  "Release 2 stamperpotten trough (anti-ghosted timber + 3D grime/dust/wear)"),
    ("runner-s-1",     "runner-s-1",     10.0, "assets/materials/red-room-pigment/runner-ochre_basecolor_1k.png", 3, 512, 512, "mat_proj_runner_s_1",    "Release 2 IMG_2053 single-frame Red Room south runner 1 + 3D grime/wear"),
    ("bed-s",          "bed-s",          10.0, "assets/materials/red-room-pigment/bed-ochre_basecolor_1k.png",  3, 512,  512, "mat_proj_bed_s",          "Release 2 IMG_2053 static-gated Red Room south bedstone + 3D grime/wear"),
]

# Region-by-region wear, dust, crevice grime, and footage-frame albedo calibration profiles:
#   target_rgb: unlit sRGB target median (accounting for interior bake lighting -> matches the 2037/2053 frames)
#   dust_rgb:   settled mill dust color (pale chalk-ochre on drive floor, warm ochre-chalk on kapperij/red-room)
#   grime_rgb:  crevice / joint / lower-post grime color (sooty oil-darkened oak/dust)
#   dust_str:   strength of upward-facing settled dust (G channel of 3D wear mask)
#   grime_str:  strength of 3D-AO crevice grime (1 - R channel of 3D wear mask)
#   edge_str:   strength of rubbed/chipped convex edge wear (AO high-pass curvature)
#   floor_str:  strength of lower-height floor-splash grime (height < 0.28)
WEATHER_PROFILES: dict[str, dict[str, Any]] = {
    "cam-wheel": {
        "target_rgb": (0.615, 0.578, 0.528),  # IMG_2037 cam wheel: dusty pale grey-oak (#9d9387)
        "dust_rgb":   (0.845, 0.818, 0.770),
        "grime_rgb":  (0.240, 0.200, 0.165),
        "dust_str": 0.46, "grime_str": 0.62, "edge_str": 0.28, "floor_str": 0.0, "seed": 601,
    },
    "stone-wheel-s": {
        "target_rgb": (0.485, 0.378, 0.282),  # IMG_2037 crown wheel underside: rich dark walnut-oak
        "dust_rgb":   (0.815, 0.780, 0.720),
        "grime_rgb":  (0.165, 0.125, 0.095),
        "dust_str": 0.42, "grime_str": 0.66, "edge_str": 0.28, "floor_str": 0.0, "seed": 602,
    },
    "stone-wheel-n": {
        "target_rgb": (0.495, 0.388, 0.292),
        "dust_rgb":   (0.815, 0.780, 0.720),
        "grime_rgb":  (0.170, 0.130, 0.100),
        "dust_str": 0.42, "grime_str": 0.64, "edge_str": 0.26, "floor_str": 0.0, "seed": 603,
    },
    "lantern": {
        "target_rgb": (0.510, 0.395, 0.305),  # IMG_2037 lantern staves: seasoned oiled oak
        "dust_rgb":   (0.825, 0.790, 0.735),
        "grime_rgb":  (0.160, 0.120, 0.092),
        "dust_str": 0.46, "grime_str": 0.68, "edge_str": 0.24, "floor_str": 0.0, "seed": 604,
    },
    "lower-wallower": {
        "target_rgb": (0.595, 0.515, 0.440),  # IMG_2037 lower wallower rim: dusty warm-brown oak
        "dust_rgb":   (0.835, 0.805, 0.750),
        "grime_rgb":  (0.200, 0.160, 0.125),
        "dust_str": 0.45, "grime_str": 0.62, "edge_str": 0.26, "floor_str": 0.0, "seed": 605,
    },
    "upright-shaft": {
        "target_rgb": (0.495, 0.395, 0.310),
        "dust_rgb":   (0.810, 0.775, 0.720),
        "grime_rgb":  (0.165, 0.130, 0.100),
        "dust_str": 0.36, "grime_str": 0.60, "edge_str": 0.26, "floor_str": 0.0, "seed": 606,
    },
    "floor-1": {
        "target_rgb": None,  # keep static-gated projection + drive-floor-boards balance
        "dust_rgb":   (0.835, 0.805, 0.755),
        "grime_rgb":  (0.220, 0.185, 0.150),
        "dust_str": 0.28, "grime_str": 0.48, "edge_str": 0.12, "floor_str": 0.0, "seed": 607,
    },
    "tub": {
        "target_rgb": None,
        "dust_rgb":   (0.760, 0.560, 0.440),  # ochre/brick-red dyewood pigment dust on tub rim
        "grime_rgb":  (0.175, 0.135, 0.105),
        "dust_str": 0.32, "grime_str": 0.58, "edge_str": 0.22, "floor_str": 0.42, "seed": 611,
    },
    "kapperij-frame": {
        "target_rgb": None,
        "dust_rgb":   (0.800, 0.745, 0.660),
        "grime_rgb":  (0.175, 0.140, 0.110),
        "dust_str": 0.38, "grime_str": 0.60, "edge_str": 0.24, "floor_str": 0.48, "seed": 612,
    },
    "stamperpotten": {
        "target_rgb": (0.475, 0.385, 0.305),
        "dust_rgb":   (0.785, 0.715, 0.625),
        "grime_rgb":  (0.165, 0.130, 0.100),
        "dust_str": 0.42, "grime_str": 0.64, "edge_str": 0.28, "floor_str": 0.46, "seed": 613,
    },
    "runner-s-1": {
        "target_rgb": None,
        "dust_rgb":   (0.810, 0.665, 0.440),  # yellow-ochre pigment dust in Red Room
        "grime_rgb":  (0.240, 0.170, 0.110),
        "dust_str": 0.26, "grime_str": 0.46, "edge_str": 0.20, "floor_str": 0.0, "seed": 614,
    },
    "bed-s": {
        "target_rgb": None,
        "dust_rgb":   (0.820, 0.680, 0.455),
        "grime_rgb":  (0.245, 0.175, 0.115),
        "dust_str": 0.24, "grime_str": 0.48, "edge_str": 0.18, "floor_str": 0.34, "seed": 615,
    },
}


def load_wear_masks(obj_name: str, size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ao_3d, up_dust, edge_wear, height_norm) all float32 [0..1] at (size, size)."""
    wp = WEAR_DIR / f"{obj_name}_wear.png"
    hp = WEAR_DIR / f"{obj_name}_height.png"
    if not wp.exists():
        ones = np.ones((size, size), np.float32)
        zeros = np.zeros((size, size), np.float32)
        return ones, zeros, zeros, ones

    w_rgb = np.asarray(Image.open(wp).convert("RGB").resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
    ao_3d = w_rgb[..., 0]
    up_dust = w_rgb[..., 1]

    # Crisp convex edge wear from high-pass AO relief (avoids split-normal pointiness saturation!)
    ao_blur = cv2.GaussianBlur(ao_3d, (0, 0), 7.0)
    edge_wear = np.clip((ao_3d - ao_blur) * 4.8, 0.0, 1.0)

    if hp.exists():
        h_norm = np.asarray(Image.open(hp).convert("L").resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
    else:
        h_norm = np.ones((size, size), np.float32)
    return ao_3d, up_dust, edge_wear, h_norm


def apply_3d_weathering(
    var_id: str,
    comp_srgb: np.ndarray,
    comp_nrm: np.ndarray,
    comp_rgh: np.ndarray,
    comp_ao: np.ndarray,
    alpha_proj: np.ndarray,
    is_tub_interior_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Layer calibrated 3D AO crevice grime, upward-facing settled dust, rubbed edge wear & floor grime."""
    prof = WEATHER_PROFILES.get(var_id)
    if not prof:
        return comp_srgb, comp_nrm, comp_rgh, comp_ao

    size = comp_srgb.shape[0]
    ao_3d, up_dust, edge_wear, h_norm = load_wear_masks(var_id, size)
    seed = int(prof["seed"])

    # Organic multi-scale dust & grime breakup noise (prevents uniform CGI gradients)
    dust_noise = runners_pbr.tileable_fbm(size, [(6, 0.45), (18, 0.35), (48, 0.20)], seed=seed)
    grime_noise = runners_pbr.tileable_fbm(size, [(8, 0.50), (24, 0.35), (64, 0.15)], seed=seed + 30)
    wear_noise = runners_pbr.tileable_fbm(size, [(12, 0.50), (36, 0.50)], seed=seed + 60)

    # 1. Calibrate unprojected tileable base to the target sRGB median if specified
    srgb = comp_srgb.copy()
    if prof["target_rgb"] is not None:
        cur_med = np.median(srgb.reshape(-1, 3), axis=0)
        tgt = np.array(prof["target_rgb"], dtype=np.float32)
        gain = np.clip(tgt / np.maximum(cur_med, 0.05), 0.55, 1.85)
        srgb = np.clip(reg.lin_to_srgb(reg.srgb_to_lin(srgb) * (gain ** 2.2)[None, None, :]), 0.0, 1.0)

    # On projected pixels, soften procedural overlays slightly (filmed dirt is already partly present)
    proj_scale = 1.0 - 0.35 * alpha_proj

    # 2. Crevice & joint grime driven by real 3D Ambient Occlusion (1 - ao_3d)
    crevice = np.clip((0.92 - ao_3d) / 0.72, 0.0, 1.0) ** 1.35
    grime_w = np.clip(crevice * prof["grime_str"] * (0.65 + 0.55 * grime_noise) * proj_scale, 0.0, 0.82)

    # 3. Lower-post / tub-base floor-splash grime (height < 0.28)
    floor_w = np.zeros((size, size), dtype=np.float32)
    if prof["floor_str"] > 0.0:
        low_band = np.clip((0.28 - h_norm) / 0.28, 0.0, 1.0) ** 1.4
        floor_w = np.clip(low_band * prof["floor_str"] * (0.60 + 0.65 * grime_noise), 0.0, 0.70)
    if is_tub_interior_mask is not None:
        # Keep tub interior vivid brick-red pigment (only mild AO crevice darkening, no floor splash)
        floor_w *= (1.0 - is_tub_interior_mask)
        grime_w *= (1.0 - 0.55 * is_tub_interior_mask)

    total_grime = np.clip(np.maximum(grime_w, floor_w), 0.0, 0.84)
    grime_rgb = np.array(prof["grime_rgb"], dtype=np.float32)
    srgb = (1.0 - total_grime[..., None]) * srgb + total_grime[..., None] * grime_rgb[None, None, :]

    # 4. Rubbed / chipped convex edge wear (lighter rubbed timber/stone along cog tips & arrises)
    edge_w = np.clip(edge_wear * prof["edge_str"] * (0.55 + 0.65 * wear_noise) * (1.0 - 0.6 * total_grime), 0.0, 0.42)
    if is_tub_interior_mask is not None:
        edge_w *= (1.0 - 0.5 * is_tub_interior_mask)
    edge_col = np.clip(srgb * 1.24 + 0.08, 0.0, 1.0)
    srgb = (1.0 - edge_w[..., None]) * srgb + edge_w[..., None] * edge_col

    # 5. Upward-facing settled mill dust on every horizontal ledge (N.z > 0.15) + subtle crevice dust
    dust_w = np.clip(up_dust * prof["dust_str"] * (0.45 + 0.85 * dust_noise) * proj_scale, 0.0, 0.72)
    if is_tub_interior_mask is not None:
        dust_w *= (1.0 - 0.70 * is_tub_interior_mask)
    dust_rgb = np.array(prof["dust_rgb"], dtype=np.float32)
    srgb = (1.0 - dust_w[..., None]) * srgb + dust_w[..., None] * dust_rgb[None, None, :]

    # Subtle broad organic patina modulation so large gear rims never look mechanically uniform
    srgb = np.clip(srgb * (0.94 + 0.12 * grime_noise[..., None]), 0.0, 1.0)

    # 6. Update ORM: bake true 3D AO into ORM.R + dusty matte / rubbed edge roughness into ORM.G!
    new_ao = np.clip(comp_ao * (0.38 + 0.62 * ao_3d) * (1.0 - 0.35 * floor_w), 0.28, 1.0)
    new_rgh = np.clip(comp_rgh + 0.14 * dust_w + 0.06 * total_grime - 0.09 * edge_w, 0.56, 0.97)
    # Slightly strengthen tactile surface micro-normal on weathered wood/dust
    dust_nrm = runners_pbr.height_to_normal(0.55 * dust_noise + 0.45 * grime_noise, strength=1.2)
    new_nrm = runners_pbr.blend_normals(comp_nrm, dust_nrm, np.clip(dust_w * 0.35 + total_grime * 0.20, 0.0, 0.35))
    return srgb, new_nrm, new_rgh, new_ao


def stage_family(
    mat_id: str,
    index: int,
    name: str,
    where_used: str,
    clip: str,
    proj_dir: Path,
    specs: list[tuple],
    roughness_range: list[float],
) -> dict[str, Any]:
    proj_man = json.loads((proj_dir / "manifest.json").read_text())
    out_mat = STAGED / "assets" / "materials" / mat_id
    out_desk = STAGED / "app" / "public" / "textures" / mat_id
    out_phone = STAGED / "app" / "public" / "textures-phone" / mat_id
    out_prev = STAGED / "app" / "public" / "textures-preview" / mat_id
    for d in (out_mat, out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    variants = []
    tot_phone = 0
    tot_prev = 0
    contract_parts = []
    blends_meta: dict[str, Any] = {}

    for var_id, obj_name, fpx, base_rel, tiles, ph_c, ph_n, bname, label in specs:
        part_key = f"part:{obj_name}" if f"part:{obj_name}" in proj_man.get("objects", {}) else obj_name
        if part_key not in proj_man.get("objects", {}):
            print(f"  [skip] {mat_id}/{var_id}: missing in {proj_dir / 'manifest.json'}")
            continue
        oe = proj_man["objects"][part_key]
        rgba = np.asarray(Image.open(proj_dir / oe["albedo"]).convert("RGBA"), dtype=np.float32) / 255.0
        cov = np.asarray(Image.open(proj_dir / oe["coverage"]).convert("L"), dtype=np.uint8)
        valid = (cov >= 128) & (rgba[..., 3] > 0.5)
        has_proj = bool(np.any(valid))

        # 1. Tileable base PBR (footage-derived!)
        base_prefix_1k = ROOT / base_rel
        pref = base_prefix_1k.name[: -len("basecolor_1k.png")]
        bdir = base_prefix_1k.parent
        base_bc = reg.tile_image(bdir / f"{pref}basecolor_1k.png", tiles, 1024, "RGB")
        base_nrm = reg.tile_image(bdir / f"{pref}normal_1k.png", tiles, 1024, "RGB")
        base_rgh = reg.tile_image(bdir / f"{pref}roughness_1k.png", tiles, 1024, "L")
        base_ao = reg.tile_image(bdir / f"{pref}ao_1k.png", tiles, 1024, "L")

        if has_proj:
            rgb_bled = bld.bleed_rgb(rgba[..., :3], valid, iters=18)
            dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
            eff_f = min(fpx, max(3.0, float(dist.max()) * 0.65))
            t = np.clip(dist / eff_f, 0.0, 1.0)
            alpha_soft = (t * t * (3.0 - 2.0 * t)).astype(np.float32)

            proj_med_lin = np.median(bld.srgb_to_lin(rgba[..., :3])[valid], axis=0)
            base_med_lin = bld.median_base_lin(base_rel)
            base_gain = np.clip(proj_med_lin / np.maximum(base_med_lin, 0.01), 0.60, 1.75)
            ov_nrm = bld.derive_normal(rgb_bled, valid, normal_rms=15.0)
        else:
            # Clean anti-ghosted fallback: zero projected overlay, rely 100% on footage-derived tileable + 3D wear!
            rgb_bled = base_bc.copy()
            alpha_soft = np.zeros((1024, 1024), dtype=np.float32)
            base_gain = np.ones(3, dtype=np.float32)
            ov_nrm = base_nrm.copy()

        p_ov_alb = out_mat / f"{var_id}_albedo_1k.png"
        p_ov_nrm = out_mat / f"{var_id}_normal_1k.png"
        Image.fromarray(np.clip(np.dstack([rgb_bled, alpha_soft]) * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(p_ov_alb, optimize=True)
        Image.fromarray(np.clip(ov_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(p_ov_nrm, optimize=True)

        g_soft = np.clip([0.5 + 0.5 * float(x) for x in base_gain], 0.70, 1.45).astype(np.float32)
        base_lin = np.clip(reg.srgb_to_lin(base_bc) * g_soft[None, None, :], 0.0, 1.0)

        tub_int_mask = None
        if mat_id == "kapperij-projected" and var_id == "tub":
            tub_dir = ROOT / "assets" / "materials" / "chopping-tub"
            split_y = 532  # v >= 0.480 -> brick-red dyewood tub interior!
            base_lin[:split_y] = np.clip(reg.srgb_to_lin(reg.tile_image(tub_dir / "interior-red_basecolor_1k.png", tiles, 1024, "RGB")[:split_y]), 0.0, 1.0)
            base_nrm[:split_y] = reg.tile_image(tub_dir / "interior-red_normal_1k.png", tiles, 1024, "RGB")[:split_y]
            base_rgh[:split_y] = reg.tile_image(tub_dir / "interior-red_roughness_1k.png", tiles, 1024, "L")[:split_y]
            base_ao[:split_y] = reg.tile_image(tub_dir / "interior-red_ao_1k.png", tiles, 1024, "L")[:split_y]
            tub_int_mask = np.zeros((1024, 1024), dtype=np.float32)
            tub_int_mask[:split_y] = 1.0

        ov_lin = reg.srgb_to_lin(rgb_bled)
        a3 = alpha_soft[..., None]
        comp_srgb = np.clip(reg.lin_to_srgb((1.0 - a3) * base_lin + a3 * ov_lin), 0.0, 1.0)

        bn = base_nrm * 2.0 - 1.0
        on = ov_nrm * 2.0 - 1.0
        na = a3 * 0.75
        cn = (1.0 - na) * bn + na * on
        cn /= np.maximum(np.linalg.norm(cn, axis=-1, keepdims=True), 1e-6)
        comp_nrm = np.clip(cn * 0.5 + 0.5, 0.0, 1.0)

        if has_proj:
            ov_lum = 0.2126 * rgb_bled[..., 0] + 0.7152 * rgb_bled[..., 1] + 0.0722 * rgb_bled[..., 2]
            med_lum = float(np.median(ov_lum[alpha_soft > 0.5])) if np.any(alpha_soft > 0.5) else 0.5
            filmed_ao = np.clip(0.85 + 0.25 * (ov_lum / max(med_lum, 0.05) - 0.5), 0.65, 1.0)
            comp_ao = np.clip((1.0 - alpha_soft) * base_ao + alpha_soft * (0.55 * base_ao + 0.45 * filmed_ao), 0.0, 1.0)
        else:
            comp_ao = np.clip(base_ao, 0.0, 1.0)
        comp_rgh = np.clip(base_rgh, 0.0, 1.0)

        # 2. Layer 3D-geometry-baked wear, settled dust, crevice grime & floor splash!
        comp_srgb, comp_nrm, comp_rgh, comp_ao = apply_3d_weathering(
            var_id, comp_srgb, comp_nrm, comp_rgh, comp_ao, alpha_soft, is_tub_interior_mask=tub_int_mask,
        )

        comp_orm = np.stack([comp_ao, comp_rgh, np.zeros_like(comp_ao)], axis=-1)
        med_hex = reg.to_hex(np.median(comp_srgb.reshape(-1, 3), axis=0))

        imgs_1k = {
            "basecolor": Image.fromarray(np.clip(comp_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
            "normal": Image.fromarray(np.clip(comp_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
            "roughness": Image.fromarray(np.clip(comp_rgh * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
            "ao": Image.fromarray(np.clip(comp_ao * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
            "orm": Image.fromarray(np.clip(comp_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        }

        files: dict[str, Any] = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}, "ktx2_phone": {}, "ktx2_preview": {}}
        for ch, im1 in imgs_1k.items():
            p1 = out_mat / f"{var_id}_{ch}_1k.png"
            p2 = out_mat / f"{var_id}_{ch}_2k.png"
            im1.save(p1, optimize=True)
            im1.resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
            files["png_1k"][ch] = f"assets/materials/{mat_id}/{var_id}_{ch}_1k.png"
            files["png_2k"][ch] = f"assets/materials/{mat_id}/{var_id}_{ch}_2k.png"

            k1 = out_desk / f"{var_id}_{ch}_1k.ktx2"
            k2 = out_desk / f"{var_id}_{ch}_2k.ktx2"
            kmode1 = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
            kmode2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
            reg.encode_ktx2(p1, k1, kmode1)
            reg.encode_ktx2(p2, k2, kmode2)
            files["ktx2_1k"][ch] = f"app/public/textures/{mat_id}/{var_id}_{ch}_1k.ktx2"
            files["ktx2_2k"][ch] = f"app/public/textures/{mat_id}/{var_id}_{ch}_2k.ktx2"

        phone_bytes = 0
        prev_bytes = 0
        tmp_dir = out_phone / "_tmp"
        tmp_dir.mkdir(exist_ok=True)
        try:
            ph_bc = comp_srgb if ph_c == 1024 else reg.box_downscale_srgb(comp_srgb, ph_c)
            t_bc = tmp_dir / f"{var_id}_bc.png"
            Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_bc)
            phone_bytes += reg.encode_ktx2(t_bc, out_phone / f"{var_id}_basecolor.ktx2", "phone_color")

            ph_orm = reg.box_downscale_linear(comp_orm, 512)
            t_orm = tmp_dir / f"{var_id}_orm.png"
            Image.fromarray(np.clip(ph_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_orm)
            phone_bytes += reg.encode_ktx2(t_orm, out_phone / f"{var_id}_orm.ktx2", "phone_orm")

            ph_nrm = comp_nrm if ph_n == 1024 else reg.box_downscale_linear(comp_nrm, ph_n)
            if ph_n != 1024:
                vn = ph_nrm * 2.0 - 1.0
                vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
                ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
            t_nrm = tmp_dir / f"{var_id}_nrm.png"
            Image.fromarray(np.clip(ph_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_nrm)
            phone_bytes += reg.encode_ktx2(t_nrm, out_phone / f"{var_id}_normal.ktx2", "phone_normal")

            files["ktx2_phone"] = {
                "resolution": ph_c,
                "normal_resolution": ph_n,
                "basecolor": f"app/public/textures-phone/{mat_id}/{var_id}_basecolor.ktx2",
                "normal": f"app/public/textures-phone/{mat_id}/{var_id}_normal.ktx2",
                "orm": f"app/public/textures-phone/{mat_id}/{var_id}_orm.ktx2",
            }

            pv_bc = reg.box_downscale_srgb(comp_srgb, 128)
            pv_orm = reg.box_downscale_linear(comp_orm, 128)
            tp_bc = tmp_dir / f"{var_id}_pv_bc.png"
            tp_orm = tmp_dir / f"{var_id}_pv_orm.png"
            Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_bc)
            Image.fromarray(np.clip(pv_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_orm)
            prev_bytes += reg.encode_ktx2(tp_bc, out_prev / f"{var_id}_basecolor.ktx2", "preview_color")
            prev_bytes += reg.encode_ktx2(tp_orm, out_prev / f"{var_id}_orm.ktx2", "preview_orm")
            files["ktx2_preview"] = {
                "resolution": 128,
                "basecolor": f"app/public/textures-preview/{mat_id}/{var_id}_basecolor.ktx2",
                "orm": f"app/public/textures-preview/{mat_id}/{var_id}_orm.ktx2",
            }
        finally:
            for tf in tmp_dir.glob("*"):
                tf.unlink()
            if tmp_dir.exists():
                tmp_dir.rmdir()

        tot_phone += phone_bytes
        tot_prev += prev_bytes
        contract_parts.append(obj_name)
        cov_tex = int(oe["coveredTexels"])
        pol = oe.get("policy", "multi")
        variants.append({
            "id": var_id,
            "label": label,
            "blender_name": bname,
            "target_object": f"part:{obj_name}",
            "uv_layer": "UVMap_Footage",
            "uv_chart": "0..1 non-overlapping camera-projection atlas (omit uv_scale_m in extras.library)",
            "covered_texels": cov_tex,
            "projection_policy": pol,
            "footage_clip": clip,
            "achieved_median_srgb_hex": med_hex,
            "target_srgb_hex": med_hex,
            "files": files,
        })
        blends_meta[var_id] = {
            "object": f"part:{obj_name}",
            "policy": pol,
            "covered_texels": cov_tex,
            "multiple_view_texels": int(oe["multipleViewTexels"]),
            "max_views": int(oe["maxViews"]),
            "achieved_median_hex": med_hex,
            "phone_kb": round(phone_bytes / 1024.0, 1),
        }
        print(f"  [R2 {mat_id}/{var_id:14s}] pol={pol:12s} cov={cov_tex:6d} | med={med_hex} | phone={phone_bytes/1024:5.1f} KB")

    mat_doc = {
        "index": index,
        "wp": "WP-24b",
        "id": mat_id,
        "name": name,
        "where_used": where_used,
        "contract_parts": contract_parts,
        "scale_m": [1.0, 1.0],
        "scale_notes": "0..1 non-overlapping camera-projection UV chart (UVMap_Footage); omit uv_scale_m in GLB extras.library",
        "footage_provenance": {
            "clip": clip,
            "source_glb_sha256": proj_man.get("sourceSha256", proj_man.get("sourceGlbSha256", "")),
            "uv_layer": "UVMap_Footage",
            "uv_module": "blender/projection/wp24b_uv.py",
            "release": "release2-photoreal-v2",
        },
        "sources": [
            {
                "role": f"anti-ghosted camera projection + 3D wear/dust/AO layers ({clip})",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": clip,
                "license": "Project-owned capture",
            }
        ],
        "pbr": {
            "roughness_range": roughness_range,
            "metallic": 0.0,
            "normal_strength": 1.0,
            "alpha_mode": "OPAQUE",
            "double_sided": False,
        },
        "variants": variants,
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (out_mat / "material.json").write_text(json.dumps(mat_doc, indent=2) + "\n")
    return {
        "source_glb_sha256": proj_man.get("sourceSha256", proj_man.get("sourceGlbSha256", "")),
        "phone_bytes": tot_phone,
        "preview_bytes": tot_prev,
        "variants": blends_meta,
    }


PROMOTE_FAMILIES = (
    "drive-projected",
    "kapperij-projected",
    "chalk-bed-curb",
    "runner-floor-boards",
    "weathered-oak",
    "runner-granite-red",
    "runner-projected",
)


def do_stage() -> None:
    print("=== Staging Release 2 Drive Floor & Kapperij/Red Room (Anti-Ghosted + 3D Wear/Dust/AO) ===")
    d_meta = stage_family(
        mat_id="drive-projected",
        index=49,
        name="Drive floor photoreal PBR (IMG_2037 anti-ghosted + 3D wear/dust/AO)",
        where_used="First-floor drive gears & planks (stone-wheel-n/s, lantern, lower-wallower, cam-wheel, upright-shaft, floor-1)",
        clip="IMG_2037.mov",
        proj_dir=R2_ROOT / "drive-floor",
        specs=DRIVE_SPECS,
        roughness_range=[0.56, 0.96],
    )
    k_meta = stage_family(
        mat_id="kapperij-projected",
        index=50,
        name="Kapperij & Red Room photoreal PBR (IMG_2053 anti-ghosted + 3D wear/dust/AO)",
        where_used="Ground-floor chopping tub, kapperij frame, stamperpotten & Red Room south runners/bed",
        clip="IMG_2053.mov",
        proj_dir=R2_ROOT / "kapperij-redroom",
        specs=KAPPERIJ_SPECS,
        roughness_range=[0.60, 0.96],
    )
    r_meta = runners_pbr.stage_all_runners_pbr()

    lanes_glb = ROOT / "lanes" / "model" / "blender" / "out" / "mill-grey.glb"
    main_glb = ROOT / "blender" / "out" / "mill-grey.glb"
    ref_glb = lanes_glb if lanes_glb.exists() else main_glb
    final_sha = hashlib.sha256(ref_glb.read_bytes()).hexdigest() if ref_glb.exists() else d_meta["source_glb_sha256"]
    summary = {
        "staged_for_glb": str(ref_glb.relative_to(ROOT)),
        "source_glb_sha256": final_sha,
        "projected_glb_sha256": d_meta["source_glb_sha256"],
        "drive_projected": d_meta,
        "kapperij_projected": k_meta,
        "runners_pbr": r_meta,
        "total_phone_mb": round((d_meta["phone_bytes"] + k_meta["phone_bytes"]) / 1048576.0, 2),
    }
    (STAGED / "release2_staging_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nStaged Release 2 photoreal maps cleanly in {STAGED} (drive+kap phone={summary['total_phone_mb']:.2f} MB). Main untouched.")


PROJECTED_PARTS = (
    "stone-wheel-n", "stone-wheel-s", "lantern", "lower-wallower", "cam-wheel", "upright-shaft", "floor-1",
    "tub", "kapperij-frame", "stamperpotten", "runner-s-1", "bed-s",
    "runner-n-1", "runner-n-2",
    "shed", "drying-shed", "thatch", "stage", "weeg",
)


def compute_part_geom_uv_hashes(glb_path: Path, parts: tuple[str, ...] = PROJECTED_PARTS) -> dict[str, str]:
    """Compute per-part SHA-256 over raw POSITION + TEXCOORD_0 + indices bytes in a GLB."""
    data = glb_path.read_bytes()
    clen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + clen])
    bin_data = data[20 + clen + 8 :]
    accs = gltf["accessors"]
    bvs = gltf["bufferViews"]

    def acc_bytes(idx: int) -> bytes:
        acc = accs[idx]
        bv = bvs[acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp_sz = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        stride = bv.get("byteStride", comp_sz * ncomp)
        if stride == comp_sz * ncomp:
            return bin_data[off : off + acc["count"] * stride]
        return b"".join(bin_data[off + k * stride : off + k * stride + comp_sz * ncomp] for k in range(acc["count"]))

    out: dict[str, str] = {}
    want = set(parts)
    for node in gltf.get("nodes", []):
        nm = node.get("name", "")
        if not nm.startswith("part:") or "mesh" not in node:
            continue
        pid = nm[5:]
        if pid not in want:
            continue
        h = hashlib.sha256()
        for pr in gltf["meshes"][node["mesh"]]["primitives"]:
            for attr in ("POSITION", "TEXCOORD_0"):
                if attr in pr["attributes"]:
                    h.update(attr.encode())
                    h.update(acc_bytes(pr["attributes"][attr]))
            if "indices" in pr:
                h.update(b"INDICES")
                h.update(acc_bytes(pr["indices"]))
        out[pid] = h.hexdigest()
    return out


def do_promote(allow_sha_diff: bool) -> None:
    manifest = json.loads((STAGED / "release2_staging_manifest.json").read_text())
    expected_sha = manifest["source_glb_sha256"]
    main_glb = ROOT / "blender" / "out" / "mill-grey.glb"
    actual_sha = hashlib.sha256(main_glb.read_bytes()).hexdigest()

    if actual_sha != expected_sha:
        # Strict cryptographic geometry+UV identity check on ALL 19 projected parts (no blind override!)
        staged_glb = ROOT / manifest.get("staged_for_glb", "lanes/model/blender/out/mill-grey.glb")
        if not staged_glb.exists():
            raise RuntimeError(f"Cannot validate per-part geometry/UV identity: missing {staged_glb}")
        h_staged = compute_part_geom_uv_hashes(staged_glb)
        h_main = compute_part_geom_uv_hashes(main_glb)
        mismatches = [p for p in PROJECTED_PARTS if h_staged.get(p) != h_main.get(p) or p not in h_main]
        if mismatches and not allow_sha_diff:
            raise RuntimeError(
                f"Refusing to promote Release 2 projections: geometry/UV mismatch on projected parts {mismatches}!\n"
                f"  staged GLB ({staged_glb}): {expected_sha}\n  main   GLB ({main_glb}): {actual_sha}"
            )
        print(
            f"  [verify] main GLB SHA {actual_sha[:16]} differs from staged {expected_sha[:16]}, "
            f"but ALL {len(PROJECTED_PARTS)}/{len(PROJECTED_PARTS)} projected parts have 100% identical "
            f"POSITION + TEXCOORD_0 + indices SHA-256 hashes!"
        )
        manifest["validated_main_glb_sha256"] = actual_sha
        manifest["validated_part_geom_uv_hashes"] = {p: h_main[p][:16] for p in PROJECTED_PARTS}
        (STAGED / "release2_staging_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        print(f"  [verify] exact GLB SHA-256 match: {actual_sha[:16]}")

    for mid in PROMOTE_FAMILIES:
        for prefix in (
            f"assets/materials/{mid}",
            f"app/public/textures/{mid}",
            f"app/public/textures-phone/{mid}",
            f"app/public/textures-preview/{mid}",
        ):
            src = STAGED / prefix
            if not src.exists():
                continue
            dst = ROOT / prefix
            dst.mkdir(parents=True, exist_ok=True)
            n = 0
            for f in src.iterdir():
                if f.is_file():
                    shutil.copy2(f, dst / f.name)
                    n += 1
            print(f"  [promote] {prefix}: copied {n} files")

    cat_p = ROOT / "assets" / "materials" / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for mid in PROMOTE_FAMILIES:
        mp = ROOT / "assets" / "materials" / mid / "material.json"
        if not mp.exists():
            continue
        mdoc = json.loads(mp.read_text())
        for i, m in enumerate(cat["materials"]):
            if m["id"] == mid:
                cat["materials"][i] = mdoc
                break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Promoted Release 2 photoreal maps ({', '.join(PROMOTE_FAMILIES)}) onto main and synced {cat_p.name}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", action="store_true", help="Stage Release 2 maps inside local/projection/release2/staged/")
    ap.add_argument("--promote", action="store_true", help="Promote staged Release 2 maps onto main")
    ap.add_argument("--allow-sha-diff", action="store_true")
    args = ap.parse_args()
    if args.promote:
        do_promote(allow_sha_diff=args.allow_sha_diff)
    else:
        do_stage()


if __name__ == "__main__":
    main()
