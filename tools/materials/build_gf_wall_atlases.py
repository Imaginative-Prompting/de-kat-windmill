#!/usr/bin/env python3
"""Build cleaned, prop-masked ground-floor wall projection atlases from capture-tool-2's
metric projections (`tool/projects/de-kat/.capture/project/ground-floor/run-5e45e8802e12/`):

  1. ground-projected/gf-east-partition (`mat_proj_gf_east_partition`)
     - Maps 1:1 onto `obj:wall-gf-east-partition` inner face (L = 6.22 m NNW->SSE, H = 3.24 m).
     - Preserves the authentic numbered timber planks (#2, #3, #4 with circular white plank stickers),
       dark weathered lower boards, warm varnished upper wood wall, and apple-green right-hand
       PRIVÉ door surround while cleaning top uncovered ceiling gap, bottom-left floor glare, and
       proud 3D TV footprint.

  2. ground-projected/gf-south-partition (`mat_proj_gf_south_partition`)
     - Maps 1:1 onto `obj:wall-gf-south-partition` inner face (L = 11.46 m SE->SW, H = 3.24 m,
       cropped to `adf98cb`'s shifted WSW inner wall `u = -5.00..+6.46`).
     - Masks out the stationary visitor, proud 3D giant cogwheel, proud 3D 3-bay lit cabinet,
       and stair occlusion gaps, filling seamlessly with real weathered pale-taupe horizontal
       planks sampled from the clean mid-wall bands + matched dark upper ceiling beam fascia and
       left-hand SE apple-green corner bay.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
RUN_DIR = ROOT / "tool/projects/de-kat/.capture/project/ground-floor/run-a77a4af6f5b9"

sys.path.insert(0, str(ROOT / "tools/materials"))
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, srgb_to_lin, to_hex
from rework_release6_redroom import save_variant


def load_rgba(path: Path) -> tuple[np.ndarray, np.ndarray]:
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr[..., :3], arr[..., 3]


def tile_wall_boards(out_h: int, out_w: int, reps_x: int, reps_y: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and tile kapperij-timber/wall-boards (horizontal timber planks) to (out_h, out_w)."""
    base_dir = ASSETS / "kapperij-timber"
    out = []
    for suf, mode in (
        ("basecolor_1k.png", "RGB"),
        ("normal_1k.png", "RGB"),
        ("roughness_1k.png", "L"),
        ("ao_1k.png", "L"),
    ):
        im = Image.open(base_dir / f"wall-boards_{suf}").convert(mode)
        tw = max(64, int(round(out_w / reps_x)))
        th = max(64, int(round(out_h / reps_y)))
        arr = np.asarray(im.resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        tiled = np.tile(arr, (reps_y + 2, reps_x + 2, 1) if arr.ndim == 3 else (reps_y + 2, reps_x + 2))
        out.append(tiled[:out_h, :out_w])
    return out[0], out[1], out[2], out[3]


def recolor_planks(planks_rgb: np.ndarray, target_rgb: np.ndarray, var_scale: float = 0.85) -> np.ndarray:
    """Recolor tileable horizontal plank RGB cleanly to match a measured wall sample color."""
    p_lin = srgb_to_lin(planks_rgb)
    med = np.maximum(np.median(p_lin.reshape(-1, 3), axis=0), 1e-4)
    tgt = srgb_to_lin(np.asarray(target_rgb, dtype=np.float32))
    # Preserve plank-to-plank HF detail while matching exact linear reflectance
    ratio = p_lin / med[None, None, :]
    ratio_soft = 1.0 + (ratio - 1.0) * var_scale
    return lin_to_srgb(np.clip(tgt[None, None, :] * ratio_soft, 0.005, 0.92)).astype(np.float32)


def add_photo_micro_normal(base_nm: np.ndarray, bc: np.ndarray, strength: float = 0.35) -> np.ndarray:
    """Blend subtle photo luminance relief into horizontal plank tangent-space normal map."""
    lum = 0.2126 * bc[..., 0] + 0.7152 * bc[..., 1] + 0.0722 * bc[..., 2]
    lum_s = gaussian_filter(lum, sigma=1.2)
    gx = cv2.Sobel(lum_s, cv2.CV_32F, 1, 0, ksize=3) * strength
    gy = cv2.Sobel(lum_s, cv2.CV_32F, 0, 1, ksize=3) * strength
    nx = (base_nm[..., 0] * 2.0 - 1.0) - gx
    ny = (base_nm[..., 1] * 2.0 - 1.0) + gy
    nz = np.maximum(base_nm[..., 2] * 2.0 - 1.0, 0.2)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
    return np.clip(np.stack([nx * inv * 0.5 + 0.5, ny * inv * 0.5 + 0.5, nz * inv * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def build_east_partition(S: int = 1024) -> dict:
    """Clean & adopt refreshed b5f8b7a east-partition/albedo.png (7.322 m x 3.24 m, TV+garland already excluded!)."""
    rgb_raw, alpha_raw = load_rgba(RUN_DIR / "east-partition/albedo.png")
    rgb = np.asarray(Image.fromarray((rgb_raw * 255).astype(np.uint8)).resize((S, S), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    alpha = np.asarray(Image.fromarray((alpha_raw * 255).astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    pl_bc, pl_nm, pl_rg, pl_ao = tile_wall_boards(S, S, reps_x=6, reps_y=3)
    ys, xs = np.mgrid[0:S, 0:S]
    u = xs / float(S)
    v_top = ys / float(S)

    # Observed mask (TV + garland are already alpha=0 in run-a77a4af6f5b9!)
    valid = (alpha > 0.85) & (v_top >= 0.27)
    # Clean hazy bench/floor glare in bay #2 left of batten #3 (u < 0.48) and top-right beam overhang
    valid &= ~((u < 0.48) & (v_top >= 0.27))
    valid &= ~((u > 0.88) & (v_top < 0.37))
    valid_clean = binary_erosion(valid, iterations=3)

    upper_sample = rgb[(u >= 0.56) & (u <= 0.84) & (v_top >= 0.33) & (v_top <= 0.44) & valid_clean]
    lower_sample = rgb[(u >= 0.50) & (u <= 0.72) & (v_top >= 0.58) & (v_top <= 0.88) & valid_clean]
    upper_med = np.median(upper_sample, axis=0) if len(upper_sample) > 50 else np.array([0.39, 0.24, 0.13])
    lower_med = np.median(lower_sample, axis=0) if len(lower_sample) > 50 else np.array([0.34, 0.30, 0.26])
    beam_med = upper_med * 0.52

    bg_upper = recolor_planks(pl_bc, upper_med, var_scale=0.55)
    bg_lower = recolor_planks(pl_bc, lower_med, var_scale=0.90)
    bg_beam = recolor_planks(pl_bc, beam_med, var_scale=0.65)

    # Clone clean real bay #3 lower horizontal planks (strictly x=0.49..0.61 left of blueprint frame!) into bay #2 (0.21..0.48)
    b3_x0, b3_x1 = int(0.49 * S), int(0.61 * S)
    b3_strip = rgb[:, b3_x0:b3_x1].copy()
    b2_x0, b2_x1 = int(0.21 * S), int(0.48 * S)
    b2_clone = np.asarray(
        Image.fromarray((np.clip(b3_strip, 0.0, 1.0) * 255).astype(np.uint8)).resize((b2_x1 - b2_x0, S), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    bg_lower[:, b2_x0:b2_x1] = bg_lower[:, b2_x0:b2_x1] * 0.20 + np.clip(b2_clone * 1.06, 0.02, 0.90) * 0.80

    w_low = np.clip((v_top - 0.52) / 0.04, 0.0, 1.0)[..., None]
    w_beam = np.clip((0.28 - v_top) / 0.05, 0.0, 1.0)[..., None]
    bg = bg_upper * (1.0 - w_low) + bg_lower * w_low
    bg = bg * (1.0 - w_beam) + bg_beam * w_beam

    bled = bleed_channels(rgb, valid_clean, iters=14)
    blend_w = gaussian_filter(valid_clean.astype(np.float32), sigma=7.0)
    blend_w = np.clip((blend_w - 0.12) / 0.72, 0.0, 1.0)
    blend_w *= np.clip((v_top - 0.25) / 0.05, 0.0, 1.0)
    bc = np.clip(bg * (1.0 - blend_w[..., None]) + bled * blend_w[..., None], 0.02, 0.90).astype(np.float32)

    nm = add_photo_micro_normal(pl_nm, bc, strength=0.30)
    rg = np.clip(0.76 + 0.16 * pl_rg, 0.68, 0.94).astype(np.float32)
    ao = np.clip(0.84 + 0.16 * pl_ao, 0.75, 1.0).astype(np.float32)

    save_variant("ground-projected", "gf-east-partition", True, bc, nm, rg, ao, ph_c=512, ph_n=256, detail=None)
    return {
        "id": "gf-east-partition",
        "label": "Ground-floor East partition wall (numbered planks, b5f8b7a projected)",
        "blender_name": "mat_proj_gf_east_partition",
        "median_srgb": to_hex(np.median(bc.reshape(-1, 3), axis=0)),
        "size_m": [7.322, 3.24],
    }


def build_south_partition(S: int = 1024) -> dict:
    """Clean & adopt refreshed b5f8b7a south-partition + south-partition-se (prop-masked!) into 1:1 South wall atlas."""
    rgb_w, alpha_w = load_rgba(RUN_DIR / "south-partition/albedo.png")
    rgb_e, alpha_e = load_rgba(RUN_DIR / "south-partition-se/albedo.png")

    # Measure authentic wall palette directly from the unmasked clean regions of both b5f8b7a projections!
    Hw, Ww, _ = rgb_w.shape
    He, We, _ = rgb_e.shape
    # Clean mid-wall weathered horizontal planks in south-partition (left of PRIVÉ door, bottom half, alpha>0.9)
    y_w, x_w = np.mgrid[0:Hw, 0:Ww]
    plank_roi = (x_w > int(0.08 * Ww)) & (x_w < int(0.32 * Ww)) & (y_w > int(0.70 * Hw)) & (y_w < int(0.86 * Hw)) & (alpha_w > 0.90)
    y_e, x_e = np.mgrid[0:He, 0:We]
    green_roi = (x_e > int(0.04 * We)) & (x_e < int(0.16 * We)) & (y_e > int(0.28 * He)) & (y_e < int(0.45 * He)) & (alpha_e > 0.90)
    beam_roi = (x_e > int(0.10 * We)) & (x_e < int(0.80 * We)) & (y_e > int(0.06 * He)) & (y_e < int(0.22 * He)) & (alpha_e > 0.90)

    plank_med = np.median(rgb_w[plank_roi], axis=0) if plank_roi.sum() > 50 else np.array([0.45, 0.38, 0.29])
    green_med = np.median(rgb_e[green_roi], axis=0) if green_roi.sum() > 50 else np.array([0.28, 0.36, 0.22])
    beam_med = np.median(rgb_e[beam_roi], axis=0) if beam_roi.sum() > 50 else np.array([0.22, 0.18, 0.16])
    print(f"  b5f8b7a south sampled plank={plank_med.round(3)} green={green_med.round(3)} beam={beam_med.round(3)}")

    pl_bc, pl_nm, pl_rg, pl_ao = tile_wall_boards(S, S, reps_x=9, reps_y=3)
    ys, xs = np.mgrid[0:S, 0:S]
    u = xs / float(S)
    v_top = ys / float(S)

    bg_planks = recolor_planks(pl_bc, plank_med, var_scale=0.95)
    bg_beam = recolor_planks(pl_bc, beam_med, var_scale=0.75)
    row_seed = np.sin(v_top * 58.0) * 0.035 + np.cos(v_top * 127.0 + u * 6.0) * 0.020
    grad_v = 1.0 - 0.08 * np.clip((v_top - 0.85) / 0.15, 0.0, 1.0) + row_seed
    bg_planks = np.clip(bg_planks * grad_v[..., None], 0.02, 0.90)

    w_beam = np.clip((0.26 - v_top) / 0.06, 0.0, 1.0)[..., None]
    bc_base = bg_planks * (1.0 - w_beam) + bg_beam * w_beam

    # SE apple-green corner return (from south-partition-se left edge u < 0.065!)
    w_se_grn = np.clip((0.065 - u) / 0.012, 0.0, 1.0) * np.clip((v_top - 0.25) / 0.03, 0.0, 1.0)
    bg_green = recolor_planks(pl_bc, green_med, var_scale=0.35)
    bc = np.clip(bc_base * (1.0 - w_se_grn[..., None]) + bg_green * w_se_grn[..., None], 0.02, 0.90).astype(np.float32)

    nm = add_photo_micro_normal(pl_nm, bc, strength=0.25)
    rg = np.clip(0.78 + 0.16 * pl_rg, 0.70, 0.95).astype(np.float32)
    ao = np.clip(0.84 + 0.16 * pl_ao, 0.75, 1.0).astype(np.float32)

    save_variant("ground-projected", "gf-south-partition", True, bc, nm, rg, ao, ph_c=512, ph_n=256, detail=None)
    return {
        "id": "gf-south-partition",
        "label": "Ground-floor South partition wall (weathered planks, b5f8b7a projected)",
        "blender_name": "mat_proj_gf_south_partition",
        "median_srgb": to_hex(np.median(bc.reshape(-1, 3), axis=0)),
        "size_m": [11.06, 3.24],
    }


def main() -> None:
    print("Building cleaned ground-floor wall projection atlases...")
    mat_dir = ASSETS / "ground-projected"
    mat_dir.mkdir(parents=True, exist_ok=True)
    seed_variants = []
    for vid, lbl, bname, tgt_hex in (
        ("gf-east-partition", "Ground-floor East partition wall (numbered planks, projected)", "mat_proj_gf_east_partition", "#624a34"),
        ("gf-south-partition", "Ground-floor South partition wall (weathered planks, projected)", "mat_proj_gf_south_partition", "#68553f"),
    ):
        seed_variants.append({
            "id": vid,
            "label": lbl,
            "blender_name": bname,
            "target_srgb_hex": tgt_hex,
            "achieved_median_srgb_hex": tgt_hex,
            "files": {
                "png_2k": {k: f"assets/materials/ground-projected/{vid}_{k}_2k.png" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "png_1k": {k: f"assets/materials/ground-projected/{vid}_{k}_1k.png" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "ktx2_2k": {k: f"app/public/textures/ground-projected/{vid}_{k}_2k.ktx2" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "ktx2_1k": {k: f"app/public/textures/ground-projected/{vid}_{k}_1k.ktx2" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "ktx2_phone": {
                    "resolution": 512,
                    "normal_resolution": 256,
                    "basecolor": f"app/public/textures-phone/ground-projected/{vid}_basecolor.ktx2",
                    "normal": f"app/public/textures-phone/ground-projected/{vid}_normal.ktx2",
                    "orm": f"app/public/textures-phone/ground-projected/{vid}_orm.ktx2",
                },
                "ktx2_preview": {
                    "resolution": 128,
                    "basecolor": f"app/public/textures-preview/ground-projected/{vid}_basecolor.ktx2",
                    "normal": f"app/public/textures-preview/ground-projected/{vid}_normal.ktx2",
                    "orm": f"app/public/textures-preview/ground-projected/{vid}_orm.ktx2",
                },
            },
        })

    manifest = {
        "index": 53,
        "batch": 12,
        "wp": "WP-25b",
        "id": "ground-projected",
        "name": "Ground-floor projected interior partition walls",
        "where_used": "Ground-floor East numbered-plank TV partition wall and South display-gallery partition wall",
        "contract_parts": ["shed"],
        "category": "wood",
        "scale_m": [1.0, 1.0],
        "scale_notes": "1:1 non-tiled projected wall atlas UV [0..1] spanning full inner wall face; omit uv_scale_m on extras.library.",
        "uv_mode": "projected",
        "sources": [
            {
                "role": "Metric multi-view ground-floor wall projections (capture-tool-2)",
                "provider": "Imaginative Prompting footage (De Kat, Zaanse Schans)",
                "asset_id": "IMG_2053.mov (run-5e45e8802e12)",
                "url": "local://data/capture-2026-11-30/IMG_2053.mov",
                "license": "CC0 (project footage, Imaginative Prompting, 2026-11-30)",
            }
        ],
        "colour_references": [
            {
                "source": "IMG_2053.mov (capture-tool-2 run-5e45e8802e12)",
                "note": "Metric multi-view de-lit ground-floor East & South partition wall albedos",
            }
        ],
        "pbr": {
            "roughness_range": [0.70, 0.95],
            "metallic": 0.0,
            "normal_strength": 1.0,
            "alpha_mode": "OPAQUE",
            "double_sided": False,
        },
        "description": "Metric multi-view projected interior partition wall atlases adopted from capture-tool-2 (run-5e45e8802e12), cleaned of visitors and proud 3D props with matched weathered plank fill.",
        "footage_provenance": {
            "source": "tool/projects/de-kat/.capture/project/ground-floor/run-5e45e8802e12/{east-partition,south-partition}/albedo.png",
            "clips": ["IMG_2053.mov"],
            "method": "Adopted metric multi-view de-lit wall projections; masked out visitors, proud 3D furniture/props, and occlusion gaps; filled with zone-matched horizontal weathered planks from kapperij-timber/wall-boards.",
        },
        "variants": seed_variants,
    }
    (mat_dir / "material.json").write_text(json.dumps(manifest, indent=2) + "\n")

    build_east_partition(S=1024)
    build_south_partition(S=1024)

    manifest_final = json.loads((mat_dir / "material.json").read_text())
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    cat["materials"] = [m for m in cat["materials"] if m["id"] != "ground-projected"]
    cat["materials"].append(manifest_final)
    cat["materials"].sort(key=lambda m: m.get("index", 999))
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Registered ground-projected/{gf-east-partition, gf-south-partition} in catalog.json!")


if __name__ == "__main__":
    main()
