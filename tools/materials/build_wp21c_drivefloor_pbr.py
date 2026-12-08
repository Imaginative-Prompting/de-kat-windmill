#!/usr/bin/env python3
"""Build WP-21c (Re-tuned Grimy/Worn Pass): Drive-Floor PBR Material Set FROM the 4K IMG_2037 Footage
(local/projection/2037/frame-00018.png, frame-00246.png, frame-00411.png, frame-00492.png).

Tuned specifically under the bake's calibrated drive-floor lighting & exposure:
  - Lower grain contrast (worn, barely visible grain at gear distance, no fresh blond-pine stripes)
  - Authentic grime & age wear mottling (darker worn mid-brown oak gears & dusty mid-grey cam-wheel/floor)
  - Deeper normal/AO crevice contrast so cog roots & recesses read aged and grimy
  - Chalk dust reserved for up-facing surfaces in shader/overlay (not baked bright white into albedo)

Materials (5 materials / 6 variants — catalog IDs strictly preserved per docs/contract.md):
  32. drive-oak-gears     (pale-dusted, warm-rim)
  33. drive-gear-cogs     (default — worn dusty warm-grey/brown hardwood cogs)
  34. drive-iron-bands    (default — dark hammered oxidized iron clamping bands/hoops/staves)
  35. drive-upright-shaft (default — weathered dark-warm aged oak koningsspil)
  36. drive-floor-boards  (default — dusty mid-grey-taupe worn drive-floor boards along U)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "texture"))
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import SingleFrameCache, enable_budget, lin_to_srgb_f32, load_rgb_u8, run_basisu, srgb_to_lin_f32  # noqa: E402
from rectify import rectify_pixels

ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"
P2037 = ROOT / "local" / "projection" / "2037"

F18 = P2037 / "frame-00018.png"    # 0.60 s, sharpness 699 — cam-wheel, upright shaft, iron bands, cogs
F246 = P2037 / "frame-00246.png"   # 8.21 s, sharpness 567 — stone-wheel-n warm rim, lantern iron, cam-wheel
F411 = P2037 / "frame-00411.png"   # 13.71 s, sharpness 247 — cam-wheel burnished cogs, floor boards
F492 = P2037 / "frame-00492.png"   # 16.41 s, sharpness 341 — drive floor boards top-down, spindle iron bands


def read_rgb(p: Path) -> np.ndarray:
    return load_rgb_u8(p)


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def wrap_gaussian_blur(arr: np.ndarray, sigma: float, wrap: bool = True) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if not wrap:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(arr, pad_spec, mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[pad:-pad, pad:-pad]


def seamless_grime(seed: int, grid_lo: int = 8, grid_hi: int = 24, strength: float = 0.22) -> np.ndarray:
    """Multi-scale tileable organic oil/age grime multiplier (centered ~1.0, darkens worn patches)."""
    rng = np.random.default_rng(seed)
    n1 = cv2.resize(np.tile(rng.random((grid_lo, grid_lo), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
    n2 = cv2.resize(np.tile(rng.random((grid_hi, grid_hi), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
    f = 0.62 * n1 + 0.38 * n2
    return np.clip(1.0 - strength * (0.5 - f) * 2.0, 1.0 - strength * 1.15, 1.0 + strength * 0.65).astype(np.float32)


def scharr_xy(h: np.ndarray, wrap: bool = True) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(h, dtype=np.float32)
    if wrap:
        gx = (
            3.0 * np.roll(np.roll(h, -1, 0), -1, 1) - 3.0 * np.roll(np.roll(h, -1, 0), 1, 1)
            + 10.0 * np.roll(h, -1, 1) - 10.0 * np.roll(h, 1, 1)
            + 3.0 * np.roll(np.roll(h, 1, 0), -1, 1) - 3.0 * np.roll(np.roll(h, 1, 0), 1, 1)
        ) / 32.0
        gy = (
            3.0 * np.roll(np.roll(h, -1, 0), -1, 1) - 3.0 * np.roll(np.roll(h, 1, 0), -1, 1)
            + 10.0 * np.roll(h, -1, 0) - 10.0 * np.roll(h, 1, 0)
            + 3.0 * np.roll(np.roll(h, -1, 0), 1, 1) - 3.0 * np.roll(np.roll(h, 1, 0), 1, 1)
        ) / 32.0
        return gx, gy
    return (
        cv2.Scharr(h, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REFLECT),
        cv2.Scharr(h, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REFLECT),
    )


def normalize_n(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > 0.72, np.sqrt(0.72 / np.maximum(m2, 1e-6)), 1.0)
    nx, ny = nx * sc, ny * sc
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1).astype(np.float32)


def derive_pbr(
    albedo_2k: np.ndarray,
    cc0_norm_path: Path | None,
    r_min: float,
    r_max: float,
    normal_rms: float,
    cc0_w: float = 0.25,
    rot90_norm: bool = False,
    invert_rough: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lum = (0.2126 * albedo_2k[..., 0] + 0.7152 * albedo_2k[..., 1] + 0.0722 * albedo_2k[..., 2]).astype(np.float32)
    p2, p98 = np.percentile(lum, [2, 98])
    h = np.clip((lum - p2) / max(p98 - p2, 1e-3), 0.0, 1.0).astype(np.float32)
    h_med = wrap_gaussian_blur(h, 2.4, wrap=True)
    h_mac = wrap_gaussian_blur(h, 8.0, wrap=True)
    gx0, gy0 = scharr_xy(h, wrap=True)
    gx1, gy1 = scharr_xy(h_med, wrap=True)
    gx2, gy2 = scharr_xy(h_mac, wrap=True)
    nx = -(0.45 * gx0 + 1.15 * gx1 + 1.55 * gx2)
    ny = +(0.45 * gy0 + 1.15 * gy1 + 1.55 * gy2)
    rms_cur = float(np.sqrt(np.mean(nx * nx + ny * ny) * 0.5))
    tgt = normal_rms / 127.5
    nx = nx / max(rms_cur, 1e-5) * tgt
    ny = ny / max(rms_cur, 1e-5) * tgt
    if cc0_norm_path is not None and cc0_norm_path.exists() and cc0_w > 0.0:
        cn = np.asarray(Image.open(cc0_norm_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        if rot90_norm:
            cn = np.rot90(cn)
            cnx, cny = -cn[..., 1].copy(), cn[..., 0].copy()
        else:
            cnx, cny = cn[..., 0], cn[..., 1]
        nx = (1.0 - cc0_w) * nx + cc0_w * cnx
        ny = (1.0 - cc0_w) * ny + cc0_w * cny
    normal_2k = normalize_n(nx, ny)
    detail_abs = np.abs(h - h_mac)
    r_proxy = np.clip(0.55 * (1.0 - h if invert_rough else h) + 0.45 * np.clip(detail_abs * 4.0, 0.0, 1.0), 0.0, 1.0)
    rough_2k = np.clip(r_min + (r_max - r_min) * r_proxy, 0.14, 0.99).astype(np.float32)
    ao_2k = np.clip(1.0 - 0.50 * np.clip((h_mac - h) * 3.4, 0.0, 1.0), 0.42, 1.0).astype(np.float32)
    return normal_2k, rough_2k, ao_2k


def encode_ktx2(png_p: Path, ktx_p: Path, kind: str, size_tag: str) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if kind == "normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "orm", "metallic"):
        cmd += ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear"]
    elif kind == "basecolor":
        if size_tag == "1k":
            cmd += ["-q", "175"]
        else:
            cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.0"]
    run_basisu(cmd)
    run_basisu(["basisu", "-validate", str(ktx_p)])


def save_variant_maps(
    mid: str,
    vid: str,
    multi_variant: bool,
    albedo_2k: np.ndarray,
    normal_2k: np.ndarray,
    rough_2k: np.ndarray,
    ao_2k: np.ndarray,
    metallic_2k: np.ndarray | None = None,
) -> tuple[dict[str, Any], str]:
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    mat_dir.mkdir(parents=True, exist_ok=True)
    ktx_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{vid}_" if multi_variant else ""
    met_ch = metallic_2k if metallic_2k is not None else np.zeros_like(rough_2k)
    orm_2k = np.stack([ao_2k, rough_2k, met_ch], axis=-1)

    def save_pair(arr: np.ndarray, key: str, mode: str, is_n: bool = False):
        p2 = mat_dir / f"{prefix}{key}_2k.png"
        p1 = mat_dir / f"{prefix}{key}_1k.png"
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        im2 = Image.fromarray(u8, mode)
        im2.save(p2, optimize=True)
        im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        if is_n:
            a1 = np.asarray(im1, dtype=np.float32) / 255.0 * 2.0 - 1.0
            im1 = Image.fromarray(np.clip(np.round(normalize_n(a1[..., 0], a1[..., 1]) * 255.0), 0, 255).astype(np.uint8), "RGB")
        im1.save(p1, optimize=True)
        k2 = ktx_dir / f"{prefix}{key}_2k.ktx2"
        k1 = ktx_dir / f"{prefix}{key}_1k.ktx2"
        encode_ktx2(p2, k2, key, "2k")
        encode_ktx2(p1, k1, key, "1k")
        return str(p2.relative_to(ROOT)), str(p1.relative_to(ROOT)), str(k2.relative_to(ROOT)), str(k1.relative_to(ROOT))

    fmap = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}}
    channels = [
        ("basecolor", albedo_2k, "RGB", False),
        ("normal", normal_2k, "RGB", True),
        ("roughness", rough_2k, "L", False),
        ("ao", ao_2k, "L", False),
        ("orm", orm_2k, "RGB", False),
    ]
    if metallic_2k is not None:
        channels.append(("metallic", metallic_2k, "L", False))
    for key, arr, mode, is_n in channels:
        p2, p1, k2, k1 = save_pair(arr, key, mode, is_n)
        fmap["png_2k"][key], fmap["png_1k"][key], fmap["ktx2_2k"][key], fmap["ktx2_1k"][key] = p2, p1, k2, k1

    med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    hx = to_hex(med)
    print(f"  saved {mid}:{vid:14s} median={hx} normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) KTX2 validated")
    return fmap, hx


def rect_norm(img: np.ndarray, quad_norm: list[list[float]], size: tuple[int, int]) -> tuple[np.ndarray, list[list[int]]]:
    h, w = img.shape[:2]
    q_px = np.array([[x * w, y * h] for x, y in quad_norm], dtype=np.float64)
    out = rectify_pixels(np.asarray(img), q_px, size).astype(np.float32) / np.float32(255.0)
    return out, [[int(round(x)), int(round(y))] for x, y in q_px]


def grade_muted_grain(base_2k: np.ndarray, target_srgb01: np.ndarray, contrast: float = 0.32, blur_sigma: float = 2.2) -> np.ndarray:
    """Apply subtle, low-contrast aged wood grain (barely visible at gear distance, zero blond-pine striping)."""
    soft = wrap_gaussian_blur(base_2k, blur_sigma, wrap=True) if blur_sigma > 0 else base_2k
    lin = srgb_to_lin(soft)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    med = max(float(np.median(y)), 1e-3)
    rel = np.clip((y / med) ** contrast, 0.62, 1.32)
    tgt_lin = srgb_to_lin(target_srgb01)
    return lin_to_srgb(np.clip(tgt_lin[None, None, :] * rel[..., None], 0.004, 0.86)).astype(np.float32)


def main() -> None:
    enable_budget("build_wp21c_drivefloor_pbr", budget_mb=1536)
    fcache = SingleFrameCache(as_float32=False)
    im18 = fcache.lazy(F18)
    im246 = fcache.lazy(F246)
    im411 = fcache.lazy(F411)
    im492 = fcache.lazy(F492)

    wb18 = np.array([1.0525, 0.9780, 0.9734], dtype=np.float32)
    wb246 = np.array([0.9643, 1.0000, 1.0385], dtype=np.float32)

    cc0_oak = np.asarray(Image.open(ASSETS / "weathered-oak" / "default_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    cc0_pine = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    cc0_iron = np.asarray(Image.open(ASSETS / "wrought-iron" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0

    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)

    # =========================================================================
    # 32. drive-oak-gears (pale-dusted mid-grey cam-wheel + grimy mid-brown stone-wheel)
    # =========================================================================
    print("\n=== [WP-21c Pass 2, 1/5] #32 drive-oak-gears (IMG_2037 f18 & f246) ===")
    # 32a. Dusty worn mid-grey oak gear timber (cam-wheel & lower-wallower — NEVER blows out to white!)
    gp_q1 = [[0.410, 0.450], [0.455, 0.450], [0.455, 0.650], [0.410, 0.650]]
    gp_raw1, gp_px1 = rect_norm(im18, gp_q1, (512, 1024))
    gp_q2 = [[0.185, 0.675], [0.345, 0.690], [0.335, 0.820], [0.175, 0.805]]
    gp_raw2, gp_px2 = rect_norm(im246, gp_q2, (512, 512))

    gp_m1 = np.clip(np.median(gp_raw1.reshape(-1, 3), axis=0) * wb18, 0.05, 0.78)
    gp_m2 = np.clip(np.median(gp_raw2.reshape(-1, 3), axis=0) * wb246, 0.05, 0.78)
    # Authentic dusty mid-grey-taupe (~#7d7871) matching IMG_2037 f246 cam-wheel face under calibrated light
    gp_tgt = np.clip((0.45 * gp_m1 + 0.55 * gp_m2) * 0.84, 0.05, 0.65).astype(np.float32)

    gp_base = grade_muted_grain(cc0_oak, gp_tgt, contrast=0.30, blur_sigma=2.4)
    grime_gp = seamless_grime(321, grid_lo=6, grid_hi=22, strength=0.22)
    gp_lin = np.clip(srgb_to_lin(gp_base) * grime_gp[..., None], 0.004, 0.82)
    gp_2k = lin_to_srgb(gp_lin).astype(np.float32)
    gp_n, gp_r, gp_ao = derive_pbr(gp_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.78, 0.95, 13.5, cc0_w=0.24)
    gp_files, gp_hex = save_variant_maps("drive-oak-gears", "pale-dusted", True, gp_2k, gp_n, gp_r, gp_ao)

    # 32b. Grimy worn warm mid-brown aged oak gear rim (overhead stone-wheel-n/s in f246 — NO blond-pine look!)
    gw_q = [[0.460, 0.165], [0.680, 0.130], [0.690, 0.215], [0.465, 0.245]]
    gw_raw, gw_px = rect_norm(im246, gw_q, (1024, 512))
    gw_med = np.median(gw_raw.reshape(-1, 3), axis=0)
    # Exact IMG_2037 stone-wheel warm mid-brown oak (~#6b523d, worn & grimy!)
    gw_tgt = np.clip(gw_med * wb246 * np.array([1.00, 0.92, 0.82], dtype=np.float32), 0.04, 0.55).astype(np.float32)

    gw_base = grade_muted_grain(cc0_oak, gw_tgt, contrast=0.28, blur_sigma=2.8)
    grime_gw = seamless_grime(322, grid_lo=7, grid_hi=26, strength=0.26)
    felloe_seam = np.exp(-((yy % 512.0 - 256.0) / 5.0) ** 2) * 0.22
    gw_lin = np.clip(srgb_to_lin(gw_base) * grime_gw[..., None] * (1.0 - felloe_seam[..., None]), 0.003, 0.72)
    gw_2k = lin_to_srgb(gw_lin).astype(np.float32)
    gw_n, gw_r, gw_ao = derive_pbr(gw_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.66, 0.88, 13.0, cc0_w=0.24)
    gw_files, gw_hex = save_variant_maps("drive-oak-gears", "warm-rim", True, gw_2k, gw_n, gw_r, gw_ao)

    m_gears = {
        "index": 32,
        "wp": "WP-21c",
        "id": "drive-oak-gears",
        "name": "Drive-floor worn grimy oak gear timber (IMG_2037)",
        "where_used": "Drive-floor wooden gears: dusty mid-grey cam-wheel/lower-wallower and worn grimy warm mid-brown stone-wheel rims",
        "scale_m": [1.5, 1.5],
        "sources": [
            {"provider": "Imaginative Prompting 4K footage", "asset_id": "IMG_2037.mov (f18 0.60s & f246 8.21s)", "license": "Project Footage", "url": "local/projection/2037/frame-00018.png"},
            {"provider": "Poly Haven (soft grain blend)", "asset_id": "weathered-oak", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/textures"},
        ],
        "footage_provenance": {
            "pale_dusted": {
                "clips": [
                    {"clip": "IMG_2037.mov", "frame": 18, "time_s": 0.60, "sharpness": 699.2, "quad_px": gp_px1, "white_ref": "EXIT sign wb=[1.0525,0.9780,0.9734]"},
                    {"clip": "IMG_2037.mov", "frame": 246, "time_s": 8.21, "sharpness": 566.8, "quad_px": gp_px2, "white_ref": "Wall notice wb=[0.9643,1.0,1.0385]"},
                ],
                "sampled_wb_hex": to_hex(gp_tgt),
                "calibration_note": "Tuned under the bake calibrated drive-floor lighting (exposure_scale=0.72) with muted grain and organic grime.",
            },
            "warm_rim": {
                "clip": "IMG_2037.mov", "frame": 246, "time_s": 8.21, "sharpness": 566.8, "quad_px": gw_px,
                "white_ref": "Wall notice wb=[0.9643,1.0,1.0385]",
                "sampled_wb_hex": to_hex(gw_tgt),
                "calibration_note": "Deepened from blond oak to authentic worn grimy warm mid-brown oak with low grain contrast.",
            },
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.66, 0.95], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "pale-dusted",
                "label": "Dusty worn mid-grey oak gear (cam-wheel / wallower)",
                "blender_name": "mat_drive_oak_gear_pale",
                "achieved_median_srgb_hex": gp_hex,
                "frame_swatch_hex": to_hex(gp_tgt),
                "frame_swatch_note": "IMG_2037 f18/f246 dusty mid-grey cam-wheel oak",
                "files": gp_files,
            },
            {
                "id": "warm-rim",
                "label": "Worn grimy warm mid-brown oak gear rim (stone-wheel-n/s)",
                "blender_name": "mat_drive_oak_gear_warm",
                "achieved_median_srgb_hex": gw_hex,
                "frame_swatch_hex": to_hex(gw_tgt),
                "frame_swatch_note": "IMG_2037 f246 worn mid-brown stone-wheel oak",
                "files": gw_files,
            },
        ],
    }
    (ASSETS / "drive-oak-gears" / "material.json").write_text(json.dumps(m_gears, indent=2) + "\n")

    # =========================================================================
    # 33. drive-gear-cogs (worn grimy warm-grey/mid-brown hardwood teeth, low grain contrast!)
    # =========================================================================
    print("\n=== [WP-21c Pass 2, 2/5] #33 drive-gear-cogs (IMG_2037 f18, f246 & f411) ===")
    cg_flank_q = [[0.512, 0.575], [0.555, 0.575], [0.555, 0.665], [0.512, 0.665]]
    cg_flank_raw, cg_flank_px = rect_norm(im18, cg_flank_q, (256, 256))
    cg_warm_q = [[0.400, 0.075], [0.575, 0.075], [0.575, 0.145], [0.400, 0.145]]
    cg_warm_raw, cg_warm_px = rect_norm(im246, cg_warm_q, (512, 256))
    f411_cog = im411[int(0.35 * im411.shape[0]):int(0.46 * im411.shape[0]), int(0.09 * im411.shape[1]):int(0.18 * im411.shape[1])].astype(np.float32) / 255.0
    warm_sc = f411_cog[..., 0] - f411_cog[..., 2]
    burn_med = np.median(f411_cog[warm_sc >= np.percentile(warm_sc, 75)], axis=0)

    # Authentic worn aged hardwood cog tone (~#736355 — never bright white!)
    cg_base_tgt = np.clip(0.50 * np.median(cg_warm_raw.reshape(-1, 3), axis=0) * wb246 + 0.50 * burn_med * 0.92, 0.06, 0.62).astype(np.float32)
    cg_grime_tgt = np.clip(cg_base_tgt * np.array([0.82, 0.78, 0.74], dtype=np.float32), 0.04, 0.52).astype(np.float32)
    cg_frame_hex = to_hex(cg_base_tgt)

    cg_w = grade_muted_grain(cc0_oak, cg_base_tgt, contrast=0.26, blur_sigma=2.6)
    cg_g = grade_muted_grain(cc0_oak, cg_grime_tgt, contrast=0.22, blur_sigma=3.0)
    grime_cg = seamless_grime(331, grid_lo=8, grid_hi=24, strength=0.35)
    mix_g = np.clip((1.05 - grime_cg) * 1.4, 0.0, 0.75)[..., None]
    cg_2k = np.clip(cg_w * (1.0 - mix_g) + cg_g * mix_g, 0.02, 0.78).astype(np.float32)

    cg_n, cg_r, cg_ao = derive_pbr(cg_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.54, 0.86, 12.0, cc0_w=0.22)
    cg_files, cg_hex = save_variant_maps("drive-gear-cogs", "default", False, cg_2k, cg_n, cg_r, cg_ao)

    m_cogs = {
        "index": 33,
        "wp": "WP-21c",
        "id": "drive-gear-cogs",
        "name": "Drive-floor worn grimy hardwood gear cogs (IMG_2037)",
        "where_used": "Wooden cogs (kammen) on cam-wheel, lower-wallower, stone-wheel-n, stone-wheel-s: worn warm-brown/grey hardwood with dark grimy roots via AO",
        "scale_m": [0.6, 0.6],
        "sources": [
            {"provider": "Imaginative Prompting 4K footage", "asset_id": "IMG_2037.mov (f18 0.60s, f246 8.21s, f411 13.71s)", "license": "Project Footage", "url": "local/projection/2037/frame-00018.png"},
            {"provider": "Poly Haven (soft grain blend)", "asset_id": "weathered-oak", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/textures"},
        ],
        "footage_provenance": {
            "chalked_flank": {"clip": "IMG_2037.mov", "frame": 18, "time_s": 0.60, "quad_px": cg_flank_px},
            "worn_hardwood": {"clips": ["IMG_2037.mov f246 8.21s", "IMG_2037.mov f411 13.71s"], "quad_px": cg_warm_px, "sampled_wb_hex": cg_frame_hex},
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.54, 0.86], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Worn grimy hardwood gear cogs",
                "blender_name": "mat_drive_gear_cogs",
                "achieved_median_srgb_hex": cg_hex,
                "frame_swatch_hex": cg_frame_hex,
                "frame_swatch_note": "IMG_2037 f246/f411 worn hardwood cogs",
                "files": cg_files,
            }
        ],
    }
    (ASSETS / "drive-gear-cogs" / "material.json").write_text(json.dumps(m_cogs, indent=2) + "\n")

    # =========================================================================
    # 34. drive-iron-bands (dark grimy hammered iron clamping bands & staves)
    # =========================================================================
    print("\n=== [WP-21c Pass 2, 3/5] #34 drive-iron-bands (IMG_2037 f18, f246 & f492) ===")
    ib_q1 = [[0.500, 0.120], [0.650, 0.120], [0.650, 0.175], [0.500, 0.175]]
    ib_raw1, ib_px1 = rect_norm(im18, ib_q1, (512, 256))
    ib_q2 = [[0.240, 0.285], [0.340, 0.285], [0.340, 0.380], [0.240, 0.380]]
    ib_raw2, ib_px2 = rect_norm(im246, ib_q2, (256, 256))

    ib_m1 = np.clip(np.median(ib_raw1.reshape(-1, 3), axis=0) * wb18, 0.04, 0.70)
    ib_m2 = np.clip(np.median(ib_raw2.reshape(-1, 3), axis=0) * wb246, 0.04, 0.70)
    ib_tgt = np.clip((0.60 * ib_m1 + 0.40 * ib_m2) * 0.78, 0.04, 0.48).astype(np.float32)

    ib_base = grade_muted_grain(cc0_iron, ib_tgt, contrast=0.72, blur_sigma=1.0)
    iron_lum = (0.2126 * cc0_iron[..., 0] + 0.7152 * cc0_iron[..., 1] + 0.0722 * cc0_iron[..., 2]).astype(np.float32)
    pit_mask = np.clip((wrap_gaussian_blur(iron_lum, 9.0, wrap=True) - iron_lum) * 4.0, 0.0, 0.65)
    grime_ib = seamless_grime(341, grid_lo=10, grid_hi=28, strength=0.25)
    dust_col = np.array([0.52, 0.50, 0.47], dtype=np.float32)
    ib_2k = np.clip(ib_base * grime_ib[..., None] * (1.0 - 0.30 * pit_mask[..., None]) + dust_col[None, None, :] * (0.30 * pit_mask[..., None]), 0.02, 0.68).astype(np.float32)
    ib_n, ib_r, ib_ao = derive_pbr(ib_2k, ASSETS / "wrought-iron" / "normal_2k.png", 0.46, 0.82, 16.5, cc0_w=0.58)
    ib_met = np.clip(0.80 * (1.0 - 0.75 * pit_mask), 0.14, 0.84).astype(np.float32)
    ib_files, ib_hex = save_variant_maps("drive-iron-bands", "default", False, ib_2k, ib_n, ib_r, ib_ao, metallic_2k=ib_met)

    m_iron = {
        "index": 34,
        "wp": "WP-21c",
        "id": "drive-iron-bands",
        "name": "Drive-floor forged iron clamping bands & staves (IMG_2037)",
        "where_used": "Forged iron bands, hoops, wedges, bolts on upright-shaft, lantern pinion staves, lower-wallower hub, spindle collars",
        "scale_m": [0.8, 0.8],
        "sources": [
            {"provider": "Imaginative Prompting 4K footage", "asset_id": "IMG_2037.mov (f18 0.60s, f246 8.21s, f492 16.41s)", "license": "Project Footage", "url": "local/projection/2037/frame-00018.png"},
            {"provider": "Poly Haven (forged grain blend)", "asset_id": "wrought-iron", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/textures"},
        ],
        "footage_provenance": {
            "wallower_collar_band": {"clip": "IMG_2037.mov", "frame": 18, "time_s": 0.60, "quad_px": ib_px1, "sampled_wb_hex": to_hex(ib_m1)},
            "lantern_iron_staves": {"clip": "IMG_2037.mov", "frame": 246, "time_s": 8.21, "quad_px": ib_px2, "sampled_wb_hex": to_hex(ib_m2)},
        },
        "pbr": {"metallic": 0.72, "roughness_range": [0.46, 0.84], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Forged oxidized iron bands with grimy pits",
                "blender_name": "mat_drive_iron_bands",
                "achieved_median_srgb_hex": ib_hex,
                "frame_swatch_hex": to_hex(ib_tgt),
                "frame_swatch_note": "IMG_2037 f18/f246 forged iron shaft bands & staves",
                "files": ib_files,
            }
        ],
    }
    (ASSETS / "drive-iron-bands" / "material.json").write_text(json.dumps(m_iron, indent=2) + "\n")

    # =========================================================================
    # 35. drive-upright-shaft (weathered dark-warm dusty oak koningsspil, low grain contrast!)
    # =========================================================================
    print("\n=== [WP-21c Pass 2, 4/5] #35 drive-upright-shaft (IMG_2037 f18 & f246) ===")
    us_q1 = [[0.556, 0.355], [0.606, 0.355], [0.606, 0.525], [0.556, 0.525]]
    us_raw1, us_px1 = rect_norm(im18, us_q1, (512, 1024))
    us_q2 = [[0.268, 0.045], [0.322, 0.045], [0.322, 0.210], [0.268, 0.210]]
    us_raw2, us_px2 = rect_norm(im246, us_q2, (512, 1024))

    us_m1 = np.clip(np.median(us_raw1.reshape(-1, 3), axis=0) * wb18, 0.06, 0.75)
    us_m2 = np.clip(np.median(us_raw2.reshape(-1, 3), axis=0) * wb246, 0.06, 0.75)
    # Deeper worn grimy aged oak (~#66574c) matching IMG_2037 f246 upper upright shaft
    us_tgt = np.clip((0.35 * us_m1 + 0.65 * us_m2) * 0.88, 0.06, 0.56).astype(np.float32)

    oak_vert = np.rot90(cc0_oak)
    us_base = grade_muted_grain(oak_vert, us_tgt, contrast=0.32, blur_sigma=2.4)
    grime_us = seamless_grime(351, grid_lo=6, grid_hi=22, strength=0.24)
    # Subtle weathered vertical seasoning checks
    rng_us = np.random.default_rng(350)
    check_x = np.array([290, 780, 1340, 1810], dtype=np.float32)
    check_m = np.zeros((2048, 2048), dtype=np.float32)
    wob = cv2.resize(rng_us.normal(0, 1, (32, 4)).astype(np.float32), (4, 2048), interpolation=cv2.INTER_CUBIC)
    for ci, cx in enumerate(check_x):
        dx = np.abs(xx - (cx + wob[:, ci][:, None] * 5.5))
        check_m = np.maximum(check_m, np.exp(-(dx / 2.6) ** 2) * (0.40 + 0.60 * np.clip(np.sin(yy / 2048.0 * 2.0 * math.pi + ci), 0.0, 1.0)))
    us_lin = np.clip(srgb_to_lin(us_base) * grime_us[..., None] * (1.0 - 0.42 * check_m[..., None]), 0.004, 0.72)
    us_2k = lin_to_srgb(us_lin).astype(np.float32)
    us_n, us_r, us_ao = derive_pbr(us_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.68, 0.90, 14.0, cc0_w=0.25, rot90_norm=True)
    us_files, us_hex = save_variant_maps("drive-upright-shaft", "default", False, us_2k, us_n, us_r, us_ao)

    m_shaft = {
        "index": 35,
        "wp": "WP-21c",
        "id": "drive-upright-shaft",
        "name": "Drive-floor heavy aged oak upright shaft (IMG_2037)",
        "where_used": "Upright shaft (koningsspil), camshaft (wentelas), and upper drive-floor spindle timber (vertical grain along V)",
        "scale_m": [1.2, 1.8],
        "sources": [
            {"provider": "Imaginative Prompting 4K footage", "asset_id": "IMG_2037.mov (f18 0.60s & f246 8.21s)", "license": "Project Footage", "url": "local/projection/2037/frame-00018.png"},
            {"provider": "Poly Haven (soft grain blend)", "asset_id": "weathered-oak", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/textures"},
        ],
        "footage_provenance": {
            "lower_shaft_below_wallower": {"clip": "IMG_2037.mov", "frame": 18, "time_s": 0.60, "quad_px": us_px1, "sampled_wb_hex": to_hex(us_m1)},
            "upper_shaft_above_lantern": {"clip": "IMG_2037.mov", "frame": 246, "time_s": 8.21, "quad_px": us_px2, "sampled_wb_hex": to_hex(us_m2)},
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.68, 0.90], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Weathered grimy aged oak upright shaft",
                "blender_name": "mat_drive_upright_shaft",
                "achieved_median_srgb_hex": us_hex,
                "frame_swatch_hex": to_hex(us_tgt),
                "frame_swatch_note": "IMG_2037 f18/f246 weathered oak upright shaft",
                "files": us_files,
            }
        ],
    }
    (ASSETS / "drive-upright-shaft" / "material.json").write_text(json.dumps(m_shaft, indent=2) + "\n")

    # =========================================================================
    # 36. drive-floor-boards (dusty mid-grey-taupe worn floorboards along U — NEVER blows out to white!)
    # =========================================================================
    print("\n=== [WP-21c Pass 2, 5/5] #36 drive-floor-boards (IMG_2037 f492 & f411) ===")
    df_q = [[0.180, 0.560], [0.435, 0.560], [0.460, 0.975], [0.145, 0.975]]
    df_raw, df_px = rect_norm(im492, df_q, (1024, 1024))
    df_m492 = np.median(df_raw.reshape(-1, 3), axis=0)
    df_p411 = im411[int(0.68 * im411.shape[0]):int(0.95 * im411.shape[0]), int(0.33 * im411.shape[1]):int(0.52 * im411.shape[1])].astype(np.float32) / 255.0
    df_m411 = np.median(df_p411.reshape(-1, 3), axis=0)
    # Dusty worn mid-grey-taupe (~#77716a) — sits cleanly at dusty mid-grey under calibrated drive-floor light!
    df_tgt = np.clip((0.55 * df_m492 + 0.45 * df_m411) * 0.80, 0.08, 0.62).astype(np.float32)

    p_soft = wrap_gaussian_blur(cc0_pine, 2.2, wrap=True)
    p_lin = srgb_to_lin(p_soft)
    py = 0.2126 * p_lin[..., 0] + 0.7152 * p_lin[..., 1] + 0.0722 * p_lin[..., 2]
    p_hp = py / np.maximum(wrap_gaussian_blur(py, 22.0, wrap=True), 0.02)
    df_rel = np.clip(p_hp ** 0.34, 0.74, 1.24)

    n_boards = 9
    bh = 2048.0 / n_boards
    by_loc = (yy % bh) / bh
    rng_df = np.random.default_rng(360)
    u_sh = rng_df.integers(0, 2048, size=n_boards)
    v_sh = rng_df.integers(0, 2048, size=n_boards)
    b_val = np.array([0.93, 1.04, 0.96, 1.06, 0.90, 1.02, 0.95, 1.05, 0.92], dtype=np.float32)
    tgt_lin = srgb_to_lin(df_tgt)

    df_lin = np.zeros((2048, 2048, 3), dtype=np.float32)
    for bi in range(n_boards):
        y0 = int(round(bi * bh))
        y1 = int(round((bi + 1) * bh))
        g_sl = np.roll(np.roll(df_rel, int(u_sh[bi]), axis=1), int(v_sh[bi]), axis=0)[y0:y1, :]
        df_lin[y0:y1, :, :] = (tgt_lin * b_val[bi])[None, None, :] * g_sl[..., None]

    # Foot-traffic grime & scuffing + dark worn board seams + nail heads
    grime_df = seamless_grime(361, grid_lo=6, grid_hi=20, strength=0.22)
    df_lin *= grime_df[..., None]
    dist_e = np.minimum(by_loc, 1.0 - by_loc) * bh
    seam = np.clip((5.5 - dist_e) / 2.8, 0.0, 1.0)
    df_lin *= (1.0 - 0.72 * seam)[..., None]

    nail = np.zeros((2048, 2048), dtype=np.float32)
    for jx in (280, 960, 1640):
        for bi in range(n_boards):
            for fr in (0.20, 0.80):
                ny = (bi + fr) * bh
                nail = np.maximum(nail, np.exp(-((xx - jx) ** 2 + (yy - ny) ** 2) / (3.0 ** 2)))
    df_lin *= (1.0 - 0.44 * nail)[..., None]

    df_2k = lin_to_srgb(np.clip(df_lin, 0.006, 0.78)).astype(np.float32)
    df_n, df_r, df_ao = derive_pbr(df_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.76, 0.95, 13.5, cc0_w=0.22)
    df_ao = np.clip(df_ao * (1.0 - 0.45 * seam), 0.34, 1.0).astype(np.float32)
    df_files, df_hex = save_variant_maps("drive-floor-boards", "default", False, df_2k, df_n, df_r, df_ao)

    m_floor = {
        "index": 36,
        "wp": "WP-21c",
        "id": "drive-floor-boards",
        "name": "Drive-floor dusty worn mid-grey floorboards (IMG_2037)",
        "where_used": "Drive floor (floor-1) wide worn dusty mid-grey-taupe boards running horizontally along U",
        "scale_m": [2.0, 2.0],
        "sources": [
            {"provider": "Imaginative Prompting 4K footage", "asset_id": "IMG_2037.mov (f492 16.41s & f411 13.71s)", "license": "Project Footage", "url": "local/projection/2037/frame-00492.png"},
            {"provider": "Poly Haven (soft grain blend)", "asset_id": "worn-pine-floor", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/textures"},
        ],
        "footage_provenance": {
            "top_down_boards": {"clip": "IMG_2037.mov", "frame": 492, "time_s": 16.41, "sharpness": 341.4, "quad_px": df_px, "sampled_hex": to_hex(df_m492)},
            "secondary_boards": {"clip": "IMG_2037.mov", "frame": 411, "time_s": 13.71, "sharpness": 246.9, "sampled_hex": to_hex(df_m411)},
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.76, 0.95], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Dusty worn mid-grey drive-floor boards along U",
                "blender_name": "mat_drive_floor_boards",
                "achieved_median_srgb_hex": df_hex,
                "frame_swatch_hex": to_hex(df_tgt),
                "frame_swatch_note": "IMG_2037 f492/f411 dusty mid-grey drive floor",
                "files": df_files,
            }
        ],
    }
    (ASSETS / "drive-floor-boards" / "material.json").write_text(json.dumps(m_floor, indent=2) + "\n")

    print("\nFinished WP-21c Pass 2 (grimy/worn calibrated drive-floor PBR maps + KTX2s).")


if __name__ == "__main__":
    main()
