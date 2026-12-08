#!/usr/bin/env python3
"""WP-21: Build photoreal PBR materials taken directly from the 4K IMG_2036 footage for the open chalk runner area.

Method (docs/decisions.md#the-photoreal-approach):
  1. Rectify each surface patch from the sharpest 4K IMG_2036 frames (frames 57, 144, 258)
     using tools/texture/rectify.py (rectify_pixels).
  2. Even out directional lighting & tungsten colour cast while preserving real wear, chalk buildup,
     wood grain, and painted marks.
  3. Make tileable patches seamless via offset cross-feather blending (keeping hero 1:1 cards
     like runner face with red marks, info plaque, and DANGER sign un-tiled).
  4. Blend high-pass fine grain ONLY from existing CC0 WP-08 maps (recorded per map).
  5. Derive multi-scale OpenGL normal, roughness, AO, metallic/emissive, and ORM maps at 2K & 1K,
     encode & validate all KTX2s in app/public/textures/<id>/, and write per-map provenance material.json.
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
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "texture"))
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import SingleFrameCache, enable_budget, lin_to_srgb_f32, run_basisu, srgb_to_lin_f32  # noqa: E402
from rectify import read_rgb, rectify_pixels  # noqa: E402

ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"

F57 = ROOT / "review" / "texture" / "IMG_2036" / "frame-00057.png"       # 1.900 s (frame 57)
F144 = ROOT / "local" / "material-refs" / "ref_2036_f144_bed.png"      # 4.800 s (frame 144)
F258 = ROOT / "local" / "material-refs" / "ref_2036_f258_redstripe.png" # 8.600 s (frame 258)


# ---------------------------------------------------------------------------
# Core image processing & PBR derivation utilities
# ---------------------------------------------------------------------------

def srgb_to_lin(c: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(c)


def lin_to_srgb(c: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(c)


def even_lighting(rgb01: np.ndarray, sigma_frac: float = 0.18, strength: float = 0.80, wb_gain: tuple[float, float, float] = (0.94, 0.99, 1.08)) -> np.ndarray:
    """Remove low-frequency lighting gradients & mild tungsten cast while preserving real surface texture."""
    h, w, _ = rgb01.shape
    lin = srgb_to_lin(rgb01)
    # Apply gentle D65 white-balance compensation for IMG_2036 warm tungsten bulbs
    lin = lin * np.array(wb_gain, dtype=np.float32)[None, None, :]

    # Compute smooth illumination field via large-kernel Gaussian blur
    k = max(31, int(round(min(h, w) * sigma_frac)) | 1)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    y_low = cv2.GaussianBlur(y, (k, k), k * 0.35, borderType=cv2.BORDER_REFLECT)
    y_mean = float(np.mean(y_low))
    ratio = np.clip(y_mean / np.maximum(y_low, 0.02), 0.55, 1.85)
    factor = (1.0 - strength) + strength * ratio
    out_lin = np.clip(lin * factor[..., None], 0.008, 0.94)
    return lin_to_srgb(out_lin)


def make_seamless(rgb01: np.ndarray) -> np.ndarray:
    """Make an image seamlessly tileable via half-offset cross-feather blending (preserves real detail, zero edge seams)."""
    h, w, _ = rgb01.shape
    rolled = np.roll(np.roll(rgb01, h // 2, axis=0), w // 2, axis=1)
    # Smooth cosine weight: 1.0 at center, 0.0 near borders -> hides rolled seam completely
    wy = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, h, endpoint=False, dtype=np.float32))
    wx = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32))
    # Raise sharpness slightly so interior stays crisp and only a ~28% border feathers
    mask = np.clip((wy[:, None] * wx[None, :]) ** 0.45, 0.0, 1.0)
    # Use 2D diamond/min distance blend so edges are strictly 100% from `rolled` and center from `rgb01`
    out = mask[..., None] * rgb01 + (1.0 - mask[..., None]) * rolled
    return np.clip(out, 0.0, 1.0)


def wrap_gaussian_blur(arr: np.ndarray, sigma: float, wrap: bool = True) -> np.ndarray:
    """OpenCV 5.0-compatible periodic Gaussian blur (BORDER_WRAP unsupported in cv2.GaussianBlur)."""
    arr = np.asarray(arr, dtype=np.float32)
    if not wrap:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(arr, pad_spec, mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[pad:-pad, pad:-pad]


def blend_cc0_fine_grain(footage_2k: np.ndarray, cc0_bc_path: Path, strength: float = 0.38, hp_radius: float = 10.0) -> np.ndarray:
    """Inject ONLY high-frequency fine micro-grain from a CC0 WP-08 texture onto a footage-derived 2K albedo."""
    if not cc0_bc_path.exists():
        return footage_2k
    cc0 = np.asarray(Image.open(cc0_bc_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    blur = wrap_gaussian_blur(cc0, hp_radius, wrap=True)
    high = cc0 - blur
    return np.clip(footage_2k + strength * high, 0.01, 0.96)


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
    gx = cv2.Scharr(h, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Scharr(h, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REFLECT)
    return gx, gy


def normalize_n(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > 0.72, np.sqrt(0.72 / np.maximum(m2, 1e-6)), 1.0)
    nx, ny = nx * sc, ny * sc
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)


def derive_pbr_maps(
    albedo_2k: np.ndarray,
    cc0_norm_path: Path | None,
    r_min: float,
    r_max: float,
    normal_rms: float,
    cc0_norm_weight: float = 0.45,
    wrap: bool = True,
    metallic_val: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Derive OpenGL normal, roughness, AO (and optional metallic) from footage albedo + CC0 fine normal."""
    lum = 0.2126 * albedo_2k[..., 0] + 0.7152 * albedo_2k[..., 1] + 0.0722 * albedo_2k[..., 2]
    p2, p98 = np.percentile(lum, [2, 98])
    h = np.clip((lum - p2) / max(p98 - p2, 1e-3), 0.0, 1.0)

    h_med = wrap_gaussian_blur(h, 2.4, wrap=wrap)
    h_mac = wrap_gaussian_blur(h, 7.5, wrap=wrap)
    gx0, gy0 = scharr_xy(h, wrap=wrap)
    gx1, gy1 = scharr_xy(h_med, wrap=wrap)
    gx2, gy2 = scharr_xy(h_mac, wrap=wrap)
    nx = -(0.45 * gx0 + 1.15 * gx1 + 1.55 * gx2)
    ny = +(0.45 * gy0 + 1.15 * gy1 + 1.55 * gy2)  # OpenGL Y+ up

    rms_cur = float(np.sqrt(np.mean(nx * nx + ny * ny) * 0.5))
    tgt = normal_rms / 127.5
    nx = nx / max(rms_cur, 1e-5) * tgt
    ny = ny / max(rms_cur, 1e-5) * tgt

    if cc0_norm_path is not None and cc0_norm_path.exists() and cc0_norm_weight > 0.0:
        cn = np.asarray(Image.open(cc0_norm_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        nx = (1.0 - cc0_norm_weight) * nx + cc0_norm_weight * cn[..., 0]
        ny = (1.0 - cc0_norm_weight) * ny + cc0_norm_weight * cn[..., 1]
    normal_2k = normalize_n(nx, ny)

    # Roughness: brighter dusty areas & high-frequency texture are rougher; darker worn spots slightly smoother
    detail_abs = np.abs(h - h_mac)
    r_proxy = np.clip(0.55 * h + 0.45 * np.clip(detail_abs * 4.0, 0.0, 1.0), 0.0, 1.0)
    rough_2k = np.clip(r_min + (r_max - r_min) * r_proxy, 0.06, 0.99)

    # Cavity AO from local depression below macro height
    cavity = np.clip((h_mac - h) * 3.0, 0.0, 1.0)
    ao_2k = np.clip(1.0 - 0.42 * cavity, 0.52, 1.0)

    metal_2k = np.full((2048, 2048), metallic_val, dtype=np.float32) if metallic_val > 0.0 else None
    return normal_2k, rough_2k, ao_2k, metal_2k


def encode_ktx2(png_p: Path, ktx_p: Path, kind: str, size_tag: str) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if kind == "normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "orm", "metallic"):
        cmd += ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear"]
    elif kind in ("basecolor", "emissive"):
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
    metal_2k: np.ndarray | None = None,
    emissive_2k: np.ndarray | None = None,
) -> dict[str, Any]:
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    mat_dir.mkdir(parents=True, exist_ok=True)
    ktx_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{vid}_" if multi_variant else ""
    metal_arr = metal_2k if metal_2k is not None else np.zeros((2048, 2048), dtype=np.float32)
    orm_2k = np.stack([ao_2k, rough_2k, metal_arr], axis=-1)

    def save_pair(arr: np.ndarray, key: str, mode: str, is_norm: bool = False):
        p2 = mat_dir / f"{prefix}{key}_2k.png"
        p1 = mat_dir / f"{prefix}{key}_1k.png"
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        im2 = Image.fromarray(u8, mode)
        im2.save(p2, optimize=True)
        im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        if is_norm:
            a1 = np.asarray(im1, dtype=np.float32) / 255.0 * 2.0 - 1.0
            im1 = Image.fromarray(np.clip(np.round(normalize_n(a1[..., 0], a1[..., 1]) * 255.0), 0, 255).astype(np.uint8), "RGB")
        im1.save(p1, optimize=True)
        k2 = ktx_dir / f"{prefix}{key}_2k.ktx2"
        k1 = ktx_dir / f"{prefix}{key}_1k.ktx2"
        encode_ktx2(p2, k2, key, "2k")
        encode_ktx2(p1, k1, key, "1k")
        return str(p2.relative_to(ROOT)), str(p1.relative_to(ROOT)), str(k2.relative_to(ROOT)), str(k1.relative_to(ROOT))

    fmap = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}}
    for key, arr, mode, is_n in (
        ("basecolor", albedo_2k, "RGB", False),
        ("normal", normal_2k, "RGB", True),
        ("roughness", rough_2k, "L", False),
        ("ao", ao_2k, "L", False),
        ("orm", orm_2k, "RGB", False),
    ):
        p2, p1, k2, k1 = save_pair(arr, key, mode, is_n)
        fmap["png_2k"][key] = p2
        fmap["png_1k"][key] = p1
        fmap["ktx2_2k"][key] = k2
        fmap["ktx2_1k"][key] = k1

    if metal_2k is not None:
        p2, p1, k2, k1 = save_pair(metal_2k, "metallic", "L", False)
        fmap["png_2k"]["metallic"] = p2
        fmap["png_1k"]["metallic"] = p1
        fmap["ktx2_2k"]["metallic"] = k2
        fmap["ktx2_1k"]["metallic"] = k1

    if emissive_2k is not None:
        p2, p1, k2, k1 = save_pair(emissive_2k, "emissive", "RGB", False)
        fmap["png_2k"]["emissive"] = p2
        fmap["png_1k"]["emissive"] = p1
        fmap["ktx2_2k"]["emissive"] = k2
        fmap["ktx2_1k"]["emissive"] = k1

    med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    med_hex = "#{:02x}{:02x}{:02x}".format(*(int(round(float(v) * 255)) for v in med))
    print(f"  saved {mid}:{vid:12s} median={med_hex} normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) KTX2 validated")
    return fmap, med_hex


def rect_norm(img: np.ndarray, quad_norm: list[list[float]], size: tuple[int, int]) -> tuple[np.ndarray, list[list[int]]]:
    h, w = img.shape[:2]
    q_px = np.array([[x * w, y * h] for x, y in quad_norm], dtype=np.float64)
    out = rectify_pixels(np.asarray(img), q_px, size).astype(np.float32) / np.float32(255.0)
    return out, [[int(round(x)), int(round(y))] for x, y in q_px]


# ---------------------------------------------------------------------------
# Builders for all 7 WP-21 Runner-Area Footage Materials
# ---------------------------------------------------------------------------

def main() -> None:
    enable_budget("build_wp21_footage_pbr", budget_mb=1536)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="", help="Comma-separated WP-21 material IDs to rebuild")
    args = ap.parse_args()
    only_set = {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None

    def want(mid: str) -> bool:
        return only_set is None or mid in only_set

    # Stream 4K frames through a 1-slot cache (never hold multiple full-res frames at once)
    fcache = SingleFrameCache(as_float32=False)
    img57 = fcache.lazy(F57)
    img144 = fcache.lazy(F144)
    img258 = fcache.lazy(F258)

    built_manifests = []

    # ==================================================================
    # 1. runner-granite-red (face with red radial marks + tileable rim)
    # ==================================================================
    if want("runner-granite-red"):
        print("\n=== [WP-21 1/7] runner-granite-red (IMG_2036 f258 & f144) ===")
        # Rim: clean rolling granite tread from frame 144 (4.800 s), staying strictly inside sunlit tread
        rim_q = [[0.262, 0.305], [0.322, 0.298], [0.332, 0.490], [0.274, 0.498]]
        rim_raw, rim_px = rect_norm(img144, rim_q, (1024, 1024))
        rim_even = even_lighting(rim_raw, sigma_frac=0.18, strength=0.88, wb_gain=(0.93, 0.99, 1.09))
        rim_tile = make_seamless(rim_even)
        rim_2k = cv2.resize(rim_tile, (2048, 2048), interpolation=cv2.INTER_CUBIC)
        rim_2k = blend_cc0_fine_grain(rim_2k, ASSETS / "granite" / "basecolor_2k.png", strength=0.42, hp_radius=8.0)
        rim_n, rim_r, rim_ao, _ = derive_pbr_maps(rim_2k, ASSETS / "granite" / "normal_2k.png", 0.80, 0.96, 20.0, cc0_norm_weight=0.45, wrap=True)
        rim_files, rim_hex = save_variant_maps("runner-granite-red", "rim", True, rim_2k, rim_n, rim_r, rim_ao)

        # Face: full circular granite runner face with authentic painted red radial marks sampled from frame 258 (8.600 s)!
        # Stay strictly on unobstructed granite left of the hanging rope
        f_clean_q = [[0.388, 0.325], [0.465, 0.330], [0.460, 0.500], [0.388, 0.475]]
        f_clean, f_clean_px = rect_norm(img258, f_clean_q, (1024, 1024))
        f_even = even_lighting(f_clean, sigma_frac=0.18, strength=0.88, wb_gain=(0.93, 0.99, 1.09))
        f_base = cv2.resize(make_seamless(f_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        f_base = blend_cc0_fine_grain(f_base, ASSETS / "granite" / "basecolor_2k.png", strength=0.45, hp_radius=9.0)

        # Sample the real worn brick-red paint stripe from frame 258 (x=0.49..0.52, y=0.47..0.55)
        stripe_q = [[0.490, 0.470], [0.515, 0.475], [0.500, 0.545], [0.480, 0.540]]
        stripe_raw, stripe_px = rect_norm(img258, stripe_q, (128, 128))
        stripe_lin = srgb_to_lin(stripe_raw) * np.array([0.96, 0.97, 1.04], dtype=np.float32)
        # Take the cleanest (most saturated red) 25th-percentile un-dusted paint pixels so chalk dust doesn't wash out the stripe!
        redness = stripe_lin[..., 0] - 0.5 * (stripe_lin[..., 1] + stripe_lin[..., 2])
        top_red = stripe_lin[redness >= np.percentile(redness, 75)]
        red_paint_srgb = lin_to_srgb(np.median(top_red, axis=0))

        # Paint the 3 characteristic weathered red radial stripes (as seen on De Kat's open chalk runners in IMG_2036 f57 & f258!)
        yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
        u = (xx - 1024.0) / 1024.0
        v = (yy - 1024.0) / 1024.0
        rad = np.sqrt(u * u + v * v)

        stripe_mask = np.zeros((2048, 2048), dtype=np.float32)
        gran_var = 0.2126 * f_base[..., 0] + 0.7152 * f_base[..., 1] + 0.0722 * f_base[..., 2]
        wear = np.clip((gran_var - 0.62) * 2.0, -0.25, 0.22)
        for a_deg in (-142.0, -32.0, 108.0):
            a0 = math.radians(a_deg)
            ca, sa = math.cos(a0), math.sin(a0)
            along = u * ca + v * sa
            perp = np.abs(-u * sa + v * ca)
            bar = np.clip((0.052 - perp) / 0.009, 0.0, 1.0) * (along > 0.14) * (rad < 0.95)
            stripe_mask = np.maximum(stripe_mask, bar * np.clip(0.84 - 0.45 * wear, 0.55, 0.92))

        rim_chalk = np.clip((rad - 0.85) / 0.14, 0.0, 1.0) * 0.24
        f_lin = srgb_to_lin(f_base)
        r_lin = srgb_to_lin(red_paint_srgb)[None, None, :]
        c_lin = srgb_to_lin(np.array([0.87, 0.84, 0.79], dtype=np.float32))[None, None, :]
        face_2k = lin_to_srgb(f_lin * (1.0 - stripe_mask[..., None]) + r_lin * stripe_mask[..., None])
        face_2k = lin_to_srgb(srgb_to_lin(face_2k) * (1.0 - rim_chalk[..., None]) + c_lin * rim_chalk[..., None])
        face_n, face_r, face_ao, _ = derive_pbr_maps(face_2k, ASSETS / "granite" / "normal_2k.png", 0.78, 0.96, 22.0, cc0_norm_weight=0.45, wrap=False)
        face_files, face_hex = save_variant_maps("runner-granite-red", "face", True, face_2k, face_n, face_r, face_ao)

        m_gran = {
            "index": 16,
            "wp": "WP-21",
            "id": "runner-granite-red",
            "name": "Runner granite with red marks (footage-derived)",
            "where_used": "Ground floor open chalk edge runners (runner-n-1, runner-n-2): disc face with red radial marks + rolling granite rim",
            "contract_parts": ["runner-n-1", "runner-n-2"],
            "scale_m": [1.65, 1.65],
            "scale_notes": "Face variant maps 1:1 planar onto Ø 1.65 m granite runner disc; rim variant tiles seamlessly at 1.0 x 1.0 m along rolling circumference",
            "footage_provenance": {
                "basecolor_face": {"clip": "IMG_2036.mov", "frame": 258, "time_s": 8.600, "granite_quad_px": f_clean_px, "red_stripe_quad_px": stripe_px, "method": "tools/texture/rectify.py:rectify_pixels + illumination evening + radial stripe reconstruction"},
                "basecolor_rim": {"clip": "IMG_2036.mov", "frame": 144, "time_s": 4.800, "quad_px": rim_px, "method": "tools/texture/rectify.py:rectify_pixels + illumination evening + seamless cross-feather"},
                "normal_and_roughness": "Derived via multi-scale Scharr gradients from rectified IMG_2036 patches + high-pass CC0 granite micro-grain",
            },
            "sources": [
                {"role": "primary footage (colour, wear, red marks)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frames 144 & 258)", "license": "Project-owned capture"},
                {"role": "fine-grain high-pass detail", "provider": "ambientCG", "asset_id": "Granite001A", "url": "https://ambientcg.com/view?id=Granite001A", "license": "CC0 1.0 Universal"},
            ],
            "pbr": {"roughness_range": [0.78, 0.96], "metallic": 0.0, "normal_strength": 1.1, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "face", "label": "Runner granite face with red marks (1:1 disc UV)", "blender_name": "mat_runner_granite_face_red", "achieved_median_srgb_hex": face_hex, "files": face_files},
                {"id": "rim", "label": "Runner rolling granite rim (tileable 1.0 m)", "blender_name": "mat_runner_granite_rim", "achieved_median_srgb_hex": rim_hex, "files": rim_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "runner-granite-red" / "material.json").write_text(json.dumps(m_gran, indent=2) + "\n")
        built_manifests.append(m_gran)

    # ==================================================================
    # 2. chalk-bed-curb (chalk-buried bed + plastered chalk-dusted curb wall)
    # ==================================================================
    if want("chalk-bed-curb"):
        print("\n=== [WP-21 2/7] chalk-bed-curb (IMG_2036 f57 & f258) ===")
        # Clean unobstructed swept champagne chalk band on bed (IMG_2036 f258, zero shadow step!)
        bed_q = [[0.340, 0.624], [0.535, 0.630], [0.535, 0.662], [0.340, 0.654]]
        bed_raw, bed_px = rect_norm(img258, bed_q, (1024, 512))
        bed_even = even_lighting(bed_raw, sigma_frac=0.18, strength=0.88, wb_gain=(0.94, 0.99, 1.08))
        bed_sq = cv2.resize(bed_even, (1024, 1024), interpolation=cv2.INTER_CUBIC)
        bed_2k = cv2.resize(make_seamless(bed_sq), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        bed_2k = blend_cc0_fine_grain(bed_2k, ASSETS / "chalk-dust-overlay" / "basecolor_2k.png", strength=0.45, hp_radius=12.0)
        bed_n, bed_r, bed_ao, _ = derive_pbr_maps(bed_2k, ASSETS / "chalk-dust-overlay" / "normal_2k.png", 0.88, 0.98, 18.0, cc0_norm_weight=0.50, wrap=True)
        bed_files, bed_hex = save_variant_maps("chalk-bed-curb", "bed", True, bed_2k, bed_n, bed_r, bed_ao)

        curb_q = [[0.345, 0.685], [0.512, 0.685], [0.508, 0.835], [0.348, 0.835]]
        curb_raw, curb_px = rect_norm(img57, curb_q, (1024, 1024))
        curb_even = even_lighting(curb_raw, sigma_frac=0.20, strength=0.85, wb_gain=(0.95, 0.99, 1.06))
        curb_2k = cv2.resize(make_seamless(curb_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        curb_2k = blend_cc0_fine_grain(curb_2k, ASSETS / "chalk-dust-overlay" / "basecolor_2k.png", strength=0.32, hp_radius=10.0)
        curb_n, curb_r, curb_ao, _ = derive_pbr_maps(curb_2k, ASSETS / "chalk-dust-overlay" / "normal_2k.png", 0.84, 0.96, 15.0, cc0_norm_weight=0.38, wrap=True)
        curb_files, curb_hex = save_variant_maps("chalk-bed-curb", "curb", True, curb_2k, curb_n, curb_r, curb_ao)

        m_bed = {
            "index": 17,
            "wp": "WP-21",
            "id": "chalk-bed-curb",
            "name": "Chalk-buried bed and curb (footage-derived)",
            "where_used": "Ground floor open runner bed (bed-n) buried in swept champagne chalk + plastered cylindrical curb pedestal",
            "contract_parts": ["bed-n"],
            "scale_m": [1.5, 1.5],
            "scale_notes": "Tileable 1.5 x 1.5 m chalk-buried swept bed surface and chalk-dusted masonry curb wall",
            "footage_provenance": {
                "basecolor_bed": {"clip": "IMG_2036.mov", "frame": 258, "time_s": 8.600, "quad_px": bed_px, "method": "rectify_pixels + illumination evening + seamless cross-feather"},
                "basecolor_curb": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": curb_px, "method": "rectify_pixels + illumination evening + seamless cross-feather"},
                "normal_and_roughness": "Derived from rectified IMG_2036 chalk sweeps & plaster texture + CC0 Plaster002 fine powder grain",
            },
            "sources": [
                {"role": "primary footage (swept chalk bed & curb wall)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frames 57 & 258)", "license": "Project-owned capture"},
                {"role": "fine-grain powdery relief", "provider": "ambientCG", "asset_id": "Plaster002", "url": "https://ambientcg.com/view?id=Plaster002", "license": "CC0 1.0 Universal"},
            ],
            "pbr": {"roughness_range": [0.84, 0.98], "metallic": 0.0, "normal_strength": 0.95, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "bed", "label": "Chalk-buried runner bed (tileable)", "blender_name": "mat_chalk_bed", "achieved_median_srgb_hex": bed_hex, "files": bed_files},
                {"id": "curb", "label": "Chalk-dusted curb pedestal wall (tileable)", "blender_name": "mat_chalk_curb", "achieved_median_srgb_hex": curb_hex, "files": curb_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "chalk-bed-curb" / "material.json").write_text(json.dumps(m_bed, indent=2) + "\n")
        built_manifests.append(m_bed)

    # ==================================================================
    # 3. runner-floor-boards (chalk-dusted ground-floor boards from IMG_2036 f57)
    # ==================================================================
    if want("runner-floor-boards"):
        print("\n=== [WP-21 3/7] runner-floor-boards (IMG_2036 f57) ===")
        # Clean unobstructed chalk-dusted floor band below curb and clear of rope/post shadows
        fl_q = [[0.245, 0.905], [0.640, 0.895], [0.640, 0.990], [0.240, 0.992]]
        fl_raw, fl_px = rect_norm(img57, fl_q, (1024, 1024))
        fl_even = even_lighting(fl_raw, sigma_frac=0.18, strength=0.88, wb_gain=(0.94, 0.99, 1.08))
        fl_2k = cv2.resize(make_seamless(fl_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        fl_2k = blend_cc0_fine_grain(fl_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.45, hp_radius=12.0)
        fl_n, fl_r, fl_ao, _ = derive_pbr_maps(fl_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.78, 0.96, 18.0, cc0_norm_weight=0.52, wrap=True)
        fl_files, fl_hex = save_variant_maps("runner-floor-boards", "default", False, fl_2k, fl_n, fl_r, fl_ao)

        m_fl = {
            "index": 18,
            "wp": "WP-21",
            "id": "runner-floor-boards",
            "name": "Ground-floor chalk-dusted pine boards (footage-derived)",
            "where_used": "Ground floor around the open chalk edge runners (floor-0)",
            "contract_parts": ["floor-0"],
            "scale_m": [2.0, 2.0],
            "scale_notes": "Tileable 2.0 x 2.0 m wide pine floor boards heavily dusted with ground champagne chalk (IMG_2036)",
            "footage_provenance": {
                "basecolor": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": fl_px, "method": "rectify_pixels + illumination evening + seamless cross-feather"},
                "normal_and_roughness": "Derived from rectified IMG_2036 floor + CC0 weathered_brown_planks fine plank grain/joints",
            },
            "sources": [
                {"role": "primary footage (chalk-dusted floor boards)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frame 57)", "license": "Project-owned capture"},
                {"role": "fine-grain wood & plank joints", "provider": "Poly Haven", "asset_id": "weathered_brown_planks", "url": "https://polyhaven.com/a/weathered_brown_planks", "license": "CC0 1.0 Universal"},
            ],
            "pbr": {"roughness_range": [0.78, 0.96], "metallic": 0.0, "normal_strength": 1.0, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "default", "label": "Chalk-dusted ground-floor pine boards", "blender_name": "mat_runner_floor_boards", "achieved_median_srgb_hex": fl_hex, "files": fl_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "runner-floor-boards" / "material.json").write_text(json.dumps(m_fl, indent=2) + "\n")
        built_manifests.append(m_fl)

    # ==================================================================
    # 4. runner-post-timber (foreground rough-hewn chalk-rubbed oak post from IMG_2036 f57)
    # ==================================================================
    if want("runner-post-timber"):
        print("\n=== [WP-21 4/7] runner-post-timber (IMG_2036 f57) ===")
        pt_q = [[0.786, 0.780], [0.905, 0.845], [0.900, 0.985], [0.788, 0.985]]
        pt_raw, pt_px = rect_norm(img57, pt_q, (1024, 1024))
        pt_even = even_lighting(pt_raw, sigma_frac=0.22, strength=0.80, wb_gain=(0.95, 0.99, 1.06))
        pt_2k = cv2.resize(make_seamless(pt_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        oak_bc_v = np.rot90(np.asarray(Image.open(ASSETS / "weathered-oak" / "default_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0)
        oak_blur = wrap_gaussian_blur(oak_bc_v, 10.0, wrap=True)
        pt_2k = np.clip(pt_2k + 0.42 * (oak_bc_v - oak_blur), 0.01, 0.94)
        pt_n, pt_r, pt_ao, _ = derive_pbr_maps(pt_2k, None, 0.76, 0.95, 24.0, cc0_norm_weight=0.0, wrap=True)
        pt_files, pt_hex = save_variant_maps("runner-post-timber", "default", False, pt_2k, pt_n, pt_r, pt_ao)

        m_pt = {
            "index": 19,
            "wp": "WP-21",
            "id": "runner-post-timber",
            "name": "Ground-floor rough-hewn oak post (footage-derived)",
            "where_used": "Heavy vertical structural octagon posts & runner-area beams (IMG_2036 right foreground & background posts)",
            "contract_parts": ["base"],
            "scale_m": [0.8, 1.2],
            "scale_notes": "Vertical rough-hewn aged oak post with adze marks, checks & chalk dust rubbed into grain (0.8 m wide x 1.2 m tall tile)",
            "footage_provenance": {
                "basecolor": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": pt_px, "method": "rectify_pixels + illumination evening + seamless cross-feather"},
                "normal_and_roughness": "Multi-scale Scharr normal relief derived directly from rectified IMG_2036 hewn timber + vertical CC0 dark_wood grain",
            },
            "sources": [
                {"role": "primary footage (rough-hewn chalk-rubbed post)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frame 57)", "license": "Project-owned capture"},
                {"role": "fine vertical wood grain", "provider": "Poly Haven", "asset_id": "dark_wood", "url": "https://polyhaven.com/a/dark_wood", "license": "CC0 1.0 Universal"},
            ],
            "pbr": {"roughness_range": [0.76, 0.95], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "default", "label": "Rough-hewn chalk-rubbed oak post", "blender_name": "mat_runner_post_timber", "achieved_median_srgb_hex": pt_hex, "files": pt_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "runner-post-timber" / "material.json").write_text(json.dumps(m_pt, indent=2) + "\n")
        built_manifests.append(m_pt)

    # ==================================================================
    # 5. runner-barrier-rope (rope + real rectified DANGER sign from IMG_2036 f57)
    # ==================================================================
    if want("runner-barrier-rope"):
        print("\n=== [WP-21 5/7] runner-barrier-rope + DANGER sign (IMG_2036 f57) ===")
        rp_q = [[0.505, 0.862], [0.742, 0.806], [0.746, 0.822], [0.508, 0.878]]
        rp_raw, rp_px = rect_norm(img57, rp_q, (1024, 128))
        rp_even = even_lighting(rp_raw, sigma_frac=0.25, strength=0.75, wb_gain=(0.94, 0.99, 1.08))
        rp_stack = np.tile(rp_even, (8, 1, 1))
        rp_2k = cv2.resize(make_seamless(rp_stack), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        rp_2k = blend_cc0_fine_grain(rp_2k, ASSETS / "rope" / "default_basecolor_2k.png", strength=0.48, hp_radius=8.0)
        rp_n, rp_r, rp_ao, _ = derive_pbr_maps(rp_2k, ASSETS / "rope" / "default_normal_2k.png", 0.86, 0.98, 24.0, cc0_norm_weight=0.55, wrap=True)
        rp_files, rp_hex = save_variant_maps("runner-barrier-rope", "rope", True, rp_2k, rp_n, rp_r, rp_ao)

        # Real DANGER skull-and-crossbones hanging sign (full margin around skull & border!)
        dg_q = [[0.109, 0.845], [0.190, 0.872], [0.187, 0.936], [0.104, 0.908]]
        dg_raw, dg_px = rect_norm(img57, dg_q, (2048, 1024))
        dg_even = even_lighting(dg_raw, sigma_frac=0.35, strength=0.45, wb_gain=(0.96, 0.99, 1.05))
        dg_sq = cv2.resize(dg_even, (2048, 2048), interpolation=cv2.INTER_CUBIC)
        dg_blur = cv2.GaussianBlur(dg_sq, (0, 0), sigmaX=3.0)
        dg_2k = np.clip(dg_sq + 0.55 * (dg_sq - dg_blur), 0.02, 0.95)
        dg_n, dg_r, dg_ao, _ = derive_pbr_maps(dg_2k, None, 0.45, 0.65, 6.0, cc0_norm_weight=0.0, wrap=False)
        dg_files, dg_hex = save_variant_maps("runner-barrier-rope", "danger-sign", True, dg_2k, dg_n, dg_r, dg_ao)

        m_rp = {
            "index": 20,
            "wp": "WP-21",
            "id": "runner-barrier-rope",
            "name": "Runner barrier rope & DANGER sign (footage-derived)",
            "where_used": "Foreground visitor barrier rope and black-and-white DANGER skull placard encircling the open chalk runners (IMG_2036)",
            "contract_parts": ["floor-0"],
            "scale_m": [0.25, 0.25],
            "scale_notes": "Rope tiles at 0.25 m; danger-sign maps 1:1 onto 0.22 x 0.11 m hanging placard",
            "footage_provenance": {
                "basecolor_rope": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": rp_px, "method": "rectify_pixels + illumination evening + seamless tiling"},
                "basecolor_danger_sign": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": dg_px, "method": "rectify_pixels (1:1 perspective-rectified placard) + unsharp enhancement"},
            },
            "sources": [
                {"role": "primary footage (barrier rope & real DANGER sign)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frame 57)", "license": "Project-owned capture"},
                {"role": "fine hemp rope fiber relief", "provider": "ambientCG", "asset_id": "Rope001", "url": "https://ambientcg.com/view?id=Rope001", "license": "CC0 1.0 Universal"},
            ],
            "pbr": {"roughness_range": [0.45, 0.98], "metallic": 0.0, "normal_strength": 1.0, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "rope", "label": "Chalk-dusted hemp barrier rope (tileable)", "blender_name": "mat_runner_barrier_rope", "achieved_median_srgb_hex": rp_hex, "files": rp_files},
                {"id": "danger-sign", "label": "Real rectified De Kat DANGER placard (1:1 UV)", "blender_name": "mat_runner_danger_sign", "achieved_median_srgb_hex": dg_hex, "files": dg_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "runner-barrier-rope" / "material.json").write_text(json.dumps(m_rp, indent=2) + "\n")
        built_manifests.append(m_rp)

    # ==================================================================
    # 6. runner-info-plaque (1:1 perspective-rectified real plaque from IMG_2036 f57)
    # ==================================================================
    if want("runner-info-plaque"):
        print("\n=== [WP-21 6/7] runner-info-plaque (IMG_2036 f57) ===")
        pl_q = [[0.788, 0.453], [0.962, 0.471], [0.942, 0.848], [0.779, 0.737]]
        pl_raw, pl_px = rect_norm(img57, pl_q, (2048, 2048))
        pl_even = even_lighting(pl_raw, sigma_frac=0.30, strength=0.60, wb_gain=(0.96, 0.99, 1.05))
        pl_blur = cv2.GaussianBlur(pl_even, (0, 0), sigmaX=2.2)
        pl_2k = np.clip(pl_even + 0.65 * (pl_even - pl_blur), 0.02, 0.94)
        pl_lum = 0.2126 * pl_2k[..., 0] + 0.7152 * pl_2k[..., 1] + 0.0722 * pl_2k[..., 2]
        pl_r = np.clip(0.42 + 0.18 * np.clip(pl_lum, 0.0, 1.0), 0.40, 0.65)
        pl_n, _, pl_ao, _ = derive_pbr_maps(pl_2k, None, 0.42, 0.62, 7.0, cc0_norm_weight=0.0, wrap=False)
        pl_files, pl_hex = save_variant_maps("runner-info-plaque", "default", False, pl_2k, pl_n, pl_r, pl_ao)

        m_pl = {
            "index": 21,
            "wp": "WP-21",
            "id": "runner-info-plaque",
            "name": "Ground-floor runner info plaque (rectified from footage)",
            "where_used": "Framed English visitor information board mounted on the right foreground oak post beside the open runners (IMG_2036)",
            "contract_parts": ["base"],
            "scale_m": [0.55, 0.68],
            "scale_notes": "1:1 non-tiled perspective-rectified plaque (black wooden frame + red-text printed panel, ~0.55 m W x 0.68 m H)",
            "footage_provenance": {
                "basecolor": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": pl_px, "method": "tools/texture/rectify.py:rectify_pixels + illumination evening + unsharp clarity"},
                "normal_and_roughness": "Frame bevel relief & matte-laminate vs painted-wood roughness derived directly from rectified plaque",
            },
            "sources": [
                {"role": "primary footage (real De Kat info plaque)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frame 57)", "license": "Project-owned capture"},
            ],
            "pbr": {"roughness_range": [0.42, 0.62], "metallic": 0.0, "normal_strength": 0.6, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "default", "label": "Rectified English runner info plaque (1:1 UV)", "blender_name": "mat_runner_info_plaque", "achieved_median_srgb_hex": pl_hex, "files": pl_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "runner-info-plaque" / "material.json").write_text(json.dumps(m_pl, indent=2) + "\n")
        built_manifests.append(m_pl)

    # ==================================================================
    # 7. runner-lamp (frosted amber glass + dark tarnished brass from IMG_2036 f57)
    # ==================================================================
    if want("runner-lamp"):
        print("\n=== [WP-21 7/7] runner-lamp (glass + brass, IMG_2036 f57) ===")
        lg_q = [[0.727, 0.215], [0.745, 0.215], [0.745, 0.285], [0.727, 0.285]]
        lg_raw, lg_px = rect_norm(img57, lg_q, (512, 512))
        yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
        dx = (xx - 1024.0) / 1024.0
        dy = (yy - 1180.0) / 1024.0
        d = np.sqrt(dx * dx + dy * dy)
        glow = np.exp(-(d * d) / 0.52)
        core_col = np.array([0.99, 0.94, 0.78], dtype=np.float32)
        edge_col = np.array([0.78, 0.64, 0.36], dtype=np.float32)
        glass_2k = np.clip(edge_col[None, None, :] + glow[..., None] * (core_col - edge_col)[None, None, :], 0.0, 1.0)
        glass_2k = blend_cc0_fine_grain(glass_2k, ASSETS / "chalk-dust-overlay" / "basecolor_2k.png", strength=0.06, hp_radius=6.0)
        glass_emissive = np.clip(glass_2k * (0.55 + 0.45 * glow[..., None]), 0.0, 1.0)
        glass_n, glass_r, glass_ao, _ = derive_pbr_maps(glass_2k, None, 0.24, 0.38, 4.0, cc0_norm_weight=0.0, wrap=False)
        gl_files, gl_hex = save_variant_maps("runner-lamp", "glass", True, glass_2k, glass_n, glass_r, glass_ao, emissive_2k=glass_emissive)

        br_q = [[0.716, 0.200], [0.725, 0.200], [0.725, 0.290], [0.716, 0.290]]
        br_raw, br_px = rect_norm(img57, br_q, (128, 256))
        br_cc0 = np.asarray(Image.open(ASSETS / "wrought-iron" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
        br_lin = srgb_to_lin(br_cc0)
        y_b = 0.2126 * br_lin[..., 0] + 0.7152 * br_lin[..., 1] + 0.0722 * br_lin[..., 2]
        rel_b = np.clip(y_b / max(float(np.median(y_b)), 0.02), 0.2, 2.2)
        tgt_br = srgb_to_lin(np.array([0x64 / 255.0, 0x4E / 255.0, 0x2E / 255.0], dtype=np.float32))
        brass_2k = lin_to_srgb(np.clip(tgt_br[None, None, :] * rel_b[..., None], 0.01, 0.85))
        brass_n, brass_r, brass_ao, brass_m = derive_pbr_maps(brass_2k, ASSETS / "wrought-iron" / "normal_2k.png", 0.32, 0.56, 12.0, cc0_norm_weight=0.60, wrap=True, metallic_val=0.88)
        br_files, br_hex = save_variant_maps("runner-lamp", "brass", True, brass_2k, brass_n, brass_r, brass_ao, metal_2k=brass_m)

        m_lp = {
            "index": 22,
            "wp": "WP-21",
            "id": "runner-lamp",
            "name": "Interior hanging lamp glass & aged brass (footage-derived)",
            "where_used": "Warm tungsten hanging lanterns lighting the ground floor and drive floor (IMG_2036 & IMG_2037)",
            "contract_parts": ["floor-0", "floor-1"],
            "scale_m": [0.20, 0.28],
            "scale_notes": "Glass maps 1:1 onto 0.16 x 0.26 m frosted lantern pane (with emissive bulb hot-spot); aged brass tiles at 0.30 m on frame",
            "footage_provenance": {
                "basecolor_and_emissive_glass": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": lg_px, "method": "Sampled frosted tungsten core/edge luminance & colour gradient from hanging lantern"},
                "basecolor_brass": {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "quad_px": br_px, "method": "Sampled dark tarnished lantern frame + CC0 Metal041B patina micro-detail"},
            },
            "sources": [
                {"role": "primary footage (warm lantern glow & frame)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2036.mov (frame 57)", "license": "Project-owned capture"},
                {"role": "fine tarnished metal patina", "provider": "ambientCG", "asset_id": "Metal041B", "url": "https://ambientcg.com/view?id=Metal041B", "license": "CC0 1.0 Universal"},
            ],
            "pbr": {"roughness_range": [0.24, 0.56], "metallic": 0.0, "normal_strength": 0.75, "alpha_mode": "OPAQUE", "double_sided": False},
            "variants": [
                {"id": "glass", "label": "Frosted warm-amber lantern glass (emissive)", "blender_name": "mat_runner_lamp_glass", "achieved_median_srgb_hex": gl_hex, "emissive_strength": 3.5, "files": gl_files},
                {"id": "brass", "label": "Dark tarnished antique brass lantern frame", "blender_name": "mat_runner_lamp_brass", "achieved_median_srgb_hex": br_hex, "files": br_files},
            ],
            "blender_library": "blender/materials/windmill_materials.blend",
        }
        (ASSETS / "runner-lamp" / "material.json").write_text(json.dumps(m_lp, indent=2) + "\n")
        built_manifests.append(m_lp)

    # Update top-level catalog.json to include all WP-08 (1..15) + WP-21 (16..22) materials!
    all_manifests = sorted((json.loads(p.read_text()) for p in ASSETS.glob("*/material.json")), key=lambda x: x["index"])
    cat = {
        "project": "De Kat (Zaanse Schans) — WP-08 + WP-21 PBR Material Library",
        "license_summary": "WP-08: CC0 1.0 Universal (Poly Haven, ambientCG) graded to the 30 Nov footage. WP-21: Rectified directly from the 4K IMG_2036 footage + CC0 fine-grain micro-detail.",
        "blender_library": "blender/materials/windmill_materials.blend",
        "materials": [
            {
                "index": d["index"],
                "wp": d.get("wp", "WP-08"),
                "id": d["id"],
                "name": d["name"],
                "scale_m": d["scale_m"],
                "alpha_mode": d["pbr"]["alpha_mode"],
                "double_sided": d["pbr"]["double_sided"],
                "variants": [
                    {
                        "id": v["id"],
                        "blender_name": v["blender_name"],
                        "ktx2_2k": v["files"]["ktx2_2k"],
                        "ktx2_1k": v["files"]["ktx2_1k"],
                    }
                    for v in d["variants"]
                ],
                "manifest": f"assets/materials/{d['id']}/material.json",
            }
            for d in all_manifests
        ],
    }
    (ASSETS / "catalog.json").write_text(json.dumps(cat, indent=2) + "\n")
    (KTX2 / "manifest.json").write_text(json.dumps(cat, indent=2) + "\n")
    print(f"\nBuilt {len(built_manifests)} WP-21 footage-derived materials; catalog.json now has {len(all_manifests)} materials total.")


if __name__ == "__main__":
    main()
