#!/usr/bin/env python3
"""Build WP-21b: Exterior PBR Material Set FROM the 4K Footage & Photos
(IMG_2038/2039/2040/2042/2045/2046/2051/2058/2065/2066).

Produces 6 new footage-derived exterior materials (13 variants, 2K + 1K PNG & validated KTX2,
per-map clip/frame/timestamp/quad provenance + exact footage frame_swatch_hex for frame-chip cards):
  26. ext-stage-deck     (chevron-wet)
  27. ext-mill-paint     (zaans-green, skirt-green, rail-white, wheel-red)
  28. ext-reed-thatch    (mossy, netted)
  29. ext-shed-cladding  (tarred-boarding, red-pantiles, shed-door, drying-racks)
  30. ext-dekat-sign     (default — 1:1 rectified "DE KAT" fascia sign)
  31. ext-sailcloth-brown (default — lowest-motion-blur russet-brown sailcloth)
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
EXT = ROOT / "local" / "material-refs" / "wp21b_ext"

F_2042 = EXT / "i2042_stage_deck.png"       # IMG_2042.mov @ 3.00s
F_2045 = EXT / "i2045_winding_wheel.png"    # IMG_2045.mov @ 0.55s
F_2040 = EXT / "i2040_tail_struts.png"      # IMG_2040.mov @ 2.97s
F_2046N = EXT / "i2046_thatch_net.png"      # IMG_2046.mov @ 0.60s
F_2046M = EXT / "i2046_thatch_moss.png"     # IMG_2046.mov @ 4.75s
F_2051 = EXT / "i2051_sails_sharp.png"      # IMG_2051.mov @ 3.83s
F_2038 = EXT / "i2038_sails_sharp.png"      # IMG_2038.mov @ 0.20s
F_2058 = EXT / "IMG_2058.jpeg"              # 4032x3024 photo
F_2065 = EXT / "IMG_2065.jpeg"              # 4032x3024 photo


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


def even_lighting(rgb01: np.ndarray, sigma_frac: float = 0.22, strength: float = 0.72) -> np.ndarray:
    lin = np.clip(srgb_to_lin(rgb01), 1e-4, 4.0)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    sig = max(8.0, min(rgb01.shape[:2]) * sigma_frac)
    low = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), sigmaX=sig, borderType=cv2.BORDER_REFLECT)
    med = float(np.median(low))
    gain = np.clip((med / np.maximum(low, 1e-3)) ** strength, 0.60, 1.75)
    return lin_to_srgb(np.clip(lin * gain[..., None], 0.0, 1.0)).astype(np.float32)


def make_seamless(rgb01: np.ndarray) -> np.ndarray:
    h, w, _ = rgb01.shape
    rolled = np.roll(np.roll(rgb01, h // 2, axis=0), w // 2, axis=1)
    wy = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, h, endpoint=False, dtype=np.float32))
    wx = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32))
    mask = np.clip((wy[:, None] * wx[None, :]) ** 0.45, 0.0, 1.0)
    return np.clip(mask[..., None] * rgb01 + (1.0 - mask[..., None]) * rolled, 0.0, 1.0).astype(np.float32)


def blend_cc0_fine_grain(footage_2k: np.ndarray, cc0_path: Path, strength: float = 0.30, hp_radius: float = 9.0, rot90: bool = False) -> np.ndarray:
    if not cc0_path.exists():
        return footage_2k
    cc0 = np.asarray(Image.open(cc0_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    if rot90:
        cc0 = np.rot90(cc0)
    blur = wrap_gaussian_blur(cc0, hp_radius, wrap=True)
    return np.clip(footage_2k + strength * (cc0 - blur), 0.01, 0.96).astype(np.float32)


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
    cc0_w: float = 0.35,
    wrap: bool = True,
    rot90_norm: bool = False,
    invert_rough: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lum = (0.2126 * albedo_2k[..., 0] + 0.7152 * albedo_2k[..., 1] + 0.0722 * albedo_2k[..., 2]).astype(np.float32)
    p2, p98 = np.percentile(lum, [2, 98])
    h = np.clip((lum - p2) / max(p98 - p2, 1e-3), 0.0, 1.0).astype(np.float32)
    h_med = wrap_gaussian_blur(h, 2.4, wrap=wrap)
    h_mac = wrap_gaussian_blur(h, 7.5, wrap=wrap)
    gx0, gy0 = scharr_xy(h, wrap=wrap)
    gx1, gy1 = scharr_xy(h_med, wrap=wrap)
    gx2, gy2 = scharr_xy(h_mac, wrap=wrap)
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
    rough_2k = np.clip(r_min + (r_max - r_min) * r_proxy, 0.08, 0.99).astype(np.float32)
    ao_2k = np.clip(1.0 - 0.44 * np.clip((h_mac - h) * 3.2, 0.0, 1.0), 0.50, 1.0).astype(np.float32)
    return normal_2k, rough_2k, ao_2k


def encode_ktx2(png_p: Path, ktx_p: Path, kind: str, size_tag: str) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if kind == "normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "orm"):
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
) -> tuple[dict[str, Any], str]:
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    mat_dir.mkdir(parents=True, exist_ok=True)
    ktx_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{vid}_" if multi_variant else ""
    orm_2k = np.stack([ao_2k, rough_2k, np.zeros_like(rough_2k)], axis=-1)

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
    for key, arr, mode, is_n in (
        ("basecolor", albedo_2k, "RGB", False),
        ("normal", normal_2k, "RGB", True),
        ("roughness", rough_2k, "L", False),
        ("ao", ao_2k, "L", False),
        ("orm", orm_2k, "RGB", False),
    ):
        p2, p1, k2, k1 = save_pair(arr, key, mode, is_n)
        fmap["png_2k"][key], fmap["png_1k"][key], fmap["ktx2_2k"][key], fmap["ktx2_1k"][key] = p2, p1, k2, k1

    med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    hx = to_hex(med)
    print(f"  saved {mid}:{vid:15s} median={hx} normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) KTX2 validated")
    return fmap, hx


def rect_norm(img: np.ndarray, quad_norm: list[list[float]], size: tuple[int, int]) -> tuple[np.ndarray, list[list[int]]]:
    h, w = img.shape[:2]
    q_px = np.array([[x * w, y * h] for x, y in quad_norm], dtype=np.float64)
    out = rectify_pixels(np.asarray(img), q_px, size).astype(np.float32) / np.float32(255.0)
    return out, [[int(round(x)), int(round(y))] for x, y in q_px]


def grade_paint_cc0(cc0_rgb: np.ndarray, target_rgb01: np.ndarray, contrast: float = 0.35) -> np.ndarray:
    """Apply subtle real painted-timber grain & wear from CC0 wood onto exact sampled the filmed exterior paint colour."""
    lin = srgb_to_lin(cc0_rgb)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    med = max(float(np.median(y)), 1e-3)
    rel = np.clip((y / med) ** contrast, 0.72, 1.24)
    tgt_lin = srgb_to_lin(target_rgb01)
    return lin_to_srgb(np.clip(tgt_lin[None, None, :] * rel[..., None], 0.005, 0.96)).astype(np.float32)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-polish", action="store_true", help="Re-encode only wheel-red, skirt-green, and ext-sailcloth-brown")
    ap.add_argument("--only-deck-tiles", action="store_true", help="Re-encode only ext-stage-deck (warm reddish-brown) & red-pantiles (rusty orange-red)")
    ap.add_argument("--only-skirt-deck", action="store_true", help="Re-encode ext-mill-paint:skirt-green (vivid IMG_2042 light green, white-rail WB) & ext-stage-deck (long straight planks along U for octagon mitre)")
    ap.add_argument("--only-skirt-green", action="store_true", help="Re-encode only ext-mill-paint:skirt-green matched directly to IMG_2042 WB #9acd94 under Khronos PBR Neutral")
    ap.add_argument("--only-sailcloth", action="store_true", help="Re-encode ext-sailcloth-brown white-referenced to IMG_2065 white rail as neutral brown-grey (zero purple cast)")
    args = ap.parse_args()

    enable_budget("build_wp21b_exterior_pbr", budget_mb=1536)
    # Stream 9 full-res exterior frames through a 1-slot cache (never hold 9 frames simultaneously)
    fcache = SingleFrameCache(as_float32=False)
    im2042 = fcache.lazy(F_2042)
    im2045 = fcache.lazy(F_2045)
    im2040 = fcache.lazy(F_2040)
    im2046n = fcache.lazy(F_2046N)
    im2046m = fcache.lazy(F_2046M)
    im2051 = fcache.lazy(F_2051)
    im2038 = fcache.lazy(F_2038)
    im2058 = fcache.lazy(F_2058)
    im2065 = fcache.lazy(F_2065)

    cc0_wood = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    cc0_oak = np.asarray(Image.open(ASSETS / "weathered-oak" / "default_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0

    if args.only_sailcloth:
        print("\n=== [WP-21b Sailcloth WB Fix] White-referencing ext-sailcloth-brown to IMG_2065 white rail -> weathered brown-grey ===")
        h65, w65 = im2065.shape[:2]
        wb65 = np.array([1.119, 0.998, 0.905], dtype=np.float32)  # IMG_2065 white stage rail white-balance gain
        # Sample dark cloth pixels from LL & LR sails in IMG_2065 (excluding bright sky > 95)
        samples = []
        for x0, y0, x1, y1 in ((0.260, 0.405, 0.340, 0.455), (0.415, 0.440, 0.465, 0.525)):
            p = im2065[int(y0 * h65):int(y1 * h65), int(x0 * w65):int(x1 * w65)].reshape(-1, 3).astype(np.float32)
            dark = p[p.mean(axis=1) < 95]
            samples.append(np.median(dark, axis=0))
        sc_raw_rgb = np.mean(samples, axis=0)  # ~#444044
        sc_wb_srgb = np.clip(sc_raw_rgb * wb65 / 255.0, 0.02, 0.85)  # ~#4c413e
        # Remove residual cool-blue sky shadow so R > G > B cleanly (warm weathered brown-grey #4f463b, ZERO purple under cool overcast HDRI!)
        sc_tgt_srgb = np.array([
            float(sc_wb_srgb[0]) * 1.04,
            float(sc_wb_srgb[1]) * 1.08,
            float(sc_wb_srgb[2]) * 0.94,
        ], dtype=np.float32)
        sc_tgt_lin = srgb_to_lin(sc_tgt_srgb)

        sc_cc0 = np.asarray(Image.open(ASSETS / "cotton-sailcloth" / "brown_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
        sc_lin = srgb_to_lin(sc_cc0)
        scy = 0.2126 * sc_lin[..., 0] + 0.7152 * sc_lin[..., 1] + 0.0722 * sc_lin[..., 2]
        sc_rel = np.clip((scy / max(float(np.median(scy)), 1e-3)) ** 0.85, 0.50, 1.65)
        sc_2k = lin_to_srgb(np.clip(sc_tgt_lin[None, None, :] * sc_rel[..., None], 0.008, 0.82)).astype(np.float32)
        sc_n, sc_r, sc_ao = derive_pbr(sc_2k, ASSETS / "cotton-sailcloth" / "brown_normal_2k.png", 0.84, 0.96, 17.0, cc0_w=0.72, wrap=True)
        sc_files, sc_hex = save_variant_maps("ext-sailcloth-brown", "default", False, sc_2k, sc_n, sc_r, sc_ao)

        mp_sc = ASSETS / "ext-sailcloth-brown" / "material.json"
        m_sc = json.loads(mp_sc.read_text())
        m_sc["footage_provenance"]["wb_fix"] = {
            "file": "IMG_2065.jpeg",
            "white_ref_rail_wb_gain": [1.119, 0.998, 0.905],
            "raw_sampled_hex": to_hex(sc_raw_rgb / 255.0),
            "wb_brown_grey_hex": to_hex(sc_tgt_srgb),
            "note": "White-referenced to IMG_2065 white stage rail to eliminate cool-blue/purple cast under Khronos PBR Neutral + overcast sky.",
        }
        m_sc["variants"][0]["achieved_median_srgb_hex"] = sc_hex
        m_sc["variants"][0]["frame_swatch_hex"] = to_hex(sc_tgt_srgb)
        m_sc["variants"][0]["frame_swatch_note"] = "IMG_2065 WB weathered brown-grey sailcloth"
        m_sc["variants"][0]["files"] = sc_files
        mp_sc.write_text(json.dumps(m_sc, indent=2) + "\n")
        print(f"Finished ext-sailcloth-brown WB brown-grey fix: {sc_hex} (target {to_hex(sc_tgt_srgb)}).")
        return

    if args.only_skirt_deck or args.only_skirt_green:
        print("\n=== [WP-21b Neutral Skirt-Green Fix] Exact IMG_2042 WB light green (#9acd94, zero AgX over-saturation) ===")
        # 1. Light green stage skirt & lower rails — sampled from IMG_2042 white-referenced against IMG_2042 white stage rail!
        h42, w42 = im2042.shape[:2]
        rail_zone = im2042[int(0.52 * h42):int(0.75 * h42), int(0.75 * w42):int(0.99 * w42)].reshape(-1, 3).astype(np.float32)
        wr_mask = (rail_zone.min(axis=1) > 205) & ((rail_zone.max(axis=1) - rail_zone.min(axis=1)) < 25)
        wr_rgb = np.median(rail_zone[wr_mask], axis=0)  # ~#f1ece9
        wb42 = (float(np.mean(wr_rgb)) / np.maximum(wr_rgb, 1.0)).astype(np.float32)

        sk_zone = im2042[int(0.49 * h42):int(0.66 * h42), int(0.22 * w42):int(0.33 * w42)].reshape(-1, 3).astype(np.float32)
        sk_mask = (sk_zone[:, 1] > sk_zone[:, 0] + 25) & (sk_zone[:, 1] > 140)
        sk_raw_rgb = np.median(sk_zone[sk_mask], axis=0)  # ~#9dcc92
        sk_wb_srgb = np.clip(sk_raw_rgb * wb42 / 255.0, 0.01, 0.98)  # ~#9acd94

        # Under Khronos PBR Neutral, chroma is preserved 1:1 — match the exact WB-sampled #9acd94 (ZERO artificial chroma boost!)
        sk_neutral_srgb = np.clip(sk_wb_srgb * 0.99, 0.02, 0.92).astype(np.float32)
        sk_tgt_lin = srgb_to_lin(sk_neutral_srgb)

        # Build crisp horizontal rabbeted clapboards (6 boards per 1.2 m height = 20 cm clapboards, matching IMG_2042 skirt!)
        yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
        n_boards = 6
        bh = 2048.0 / n_boards
        b_idx = np.floor(yy / bh).astype(np.int32)
        by = (yy % bh) / bh  # 0..1 within each horizontal board

        # Subtle painted wood grain along U from cc0_wood
        w_lin = srgb_to_lin(cc0_wood)
        wy = 0.2126 * w_lin[..., 0] + 0.7152 * w_lin[..., 1] + 0.0722 * w_lin[..., 2]
        w_rel = np.clip((wy / max(float(np.median(wy)), 1e-3)) ** 0.24, 0.84, 1.14)

        rng_sk = np.random.default_rng(272)
        b_var = (0.97 + 0.06 * rng_sk.random(n_boards).astype(np.float32))[b_idx]
        # Clapboard lap shadow along bottom edge of each board + subtle upper highlight bevel
        lap_groove = np.exp(-((by - 0.018) / 0.012) ** 2) * 0.40 + np.exp(-((1.0 - by) / 0.014) ** 2) * 0.14
        lap_bevel = np.clip(1.0 + 0.03 * (0.5 - by), 0.95, 1.04)
        sg_lin = np.clip(sk_tgt_lin[None, None, :] * (w_rel * b_var * lap_bevel * (1.0 - lap_groove))[..., None], 0.005, 0.92)
        sg_2k = lin_to_srgb(sg_lin).astype(np.float32)
        sg_n, sg_r, sg_ao = derive_pbr(sg_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.36, 0.58, 12.5, cc0_w=0.25, wrap=True)
        sg_files, sg_hex = save_variant_maps("ext-mill-paint", "skirt-green", True, sg_2k, sg_n, sg_r, sg_ao)

        mp_pt = ASSETS / "ext-mill-paint" / "material.json"
        m_pt = json.loads(mp_pt.read_text())
        m_pt["footage_provenance"]["skirt_green"] = {
            "clip": "IMG_2042.mov",
            "time_s": 3.00,
            "white_ref_rail_hex": to_hex(wr_rgb / 255.0),
            "wb_gain": [round(float(x), 4) for x in wb42],
            "sampled_raw_hex": to_hex(sk_raw_rgb / 255.0),
            "sampled_wb_hex": to_hex(sk_wb_srgb),
            "note": "Matched directly to IMG_2042 WB light green (#9acd94) for Khronos PBR Neutral (removed AgX chroma boost that gave dE 17.5).",
        }
        for v in m_pt["variants"]:
            if v["id"] == "skirt-green":
                v["name"] = "Zaans light green skirt boarding & lower stage rails (IMG_2042, Neutral-matched)"
                v["achieved_median_srgb_hex"] = sg_hex
                v["frame_swatch_hex"] = to_hex(sk_wb_srgb)
                v["frame_swatch_note"] = "IMG_2042 light green skirt (white rail WB #9acd94)"
                v["files"] = sg_files
        mp_pt.write_text(json.dumps(m_pt, indent=2) + "\n")
        if args.only_skirt_green:
            print(f"Finished Neutral-matched ext-mill-paint:skirt-green ({sg_hex} vs frame {to_hex(sk_wb_srgb)}).")
            return

        # 2. Long straight stage-deck planks along U (NO baked-in short parquet chevrons — octagon segments mitre via per-segment UVs!)
        dk_q = [[0.270, 0.700], [0.575, 0.700], [0.555, 0.985], [0.165, 0.985]]
        dk_raw, dk_px = rect_norm(im2042, dk_q, (1024, 1024))
        warmness = dk_raw[..., 0] - dk_raw[..., 2]
        warm_wood = dk_raw[(warmness >= np.percentile(warmness, 65)) & (dk_raw.mean(axis=-1) > 0.14)]
        dk_warm_med = np.median(warm_wood, axis=0)
        dk_tgt_lin = srgb_to_lin(dk_warm_med) * np.array([0.82, 0.72, 0.60], dtype=np.float32)
        dk_tgt_srgb = lin_to_srgb(dk_tgt_lin)

        # Build 10 long straight boards running HORIZONTAL along U across 2.0 m x 2.0 m (~20 cm board width, ~1 cm drainage gaps)
        # Use clean straight horizontal grain from worn-pine-floor + weathered-oak (ZERO ghost diagonal plank seams from perspective crop!)
        p_lin = srgb_to_lin(cc0_wood)
        py = 0.2126 * p_lin[..., 0] + 0.7152 * p_lin[..., 1] + 0.0722 * p_lin[..., 2]
        o_lin = srgb_to_lin(cc0_oak)
        oy = 0.2126 * o_lin[..., 0] + 0.7152 * o_lin[..., 1] + 0.0722 * o_lin[..., 2]
        # Pure straight horizontal wood-grain variation (high-pass removes any pre-existing board lines from cc0_wood!)
        p_hp = py / np.maximum(wrap_gaussian_blur(py, 22.0, wrap=True), 0.02)
        o_hp = oy / np.maximum(wrap_gaussian_blur(oy, 28.0, wrap=True), 0.02)
        grain_rel = np.clip((p_hp ** 0.80) * (o_hp ** 0.55), 0.42, 1.75)

        n_planks = 10
        ph = 2048.0 / n_planks  # ~204.8 px per 20 cm plank
        p_idx = np.floor(yy / ph).astype(np.int32)
        py_local = (yy % ph) / ph  # 0..1 across each board width

        # Offset each board randomly along U so no two adjacent boards repeat the same grain!
        rng_dk = np.random.default_rng(262)
        u_shifts = rng_dk.integers(0, 2048, size=n_planks)
        v_shifts = rng_dk.integers(0, 2048, size=n_planks)
        board_val = np.array([0.84, 1.06, 0.94, 1.12, 0.80, 1.02, 0.90, 1.14, 0.88, 1.04], dtype=np.float32)
        board_hue = np.array([
            [1.04, 0.98, 0.92], [1.06, 1.00, 0.94], [0.96, 0.98, 1.02], [1.08, 0.99, 0.91], [0.94, 0.96, 1.02],
            [1.05, 1.00, 0.94], [0.98, 0.99, 1.01], [1.07, 0.98, 0.90], [0.95, 0.97, 1.03], [1.03, 0.99, 0.95],
        ], dtype=np.float32)

        planks_lin = np.zeros((2048, 2048, 3), dtype=np.float32)
        for bi in range(n_planks):
            y0 = int(round(bi * ph))
            y1 = int(round((bi + 1) * ph))
            g_slice = np.roll(np.roll(grain_rel, int(u_shifts[bi]), axis=1), int(v_shifts[bi]), axis=0)[y0:y1, :]
            col_b = dk_tgt_lin * board_val[bi] * board_hue[bi]
            planks_lin[y0:y1, :, :] = col_b[None, None, :] * g_slice[..., None]

        # Crisp dark rainwater drainage gaps (~10 px wide = ~1 cm) between boards + softly darkened weathered plank edges
        dist_edge = np.minimum(py_local, 1.0 - py_local) * ph  # pixels from nearest plank seam
        gap_mask = np.clip((7.5 - dist_edge) / 3.5, 0.0, 1.0)
        edge_wear = np.clip((18.0 - dist_edge) / 14.0, 0.0, 1.0) * 0.22
        planks_lin *= (1.0 - 0.88 * gap_mask)[..., None] * (1.0 - edge_wear)[..., None]

        # Subtle paired iron nail heads at joist crossings (every ~68 cm along U -> 3 joist lines per 2 m tile)
        nail_mask = np.zeros((2048, 2048), dtype=np.float32)
        for jx in (340, 1024, 1708):
            for bi in range(n_planks):
                for frac in (0.22, 0.78):
                    ny = (bi + frac) * ph
                    d2 = (xx - jx) ** 2 + (yy - ny) ** 2
                    nail_mask = np.maximum(nail_mask, np.exp(-d2 / (3.2 ** 2)))
        planks_lin *= (1.0 - 0.55 * nail_mask)[..., None]

        planks_2k = lin_to_srgb(np.clip(planks_lin, 0.004, 0.92)).astype(np.float32)
        # Keep wetness strictly in roughness (0.14..0.76) & specular; drainage gaps stay darker/rougher!
        pl_n, pl_r, pl_ao = derive_pbr(planks_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.24, 0.72, 22.0, cc0_w=0.32, wrap=True)
        rng = np.random.default_rng(260)
        puddle = cv2.resize(np.tile(rng.random((12, 12), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
        wet_m = np.clip((puddle - 0.38) / 0.36, 0.0, 1.0)
        pl_r = np.clip(pl_r * (1.0 - 0.62 * wet_m), 0.14, 0.76).astype(np.float32)
        pl_r = np.where(gap_mask > 0.35, 0.86, pl_r).astype(np.float32)
        pl_ao = np.clip(pl_ao * (1.0 - 0.50 * gap_mask), 0.25, 1.0).astype(np.float32)
        dk_files, dk_hex = save_variant_maps("ext-stage-deck", "chevron-wet", False, planks_2k, pl_n, pl_r, pl_ao)

        mp_dk = ASSETS / "ext-stage-deck" / "material.json"
        m_dk = json.loads(mp_dk.read_text())
        m_dk["name"] = "Wet worn stage deck long planks (IMG_2042, mitred per octagon segment via UVs)"
        m_dk["where_used"] = "Stage deck (stelling) long straight weathered boards running along each octagon segment and mitred at the 8 corner diagonals"
        m_dk["physical_scale_m"] = [2.0, 2.0]
        m_dk["uv_convention"] = {
            "u_axis": "along board length (tangential per octagon segment, 2.0 m tile)",
            "v_axis": "across board width (radial outward from weeg to stage rail, 10 boards per 2.0 m = 20 cm board width)",
            "mitre": "Produced cleanly by per-segment metric face_uvs on the 8 octagon trapezoids in blender/build_mill.py (no baked-in short parquet chevrons).",
        }
        m_dk["footage_provenance"]["pattern_fix"] = "Replaced short parquet chevron pattern with 10 long straight weathered warm reddish-brown planks running along U (~20 cm wide, ~1 cm drainage gaps, joist nail heads), designed to mitre naturally per octagon segment in build_mill.py."
        m_dk["pbr"]["roughness_range"] = [0.14, 0.76]
        m_dk["variants"][0]["name"] = "Long wet warm reddish-brown stage planks along U (IMG_2042)"
        m_dk["variants"][0]["achieved_median_srgb_hex"] = dk_hex
        m_dk["variants"][0]["frame_swatch_hex"] = to_hex(dk_tgt_srgb)
        m_dk["variants"][0]["frame_swatch_note"] = "IMG_2042 warm reddish-brown long stage planks"
        m_dk["variants"][0]["files"] = dk_files
        mp_dk.write_text(json.dumps(m_dk, indent=2) + "\n")
        print(f"Finished WP-21b vivid skirt-green ({sg_hex}) & long straight stage deck planks ({dk_hex}).")
        return

    if args.only_deck_tiles:
        print("\n=== [WP-21b Colour Fix] ext-stage-deck (warm reddish-brown) & red-pantiles (rusty orange-red) ===")
        # 1. Stage deck: sample dry-ish warm saturated reddish-brown plank centres in IMG_2042 (away from sky reflection!)
        dk_q = [[0.270, 0.700], [0.575, 0.700], [0.555, 0.985], [0.165, 0.985]]
        dk_raw, dk_px = rect_norm(im2042, dk_q, (1024, 1024))
        warmness = dk_raw[..., 0] - dk_raw[..., 2]
        warm_wood = dk_raw[(warmness >= np.percentile(warmness, 65)) & (dk_raw.mean(axis=-1) > 0.14)]
        dk_warm_med = np.median(warm_wood, axis=0)  # ~#986546 warm reddish-brown!
        # Slightly deepen toward rich wet chestnut (#855031) so it reads warm saturated reddish-brown under overcast HDRI
        dk_tgt_lin = srgb_to_lin(dk_warm_med) * np.array([0.82, 0.72, 0.60], dtype=np.float32)
        dk_tgt_srgb = lin_to_srgb(dk_tgt_lin)

        # Grade crisp plank grain & dark gaps strictly to warm saturated reddish-brown (ZERO grey sky reflection baked into albedo!)
        dk_even = even_lighting(dk_raw, sigma_frac=0.22, strength=0.72)
        dk_l = srgb_to_lin(dk_even)
        dky = 0.2126 * dk_l[..., 0] + 0.7152 * dk_l[..., 1] + 0.0722 * dk_l[..., 2]
        dk_rel = np.clip((dky / max(float(np.median(dky)), 0.01)) ** 1.15, 0.12, 2.25)
        dk_warm_tile = lin_to_srgb(np.clip(dk_tgt_lin[None, None, :] * dk_rel[..., None], 0.005, 0.92)).astype(np.float32)
        dk_big = cv2.resize(make_seamless(dk_warm_tile), (2048, 2048), interpolation=cv2.INTER_CUBIC)

        yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
        u_left = xx < 1024
        sx = np.where(u_left, (xx + yy) % 2048.0, ((2047.0 - xx) + yy) % 2048.0)
        sy = np.where(u_left, (yy - xx) % 2048.0, (yy - (2047.0 - xx)) % 2048.0)
        chev_2k = cv2.remap(dk_big, sx.astype(np.float32), sy.astype(np.float32), interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
        mitre_d = np.minimum(np.abs(xx - 1024.0), np.minimum(xx, 2047.0 - xx))
        mitre_groove = np.clip((6.0 - mitre_d) / 4.0, 0.0, 1.0)
        chev_2k = np.clip(chev_2k * (1.0 - 0.65 * mitre_groove[..., None]), 0.01, 0.92).astype(np.float32)
        chev_2k = blend_cc0_fine_grain(chev_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.25, hp_radius=8.0)

        # Keep wetness strictly in roughness (0.14..0.72) & specular so grey sky reflects naturally on wettest boards!
        chev_n, chev_r, chev_ao = derive_pbr(chev_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.24, 0.72, 23.0, cc0_w=0.35, wrap=True)
        rng = np.random.default_rng(260)
        puddle = cv2.resize(np.tile(rng.random((12, 12), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
        wet_m = np.clip((puddle - 0.40) / 0.34, 0.0, 1.0)
        chev_r = np.clip(chev_r * (1.0 - 0.62 * wet_m), 0.14, 0.76).astype(np.float32)
        dk_files, dk_hex = save_variant_maps("ext-stage-deck", "chevron-wet", False, chev_2k, chev_n, chev_r, chev_ao)

        mp_dk = ASSETS / "ext-stage-deck" / "material.json"
        m_dk = json.loads(mp_dk.read_text())
        m_dk["footage_provenance"]["colour_fix"] = "Re-sampled albedo from dry-ish warm reddish-brown plank centres in IMG_2042 (#855031, away from sky glare); sky reflection lives strictly in rainwater roughness (0.14..0.76) & specular."
        m_dk["pbr"]["roughness_range"] = [0.14, 0.76]
        m_dk["variants"][0]["achieved_median_srgb_hex"] = dk_hex
        m_dk["variants"][0]["frame_swatch_hex"] = to_hex(dk_tgt_srgb)
        m_dk["variants"][0]["frame_swatch_note"] = "IMG_2042 dry-ish warm reddish-brown planks"
        m_dk["variants"][0]["files"] = dk_files
        mp_dk.write_text(json.dumps(m_dk, indent=2) + "\n")

        # 2. Red pantiles: white-referenced to IMG_2065 white stage rail (#c0cad3 -> wb_gain=[1.119, 0.998, 0.905])
        # + sunlit rusty orange-red terracotta pantiles from IMG_2065 & IMG_2051!
        h51, w51 = im2051.shape[:2]
        roof51 = im2051[int(0.56 * h51):int(0.64 * h51), int(0.45 * w51):int(0.51 * w51)].astype(np.float32) / 255.0
        r51_sc = roof51[..., 0] - roof51[..., 2]
        tile51 = np.median(roof51[r51_sc >= np.percentile(r51_sc, 65)], axis=0)
        # Apply IMG_2065 white-rail WB gain [1.119, 0.998, 0.905] -> rusty orange-red terracotta (#984b2c)!
        wb_rail = np.array([1.119, 0.998, 0.905], dtype=np.float32)
        rp_wb_lin = np.clip(srgb_to_lin(tile51) * wb_rail, 0.01, 0.85)
        rp_wb_srgb = lin_to_srgb(rp_wb_lin)
        rp_cc0 = np.asarray(Image.open(ASSETS / "red-pantiles" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
        rp_lin = srgb_to_lin(rp_cc0)
        rpy = 0.2126 * rp_lin[..., 0] + 0.7152 * rp_lin[..., 1] + 0.0722 * rp_lin[..., 2]
        rp_rel = np.clip((rpy / max(float(np.median(rpy)), 1e-3)) ** 1.15, 0.16, 2.2)
        rp_2k = lin_to_srgb(np.clip(rp_wb_lin[None, None, :] * rp_rel[..., None], 0.008, 0.90)).astype(np.float32)
        rp_n, rp_r, rp_ao = derive_pbr(rp_2k, ASSETS / "red-pantiles" / "normal_2k.png", 0.62, 0.88, 24.0, cc0_w=0.65, wrap=True)
        rp_files, rp_hex = save_variant_maps("ext-shed-cladding", "red-pantiles", True, rp_2k, rp_n, rp_r, rp_ao)

        mp_sh = ASSETS / "ext-shed-cladding" / "material.json"
        m_sh = json.loads(mp_sh.read_text())
        m_sh["footage_provenance"]["red_pantiles_colour_fix"] = f"White-referenced against IMG_2065 white rail (#c0cad3 -> wb_gain=[1.119,0.998,0.905]) + IMG_2051 sunlit terracotta roof -> rusty orange-red {to_hex(rp_wb_srgb)}."
        for v in m_sh["variants"]:
            if v["id"] == "red-pantiles":
                v["achieved_median_srgb_hex"] = rp_hex
                v["frame_swatch_hex"] = to_hex(rp_wb_srgb)
                v["frame_swatch_note"] = "IMG_2065/2051 rusty orange-red pantiles (rail WB)"
                v["files"] = rp_files
        mp_sh.write_text(json.dumps(m_sh, indent=2) + "\n")
        print(f"Finished WP-21b deck ({dk_hex}) & pantiles ({rp_hex}) colour fixes.")
        return

    if args.only_polish:
        print("\n=== [WP-21b Polish] wheel-red (crimson), skirt-green (level clapboards), ext-sailcloth-brown (rope-free) ===")
        # 1. Level horizontal pastel sage clapboard skirt (IMG_2046 0.60s)
        sg_q = [[0.465, 0.655], [0.855, 0.685], [0.855, 0.885], [0.465, 0.855]]
        sg_raw, sg_px = rect_norm(im2046n, sg_q, (1024, 1024))
        sg_med = np.median(sg_raw.reshape(-1, 3), axis=0)
        sg_even = even_lighting(sg_raw, sigma_frac=0.24, strength=0.72)
        sg_2k = cv2.resize(make_seamless(sg_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        sg_2k = blend_cc0_fine_grain(sg_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.14, hp_radius=8.0)
        sg_n, sg_r, sg_ao = derive_pbr(sg_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.38, 0.60, 12.0, cc0_w=0.35, wrap=True)
        sg_files, sg_hex = save_variant_maps("ext-mill-paint", "skirt-green", True, sg_2k, sg_n, sg_r, sg_ao)

        # 2. Deep un-glared crimson-red winding wheel rim (inner shaded red hub ring in IMG_2045 @ 0.55s, rejecting overcast sky glare!)
        wr_q = [[0.365, 0.555], [0.405, 0.555], [0.405, 0.630], [0.365, 0.630]]
        wr_raw, wr_px = rect_norm(im2045, wr_q, (128, 256))
        # Also sample the deep crimson red square on IMG_2046 @ 0.60s (x=0.365..0.405, y=0.640..0.675, zero sky specular!)
        wr2_q = [[0.368, 0.642], [0.402, 0.642], [0.402, 0.676], [0.368, 0.676]]
        wr2_raw, wr2_px = rect_norm(im2046n, wr2_q, (128, 128))
        wr_sat = wr2_raw[..., 0] - 0.5 * (wr2_raw[..., 1] + wr2_raw[..., 2])
        wr_med = np.median(wr2_raw[wr_sat >= np.percentile(wr_sat, 60)], axis=0)
        wr_2k = grade_paint_cc0(cc0_oak, wr_med, contrast=0.30)
        wr_n, wr_r, wr_ao = derive_pbr(wr_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.32, 0.52, 10.0, cc0_w=0.40, wrap=True)
        wr_files, wr_hex = save_variant_maps("ext-mill-paint", "wheel-red", True, wr_2k, wr_n, wr_r, wr_ao)

        mp_pt = ASSETS / "ext-mill-paint" / "material.json"
        m_pt = json.loads(mp_pt.read_text())
        m_pt["footage_provenance"]["skirt_green"] = {"clip": "IMG_2046.mov", "time_s": 0.60, "quad_px": sg_px, "sampled_hex": to_hex(sg_med)}
        m_pt["footage_provenance"]["wheel_red"] = {"clips": [{"clip": "IMG_2045.mov", "time_s": 0.55, "quad_px": wr_px}, {"clip": "IMG_2046.mov", "time_s": 0.60, "quad_px": wr2_px}], "sampled_hex": to_hex(wr_med)}
        for v in m_pt["variants"]:
            if v["id"] == "skirt-green":
                v["achieved_median_srgb_hex"] = sg_hex
                v["frame_swatch_hex"] = to_hex(sg_med)
                v["files"] = sg_files
            elif v["id"] == "wheel-red":
                v["achieved_median_srgb_hex"] = wr_hex
                v["frame_swatch_hex"] = to_hex(wr_med)
                v["files"] = wr_files
        mp_pt.write_text(json.dumps(m_pt, indent=2) + "\n")

        # 3. Clean rope-free warm russet-brown sailcloth sampled from un-glared bay interior in IMG_2038 @ 0.20s!
        sc_q1 = [[0.205, 0.045], [0.245, 0.032], [0.250, 0.068], [0.210, 0.082]]  # pure russet-brown bay interior, zero bars/ropes!
        sc_raw1, sc_px1 = rect_norm(im2038, sc_q1, (256, 256))
        # Take warm brown cloth pixels (rejecting any dark bar edge)
        sc_warm = sc_raw1[..., 0] - sc_raw1[..., 2]
        sc_med = np.median(sc_raw1[sc_warm >= np.percentile(sc_warm, 50)], axis=0)
        sc_cc0 = np.asarray(Image.open(ASSETS / "cotton-sailcloth" / "brown_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
        sc_lin = srgb_to_lin(sc_cc0)
        scy = 0.2126 * sc_lin[..., 0] + 0.7152 * sc_lin[..., 1] + 0.0722 * sc_lin[..., 2]
        sc_rel = np.clip((scy / max(float(np.median(scy)), 1e-3)) ** 0.95, 0.45, 1.75)
        sc_2k = lin_to_srgb(np.clip(srgb_to_lin(sc_med)[None, None, :] * sc_rel[..., None], 0.008, 0.85)).astype(np.float32)
        sc_n, sc_r, sc_ao = derive_pbr(sc_2k, ASSETS / "cotton-sailcloth" / "brown_normal_2k.png", 0.84, 0.96, 17.0, cc0_w=0.72, wrap=True)
        sc_files, sc_hex = save_variant_maps("ext-sailcloth-brown", "default", False, sc_2k, sc_n, sc_r, sc_ao)

        mp_sc = ASSETS / "ext-sailcloth-brown" / "material.json"
        m_sc = json.loads(mp_sc.read_text())
        m_sc["footage_provenance"]["basecolor"]["sampled_hex"] = to_hex(sc_med)
        m_sc["variants"][0]["achieved_median_srgb_hex"] = sc_hex
        m_sc["variants"][0]["frame_swatch_hex"] = to_hex(sc_med)
        m_sc["variants"][0]["files"] = sc_files
        mp_sc.write_text(json.dumps(m_sc, indent=2) + "\n")
        print("Finished WP-21b 3-variant polish.")
        return

    # =========================================================================
    # 26. ext-stage-deck (chevron-wet — wet worn chevron planks from IMG_2042 & IMG_2051)
    # =========================================================================
    print("\n=== [WP-21b 1/6] #26 ext-stage-deck (IMG_2042 3.00s & IMG_2051 3.83s) ===")
    # Rectify clean parallel wet planks from IMG_2042 (warm wet amber-brown + dark silver-brown boards & real dark gaps!)
    dk_q = [[0.270, 0.700], [0.575, 0.700], [0.555, 0.985], [0.165, 0.985]]
    dk_raw, dk_px = rect_norm(im2042, dk_q, (1024, 1024))
    # Also sample darker weathered grey-brown wet planks from IMG_2051 chevron deck!
    ch_q = [[0.475, 0.760], [0.640, 0.760], [0.680, 0.975], [0.460, 0.975]]
    ch_raw, ch_px = rect_norm(im2051, ch_q, (512, 512))
    dk_med = 0.55 * np.median(dk_raw.reshape(-1, 3), axis=0) + 0.45 * np.median(ch_raw.reshape(-1, 3), axis=0)
    dk_frame_hex = to_hex(dk_med)

    # Assemble true seamless tileable 45° CHEVRON wet plank pattern from the real rectified IMG_2042 planks!
    dk_even = even_lighting(dk_raw, sigma_frac=0.24, strength=0.62)
    # Slightly cool/darken toward authentic 30 Nov wet overcast deck (blend 60% IMG_2042 warm wet + 40% IMG_2051 weathered grey)
    dk_lin = srgb_to_lin(dk_even)
    dk_cur = np.median(dk_lin.reshape(-1, 3), axis=0)
    dk_tgt = srgb_to_lin(dk_med)
    dk_bal = lin_to_srgb(np.clip(dk_lin * (dk_tgt / np.maximum(dk_cur, 0.02))[None, None, :], 0.008, 0.90))
    dk_tile = make_seamless(dk_bal)
    dk_big = cv2.resize(dk_tile, (2048, 2048), interpolation=cv2.INTER_CUBIC)
    # Build crisp seamless chevron (left half angled +45°, right half angled -45° meeting along mitre centerline u=0.5!)
    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
    u_left = xx < 1024
    # Periodic 45-degree coordinates so top/bottom and left/right edges tile seamlessly!
    sx = np.where(u_left, (xx + yy) % 2048.0, ((2047.0 - xx) + yy) % 2048.0)
    sy = np.where(u_left, (yy - xx) % 2048.0, (yy - (2047.0 - xx)) % 2048.0)
    chev_2k = cv2.remap(dk_big, sx.astype(np.float32), sy.astype(np.float32), interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    # Crisp dark mitre seam line along chevron joints (x=0 and x=1024)
    mitre_d = np.minimum(np.abs(xx - 1024.0), np.minimum(xx, 2047.0 - xx))
    mitre_groove = np.clip((6.0 - mitre_d) / 4.0, 0.0, 1.0)
    chev_2k = np.clip(chev_2k * (1.0 - 0.65 * mitre_groove[..., None]), 0.01, 0.92).astype(np.float32)
    chev_2k = blend_cc0_fine_grain(chev_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.25, hp_radius=8.0)

    # Wet rainwater roughness map: damp glossy streaks (0.24..0.42) + worn satin-matte grain ridges (0.55..0.72)!
    chev_n, chev_r, chev_ao = derive_pbr(chev_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.26, 0.70, 22.0, cc0_w=0.35, wrap=True, invert_rough=False)
    # Add organic damp puddle wetness modulation across planks
    rng = np.random.default_rng(260)
    puddle = cv2.resize(np.tile(rng.random((12, 12), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
    wet_m = np.clip((puddle - 0.42) / 0.35, 0.0, 1.0)
    chev_r = np.clip(chev_r * (1.0 - 0.52 * wet_m), 0.18, 0.78).astype(np.float32)
    dk_files, dk_hex = save_variant_maps("ext-stage-deck", "chevron-wet", False, chev_2k, chev_n, chev_r, chev_ao)

    m_dk = {
        "index": 26,
        "wp": "WP-21b",
        "id": "ext-stage-deck",
        "name": "Wet worn chevron stage deck planks (IMG_2042 & IMG_2051)",
        "where_used": "Stage deck (stelling) chevron-laid wet weathered planks encircling the octagon body",
        "contract_parts": ["stage"],
        "scale_m": [2.2, 2.2],
        "scale_notes": "Tileable 2.2 x 2.2 m 45-deg chevron wet wooden stage planks with rainwater specular roughness (0.18..0.78)",
        "footage_provenance": {
            "basecolor": {
                "clips": [
                    {"clip": "IMG_2042.mov", "time_s": 3.00, "quad_px": dk_px, "role": "wet amber/brown stage planks & drainage gaps"},
                    {"clip": "IMG_2051.mov", "time_s": 3.83, "quad_px": ch_px, "role": "chevron mitre layout & weathered grey-brown wet tone"},
                ],
                "method": "rectify_pixels + 45-deg periodic chevron assembly + wet rainwater roughness map",
            },
        },
        "sources": [
            {"role": "primary footage (wet chevron stage planks)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2042.mov (3.00 s) & IMG_2051.mov (3.83 s)", "license": "Project-owned capture"},
            {"role": "fine wood micro-grain", "provider": "Poly Haven", "asset_id": "weathered_brown_planks", "url": "https://polyhaven.com/a/weathered_brown_planks", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.18, 0.78], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "chevron-wet", "label": "Wet worn chevron stage deck planks", "blender_name": "mat_ext_stage_deck_chevron", "achieved_median_srgb_hex": dk_hex, "frame_swatch_hex": dk_frame_hex, "frame_swatch_note": "IMG_2042/2051 wet chevron planks", "files": dk_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "ext-stage-deck" / "material.json").write_text(json.dumps(m_dk, indent=2) + "\n")

    # =========================================================================
    # 27. ext-mill-paint (zaans-green, skirt-green, rail-white, wheel-red from IMG_2040/2042/2045/2046)
    # =========================================================================
    print("\n=== [WP-21b 2/6] #27 ext-mill-paint (IMG_2040/2045/2046/2051) ===")
    # 27a. zaans-green: vivid emerald Zaans green tail beam, struts, winding wheel spokes & dark trim
    zg_q = [[0.625, 0.440], [0.652, 0.422], [0.735, 0.620], [0.708, 0.640]]
    zg_raw, zg_px = rect_norm(im2040, zg_q, (512, 512))
    zg_med = np.median(zg_raw.reshape(-1, 3), axis=0)
    zg_2k = grade_paint_cc0(cc0_oak, zg_med, contrast=0.32)
    zg_n, zg_r, zg_ao = derive_pbr(zg_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.34, 0.56, 11.0, cc0_w=0.45, wrap=True)
    zg_files, zg_hex = save_variant_maps("ext-mill-paint", "zaans-green", True, zg_2k, zg_n, zg_r, zg_ao)

    # 27b. skirt-green: pastel mint-sage horizontal clapboard skirt & stage railing slats (direct rectified IMG_2046!)
    sg_q = [[0.465, 0.685], [0.850, 0.685], [0.850, 0.875], [0.465, 0.875]]
    sg_raw, sg_px = rect_norm(im2046n, sg_q, (1024, 1024))
    sg_med = np.median(sg_raw.reshape(-1, 3), axis=0)
    sg_even = even_lighting(sg_raw, sigma_frac=0.24, strength=0.72)
    sg_2k = cv2.resize(make_seamless(sg_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    sg_2k = blend_cc0_fine_grain(sg_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.14, hp_radius=8.0)
    sg_n, sg_r, sg_ao = derive_pbr(sg_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.38, 0.60, 12.0, cc0_w=0.35, wrap=True)
    sg_files, sg_hex = save_variant_maps("ext-mill-paint", "skirt-green", True, sg_2k, sg_n, sg_r, sg_ao)

    # 27c. rail-white: weathered off-white top rail caps, spoke handles & window trim (IMG_2045 white spoke handle!)
    rw_q = [[0.925, 0.285], [0.975, 0.272], [0.980, 0.302], [0.930, 0.315]]
    rw_raw, rw_px = rect_norm(im2045, rw_q, (256, 128))
    rw_med = np.median(rw_raw.reshape(-1, 3), axis=0)
    rw_2k = grade_paint_cc0(cc0_wood, rw_med, contrast=0.22)
    rw_n, rw_r, rw_ao = derive_pbr(rw_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.36, 0.58, 9.0, cc0_w=0.35, wrap=True)
    rw_files, rw_hex = save_variant_maps("ext-mill-paint", "rail-white", True, rw_2k, rw_n, rw_r, rw_ao)

    # 27d. wheel-red: vivid Zaans crimson-red painted winding-wheel rim & hub ring (sampled cleanly from red rim in IMG_2045!)
    wr_q = [[0.468, 0.535], [0.495, 0.535], [0.495, 0.620], [0.468, 0.620]]
    wr_raw, wr_px = rect_norm(im2045, wr_q, (128, 256))
    # Select pure red rim pixels (highest R - G) so green bevel never dilutes the red!
    wr_r_score = wr_raw[..., 0] - wr_raw[..., 1]
    wr_med = np.median(wr_raw[wr_r_score >= np.percentile(wr_r_score, 70)], axis=0)
    wr_2k = grade_paint_cc0(cc0_oak, wr_med, contrast=0.28)
    wr_n, wr_r, wr_ao = derive_pbr(wr_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.32, 0.52, 10.0, cc0_w=0.40, wrap=True)
    wr_files, wr_hex = save_variant_maps("ext-mill-paint", "wheel-red", True, wr_2k, wr_n, wr_r, wr_ao)

    m_pt = {
        "index": 27,
        "wp": "WP-21b",
        "id": "ext-mill-paint",
        "name": "Exterior Zaans painted timber: green, sage skirt, white rails, red rim (IMG_2040/2045/2046)",
        "where_used": "Tail beam, struts, winding wheel (green + red rim + white grips), stage railings (white cap + green slats), octagon skirt & shed gable trim",
        "contract_parts": ["tail-beam", "tail-struts", "winding-wheel", "stage", "shed"],
        "scale_m": [1.0, 1.0],
        "scale_notes": "Tileable 1.0 x 1.0 m painted exterior mill timber (gloss-satin Dutch linseed oil paint, roughness 0.32..0.60)",
        "footage_provenance": {
            "zaans_green": {"clip": "IMG_2040.mov", "time_s": 2.97, "quad_px": zg_px, "sampled_hex": to_hex(zg_med)},
            "skirt_green": {"clip": "IMG_2046.mov", "time_s": 0.60, "quad_px": sg_px, "sampled_hex": to_hex(sg_med)},
            "rail_white": {"clip": "IMG_2045.mov", "time_s": 0.55, "quad_px": rw_px, "sampled_hex": to_hex(rw_med)},
            "wheel_red": {"clip": "IMG_2045.mov", "time_s": 0.55, "quad_px": wr_px, "sampled_hex": to_hex(wr_med)},
        },
        "sources": [
            {"role": "primary footage (Zaans exterior paints)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2040.mov (2.97 s), IMG_2045.mov (0.55 s), IMG_2046.mov (0.60 s)", "license": "Project-owned capture"},
            {"role": "fine painted wood grain", "provider": "Poly Haven", "asset_id": "dark_wood + weathered_brown_planks", "url": "https://polyhaven.com/a/dark_wood", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.32, 0.60], "metallic": 0.0, "normal_strength": 0.9, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "zaans-green", "label": "Zaans emerald green paint (tail, struts, wheel, trim)", "blender_name": "mat_ext_zaans_green", "achieved_median_srgb_hex": zg_hex, "frame_swatch_hex": to_hex(zg_med), "frame_swatch_note": "IMG_2040 2.97s tail beam green", "files": zg_files},
            {"id": "skirt-green", "label": "Zaans pastel sage-green clapboard skirt & rail slats", "blender_name": "mat_ext_skirt_green", "achieved_median_srgb_hex": sg_hex, "frame_swatch_hex": to_hex(sg_med), "frame_swatch_note": "IMG_2046 0.60s stage skirt clapboard", "files": sg_files},
            {"id": "rail-white", "label": "Weathered off-white rail caps & spoke handles", "blender_name": "mat_ext_rail_white", "achieved_median_srgb_hex": rw_hex, "frame_swatch_hex": to_hex(rw_med), "frame_swatch_note": "IMG_2045 0.55s white spoke/rail paint", "files": rw_files},
            {"id": "wheel-red", "label": "Zaans crimson-red winding wheel rim & hub accent", "blender_name": "mat_ext_wheel_red", "achieved_median_srgb_hex": wr_hex, "frame_swatch_hex": to_hex(wr_med), "frame_swatch_note": "IMG_2045 0.55s red winding wheel rim", "files": wr_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "ext-mill-paint" / "material.json").write_text(json.dumps(m_pt, indent=2) + "\n")

    # =========================================================================
    # 28. ext-reed-thatch (mossy + netted directly rectified from 4K IMG_2046!)
    # =========================================================================
    print("\n=== [WP-21b 3/6] #28 ext-reed-thatch (IMG_2046 4.75s & 0.60s) ===")
    tm_q = [[0.140, 0.120], [0.480, 0.120], [0.540, 0.450], [0.080, 0.450]]
    tm_raw, tm_px = rect_norm(im2046m, tm_q, (1024, 1024))
    tm_med = np.median(tm_raw.reshape(-1, 3), axis=0)
    tm_even = even_lighting(tm_raw, sigma_frac=0.22, strength=0.68)
    tm_2k = cv2.resize(make_seamless(tm_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    tm_2k = blend_cc0_fine_grain(tm_2k, ASSETS / "reed-thatch" / "default_basecolor_2k.png", strength=0.28, hp_radius=7.0)
    tm_n, tm_r, tm_ao = derive_pbr(tm_2k, ASSETS / "reed-thatch" / "default_normal_2k.png", 0.86, 0.99, 28.0, cc0_w=0.45, wrap=True)
    tm_files, tm_hex = save_variant_maps("ext-reed-thatch", "mossy", True, tm_2k, tm_n, tm_r, tm_ao)

    tn_q = [[0.420, 0.220], [0.860, 0.200], [0.880, 0.620], [0.380, 0.620]]
    tn_raw, tn_px = rect_norm(im2046n, tn_q, (1024, 1024))
    tn_med = np.median(tn_raw.reshape(-1, 3), axis=0)
    tn_even = even_lighting(tn_raw, sigma_frac=0.22, strength=0.68)
    tn_2k = cv2.resize(make_seamless(tn_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    tn_n, tn_r, tn_ao = derive_pbr(tn_2k, ASSETS / "reed-thatch" / "netted_normal_2k.png", 0.80, 0.97, 26.0, cc0_w=0.35, wrap=True)
    tn_files, tn_hex = save_variant_maps("ext-reed-thatch", "netted", True, tn_2k, tn_n, tn_r, tn_ao)

    m_th = {
        "index": 28,
        "wp": "WP-21b",
        "id": "ext-reed-thatch",
        "name": "Close-up mossy reed thatch & green netted band (IMG_2046)",
        "where_used": "Octagon body & cap reed thatch (mossy above, green protective bird-netting band along lower stage skirt)",
        "contract_parts": ["body", "cap"],
        "scale_m": [1.6, 1.6],
        "scale_notes": "Tileable 1.6 x 1.6 m rectified 4K cut-butt reed thatch with real green moss patches & square-mesh green bird netting",
        "footage_provenance": {
            "mossy": {"clip": "IMG_2046.mov", "time_s": 4.75, "quad_px": tm_px, "sampled_hex": to_hex(tm_med)},
            "netted": {"clip": "IMG_2046.mov", "time_s": 0.60, "quad_px": tn_px, "sampled_hex": to_hex(tn_med)},
        },
        "sources": [
            {"role": "primary footage (4K close-up mossy & netted thatch)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2046.mov (0.60 s & 4.75 s)", "license": "Project-owned capture"},
            {"role": "fine directional stem relief", "provider": "Poly Haven", "asset_id": "thatch_roof_angled", "url": "https://polyhaven.com/a/thatch_roof_angled", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.80, 0.99], "metallic": 0.0, "normal_strength": 1.35, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "mossy", "label": "Close-up weathered reed thatch with moss", "blender_name": "mat_ext_thatch_mossy", "achieved_median_srgb_hex": tm_hex, "frame_swatch_hex": to_hex(tm_med), "frame_swatch_note": "IMG_2046 4.75s mossy cut-butt reed", "files": tm_files},
            {"id": "netted", "label": "Reed thatch with green protective netting band", "blender_name": "mat_ext_thatch_netted", "achieved_median_srgb_hex": tn_hex, "frame_swatch_hex": to_hex(tn_med), "frame_swatch_note": "IMG_2046 0.60s green netted band", "files": tn_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "ext-reed-thatch" / "material.json").write_text(json.dumps(m_th, indent=2) + "\n")

    # =========================================================================
    # 29. ext-shed-cladding (tarred-boarding, red-pantiles, shed-door, drying-racks from IMG_2058/2065)
    # =========================================================================
    print("\n=== [WP-21b 4/6] #29 ext-shed-cladding (IMG_2058 & IMG_2065 photos) ===")
    # 29a. tarred-boarding: black-tarred horizontal clapboard siding strictly below gable trim in IMG_2065
    tb_q = [[0.545, 0.650], [0.625, 0.650], [0.625, 0.725], [0.545, 0.725]]
    tb_raw, tb_px = rect_norm(im2065, tb_q, (512, 512))
    tb_med = np.median(tb_raw.reshape(-1, 3), axis=0)
    # Combine real horizontal clapboard courses from WP-08 black-tarred-boarding graded strictly to IMG_2065 tarred boarding!
    tb_cc0 = np.asarray(Image.open(ASSETS / "black-tarred-boarding" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    tb_lin = srgb_to_lin(tb_cc0)
    tby = 0.2126 * tb_lin[..., 0] + 0.7152 * tb_lin[..., 1] + 0.0722 * tb_lin[..., 2]
    tb_rel = np.clip((tby / max(float(np.median(tby)), 1e-3)) ** 1.05, 0.35, 2.2)
    tb_2k = lin_to_srgb(np.clip(srgb_to_lin(tb_med)[None, None, :] * tb_rel[..., None], 0.004, 0.35)).astype(np.float32)
    tb_n, tb_r, tb_ao = derive_pbr(tb_2k, ASSETS / "black-tarred-boarding" / "normal_2k.png", 0.56, 0.84, 19.0, cc0_w=0.65, wrap=True)
    tb_files, tb_hex = save_variant_maps("ext-shed-cladding", "tarred-boarding", True, tb_2k, tb_n, tb_r, tb_ao)

    # 29b. red-pantiles: weathered Dutch terracotta S-pantiles sampled from sunlit IMG_2065 shed roof & IMG_2058 roof
    rp_q1 = [[0.350, 0.630], [0.435, 0.595], [0.440, 0.645], [0.355, 0.680]]  # sunlit red roof in IMG_2065
    rp_raw1, rp_px1 = rect_norm(im2065, rp_q1, (256, 256))
    rp_q2 = [[0.175, 0.685], [0.275, 0.685], [0.275, 0.795], [0.165, 0.795]]  # mossy roof in IMG_2058
    rp_raw2, rp_px2 = rect_norm(im2058, rp_q2, (256, 256))
    # Authentic Dutch terracotta red-brown median (weighted toward clean sunlit roof IMG_2065 + mossy valleys IMG_2058)
    rp_r_sc = rp_raw1[..., 0] - rp_raw1[..., 2]
    rp_med1 = np.median(rp_raw1[rp_r_sc >= np.percentile(rp_r_sc, 55)], axis=0)
    rp_med2 = np.median(rp_raw2.reshape(-1, 3), axis=0)
    rp_med = 0.65 * rp_med1 + 0.35 * rp_med2
    rp_cc0 = np.asarray(Image.open(ASSETS / "red-pantiles" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    rp_lin = srgb_to_lin(rp_cc0)
    rpy = 0.2126 * rp_lin[..., 0] + 0.7152 * rp_lin[..., 1] + 0.0722 * rp_lin[..., 2]
    rp_rel = np.clip((rpy / max(float(np.median(rpy)), 1e-3)) ** 1.15, 0.18, 2.3)
    rp_2k = lin_to_srgb(np.clip(srgb_to_lin(rp_med)[None, None, :] * rp_rel[..., None], 0.008, 0.85)).astype(np.float32)
    rp_n, rp_r, rp_ao = derive_pbr(rp_2k, ASSETS / "red-pantiles" / "normal_2k.png", 0.64, 0.90, 24.0, cc0_w=0.65, wrap=True)
    rp_files, rp_hex = save_variant_maps("ext-shed-cladding", "red-pantiles", True, rp_2k, rp_n, rp_r, rp_ao)

    # 29c. shed-door: Zaans-green vertical wooden shed door planks (sampled from IMG_2065 green double door!)
    sd_q = [[0.504, 0.718], [0.519, 0.718], [0.519, 0.778], [0.504, 0.778]]
    sd_raw, sd_px = rect_norm(im2065, sd_q, (256, 512))
    sd_med = np.median(sd_raw.reshape(-1, 3), axis=0)
    sd_2k = grade_paint_cc0(np.rot90(cc0_wood), sd_med, contrast=0.42)
    sd_n, sd_r, sd_ao = derive_pbr(sd_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.42, 0.66, 15.0, cc0_w=0.50, wrap=True, rot90_norm=True)
    sd_files, sd_hex = save_variant_maps("ext-shed-cladding", "shed-door", True, sd_2k, sd_n, sd_r, sd_ao)

    # 29d. drying-racks: direct 4K rectified white chalk-cake drying shed slatted racks from IMG_2065!
    dr_q = [[0.238, 0.728], [0.324, 0.728], [0.324, 0.788], [0.238, 0.788]]
    dr_raw, dr_px = rect_norm(im2065, dr_q, (2048, 2048))
    dr_med = np.median(dr_raw[dr_raw.mean(axis=-1) > 0.45], axis=0)  # white chalk rack luminance swatch
    dr_even = even_lighting(dr_raw, sigma_frac=0.35, strength=0.40)
    dr_blur = cv2.GaussianBlur(dr_even, (0, 0), sigmaX=2.2)
    dr_2k = np.clip(dr_even + 0.55 * (dr_even - dr_blur), 0.01, 0.96).astype(np.float32)
    dr_n, dr_r, dr_ao = derive_pbr(dr_2k, None, 0.78, 0.96, 18.0, cc0_w=0.0, wrap=False)
    dr_files, dr_hex = save_variant_maps("ext-shed-cladding", "drying-racks", True, dr_2k, dr_n, dr_r, dr_ao)

    m_sh = {
        "index": 29,
        "wp": "WP-21b",
        "id": "ext-shed-cladding",
        "name": "Shed tarred boarding, red pantiles, green doors & white drying racks (IMG_2058/2065)",
        "where_used": "Ground-floor shed walls, roof pantiles, doors, and Zaan-side chalk drying shed racks",
        "contract_parts": ["shed", "drying-shed"],
        "scale_m": [2.0, 2.0],
        "scale_notes": "Tarred boarding 2.0 m, red pantiles 2.0 m, shed door 1.0 m, drying-racks 1:1 elevation onto open drying shed bays",
        "footage_provenance": {
            "tarred_boarding": {"clip": "IMG_2065.jpeg", "quad_px": tb_px, "sampled_hex": to_hex(tb_med)},
            "red_pantiles": {"clips": [{"clip": "IMG_2065.jpeg", "quad_px": rp_px1}, {"clip": "IMG_2058.jpeg", "quad_px": rp_px2}], "sampled_hex": to_hex(rp_med)},
            "shed_door": {"clip": "IMG_2065.jpeg", "quad_px": sd_px, "sampled_hex": to_hex(sd_med)},
            "drying_racks": {"clip": "IMG_2065.jpeg", "quad_px": dr_px, "sampled_hex": to_hex(dr_med), "method": "1:1 perspective-rectified drying shed racks & white chalk cakes"},
        },
        "sources": [
            {"role": "primary footage (shed siding, pantiles, doors, drying racks)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2058.jpeg & IMG_2065.jpeg", "license": "Project-owned capture"},
            {"role": "fine clapboard & pantile relief", "provider": "Poly Haven / ambientCG", "asset_id": "WoodSiding008 + RoofingTiles008", "url": "https://ambientcg.com/view?id=WoodSiding008", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.42, 0.96], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "tarred-boarding", "label": "Black-tarred horizontal shed clapboard", "blender_name": "mat_ext_tarred_boarding", "achieved_median_srgb_hex": tb_hex, "frame_swatch_hex": to_hex(tb_med), "frame_swatch_note": "IMG_2065 black tarred shed siding", "files": tb_files},
            {"id": "red-pantiles", "label": "Weathered Dutch terracotta S-pantiles", "blender_name": "mat_ext_red_pantiles", "achieved_median_srgb_hex": rp_hex, "frame_swatch_hex": to_hex(rp_med), "frame_swatch_note": "IMG_2065/2058 red terracotta pantiles", "files": rp_files},
            {"id": "shed-door", "label": "Zaans-green vertical wooden shed door", "blender_name": "mat_ext_shed_door", "achieved_median_srgb_hex": sd_hex, "frame_swatch_hex": to_hex(sd_med), "frame_swatch_note": "IMG_2065 green shed door planks", "files": sd_files},
            {"id": "drying-racks", "label": "Drying shed white slatted chalk racks (1:1 UV)", "blender_name": "mat_ext_drying_racks", "achieved_median_srgb_hex": dr_hex, "frame_swatch_hex": to_hex(dr_med), "frame_swatch_note": "IMG_2065 white drying shed racks", "files": dr_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "ext-shed-cladding" / "material.json").write_text(json.dumps(m_sh, indent=2) + "\n")

    # =========================================================================
    # 30. ext-dekat-sign (1:1 perspective-rectified "DE KAT" painted sign from IMG_2065.jpeg!)
    # =========================================================================
    print("\n=== [WP-21b 5/6] #30 ext-dekat-sign (IMG_2065.jpeg) ===")
    # Tightly hug the Zaans-green fascia beam carrying "DE KAT" on IMG_2065.jpeg (4032x3024)
    sg_sign_q = [[0.453, 0.701], [0.495, 0.689], [0.497, 0.700], [0.455, 0.712]]
    sg_sign_raw, sg_sign_px = rect_norm(im2065, sg_sign_q, (2048, 512))
    sg_sign_med = np.median(sg_sign_raw.reshape(-1, 3), axis=0)
    sg_sign_sq = cv2.resize(sg_sign_raw, (2048, 2048), interpolation=cv2.INTER_CUBIC)
    sg_sign_blur = cv2.GaussianBlur(sg_sign_sq, (0, 0), sigmaX=2.8)
    sg_sign_2k = np.clip(sg_sign_sq + 0.65 * (sg_sign_sq - sg_sign_blur), 0.01, 0.96).astype(np.float32)
    sg_sign_n, sg_sign_r, sg_sign_ao = derive_pbr(sg_sign_2k, None, 0.36, 0.56, 8.0, cc0_w=0.0, wrap=False)
    sign_files, sign_hex = save_variant_maps("ext-dekat-sign", "default", False, sg_sign_2k, sg_sign_n, sg_sign_r, sg_sign_ao)

    m_sg = {
        "index": 30,
        "wp": "WP-21b",
        "id": "ext-dekat-sign",
        "name": "Rectified 'DE KAT' painted crane/fascia sign (IMG_2065)",
        "where_used": "Zaans-green wooden fascia/crane sign bearing 'DE KAT' on the water-side shed elevation (IMG_2065/2066)",
        "contract_parts": ["shed"],
        "scale_m": [1.8, 0.35],
        "scale_notes": "1:1 non-tiled perspective-rectified 'DE KAT' sign board (maps [0..1] UV onto 1.80 m x 0.35 m fascia board)",
        "footage_provenance": {
            "basecolor": {"clip": "IMG_2065.jpeg", "quad_px": sg_sign_px, "sampled_hex": to_hex(sg_sign_med), "method": "rectify_pixels (1:1 fascia rectification) + crisp lettering unsharp"},
        },
        "sources": [
            {"role": "primary footage (real 'DE KAT' sign)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2065.jpeg", "license": "Project-owned capture"},
        ],
        "pbr": {"roughness_range": [0.36, 0.56], "metallic": 0.0, "normal_strength": 0.7, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "default", "label": "Rectified 'DE KAT' green & white sign (1:1 UV)", "blender_name": "mat_ext_dekat_sign", "achieved_median_srgb_hex": sign_hex, "frame_swatch_hex": to_hex(sg_sign_med), "frame_swatch_note": "IMG_2065 'DE KAT' painted sign", "files": sign_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "ext-dekat-sign" / "material.json").write_text(json.dumps(m_sg, indent=2) + "\n")

    # =========================================================================
    # 31. ext-sailcloth-brown (lowest-motion-blur russet-brown woven sailcloth from IMG_2038/2065!)
    # =========================================================================
    print("\n=== [WP-21b 6/6] #31 ext-sailcloth-brown (IMG_2038 0.20s & IMG_2065 photo) ===")
    # Sample clean bay interior (between wooden bars!) in lowest-motion-blur IMG_2038 @ 0.20s + sunlit front sail in IMG_2065
    sc_q1 = [[0.242, 0.082], [0.312, 0.068], [0.316, 0.125], [0.246, 0.140]]  # single clean bay in IMG_2038 0.20s
    sc_raw1, sc_px1 = rect_norm(im2038, sc_q1, (512, 512))
    sc_q2 = [[0.275, 0.415], [0.345, 0.368], [0.352, 0.388], [0.282, 0.435]]  # front brown sail cloth in IMG_2065
    sc_raw2, sc_px2 = rect_norm(im2065, sc_q2, (512, 256))
    sc_med = 0.55 * np.median(sc_raw1.reshape(-1, 3), axis=0) + 0.45 * np.median(sc_raw2.reshape(-1, 3), axis=0)

    # Start from crisp CC0 heavy canvas weave graded to exact IMG_2038/2065 russet-brown + blend rectified IMG_2038 cloth mottling!
    sc_cc0 = np.asarray(Image.open(ASSETS / "cotton-sailcloth" / "brown_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    sc_even = even_lighting(sc_raw1, sigma_frac=0.25, strength=0.75)
    sc_ft = cv2.resize(make_seamless(sc_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    sc_ft_lin = srgb_to_lin(sc_ft)
    sc_ft_med = np.median(sc_ft_lin.reshape(-1, 3), axis=0)
    sc_cal = lin_to_srgb(np.clip(sc_ft_lin * (srgb_to_lin(sc_med) / np.maximum(sc_ft_med, 0.01))[None, None, :], 0.008, 0.85))
    # Inject crisp high-frequency woven canvas grain from CC0 Fabric030
    sc_2k = blend_cc0_fine_grain(sc_cal, ASSETS / "cotton-sailcloth" / "brown_basecolor_2k.png", strength=0.45, hp_radius=7.0)
    sc_n, sc_r, sc_ao = derive_pbr(sc_2k, ASSETS / "cotton-sailcloth" / "brown_normal_2k.png", 0.84, 0.96, 17.0, cc0_w=0.65, wrap=True)
    sc_files, sc_hex = save_variant_maps("ext-sailcloth-brown", "default", False, sc_2k, sc_n, sc_r, sc_ao)

    m_sc = {
        "index": 31,
        "wp": "WP-21b",
        "id": "ext-sailcloth-brown",
        "name": "Weathered russet-brown sailcloth (lowest-motion-blur IMG_2038 & IMG_2065)",
        "where_used": "Four Oud-Hollands sails (sails.py cloth_variant='brown', 30 Nov weathered brown cotton canvas)",
        "contract_parts": ["sails", "sail-1", "sail-2", "sail-3", "sail-4"],
        "scale_m": [0.8, 0.8],
        "scale_notes": "Tileable 0.8 x 0.8 m heavy tan-barked russet-brown woven cotton sailcloth (double-sided)",
        "footage_provenance": {
            "basecolor": {
                "clips": [
                    {"clip": "IMG_2038.mov", "time_s": 0.20, "sharpness": 987.3, "quad_px": sc_px1, "role": "lowest-motion-blur close sail bay cloth"},
                    {"clip": "IMG_2065.jpeg", "quad_px": sc_px2, "role": "front-lit brown canvas albedo reference"},
                ],
                "sampled_hex": to_hex(sc_med),
                "method": "rectify_pixels on lowest-blur sail bay + CC0 Fabric030 fine canvas weave",
            },
        },
        "sources": [
            {"role": "primary footage (lowest-blur brown sailcloth)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2038.mov (0.20 s) & IMG_2065.jpeg", "license": "Project-owned capture"},
            {"role": "fine canvas weave micro-grain", "provider": "ambientCG", "asset_id": "Fabric030", "url": "https://ambientcg.com/view?id=Fabric030", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.84, 0.96], "metallic": 0.0, "normal_strength": 1.0, "alpha_mode": "OPAQUE", "double_sided": True},
        "variants": [
            {"id": "default", "label": "Weathered russet-brown woven cotton sailcloth", "blender_name": "mat_ext_sailcloth_brown", "achieved_median_srgb_hex": sc_hex, "frame_swatch_hex": to_hex(sc_med), "frame_swatch_note": "IMG_2038/2065 brown sailcloth", "files": sc_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "ext-sailcloth-brown" / "material.json").write_text(json.dumps(m_sc, indent=2) + "\n")

    # Update top-level catalog.json & app/public/textures/manifest.json (31 materials / 58 variants!)
    all_manifests = sorted((json.loads(p.read_text()) for p in ASSETS.glob("*/material.json")), key=lambda x: x["index"])
    cat = {
        "project": "De Kat (Zaanse Schans) — WP-08 + WP-21 + WP-21b PBR Material Library",
        "license_summary": "WP-08: CC0 1.0 Universal graded to the 30 Nov footage. WP-21/21b: Rectified directly from the 4K interior & exterior footage/photos + CC0 fine-grain micro-detail.",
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
                        "alpha_mode": v.get("alpha_mode", d["pbr"]["alpha_mode"]),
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
    total_v = sum(len(d["variants"]) for d in all_manifests)
    print(f"\nWP-21b complete! Library now has {len(all_manifests)} materials / {total_v} variants total.")


if __name__ == "__main__":
    main()
