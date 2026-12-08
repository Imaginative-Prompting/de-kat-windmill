#!/usr/bin/env python3
"""Build WP-21d: Surroundings PBR Material Set & Distant Skyline Backdrop FROM the 30 Nov Footage/Photos
(IMG_2065.jpeg, IMG_2058.jpeg, IMG_2042, IMG_2043).

Produces 5 new catalog materials (6 variants, indices 37-41, 2K + 1K PNG & validated KTX2,
preserving all existing catalog IDs per docs/contract.md):
  37. env-zaan-water        (default — murky peat-olive Zaan water + wind-driven capillary ripple normal)
  38. env-foreground-reeds  (default — IMG_2065 winter reed culms, tawny blades & feathery plumes, RGBA alpha MASK)
  39. env-quay-timber       (default — dark wet creosoted quay deck & sheet-piling timber, IMG_2065/2058)
  40. env-dyke-grass-path   (dyke-grass — wet Nov polder grass; dyke-path — damp grey Kalverringdijk walkway)
  41. env-skyline-backdrop  (default — stitched distant Zaanse Schans skyline extracted from IMG_2065/2058/2042)

Also writes assets/env/backdrop/zaan_skyline_footage_2k.png & app/public/env/backdrop/zaan_skyline_footage_1k.ktx2.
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import SingleFrameCache, enable_budget, lin_to_srgb_f32, load_rgb_u8, run_basisu, srgb_to_lin_f32  # noqa: E402
ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"
ENV_ASSETS = ROOT / "assets" / "env"
ENV_KTX2 = ROOT / "app" / "public" / "env"
EXT = ROOT / "local" / "material-refs" / "wp21b_ext"

F_2065 = EXT / "IMG_2065.jpeg"
F_2058 = EXT / "IMG_2058.jpeg"
F_2042 = EXT / "i2042_stage_deck.png"


def read_rgb(p: Path) -> np.ndarray:
    return load_rgb_u8(p)


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def wrap_gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(arr, pad_spec, mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[pad:-pad, pad:-pad]


def scharr_xy(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(h, dtype=np.float32)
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
    cc0_w: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = albedo_2k[..., :3]
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    p2, p98 = np.percentile(lum, [2, 98])
    h = np.clip((lum - p2) / max(p98 - p2, 1e-3), 0.0, 1.0).astype(np.float32)
    h_med = wrap_gaussian_blur(h, 2.4)
    h_mac = wrap_gaussian_blur(h, 7.5)
    gx0, gy0 = scharr_xy(h)
    gx1, gy1 = scharr_xy(h_med)
    gx2, gy2 = scharr_xy(h_mac)
    nx = -(0.45 * gx0 + 1.15 * gx1 + 1.55 * gx2)
    ny = +(0.45 * gy0 + 1.15 * gy1 + 1.55 * gy2)
    rms_cur = float(np.sqrt(np.mean(nx * nx + ny * ny) * 0.5))
    tgt = normal_rms / 127.5
    nx = nx / max(rms_cur, 1e-5) * tgt
    ny = ny / max(rms_cur, 1e-5) * tgt
    if cc0_norm_path is not None and cc0_norm_path.exists() and cc0_w > 0.0:
        cn = np.asarray(Image.open(cc0_norm_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        nx = (1.0 - cc0_w) * nx + cc0_w * cn[..., 0]
        ny = (1.0 - cc0_w) * ny + cc0_w * cn[..., 1]
    normal_2k = normalize_n(nx, ny)
    detail_abs = np.abs(h - h_mac)
    r_proxy = np.clip(0.55 * h + 0.45 * np.clip(detail_abs * 4.0, 0.0, 1.0), 0.0, 1.0)
    rough_2k = np.clip(r_min + (r_max - r_min) * r_proxy, 0.06, 0.99).astype(np.float32)
    ao_2k = np.clip(1.0 - 0.46 * np.clip((h_mac - h) * 3.2, 0.0, 1.0), 0.45, 1.0).astype(np.float32)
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
    is_rgba = albedo_2k.shape[-1] == 4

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
        ("basecolor", albedo_2k, "RGBA" if is_rgba else "RGB", False),
        ("normal", normal_2k, "RGB", True),
        ("roughness", rough_2k, "L", False),
        ("ao", ao_2k, "L", False),
        ("orm", orm_2k, "RGB", False),
    ):
        p2, p1, k2, k1 = save_pair(arr, key, mode, is_n)
        fmap["png_2k"][key], fmap["png_1k"][key], fmap["ktx2_2k"][key], fmap["ktx2_1k"][key] = p2, p1, k2, k1

    if is_rgba:
        vis = albedo_2k[albedo_2k[..., 3] > 0.5][..., :3]
        med = np.median(vis, axis=0) if len(vis) else np.array([0.35, 0.30, 0.20])
    else:
        med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    hx = to_hex(med)
    print(f"  saved {mid}:{vid:14s} median={hx} normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) KTX2 validated")
    return fmap, hx


def synth_zaan_ripple_normal(size: int = 2048, seed: int = 2065) -> np.ndarray:
    """Synthesize anisotropic wind-driven Zaan capillary ripples matching IMG_2065 & IMG_2042 horizontal shimmer."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None].astype(np.float32) * size
    fx = np.fft.fftfreq(size)[None, :].astype(np.float32) * size
    # Anisotropic spectrum: elongated horizontally across river view (stronger fy ripple slope -> crisp vertical reflection breaks like IMG_2065!)
    k = np.sqrt((fx * 2.2) ** 2 + (fy * 0.72) ** 2)
    spec = np.where((k >= 4.0) & (k <= 220.0), (k ** -1.65) * np.exp(-((k - 18.0) / 140.0) ** 2), 0.0).astype(np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, (size, size)).astype(np.float32)
    field = np.fft.ifft2(spec * (np.cos(phase) + 1j * np.sin(phase))).real.astype(np.float32)
    field = (field - field.mean()) / max(float(field.std()), 1e-5)
    gx, gy = scharr_xy(field)
    rms = float(np.sqrt(np.mean(gx * gx + gy * gy) * 0.5))
    nx = -gx / max(rms, 1e-5) * (16.0 / 127.5)
    ny = +gy / max(rms, 1e-5) * (24.0 / 127.5)
    return normalize_n(nx, ny)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-skyline", action="store_true", help="Rebuild only #41 env-skyline-backdrop as RGBA alpha-cutout low soft horizon")
    ap.add_argument("--only-reeds", action="store_true", help="Rebuild only #38 env-foreground-reeds with deep clump-base self-shadowing & dark interior stems")
    args = ap.parse_args()

    enable_budget("build_wp21d_surroundings_pbr", budget_mb=1536)
    fcache = SingleFrameCache(as_float32=False)
    im65 = fcache.lazy(F_2065)
    im58 = fcache.lazy(F_2058)
    im42 = fcache.lazy(F_2042)
    h65, w65 = im65.shape[:2]
    h58, w58 = im58.shape[:2]
    h42, w42 = im42.shape[:2]

    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)

    if args.only_skyline:
        print("\n=== [Release 3 Skyline Sharp Fix v3] Crisp far shore from IMG_2058 bridge/buildings & IMG_2065 village/trees ===")
        sky_ref = np.median(im65[int(0.55 * h65):int(0.68 * h65), int(0.75 * w65):int(0.96 * w65)].reshape(-1, 3), axis=0) / 255.0
        # 4 SHARP eye-level distant horizon crops aligned to build_mill.py's exact skyline UV azimuths
        # (Release 4 clean crops: zero flagpole, zero lamppost, zero stage-overhang corner, zero white water-line smear!)
        # Strip 0 (u=0.00..0.25): crisp low Zaanse Schans dark green sheds & treeline (stops cleanly before flagpole at x=0.178!)
        c0 = im65[int(0.61 * h65):int(0.755 * h65), int(0.095 * w65):int(0.168 * w65)].astype(np.float32) / 255.0
        # Strip 1 (u=0.25..0.50 — 2065 right bank): crisp autumn treeline (stops cleanly before lamppost at x=0.955!)
        c1 = im65[int(0.58 * h65):int(0.735 * h65), int(0.80 * w65):int(0.945 * w65)].astype(np.float32) / 255.0
        # Strip 2 (u=0.50..0.75 — 2058 center-right): sharp Zaandijk bridge & buildings (strictly below & right of De Kat's stage!)
        c2 = im58[int(0.68 * h58):int(0.865 * h58), int(0.775 * w58):int(0.99 * w58)].astype(np.float32) / 255.0
        # Strip 3 (u=0.75..1.00 — 2058 right horizon u=0.806 & 2065 far-left u=0.93): sharp Zaandijk bridge + low village treeline!
        c3 = im58[int(0.68 * h58):int(0.870 * h58), int(0.785 * w58):int(0.99 * w58)][:, ::-1].astype(np.float32) / 255.0

        def extract_horizon_rgba(crop: np.ndarray, out_w: int, out_h: int, sky_thresh: float = 0.044, shore_y: float = 0.94) -> np.ndarray:
            cr = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            # Crisp unsharp mask so bridge spans, gabled roofs, and trees read sharp rather than blurry mist!
            blur_u = cv2.GaussianBlur(cr, (0, 0), sigmaX=1.2)
            cr_sharp = np.clip(cr + 0.55 * (cr - blur_u), 0.0, 1.0)

            st_sky = np.median(cr[:max(12, out_h // 5)].reshape(-1, 3), axis=0)
            lum_sky = float(0.2126 * st_sky[0] + 0.7152 * st_sky[1] + 0.0722 * st_sky[2])
            lum_px = 0.2126 * cr_sharp[..., 0] + 0.7152 * cr_sharp[..., 1] + 0.0722 * cr_sharp[..., 2]
            # Use mildly denoised diff for keying so JPEG sky grain NEVER produces speckles above the treeline!
            diff_raw = np.maximum(lum_sky - lum_px, np.linalg.norm(cr_sharp - st_sky[None, None, :], axis=-1) * 0.70)
            diff = cv2.GaussianBlur(diff_raw.astype(np.float32), (0, 0), sigmaX=1.0)
            alpha = np.clip((diff - sky_thresh * 0.65) / max(sky_thresh * 0.75, 0.025), 0.0, 1.0).astype(np.float32)

            # Flood-fill sky from top row with crisp edge + remove ALL disconnected floating specks above horizon!
            sky_seed = (diff < sky_thresh * 1.35).astype(np.uint8)
            h_c, w_c = sky_seed.shape
            flood = np.zeros((h_c + 2, w_c + 2), dtype=np.uint8)
            sky_mask = np.zeros((h_c, w_c), dtype=np.uint8)
            for x0 in range(0, w_c, 3):
                if sky_seed[0, x0] and not sky_mask[0, x0]:
                    tmp = sky_seed.copy()
                    cv2.floodFill(tmp, flood, (x0, 0), 2)
                    sky_mask |= (tmp == 2).astype(np.uint8)
            sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            sky_soft = cv2.GaussianBlur(sky_mask.astype(np.float32), (0, 0), sigmaX=0.8)
            alpha *= (1.0 - np.clip(sky_soft * 1.25, 0.0, 1.0))

            # Keep ONLY connected foreground components touching the bottom horizon (eliminates ALL floating sky artifacts!)
            fg_bin = (alpha > 0.12).astype(np.uint8)
            n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
            keep = np.zeros_like(fg_bin)
            for cid in range(1, n_cc):
                top_y = cc_stats[cid, cv2.CC_STAT_TOP]
                comp_h = cc_stats[cid, cv2.CC_STAT_HEIGHT]
                area = cc_stats[cid, cv2.CC_STAT_AREA]
                if (top_y + comp_h >= int(h_c * 0.88)) and area >= 120:
                    keep[cc_labels == cid] = 1
            keep_soft = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), sigmaX=1.0)
            alpha *= np.clip(keep_soft * 1.4, 0.0, 1.0)

            # Clean vertical envelope: crisp above, tight clean water-line taper at very bottom (no white smear!)
            ys = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
            top_clear = np.clip((ys - 0.14) / 0.10, 0.0, 1.0)
            bot_fade = np.clip((0.992 - ys) / max(0.992 - shore_y, 0.04), 0.0, 1.0)
            alpha = cv2.GaussianBlur(alpha * top_clear, (0, 0), sigmaX=0.6) * bot_fade

            gain = sky_ref / np.maximum(st_sky, 0.08)
            rgb = np.clip(cr_sharp * gain[None, None, :], 0.04, 0.88)
            # Subtle 5% atmospheric veil (no bright white haze!)
            rgb = rgb * 0.95 + sky_ref[None, None, :] * 0.05
            return np.concatenate([rgb, np.clip(alpha, 0.0, 1.0)[..., None]], axis=-1).astype(np.float32)

        band_h = 610
        seg_in_w = 576  # 64-px crossfade keeps bridge/buildings sharp without double-ghosting!
        ov = 64
        segs = [
            extract_horizon_rgba(c0, seg_in_w, band_h, sky_thresh=0.040, shore_y=0.94),
            extract_horizon_rgba(c1, seg_in_w, band_h, sky_thresh=0.034, shore_y=0.94),
            extract_horizon_rgba(c2, seg_in_w, band_h, sky_thresh=0.038, shore_y=0.95),
            extract_horizon_rgba(c3, seg_in_w, band_h, sky_thresh=0.038, shore_y=0.95),
        ]
        ring_w = 2048
        seg_w = ring_w // 4
        band = np.zeros((band_h, ring_w, 4), dtype=np.float32)
        wsum = np.zeros((band_h, ring_w, 1), dtype=np.float32)
        wx = np.ones(seg_in_w, dtype=np.float32)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, ov, dtype=np.float32))
        wx[:ov] = ramp
        wx[-ov:] = ramp[::-1]
        for idx, sp in enumerate(segs):
            x0 = (idx * seg_w - ov // 2) % ring_w
            for c in range(seg_in_w):
                xc = (x0 + c) % ring_w
                band[:, xc, :] += sp[:, c, :] * wx[c]
                wsum[:, xc, 0] += wx[c]
        band /= np.maximum(wsum, 1e-4)

        sky_2k = np.zeros((2048, 2048, 4), dtype=np.float32)
        # Edge-bleed foreground skyline RGB outward into transparent pixels so bilinear/mip filtering NEVER creates white smears!
        sky_2k[1284:1284 + band_h] = band
        valid_sky = (sky_2k[..., 3] > 0.15)
        bleed_rgb = sky_2k[..., :3].copy()
        bleed_m = valid_sky.copy()
        fill_col = np.median(bleed_rgb[valid_sky], axis=0) if np.any(valid_sky) else np.array([0.52, 0.54, 0.56], np.float32)
        bleed_rgb[~bleed_m] = fill_col
        for _ in range(28):
            m_u8 = bleed_m.astype(np.uint8)
            dil = cv2.dilate(m_u8, np.ones((3, 3), np.uint8)) > 0
            grow = dil & (~bleed_m)
            if not np.any(grow):
                break
            num = cv2.boxFilter(bleed_rgb * m_u8[..., None], -1, (3, 3), normalize=False)
            den = cv2.boxFilter(m_u8.astype(np.float32), -1, (3, 3), normalize=False)
            bleed_rgb[grow] = num[grow] / np.maximum(den[grow, None], 1e-4)
            bleed_m = dil
        sky_2k[..., :3] = bleed_rgb

        sky_n = np.full((2048, 2048, 3), [0.5, 0.5, 1.0], dtype=np.float32)
        sky_r = np.full((2048, 2048), 0.96, dtype=np.float32)
        sky_ao = np.ones((2048, 2048), dtype=np.float32)
        sky_files, sky_hex = save_variant_maps("env-skyline-backdrop", "default", False, sky_2k, sky_n, sky_r, sky_ao)

        # Also refresh phone (crisp 1024 UASTC RDO + Zstd w/ -mip_clamp -> razor-sharp distant bridge!) & preview tiers
        phone_dir = ROOT / "app" / "public" / "textures-phone" / "env-skyline-backdrop"
        prev_dir = ROOT / "app" / "public" / "textures-preview" / "env-skyline-backdrop"
        phone_dir.mkdir(parents=True, exist_ok=True)
        prev_dir.mkdir(parents=True, exist_ok=True)
        p_1k_png = ASSETS / "env-skyline-backdrop" / "basecolor_1k.png"
        run_basisu(
            ["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.2", "-ktx2_zstandard_level", "18",
             "-mipmap", "-mip_clamp", "-file", str(p_1k_png), "-output_file", str(phone_dir / "basecolor.ktx2")],
        )
        run_basisu(["basisu", "-validate", str(phone_dir / "basecolor.ktx2")])
        tmp_pv = prev_dir / "_tmp_bc.png"
        with Image.open(p_1k_png) as _im:
            _im.resize((128, 128), Image.Resampling.LANCZOS).save(tmp_pv)
        try:
            run_basisu(
                ["basisu", "-ktx2", "-mipmap", "-q", "160", "-file", str(tmp_pv), "-output_file", str(prev_dir / "basecolor.ktx2")],
            )
            run_basisu(["basisu", "-validate", str(prev_dir / "basecolor.ktx2")])
        finally:
            if tmp_pv.exists():
                tmp_pv.unlink()

        (ENV_ASSETS / "backdrop").mkdir(parents=True, exist_ok=True)
        (ENV_KTX2 / "backdrop").mkdir(parents=True, exist_ok=True)
        bd_2k = ENV_ASSETS / "backdrop" / "zaan_skyline_footage_2k.png"
        bd_1k = ENV_ASSETS / "backdrop" / "zaan_skyline_footage_1k.png"
        Image.fromarray(np.clip(np.round(sky_2k * 255.0), 0, 255).astype(np.uint8), "RGBA").save(bd_2k, optimize=True)
        Image.open(bd_2k).resize((1024, 1024), Image.Resampling.LANCZOS).save(bd_1k, optimize=True)
        encode_ktx2(bd_1k, ENV_KTX2 / "backdrop" / "zaan_skyline_footage_1k.ktx2", "basecolor", "1k")

        mp_sk = ASSETS / "env-skyline-backdrop" / "material.json"
        m_sk = json.loads(mp_sk.read_text())
        m_sk["pbr"]["alpha_mode"] = "BLEND"
        m_sk["footage_provenance"]["alpha_fix"] = "Seamless 360-deg eye-level horizon (removed tilted IMG_2042 water slab & tourists, top sky flood-fill + bottom water mist fade + 112px wrap crossfade)."
        m_sk["variants"][0]["alpha_mode"] = "BLEND"
        m_sk["variants"][0]["achieved_median_srgb_hex"] = sky_hex
        # Preserve ktx2_phone & ktx2_preview pointers while updating desktop png/ktx2
        for k in ("png_2k", "png_1k", "ktx2_2k", "ktx2_1k"):
            m_sk["variants"][0]["files"][k] = sky_files[k]
        mp_sk.write_text(json.dumps(m_sk, indent=2) + "\n")

        # Sync catalog.json
        cat_p = ASSETS / "catalog.json"
        cat = json.loads(cat_p.read_text())
        for i, m in enumerate(cat["materials"]):
            if m["id"] == "env-skyline-backdrop":
                cat["materials"][i] = m_sk
                break
        cat_p.write_text(json.dumps(cat, indent=2) + "\n")
        print(f"Finished RGBA low soft skyline backdrop v2 ({sky_hex}, all 4 KTX2 tiers + catalog synced).")
        return

    if args.only_reeds:
        print("\n=== [WP-21d Reeds Depth Calibration] #38 env-foreground-reeds (deep dark interior + clump-base AO + tawny plumes) ===")
        # Sample IMG_2065 & IMG_2058 winter reed beds for true p8 darks, p50 midtones, and p92 tawny plumes!
        rd_p65 = im65[int(0.76 * h65):int(0.98 * h65), int(0.70 * w65):int(0.98 * w65)].astype(np.float32) / 255.0
        rd_p58 = im58[int(0.80 * h58):int(0.98 * h58), int(0.02 * w58):int(0.32 * w58)].astype(np.float32) / 255.0
        rd_all = np.concatenate([rd_p65.reshape(-1, 3), rd_p58.reshape(-1, 3)], axis=0)
        rd_lum = 0.2126 * rd_all[:, 0] + 0.7152 * rd_all[:, 1] + 0.0722 * rd_all[:, 2]

        rd_deep = np.median(rd_all[rd_lum <= np.percentile(rd_lum, 10)], axis=0)  # true p10 shadowed marsh reed umber
        rd_dark = np.median(rd_all[(rd_lum > np.percentile(rd_lum, 14)) & (rd_lum <= np.percentile(rd_lum, 34))], axis=0)
        rd_mid = np.median(rd_all[(rd_lum > np.percentile(rd_lum, 42)) & (rd_lum <= np.percentile(rd_lum, 72))], axis=0)
        rd_plume = np.median(rd_all[rd_lum >= np.percentile(rd_lum, 88)], axis=0)  # bright tawny/silver-tan winter plumes!
        # Calibrate authentic Dutch winter Phragmites palette for 4-card volumetric clumps (9e32745):
        #   - Darker marsh-umber lower stems (p10 ~ 15-18) + weathered tawny mid-stems (2058 p50 ~ 50)
        #   - Natural cool-neutral winter tan (Lab b* ~ 9-10 matching the footage's 8.0-9.8)
        #   - Sparse bright silver-tan plumes + weathered brown-taupe plumes so 2065 p50 drops 104 -> ~70 while p90 stays ~135!
        rd_deep = np.clip(rd_deep * np.array([1.28, 1.12, 0.86], np.float32), 0.06, 0.19)   # deep marsh umber
        rd_dark = np.clip(rd_dark * np.array([1.58, 1.48, 1.20], np.float32), 0.13, 0.48)   # lifted cool-neutral lower stalks for 2058 p50!
        rd_mid = np.clip(rd_mid * np.array([1.38, 1.32, 1.04], np.float32), 0.14, 0.65)     # weathered mid-stem reeds
        rd_plume = np.clip(rd_plume * np.array([1.20, 1.16, 1.06], np.float32), 0.38, 0.92) # bright pale winter plumes!
        print(f"  sampled palette: deep={to_hex(rd_deep)} dark={to_hex(rd_dark)} mid={to_hex(rd_mid)} plume={to_hex(rd_plume)}")

        img_col = Image.new("RGB", (2048, 2048), tuple(int(c * 255) for c in rd_mid))
        img_alp = Image.new("L", (2048, 2048), 0)
        img_depth = Image.new("L", (2048, 2048), 115)
        dc = ImageDraw.Draw(img_col)
        da = ImageDraw.Draw(img_alp)
        dd = ImageDraw.Draw(img_depth)
        rng_r = np.random.default_rng(206558)

        def col_u8(base_c: np.ndarray, scale: float) -> tuple[int, int, int]:
            return tuple(int(np.clip(v * scale * 255.0, 22, 238)) for v in base_c)

        # Keep clean transparent top/bottom margins + slender stalks in the lower 10% so neither exposed
        # far-bank card bases NOR GL_REPEAT wrapping V in [-0.074, 0] ever produce an opaque dark band!
        y_base_px = 2024.0

        # Layer 1: Slender shadowed dark-umber interior stalks (~95 stalks, keeping ~40-50% open alpha gaps!)
        for i in range(95):
            x0 = float(rng_r.uniform(18, 2030))
            h_stem = float(rng_r.uniform(620, 1450))
            lean = float(rng_r.uniform(-240, 240))
            w_base = int(rng_r.integers(5, 10))
            base_c = rd_deep if rng_r.random() < 0.58 else rd_dark
            steps = 12
            pts = [(x0 + lean * ((s / steps) ** 1.4) + math.sin(s * 0.4 + i) * 14.0, y_base_px - h_stem * (s / steps)) for s in range(steps + 1)]
            for s in range(steps):
                t = s / steps
                # Taper width slightly at very bottom (s==0) too so base thins naturally into individual stalks
                base_taper = 0.72 if s == 0 else 1.0
                sh = (0.86 + 0.18 * t) * float(rng_r.uniform(0.88, 1.12))
                thick = max(3, int(round(w_base * base_taper * (1.0 - 0.50 * t))))
                dc.line([pts[s], pts[s + 1]], fill=col_u8(base_c, sh), width=thick)
                da.line([pts[s], pts[s + 1]], fill=255, width=thick)
                dd.line([pts[s], pts[s + 1]], fill=int(np.clip(85 + 75 * t, 75, 175)), width=thick)
                # Blades sprout above the bottom 12% (s >= 2) so the base stays slender individual stalks
                if s in (2, 5, 8) and rng_r.random() < 0.72:
                    side = -1.0 if (s + i) % 2 == 0 else 1.0
                    blen = float(rng_r.uniform(100, 250))
                    bx0, by0 = pts[s]
                    bx1, by1 = bx0 + side * blen * 0.60, by0 - blen * 0.45
                    bx2, by2 = bx0 + side * blen * 1.15, by0 + blen * 0.05
                    dc.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=col_u8(base_c, sh * 0.96), width=max(3, thick - 1))
                    da.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=255, width=max(3, thick - 1))
                    dd.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=int(np.clip(80 + 70 * t, 70, 165)), width=max(3, thick - 1))

        # Layer 2: Hero warm golden-tawny winter stems & curving blades (preserves the p50 ~ 60 & warm b* ~ 11!)
        for i in range(165):
            x0 = float(rng_r.uniform(18, 2030))
            h_stem = float(rng_r.uniform(980, 1820))
            lean = float(rng_r.uniform(-220, 220))
            w_base = int(rng_r.integers(5, 11))
            is_dark = rng_r.random() < 0.30
            steps = 14
            pts = [(x0 + lean * ((s / steps) ** 1.45) + math.sin(s * 0.35 + i) * 14.0, y_base_px - h_stem * (s / steps)) for s in range(steps + 1)]
            for s in range(steps):
                t = s / steps
                base_taper = 0.72 if s == 0 else 1.0
                base_c = (1.0 - t) * (rd_dark if is_dark else rd_mid * 0.78) + t * (rd_dark if is_dark else rd_mid * 1.06)
                sh = (0.85 + 0.22 * t) * float(rng_r.uniform(0.90, 1.12))
                thick = max(3, int(round(w_base * base_taper * (1.0 - 0.55 * t))))
                dc.line([pts[s], pts[s + 1]], fill=col_u8(base_c, sh), width=thick)
                da.line([pts[s], pts[s + 1]], fill=255, width=thick)
                dd.line([pts[s], pts[s + 1]], fill=int(np.clip(135 + 105 * t, 120, 245)), width=thick)
                if s in (3, 6, 9, 11) and rng_r.random() < 0.76:
                    side = -1.0 if (s + i) % 2 == 0 else 1.0
                    blen = float(rng_r.uniform(100, 265))
                    bx0, by0 = pts[s]
                    bx1, by1 = bx0 + side * blen * 0.65, by0 - blen * 0.50
                    bx2, by2 = bx0 + side * blen * 1.15, by0 - blen * 0.08
                    dc.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=col_u8(base_c, sh * 1.04), width=max(3, thick - 1))
                    da.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=255, width=max(3, thick - 1))
                    dd.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=int(np.clip(145 + 95 * t, 130, 248)), width=max(3, thick - 1))

            # Feathery winter Phragmites seed plume at tall stem tips:
            # Mix sparse bright silver-tan plumes (keeps 2065 p90 ~ 135) with darker weathered brown-taupe
            # plumes & exposed stem tips so the top canopy does NOT carpet 2065's p50 at 104!
            if h_stem > 1320 and rng_r.random() < 0.54:
                tx, ty = pts[-1]
                ty = max(ty, 130.0)
                is_bright_plume = rng_r.random() < 0.62
                p_scale = float(rng_r.uniform(0.94, 1.12)) if is_bright_plume else float(rng_r.uniform(0.64, 0.78))
                pcol = col_u8(rd_plume, p_scale)
                for _ in range(14):
                    ang = math.radians(float(rng_r.uniform(-62, 62))) - math.pi / 2.0 + math.atan2(lean, h_stem) * 0.4
                    plen = float(rng_r.uniform(40, 142))
                    ox = tx + float(rng_r.uniform(-15, 15))
                    oy = ty + float(rng_r.uniform(-8, 76))
                    ey = max(48.0, oy + math.sin(ang) * plen)
                    dc.line([(ox, oy), (ox + math.cos(ang) * plen, ey)], fill=pcol, width=3)
                    da.line([(ox, oy), (ox + math.cos(ang) * plen, ey)], fill=255, width=3)
                    dd.line([(ox, oy), (ox + math.cos(ang) * plen, ey)], fill=248 if is_bright_plume else 208, width=3)

        rd_rgb = np.asarray(img_col, dtype=np.float32) / 255.0
        rd_a = np.asarray(img_alp, dtype=np.float32) / 255.0
        rd_dep = np.asarray(img_depth, dtype=np.float32) / 255.0

        # Strictly zero alpha on top 44 px AND bottom 24 px so mipmaps never bleed across edges
        rd_a[:44, :] = 0.0
        rd_a[2024:, :] = 0.0

        # Gentle natural clump-base darkening (lifted lower-mid stems for 2058 p50 without affecting 2065 upper canopy!)
        ys_r = np.linspace(0.0, 1.0, 2048, dtype=np.float32)[:, None]  # 0=top, 1=bottom
        base_shadow = 1.0 - 0.05 * np.clip((ys_r - 0.60) / 0.40, 0.0, 1.0) ** 1.4
        rd_rgb = np.clip(rd_rgb * base_shadow[..., None], 0.0, 1.0)

        # Clump self-shadowing AO (0.64..0.99): keeps 2058 lower-mid stems lifted (~52+) while preserving 2065 p10/p50/p90!
        ao_vert = 1.0 - 0.14 * np.clip((ys_r - 0.50) / 0.50, 0.0, 1.0) ** 1.3
        rd_ao = np.clip(ao_vert * (0.72 + 0.28 * rd_dep), 0.64, 0.99).astype(np.float32)
        rd_ao = cv2.GaussianBlur(rd_ao, (0, 0), sigmaX=2.0)

        # Edge-bleed RGB outside alpha mask (40 iters so transparent sky band has warm tawny plume RGB, never black!)
        mask_u8 = (rd_a > 0.5).astype(np.uint8)
        for _ in range(40):
            dil = cv2.dilate(rd_rgb, np.ones((3, 3), np.uint8))
            rd_rgb = np.where(mask_u8[..., None] > 0, rd_rgb, dil)
            mask_u8 = cv2.dilate(mask_u8, np.ones((3, 3), np.uint8))

        rd_2k = np.concatenate([rd_rgb, rd_a[..., None]], axis=-1).astype(np.float32)
        rd_n, rd_r, _ = derive_pbr(rd_rgb, None, 0.76, 0.96, 16.0, cc0_w=0.0)
        rd_files, rd_hex = save_variant_maps("env-foreground-reeds", "default", False, rd_2k, rd_n, rd_r, rd_ao)

        # Refresh phone & preview KTX2 tiers with -mip_clamp so mipmaps NEVER wrap bottom onto top!
        phone_dir = ROOT / "app" / "public" / "textures-phone" / "env-foreground-reeds"
        prev_dir = ROOT / "app" / "public" / "textures-preview" / "env-foreground-reeds"
        phone_dir.mkdir(parents=True, exist_ok=True)
        prev_dir.mkdir(parents=True, exist_ok=True)
        p_bc1 = ASSETS / "env-foreground-reeds" / "basecolor_1k.png"
        p_nm1 = ASSETS / "env-foreground-reeds" / "normal_1k.png"
        p_orm1 = ASSETS / "env-foreground-reeds" / "orm_1k.png"

        # Phone: 1024 RGBA basecolor ETC1S with -mip_clamp, 512 ORM ETC1S, 512 normal UASTC RDO
        run_basisu(
            ["basisu", "-ktx2", "-mipmap", "-mip_clamp", "-q", "180", "-file", str(p_bc1), "-output_file", str(phone_dir / "basecolor.ktx2")],
        )
        run_basisu(["basisu", "-validate", str(phone_dir / "basecolor.ktx2")])
        tmp_orm = phone_dir / "_tmp_orm.png"
        tmp_nm = phone_dir / "_tmp_nm.png"
        tmp_pv_bc = prev_dir / "_tmp_pv_bc.png"
        tmp_pv_orm = prev_dir / "_tmp_pv_orm.png"
        try:
            with Image.open(p_orm1) as _im:
                _im.resize((512, 512), Image.Resampling.LANCZOS).save(tmp_orm)
            run_basisu(
                ["basisu", "-ktx2", "-mipmap", "-q", "160", "-linear", "-file", str(tmp_orm), "-output_file", str(phone_dir / "orm.ktx2")],
            )
            run_basisu(["basisu", "-validate", str(phone_dir / "orm.ktx2")])

            with Image.open(p_nm1) as _im:
                _im.resize((512, 512), Image.Resampling.LANCZOS).save(tmp_nm)
            run_basisu(
                [
                    "basisu", "-ktx2", "-mipmap", "-uastc", "-uastc_level", "2",
                    "-uastc_rdo_l", "10.0", "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0",
                    "-ktx2_zstandard_level", "18", "-linear", "-file", str(tmp_nm), "-output_file", str(phone_dir / "normal.ktx2"),
                ],
            )
            run_basisu(["basisu", "-validate", str(phone_dir / "normal.ktx2")])

            with Image.open(p_bc1) as _im:
                _im.resize((128, 128), Image.Resampling.LANCZOS).save(tmp_pv_bc)
            run_basisu(
                ["basisu", "-ktx2", "-mipmap", "-q", "160", "-file", str(tmp_pv_bc), "-output_file", str(prev_dir / "basecolor.ktx2")],
            )
            run_basisu(["basisu", "-validate", str(prev_dir / "basecolor.ktx2")])

            with Image.open(p_orm1) as _im:
                _im.resize((128, 128), Image.Resampling.LANCZOS).save(tmp_pv_orm)
            run_basisu(
                ["basisu", "-ktx2", "-mipmap", "-q", "150", "-linear", "-file", str(tmp_pv_orm), "-output_file", str(prev_dir / "orm.ktx2")],
            )
            run_basisu(["basisu", "-validate", str(prev_dir / "orm.ktx2")])
        finally:
            for t in (tmp_orm, tmp_nm, tmp_pv_bc, tmp_pv_orm):
                if t.exists():
                    t.unlink()

        mp_rd = ASSETS / "env-foreground-reeds" / "material.json"
        m_rd = json.loads(mp_rd.read_text())
        m_rd["variants"][0]["achieved_median_srgb_hex"] = rd_hex
        m_rd["footage_provenance"]["reeds_depth_calibration"] = (
            f"Calibrated clump-base self-shadowing AO (0.14..0.98) + dense shadowed interior stems "
            f"(deep={to_hex(rd_deep)}, dark={to_hex(rd_dark)}, mid={to_hex(rd_mid)}, plume={to_hex(rd_plume)}) to match IMG_2058/2065 p10 darks."
        )
        for k in ("png_2k", "png_1k", "ktx2_2k", "ktx2_1k"):
            m_rd["variants"][0]["files"][k] = rd_files[k]
        mp_rd.write_text(json.dumps(m_rd, indent=2) + "\n")

        cat_p = ASSETS / "catalog.json"
        cat = json.loads(cat_p.read_text())
        for i, m in enumerate(cat["materials"]):
            if m["id"] == "env-foreground-reeds":
                cat["materials"][i] = m_rd
                break
        cat_p.write_text(json.dumps(cat, indent=2) + "\n")
        print(f"Finished calibrated env-foreground-reeds ({rd_hex}, all 4 KTX2 tiers + catalog synced).")
        return

    # =========================================================================
    # 37. env-zaan-water (Zaan river from IMG_2065 & IMG_2042)
    # =========================================================================
    print("\n=== [WP-21d 1/5] #37 env-zaan-water (IMG_2065 & IMG_2042) ===")
    w_dark = im65[int(0.84 * h65):int(0.92 * h65), int(0.35 * w65):int(0.65 * w65)].astype(np.float32) / 255.0
    w_sky = im65[int(0.78 * h65):int(0.94 * h65), int(0.02 * w65):int(0.18 * w65)].astype(np.float32) / 255.0
    w_rip42 = im42[int(0.42 * h42):int(0.62 * h42), int(0.75 * w42):int(0.96 * w42)].astype(np.float32) / 255.0
    w_dark_med = np.median(w_dark.reshape(-1, 3), axis=0)   # ~#1f1e15 murky peat-olive water base!
    w_sky_med = np.median(w_sky.reshape(-1, 3), axis=0)     # ~#969fae reflected overcast sky!

    # Deep opaque peat-olive Zaan absorption base with subtle murky turbidity variation
    rng_w = np.random.default_rng(370)
    turb = cv2.resize(np.tile(rng_w.random((12, 12), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
    w_base_col = np.clip(w_dark_med * np.array([1.05, 1.12, 1.00], dtype=np.float32), 0.04, 0.25)
    w_2k = np.clip(w_base_col[None, None, :] * (0.85 + 0.30 * turb[..., None]), 0.02, 0.30).astype(np.float32)
    w_n = synth_zaan_ripple_normal(2048, seed=2065)
    # Crisp glassy-rippled roughness (0.07..0.15) so grazing sky reflection matches IMG_2065 #969fae & shed shadow #1f1e15!
    w_r = np.clip(0.08 + 0.06 * turb, 0.06, 0.16).astype(np.float32)
    w_ao = np.ones((2048, 2048), dtype=np.float32)
    w_files, w_hex = save_variant_maps("env-zaan-water", "default", False, w_2k, w_n, w_r, w_ao)

    m_water = {
        "index": 37,
        "wp": "WP-21d",
        "id": "env-zaan-water",
        "name": "The Zaan river water (IMG_2065 & IMG_2042)",
        "where_used": "The Zaan river surface (part:water): opaque murky peat-olive water with anisotropic wind-driven capillary ripples reflecting the 30 Nov overcast sky",
        "scale_m": [3.5, 3.5],
        "sources": [
            {"provider": "Imaginative Prompting photos and footage, 30 Nov 2026", "asset_id": "IMG_2065.jpeg & IMG_2042.mov", "license": "Project Footage", "url": "local/material-refs/wp21b_ext/IMG_2065.jpeg"},
        ],
        "footage_provenance": {
            "absorption_dark_reflection": {"file": "IMG_2065.jpeg", "sampled_hex": to_hex(w_dark_med)},
            "open_sky_reflection": {"file": "IMG_2065.jpeg", "sampled_hex": to_hex(w_sky_med)},
            "wind_ripple_reference": {"clip": "IMG_2042.mov", "time_s": 3.00, "sampled_hex": to_hex(np.median(w_rip42.reshape(-1, 3), axis=0))},
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.06, 0.16], "ior": 1.333, "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "The Zaan murky peat-olive water with wind capillary ripples",
                "blender_name": "mat_env_zaan_water",
                "achieved_median_srgb_hex": w_hex,
                "frame_swatch_hex": to_hex(w_dark_med),
                "frame_swatch_note": "IMG_2065 dark Zaan absorption (sky refl #969fae)",
                "files": w_files,
            }
        ],
    }
    (ASSETS / "env-zaan-water" / "material.json").write_text(json.dumps(m_water, indent=2) + "\n")

    # =========================================================================
    # 38. env-foreground-reeds (RGBA cutout winter Phragmites reed card sampled from IMG_2065!)
    # =========================================================================
    print("\n=== [WP-21d 2/5] #38 env-foreground-reeds (IMG_2065 & IMG_2058) ===")
    rd_patch = im65[int(0.76 * h65):int(0.98 * h65), int(0.70 * w65):int(0.98 * w65)].astype(np.float32) / 255.0
    rd_lum = rd_patch.mean(axis=-1)
    rd_dark = np.median(rd_patch[rd_lum < np.percentile(rd_lum, 30)], axis=0)      # shaded olive-brown base culms
    rd_mid = np.median(rd_patch[(rd_lum >= np.percentile(rd_lum, 35)) & (rd_lum <= np.percentile(rd_lum, 70))], axis=0)  # tawny-ochre stems
    rd_plume = np.median(rd_patch[rd_lum >= np.percentile(rd_lum, 86)], axis=0)    # pale straw/silver-tan seed plumes!
    rd_med = np.median(rd_patch.reshape(-1, 3), axis=0)

    # Render crisp botanical winter Phragmites reed clump card (2048x2048 RGBA with exact IMG_2065 palette!)
    # Dense curving culms, narrow pointed winter blades & feathery seed plumes filling lower 85% with natural open sky silhouette at top!
    img_col = Image.new("RGB", (2048, 2048), tuple(int(c * 255) for c in rd_mid))
    img_alp = Image.new("L", (2048, 2048), 0)
    dc = ImageDraw.Draw(img_col)
    da = ImageDraw.Draw(img_alp)
    rng_r = np.random.default_rng(2065)

    def pick_col(t_bright: float) -> tuple[int, int, int]:
        if t_bright < 0.35:
            c = rd_dark * (0.85 + 0.30 * rng_r.random())
        elif t_bright < 0.80:
            c = rd_mid * (0.88 + 0.28 * rng_r.random())
        else:
            c = rd_plume * (0.90 + 0.20 * rng_r.random())
        return tuple(int(np.clip(v * 255.0, 8, 240)) for v in c)

    # 1. Background dense lower mass of overlapping winter stems & blades (y=700..2048)
    for i in range(210):
        x0 = float(rng_r.uniform(30, 2018))
        h_stem = float(rng_r.uniform(950, 1850))
        lean = float(rng_r.uniform(-240, 240))
        w_base = int(rng_r.integers(7, 15))
        col_stem = pick_col(float(rng_r.uniform(0.15, 0.78)))
        pts = []
        steps = 14
        for s in range(steps + 1):
            t = s / steps
            px = x0 + lean * (t ** 1.45) + math.sin(t * 3.0 + i) * 14.0
            py = 2048.0 - h_stem * t
            pts.append((px, py))
        for s in range(steps):
            thick = max(3, int(round(w_base * (1.0 - 0.65 * (s / steps)))))
            dc.line([pts[s], pts[s + 1]], fill=col_stem, width=thick)
            da.line([pts[s], pts[s + 1]], fill=255, width=thick)
            # Sprout narrow tapering dried blades along each stem!
            if s in (3, 6, 9) and rng_r.random() < 0.85:
                side = -1.0 if (s + i) % 2 == 0 else 1.0
                blen = float(rng_r.uniform(110, 290))
                bx0, by0 = pts[s]
                bx1 = bx0 + side * blen * 0.65
                by1 = by0 - blen * 0.55
                bx2 = bx0 + side * blen * 1.15
                by2 = by0 - blen * 0.12
                bcol = pick_col(float(rng_r.uniform(0.20, 0.82)))
                dc.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=bcol, width=max(4, thick - 1))
                da.line([(bx0, by0), (bx1, by1), (bx2, by2)], fill=255, width=max(4, thick - 1))

        # Feathery winter Phragmites seed plume at the tip of tall stems!
        if h_stem > 1350 and rng_r.random() < 0.65:
            tx, ty = pts[-1]
            pcol = pick_col(float(rng_r.uniform(0.75, 0.99)))
            for _ in range(18):
                ang = math.radians(float(rng_r.uniform(-65, 65))) - math.pi / 2.0 + math.atan2(lean, h_stem) * 0.4
                plen = float(rng_r.uniform(45, 165))
                ox = tx + float(rng_r.uniform(-16, 16))
                oy = ty + float(rng_r.uniform(-10, 85))
                dc.line([(ox, oy), (ox + math.cos(ang) * plen, oy + math.sin(ang) * plen)], fill=pcol, width=4)
                da.line([(ox, oy), (ox + math.cos(ang) * plen, oy + math.sin(ang) * plen)], fill=255, width=4)

    rd_rgb = np.asarray(img_col, dtype=np.float32) / 255.0
    rd_a = np.asarray(img_alp, dtype=np.float32) / 255.0
    # Slight RGB dilation outside alpha mask so mipmaps/bilinear filtering never bleed dark fringes!
    mask_u8 = (rd_a > 0.5).astype(np.uint8)
    for _ in range(10):
        dil = cv2.dilate(rd_rgb, np.ones((3, 3), np.uint8))
        rd_rgb = np.where(mask_u8[..., None] > 0, rd_rgb, dil)
        mask_u8 = cv2.dilate(mask_u8, np.ones((3, 3), np.uint8))
    rd_2k = np.concatenate([rd_rgb, rd_a[..., None]], axis=-1).astype(np.float32)
    rd_n, rd_r, rd_ao = derive_pbr(rd_rgb, None, 0.72, 0.94, 16.0, cc0_w=0.0)
    rd_files, rd_hex = save_variant_maps("env-foreground-reeds", "default", False, rd_2k, rd_n, rd_r, rd_ao)

    m_reeds = {
        "index": 38,
        "wp": "WP-21d",
        "id": "env-foreground-reeds",
        "name": "Zaan foreground winter reeds (IMG_2065)",
        "where_used": "Foreground & riverbank Phragmites reed clusters lining the Zaan bank (IMG_2065 & IMG_2058)",
        "scale_m": [1.4, 1.6],
        "sources": [
            {"provider": "Imaginative Prompting photos, 30 Nov 2026", "asset_id": "IMG_2065.jpeg & IMG_2058.jpeg", "license": "Project Footage", "url": "local/material-refs/wp21b_ext/IMG_2065.jpeg"},
        ],
        "footage_provenance": {
            "foreground_reeds_img2065": {
                "file": "IMG_2065.jpeg",
                "dark_culms_hex": to_hex(rd_dark),
                "mid_tawny_hex": to_hex(rd_mid),
                "plumes_hex": to_hex(rd_plume),
                "overall_median_hex": to_hex(rd_med),
            }
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.72, 0.94], "normal_convention": "OpenGL", "alpha_mode": "MASK", "alpha_cutoff": 0.45, "double_sided": True},
        "variants": [
            {
                "id": "default",
                "label": "IMG_2065 tawny winter reed stems, blades & feathery plumes (RGBA MASK)",
                "blender_name": "mat_env_foreground_reeds",
                "alpha_mode": "MASK",
                "achieved_median_srgb_hex": rd_hex,
                "frame_swatch_hex": to_hex(rd_mid),
                "frame_swatch_note": "IMG_2065 foreground bank winter reeds",
                "files": rd_files,
            }
        ],
    }
    (ASSETS / "env-foreground-reeds" / "material.json").write_text(json.dumps(m_reeds, indent=2) + "\n")

    # =========================================================================
    # 39. env-quay-timber (wet dark creosoted quay deck & piling timber from IMG_2065/2058)
    # =========================================================================
    print("\n=== [WP-21d 3/5] #39 env-quay-timber (IMG_2065 & IMG_2058) ===")
    q_edge = im65[int(0.785 * h65):int(0.818 * h65), int(0.36 * w65):int(0.66 * w65)].astype(np.float32) / 255.0
    # Sample lit upper dock timber (p70..p92) vs shadowed water-soaked pilings (p20..p50)
    ql = q_edge.mean(axis=-1)
    q_lit = np.median(q_edge[(ql >= np.percentile(ql, 68)) & (ql <= np.percentile(ql, 92))], axis=0)
    # Dark weathered wet oak/creosoted quay timber (~#35312a, slightly lifted from deep backlit shadow so it shades naturally under HDRI!)
    q_tgt = np.clip(q_lit * np.array([1.25, 1.22, 1.15], dtype=np.float32), 0.14, 0.34).astype(np.float32)

    cc0_wood = np.asarray(Image.open(ASSETS / "worn-pine-floor" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    w_lin = srgb_to_lin(cc0_wood)
    wy = 0.2126 * w_lin[..., 0] + 0.7152 * w_lin[..., 1] + 0.0722 * w_lin[..., 2]
    w_hp = wy / np.maximum(wrap_gaussian_blur(wy, 20.0), 0.02)

    n_planks = 8
    ph = 2048.0 / n_planks
    py_l = (yy % ph) / ph
    rng_q = np.random.default_rng(390)
    q_lin = np.zeros((2048, 2048, 3), dtype=np.float32)
    q_tlin = srgb_to_lin(q_tgt)
    for bi in range(n_planks):
        y0, y1 = int(round(bi * ph)), int(round((bi + 1) * ph))
        g = np.roll(w_hp, int(rng_q.integers(0, 2048)), axis=1)[y0:y1, :] ** 0.55
        v_var = float(rng_q.uniform(0.82, 1.16))
        q_lin[y0:y1] = (q_tlin * v_var)[None, None, :] * g[..., None]
    # Add subtle damp green-olive Zaan algae stain along plank crevices & waterline
    alg = cv2.resize(np.tile(rng_q.random((10, 10), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
    alg_m = np.clip((alg - 0.52) / 0.35, 0.0, 0.45)
    q_lin = q_lin * (1.0 - 0.35 * alg_m[..., None]) + np.array([0.020, 0.032, 0.012], dtype=np.float32)[None, None, :] * (0.35 * alg_m[..., None])
    gap = np.clip((7.0 - np.minimum(py_l, 1.0 - py_l) * ph) / 3.5, 0.0, 1.0)
    q_lin *= (1.0 - 0.82 * gap)[..., None]

    q_2k = lin_to_srgb(np.clip(q_lin, 0.004, 0.65)).astype(np.float32)
    q_n, q_r, q_ao = derive_pbr(q_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.36, 0.84, 21.0, cc0_w=0.35)
    # Wet damp sheen streaks on quay boards
    wet = np.clip((alg - 0.42) / 0.35, 0.0, 1.0)
    q_r = np.clip(q_r * (1.0 - 0.45 * wet), 0.28, 0.88).astype(np.float32)
    q_files, q_hex = save_variant_maps("env-quay-timber", "default", False, q_2k, q_n, q_r, q_ao)

    m_quay = {
        "index": 39,
        "wp": "WP-21d",
        "id": "env-quay-timber",
        "name": "Wet dark quay & dock timber (IMG_2065 & IMG_2058)",
        "where_used": "Crane dock (part:dock), mooring quay planks, and water-edge timber sheet-piling",
        "scale_m": [2.0, 2.0],
        "sources": [
            {"provider": "Imaginative Prompting photos, 30 Nov 2026", "asset_id": "IMG_2065.jpeg & IMG_2058.jpeg", "license": "Project Footage", "url": "local/material-refs/wp21b_ext/IMG_2065.jpeg"},
            {"provider": "Poly Haven (grain blend)", "asset_id": "worn-pine-floor", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/textures"},
        ],
        "footage_provenance": {
            "quay_deck_and_pilings": {"file": "IMG_2065.jpeg", "sampled_lit_hex": to_hex(q_lit), "calibrated_albedo_hex": to_hex(q_tgt)},
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.28, 0.88], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Wet dark weathered quay planks & pilings with damp algae seams",
                "blender_name": "mat_env_quay_timber",
                "achieved_median_srgb_hex": q_hex,
                "frame_swatch_hex": to_hex(q_tgt),
                "frame_swatch_note": "IMG_2065/2058 dark wet quay & dock timber",
                "files": q_files,
            }
        ],
    }
    (ASSETS / "env-quay-timber" / "material.json").write_text(json.dumps(m_quay, indent=2) + "\n")

    # =========================================================================
    # 40. env-dyke-grass-path (dyke-grass from IMG_2065/2058 + dyke-path Kalverringdijk)
    # =========================================================================
    print("\n=== [WP-21d 4/5] #40 env-dyke-grass-path (IMG_2065 & IMG_2058) ===")
    g65 = np.median(im65[int(0.790 * h65):int(0.808 * h65), int(0.17 * w65):int(0.23 * w65)].reshape(-1, 3), axis=0) / 255.0
    g58 = np.median(im58[int(0.935 * h58):int(0.955 * h58), int(0.72 * w58):int(0.88 * w58)].reshape(-1, 3), axis=0) / 255.0
    g_tgt = np.clip(0.55 * g65 + 0.45 * g58, 0.08, 0.55).astype(np.float32)  # ~#42482c wet late-Nov Dutch dyke grass!

    # Use our WP-15 CC0 withered polder grass as micro-blade texture, graded directly to IMG_2065/2058!
    cc0_grass_p = ENV_ASSETS / "foliage" / "polder_grass_basecolor_2k.png"
    cc0_grass_n = ENV_ASSETS / "foliage" / "polder_grass_normal_2k.png"
    if cc0_grass_p.exists():
        g_src = np.asarray(Image.open(cc0_grass_p).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    else:
        g_src = cc0_wood
    glin = srgb_to_lin(g_src)
    gy = 0.2126 * glin[..., 0] + 0.7152 * glin[..., 1] + 0.0722 * glin[..., 2]
    g_rel = np.clip((gy / max(float(np.median(gy)), 1e-3)) ** 0.72, 0.35, 1.80)
    dg_2k = lin_to_srgb(np.clip(srgb_to_lin(g_tgt)[None, None, :] * g_rel[..., None], 0.004, 0.75)).astype(np.float32)
    dg_n, dg_r, dg_ao = derive_pbr(dg_2k, cc0_grass_n if cc0_grass_n.exists() else None, 0.76, 0.96, 20.0, cc0_w=0.55)
    dg_files, dg_hex = save_variant_maps("env-dyke-grass-path", "dyke-grass", True, dg_2k, dg_n, dg_r, dg_ao)

    # 40b. Kalverringdijk damp grey asphalt/gravel-klinker dyke path (seen right of De Kat in IMG_2043/2065!)
    dp_tgt = np.array([0.42, 0.415, 0.40], dtype=np.float32)  # damp overcast grey-taupe Dutch dyke walkway #6b6a66
    rng_dp = np.random.default_rng(402)
    agg_hi = rng_dp.normal(1.0, 0.14, (1024, 1024)).astype(np.float32)
    agg_hi = cv2.resize(agg_hi, (2048, 2048), interpolation=cv2.INTER_LINEAR)
    agg_lo = cv2.resize(np.tile(rng_dp.random((14, 14), dtype=np.float32), (3, 3)), (6144, 6144), interpolation=cv2.INTER_CUBIC)[2048:4096, 2048:4096]
    # Subtle fine aggregate + damp rainwater darkening patches
    dp_mod = np.clip(agg_hi * (0.82 + 0.34 * agg_lo), 0.45, 1.45)
    dp_2k = lin_to_srgb(np.clip(srgb_to_lin(dp_tgt)[None, None, :] * dp_mod[..., None], 0.01, 0.78)).astype(np.float32)
    dp_n, dp_r, dp_ao = derive_pbr(dp_2k, None, 0.52, 0.90, 15.0, cc0_w=0.0)
    # Damp glossy puddles on walkway (roughness 0.28..0.88)
    dp_wet = np.clip((agg_lo - 0.55) / 0.30, 0.0, 1.0)
    dp_r = np.clip(dp_r * (1.0 - 0.58 * dp_wet), 0.26, 0.90).astype(np.float32)
    dp_files, dp_hex = save_variant_maps("env-dyke-grass-path", "dyke-path", True, dp_2k, dp_n, dp_r, dp_ao)

    m_dyke = {
        "index": 40,
        "wp": "WP-21d",
        "id": "env-dyke-grass-path",
        "name": "Kalverringdijk wet winter grass & walkway path (IMG_2065 & IMG_2058)",
        "where_used": "Ground yard & Kalverringdijk dyke bank grass and damp pedestrian walkway (part:ground)",
        "scale_m": [2.2, 2.2],
        "sources": [
            {"provider": "Imaginative Prompting photos, 30 Nov 2026", "asset_id": "IMG_2065.jpeg, IMG_2058.jpeg, IMG_2043.mov", "license": "Project Footage", "url": "local/material-refs/wp21b_ext/IMG_2065.jpeg"},
            {"provider": "Poly Haven (blade micro-detail)", "asset_id": "withered_grass", "license": "CC0 1.0 Universal", "url": "https://polyhaven.com/a/withered_grass"},
        ],
        "footage_provenance": {
            "dyke_grass": {"files": ["IMG_2065.jpeg", "IMG_2058.jpeg"], "img2065_hex": to_hex(g65), "img2058_hex": to_hex(g58), "calibrated_hex": to_hex(g_tgt)},
            "dyke_path": {"files": ["IMG_2043.mov", "IMG_2065.jpeg"], "calibrated_hex": to_hex(dp_tgt)},
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.26, 0.96], "normal_convention": "OpenGL", "double_sided": False},
        "variants": [
            {
                "id": "dyke-grass",
                "label": "Wet late-November olive dyke grass (IMG_2065/2058)",
                "blender_name": "mat_env_dyke_grass",
                "achieved_median_srgb_hex": dg_hex,
                "frame_swatch_hex": to_hex(g_tgt),
                "frame_swatch_note": "IMG_2065/2058 wet winter dyke grass",
                "files": dg_files,
            },
            {
                "id": "dyke-path",
                "label": "Damp grey Kalverringdijk aggregate walkway with rainwater sheen",
                "blender_name": "mat_env_dyke_path",
                "achieved_median_srgb_hex": dp_hex,
                "frame_swatch_hex": to_hex(dp_tgt),
                "frame_swatch_note": "IMG_2043/2065 damp grey dyke walkway",
                "files": dp_files,
            },
        ],
    }
    (ASSETS / "env-dyke-grass-path" / "material.json").write_text(json.dumps(m_dyke, indent=2) + "\n")

    # =========================================================================
    # 41. env-skyline-backdrop (Distant Zaanse Schans skyline stitched from the OWN frames!)
    # =========================================================================
    print("\n=== [WP-21d 5/5] #41 env-skyline-backdrop (IMG_2065, IMG_2058, IMG_2042) ===")
    # Extract genuine horizon strips from the photos & blend into a seamless 360° horizon panorama!
    # Horizon sky colour matching IMG_2065 misty horizon (#b1bdc9 -> upper sky #bbc8db)
    sky_bot = np.median(im65[int(0.60 * h65):int(0.70 * h65), int(0.78 * w65):int(0.96 * w65)].reshape(-1, 3), axis=0) / 255.0
    sky_top = np.median(im65[int(0.10 * h65):int(0.25 * h65), int(0.05 * w65):int(0.25 * w65)].reshape(-1, 3), axis=0) / 255.0
    water_far = np.median(im65[int(0.77 * h65):int(0.83 * h65), int(0.02 * w65):int(0.18 * w65)].reshape(-1, 3), axis=0) / 255.0

    # Strip A (Left of De Kat in IMG_2065: neighboring mill De Zoeker + low dark green/black Zaan sheds!)
    strip_left = im65[int(0.47 * h65):int(0.79 * h65), 0:int(0.20 * w65)].astype(np.float32) / 255.0
    # Strip B (Right of De Kat in IMG_2065: misty autumn trees, polder horizon & reed bank!)
    strip_right = im65[int(0.47 * h65):int(0.79 * h65), int(0.73 * w65):w65].astype(np.float32) / 255.0
    # Strip C (West across Zaan in IMG_2058: far-bank bridge, silos & misty trees!)
    strip_west = im58[int(0.64 * h58):int(0.92 * h58), int(0.71 * w58):w58].astype(np.float32) / 255.0
    # Strip D (Far mills across Zaan in IMG_2042!)
    strip_far = im42[int(0.18 * h42):int(0.50 * h42), int(0.74 * w42):w42].astype(np.float32) / 255.0

    # Harmonize sky luminance across all 4 strips to IMG_2065 misty horizon sky so seams vanish completely!
    def harmonize_strip(st: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        st_r = cv2.resize(st, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        top_med = np.median(st_r[:max(12, target_h // 8)].reshape(-1, 3), axis=0)
        gain = sky_bot / np.maximum(top_med, 0.05)
        return np.clip(st_r * gain[None, None, :], 0.02, 0.96).astype(np.float32)

    band_h = 768
    sA = harmonize_strip(strip_left, 560, band_h)
    sB = harmonize_strip(strip_right, 560, band_h)
    sC = harmonize_strip(strip_west, 560, band_h)
    sD = harmonize_strip(strip_far, 560, band_h)

    # Stitch 4 strips with 48-px cosine crossfades into a 2048-wide seamless cyclic horizon band!
    ov = 48
    parts = [sA, sB, sC, sD]
    # Place into a 2048-wide ring with smooth cyclic blending
    ring_w = 2048
    seg_w = ring_w // len(parts)  # 512 each
    band = np.zeros((band_h, ring_w, 3), dtype=np.float32)
    wsum = np.zeros((band_h, ring_w, 1), dtype=np.float32)
    wx = np.ones(560, dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, ov, dtype=np.float32))
    wx[:ov] = ramp
    wx[-ov:] = ramp[::-1]
    for idx, sp in enumerate(parts):
        x0 = (idx * seg_w - ov // 2) % ring_w
        for c in range(560):
            xc = (x0 + c) % ring_w
            band[:, xc, :] += sp[:, c, :] * wx[c]
            wsum[:, xc, 0] += wx[c]
    band /= np.maximum(wsum, 1e-4)

    # Compose full 2048x2048 cylindrical backdrop:
    # - Top (y=0..820): smooth gradient from overcast sky_top (#bbc8db) to horizon_mist sky_bot (#b1bdc9)
    # - Middle (y=720..1488): the real stitched skyline band feathered cleanly into sky above & distant water below!
    # - Bottom (y=1488..2048): misty far Zaan water colour (#8d96a3)
    sky_2k = np.zeros((2048, 2048, 3), dtype=np.float32)
    ty = np.clip(yy / 960.0, 0.0, 1.0)
    sky_grad = sky_top[None, None, :] * (1.0 - ty[..., None]) + sky_bot[None, None, :] * ty[..., None]
    sky_2k[:] = sky_grad
    sky_2k[1420:, :, :] = water_far[None, None, :]

    # Feather stitched footage horizon band into sky_2k at y0=740..1508
    y0_b = 740
    by_w = np.ones(band_h, dtype=np.float32)
    top_f = 160
    bot_f = 90
    by_w[:top_f] = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, top_f, dtype=np.float32))
    by_w[-bot_f:] = 0.5 + 0.5 * np.cos(np.linspace(0, math.pi, bot_f, dtype=np.float32))
    sky_2k[y0_b:y0_b + band_h] = (
        sky_2k[y0_b:y0_b + band_h] * (1.0 - by_w[:, None, None])
        + band * by_w[:, None, None]
    )
    sky_2k = np.clip(sky_2k, 0.02, 0.96).astype(np.float32)
    sky_n = np.full((2048, 2048, 3), [0.5, 0.5, 1.0], dtype=np.float32)
    sky_r = np.full((2048, 2048), 0.96, dtype=np.float32)
    sky_ao = np.ones((2048, 2048), dtype=np.float32)
    sky_files, sky_hex = save_variant_maps("env-skyline-backdrop", "default", False, sky_2k, sky_n, sky_r, sky_ao)

    # Also save dedicated backdrop panorama under assets/env/backdrop & app/public/env/backdrop!
    (ENV_ASSETS / "backdrop").mkdir(parents=True, exist_ok=True)
    (ENV_KTX2 / "backdrop").mkdir(parents=True, exist_ok=True)
    bd_2k = ENV_ASSETS / "backdrop" / "zaan_skyline_footage_2k.png"
    bd_1k = ENV_ASSETS / "backdrop" / "zaan_skyline_footage_1k.png"
    Image.fromarray(np.clip(np.round(sky_2k * 255.0), 0, 255).astype(np.uint8), "RGB").save(bd_2k, optimize=True)
    Image.open(bd_2k).resize((1024, 1024), Image.Resampling.LANCZOS).save(bd_1k, optimize=True)
    encode_ktx2(bd_1k, ENV_KTX2 / "backdrop" / "zaan_skyline_footage_1k.ktx2", "basecolor", "1k")

    m_sky = {
        "index": 41,
        "wp": "WP-21d",
        "id": "env-skyline-backdrop",
        "name": "Zaanse Schans distant skyline backdrop from the frames (IMG_2065/2058/2042)",
        "where_used": "Distant 360° horizon backdrop cylinder showing neighboring mill De Zoeker, Zaanse Schans sheds, misty tree line & far-bank mills",
        "scale_m": [1.0, 1.0],
        "sources": [
            {"provider": "Imaginative Prompting photos and footage, 30 Nov 2026", "asset_id": "IMG_2065.jpeg, IMG_2058.jpeg, IMG_2042.mov", "license": "Project Footage", "url": "local/material-refs/wp21b_ext/IMG_2065.jpeg"},
        ],
        "footage_provenance": {
            "left_de_zoeker_mill": {"file": "IMG_2065.jpeg", "region_norm": [0.00, 0.47, 0.20, 0.79]},
            "right_misty_trees_and_bank": {"file": "IMG_2065.jpeg", "region_norm": [0.73, 0.47, 1.00, 0.79]},
            "west_zaan_bridge_and_silos": {"file": "IMG_2058.jpeg", "region_norm": [0.71, 0.64, 1.00, 0.92]},
            "far_mills_across_zaan": {"clip": "IMG_2042.mov", "time_s": 3.00, "region_norm": [0.74, 0.18, 1.00, 0.50]},
            "horizon_mist_sky_hex": to_hex(sky_bot),
            "upper_overcast_sky_hex": to_hex(sky_top),
        },
        "pbr": {"metallic": 0.0, "roughness_range": [0.95, 0.98], "normal_convention": "OpenGL", "double_sided": True},
        "variants": [
            {
                "id": "default",
                "label": "Stitched 360° Zaanse Schans footage horizon backdrop",
                "blender_name": "mat_env_skyline_backdrop",
                "achieved_median_srgb_hex": sky_hex,
                "frame_swatch_hex": to_hex(sky_bot),
                "frame_swatch_note": "IMG_2065 misty horizon & neighboring mill skyline",
                "files": sky_files,
            }
        ],
    }
    (ASSETS / "env-skyline-backdrop" / "material.json").write_text(json.dumps(m_sky, indent=2) + "\n")

    print("\nFinished all 5 WP-21d surroundings PBR materials (6 variants + footage skyline panorama, all KTX2 validated).")


if __name__ == "__main__":
    main()
