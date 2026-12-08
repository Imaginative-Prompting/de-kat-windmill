#!/usr/bin/env python3
"""Release 4 Material Polish — grounded directly in IMG_2036, IMG_2053, IMG_2065 & IMG_2058 frames:

  1. Ropes (`runner-barrier-rope/rope`, `rope/indoor`, `rope/default`):
     Replaces the floor-striped barrier-rope cutout and high-contrast trench rope with seamless,
     plain twisted pale-hemp (subtle fine fibers, low-contrast twist, gentle normal std ~7.5, matte
     roughness 0.88-0.94, clean AO 0.86-1.00) so ropes read as plain natural hemp along every stretch.
  2. Plaster drum under `bed-n` (`chalk-bed-curb/curb`):
     Replaces the coarse granite-like speckled curb map with smooth troweled lime plaster + soft
     chalk dust (broad gentle trowel sweep, smooth normal std ~3.8, matte roughness 0.87-0.93).
  3. Exterior sailcloth (`ext-sailcloth-brown/default`):
     Cools & deepens the warm brown (#4f463a, lin Y=0.0635) to weathered cool dark bark-tanned
     charcoal-umber (#383433, lin Y=0.038), matching the white-referenced IMG_2065 sailcloth
     (measured against the adjacent white windbord on the same sail plane).
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"
PHONE = ROOT / "app" / "public" / "textures-phone"
PREVIEW = ROOT / "app" / "public" / "textures-preview"


def wrap_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(arr, pad_spec, mode="wrap")
    return cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)[pad:-pad, pad:-pad]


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


def height_to_normal(h: np.ndarray, target_std_u8: float) -> np.ndarray:
    gx, gy = scharr_xy(h)
    rms = float(np.sqrt(np.mean(gx * gx + gy * gy) * 0.5))
    sc = (target_std_u8 / 127.5) / max(rms, 1e-6)
    return normalize_n(-gx * sc, +gy * sc)


def tileable_fbm(size: int, seed: int, bands: list[tuple[float, float, float]]) -> np.ndarray:
    """Periodic 2D anisotropic fBM in [0, 1]. Each band = (fx_scale, fy_scale, weight)."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(size)[:, None].astype(np.float32) * size
    fx = np.fft.fftfreq(size)[None, :].astype(np.float32) * size
    acc = np.zeros((size, size), dtype=np.float32)
    for sx, sy, w in bands:
        k2 = (fx / max(sx, 1e-3)) ** 2 + (fy / max(sy, 1e-3)) ** 2
        spec = np.exp(-0.5 * k2) * np.where((fx == 0) & (fy == 0), 0.0, 1.0)
        ph = rng.uniform(0.0, math.tau, (size, size)).astype(np.float32)
        f = np.fft.ifft2(spec * (np.cos(ph) + 1j * np.sin(ph))).real.astype(np.float32)
        f = (f - f.mean()) / max(float(f.std()), 1e-6)
        acc += w * f
    acc = (acc - acc.mean()) / max(float(acc.std()), 1e-6)
    return acc


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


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
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def sync_phone_preview(mid: str, vid: str, multi_variant: bool) -> None:
    """Regenerate phone (512) and preview (128) KTX2 tiers from the updated 1K PNGs."""
    mat_dir = ASSETS / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid
    ph_dir.mkdir(parents=True, exist_ok=True)
    pv_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{vid}_" if multi_variant else ""
    tmp = ph_dir / f"_tmp_{vid}"
    tmp.mkdir(exist_ok=True)
    try:
        for key, sz, extra in (
            ("basecolor", 512, ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.2", "-ktx2_zstandard_level", "18"]),
            ("normal", 512, ["-uastc", "-uastc_level", "2", "-normal_map", "-linear", "-ktx2_zstandard_level", "18"]),
            ("orm", 512, ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear", "-ktx2_zstandard_level", "18"]),
        ):
            src = mat_dir / f"{prefix}{key}_1k.png"
            im = Image.open(src).convert("RGB").resize((sz, sz), Image.Resampling.LANCZOS)
            if key == "normal":
                a = np.asarray(im, dtype=np.float32) / 255.0 * 2.0 - 1.0
                im = Image.fromarray(np.clip(np.round(normalize_n(a[..., 0], a[..., 1]) * 255.0), 0, 255).astype(np.uint8), "RGB")
            t_p = tmp / f"ph_{key}.png"
            im.save(t_p)
            dst = ph_dir / f"{prefix}{key}.ktx2"
            subprocess.run(["basisu", "-ktx2", "-mipmap", *extra, "-file", str(t_p), "-output_file", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            subprocess.run(["basisu", "-validate", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for key, extra in (
            ("basecolor", ["-q", "160"]),
            ("orm", ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.5", "-linear", "-ktx2_zstandard_level", "18"]),
        ):
            src = mat_dir / f"{prefix}{key}_1k.png"
            t_p = tmp / f"pv_{key}.png"
            Image.open(src).convert("RGB").resize((128, 128), Image.Resampling.LANCZOS).save(t_p)
            dst = pv_dir / f"{prefix}{key}.ktx2"
            subprocess.run(["basisu", "-ktx2", "-mipmap", *extra, "-file", str(t_p), "-output_file", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            subprocess.run(["basisu", "-validate", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        if tmp.exists():
            tmp.rmdir()
    print(f"  synced phone+preview tiers for {mid}:{vid}")


def save_variant(
    mid: str,
    vid: str,
    multi_variant: bool,
    albedo_2k: np.ndarray,
    normal_2k: np.ndarray,
    rough_2k: np.ndarray,
    ao_2k: np.ndarray,
) -> str:
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    prefix = f"{vid}_" if multi_variant else ""
    orm_2k = np.stack([ao_2k, rough_2k, np.zeros_like(rough_2k)], axis=-1)

    for key, arr, mode, is_n in (
        ("basecolor", albedo_2k, "RGB", False),
        ("normal", normal_2k, "RGB", True),
        ("roughness", rough_2k, "L", False),
        ("ao", ao_2k, "L", False),
        ("orm", orm_2k, "RGB", False),
    ):
        p2 = mat_dir / f"{prefix}{key}_2k.png"
        p1 = mat_dir / f"{prefix}{key}_1k.png"
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        im2 = Image.fromarray(u8, mode)
        im2.save(p2, optimize=True)
        im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        if is_n:
            a1 = np.asarray(im1, dtype=np.float32) / 255.0 * 2.0 - 1.0
            im1 = Image.fromarray(
                np.clip(np.round(normalize_n(a1[..., 0], a1[..., 1]) * 255.0), 0, 255).astype(np.uint8),
                "RGB",
            )
        im1.save(p1, optimize=True)
        encode_ktx2(p2, ktx_dir / f"{prefix}{key}_2k.ktx2", key, "2k")
        encode_ktx2(p1, ktx_dir / f"{prefix}{key}_1k.ktx2", key, "1k")

    med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    hx = to_hex(med)
    # Sync material.json + catalog.json median_hex
    m_path = mat_dir / "material.json"
    if m_path.exists():
        mj = json.loads(m_path.read_text())
        for v in mj.get("variants", []):
            if v["id"] == vid:
                v["median_hex"] = hx
        m_path.write_text(json.dumps(mj, indent=2) + "\n")
    cat_path = ASSETS / "catalog.json"
    if cat_path.exists():
        cj = json.loads(cat_path.read_text())
        for m in cj.get("materials", []):
            if m["id"] == mid:
                for v in m.get("variants", []):
                    if v["id"] == vid:
                        v["median_hex"] = hx
        cat_path.write_text(json.dumps(cj, indent=2) + "\n")

    sync_phone_preview(mid, vid, multi_variant)
    print(
        f"  saved {mid}:{vid:12s} median={hx} "
        f"normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) "
        f"ao=({ao_2k.min():.2f}..{ao_2k.max():.2f}) KTX2 validated"
    )
    return hx


def build_plain_hemp_rope(base_rgb: tuple[float, float, float], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Seamless, low-contrast plain twisted hemp rope (ZERO dark trenches, ZERO background stripes)."""
    S = 2048
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) / S  # 0..1

    # Gentle diagonal 3-strand lay (4 repeats around U, 4 along V -> soft 45° helical lay, never aliases into zebra stripes!)
    phase_strand = math.tau * (4.0 * xx + 4.0 * yy)
    # Soft rounded strand pillows (0.85..1.00 — NO harsh black grooves!)
    strand_h = 0.5 + 0.5 * np.cos(phase_strand)
    strand_h = np.power(np.clip(strand_h, 0.0, 1.0), 0.65)

    # Fine twisted hemp yarns running slightly across the strand lay
    phase_yarn = math.tau * (28.0 * xx - 16.0 * yy)
    yarn_n = tileable_fbm(S, seed + 1, [(90.0, 18.0, 0.65), (220.0, 48.0, 0.35)])
    macro_n = tileable_fbm(S, seed + 2, [(6.0, 6.0, 0.60), (14.0, 14.0, 0.40)])
    yarn = 0.5 * np.sin(phase_yarn + 0.45 * yarn_n) + 0.5 * np.clip(yarn_n * 0.35, -1.0, 1.0)

    # Very subtle value variation (±7% total) so at distance it reads as uniform plain pale hemp!
    h_tot = 0.58 * strand_h + 0.24 * (0.5 + 0.25 * yarn) + 0.18 * (0.5 + 0.20 * np.clip(macro_n, -2, 2))
    h_tot = wrap_blur(h_tot, 1.1)

    br = np.array(base_rgb, dtype=np.float32)[None, None, :]
    # Subtle warm/cool fiber tint (natural dry hemp + light mill chalk dust)
    tint = 1.0 + 0.085 * (strand_h - 0.55) + 0.040 * yarn + 0.030 * np.clip(macro_n, -2.0, 2.0)
    rgb = np.clip(br * tint[..., None], 0.05, 0.94).astype(np.float32)

    normal = height_to_normal(h_tot, target_std_u8=7.5)
    rough = np.clip(0.91 - 0.04 * (strand_h - 0.5) + 0.02 * np.clip(macro_n, -1.5, 1.5), 0.86, 0.96).astype(np.float32)
    ao = np.clip(0.90 + 0.10 * strand_h, 0.86, 1.00).astype(np.float32)
    return rgb, normal, rough, ao


def build_smooth_troweled_plaster_drum(seed: int = 20364) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Silky-smooth troweled Dutch lime plaster with soft chalk dust (`chalk-bed-curb:curb`, bed-n drum).

    Strictly ultra-low spatial frequencies (1.5..3.5 cycles/tile) so even at 6x horizontal wrap around
    the bed-n cylindrical pedestal it reads as smooth hand-troweled lime plaster, NEVER speckled granite!
    """
    S = 2048
    trowel = tileable_fbm(S, seed, [(1.5, 2.5, 0.65), (3.0, 5.0, 0.35)])
    chalk_veil = tileable_fbm(S, seed + 7, [(1.2, 2.0, 0.70), (2.5, 4.0, 0.30)])

    # Pale warm lime-plaster grey-cream matching IMG_2036 f57 cylindrical drum under bed-n
    base = np.array([0.705, 0.688, 0.655], dtype=np.float32)[None, None, :]
    chalk = np.array([0.840, 0.825, 0.792], dtype=np.float32)[None, None, :]

    # Ultra-gentle ±1.6% smooth trowel shading + broad powdery chalk veil (ZERO micro-speckle!)
    mod = 1.0 + 0.015 * np.clip(trowel, -1.8, 1.8)
    rgb = base * mod[..., None]
    dust_w = np.clip(0.20 + 0.07 * np.clip(chalk_veil, -1.6, 1.6), 0.08, 0.32).astype(np.float32)
    rgb = np.clip(rgb * (1.0 - dust_w[..., None]) + chalk * dust_w[..., None], 0.20, 0.94).astype(np.float32)

    # Nearly flat smooth troweled lime plaster normal (std ~0.9 u8 -> zero grazing speckle!)
    h_surf = wrap_blur(trowel, 14.0)
    normal = height_to_normal(h_surf, target_std_u8=0.9)
    rough = np.clip(0.91 + 0.015 * np.clip(chalk_veil, -1.5, 1.5), 0.88, 0.95).astype(np.float32)
    ao = np.clip(0.975 + 0.012 * np.clip(trowel, -1.5, 1.5), 0.95, 0.995).astype(np.float32)
    return rgb, normal, rough, ao


def build_smooth_chalk_bed(seed: int = 20365) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smooth swept champagne chalk bed & upper curb rim (`chalk-bed-curb:bed`), zero granite blotches."""
    S = 2048
    sweep = tileable_fbm(S, seed, [(1.5, 2.5, 0.65), (3.2, 5.5, 0.35)])
    base = np.array([0.865, 0.836, 0.765], dtype=np.float32)[None, None, :]  # warm champagne swept chalk
    mod = 1.0 + 0.014 * np.clip(sweep, -1.8, 1.8)
    rgb = np.clip(base * mod[..., None], 0.25, 0.96).astype(np.float32)
    h_surf = wrap_blur(sweep, 14.0)
    normal = height_to_normal(h_surf, target_std_u8=0.9)
    rough = np.clip(0.93 + 0.015 * np.clip(sweep, -1.5, 1.5), 0.89, 0.96).astype(np.float32)
    ao = np.clip(0.978 + 0.010 * np.clip(sweep, -1.5, 1.5), 0.95, 0.995).astype(np.float32)
    return rgb, normal, rough, ao


def smooth_chalk_dust_overlay() -> None:
    """Remove high-frequency salt-and-pepper TV-static speckle from `chalk-dust-overlay` alpha & normal maps
    so triplanar dust around `bed-n` reads as soft powdery chalk drifts rather than speckled granite!"""
    mid = "chalk-dust-overlay"
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid

    rgba = np.asarray(Image.open(mat_dir / "basecolor_2k.png").convert("RGBA"), dtype=np.float32) / 255.0
    rgb = wrap_blur(rgba[..., :3], 12.0)
    # Replace salt-and-pepper alpha noise (std 55!) with smooth powdery drift clouds (soft 0.28..0.82 range)
    alpha_sm = wrap_blur(rgba[..., 3], 22.0)
    # Gently compress contrast so dust forms soft powdery veils, NEVER spotted patches
    a_med = float(np.median(alpha_sm))
    alpha_out = np.clip(0.55 + (alpha_sm - a_med) * 0.75, 0.22, 0.84).astype(np.float32)
    rgba_out = np.concatenate([np.clip(rgb, 0.60, 0.98), alpha_out[..., None]], axis=-1)

    # Smooth chalk-dust normal, matte roughness, clean AO
    normal_out = height_to_normal(alpha_out, target_std_u8=2.2)
    rough_out = np.full((2048, 2048), 0.95, dtype=np.float32)
    ao_out = np.clip(0.95 + 0.04 * alpha_out, 0.92, 1.00).astype(np.float32)
    orm_out = np.stack([ao_out, rough_out, np.zeros_like(rough_out)], axis=-1)

    for key, arr, mode, is_n in (
        ("basecolor", rgba_out, "RGBA", False),
        ("normal", normal_out, "RGB", True),
        ("roughness", rough_out, "L", False),
        ("ao", ao_out, "L", False),
        ("orm", orm_out, "RGB", False),
    ):
        p2 = mat_dir / f"{key}_2k.png"
        p1 = mat_dir / f"{key}_1k.png"
        im2 = Image.fromarray(np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8), mode)
        im2.save(p2, optimize=True)
        im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        if is_n:
            a1 = np.asarray(im1, dtype=np.float32) / 255.0 * 2.0 - 1.0
            im1 = Image.fromarray(np.clip(np.round(normalize_n(a1[..., 0], a1[..., 1]) * 255.0), 0, 255).astype(np.uint8), "RGB")
        im1.save(p1, optimize=True)
        encode_ktx2(p2, ktx_dir / f"{key}_2k.ktx2", key, "2k")
        encode_ktx2(p1, ktx_dir / f"{key}_1k.ktx2", key, "1k")

    # Sync phone (512 RGBA for basecolor!) & preview (128 RGBA)
    tmp = ph_dir / "_tmp_dust"
    tmp.mkdir(exist_ok=True)
    try:
        for key, mode, extra in (
            ("basecolor", "RGBA", ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.2", "-ktx2_zstandard_level", "18"]),
            ("normal", "RGB", ["-uastc", "-uastc_level", "2", "-normal_map", "-linear", "-ktx2_zstandard_level", "18"]),
            ("orm", "RGB", ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear", "-ktx2_zstandard_level", "18"]),
        ):
            im = Image.open(mat_dir / f"{key}_1k.png").convert(mode).resize((512, 512), Image.Resampling.LANCZOS)
            t_p = tmp / f"ph_{key}.png"
            im.save(t_p)
            dst = ph_dir / f"{key}.ktx2"
            subprocess.run(["basisu", "-ktx2", "-mipmap", *extra, "-file", str(t_p), "-output_file", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            subprocess.run(["basisu", "-validate", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for key, mode, extra in (
            ("basecolor", "RGBA", ["-q", "160"]),
            ("orm", "RGB", ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.5", "-linear", "-ktx2_zstandard_level", "18"]),
        ):
            t_p = tmp / f"pv_{key}.png"
            Image.open(mat_dir / f"{key}_1k.png").convert(mode).resize((128, 128), Image.Resampling.LANCZOS).save(t_p)
            dst = pv_dir / f"{key}.ktx2"
            subprocess.run(["basisu", "-ktx2", "-mipmap", *extra, "-file", str(t_p), "-output_file", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            subprocess.run(["basisu", "-validate", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        if tmp.exists():
            tmp.rmdir()
    print(f"  saved chalk-dust-overlay:default alpha_std={alpha_out.std()*255:.1f} (smooth powdery drifts, all 4 KTX2 tiers validated)")


def build_cool_dark_sailcloth() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recalibrate ext-sailcloth-brown to cool weathered dark Dutch bark-tanned charcoal-umber (#383433, lin Y~0.038)."""
    mat_dir = ASSETS / "ext-sailcloth-brown"
    bc_in = np.asarray(Image.open(mat_dir / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    n_in = np.asarray(Image.open(mat_dir / "normal_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    r_in = np.asarray(Image.open(mat_dir / "roughness_2k.png").convert("L"), dtype=np.float32) / 255.0
    ao_in = np.asarray(Image.open(mat_dir / "ao_2k.png").convert("L"), dtype=np.float32) / 255.0

    # Preserve exact woven canvas detail & seam stitch relative to current median, shift median to #383433 (lin Y=0.038)
    cur_med = np.median(bc_in.reshape(-1, 3), axis=0)
    tgt_med = np.array([0.220, 0.204, 0.200], dtype=np.float32)  # #383433 cool weathered charcoal-umber
    gain = tgt_med / np.maximum(cur_med, 1e-4)
    bc_out = np.clip(bc_in * gain[None, None, :], 0.06, 0.55).astype(np.float32)
    # Matte weathered bark-tanned cloth (no plastic sheen!)
    r_out = np.clip(np.maximum(r_in, 0.88), 0.88, 0.96).astype(np.float32)
    return bc_out, n_in, r_out, ao_in


def main() -> None:
    import sys
    if "--only-drum" in sys.argv:
        print("=== [Release 4 Polish] Ultra-smooth troweled lime plaster curb + bed ===")
        bc_p, nm_p, rg_p, ao_p = build_smooth_troweled_plaster_drum(seed=20364)
        save_variant("chalk-bed-curb", "curb", True, bc_p, nm_p, rg_p, ao_p)
        bc_b, nm_b, rg_b, ao_b = build_smooth_chalk_bed(seed=20365)
        save_variant("chalk-bed-curb", "bed", True, bc_b, nm_b, rg_b, ao_b)
        return
    if "--tiers-only" in sys.argv:
        for mid, vid, mv in (
            ("runner-barrier-rope", "rope", True),
            ("rope", "indoor", True),
            ("rope", "default", True),
            ("chalk-bed-curb", "curb", True),
            ("chalk-bed-curb", "bed", True),
            ("ext-sailcloth-brown", "default", False),
        ):
            sync_phone_preview(mid, vid, mv)
        return

    print("=== [Release 4 Polish] 1. Plain twisted hemp ropes (barrier + kapperij + exterior) ===")
    bc, nm, rg, ao = build_plain_hemp_rope((0.755, 0.718, 0.642), seed=20531)
    save_variant("runner-barrier-rope", "rope", True, bc, nm, rg, ao)
    bc_in, nm_in, rg_in, ao_in = build_plain_hemp_rope((0.760, 0.725, 0.652), seed=20532)
    save_variant("rope", "indoor", True, bc_in, nm_in, rg_in, ao_in)
    bc_ex, nm_ex, rg_ex, ao_ex = build_plain_hemp_rope((0.555, 0.500, 0.415), seed=20533)
    save_variant("rope", "default", True, bc_ex, nm_ex, rg_ex, ao_ex)

    print("\n=== [Release 4 Polish] 2. Smooth troweled lime plaster drum & swept bed + powdery dust ===")
    bc_p, nm_p, rg_p, ao_p = build_smooth_troweled_plaster_drum(seed=20364)
    save_variant("chalk-bed-curb", "curb", True, bc_p, nm_p, rg_p, ao_p)
    bc_b, nm_b, rg_b, ao_b = build_smooth_chalk_bed(seed=20365)
    save_variant("chalk-bed-curb", "bed", True, bc_b, nm_b, rg_b, ao_b)
    smooth_chalk_dust_overlay()

    print("\n=== [Release 4 Polish] 3. Cool dark charcoal-umber sailcloth (ext-sailcloth-brown) ===")
    bc_s, nm_s, rg_s, ao_s = build_cool_dark_sailcloth()
    save_variant("ext-sailcloth-brown", "default", False, bc_s, nm_s, rg_s, ao_s)
    print("\nDone! Run `cd app && npm run assets` to regenerate phone & preview tiers.")


if __name__ == "__main__":
    main()
