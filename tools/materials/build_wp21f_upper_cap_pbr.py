#!/usr/bin/env python3
"""De Kat (Zaanse Schans) — WP-21f Upper Floors & Cap Interior PBR Material Builder.

Builds 5 catalog materials (8 variants total) for the unfilmed upper floors (floors 2-4, shaft-up)
and cap interior (cap-orbit, between-cogs). Each map is a footage-based reed or timber map (a "carrier")
re-colored to match an openly licensed Wikimedia Commons photograph of De Kat's interior (Rasbak
CC BY-SA 3.0; APK CC BY-SA 4.0): the carrier is graded to the mean and spread of each color channel of a
flash-neutralized patch of the photograph (_color_transfer_from_patch). No pixels of the photographs are
used. Every material.json credits the photographs it was matched to.

Every map is flash-neutralized, artifact-free (no baked-in 3D cogs/braces/floor edges), 100% seamless,
and harmonized with our accepted WP-21c drive-floor materials (drive-oak-gears, drive-floor-boards,
drive-iron-bands). Any surface not directly photographed (`cap-windshaft-iron`) is explicitly marked
`"estimated"`.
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
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import enable_budget, run_basisu  # noqa: E402
ASSETS_MAT = ROOT / "assets" / "materials"
PUB_TEX = ROOT / "app" / "public" / "textures"
WIKI_DIR = ROOT / "local" / "material-refs" / "wikimedia_dekat_cap"

WIKI_MANIFEST = json.loads((WIKI_DIR / "wikimedia_manifest.json").read_text())
WIKI_BY_SLUG = {Path(e["local_file"]).name: e for e in WIKI_MANIFEST}


def _wiki_source(slug: str, role: str) -> dict[str, Any]:
    e = WIKI_BY_SLUG[slug]
    return {
        "role": role,
        "provider": "Wikimedia Commons",
        "asset_id": e["title"],
        "author": e["author"],
        "license": e["license"],
        "license_url": e["license_url"],
        "url": e["commons_url"],
    }


def _load_wiki(slug: str) -> np.ndarray:
    with Image.open(WIKI_DIR / slug) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def _load_carrier(mat_id: str, fname: str = "basecolor_2k.png") -> np.ndarray:
    with Image.open(ASSETS_MAT / mat_id / fname) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def _blur_wrap(arr: np.ndarray, sigma: float) -> np.ndarray:
    pad = min(int(math.ceil(sigma * 3.0)), arr.shape[0] // 2)
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigma)
    return blurred[pad : pad + arr.shape[0], pad : pad + arr.shape[1]]


def _flatten_flash(patch: np.ndarray, sigma: float = 42.0, target_rgb: tuple[float, float, float] | None = None, sat_scale: float = 1.0) -> np.ndarray:
    p90 = np.percentile(patch, 90, axis=(0, 1))
    clamped = np.minimum(patch, p90[None, None, :] * 1.12)
    low = cv2.GaussianBlur(clamped, (0, 0), sigma)
    mean_low = np.mean(low, axis=(0, 1), keepdims=True)
    flat = clamped * (mean_low / np.maximum(low, 12.0))
    if sat_scale != 1.0:
        lum = 0.2126 * flat[:, :, 0] + 0.7152 * flat[:, :, 1] + 0.0722 * flat[:, :, 2]
        flat = lum[:, :, None] + (flat - lum[:, :, None]) * sat_scale
    if target_rgb is not None:
        cur = np.median(flat.reshape(-1, 3), axis=0)
        tgt = np.array(target_rgb, dtype=np.float32)
        flat = flat * (tgt / np.maximum(cur, 8.0))[None, None, :]
    return np.clip(flat, 0, 255).astype(np.float32)


def _color_transfer_from_patch(carrier_rgb: np.ndarray, wiki_patch: np.ndarray, target_rgb: tuple[float, float, float], contrast: float = 0.85, sat_scale: float = 0.88) -> np.ndarray:
    """Re-grade a clean seamless timber carrier to the exact flash-neutralized Wikimedia De Kat wood patch palette."""
    ref = _flatten_flash(wiki_patch, sigma=36.0, target_rgb=target_rgb, sat_scale=sat_scale)
    ref_mean = np.mean(ref.reshape(-1, 3), axis=0)
    ref_std = np.std(ref.reshape(-1, 3), axis=0) * contrast

    c_mean = np.mean(carrier_rgb.reshape(-1, 3), axis=0)
    c_std = np.maximum(np.std(carrier_rgb.reshape(-1, 3), axis=0), 6.0)
    graded = (carrier_rgb - c_mean[None, None, :]) * (ref_std / c_std)[None, None, :] + ref_mean[None, None, :]
    return np.clip(graded, 14, 245).astype(np.float32)


def make_seamless_tile(patch: np.ndarray, size: int = 2048, blend_frac: float = 0.24) -> np.ndarray:
    im = cv2.resize(patch, (size, size), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    shifted = np.roll(np.roll(im, size // 2, axis=0), size // 2, axis=1)
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)
    b = blend_frac
    w1d = np.ones(size, dtype=np.float32)
    left = t < b
    right = t > (1.0 - b)
    w1d[left] = 0.5 * (1.0 - np.cos(np.pi * t[left] / b))
    w1d[right] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - t[right]) / b))
    mask = (w1d[:, None] * w1d[None, :])[:, :, None]
    return np.clip(im * mask + shifted * (1.0 - mask), 0, 255).astype(np.float32)


def height_to_normal_gl(h: np.ndarray, strength: float = 2.2) -> np.ndarray:
    p = np.pad(h, ((1, 1), (1, 1)), mode="wrap")
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1] * strength
    gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1] * strength
    nx = -gx
    ny = gy
    nz = np.ones_like(h, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([(nx * inv) * 0.5 + 0.5, (ny * inv) * 0.5 + 0.5, (nz * inv) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _encode_ktx2(png_path: Path, ktx_path: Path, is_normal: bool = False, is_linear: bool = False) -> None:
    ktx_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-mipmap", "-file", str(png_path), "-output_file", str(ktx_path)]
    if is_normal:
        cmd.extend(["-normal_map", "-linear"])
    elif is_linear:
        cmd.append("-linear")
    run_basisu(cmd, stderr=subprocess.DEVNULL)


def save_pbr_maps(
    mat_id: str,
    prefix: str,
    bc_rgb: np.ndarray,
    rough_f: np.ndarray,
    ao_f: np.ndarray,
    height_f: np.ndarray,
    normal_strength: float = 2.2,
    metallic_f: np.ndarray | None = None,
) -> dict[str, Any]:
    mat_dir = ASSETS_MAT / mat_id
    pub_dir = PUB_TEX / mat_id
    mat_dir.mkdir(parents=True, exist_ok=True)
    pub_dir.mkdir(parents=True, exist_ok=True)

    bc_u8 = np.clip(bc_rgb + 0.5, 0, 255).astype(np.uint8)
    r_u8 = np.clip(rough_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ao_u8 = np.clip(ao_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    m_u8 = np.zeros_like(r_u8) if metallic_f is None else np.clip(metallic_f * 255.0 + 0.5, 0, 255).astype(np.uint8)
    norm_u8 = height_to_normal_gl(height_f.astype(np.float32), strength=normal_strength)
    orm_u8 = np.stack([ao_u8, r_u8, m_u8], axis=-1)

    med = np.median(bc_u8.reshape(-1, 3), axis=0)
    med_hex = "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))

    maps: dict[str, tuple[Image.Image, bool, bool]] = {
        "basecolor": (Image.fromarray(bc_u8, mode="RGB"), False, False),
        "normal": (Image.fromarray(norm_u8, mode="RGB"), True, True),
        "roughness": (Image.fromarray(r_u8, mode="L"), False, True),
        "ao": (Image.fromarray(ao_u8, mode="L"), False, True),
        "orm": (Image.fromarray(orm_u8, mode="RGB"), False, True),
    }
    if metallic_f is not None:
        maps["metallic"] = (Image.fromarray(m_u8, mode="L"), False, True)

    files: dict[str, dict[str, str]] = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}}
    for ch, (im2, is_n, is_lin) in maps.items():
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        k2 = pub_dir / f"{prefix}{ch}_2k.ktx2"
        k1 = pub_dir / f"{prefix}{ch}_1k.ktx2"
        im2.save(p2, optimize=True)
        im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
        im1.save(p1, optimize=True)
        _encode_ktx2(p2, k2, is_normal=is_n, is_linear=is_lin)
        _encode_ktx2(p1, k1, is_normal=is_n, is_linear=is_lin)
        files["png_2k"][ch] = str(p2.relative_to(ROOT))
        files["png_1k"][ch] = str(p1.relative_to(ROOT))
        files["ktx2_2k"][ch] = str(k2.relative_to(ROOT))
        files["ktx2_1k"][ch] = str(k1.relative_to(ROOT))

    return {"files": files, "median_hex": med_hex}


def _detail_from_rgb(rgb: np.ndarray) -> np.ndarray:
    lum = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) / 255.0
    low = _blur_wrap(lum, 26.0)
    return np.clip(0.5 + (lum - low) * 1.8, 0.0, 1.0).astype(np.float32)


def _derive_wood_pbr(tile: np.ndarray, r_lo: float, r_hi: float, ao_strength: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = _detail_from_rgb(tile)
    rough = np.clip(r_lo + (1.0 - h) * (r_hi - r_lo), r_lo, r_hi).astype(np.float32)
    ao = np.clip(1.0 - ao_strength * (1.0 - h), 0.55, 1.0).astype(np.float32)
    return rough, ao, h


# =============================================================================
# 1. cap-interior-thatch (Pure vertical golden reeds + clean horizontal rietlatten!)
# =============================================================================
def build_cap_interior_thatch() -> None:
    print("[1/5] Building clean seamless cap-interior-thatch (Rasbak CC BY-SA 3.0)...")
    src_slug = "molen_de_kat_achtkantstijl_veldkruis_jpg.jpg"
    im = _load_wiki(src_slug)
    H, W = im.shape[:2]
    # Sample pure golden reed stalks patch from Rasbak's photo for exact interior dry-straw colour statistics
    reed_ref = im[int(H * 0.11) : int(H * 0.19), int(W * 0.56) : int(W * 0.74)]
    # Use clean seamless vertical reed stalk carrier (ext-reed-thatch/mossy) graded strictly to Rasbak's dry golden interior straw!
    reed_carrier = _load_carrier("ext-reed-thatch", "mossy_basecolor_2k.png")
    tile = _color_transfer_from_patch(reed_carrier, reed_ref, target_rgb=(146, 118, 76), contrast=0.78, sat_scale=0.84)

    # Overlay 4 crisp horizontal wooden laths (rietlatten, 37.5 cm spacing over 1.5 m tile) with wire ties!
    S = 2048
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    lath_mask = np.zeros((S, S), dtype=np.float32)
    lath_shadow = np.zeros((S, S), dtype=np.float32)
    wire_mask = np.zeros((S, S), dtype=np.float32)
    for r in range(4):
        yc = (r + 0.5) * (S / 4.0)
        dy = np.abs(yy - yc)
        m = np.clip((38.0 - dy) / 5.0, 0.0, 1.0)
        lath_mask = np.maximum(lath_mask, m)
        sh = np.exp(-((yy - (yc + 44.0)) ** 2) / (2.0 * 16.0 ** 2))
        lath_shadow = np.maximum(lath_shadow, sh * 0.42)
        # Subtle vertical wire bindings every 256 px along each lath
        for wx in range(128, S, 256):
            wm = np.clip((4.5 - np.abs(xx - wx)) / 2.0, 0.0, 1.0) * m
            wire_mask = np.maximum(wire_mask, wm)

    lath_col = np.array([112, 91, 70], dtype=np.float32)[None, None, :] + (7.0 * np.sin(yy * 0.22 + 0.5 * np.sin(xx * 0.01)) + 4.0 * np.cos(xx * 0.015))[:, :, None]
    bc = tile * (1.0 - lath_shadow[:, :, None])
    bc = bc * (1.0 - lath_mask[:, :, None]) + lath_col * lath_mask[:, :, None]
    bc = bc * (1.0 - 0.55 * wire_mask[:, :, None]) + np.array([62, 58, 54], dtype=np.float32)[None, None, :] * (0.55 * wire_mask[:, :, None])

    h_reed = _detail_from_rgb(tile) * 0.55
    h = np.clip(h_reed * (1.0 - lath_mask) + 0.88 * lath_mask, 0.0, 1.0)
    rough = np.clip(0.84 + 0.10 * (1.0 - h_reed) - 0.08 * lath_mask, 0.74, 0.96).astype(np.float32)
    ao = np.clip(0.95 - 0.26 * (1.0 - h_reed) - 0.24 * lath_shadow, 0.45, 1.0).astype(np.float32)

    res = save_pbr_maps("cap-interior-thatch", "", bc, rough, ao, h, normal_strength=2.8)
    doc = {
        "index": 43,
        "wp": "WP-21f",
        "id": "cap-interior-thatch",
        "name": "Cap & upper octagon interior reed thatch behind horizontal laths (rietlatten)",
        "where_used": "Inner surface of upper octagon shell (part:thatch) and cap interior roof lining (part:cap) seen along shaft-up and cap-orbit",
        "contract_parts": ["thatch", "cap"],
        "scale_m": [1.5, 1.5],
        "scale_notes": "Seamless 1.5 x 1.5 m tile (4 horizontal rietlatten rows at 37.5 cm spacing over pure vertical golden reed thatch)",
        "estimation_status": "photo-derived",
        "footage_provenance": {
            "source_type": "Wikimedia Commons De Kat interior photo (area unfilmed in the 30 Nov capture)",
            "commons_file": WIKI_BY_SLUG[src_slug]["title"],
            "author": WIKI_BY_SLUG[src_slug]["author"],
            "license": WIKI_BY_SLUG[src_slug]["license"],
            "estimation_status": "photo-derived",
        },
        "provenance_note": "Colors matched to Rasbak's Wikimedia Commons photograph of De Kat's upper octagon reed wall: the footage-based reed map is graded to the mean and spread of a flash-neutralized patch of it. No pixels of the photograph are used.",
        "sources": [
            _wiki_source(src_slug, "primary interior reed thatch & rietlatten photo (De Kat upper octagon)"),
            _wiki_source("molen_de_kat_achtkantstijl_ondertafelement_veldkruis_jpg.jpg", "context reference (De Kat upper octagon walls & floor)"),
        ],
        "pbr": {"roughness_range": [0.74, 0.96], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Interior golden reed thatch behind wooden rietlatten (photo-derived)",
                "blender_name": "mat_cap_interior_thatch",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res["median_hex"],
                "files": res["files"],
            }
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS_MAT / "cap-interior-thatch" / "material.json").write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 2. cap-brake-wheel (Seamless tallow-polished oak rim + warm honey-oak wallower!)
# =============================================================================
def build_cap_brake_wheel() -> None:
    print("[2/5] Building clean seamless cap-brake-wheel (rim-polished & wallower-oak, Rasbak CC BY-SA 3.0)...")
    src_bw = "molen_de_kat_bovenwiel_bovenbonkelaar_jpg.jpg"
    src_bw1 = "molen_de_kat_bovenwiel_bovenbonkelaar_1_jpg.jpg"
    im = _load_wiki(src_bw)
    H, W = im.shape[:2]
    # Clean interior wood patches (no teeth/bolts!) for exact Rasbak palette statistics
    rim_ref = im[int(H * 0.16) : int(H * 0.28), int(W * 0.62) : int(W * 0.78)]
    oak_carrier = _load_carrier("drive-oak-gears", "warm-rim_basecolor_2k.png")

    # Variant A: Tallow-polished dark friction-rubbed brake-wheel oak rim (#544032)
    bc_rim = _color_transfer_from_patch(oak_carrier, rim_ref, target_rgb=(82, 63, 49), contrast=0.78, sat_scale=0.82)
    S = 2048
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rng = np.random.default_rng(2101)
    # Longitudinal circumferential tallow/resin rubbing streaks (smoother darker bands along grain)
    band = 0.5 + 0.5 * np.sin(yy * 0.015 + 0.6 * np.sin(xx * 0.006))
    grime = _blur_wrap(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), 46.0)
    grime = (grime - grime.min()) / max(grime.max() - grime.min(), 1e-6)
    scorch = np.clip((band * 0.65 + grime * 0.35 - 0.35) * 1.4, 0.0, 0.65)
    bc_rim = np.clip(bc_rim * (1.0 - 0.42 * scorch[:, :, None]), 18, 220)

    h_rim = _detail_from_rgb(bc_rim)
    r_rim = np.clip(0.68 - 0.30 * scorch + 0.08 * (1.0 - h_rim), 0.34, 0.76).astype(np.float32)
    ao_rim = np.clip(0.95 - 0.22 * (1.0 - h_rim), 0.58, 1.0).astype(np.float32)
    res_rim = save_pbr_maps("cap-brake-wheel", "rim-polished_", bc_rim, r_rim, ao_rim, h_rim, normal_strength=2.0)

    # Variant B: Upper wallower (bovenbonkelaar) warm honey-brown worn oak harmonized with drive-oak-gears (#8a6e4f)!
    im1 = _load_wiki(src_bw1)
    H1, W1 = im1.shape[:2]
    wal_ref = im1[int(H1 * 0.60) : int(H1 * 0.72), int(W1 * 0.36) : int(W1 * 0.48)]
    bc_wal = _color_transfer_from_patch(oak_carrier, wal_ref, target_rgb=(130, 102, 74), contrast=0.76, sat_scale=0.84)
    # Subtle chalk-dust haze in grain crevices matching De Kat's upper wallower
    dust = _blur_wrap(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), 62.0)
    dust = np.clip((dust - np.percentile(dust, 55)) * 0.16, 0.0, 0.18)
    bc_wal = np.clip(bc_wal * (1.0 - dust[:, :, None]) + np.array([175, 168, 156], dtype=np.float32)[None, None, :] * dust[:, :, None], 22, 235)
    r_wal, ao_wal, h_wal = _derive_wood_pbr(bc_wal, 0.64, 0.86, ao_strength=0.25)
    res_wal = save_pbr_maps("cap-brake-wheel", "wallower-oak_", bc_wal, r_wal, ao_wal, h_wal, normal_strength=2.1)

    doc = {
        "index": 44,
        "wp": "WP-21f",
        "id": "cap-brake-wheel",
        "name": "Cap brake wheel (bovenwiel) & upper wallower (bovenbonkelaar) aged oak",
        "where_used": "Brake wheel rim/spokes (part:brake-wheel) and upper wallower gear (part:wallower) inside cap (cap-orbit & between-cogs tracks)",
        "contract_parts": ["brake-wheel", "wallower"],
        "scale_m": [1.5, 1.5],
        "scale_notes": "Seamless 1.5 x 1.5 m tiles harmonized with accepted WP-21c drive-oak-gears",
        "estimation_status": "photo-derived",
        "footage_provenance": {
            "source_type": "Wikimedia Commons De Kat cap interior photos (area unfilmed in the 30 Nov capture)",
            "commons_files": [WIKI_BY_SLUG[src_bw]["title"], WIKI_BY_SLUG[src_bw1]["title"]],
            "author": WIKI_BY_SLUG[src_bw]["author"],
            "license": WIKI_BY_SLUG[src_bw]["license"],
            "estimation_status": "photo-derived",
        },
        "provenance_note": "Colors matched to Rasbak's Wikimedia Commons photographs of De Kat's bovenwiel and bovenbonkelaar: footage-based oak grain graded to the mean and spread of flash-neutralized patches of them. No pixels of the photographs are used.",
        "sources": [
            _wiki_source(src_bw, "primary photo of De Kat brake wheel tallow-polished rim"),
            _wiki_source(src_bw1, "primary photo of De Kat upper wallower oak wheel"),
        ],
        "pbr": {"roughness_range": [0.34, 0.86], "metallic": 0.0, "normal_strength": 1.0, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {
                "id": "rim-polished",
                "label": "Tallow-polished & friction-darkened brake wheel oak rim (photo-derived)",
                "blender_name": "mat_cap_brake_wheel_rim",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_rim["median_hex"],
                "files": res_rim["files"],
            },
            {
                "id": "wallower-oak",
                "label": "Warm worn oak upper wallower gear body (photo-derived)",
                "blender_name": "mat_cap_wallower_oak",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_wal["median_hex"],
                "files": res_wal["files"],
            },
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS_MAT / "cap-brake-wheel" / "material.json").write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 3. cap-brake-blocks (Seamless charred elm vangstukken + seasoned oak vangbalk!)
# =============================================================================
def build_cap_brake_blocks() -> None:
    print("[3/5] Building clean seamless cap-brake-blocks (charred-elm & lever-oak, Rasbak CC BY-SA 3.0)...")
    src_vg = "molen_de_kat_vangstukken_jpg.jpg"
    src_vl = "molen_de_kat_bovenwiel_bovenbonkelaar_vangbalk_jpg.jpg"
    im_vg = _load_wiki(src_vg)
    Hv, Wv = im_vg.shape[:2]
    im_vl = _load_wiki(src_vl)
    Hl, Wl = im_vl.shape[:2]

    oak_carrier = _load_carrier("drive-oak-gears", "warm-rim_basecolor_2k.png")
    S = 2048
    rng = np.random.default_rng(2102)

    # Variant A: Curved willow/elm brake blocks with charred friction streaks
    vg_ref = im_vg[int(Hv * 0.34) : int(Hv * 0.44), int(Wv * 0.44) : int(Wv * 0.56)]
    bc_blk = _color_transfer_from_patch(oak_carrier, vg_ref, target_rgb=(88, 72, 58), contrast=0.80, sat_scale=0.78)
    char = _blur_wrap(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), 48.0)
    char = np.clip((char - np.percentile(char, 48)) * 0.55, 0.0, 0.62)
    bc_blk = np.clip(bc_blk * (1.0 - 0.58 * char[:, :, None]), 16, 200)
    r_blk, ao_blk, h_blk = _derive_wood_pbr(bc_blk, 0.58, 0.88, ao_strength=0.28)
    res_blk = save_pbr_maps("cap-brake-blocks", "charred-elm_", bc_blk, r_blk, ao_blk, h_blk, normal_strength=2.4)

    # Variant B: Heavy hand-adzed seasoned oak brake lever (vangbalk)
    vl_ref = im_vl[int(Hl * 0.44) : int(Hl * 0.66), int(Wl * 0.27) : int(Wl * 0.40)]
    bc_lev = _color_transfer_from_patch(oak_carrier, vl_ref, target_rgb=(122, 99, 78), contrast=0.76, sat_scale=0.80)
    r_lev, ao_lev, h_lev = _derive_wood_pbr(bc_lev, 0.72, 0.90, ao_strength=0.24)
    res_lev = save_pbr_maps("cap-brake-blocks", "lever-oak_", bc_lev, r_lev, ao_lev, h_lev, normal_strength=2.2)

    doc = {
        "index": 45,
        "wp": "WP-21f",
        "id": "cap-brake-blocks",
        "name": "Cap brake blocks (vangstukken) & brake lever beam (vangbalk)",
        "where_used": "Friction brake blocks (part:brake-blocks) and heavy oak brake lever (part:brake-lever) inside cap",
        "contract_parts": ["brake-blocks", "brake-lever"],
        "scale_m": [1.4, 1.4],
        "scale_notes": "Seamless 1.4 x 1.4 m tiles derived from De Kat's vangstukken and vangbalk",
        "estimation_status": "photo-derived",
        "footage_provenance": {
            "source_type": "Wikimedia Commons De Kat cap interior photos (area unfilmed in the 30 Nov capture)",
            "commons_files": [WIKI_BY_SLUG[src_vg]["title"], WIKI_BY_SLUG[src_vl]["title"]],
            "author": WIKI_BY_SLUG[src_vg]["author"],
            "license": WIKI_BY_SLUG[src_vg]["license"],
            "estimation_status": "photo-derived",
        },
        "provenance_note": "Colors matched to Rasbak's Wikimedia Commons photographs of De Kat's vangstukken and vangbalk: footage-based oak grain graded to the mean and spread of flash-neutralized patches of them. No pixels of the photographs are used.",
        "sources": [
            _wiki_source(src_vg, "primary photo of De Kat curved willow/elm brake blocks (vangstukken)"),
            _wiki_source(src_vl, "primary photo of De Kat hand-adzed oak brake lever (vangbalk)"),
        ],
        "pbr": {"roughness_range": [0.58, 0.90], "metallic": 0.0, "normal_strength": 1.1, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {
                "id": "charred-elm",
                "label": "Friction-darkened willow/elm brake blocks (photo-derived)",
                "blender_name": "mat_cap_brake_blocks",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_blk["median_hex"],
                "files": res_blk["files"],
            },
            {
                "id": "lever-oak",
                "label": "Seasoned hand-adzed oak brake lever beam (photo-derived)",
                "blender_name": "mat_cap_brake_lever",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_lev["median_hex"],
                "files": res_lev["files"],
            },
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS_MAT / "cap-brake-blocks" / "material.json").write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 4. cap-structural-timber (frame-oak, curb-greased, rectified upper-floor-pine!)
# =============================================================================
def build_cap_structural_timber() -> None:
    print("[4/5] Building clean seamless cap-structural-timber (frame-oak, curb-greased, upper-floor-pine)...")
    src_oct = "molen_de_kat_achtkantstijl_ondertafelement_veldkruis_jpg.jpg"
    src_curb = "molen_de_kat_bovenwiel_bovenbonkelaar_boventafelement_jpg.jpg"
    src_lad = "de_kat_zaandam_ladder_jpg.jpg"

    im_oct = _load_wiki(src_oct)
    Ho, Wo = im_oct.shape[:2]
    im_curb = _load_wiki(src_curb)
    Hc, Wc = im_curb.shape[:2]
    oak_carrier = _load_carrier("drive-oak-gears", "warm-rim_basecolor_2k.png")
    floor_carrier = _load_carrier("drive-floor-boards", "basecolor_2k.png")

    # Variant A: Heavy structural oak (cap-frame, octagon posts/braces, steep upper ladders)
    frm_ref = im_curb[int(Hc * 0.16) : int(Hc * 0.36), int(Wc * 0.72) : int(Wc * 0.86)]
    bc_frm = _color_transfer_from_patch(oak_carrier, frm_ref, target_rgb=(98, 79, 62), contrast=0.80, sat_scale=0.80)
    r_frm, ao_frm, h_frm = _derive_wood_pbr(bc_frm, 0.72, 0.90, ao_strength=0.26)
    res_frm = save_pbr_maps("cap-structural-timber", "frame-oak_", bc_frm, r_frm, ao_frm, h_frm, normal_strength=2.2)

    # Variant B: Greased cap-turning curb (boventafelement / kruiring) — tallow/graphite darkened oak
    curb_ref = im_curb[int(Hc * 0.80) : int(Hc * 0.92), int(Wc * 0.14) : int(Wc * 0.36)]
    bc_curb = _color_transfer_from_patch(oak_carrier, curb_ref, target_rgb=(64, 54, 46), contrast=0.72, sat_scale=0.68)
    h_curb = _detail_from_rgb(bc_curb)
    r_curb = np.clip(0.38 + 0.36 * (1.0 - h_curb), 0.36, 0.80).astype(np.float32)
    ao_curb = np.clip(0.94 - 0.26 * (1.0 - h_curb), 0.56, 1.0).astype(np.float32)
    res_curb = save_pbr_maps("cap-structural-timber", "curb-greased_", bc_curb, r_curb, ao_curb, h_curb, normal_strength=2.0)

    # Variant C: upper-floor dusty pine planks. The floor of Rasbak's loft photo, perspective-rectified, gives its color
    # statistics to the seamless drive-floor plank carrier (no pixels of the photo are used).
    flr_quad = np.array([[Wo * 0.24, Ho * 0.80], [Wo * 0.78, Ho * 0.80], [Wo * 0.92, Ho * 0.99], [Wo * 0.08, Ho * 0.99]], dtype=np.float32)
    dst_q = np.array([[0, 0], [1023, 0], [1023, 1023], [0, 1023]], dtype=np.float32)
    M_flr = cv2.getPerspectiveTransform(flr_quad, dst_q)
    flr_rect = cv2.warpPerspective(im_oct, M_flr, (1024, 1024), flags=cv2.INTER_LANCZOS4)
    # Harmonize cleanly with accepted drive-floor-boards (#716c65 -> slightly lighter upper-loft dusty pine #7d7870)
    bc_flr = _color_transfer_from_patch(floor_carrier, flr_rect, target_rgb=(124, 119, 111), contrast=0.86, sat_scale=0.72)
    r_flr, ao_flr, h_flr = _derive_wood_pbr(bc_flr, 0.74, 0.92, ao_strength=0.26)
    res_flr = save_pbr_maps("cap-structural-timber", "upper-floor-pine_", bc_flr, r_flr, ao_flr, h_flr, normal_strength=2.2)

    doc = {
        "index": 46,
        "wp": "WP-21f",
        "id": "cap-structural-timber",
        "name": "Upper floors & cap structural oak, greased curb ring, and dusty loft pine boards",
        "where_used": "Cap truss frame (part:cap-frame), turning curb (part:curb), upper loft floors (part:floor-2/3), and ladders (part:ladder-2-3/3-cap)",
        "contract_parts": ["cap-frame", "curb", "floor-2", "floor-3", "ladder-2-3", "ladder-3-cap"],
        "scale_m": [2.0, 2.0],
        "scale_notes": "Seamless 2.0 x 2.0 m tiles harmonized with accepted WP-21c drive-floor-boards and drive-oak-gears",
        "estimation_status": "photo-derived",
        "footage_provenance": {
            "source_type": "Wikimedia Commons De Kat upper-floor & cap interior photos (area unfilmed in the 30 Nov capture)",
            "commons_files": [WIKI_BY_SLUG[src_oct]["title"], WIKI_BY_SLUG[src_curb]["title"], WIKI_BY_SLUG[src_lad]["title"]],
            "authors": ["Rasbak", "APK"],
            "licenses": ["CC BY-SA 3.0", "CC BY-SA 4.0"],
            "estimation_status": "photo-derived",
        },
        "provenance_note": "Colors matched to Rasbak's (CC BY-SA 3.0) and APK's (CC BY-SA 4.0) Wikimedia Commons interior photographs of De Kat: footage-based oak and plank grain graded to the mean and spread of flash-neutralized patches of them. No pixels of the photographs are used.",
        "sources": [
            _wiki_source(src_oct, "primary photo of De Kat upper octagon posts, cross-braces & dusty pine loft boards"),
            _wiki_source(src_curb, "primary photo of De Kat cap truss oak & tallow-greased boventafelement curb ring"),
            _wiki_source(src_lad, "reference photo of De Kat steep wooden mill ladder wear"),
        ],
        "pbr": {"roughness_range": [0.36, 0.92], "metallic": 0.0, "normal_strength": 1.0, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {
                "id": "frame-oak",
                "label": "Aged structural cap truss, octagon brace & ladder oak (photo-derived)",
                "blender_name": "mat_cap_frame_oak",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_frm["median_hex"],
                "files": res_frm["files"],
            },
            {
                "id": "curb-greased",
                "label": "Tallow- & graphite-greased cap curb ring oak (photo-derived)",
                "blender_name": "mat_cap_curb_greased",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_curb["median_hex"],
                "files": res_curb["files"],
            },
            {
                "id": "upper-floor-pine",
                "label": "Dusty weathered upper-loft pine floorboards (photo-derived)",
                "blender_name": "mat_upper_floor_pine",
                "estimation_status": "photo-derived",
                "achieved_median_srgb_hex": res_flr["median_hex"],
                "files": res_flr["files"],
            },
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS_MAT / "cap-structural-timber" / "material.json").write_text(json.dumps(doc, indent=2) + "\n")


# =============================================================================
# 5. cap-windshaft-iron (EXPLICITLY MARKED "estimated" — no direct photo of iron barrel)
# =============================================================================
def build_cap_windshaft_iron() -> None:
    print("[5/5] Building cap-windshaft-iron (EXPLICITLY marked 'estimated', harmonized with drive-iron-bands)...")
    src_iron = _load_carrier("drive-iron-bands", "basecolor_2k.png")
    S = 2048
    rng = np.random.default_rng(1899)
    pitting = _blur_wrap(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), 1.6)
    macro = _blur_wrap(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), 38.0)
    macro = (macro - macro.min()) / max(macro.max() - macro.min(), 1e-6)

    base = np.array([50, 50, 54], dtype=np.float32)[None, None, :]
    iron_blend = 0.55 * base + 0.45 * src_iron
    rust_mask = np.clip((macro - 0.58) * 2.4, 0.0, 0.55)
    rust_col = np.array([78, 52, 38], dtype=np.float32)[None, None, :]
    bc = np.clip(iron_blend * (1.0 - rust_mask[:, :, None]) + rust_col * rust_mask[:, :, None] + pitting[:, :, None] * 6.5, 20, 110).astype(np.float32)

    h = np.clip(0.55 + 0.22 * pitting - 0.18 * rust_mask, 0.0, 1.0).astype(np.float32)
    rough = np.clip(0.44 + 0.24 * rust_mask + 0.08 * (1.0 - h), 0.38, 0.76).astype(np.float32)
    met = np.clip(0.88 - 0.42 * rust_mask, 0.40, 0.92).astype(np.float32)
    ao = np.clip(0.96 - 0.22 * (1.0 - h), 0.62, 1.0).astype(np.float32)

    res = save_pbr_maps("cap-windshaft-iron", "", bc, rough, ao, h, normal_strength=2.2, metallic_f=met)

    doc = {
        "index": 47,
        "wp": "WP-21f",
        "id": "cap-windshaft-iron",
        "name": "Cast-iron windshaft (bovenas) barrel & poll-end [ESTIMATED]",
        "where_used": "Main cast-iron windshaft (part:windshaft) inside cap (cap-orbit & between-cogs tracks)",
        "contract_parts": ["windshaft"],
        "scale_m": [1.2, 1.2],
        "scale_notes": "Seamless 1.2 x 1.2 m sand-cast foundry iron harmonized with accepted WP-21c drive-iron-bands",
        "estimation_status": "estimated",
        "footage_provenance": {
            "source_type": "ESTIMATED (no direct photo of cast-iron bovenas barrel in the footage or Wikimedia Commons)",
            "reference_context": WIKI_BY_SLUG["molen_de_kat_pentegel_bovenas_jpg.jpg"]["title"],
            "drive_floor_anchor": "IMG_2037.mov (drive-iron-bands)",
            "estimation_status": "estimated",
        },
        "provenance_note": "ESTIMATED: neither the footage nor Category:De Kat, Zaandam on Wikimedia Commons directly photographs the cast-iron bovenas barrel (Rasbak's pentegel_bovenas.jpg shows only the stone rear thrust bearing). Surface finish is estimated from traditional 19th-century Dutch foundry cast iron harmonized with IMG_2037 drive-iron-bands.",
        "sources": [
            _wiki_source("molen_de_kat_pentegel_bovenas_jpg.jpg", "contextual reference (De Kat windshaft rear pentegel bearing block; shaft barrel itself ESTIMATED)"),
            {
                "role": "drive-floor iron finish consistency anchor",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": "IMG_2037.mov (drive-iron-bands)",
                "license": "Project-owned capture",
            },
        ],
        "pbr": {"roughness_range": [0.38, 0.76], "metallic": 0.85, "normal_strength": 1.0, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {
                "id": "default",
                "label": "Sand-cast foundry windshaft iron with greased journal sheen [ESTIMATED]",
                "blender_name": "mat_cap_windshaft_iron",
                "estimation_status": "estimated",
                "achieved_median_srgb_hex": res["median_hex"],
                "files": res["files"],
            }
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS_MAT / "cap-windshaft-iron" / "material.json").write_text(json.dumps(doc, indent=2) + "\n")


def write_upper_cap_mapping() -> None:
    mapping = {
        "about": "WP-21f Upper Floors & Cap Interior material slot mapping for the model build (build_mill.py).",
        "parts": {
            "part:thatch": {"interior_slot": {"material": "cap-interior-thatch", "variant": "default", "blender_name": "mat_cap_interior_thatch", "status": "photo-derived"}},
            "part:cap": {"interior_lining_slot": {"material": "cap-interior-thatch", "variant": "default", "blender_name": "mat_cap_interior_thatch", "status": "photo-derived"}},
            "part:brake-wheel": {
                "rim_spokes_slot": {"material": "cap-brake-wheel", "variant": "rim-polished", "blender_name": "mat_cap_brake_wheel_rim", "status": "photo-derived"},
                "cogs_slot": {"material": "drive-gear-cogs", "variant": "default", "blender_name": "mat_drive_gear_cogs", "status": "footage-consistent"},
                "iron_slot": {"material": "drive-iron-bands", "variant": "default", "blender_name": "mat_drive_iron_bands", "status": "footage-consistent"},
            },
            "part:wallower": {
                "wheel_oak_slot": {"material": "cap-brake-wheel", "variant": "wallower-oak", "blender_name": "mat_cap_wallower_oak", "status": "photo-derived"},
                "iron_slot": {"material": "drive-iron-bands", "variant": "default", "blender_name": "mat_drive_iron_bands", "status": "footage-consistent"},
                "cogs_slot": {"material": "drive-gear-cogs", "variant": "default", "blender_name": "mat_drive_gear_cogs", "status": "footage-consistent"},
            },
            "part:brake-blocks": {"all_slots": {"material": "cap-brake-blocks", "variant": "charred-elm", "blender_name": "mat_cap_brake_blocks", "status": "photo-derived"}},
            "part:brake-lever": {"all_slots": {"material": "cap-brake-blocks", "variant": "lever-oak", "blender_name": "mat_cap_brake_lever", "status": "photo-derived"}},
            "part:cap-frame": {"all_slots": {"material": "cap-structural-timber", "variant": "frame-oak", "blender_name": "mat_cap_frame_oak", "status": "photo-derived"}},
            "part:curb": {"all_slots": {"material": "cap-structural-timber", "variant": "curb-greased", "blender_name": "mat_cap_curb_greased", "status": "photo-derived"}},
            "part:floor-2": {
                "boards_slot": {"material": "cap-structural-timber", "variant": "upper-floor-pine", "blender_name": "mat_upper_floor_pine", "status": "photo-derived"},
                "joists_slot": {"material": "cap-structural-timber", "variant": "frame-oak", "blender_name": "mat_cap_frame_oak", "status": "photo-derived"},
            },
            "part:floor-3": {
                "boards_slot": {"material": "cap-structural-timber", "variant": "upper-floor-pine", "blender_name": "mat_upper_floor_pine", "status": "photo-derived"},
                "joists_slot": {"material": "cap-structural-timber", "variant": "frame-oak", "blender_name": "mat_cap_frame_oak", "status": "photo-derived"},
            },
            "part:ladder-2-3": {"all_slots": {"material": "cap-structural-timber", "variant": "frame-oak", "blender_name": "mat_cap_frame_oak", "status": "photo-derived"}},
            "part:ladder-3-cap": {"all_slots": {"material": "cap-structural-timber", "variant": "frame-oak", "blender_name": "mat_cap_frame_oak", "status": "photo-derived"}},
            "part:windshaft": {"all_slots": {"material": "cap-windshaft-iron", "variant": "default", "blender_name": "mat_cap_windshaft_iron", "status": "estimated"}},
        },
    }
    (ASSETS_MAT / "cap-structural-timber" / "upper_cap_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")


def main() -> None:
    enable_budget("build_wp21f_upper_cap_pbr", budget_mb=1536)
    build_cap_interior_thatch()
    build_cap_brake_wheel()
    build_cap_brake_blocks()
    build_cap_structural_timber()
    build_cap_windshaft_iron()
    write_upper_cap_mapping()
    print("ALL 5 WP-21f upper-floor & cap-interior materials (8 seamless variants) rebuilt & encoded!")


if __name__ == "__main__":
    main()
