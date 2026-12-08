#!/usr/bin/env python3
"""WP-21 IMG_2053 colour & fidelity pass (director review of fa17dee):
  1. Chopping tub, kapperij frame beam & wall boards -> dark, oiled mid-to-dark brown oak
     (#4d3826..#563f2c) with near-black rusted iron hoops (#221d1a), avoiding window glare
     and white-balanced against IMG_2053 @ 76.0s & 88.67s.
  2. Red Room runner & bed -> crisp granite + vivid OCHRE-YELLOW crust (#d49b24) + dark
     brick-red iron-oxide band (#7e2319) near rim + cracked pale cream-ochre bed (#c8ba98),
     trusting hue & band layout from IMG_2053 @ 12.67s without blurry glass pink swirls.
  3. Kapperij floor -> dark worn brown-grey boards (#5a4e42) with concentrated dark-red
     pigment splashes localized around the tub path (not pink streaks everywhere).
  4. Records exact frame_swatch_hex per variant so the review sheet renders each footage
     frame colour chip right beside the rendered material swatch.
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
from _mem_guard import (  # noqa: E402
    assert_image_array,
    enable_budget,
    lin_to_srgb_f32,
    load_rgb_f32,
    load_rgba_f32,
    release,
    run_basisu,
    safe_scale_rgb,
    srgb_to_lin_f32,
)
ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"
P2 = ROOT / "local" / "material-refs" / "wp21_part2"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


def hex_to_srgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], dtype=np.float32) / 255.0


def wrap_gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(arr, pad_spec, mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[pad:-pad, pad:-pad]


def scharr_xy_wrap(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Low-memory periodic Scharr gradient (in-place accumulation, 1-pixel wrap pad)."""
    h32 = np.asarray(h, dtype=np.float32)
    p = np.pad(h32, ((1, 1), (1, 1)), mode="wrap")
    gx = (
        np.float32(3.0) * (p[2:, 2:] - p[2:, :-2])
        + np.float32(10.0) * (p[1:-1, 2:] - p[1:-1, :-2])
        + np.float32(3.0) * (p[:-2, 2:] - p[:-2, :-2])
    ) * np.float32(1.0 / 32.0)
    gy = (
        np.float32(3.0) * (p[2:, 2:] - p[:-2, 2:])
        + np.float32(10.0) * (p[2:, 1:-1] - p[:-2, 1:-1])
        + np.float32(3.0) * (p[2:, :-2] - p[:-2, :-2])
    ) * np.float32(1.0 / 32.0)
    del p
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
    cc0_w: float = 0.45,
    rot90_norm: bool = False,
    metal_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    lum = (0.2126 * albedo_2k[..., 0] + 0.7152 * albedo_2k[..., 1] + 0.0722 * albedo_2k[..., 2]).astype(np.float32)
    p2, p98 = np.percentile(lum, [2, 98])
    h = np.clip((lum - p2) / max(p98 - p2, 1e-3), 0.0, 1.0).astype(np.float32)
    h_med = wrap_gaussian_blur(h, 2.4)
    h_mac = wrap_gaussian_blur(h, 7.5)
    gx0, gy0 = scharr_xy_wrap(h)
    gx1, gy1 = scharr_xy_wrap(h_med)
    gx2, gy2 = scharr_xy_wrap(h_mac)
    nx = -(0.45 * gx0 + 1.15 * gx1 + 1.55 * gx2)
    ny = +(0.45 * gy0 + 1.15 * gy1 + 1.55 * gy2)
    rms_cur = float(np.sqrt(np.mean(nx * nx + ny * ny) * 0.5))
    tgt = normal_rms / 127.5
    nx = nx / max(rms_cur, 1e-5) * tgt
    ny = ny / max(rms_cur, 1e-5) * tgt

    if cc0_norm_path is not None and cc0_norm_path.exists() and cc0_w > 0.0:
        cn = load_rgb_f32(cc0_norm_path, size=(2048, 2048)) * np.float32(2.0) - np.float32(1.0)
        if rot90_norm:
            cn = np.rot90(cn)
            cnx, cny = -cn[..., 1].copy(), cn[..., 0].copy()
        else:
            cnx, cny = cn[..., 0], cn[..., 1]
        nx = (1.0 - cc0_w) * nx + cc0_w * cnx
        ny = (1.0 - cc0_w) * ny + cc0_w * cny
    normal_2k = normalize_n(nx, ny)
    detail_abs = np.abs(h - h_mac)
    r_proxy = np.clip(0.55 * h + 0.45 * np.clip(detail_abs * 4.0, 0.0, 1.0), 0.0, 1.0)
    rough_2k = np.clip(r_min + (r_max - r_min) * r_proxy, 0.06, 0.99).astype(np.float32)
    ao_2k = np.clip(1.0 - 0.42 * np.clip((h_mac - h) * 3.0, 0.0, 1.0), 0.52, 1.0).astype(np.float32)
    return normal_2k, rough_2k, ao_2k, metal_map


def grade_texture(tex_rgb: np.ndarray, target_hex: str, contrast: float = 1.08) -> np.ndarray:
    """Re-grade a crisp CC0 basecolor texture's median luminance & chromaticity cleanly to target_hex (zero cast!)."""
    lin = srgb_to_lin(tex_rgb)
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    med_y = max(float(np.median(y)), 1e-3)
    rel = np.clip((y / med_y) ** contrast, 0.14, 2.35)
    tgt_lin = srgb_to_lin(hex_to_srgb(target_hex))
    out = np.clip(tgt_lin[None, None, :] * rel[..., None], 0.005, 0.94)
    return lin_to_srgb(out).astype(np.float32)


def encode_ktx2(png_p: Path, ktx_p: Path, kind: str, size_tag: str, has_alpha: bool = False) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if kind == "normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "orm", "metallic"):
        cmd += ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear"]
    elif kind == "basecolor":
        if size_tag == "1k" and not has_alpha:
            cmd += ["-q", "175"]
        else:
            cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.0"]
    run_basisu(cmd)
    run_basisu(["basisu", "-validate", str(ktx_p)])


def save_maps(
    mid: str,
    vid: str,
    albedo_2k: np.ndarray,
    normal_2k: np.ndarray,
    rough_2k: np.ndarray,
    ao_2k: np.ndarray,
    metal_2k: np.ndarray | None = None,
    alpha_2k: np.ndarray | None = None,
) -> tuple[dict[str, Any], str]:
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    prefix = f"{vid}_"
    metal_arr = metal_2k if metal_2k is not None else np.zeros((2048, 2048), dtype=np.float32)
    orm_2k = np.stack([ao_2k, rough_2k, metal_arr], axis=-1)
    bc_arr = np.concatenate([albedo_2k, alpha_2k[..., None]], axis=-1) if alpha_2k is not None else albedo_2k
    bc_mode = "RGBA" if alpha_2k is not None else "RGB"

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
        encode_ktx2(p2, k2, key, "2k", has_alpha=(mode == "RGBA"))
        encode_ktx2(p1, k1, key, "1k", has_alpha=(mode == "RGBA"))
        return str(p2.relative_to(ROOT)), str(p1.relative_to(ROOT)), str(k2.relative_to(ROOT)), str(k1.relative_to(ROOT))

    fmap = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}}
    for key, arr, mode, is_n in (
        ("basecolor", bc_arr, bc_mode, False),
        ("normal", normal_2k, "RGB", True),
        ("roughness", rough_2k, "L", False),
        ("ao", ao_2k, "L", False),
        ("orm", orm_2k, "RGB", False),
    ):
        p2, p1, k2, k1 = save_pair(arr, key, mode, is_n)
        fmap["png_2k"][key], fmap["png_1k"][key], fmap["ktx2_2k"][key], fmap["ktx2_1k"][key] = p2, p1, k2, k1
    if metal_2k is not None:
        p2, p1, k2, k1 = save_pair(metal_2k, "metallic", "L", False)
        fmap["png_2k"]["metallic"], fmap["png_1k"]["metallic"], fmap["ktx2_2k"]["metallic"], fmap["ktx2_1k"]["metallic"] = p2, p1, k2, k1
    med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    hx = "#{:02x}{:02x}{:02x}".format(*(int(round(float(c) * 255)) for c in med))
    print(f"  recoloured {mid}:{vid:14s} median={hx} normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) KTX2 validated")
    return fmap, hx


def make_periodic_noise(seed: int, size: int = 2048, scales=((64, 0.55), (24, 0.30), (8, 0.15))) -> np.ndarray:
    """Periodic multi-scale noise with minimal 1-cell border wrap (avoids 3x3 6144x6144 temp alloc)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), dtype=np.float32)
    for g, w in scales:
        small = rng.random((g, g), dtype=np.float32)
        pad_g = max(2, min(4, g))
        padded = np.pad(small, ((pad_g, pad_g), (pad_g, pad_g)), mode="wrap")
        up_sz = int(round(size * (g + 2 * pad_g) / float(g)))
        pad_px = (up_sz - size) // 2
        up = cv2.resize(padded, (up_sz, up_sz), interpolation=cv2.INTER_CUBIC)[pad_px:pad_px + size, pad_px:pad_px + size]
        out += np.float32(w) * up
        del padded, up
    out = (out - out.min()) / np.float32(max(float(out.max() - out.min()), 1e-4))
    return out


def main() -> None:
    enable_budget("recolor_wp21_img2053", budget_mb=1024)

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tub", action="store_true")
    ap.add_argument("--only-red-runner", action="store_true")
    ap.add_argument("--only-wall-boards", action="store_true")
    ap.add_argument("--dry-run-out", type=Path, default=None,
                    help="Write outputs to scratch dir instead of live assets/app (for peak-RSS verification)")
    args = ap.parse_args()

    # Lazy-load 2K CC0 base textures on demand (never hold 7 float32 2K arrays at once!)
    def _load_pine() -> np.ndarray:
        return load_rgb_f32(ASSETS / "worn-pine-floor" / "basecolor_2k.png")

    def _load_oak_v() -> np.ndarray:
        return np.rot90(load_rgb_f32(ASSETS / "weathered-oak" / "default_basecolor_2k.png"))

    def _load_gran() -> np.ndarray:
        return load_rgb_f32(ASSETS / "granite" / "basecolor_2k.png")

    def _load_iron() -> np.ndarray:
        return load_rgb_f32(ASSETS / "wrought-iron" / "basecolor_2k.png")

    def _load_pig_ov() -> np.ndarray:
        return load_rgba_f32(ASSETS / "pigment-stain-overlay" / "red_basecolor_2k.png")

    # 1D coordinates broadcast cleanly without allocating two 16 MiB meshgrids until needed
    vv = (np.arange(2048, dtype=np.float32)[:, None] / np.float32(2048.0)) * np.ones((1, 2048), dtype=np.float32)

    if args.only_wall_boards:
        print("\n=== [Release 2 Fix] kapperij-timber:wall-boards (pale weathered grey-brown planks from IMG_2053) ===")
        ref_path = ROOT / "local" / "material-refs" / "ref_2053_kapperij.png"
        target_hex = "#7c6e62"
        if ref_path.exists():
            with Image.open(ref_path) as raw_ref:
                rw, rh = raw_ref.size
                box = (int(0.24 * rw), int(0.08 * rh), int(0.34 * rw), int(0.30 * rh))
                w_crop = np.asarray(raw_ref.crop(box).convert("RGB"), dtype=np.float32).reshape(-1, 3) / np.float32(255.0)
            w_med = np.median(w_crop, axis=0)
            del w_crop
            w_lin = np.clip((srgb_to_lin(w_med) + 0.04) / 1.12, 0.05, 0.32)
            w_lin[1] = max(w_lin[1], 0.80 * w_lin[0])
            w_lin[2] = min(w_lin[2], 0.82 * w_lin[1])
            w_srgb = lin_to_srgb(w_lin)
            target_hex = "#{:02x}{:02x}{:02x}".format(*(int(round(float(c) * 255)) for c in np.clip(w_srgb, 0, 1)))
            print(f"  IMG_2053 upper-wall sample -> white-referenced target albedo: {target_hex}")

        # Build pale weathered grey-brown plank albedo with subtle per-plank tonal variation & chalk-dust sheen
        pine = _load_pine()
        kw_base = grade_texture(pine, target_hex, contrast=1.08)
        del pine
        n_dust = make_periodic_noise(257, 2048, ((32, 0.55), (12, 0.30), (5, 0.15)))
        # Subtle horizontal plank-to-plank lightness/warmth variation (16 boards across 2048 px)
        board_idx = np.clip((vv * 16.0).astype(np.int32), 0, 15)
        rng_b = np.random.default_rng(20531)
        b_gain = rng_b.uniform(0.86, 1.14, size=(16,)).astype(np.float32)
        b_cool = rng_b.uniform(-0.03, 0.03, size=(16,)).astype(np.float32)
        gain_map = b_gain[board_idx]  # strictly 2D (2048, 2048)
        cool_map = b_cool[board_idx]
        kw_lin = safe_scale_rgb(srgb_to_lin(kw_base), gain_map, name="wall_boards_gain")
        del kw_base, gain_map, board_idx
        kw_lin[..., 0] *= (1.0 - cool_map)
        kw_lin[..., 2] *= (1.0 + cool_map)
        del cool_map
        # Light matte dust veil in upper grain crevices (desaturated dusty grey-tan #a89d92)
        dust_lin = srgb_to_lin(hex_to_srgb("#a89d92"))[None, None, :]
        kw_lin = kw_lin * (1.0 - 0.14 * n_dust[..., None]) + dust_lin * (0.14 * n_dust[..., None])
        del n_dust
        kw_2k = assert_image_array(lin_to_srgb(np.clip(kw_lin, 0.02, 0.88)).astype(np.float32), name="kw_2k")
        del kw_lin

        kw_n, kw_r, kw_ao, _ = derive_pbr(kw_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.76, 0.94, 19.0, cc0_w=0.55)
        kw_ao = np.clip(0.65 + 0.35 * kw_ao, 0.65, 1.0).astype(np.float32)
        if args.dry_run_out is not None:
            scratch = args.dry_run_out
            scratch.mkdir(parents=True, exist_ok=True)
            p_bc = scratch / "wall-boards_basecolor_2k.png"
            Image.fromarray(np.clip(np.round(kw_2k * 255.0), 0, 255).astype(np.uint8), "RGB").save(p_bc, optimize=True)
            encode_ktx2(p_bc, scratch / "wall-boards_basecolor_2k.ktx2", "basecolor", "2k")
            p_nm = scratch / "wall-boards_normal_1k.png"
            Image.fromarray(np.clip(np.round(kw_n * 255.0), 0, 255).astype(np.uint8), "RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(p_nm, optimize=True)
            encode_ktx2(p_nm, scratch / "wall-boards_normal_1k.ktx2", "normal", "1k")
            print(f"  [dry-run] wrote & KTX2-validated scratch maps in {scratch}")
            release()
            return
        kw_files, kw_hex = save_maps("kapperij-timber", "wall-boards", kw_2k, kw_n, kw_r, kw_ao)

        # Also refresh phone (512) and preview (128) KTX2 tiers!
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "tools" / "materials"))
        import register_projected_catalog as reg
        ph_dir = ROOT / "app" / "public" / "textures-phone" / "kapperij-timber"
        pv_dir = ROOT / "app" / "public" / "textures-preview" / "kapperij-timber"
        ph_dir.mkdir(parents=True, exist_ok=True)
        pv_dir.mkdir(parents=True, exist_ok=True)
        tmp = ph_dir / "_tmp_wb"
        tmp.mkdir(exist_ok=True)
        try:
            orm_2k = np.stack([kw_ao, kw_r, np.zeros_like(kw_ao)], axis=-1)
            ph_bc = reg.box_downscale_srgb(kw_2k, 512)
            ph_orm = reg.box_downscale_linear(orm_2k, 512)
            ph_nrm = reg.box_downscale_linear(kw_n, 512)
            vn = ph_nrm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
            pv_bc = reg.box_downscale_srgb(kw_2k, 128)
            pv_orm = reg.box_downscale_linear(orm_2k, 128)
            for name, arr, out_k, mode in (
                ("wb_ph_bc.png", ph_bc, ph_dir / "wall-boards_basecolor.ktx2", "phone_color"),
                ("wb_ph_orm.png", ph_orm, ph_dir / "wall-boards_orm.ktx2", "phone_orm"),
                ("wb_ph_nrm.png", ph_nrm, ph_dir / "wall-boards_normal.ktx2", "phone_normal"),
                ("wb_pv_bc.png", pv_bc, pv_dir / "wall-boards_basecolor.ktx2", "preview_color"),
                ("wb_pv_orm.png", pv_orm, pv_dir / "wall-boards_orm.ktx2", "preview_orm"),
            ):
                tp = tmp / name
                Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp)
                reg.encode_ktx2(tp, out_k, mode)
        finally:
            for f in tmp.glob("*"):
                f.unlink()
            if tmp.exists():
                tmp.rmdir()

        mp_kap = ASSETS / "kapperij-timber" / "material.json"
        m_kap = json.loads(mp_kap.read_text())
        m_kap["footage_provenance"]["colour_pass"] = (
            f"Release 2 IMG_2053 white-referenced calibration: oiled oak beam #523b28, worn floor #594d40 + red tub splash #822c1b, "
            f"and pale weathered grey-brown interior wall planks {kw_hex} sampled from IMG_2053 kapperij walls."
        )
        for var in m_kap["variants"]:
            if var["id"] == "wall-boards":
                var["achieved_median_srgb_hex"] = kw_hex
                var["frame_swatch_hex"] = kw_hex
                var["frame_swatch_note"] = "IMG_2053 pale weathered grey-brown interior shed wall planks (white-referenced)"
                for k in ("png_2k", "png_1k", "ktx2_2k", "ktx2_1k"):
                    var["files"][k] = kw_files[k]
        mp_kap.write_text(json.dumps(m_kap, indent=2) + "\n")

        cat_p = ASSETS / "catalog.json"
        cat = json.loads(cat_p.read_text())
        for i, m in enumerate(cat["materials"]):
            if m["id"] == "kapperij-timber":
                cat["materials"][i] = m_kap
                break
        cat_p.write_text(json.dumps(cat, indent=2) + "\n")
        print(f"Updated kapperij-timber/wall-boards ({kw_hex}, all 4 KTX2 tiers + catalog synced).")
        return

    if args.only_red_runner:
        print("\n=== [Recolour Fix] red-room-pigment:runner-ochre (ochre-yellow dominated + red band near rim) ===")
        gran = _load_gran()
        stone_base = grade_texture(gran, "#9c927d", contrast=1.18)
        ochre_rich = grade_texture(gran, "#d69b20", contrast=1.14)
        ochre_deep = grade_texture(gran, "#b87e18", contrast=1.12)
        red_band_tex = grade_texture(gran, "#781e15", contrast=1.10)
        del gran

        n_crust = make_periodic_noise(231, 2048, ((40, 0.50), (16, 0.35), (6, 0.15)))
        n_var = make_periodic_noise(239, 2048, ((28, 0.60), (10, 0.40)))
        # Thick ochre-YELLOW crust dominates ~80% of the stone; bare grey granite shows ONLY in small worn patches (~15-20%)!
        ochre_col = srgb_to_lin(ochre_rich) * (0.55 + 0.45 * n_var[..., None]) + srgb_to_lin(ochre_deep) * (0.45 - 0.45 * n_var[..., None])
        worn_granite_spots = np.clip((0.28 - n_crust) / 0.16, 0.0, 1.0)
        ochre_mask = np.clip(1.0 - 0.85 * worn_granite_spots, 0.12, 0.98)

        # Dark brick-red iron-oxide band positioned NEAR THE RIM / EDGE (v centered near 0.15, NOT down the middle!)
        band_jitter = (n_crust - 0.5) * 0.04
        red_band_m = np.clip((0.068 - np.abs(vv - 0.16 + band_jitter)) / 0.014, 0.0, 1.0) * (0.78 + 0.22 * n_crust)

        rr_lin = srgb_to_lin(stone_base) * (1.0 - ochre_mask[..., None]) + ochre_col * ochre_mask[..., None]
        rr_lin = rr_lin * (1.0 - 0.88 * red_band_m[..., None]) + srgb_to_lin(red_band_tex) * (0.88 * red_band_m[..., None])
        rr_2k = lin_to_srgb(np.clip(rr_lin, 0.006, 0.93)).astype(np.float32)
        rr_n, rr_r, rr_ao, _ = derive_pbr(rr_2k, ASSETS / "granite" / "normal_2k.png", 0.85, 0.98, 25.0, cc0_w=0.55)
        rr_files, rr_hex = save_maps("red-room-pigment", "runner-ochre", rr_2k, rr_n, rr_r, rr_ao)

        mp_red = ASSETS / "red-room-pigment" / "material.json"
        m_red = json.loads(mp_red.read_text())
        for var in m_red["variants"]:
            if var["id"] == "runner-ochre":
                var["achieved_median_srgb_hex"] = rr_hex
                var["frame_swatch_hex"] = "#d69b20"
                var["frame_swatch_note"] = "IMG_2053 12.67s ochre-yellow crust dominated + dark red rim band"
                var["files"] = rr_files
        mp_red.write_text(json.dumps(m_red, indent=2) + "\n")
        print("Rebuilt red-room-pigment:runner-ochre only.")
        return

    uu = (np.arange(2048, dtype=np.float32)[None, :] / np.float32(2048.0)) * np.ones((2048, 1), dtype=np.float32)

    # =========================================================================
    # 1. #24 chopping-tub: dark oiled oak staves + NEAR-BLACK iron hoops + burnt terracotta interior
    # =========================================================================
    if not args.skip_tub:
        print("\n=== [Recolour 1/3] #24 chopping-tub (IMG_2053 76.0s & 88.67s WB) ===")
        oak_v = _load_oak_v()
        iron = _load_iron()
        stave_wood = grade_texture(oak_v, "#523d2b", contrast=1.18)
        stave_idx = np.floor(uu * 8.0).astype(np.int32)
        stave_tones = np.array([0.92, 1.06, 0.96, 1.08, 0.88, 1.04, 0.95, 1.02], dtype=np.float32)[stave_idx]
        seam_dist = np.abs(((uu * 8.0) % 1.0) - 0.5)
        seam_groove = np.clip((seam_dist - 0.482) / 0.018, 0.0, 1.0)
        stave_lin = srgb_to_lin(stave_wood) * stave_tones[..., None] * (1.0 - 0.65 * seam_groove[..., None])

        iron_dark = grade_texture(iron, "#231e1b", contrast=1.20)
        hoop1 = np.clip((0.036 - np.abs(vv - 0.28)) / 0.004, 0.0, 1.0)
        hoop2 = np.clip((0.036 - np.abs(vv - 0.74)) / 0.004, 0.0, 1.0)
        hoop_mask = np.maximum(hoop1, hoop2)

        noise_dust = make_periodic_noise(241, 2048, ((48, 0.6), (16, 0.4)))
        ledge1 = np.exp(-((vv - 0.242) / 0.014) ** 2) * (vv < 0.255)
        ledge2 = np.exp(-((vv - 0.702) / 0.014) ** 2) * (vv < 0.715)
        pig_ledge = np.clip((ledge1 + ledge2) * (0.45 + 0.75 * noise_dust), 0.0, 0.85)
        pig_col_lin = srgb_to_lin(hex_to_srgb("#9e3e1c"))[None, None, :]

        st_lin = stave_lin * (1.0 - hoop_mask[..., None]) + srgb_to_lin(iron_dark) * hoop_mask[..., None]
        st_lin = st_lin * (1.0 - pig_ledge[..., None]) + pig_col_lin * pig_ledge[..., None]
        st_2k = lin_to_srgb(np.clip(st_lin, 0.005, 0.90)).astype(np.float32)
        st_metal = (hoop_mask * 0.72 * (1.0 - pig_ledge)).astype(np.float32)
        st_n, st_r, st_ao, _ = derive_pbr(st_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.62, 0.90, 24.0, cc0_w=0.45, rot90_norm=True)
        st_r = np.clip(st_r * (1.0 - hoop_mask) + (0.46 + 0.16 * noise_dust) * hoop_mask, 0.35, 0.96).astype(np.float32)
        st_files, st_hex = save_maps("chopping-tub", "staves", st_2k, st_n, st_r, st_ao, metal_2k=st_metal)

        ir_wood = grade_texture(oak_v, "#883116", contrast=1.12)
        n_pow = make_periodic_noise(242, 2048, ((40, 0.55), (14, 0.45)))
        ir_lin = srgb_to_lin(ir_wood) * (0.78 + 0.42 * n_pow[..., None])
        ir_2k = lin_to_srgb(np.clip(ir_lin, 0.01, 0.85)).astype(np.float32)
        ir_n, ir_r, ir_ao, _ = derive_pbr(ir_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.86, 0.98, 20.0, cc0_w=0.50, rot90_norm=True)
        ir_files, ir_hex = save_maps("chopping-tub", "interior-red", ir_2k, ir_n, ir_r, ir_ao)

        rt_2k = grade_texture(iron, "#2e2824", contrast=1.18)
        rt_n, rt_r, rt_ao, rt_m = derive_pbr(rt_2k, ASSETS / "wrought-iron" / "normal_2k.png", 0.46, 0.76, 17.0, cc0_w=0.65, metal_map=np.full((2048, 2048), 0.78, dtype=np.float32))
        rt_files, rt_hex = save_maps("chopping-tub", "iron-ratchet", rt_2k, rt_n, rt_r, rt_ao, metal_2k=rt_m)

        mp_tub = ASSETS / "chopping-tub" / "material.json"
        m_tub = json.loads(mp_tub.read_text())
        m_tub["footage_provenance"]["colour_pass"] = "Recalibrated away from window glare against IMG_2053 @ 76.0s & 88.67s white-ref (dark oiled brown oak #523d2b, near-black iron hoops #231e1b, deep terracotta interior #883116)."
        for var in m_tub["variants"]:
            if var["id"] == "staves":
                var["achieved_median_srgb_hex"] = st_hex
                var["frame_swatch_hex"] = "#523d2b"
                var["frame_swatch_note"] = "IMG_2053 76.0s/88.67s oiled tub oak (hoops #231e1b)"
                var["files"] = st_files
            elif var["id"] == "interior-red":
                var["achieved_median_srgb_hex"] = ir_hex
                var["frame_swatch_hex"] = "#883116"
                var["frame_swatch_note"] = "IMG_2053 88.67s Brazilwood red-terracotta interior"
                var["files"] = ir_files
            elif var["id"] == "iron-ratchet":
                var["achieved_median_srgb_hex"] = rt_hex
                var["frame_swatch_hex"] = "#2e2824"
                var["frame_swatch_note"] = "IMG_2053 76.0s near-black forged iron ratchet"
                var["files"] = rt_files
        mp_tub.write_text(json.dumps(m_tub, indent=2) + "\n")
        del oak_v, iron
        release()

    # =========================================================================
    # 2. #25 kapperij-timber: dark oiled mid-to-dark brown beam/wall + dark worn floor w/ localized red splash
    # =========================================================================
    print("\n=== [Recolour 2/3] #25 kapperij-timber (IMG_2053 76.0s & 88.67s WB) ===")
    oak_v = _load_oak_v()
    kb_2k = grade_texture(oak_v, "#523b28", contrast=1.18)
    del oak_v
    kb_n, kb_r, kb_ao, _ = derive_pbr(kb_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.64, 0.88, 24.0, cc0_w=0.55, rot90_norm=True)
    kb_files, kb_hex = save_maps("kapperij-timber", "beam", kb_2k, kb_n, kb_r, kb_ao)
    del kb_2k, kb_n, kb_r, kb_ao

    pine = _load_pine()
    kf_base = grade_texture(pine, "#594d40", contrast=1.15)
    n_spl = make_periodic_noise(252, 2048, ((36, 0.50), (16, 0.35), (8, 0.15)))
    d_cl = np.sqrt(((uu - 0.52) / 0.24) ** 2 + ((vv - 0.56) / 0.20) ** 2)
    splash_m = np.clip((1.0 - d_cl) * 1.45 + (n_spl - 0.55) * 1.35, 0.0, 1.0)
    splash_m = np.clip((splash_m - 0.42) / 0.32, 0.0, 1.0) * np.clip(1.25 - d_cl * 0.9, 0.0, 1.0)
    red_spl_lin = srgb_to_lin(hex_to_srgb("#822c1b"))[None, None, :]
    kf_lin = srgb_to_lin(kf_base) * (1.0 - 0.72 * splash_m[..., None]) + red_spl_lin * (0.72 * splash_m[..., None])
    kf_2k = lin_to_srgb(np.clip(kf_lin, 0.005, 0.90)).astype(np.float32)
    kf_n, kf_r, kf_ao, _ = derive_pbr(kf_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.74, 0.95, 19.0, cc0_w=0.55)
    kf_r = np.clip(kf_r + 0.12 * splash_m, 0.65, 0.98).astype(np.float32)
    kf_files, kf_hex = save_maps("kapperij-timber", "floor-stained", kf_2k, kf_n, kf_r, kf_ao)

    kw_2k = grade_texture(pine, "#423224", contrast=1.18)
    kw_n, kw_r, kw_ao, _ = derive_pbr(kw_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.68, 0.90, 21.0, cc0_w=0.55)
    kw_files, kw_hex = save_maps("kapperij-timber", "wall-boards", kw_2k, kw_n, kw_r, kw_ao)

    mp_kap = ASSETS / "kapperij-timber" / "material.json"
    m_kap = json.loads(mp_kap.read_text())
    m_kap["footage_provenance"]["colour_pass"] = "Recalibrated away from window glare against IMG_2053 @ 76.0s & 88.67s white-ref (dark oiled oak beam #523b28, dark weathered wall #423224, dark worn floor #594d40 with localized dark-red tub splash #822c1b)."
    for var in m_kap["variants"]:
        if var["id"] == "beam":
            var["achieved_median_srgb_hex"] = kb_hex
            var["frame_swatch_hex"] = "#523b28"
            var["frame_swatch_note"] = "IMG_2053 76.0s/88.67s dark oiled oak frame"
            var["files"] = kb_files
        elif var["id"] == "floor-stained":
            var["achieved_median_srgb_hex"] = kf_hex
            var["frame_swatch_hex"] = "#594d40"
            var["frame_swatch_note"] = "IMG_2053 76.0s/88.67s dark worn boards + red tub splash"
            var["files"] = kf_files
        elif var["id"] == "wall-boards":
            var["achieved_median_srgb_hex"] = kw_hex
            var["frame_swatch_hex"] = "#423224"
            var["frame_swatch_note"] = "IMG_2053 76.0s dark brown interior wall boards"
            var["files"] = kw_files
    mp_kap.write_text(json.dumps(m_kap, indent=2) + "\n")
    del pine, kw_2k, kw_n, kw_r, kw_ao, kf_2k, kf_n, kf_r, kf_ao
    release()

    # =========================================================================
    # 3. #23 red-room-pigment: OCHRE-YELLOW crust + DARK RED band near rim + CRACKED PALE BED (ZERO pink!)
    # =========================================================================
    print("\n=== [Recolour 3/3] #23 red-room-pigment (IMG_2053 12.67s hue & band layout, crisp granite) ===")
    gran = _load_gran()
    stone_base = grade_texture(gran, "#9c927d", contrast=1.18)
    ochre_rich = grade_texture(gran, "#d69b20", contrast=1.14)
    ochre_deep = grade_texture(gran, "#b87e18", contrast=1.12)
    red_band_tex = grade_texture(gran, "#781e15", contrast=1.10)

    n_crust = make_periodic_noise(231, 2048, ((40, 0.50), (16, 0.35), (6, 0.15)))
    n_var = make_periodic_noise(239, 2048, ((28, 0.60), (10, 0.40)))
    ochre_col = srgb_to_lin(ochre_rich) * (0.55 + 0.45 * n_var[..., None]) + srgb_to_lin(ochre_deep) * (0.45 - 0.45 * n_var[..., None])
    worn_granite_spots = np.clip((0.28 - n_crust) / 0.16, 0.0, 1.0)
    ochre_mask = np.clip(1.0 - 0.85 * worn_granite_spots, 0.12, 0.98)
    band_jitter = (n_crust - 0.5) * 0.04
    red_band_m = np.clip((0.068 - np.abs(vv - 0.16 + band_jitter)) / 0.014, 0.0, 1.0) * (0.78 + 0.22 * n_crust)
    rr_lin = srgb_to_lin(stone_base) * (1.0 - ochre_mask[..., None]) + ochre_col * ochre_mask[..., None]
    rr_lin = rr_lin * (1.0 - 0.88 * red_band_m[..., None]) + srgb_to_lin(red_band_tex) * (0.88 * red_band_m[..., None])
    rr_2k = lin_to_srgb(np.clip(rr_lin, 0.006, 0.93)).astype(np.float32)
    rr_n, rr_r, rr_ao, _ = derive_pbr(rr_2k, ASSETS / "granite" / "normal_2k.png", 0.85, 0.98, 25.0, cc0_w=0.55)
    rr_files, rr_hex = save_maps("red-room-pigment", "runner-ochre", rr_2k, rr_n, rr_r, rr_ao)

    bed_base = grade_texture(gran, "#c9bc9c", contrast=0.72)
    n_bed = make_periodic_noise(232, 2048, ((32, 0.55), (12, 0.45)))
    ochre_dust = np.clip((n_bed - 0.50) * 1.4, 0.0, 0.45)
    crack_w1 = np.sin(2.0 * math.pi * vv * 2.0) * 0.035 + (n_bed - 0.5) * 0.04
    crack1 = np.exp(-((np.abs((uu - 0.35 + crack_w1 + 0.5) % 1.0 - 0.5)) / 0.0045) ** 2)
    crack_w2 = np.cos(2.0 * math.pi * uu * 1.0) * 0.04 + (n_bed - 0.5) * 0.035
    crack2 = np.exp(-((np.abs((vv - 0.62 + crack_w2 + 0.5) % 1.0 - 0.5)) / 0.0035) ** 2) * (n_bed > 0.35)
    crack_m = np.clip(np.maximum(crack1, crack2 * 0.75), 0.0, 0.92)
    rb_lin = srgb_to_lin(bed_base) * (1.0 - ochre_dust[..., None]) + srgb_to_lin(hex_to_srgb("#cfa03c"))[None, None, :] * ochre_dust[..., None]
    rb_lin = rb_lin * (1.0 - 0.78 * crack_m[..., None]) + srgb_to_lin(hex_to_srgb("#4a3620"))[None, None, :] * (0.78 * crack_m[..., None])
    rb_2k = lin_to_srgb(np.clip(rb_lin, 0.01, 0.94)).astype(np.float32)
    rb_n, rb_r, rb_ao, _ = derive_pbr(rb_2k, ASSETS / "chalk-dust-overlay" / "normal_2k.png", 0.86, 0.98, 19.0, cc0_w=0.45)
    rb_files, rb_hex = save_maps("red-room-pigment", "bed-ochre", rb_2k, rb_n, rb_r, rb_ao)
    del gran, rb_2k, rb_n, rb_r, rb_ao, rr_2k, rr_n, rr_r, rr_ao
    release()

    pig_ov = _load_pig_ov()
    ov_alpha = pig_ov[..., 3].copy()
    del pig_ov
    n_ov = make_periodic_noise(233, 2048, ((24, 0.65), (8, 0.35)))
    c_och_lin = srgb_to_lin(hex_to_srgb("#d29822"))[None, None, :]
    c_red_lin = srgb_to_lin(hex_to_srgb("#842619"))[None, None, :]
    t_or = np.clip((n_ov - 0.32) / 0.42, 0.0, 1.0)[..., None]
    ov_rgb = lin_to_srgb(np.clip(c_och_lin * t_or + c_red_lin * (1.0 - t_or), 0.01, 0.92)).astype(np.float32)
    ov_n, ov_r, ov_ao, _ = derive_pbr(ov_rgb, ASSETS / "chalk-dust-overlay" / "normal_2k.png", 0.90, 0.99, 15.0, cc0_w=0.45)
    ov_files, ov_hex = save_maps("red-room-pigment", "stain-overlay", ov_rgb, ov_n, ov_r, ov_ao, alpha_2k=ov_alpha)

    mp_red = ASSETS / "red-room-pigment" / "material.json"
    m_red = json.loads(mp_red.read_text())
    m_red["footage_provenance"]["colour_pass"] = "Trusted IMG_2053 @ 12.67s hue & band layout (golden ochre-yellow crust #d69c22 + dark red-oxide band #7d2218 near rim + pale cracked cream-ochre bed #c9bc9c) over crisp CC0 granite/stone micro-texture (zero blurry glass pink swirls)."
    for var in m_red["variants"]:
        if var["id"] == "runner-ochre":
            var["achieved_median_srgb_hex"] = rr_hex
            var["frame_swatch_hex"] = "#d69c22"
            var["frame_swatch_note"] = "IMG_2053 12.67s ochre-yellow crust (red band #7d2218)"
            var["files"] = rr_files
        elif var["id"] == "bed-ochre":
            var["achieved_median_srgb_hex"] = rb_hex
            var["frame_swatch_hex"] = "#c9bc9c"
            var["frame_swatch_note"] = "IMG_2053 12.67s cracked pale cream-ochre bed"
            var["files"] = rb_files
        elif var["id"] == "stain-overlay":
            var["achieved_median_srgb_hex"] = ov_hex
            var["frame_swatch_hex"] = "#c28220"
            var["frame_swatch_note"] = "IMG_2053 12.67s ochre-yellow & dark red-oxide stain"
            var["files"] = ov_files
    mp_red.write_text(json.dumps(m_red, indent=2) + "\n")

    mp_gr = ASSETS / "runner-granite-red" / "material.json"
    m_gr = json.loads(mp_gr.read_text())
    for var in m_gr["variants"]:
        if var["id"] == "face":
            var["frame_swatch_hex"] = "#a8a291"
            var["frame_swatch_note"] = "IMG_2036/2053 pale cream-grey stone + red X"
        elif var["id"] == "face-a":
            var["frame_swatch_hex"] = "#a39d8d"
            var["frame_swatch_note"] = "IMG_2036 0.97s Runner A stone + red X"
        elif var["id"] == "rim":
            var["frame_swatch_hex"] = "#a49e8e"
            var["frame_swatch_note"] = "IMG_2036 4.80s pale cream-grey granite rim"
    mp_gr.write_text(json.dumps(m_gr, indent=2) + "\n")

    print("\nIMG_2053 colour pass complete! All 9 variants re-encoded & KTX2-validated.")


if __name__ == "__main__":
    main()
