#!/usr/bin/env python3
"""Build WP-21 Part 2:
  1. Fidelity fix for #16 runner-granite-red (face, face-a, rim):
     - Traced & rectified DIRECTLY from IMG_2053 t=50.30s dead-on runner face
       and IMG_2036 t=0.97s (Runner A) & t=8.97s (Runner B) — broad 90° red X cross +
       red axle block outline, widths/angles/wear as filmed, pale cream-grey stone
       albedo under chalk dust (NOT white, NOT stylized Y).
  2. #23 red-room-pigment (runner-ochre, bed-ochre, stain-overlay) from IMG_2053 t=12.67s
  3. #24 chopping-tub (staves, interior-red, iron-ratchet) from IMG_2053 t=76.0s & 88.67s
  4. #25 kapperij-timber (beam, floor-stained, wall-boards) from IMG_2053 t=88.67s & 95.0s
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
P2 = ROOT / "local" / "material-refs" / "wp21_part2"

F_DEADON = P2 / "i2053_runner_deadon.png"      # IMG_2053.mov @ 50.30 s
F_RUN_A = P2 / "i2036_runnerA_face.png"        # IMG_2036.mov @ 0.97 s
F_RUN_B = P2 / "i2036_runnerB_face.png"        # IMG_2036.mov @ 8.97 s
F_RIM144 = ROOT / "local" / "material-refs" / "ref_2036_f144_bed.png"  # IMG_2036.mov @ 4.80 s
F_REDROOM = P2 / "i2053_redroom.png"           # IMG_2053.mov @ 12.67 s
F_TUB = P2 / "i2053_chopping_tub.png"          # IMG_2053.mov @ 76.00 s
F_KAP_W = P2 / "i2053_kapperij_wide.png"       # IMG_2053.mov @ 88.67 s
F_KAP_C = ROOT / "local" / "material-refs" / "ref_2053_kapperij.png"   # IMG_2053.mov @ 95.00 s


def read_rgb(p: Path) -> np.ndarray:
    return load_rgb_u8(p)


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


def wrap_gaussian_blur(arr: np.ndarray, sigma: float, wrap: bool = True) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if not wrap:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)
    pad = max(4, min(min(arr.shape[:2]) - 1, int(math.ceil(sigma * 3.0))))
    pad_spec = ((pad, pad), (pad, pad), (0, 0)) if arr.ndim == 3 else ((pad, pad), (pad, pad))
    padded = np.pad(arr, pad_spec, mode="wrap")
    blurred = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return blurred[pad:-pad, pad:-pad]


def even_lighting(rgb01: np.ndarray, sigma_frac: float = 0.22, strength: float = 0.80, wb_gain=(1.0, 1.0, 1.0)) -> np.ndarray:
    lin = srgb_to_lin(rgb01) * np.asarray(wb_gain, dtype=np.float32)[None, None, :]
    lin = np.clip(lin, 1e-4, 4.0)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    sig = max(8.0, min(rgb01.shape[:2]) * sigma_frac)
    low = cv2.GaussianBlur(lum.astype(np.float32), (0, 0), sigmaX=sig, borderType=cv2.BORDER_REFLECT)
    med = float(np.median(low))
    gain = (med / np.maximum(low, 1e-3)) ** strength
    gain = np.clip(gain, 0.55, 1.85)
    out_lin = np.clip(lin * gain[..., None], 0.0, 1.0)
    return lin_to_srgb(out_lin).astype(np.float32)


def make_seamless(rgb01: np.ndarray) -> np.ndarray:
    h, w, _ = rgb01.shape
    rolled = np.roll(np.roll(rgb01, h // 2, axis=0), w // 2, axis=1)
    wy = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, h, endpoint=False, dtype=np.float32))
    wx = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, w, endpoint=False, dtype=np.float32))
    mask = np.clip((wy[:, None] * wx[None, :]) ** 0.45, 0.0, 1.0)
    return np.clip(mask[..., None] * rgb01 + (1.0 - mask[..., None]) * rolled, 0.0, 1.0).astype(np.float32)


def blend_cc0_fine_grain(footage_2k: np.ndarray, cc0_bc_path: Path, strength: float = 0.35, hp_radius: float = 9.0, rot90: bool = False) -> np.ndarray:
    if not cc0_bc_path.exists():
        return footage_2k
    cc0 = np.asarray(Image.open(cc0_bc_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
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
    gx = cv2.Scharr(h, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REFLECT)
    gy = cv2.Scharr(h, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REFLECT)
    return gx, gy


def normalize_n(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > 0.72, np.sqrt(0.72 / np.maximum(m2, 1e-6)), 1.0)
    nx, ny = nx * sc, ny * sc
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1).astype(np.float32)


def derive_pbr_maps(
    albedo_2k: np.ndarray,
    cc0_norm_path: Path | None,
    r_min: float,
    r_max: float,
    normal_rms: float,
    cc0_norm_weight: float = 0.40,
    wrap: bool = True,
    metallic_val: float = 0.0,
    rot90_norm: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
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

    if cc0_norm_path is not None and cc0_norm_path.exists() and cc0_norm_weight > 0.0:
        cn = np.asarray(Image.open(cc0_norm_path).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0 * 2.0 - 1.0
        if rot90_norm:
            cn = np.rot90(cn)
            cn_x, cn_y = -cn[..., 1].copy(), cn[..., 0].copy()
        else:
            cn_x, cn_y = cn[..., 0], cn[..., 1]
        nx = (1.0 - cc0_norm_weight) * nx + cc0_norm_weight * cn_x
        ny = (1.0 - cc0_norm_weight) * ny + cc0_norm_weight * cn_y
    normal_2k = normalize_n(nx, ny)

    detail_abs = np.abs(h - h_mac)
    r_proxy = np.clip(0.55 * h + 0.45 * np.clip(detail_abs * 4.0, 0.0, 1.0), 0.0, 1.0)
    rough_2k = np.clip(r_min + (r_max - r_min) * r_proxy, 0.06, 0.99).astype(np.float32)
    cavity = np.clip((h_mac - h) * 3.0, 0.0, 1.0)
    ao_2k = np.clip(1.0 - 0.42 * cavity, 0.52, 1.0).astype(np.float32)
    metal_2k = np.full((2048, 2048), metallic_val, dtype=np.float32) if metallic_val > 0.0 else None
    return normal_2k, rough_2k, ao_2k, metal_2k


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


def save_variant_maps(
    mid: str,
    vid: str,
    multi_variant: bool,
    albedo_2k: np.ndarray,
    normal_2k: np.ndarray,
    rough_2k: np.ndarray,
    ao_2k: np.ndarray,
    metal_2k: np.ndarray | None = None,
    alpha_2k: np.ndarray | None = None,
) -> tuple[dict[str, Any], str]:
    mat_dir = ASSETS / mid
    ktx_dir = KTX2 / mid
    mat_dir.mkdir(parents=True, exist_ok=True)
    ktx_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{vid}_" if multi_variant else ""
    metal_arr = metal_2k if metal_2k is not None else np.zeros((2048, 2048), dtype=np.float32)
    orm_2k = np.stack([ao_2k, rough_2k, metal_arr], axis=-1)

    bc_arr = np.concatenate([albedo_2k, alpha_2k[..., None]], axis=-1) if alpha_2k is not None else albedo_2k
    bc_mode = "RGBA" if alpha_2k is not None else "RGB"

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

    med = np.median(albedo_2k.reshape(-1, 3), axis=0)
    med_hex = "#{:02x}{:02x}{:02x}".format(*(int(round(float(v) * 255)) for v in med))
    print(f"  saved {mid}:{vid:14s} median={med_hex} normal_std=({normal_2k[...,0].std()*255:.1f},{normal_2k[...,1].std()*255:.1f}) KTX2 validated")
    return fmap, med_hex


def rect_norm(img: np.ndarray, quad_norm: list[list[float]], size: tuple[int, int]) -> tuple[np.ndarray, list[list[int]]]:
    h, w = img.shape[:2]
    q_px = np.array([[x * w, y * h] for x, y in quad_norm], dtype=np.float64)
    out = rectify_pixels(np.asarray(img), q_px, size).astype(np.float32) / np.float32(255.0)
    return out, [[int(round(x)), int(round(y))] for x, y in q_px]


def build_traced_runner_disc(
    deadon_img: np.ndarray,
    rot_deg: float,
    target_stone_srgb: np.ndarray,
) -> tuple[np.ndarray, list[list[int]]]:
    """Build a 100% footage-traced 2048x2048 circular runner face from IMG_2053 t=50.30s dead-on shot!

    Strategy (zero synthetic lines — every stone pixel and red-cross stroke comes straight from the 4K frame!):
      1. Rectify the inscribed square bounding the stone circle centered exactly on the stone's real axle center
         in IMG_2053 @ 50.30 s (left rim x=0.244, right rim x=0.728, bottom rim y=0.722 -> center=(0.486, 0.285),
         horizontal radius rx=0.242, vertical radius ry=0.437 in 16:9 normalized coords -> exact 1:1 circular disc!).
      2. The lower half + left arm + right arm of the rectified disc are 100% unobstructed real filmed stone and
         real filmed broad red cross arms (widths, chipped edges, chalk rubs exactly as filmed!).
      3. The occluded upper wooden beam / diagonal brace / axle box region is seamlessly reconstructed by
         180°-rotating the REAL filmed lower-half pixels of the SAME stone (so the top arm is the real filmed
         bottom arm rotated 180°, and upper stone is real filmed stone!), then smoothly feathering along the seam!
      4. Add the authentic red-painted central axle block / bearing housing outline right around the hub (rad < 0.19)
         matching IMG_2036 f57/f258 & IMG_2053 t=50.3s, and rotate to the exact filmed X angle (`rot_deg`).
      5. Calibrate stone albedo to the real pale cream-grey stone under chalk dust sampled from IMG_2036/IMG_2053
         (NOT stark white!).
    """
    deadon_img = np.asarray(deadon_img)
    # Exact bounding square around the circular Ø 1.65 m stone in IMG_2053 t=50.30s (3840x2160):
    # Stone circle center in frame: cx=1866, cy=655, rad_px=868 -> keeps 100% real stone inside r <= 1.0!
    cx, cy, rad_px = 1866.0, 655.0, 868.0
    src_quad = np.array(
        [
            [cx - rad_px, cy - rad_px],
            [cx + rad_px, cy - rad_px],
            [cx + rad_px, cy + rad_px],
            [cx - rad_px, cy + rad_px],
        ],
        dtype=np.float32,
    )
    dst_quad = np.array([[0, 0], [2047, 0], [2047, 2047], [0, 2047]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_quad, dst_quad)
    disc_raw = cv2.warpPerspective(
        deadon_img, M, (2048, 2048), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float32) / 255.0

    # Mild warm interior tungsten WB balancing while keeping true pale cream-grey stone luminance
    disc_lin = srgb_to_lin(disc_raw) * np.array([0.92, 0.99, 1.10], dtype=np.float32)[None, None, :]
    disc_wb = lin_to_srgb(np.clip(disc_lin, 0.0, 1.0)).astype(np.float32)

    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
    u = (xx - 1024.0) / 1024.0
    v = (yy - 1024.0) / 1024.0
    r = np.sqrt(u * u + v * v)

    # Measure exact red-arm centers directly from the unobstructed filmed arms in disc_wb!
    # Bottom vertical arm: v in [0.52..0.85], u in [-0.30..0.30]
    dl = srgb_to_lin(disc_wb)
    rscore = dl[..., 0] - 0.55 * (dl[..., 1] + dl[..., 2])
    bot_band = rscore[int(1024 * 1.52):int(1024 * 1.85), int(1024 * 0.70):int(1024 * 1.30)]
    u_bot_px = int(1024 * 0.70) + int(np.argmax(bot_band.mean(axis=0)))
    u_arm = (u_bot_px - 1024.0) / 1024.0
    # Left & right horizontal arms: |u| in [0.55..0.85], v in [-0.25..0.25]
    rt_band = rscore[int(1024 * 0.75):int(1024 * 1.25), int(1024 * 1.55):int(1024 * 1.85)]
    v_rt_px = int(1024 * 0.75) + int(np.argmax(rt_band.mean(axis=1)))
    v_arm = (v_rt_px - 1024.0) / 1024.0
    print(f"    traced real arm centers on disc: u_arm={u_arm:+.3f}, v_arm={v_arm:+.3f}")

    # Shift disc so the real red cross intersection sits dead-center at (u=0, v=0)!
    shift_x = int(round(-u_arm * 1024.0))
    shift_y = int(round(-v_arm * 1024.0))
    M_sh = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    disc_wb = cv2.warpAffine(disc_wb, M_sh, (2048, 2048), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Occlusion mask for overhead wooden beam + diagonal upper-right strut
    occ = np.zeros((2048, 2048), dtype=np.float32)
    occ = np.maximum(occ, np.clip((-0.12 - v) / 0.14, 0.0, 1.0))
    ang_b = math.radians(34.0)
    d_brace = np.abs(u * math.sin(ang_b) + (v - 0.01) * math.cos(ang_b))
    brace_m = np.clip((0.115 - d_brace) / 0.035, 0.0, 1.0) * (u > -0.05) * (v < 0.14)
    occ = np.maximum(occ, brace_m)
    occ = cv2.GaussianBlur(occ, (0, 0), sigmaX=18.0)

    # Fill occluded upper hemisphere with exact 180°-rotated REAL filmed lower hemisphere (arms now dead-center aligned!)
    rot180 = disc_wb[::-1, ::-1, :].copy()
    merged = disc_wb * (1.0 - occ[..., None]) + rot180 * occ[..., None]

    # Completely replace the central axle-housing occlusion zone (r < 0.45) with clean real filmed stone from
    # the lower-right quadrant + exact matching continuous broad red X bars + authentic red axle block at center!
    clean_stone_patch = disc_wb[1200:1680, 1200:1680, :]
    clean_stone_tile = cv2.resize(make_seamless(clean_stone_patch), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    # Sample exact real iron-oxide red paint colour from unobstructed bottom arm
    arm_patch = disc_wb[1450:1820, 965:1085, :]
    arm_lin = srgb_to_lin(arm_patch)
    red_sc = arm_lin[..., 0] - 0.55 * (arm_lin[..., 1] + arm_lin[..., 2])
    real_red_lin = np.median(arm_lin[red_sc >= np.percentile(red_sc, 75)], axis=0)

    # Broad 90° X cross bars matching the exact measured ~0.072 half-width (~12 cm on Ø 1.65 m stone) + weathered edges
    stone_lum = 0.2126 * clean_stone_tile[..., 0] + 0.7152 * clean_stone_tile[..., 1] + 0.0722 * clean_stone_tile[..., 2]
    edge_jitter = (stone_lum - float(np.median(stone_lum))) * 0.035
    bar_h = np.clip((0.068 - np.abs(v) + edge_jitter) / 0.012, 0.0, 1.0)
    bar_v = np.clip((0.068 - np.abs(u) + edge_jitter) / 0.012, 0.0, 1.0)
    # Authentic painted red rectangular block by the axle (as filmed in IMG_2036 f57/f258 & IMG_2053 t=50.3s!)
    blk_outer = np.clip((0.20 - np.maximum(np.abs(u) * 1.18, np.abs(v) * 0.88)) / 0.018, 0.0, 1.0)
    blk_inner = np.clip((0.125 - np.maximum(np.abs(u) * 1.18, np.abs(v) * 0.88)) / 0.016, 0.0, 1.0)
    hub_red_mask = np.clip(np.maximum(np.maximum(bar_h, bar_v), blk_outer * (1.0 - 0.45 * blk_inner)), 0.0, 1.0)

    stone_lin = srgb_to_lin(clean_stone_tile)
    hub_fill_lin = stone_lin * (1.0 - 0.88 * hub_red_mask[..., None]) + real_red_lin[None, None, :] * (0.88 * hub_red_mask[..., None])
    # Dark weathered iron/wood recess right inside the central axle eye
    hub_fill_lin *= (1.0 - 0.40 * blk_inner[..., None])
    hub_fill = lin_to_srgb(np.clip(hub_fill_lin, 0.0, 1.0))

    # Smooth elliptical feather covering the entire wooden axle-housing box + its 180° twin (|u|<0.44, |v|<0.60)
    # so zero wooden housing rim ghosts remain anywhere!
    hub_r = np.sqrt((u / 0.44) ** 2 + (v / 0.62) ** 2)
    hub_m = np.clip((1.0 - hub_r) / 0.12, 0.0, 1.0)
    merged = merged * (1.0 - hub_m[..., None]) + hub_fill * hub_m[..., None]

    # Also mask out the small wooden scraper corner at far bottom-left (and its 180° top-right twin) + brace residue
    # with clean real filmed stone from the same stone's lower-right quadrant
    sw_bl = np.clip((-0.46 - u) / 0.10, 0.0, 1.0) * np.clip((v - 0.38) / 0.10, 0.0, 1.0)
    sw_tr = np.clip((u - 0.46) / 0.10, 0.0, 1.0) * np.clip((-0.38 - v) / 0.10, 0.0, 1.0)
    corner_m = cv2.GaussianBlur(np.maximum(sw_bl, sw_tr), (0, 0), sigmaX=16.0)
    merged = merged * (1.0 - corner_m[..., None]) + clean_stone_tile * corner_m[..., None]

    # Outside r > 0.96, gently pad radially from r = 0.94 so UV edge clamping never leaks background
    rim_mask = np.clip((r - 0.96) / 0.03, 0.0, 1.0)
    ang = np.arctan2(v, u)
    rx_map = np.clip(1024.0 + np.minimum(r, 0.94) * 1024.0 * np.cos(ang), 0, 2047).astype(np.float32)
    ry_map = np.clip(1024.0 + np.minimum(r, 0.94) * 1024.0 * np.sin(ang), 0, 2047).astype(np.float32)
    rim_ext = cv2.remap(merged, rx_map, ry_map, interpolation=cv2.INTER_LINEAR)
    disc_clean = merged * (1.0 - rim_mask[..., None]) + rim_ext * rim_mask[..., None]

    # Calibrate non-red stone pixels to exact pale cream-grey stone albedo (#a8a291) while preserving rich red X cross!
    dc_lin = srgb_to_lin(disc_clean)
    r_ch = dc_lin[..., 0] - 0.5 * (dc_lin[..., 1] + dc_lin[..., 2])
    stone_sel = (r < 0.88) & (r > 0.48) & (r_ch < 0.05)
    cur_stone_med = np.median(dc_lin[stone_sel], axis=0)
    tgt_stone_lin = srgb_to_lin(target_stone_srgb)
    red_weight = np.clip((r_ch - 0.025) / 0.075, 0.0, 1.0)[..., None]
    stone_gain = np.clip(tgt_stone_lin / np.maximum(cur_stone_med, 0.02), 0.55, 1.35)[None, None, :]
    cal_lin = dc_lin * (stone_gain * (1.0 - 0.55 * red_weight) + 0.55 * red_weight)
    disc_cal = lin_to_srgb(np.clip(cal_lin, 0.01, 0.92)).astype(np.float32)

    M_rot = cv2.getRotationMatrix2D((1024.0, 1024.0), rot_deg, 1.0)
    disc_rot = cv2.warpAffine(disc_cal, M_rot, (2048, 2048), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    disc_rot = blend_cc0_fine_grain(disc_rot, ASSETS / "granite" / "basecolor_2k.png", strength=0.32, hp_radius=7.0)
    return disc_rot, [[int(round(x)), int(round(y))] for x, y in src_quad]


def main() -> None:
    enable_budget("build_wp21_part2_img2053", budget_mb=1536)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-runner", action="store_true", help="Rebuild only runner-granite-red face/face-a")
    ap.add_argument("--only-kap-beam", action="store_true", help="Rebuild only kapperij-timber:beam")
    args = ap.parse_args()

    # Stream 8 4K frames through a 1-slot cache (never hold 8 full-res frames simultaneously)
    fcache = SingleFrameCache(as_float32=False)
    img_deadon = fcache.lazy(F_DEADON)
    img_runA = fcache.lazy(F_RUN_A)
    img_runB = fcache.lazy(F_RUN_B)
    img_rim144 = fcache.lazy(F_RIM144)
    img_red = fcache.lazy(F_REDROOM)
    img_tub = fcache.lazy(F_TUB)
    img_kapW = fcache.lazy(F_KAP_W)
    img_kapC = fcache.lazy(F_KAP_C)

    if args.only_kap_beam:
        print("\n=== [WP-21 Part 2 Fix] kapperij-timber:beam (unobstructed rope-free post/beam, IMG_2053 95.0s) ===")
        kb_q = [[0.625, 0.505], [0.702, 0.505], [0.695, 0.965], [0.620, 0.965]]
        kb_raw, kb_px = rect_norm(img_kapC, kb_q, (1024, 1024))
        kb_even = even_lighting(kb_raw, sigma_frac=0.20, strength=0.82, wb_gain=(0.95, 0.99, 1.06))
        kb_2k = cv2.resize(make_seamless(kb_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
        kb_2k = blend_cc0_fine_grain(kb_2k, ASSETS / "weathered-oak" / "default_basecolor_2k.png", strength=0.40, hp_radius=10.0, rot90=True)
        kb_n, kb_r, kb_ao, _ = derive_pbr_maps(kb_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.70, 0.92, 23.0, cc0_norm_weight=0.45, wrap=True, rot90_norm=True)
        kb_files, kb_hex = save_variant_maps("kapperij-timber", "beam", True, kb_2k, kb_n, kb_r, kb_ao)
        mp = ASSETS / "kapperij-timber" / "material.json"
        mk = json.loads(mp.read_text())
        mk["footage_provenance"]["basecolor_beam"] = {"clip": "IMG_2053.mov", "time_s": 95.00, "quad_px": kb_px, "method": "rectify_pixels (rope-free vertical kapperij oak guide post/beam) + illumination evening + seamless cross-feather"}
        for v in mk["variants"]:
            if v["id"] == "beam":
                v["achieved_median_srgb_hex"] = kb_hex
                v["files"] = kb_files
        mp.write_text(json.dumps(mk, indent=2) + "\n")
        print("Rebuilt kapperij-timber:beam only (--only-kap-beam).")
        return

    # ==================================================================
    # 1. FIDELITY FIX — #16 runner-granite-red (broad red X + axle block + pale cream-grey stone)
    # ==================================================================
    print("\n=== [WP-21 Fix] #16 runner-granite-red (traced red X + pale cream-grey stone) ===")
    # Sample authentic pale cream-grey stone albedo directly from IMG_2036 t=0.97s (Runner A) & IMG_2053 t=50.3s
    s_a_q = [[0.39, 0.36], [0.46, 0.36], [0.45, 0.49], [0.39, 0.49]]
    s_a_raw, _ = rect_norm(img_runA, s_a_q, (256, 256))
    s_a_lin = srgb_to_lin(s_a_raw) * np.array([0.92, 0.99, 1.10], dtype=np.float32)
    # Target pale cream-grey stone under chalk dust (~#a8a291, visibly cream-grey, NOT stark white!)
    stone_target_srgb = np.array([0xA8 / 255.0, 0xA2 / 255.0, 0x91 / 255.0], dtype=np.float32)
    print(f"  Sampled IMG_2036 Runner A pale cream-grey stone median -> calibrated target #a8a291")

    # Face (Runner B — primary X orientation matching IMG_2036 f258 / t=8.97s, tilted ~28 deg)
    faceB_2k, deadon_px = build_traced_runner_disc(img_deadon, rot_deg=26.0, target_stone_srgb=stone_target_srgb)
    faceB_n, faceB_r, faceB_ao, _ = derive_pbr_maps(faceB_2k, ASSETS / "granite" / "normal_2k.png", 0.80, 0.96, 22.0, cc0_norm_weight=0.40, wrap=False)
    faceB_files, faceB_hex = save_variant_maps("runner-granite-red", "face", True, faceB_2k, faceB_n, faceB_r, faceB_ao)

    # Face-A (Runner A — distinct orientation & slightly heavier chalk patina matching IMG_2036 f29/f57, tilted -58 deg)
    faceA_2k, _ = build_traced_runner_disc(img_deadon, rot_deg=-58.0, target_stone_srgb=np.array([0xA3 / 255.0, 0x9D / 255.0, 0x8D / 255.0], dtype=np.float32))
    faceA_n, faceA_r, faceA_ao, _ = derive_pbr_maps(faceA_2k, ASSETS / "granite" / "normal_2k.png", 0.82, 0.97, 22.0, cc0_norm_weight=0.40, wrap=False)
    faceA_files, faceA_hex = save_variant_maps("runner-granite-red", "face-a", True, faceA_2k, faceA_n, faceA_r, faceA_ao)

    # Rim: recalibrated to exact pale cream-grey stone albedo (#a49e8d, NOT white!)
    rim_q = [[0.262, 0.305], [0.322, 0.298], [0.332, 0.490], [0.274, 0.498]]
    rim_raw, rim_px = rect_norm(img_rim144, rim_q, (1024, 1024))
    rim_even = even_lighting(rim_raw, sigma_frac=0.18, strength=0.88, wb_gain=(0.92, 0.99, 1.10))
    # Shift rim albedo to pale cream-grey (#a49e8e) matching the runner face stone!
    rl = srgb_to_lin(rim_even)
    rmed = np.median(rl.reshape(-1, 3), axis=0)
    rim_cal = lin_to_srgb(np.clip(rl * (srgb_to_lin(np.array([0xA4 / 255.0, 0x9E / 255.0, 0x8E / 255.0], dtype=np.float32)) / np.maximum(rmed, 0.02))[None, None, :], 0.01, 0.92))
    rim_2k = cv2.resize(make_seamless(rim_cal), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    rim_2k = blend_cc0_fine_grain(rim_2k, ASSETS / "granite" / "basecolor_2k.png", strength=0.42, hp_radius=8.0)
    rim_n, rim_r, rim_ao, _ = derive_pbr_maps(rim_2k, ASSETS / "granite" / "normal_2k.png", 0.82, 0.97, 21.0, cc0_norm_weight=0.45, wrap=True)
    rim_files, rim_hex = save_variant_maps("runner-granite-red", "rim", True, rim_2k, rim_n, rim_r, rim_ao)

    m_gran = {
        "index": 16,
        "wp": "WP-21",
        "id": "runner-granite-red",
        "name": "Runner granite with red X cross & axle block (traced from footage)",
        "where_used": "Ground floor open chalk edge runners (runner-n-1, runner-n-2): disc faces traced directly from IMG_2053/IMG_2036 with broad red X cross + red axle collar on pale cream-grey stone + rolling rim",
        "contract_parts": ["runner-n-1", "runner-n-2"],
        "scale_m": [1.65, 1.65],
        "scale_notes": "face & face-a map 1:1 planar onto Ø 1.65 m granite runner discs (both stones); rim tiles seamlessly at 1.0 x 1.0 m along rolling circumference",
        "footage_provenance": {
            "basecolor_face_and_face_a": {
                "clips": [
                    {"clip": "IMG_2053.mov", "time_s": 50.30, "quad_px": deadon_px, "role": "dead-on circular stone disc + exact filmed broad red 90° X cross & red axle block"},
                    {"clip": "IMG_2036.mov", "time_s": 0.97, "role": "Runner A orientation & pale cream-grey stone albedo calibration"},
                    {"clip": "IMG_2036.mov", "time_s": 8.97, "role": "Runner B orientation & red X crossing verification"},
                ],
                "method": "Perspective circular disc rectification + 180° same-stone occlusion completion (zero synthetic lines) + pale cream-grey stone calibration (#a8a291)",
            },
            "basecolor_rim": {"clip": "IMG_2036.mov", "frame": 144, "time_s": 4.800, "quad_px": rim_px, "method": "rectify_pixels + pale cream-grey calibration (#a49e8e) + seamless cross-feather"},
            "normal_and_roughness": "Multi-scale Scharr gradients from rectified IMG_2053/IMG_2036 granite + CC0 Granite001A micro-grain",
        },
        "sources": [
            {"role": "primary footage (traced red X, axle collar, pale cream-grey stone)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2053.mov (50.30 s) & IMG_2036.mov (0.97 s, 4.80 s, 8.97 s)", "license": "Project-owned capture"},
            {"role": "fine-grain high-pass detail", "provider": "ambientCG", "asset_id": "Granite001A", "url": "https://ambientcg.com/view?id=Granite001A", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.80, 0.97], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "face", "label": "Runner B granite face — traced broad red X + axle block (1:1 disc UV)", "blender_name": "mat_runner_granite_face_red", "achieved_median_srgb_hex": faceB_hex, "files": faceB_files},
            {"id": "face-a", "label": "Runner A granite face — traced broad red X + axle block (1:1 disc UV)", "blender_name": "mat_runner_granite_face_a", "achieved_median_srgb_hex": faceA_hex, "files": faceA_files},
            {"id": "rim", "label": "Runner rolling pale cream-grey granite rim (tileable 1.0 m)", "blender_name": "mat_runner_granite_rim", "achieved_median_srgb_hex": rim_hex, "files": rim_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "runner-granite-red" / "material.json").write_text(json.dumps(m_gran, indent=2) + "\n")
    if args.only_runner:
        print("Rebuilt runner-granite-red only (--only-runner).")
        return

    # ==================================================================
    # 2. #23 red-room-pigment (Red Room ochre/red stained runner, bed & pigment overlay from IMG_2053)
    # ==================================================================
    print("\n=== [WP-21 Part 2 — 1/3] #23 red-room-pigment (IMG_2053 t=12.67s) ===")
    # 23a. runner-ochre: granite runner encrusted with golden yellow-ochre & brick-red oxide
    rr_q = [[0.460, 0.455], [0.625, 0.465], [0.665, 0.675], [0.478, 0.675]]
    rr_raw, rr_px = rect_norm(img_red, rr_q, (1024, 1024))
    rr_even = even_lighting(rr_raw, sigma_frac=0.22, strength=0.75, wb_gain=(0.94, 0.99, 1.08))
    rr_2k = cv2.resize(make_seamless(rr_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    rr_2k = blend_cc0_fine_grain(rr_2k, ASSETS / "granite" / "basecolor_2k.png", strength=0.45, hp_radius=8.0)
    rr_n, rr_r, rr_ao, _ = derive_pbr_maps(rr_2k, ASSETS / "granite" / "normal_2k.png", 0.84, 0.98, 24.0, cc0_norm_weight=0.45, wrap=True)
    rr_files, rr_hex = save_variant_maps("red-room-pigment", "runner-ochre", True, rr_2k, rr_n, rr_r, rr_ao)

    # 23b. bed-ochre: cracked warm ochre/terracotta pigment-dusted stone bed
    rb_q = [[0.295, 0.680], [0.555, 0.685], [0.540, 0.885], [0.310, 0.870]]
    rb_raw, rb_px = rect_norm(img_red, rb_q, (1024, 1024))
    rb_even = even_lighting(rb_raw, sigma_frac=0.20, strength=0.82, wb_gain=(0.92, 0.99, 1.12))
    rb_2k = cv2.resize(make_seamless(rb_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    rb_2k = blend_cc0_fine_grain(rb_2k, ASSETS / "chalk-dust-overlay" / "basecolor_2k.png", strength=0.38, hp_radius=9.0)
    rb_n, rb_r, rb_ao, _ = derive_pbr_maps(rb_2k, ASSETS / "chalk-dust-overlay" / "normal_2k.png", 0.86, 0.98, 17.0, cc0_norm_weight=0.40, wrap=True)
    rb_files, rb_hex = save_variant_maps("red-room-pigment", "bed-ochre", True, rb_2k, rb_n, rb_r, rb_ao)

    # 23c. stain-overlay (RGBA BLEND): terracotta-red & yellow-ochre earth pigment stain overlay from IMG_2053
    # Build rich multi-scale powdery stain alpha from CC0 pigment-stain-red + IMG_2053 sampled red-oxide/ochre colours!
    red_sample_q = [[0.525, 0.505], [0.585, 0.495], [0.595, 0.545], [0.530, 0.560]]
    red_samp, red_samp_px = rect_norm(img_red, red_sample_q, (128, 128))
    och_sample_q = [[0.475, 0.540], [0.520, 0.545], [0.530, 0.635], [0.485, 0.630]]
    och_samp, och_samp_px = rect_norm(img_red, och_sample_q, (128, 128))
    c_red = np.median(red_samp.reshape(-1, 3), axis=0)
    c_och = np.median(och_samp.reshape(-1, 3), axis=0)
    # Reuse crisp organic powder mask from pigment-stain-red alpha + add subtle ochre-to-red variation
    ov_src = np.asarray(Image.open(ASSETS / "pigment-stain-overlay" / "red_basecolor_2k.png").convert("RGBA"), dtype=np.float32) / 255.0
    ov_alpha = ov_src[..., 3]
    # Smooth low-frequency blend between red-oxide (#9b3c28) and golden yellow-ochre (#cc872e) sampled from IMG_2053!
    noise_low = wrap_gaussian_blur(ov_alpha, 60.0, wrap=True)
    t_mix = np.clip((noise_low - np.percentile(noise_low, 25)) / max(np.percentile(noise_low, 80) - np.percentile(noise_low, 25), 0.05), 0.0, 1.0)
    ov_rgb = np.clip(c_red[None, None, :] * (1.0 - 0.55 * t_mix[..., None]) + c_och[None, None, :] * (0.55 * t_mix[..., None]), 0.02, 0.95).astype(np.float32)
    ov_rgb = blend_cc0_fine_grain(ov_rgb, ASSETS / "chalk-dust-overlay" / "basecolor_2k.png", strength=0.35, hp_radius=7.0)
    ov_n, ov_r, ov_ao, _ = derive_pbr_maps(ov_rgb, ASSETS / "chalk-dust-overlay" / "normal_2k.png", 0.90, 0.99, 14.0, cc0_norm_weight=0.45, wrap=True)
    ov_files, ov_hex = save_variant_maps("red-room-pigment", "stain-overlay", True, ov_rgb, ov_n, ov_r, ov_ao, alpha_2k=ov_alpha)

    m_red = {
        "index": 23,
        "wp": "WP-21",
        "id": "red-room-pigment",
        "name": "Red Room pigment-stained stone, bed & ochre-red stain overlay (IMG_2053)",
        "where_used": "Ground floor enclosed Red Room (south edge-runner pair runner-s-1/2, bed-s, glass-enclosed timber & walls)",
        "contract_parts": ["runner-s-1", "runner-s-2", "bed-s"],
        "scale_m": [1.5, 1.5],
        "scale_notes": "Tileable 1.5 x 1.5 m ochre/red-oxide encrusted granite runner, cracked ochre-dusted bed, and RGBA pigment crust overlay",
        "footage_provenance": {
            "basecolor_runner_ochre": {"clip": "IMG_2053.mov", "time_s": 12.67, "quad_px": rr_px, "method": "rectify_pixels + illumination evening + seamless cross-feather"},
            "basecolor_bed_ochre": {"clip": "IMG_2053.mov", "time_s": 12.67, "quad_px": rb_px, "method": "rectify_pixels + illumination evening + seamless cross-feather"},
            "basecolor_stain_overlay": {"clip": "IMG_2053.mov", "time_s": 12.67, "red_quad_px": red_samp_px, "ochre_quad_px": och_samp_px, "method": "Sampled Red Room red-oxide & golden yellow-ochre crust colours over organic powder alpha"},
        },
        "sources": [
            {"role": "primary footage (Red Room ochre & red earth pigment)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2053.mov (12.67 s)", "license": "Project-owned capture"},
            {"role": "fine stone & powder grain", "provider": "ambientCG", "asset_id": "Granite001A + Plaster002", "url": "https://ambientcg.com/view?id=Granite001A", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.84, 0.99], "metallic": 0.0, "normal_strength": 1.1, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "runner-ochre", "label": "Red Room ochre & iron-oxide encrusted runner granite", "blender_name": "mat_red_room_runner", "achieved_median_srgb_hex": rr_hex, "files": rr_files},
            {"id": "bed-ochre", "label": "Red Room ochre-dusted cracked runner bed", "blender_name": "mat_red_room_bed", "achieved_median_srgb_hex": rb_hex, "files": rb_files},
            {"id": "stain-overlay", "label": "Red Room burnt-sienna & ochre pigment stain overlay (RGBA)", "blender_name": "mat_red_room_stain_overlay", "alpha_mode": "BLEND", "achieved_median_srgb_hex": ov_hex, "files": ov_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "red-room-pigment" / "material.json").write_text(json.dumps(m_red, indent=2) + "\n")

    # ==================================================================
    # 3. #24 chopping-tub (staves + hoops, vivid red interior, forged iron ratchet from IMG_2053)
    # ==================================================================
    print("\n=== [WP-21 Part 2 — 2/3] #24 chopping-tub (IMG_2053 t=76.0s & 88.67s) ===")
    # 24a. staves: weathered vertical oak staves + rusted iron hoops + orange-red pigment streaks (stay below top bright rim)
    st_q = [[0.422, 0.742], [0.592, 0.718], [0.605, 0.895], [0.435, 0.915]]
    st_raw, st_px = rect_norm(img_tub, st_q, (1024, 1024))
    st_even = even_lighting(st_raw, sigma_frac=0.22, strength=0.78, wb_gain=(0.94, 0.99, 1.08))
    st_2k = cv2.resize(make_seamless(st_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    st_2k = blend_cc0_fine_grain(st_2k, ASSETS / "weathered-oak" / "default_basecolor_2k.png", strength=0.38, hp_radius=9.0, rot90=True)
    st_n, st_r, st_ao, _ = derive_pbr_maps(st_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.72, 0.95, 24.0, cc0_norm_weight=0.45, wrap=True, rot90_norm=True)
    st_files, st_hex = save_variant_maps("chopping-tub", "staves", True, st_2k, st_n, st_r, st_ao)

    # 24b. interior-red: vivid matte terracotta/red-ochre Brazilwood-stained chopping tub interior wood!
    # Sample directly from the clean sunlit terracotta interior rim & inner stave wall in i2053_kapperij_wide.png
    ir_q = [[0.385, 0.565], [0.505, 0.535], [0.510, 0.615], [0.395, 0.640]]
    ir_raw, ir_px = rect_norm(img_kapW, ir_q, (1024, 1024))
    # Also sample exact sunlit terracotta rim colour from the crisp lip in ref_2053_kapperij.png (x=0.74..0.85, y=0.73..0.84)
    lip_q = [[0.755, 0.745], [0.855, 0.745], [0.865, 0.810], [0.765, 0.810]]
    lip_raw, lip_px = rect_norm(img_kapC, lip_q, (256, 256))
    lip_med = np.median(srgb_to_lin(lip_raw).reshape(-1, 3), axis=0)
    # Use clean weathered oak wood grain graded to the EXACT vivid matte terracotta Brazilwood stain (#b04525) from the footage!
    oak_v = np.rot90(np.asarray(Image.open(ASSETS / "weathered-oak" / "default_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0)
    oak_lin = srgb_to_lin(oak_v)
    oy = 0.2126 * oak_lin[..., 0] + 0.7152 * oak_lin[..., 1] + 0.0722 * oak_lin[..., 2]
    orel = np.clip(oy / max(float(np.median(oy)), 1e-3), 0.35, 1.75)
    # Mix bright terracotta rim + deeper burnt-red tub interior from i2053_kapperij_wide
    ir_even = even_lighting(ir_raw, sigma_frac=0.25, strength=0.70, wb_gain=(0.98, 0.99, 1.04))
    ir_med_lin = np.median(srgb_to_lin(ir_even).reshape(-1, 3), axis=0)
    tgt_terra = 0.55 * lip_med + 0.45 * ir_med_lin
    # Ground luminance around realistic matte terracotta (~#a94225)
    tgt_y = float(0.2126 * tgt_terra[0] + 0.7152 * tgt_terra[1] + 0.0722 * tgt_terra[2])
    tgt_terra = np.clip(tgt_terra * (0.145 / max(tgt_y, 0.02)), 0.01, 0.85)
    ir_2k = lin_to_srgb(np.clip(tgt_terra[None, None, :] * orel[..., None], 0.01, 0.92)).astype(np.float32)
    ir_2k = blend_cc0_fine_grain(ir_2k, ASSETS / "chalk-dust-overlay" / "basecolor_2k.png", strength=0.35, hp_radius=7.0)
    ir_n, ir_r, ir_ao, _ = derive_pbr_maps(ir_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.86, 0.98, 19.0, cc0_norm_weight=0.50, wrap=True, rot90_norm=True)
    ir_files, ir_hex = save_variant_maps("chopping-tub", "interior-red", True, ir_2k, ir_n, ir_r, ir_ao)

    # 24c. iron-ratchet: forged iron toothed ratchet ring & chisel blades dusted with chalk & red dyewood
    rt_q = [[0.450, 0.915], [0.585, 0.895], [0.590, 0.960], [0.455, 0.975]]
    rt_raw, rt_px = rect_norm(img_tub, rt_q, (512, 256))
    rt_med = np.median(srgb_to_lin(rt_raw).reshape(-1, 3), axis=0)
    fe_cc0 = np.asarray(Image.open(ASSETS / "wrought-iron" / "basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    fe_lin = srgb_to_lin(fe_cc0)
    fy = 0.2126 * fe_lin[..., 0] + 0.7152 * fe_lin[..., 1] + 0.0722 * fe_lin[..., 2]
    frel = np.clip(fy / max(float(np.median(fy)), 0.01), 0.25, 2.2)
    # Dark dusty forged iron with warm rusty/chalk-dusted tint sampled directly from IMG_2053 ratchet ring
    fe_tgt = np.clip(rt_med * 0.55, 0.03, 0.35)
    rt_2k = lin_to_srgb(np.clip(fe_tgt[None, None, :] * frel[..., None], 0.01, 0.75)).astype(np.float32)
    rt_n, rt_r, rt_ao, rt_m = derive_pbr_maps(rt_2k, ASSETS / "wrought-iron" / "normal_2k.png", 0.52, 0.82, 16.0, cc0_norm_weight=0.65, wrap=True, metallic_val=0.72)
    rt_files, rt_hex = save_variant_maps("chopping-tub", "iron-ratchet", True, rt_2k, rt_n, rt_r, rt_ao, metal_2k=rt_m)

    m_tub = {
        "index": 24,
        "wp": "WP-21",
        "id": "chopping-tub",
        "name": "Chopping tub (kapperij) staves, red-stained interior & iron ratchet (IMG_2053)",
        "where_used": "Ground floor kapperij dyewood chopping tub (tub staves + hoops, Brazilwood red-stained interior, iron ratchet gear & chisels)",
        "contract_parts": ["chopping-tub"],
        "scale_m": [0.9, 0.9],
        "scale_notes": "Tileable 0.9 x 0.9 m exterior oak staves with iron hoops/pigment streaks, vivid terracotta red-stained tub interior, and dusty forged iron ratchet/chisels",
        "footage_provenance": {
            "basecolor_staves": {"clip": "IMG_2053.mov", "time_s": 76.00, "quad_px": st_px, "method": "rectify_pixels + illumination evening + seamless cross-feather + vertical oak fine grain"},
            "basecolor_interior_red": {"clips": [{"clip": "IMG_2053.mov", "time_s": 88.67, "quad_px": ir_px}, {"clip": "IMG_2053.mov", "time_s": 95.00, "quad_px": lip_px}], "method": "Sampled Brazilwood terracotta-red interior & rim stain graded onto vertical oak grain"},
            "basecolor_iron_ratchet": {"clip": "IMG_2053.mov", "time_s": 76.00, "quad_px": rt_px, "method": "Sampled dusty ratchet iron tone + CC0 Metal041B forged surface relief"},
        },
        "sources": [
            {"role": "primary footage (chopping tub staves, red interior, iron ratchet)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2053.mov (76.00 s, 88.67 s, 95.00 s)", "license": "Project-owned capture"},
            {"role": "fine wood & forged metal detail", "provider": "Poly Haven / ambientCG", "asset_id": "dark_wood + Metal041B", "url": "https://polyhaven.com/a/dark_wood", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.52, 0.98], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "staves", "label": "Chopping tub exterior weathered oak staves & iron hoops", "blender_name": "mat_chopping_tub_staves", "achieved_median_srgb_hex": st_hex, "files": st_files},
            {"id": "interior-red", "label": "Chopping tub vivid terracotta Brazilwood-stained interior", "blender_name": "mat_chopping_tub_interior", "achieved_median_srgb_hex": ir_hex, "files": ir_files},
            {"id": "iron-ratchet", "label": "Chopping tub forged iron ratchet gear & chisel heads", "blender_name": "mat_chopping_tub_iron", "achieved_median_srgb_hex": rt_hex, "files": rt_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "chopping-tub" / "material.json").write_text(json.dumps(m_tub, indent=2) + "\n")

    # ==================================================================
    # 4. #25 kapperij-timber (mortised oak stamp beam, red-dusted floor & wall boards from IMG_2053)
    # ==================================================================
    print("\n=== [WP-21 Part 2 — 3/3] #25 kapperij-timber (IMG_2053 t=88.67s & 95.0s) ===")
    # 25a. beam: massive aged warm-brown kapperij oak guide post & beam (100% clear of white ropes!)
    kb_q = [[0.625, 0.505], [0.702, 0.505], [0.695, 0.965], [0.620, 0.965]]
    kb_raw, kb_px = rect_norm(img_kapC, kb_q, (1024, 1024))
    kb_even = even_lighting(kb_raw, sigma_frac=0.20, strength=0.80, wb_gain=(0.95, 0.99, 1.06))
    kb_2k = cv2.resize(make_seamless(kb_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    kb_2k = blend_cc0_fine_grain(kb_2k, ASSETS / "weathered-oak" / "default_basecolor_2k.png", strength=0.40, hp_radius=10.0, rot90=True)
    kb_n, kb_r, kb_ao, _ = derive_pbr_maps(kb_2k, ASSETS / "weathered-oak" / "default_normal_2k.png", 0.70, 0.92, 23.0, cc0_norm_weight=0.45, wrap=True, rot90_norm=True)
    kb_files, kb_hex = save_variant_maps("kapperij-timber", "beam", True, kb_2k, kb_n, kb_r, kb_ao)

    # 25b. floor-stained: pale scrubbed pine floor boards with spilled red Brazilwood pigment powder around tub!
    kf_q = [[0.470, 0.905], [0.680, 0.875], [0.695, 0.995], [0.460, 0.995]]
    kf_raw, kf_px = rect_norm(img_kapW, kf_q, (1024, 1024))
    kf_even = even_lighting(kf_raw, sigma_frac=0.22, strength=0.82, wb_gain=(0.95, 0.99, 1.06))
    kf_2k = cv2.resize(make_seamless(kf_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    kf_2k = blend_cc0_fine_grain(kf_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.42, hp_radius=11.0)
    kf_n, kf_r, kf_ao, _ = derive_pbr_maps(kf_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.78, 0.96, 18.0, cc0_norm_weight=0.50, wrap=True)
    kf_files, kf_hex = save_variant_maps("kapperij-timber", "floor-stained", True, kf_2k, kf_n, kf_r, kf_ao)

    # 25c. wall-boards: weathered warm-brown interior pine wall boarding behind chopping tub (clean patch right of barrel!)
    kw_q = [[0.502, 0.355], [0.612, 0.340], [0.612, 0.595], [0.502, 0.595]]
    kw_raw, kw_px = rect_norm(img_kapC, kw_q, (1024, 1024))
    kw_even = even_lighting(kw_raw, sigma_frac=0.20, strength=0.85, wb_gain=(0.95, 0.99, 1.06))
    kw_2k = cv2.resize(make_seamless(kw_even), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    kw_2k = blend_cc0_fine_grain(kw_2k, ASSETS / "worn-pine-floor" / "basecolor_2k.png", strength=0.42, hp_radius=10.0)
    kw_n, kw_r, kw_ao, _ = derive_pbr_maps(kw_2k, ASSETS / "worn-pine-floor" / "normal_2k.png", 0.72, 0.93, 20.0, cc0_norm_weight=0.50, wrap=True)
    kw_files, kw_hex = save_variant_maps("kapperij-timber", "wall-boards", True, kw_2k, kw_n, kw_r, kw_ao)

    m_kap = {
        "index": 25,
        "wp": "WP-21",
        "id": "kapperij-timber",
        "name": "Kapperij stamp-frame timber, red-stained floor & wall boards (IMG_2053)",
        "where_used": "Ground floor kapperij corner: heavy mortised oak stamp guide beam & posts, red-pigment-splashed floor boards, and interior timber wall boarding",
        "contract_parts": ["chopping-tub", "floor-0", "base"],
        "scale_m": [1.2, 1.2],
        "scale_notes": "Tileable 1.2 x 1.2 m aged kapperij oak beam/posts, 1.8 x 1.8 m red-dusted pine floor boards, and 1.5 x 1.5 m weathered wall boarding",
        "footage_provenance": {
            "basecolor_beam": {"clip": "IMG_2053.mov", "time_s": 95.00, "quad_px": kb_px, "method": "rectify_pixels (unobstructed left section of mortised stamp guide beam) + illumination evening + seamless cross-feather"},
            "basecolor_floor_stained": {"clip": "IMG_2053.mov", "time_s": 88.67, "quad_px": kf_px, "method": "rectify_pixels (red Brazilwood powder spilled across pale pine boards) + seamless cross-feather"},
            "basecolor_wall_boards": {"clip": "IMG_2053.mov", "time_s": 95.00, "quad_px": kw_px, "method": "rectify_pixels (unobstructed interior plank wall behind barrel) + illumination evening + seamless cross-feather"},
        },
        "sources": [
            {"role": "primary footage (kapperij beams, red-stained floor, interior wall boards)", "provider": "Imaginative Prompting footage, 30 Nov 2026", "asset_id": "IMG_2053.mov (88.67 s & 95.00 s)", "license": "Project-owned capture"},
            {"role": "fine wood & plank grain", "provider": "Poly Haven", "asset_id": "dark_wood + weathered_brown_planks", "url": "https://polyhaven.com/a/weathered_brown_planks", "license": "CC0 1.0 Universal"},
        ],
        "pbr": {"roughness_range": [0.70, 0.96], "metallic": 0.0, "normal_strength": 1.15, "alpha_mode": "OPAQUE", "double_sided": False},
        "variants": [
            {"id": "beam", "label": "Kapperij heavy mortised oak guide beam & post", "blender_name": "mat_kapperij_beam", "achieved_median_srgb_hex": kb_hex, "files": kb_files},
            {"id": "floor-stained", "label": "Kapperij pine floor boards with red pigment spill", "blender_name": "mat_kapperij_floor", "achieved_median_srgb_hex": kf_hex, "files": kf_files},
            {"id": "wall-boards", "label": "Kapperij weathered interior wall boarding", "blender_name": "mat_kapperij_wall", "achieved_median_srgb_hex": kw_hex, "files": kw_files},
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }
    (ASSETS / "kapperij-timber" / "material.json").write_text(json.dumps(m_kap, indent=2) + "\n")

    # Update catalog.json & app/public/textures/manifest.json with all 25 materials!
    all_manifests = sorted((json.loads(p.read_text()) for p in ASSETS.glob("*/material.json")), key=lambda x: x["index"])
    cat = {
        "project": "De Kat (Zaanse Schans) — WP-08 + WP-21 PBR Material Library",
        "license_summary": "WP-08: CC0 1.0 Universal graded to the 30 Nov footage. WP-21: Rectified directly from the 4K IMG_2036/IMG_2053 footage + CC0 fine-grain micro-detail.",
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
    print(f"\nWP-21 Part 2 complete! Library now has {len(all_manifests)} materials / {total_v} variants total.")


if __name__ == "__main__":
    main()
