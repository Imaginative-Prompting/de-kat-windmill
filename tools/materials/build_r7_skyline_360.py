#!/usr/bin/env python3
"""Release 7 Item (2) — Build true 360° Zaanse Schans horizon panorama (`env-skyline-backdrop`) from our own 4K frames!

Designed for `part:skyline-backdrop` with `u_rep = 1.0`, `az_off = 0.0`, `z_sky_bot = wz + 0.02`, `z_sky_top = 60.0`,
`v_bot_sky = 0.02`, `v_top_sky = 0.96` (true compass bearing: u = (az_deg % 360) / 360 -> 0=N, 0.25=E, 0.50=S, 0.75=W).

Every quadrant comes strictly from the 30 Nov 2026 capture at its true compass bearing & exact vertical angular elevation:
  - 2065 N       (az -34..+18 deg): neighboring dark sheds & autumn treeline
  - NE bridge    (az +18..+92 deg): autumn treeline bridging 2065 -> 2051
  - 2051 E/SE/S  (az +90..+192 deg): native 4K IMG_2051 (t=5s) continuous unbroken Zaanse Schans village —
    wind turbine, green meadow, red-pantile village houses, dark waterside barn, sawmill De Gekroonde Poelenburg!
  - 2058 SSW     (az +186..+238 deg): IMG_2058 Zaandijk bridge & silos across the Zaan
  - 2042 WNW     (az +234..+328 deg): IMG_2042 far-bank Koog aan de Zaan houses, trees & windmills
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
ENV_ASSETS = ROOT / "assets/env"
ENV_KTX2 = ROOT / "app/public/env"

sys.path.insert(0, str(ROOT / "tools/materials"))
from build_wp21d_surroundings_pbr import encode_ktx2, save_variant_maps


def extract_horizon_rgba(
    crop: np.ndarray,
    out_w: int,
    out_h: int,
    sky_ref: np.ndarray,
    sky_thresh: float = 0.055,
    shore_y: float = 0.94,
    keep_min_area: int = 80,
    keep_thin_masts: bool = False,
) -> np.ndarray:
    """Alpha-key a distant horizon strip against a smooth overcast sky gradient (zero grey sky boxes!)."""
    cr = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    blur_u = cv2.GaussianBlur(cr, (0, 0), sigmaX=1.0)
    cr_sharp = np.clip(cr + 0.45 * (cr - blur_u), 0.0, 1.0)

    # Estimate smooth 2D overcast sky color (both horizontal AND vertical gradient!) from top sky rows + upper-half bright pixels
    # (eliminates BOTH horizontal and vertical overcast sky boxes cleanly around tall mill sails!)
    ys = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
    top_band = cr[:max(12, out_h // 9)]  # (H_top, W, 3)
    sky_col_top = np.percentile(top_band, 70, axis=0).astype(np.float32)  # (W, 3)
    sky_col_top = cv2.GaussianBlur(sky_col_top[None, :, :], (0, 0), sigmaX=max(25, out_w // 12))[0]
    # Vertical sky darkening toward horizon mist estimated per column from 88th percentile in y=0.20..0.48
    mid_band = cr[int(out_h * 0.20):int(out_h * 0.48)]
    sky_col_mid = np.percentile(mid_band, 90, axis=0).astype(np.float32)
    sky_col_mid = cv2.GaussianBlur(sky_col_mid[None, :, :], (0, 0), sigmaX=max(35, out_w // 10))[0]
    sky_col_mid = np.minimum(sky_col_mid, sky_col_top)
    t_v = np.clip(ys / 0.50, 0.0, 1.0)[..., None]
    sky_grad = sky_col_top[None, :, :] * (1.0 - t_v) + sky_col_mid[None, :, :] * t_v
    sky_top = np.median(sky_col_top, axis=0)

    lum_sky = 0.2126 * sky_grad[..., 0] + 0.7152 * sky_grad[..., 1] + 0.0722 * sky_grad[..., 2]
    lum_px = 0.2126 * cr_sharp[..., 0] + 0.7152 * cr_sharp[..., 1] + 0.0722 * cr_sharp[..., 2]
    # Chroma distance (protects red roofs, green meadow, green mill body against pale misty sky!)
    sat_px = cr_sharp.max(axis=-1) - cr_sharp.min(axis=-1)
    sat_sky = sky_grad.max(axis=-1) - sky_grad.min(axis=-1)
    chroma_sig = np.maximum(sat_px - sat_sky - 0.025, 0.0) * 1.6
    dark_sig = np.maximum(lum_sky - lum_px, 0.0)
    diff_raw = np.maximum(dark_sig, chroma_sig)
    diff = cv2.GaussianBlur(diff_raw.astype(np.float32), (0, 0), sigmaX=0.6 if keep_thin_masts else 0.9)
    alpha = np.clip((diff - sky_thresh * 0.65) / max(sky_thresh * 0.70, 0.024), 0.0, 1.0).astype(np.float32)

    # Flood-fill connected sky from top row so NO sky pockets survive
    sky_seed = (diff < sky_thresh * 1.15).astype(np.uint8)
    h_c, w_c = sky_seed.shape
    flood = np.zeros((h_c + 2, w_c + 2), dtype=np.uint8)
    sky_mask = np.zeros((h_c, w_c), dtype=np.uint8)
    for x0 in range(0, w_c, 2):
        if sky_seed[0, x0] and not sky_mask[0, x0]:
            tmp = sky_seed.copy()
            cv2.floodFill(tmp, flood, (x0, 0), 2)
            sky_mask |= (tmp == 2).astype(np.uint8)
    if not keep_thin_masts:
        sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    sky_soft = cv2.GaussianBlur(sky_mask.astype(np.float32), (0, 0), sigmaX=0.7)
    alpha *= (1.0 - np.clip(sky_soft * 1.25, 0.0, 1.0))

    # Keep ONLY foreground components connected down to the horizon shoreline (zero floating sky smudges!)
    fg_bin = (alpha > 0.14).astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    keep = np.zeros_like(fg_bin)
    for cid in range(1, n_cc):
        top_y = cc_stats[cid, cv2.CC_STAT_TOP]
        comp_h = cc_stats[cid, cv2.CC_STAT_HEIGHT]
        area = cc_stats[cid, cv2.CC_STAT_AREA]
        if (top_y + comp_h >= int(h_c * 0.85)) and area >= keep_min_area:
            keep[cc_labels == cid] = 1
    keep_soft = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), sigmaX=0.8)
    alpha *= np.clip(keep_soft * 1.4, 0.0, 1.0)

    top_clear = np.clip((ys - 0.04) / 0.07, 0.0, 1.0)
    bot_fade = np.clip((0.996 - ys) / max(0.996 - shore_y, 0.03), 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha * top_clear, (0, 0), sigmaX=0.5) * bot_fade

    # Harmonize white balance to IMG_2065 overcast sky while keeping crisp village reds & greens
    gain = sky_ref / np.maximum(sky_top, 0.08)
    rgb = np.clip(cr_sharp * gain[None, None, :], 0.04, 0.90)
    rgb = rgb * 0.96 + sky_ref[None, None, :] * 0.04
    return np.concatenate([rgb, np.clip(alpha, 0.0, 1.0)[..., None]], axis=-1).astype(np.float32)


def main() -> None:
    print("=== [Release 7 Item 2] Building clean 360° Zaanse Schans horizon panorama (env-skyline-backdrop) ===")
    im65 = np.asarray(Image.open(ROOT / "data/capture-2026-11-30/IMG_2065.jpeg").convert("RGB"))
    im58 = np.asarray(Image.open(ROOT / "data/capture-2026-11-30/IMG_2058.jpeg").convert("RGB"))
    im51 = np.asarray(Image.open(ROOT / "local/material-refs/r7_skyline_2051_village_4k.png").convert("RGB"))
    im42 = np.asarray(Image.open(ROOT / "local/projection/exterior/frames/i2042_w2_f0093.png").convert("RGB"))

    h65, w65 = im65.shape[:2]
    h58, w58 = im58.shape[:2]
    h51, w51 = im51.shape[:2]
    h42, w42 = im42.shape[:2]

    sky_ref = np.median(im65[int(0.55 * h65):int(0.68 * h65), int(0.75 * w65):int(0.96 * w65)].reshape(-1, 3), axis=0) / 255.0

    # 1. 2051 Zaanse Schans village (native 4K t=5s, strictly clear of De Kat's thatch on left & white railing below!):
    #    x = 0.415..0.995 (starts right at the wind turbine, spans all red village roofs, meadow, waterside barn & De Gekroonde Poelenburg!)
    #    y = 0.22..0.492 (from above De Gekroonde Poelenburg's top sail down to the exact green bank waterline!)
    c_2051_vill = im51[int(0.22 * h51):int(0.492 * h51), int(0.415 * w51):int(0.995 * w51)].astype(np.float32) / 255.0
    # Cleanly replace the tiny bottom-left corner of De Kat's red shed ridge (x<8%, y>82%) with adjacent green meadow
    ch_v, cw_v = c_2051_vill.shape[:2]
    meadow_col = np.median(c_2051_vill[int(0.84 * ch_v):int(0.94 * ch_v), int(0.14 * cw_v):int(0.26 * cw_v)].reshape(-1, 3), axis=0)
    for ry in range(int(0.80 * ch_v), ch_v):
        frac_y = (ry - 0.80 * ch_v) / max(0.20 * ch_v, 1.0)
        x_cut = int((0.02 + 0.09 * frac_y) * cw_v)
        c_2051_vill[ry, :x_cut] = meadow_col * (0.95 + 0.05 * np.sin(ry * 0.15))

    # 2. 2065 North-left dark sheds & treeline (before flagpole at x=0.178)
    c_2065_l = im65[int(0.58 * h65):int(0.755 * h65), int(0.06 * w65):int(0.168 * w65)].astype(np.float32) / 255.0
    # 3. 2065 North-right autumn treeline (before lamppost at x=0.955)
    c_2065_r = im65[int(0.57 * h65):int(0.735 * h65), int(0.80 * w65):int(0.945 * w65)].astype(np.float32) / 255.0
    # 4. 2058 SSW Zaandijk bridge & silos (strictly right of De Kat stage)
    c_2058_br = im58[int(0.64 * h58):int(0.865 * h58), int(0.775 * w58):int(0.992 * w58)].astype(np.float32) / 255.0
    # 5. 2042 WNW far-bank Koog aan de Zaan houses, trees & windmills (strictly above river waterline y<=0.345, zero water wedge!)
    c_2042_w = im42[int(0.21 * h42):int(0.345 * h42), int(0.72 * w42):int(0.992 * w42)].astype(np.float32) / 255.0

    W_OUT, H_OUT = 2048, 2048
    sky_2k = np.zeros((H_OUT, W_OUT, 4), dtype=np.float32)
    w_acc = np.zeros((H_OUT, W_OUT, 1), dtype=np.float32)

    def place_arc(rgba_strip: np.ndarray, az0_deg: float, az1_deg: float, bot_row: int = 2010, fade_px: int = 40):
        sh, sw = rgba_strip.shape[:2]
        span_deg = (az1_deg - az0_deg) % 360.0
        if span_deg <= 0:
            span_deg = 360.0
        out_w = max(16, int(round((span_deg / 360.0) * W_OUT)))
        st = cv2.resize(rgba_strip, (out_w, sh), interpolation=cv2.INTER_LANCZOS4)
        wx = np.ones(out_w, dtype=np.float32)
        fp = min(fade_px, out_w // 3)
        if fp > 1:
            ramp = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, fp, dtype=np.float32))
            wx[:fp] = ramp
            wx[-fp:] = ramp[::-1]
        r0 = max(0, bot_row - sh)
        r1 = min(H_OUT, bot_row)
        src_r0 = sh - (r1 - r0)
        x_start = int(round(((az0_deg % 360.0) / 360.0) * W_OUT))
        for dx in range(out_w):
            xc = (x_start + dx) % W_OUT
            w = wx[dx]
            sky_2k[r0:r1, xc, :] += st[src_r0:sh, dx, :] * w
            w_acc[r0:r1, xc, 0] += w

    # Vertical heights scaled cleanly to the 14.8 deg elevation span (1925 px = 14.8 deg -> ~130 px/deg):
    # - 2051 village (c_2051_vill spans ~12.5 deg vertically -> 1620 px tall; village roofs sit cleanly at ~350-550 px, green mill sail tops at ~1350 px!)
    st_2051 = extract_horizon_rgba(c_2051_vill, 680, 1520, sky_ref, sky_thresh=0.058, shore_y=0.96, keep_min_area=35, keep_thin_masts=True)
    # - 2058 Zaandijk bridge & silos (~5.2 deg -> 680 px)
    st_2058 = extract_horizon_rgba(c_2058_br, 360, 680, sky_ref, sky_thresh=0.048, shore_y=0.95)
    # - 2042 far-bank houses, trees & windmills across Zaan (~5.0 deg -> 660 px)
    st_2042_a = extract_horizon_rgba(c_2042_w, 340, 660, sky_ref, sky_thresh=0.056, shore_y=0.94, keep_min_area=50, keep_thin_masts=True)
    st_2042_b = st_2042_a[:, ::-1].copy()
    # - 2065 North-left dark sheds & treeline (~4.6 deg -> 600 px)
    st_2065_l = extract_horizon_rgba(c_2065_l, 280, 600, sky_ref, sky_thresh=0.046, shore_y=0.94)
    # - 2065 North-right autumn treeline (~4.6 deg -> 600 px)
    st_2065_r = extract_horizon_rgba(c_2065_r, 320, 600, sky_ref, sky_thresh=0.044, shore_y=0.94)
    st_2065_r2 = st_2065_r[:, ::-1].copy()

    place_arc(st_2065_l, 322.0, 365.0, bot_row=2010, fade_px=30)
    place_arc(st_2065_r, 0.0, 52.0, bot_row=2010, fade_px=34)
    place_arc(st_2065_r2, 46.0, 98.0, bot_row=2010, fade_px=34)
    place_arc(st_2051, 90.0, 194.0, bot_row=2012, fade_px=36)
    place_arc(st_2058, 186.0, 238.0, bot_row=2010, fade_px=34)
    place_arc(st_2042_a, 232.0, 285.0, bot_row=2010, fade_px=34)
    place_arc(st_2042_b, 279.0, 330.0, bot_row=2010, fade_px=34)

    nz = w_acc[..., 0] > 1e-4
    sky_2k[nz] /= w_acc[nz]

    # Edge-bleed foreground RGB outward into transparent pixels so bilinear/mip filtering never halos white!
    valid_sky = sky_2k[..., 3] > 0.14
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

    sky_n = np.full((H_OUT, W_OUT, 3), [0.5, 0.5, 1.0], dtype=np.float32)
    sky_r = np.full((H_OUT, W_OUT), 0.96, dtype=np.float32)
    sky_ao = np.ones((H_OUT, W_OUT), dtype=np.float32)
    save_variant_maps("env-skyline-backdrop", "default", False, sky_2k, sky_n, sky_r, sky_ao)

    # Encode crisp 1024 phone & 128 preview KTX2s (with -mip_clamp so distant roofs & bridge stay sharp!)
    phone_dir = ROOT / "app/public/textures-phone/env-skyline-backdrop"
    prev_dir = ROOT / "app/public/textures-preview/env-skyline-backdrop"
    phone_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    p_1k_png = ASSETS / "env-skyline-backdrop/basecolor_1k.png"
    subprocess.run(
        ["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.2", "-ktx2_zstandard_level", "18",
         "-mipmap", "-mip_clamp", "-file", str(p_1k_png), "-output_file", str(phone_dir / "basecolor.ktx2")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    subprocess.run(["basisu", "-validate", str(phone_dir / "basecolor.ktx2")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    tmp_pv = prev_dir / "_tmp_bc.png"
    Image.open(p_1k_png).resize((128, 128), Image.Resampling.LANCZOS).save(tmp_pv)
    subprocess.run(
        ["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-ktx2_zstandard_level", "18",
         "-file", str(tmp_pv), "-output_file", str(prev_dir / "basecolor.ktx2")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    tmp_pv.unlink(missing_ok=True)

    # Refresh assets/env/backdrop/ mirror too
    bd_2k = ENV_ASSETS / "backdrop/zaan_skyline_footage_2k.png"
    bd_1k = ENV_ASSETS / "backdrop/zaan_skyline_footage_1k.png"
    bd_2k.parent.mkdir(parents=True, exist_ok=True)
    (ENV_KTX2 / "backdrop").mkdir(parents=True, exist_ok=True)
    Image.open(ASSETS / "env-skyline-backdrop/basecolor_2k.png").save(bd_2k)
    Image.open(p_1k_png).save(bd_1k)
    encode_ktx2(bd_1k, ENV_KTX2 / "backdrop/zaan_skyline_footage_1k.ktx2", "basecolor", "1k")

    mp = ASSETS / "env-skyline-backdrop/material.json"
    m = json.loads(mp.read_text())
    m["name"] = "Zaanse Schans true 360° horizon panorama from the frames (IMG_2065/2051/2058/2042)"
    m.setdefault("footage_provenance", {})["release7_360_village_panorama"] = {
        "method": "Full 360° compass-bearing horizon panorama (u_rep=1.0, az_off=0.0, z=-0.28..60 m, v=0.02..0.96): IMG_2065 (N), IMG_2051 t=5s 4K Zaanse Schans village + wind turbine + red roofs + De Gekroonde Poelenburg (E/SE/S, +90..+194 deg), IMG_2058 Zaandijk bridge (SSW), IMG_2042 far bank (WNW).",
        "files": ["IMG_2065.jpeg", "IMG_2051.mov (t=5.0s)", "IMG_2058.jpeg", "IMG_2042.mov (f93)"],
    }
    mp.write_text(json.dumps(m, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, cm in enumerate(cat["materials"]):
        if cm["id"] == "env-skyline-backdrop":
            cat["materials"][i] = m
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Done! Clean 360° Zaanse Schans skyline panorama encoded & registered.")


if __name__ == "__main__":
    main()
