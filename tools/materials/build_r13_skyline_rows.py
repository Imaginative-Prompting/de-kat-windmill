#!/usr/bin/env python3
"""Release 13: the skyline card (`env-skyline-backdrop`) re-laid in five rows, so the far shore stops smearing.

Release 7's panorama spread 2048 px over the whole 360 deg (5.7 px a degree across) but 1925 px over its 14.7 deg of
height (131 px a degree up): stretched 23x sideways on the card, the far shore and its mills read as a smear in every
4K frame of the film (7 Dec, hook-v2 and the explode sheets); and each crop had been spread over its bearings' arc, 2.5x to
10x wider than its lens saw. The same crops of the frames are laid here at their true angular size, the treeline filling the
rest of the circle, in five rows of the one 2048 x 2048 texture:

  row r (0..4) holds azimuth r*72 - 1 .. r*72 + 73 deg (1 deg of overlap each side, so filtering never wraps a row's
  end onto its own start), x = (az - r*72 + 1) / 74 of the width: 27.7 px a degree;
  rows are 409 px apart: 14 px of clear gutter, 391 px of band (z 0..50 m on the 228 m card: 31.6 px a degree),
  4 px of gutter under it.

The card's own UVs stay as they are (u = azimuth / 360 from north, clockwise; v = 0.02..0.96 over z = water..60 m);
library-shader.ts (LIB_SKYLINE) maps them onto the rows with the same constants (SKY_ROWS there). Above 50 m the card
reads the clear gutter.

  python3 tools/materials/build_r13_skyline_rows.py [--src <the checkout with data/>]
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "tools/materials"))
from build_r7_skyline_360 import extract_horizon_rgba  # noqa: E402
from build_wp21d_surroundings_pbr import save_variant_maps  # noqa: E402

TEX = 2048
ROWS, ROW_DEG, ROW_MARGIN = 5, 72.0, 1.0
PITCH, GUTTER_TOP, BAND, GUTTER_BOT = 409, 14, 391, 4
BAND_TOP_M = 50.0
PANO_W = int(round(TEX * 360.0 / (ROW_DEG + 2 * ROW_MARGIN)))  # px across the full circle
PX_PER_DEG = PANO_W / 360.0
assert GUTTER_TOP + BAND + GUTTER_BOT == PITCH and ROWS * PITCH <= TEX


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT), help="the folder holding data/ and local/ (the frames; never in git)")
    ap.add_argument("--preview", help="also write the unpacked panorama here (a check picture)")
    a = ap.parse_args()
    src = Path(a.src)
    im65 = np.asarray(Image.open(src / "data/capture-2026-11-30/IMG_2065.jpeg").convert("RGB"))
    im58 = np.asarray(Image.open(src / "data/capture-2026-11-30/IMG_2058.jpeg").convert("RGB"))
    im51 = np.asarray(Image.open(src / "local/material-refs/r7_skyline_2051_village_4k.png").convert("RGB"))
    im42 = np.asarray(Image.open(src / "local/projection/exterior/frames/i2042_w2_f0093.png").convert("RGB"))
    h65, w65 = im65.shape[:2]
    h58, w58 = im58.shape[:2]
    h51, w51 = im51.shape[:2]
    h42, w42 = im42.shape[:2]
    sky_ref = np.median(im65[int(0.55 * h65):int(0.68 * h65), int(0.75 * w65):int(0.96 * w65)].reshape(-1, 3), axis=0) / 255.0

    # The same crops as release 7 (build_r7_skyline_360.py), the same bearings and heights.
    c_2051 = im51[int(0.22 * h51):int(0.492 * h51), int(0.415 * w51):int(0.955 * w51)].astype(np.float32) / 255.0
    ch, cw = c_2051.shape[:2]
    meadow = np.median(c_2051[int(0.84 * ch):int(0.94 * ch), int(0.14 * cw):int(0.26 * cw)].reshape(-1, 3), axis=0)
    for ry in range(int(0.80 * ch), ch):
        fy = (ry - 0.80 * ch) / max(0.20 * ch, 1.0)
        c_2051[ry, :int((0.02 + 0.09 * fy) * cw)] = meadow * (0.95 + 0.05 * np.sin(ry * 0.15))
    c_2065_l = im65[int(0.58 * h65):int(0.755 * h65), int(0.06 * w65):int(0.168 * w65)].astype(np.float32) / 255.0
    c_2065_r = im65[int(0.57 * h65):int(0.735 * h65), int(0.80 * w65):int(0.945 * w65)].astype(np.float32) / 255.0
    c_2058 = im58[int(0.64 * h58):int(0.865 * h58), int(0.775 * w58):int(0.992 * w58)].astype(np.float32) / 255.0
    c_2042 = im42[int(0.21 * h42):int(0.345 * h42), int(0.72 * w42):int(0.992 * w42)].astype(np.float32) / 255.0

    # True angular sizes (7 Dec): release 7 spread each crop over its bearings' arc whatever the lens saw, 2.5x (the 4K
    # video frames) to 10x (the 48 mm photos) too wide. Each crop is laid here at the size its lens saw: the photos are
    # 48 mm equivalent (EXIF; 39.6 x 30.4 deg across 4:3), the video frames the 1x camera (71.9 x 44.4 deg across 16:9).
    # The village, the bridge and the far bank go once each at their bearings' centres; the treeline (2065, right)
    # fills the rest of the circle, alternately mirrored, underneath them.
    PH_W, PH_H, VID_W, VID_H = 39.6, 30.4, 71.9, 44.4
    m_per_deg = 228.0 * math.tan(math.radians(1.0))
    px_per_m = BAND / BAND_TOP_M
    pano = np.zeros((BAND, PANO_W, 4), np.float32)
    acc = np.zeros((BAND, PANO_W, 1), np.float32)
    acc_fg = np.zeros((BAND, PANO_W, 1), np.float32)
    pano_fg = np.zeros_like(pano)

    def strip(crop, w_deg, h_deg, solid_from=0.75, boost=1.0, clear_corner=0.0, **kw):
        out_w = max(16, int(round(w_deg * PX_PER_DEG)))
        out_h = max(8, int(round(h_deg * m_per_deg * px_per_m)))
        st = extract_horizon_rgba(crop, out_w, out_h, sky_ref, **kw)
        # The land at a strip's foot is land, never half see-through (the village's meadow, the bridge's deck).
        ys = np.linspace(0.0, 1.0, out_h, dtype=np.float32)[:, None]
        foot = np.clip((ys - solid_from) / 0.12, 0.0, 1.0)
        st[..., 3] = np.clip(np.maximum(st[..., 3] * boost, foot), 0.0, 1.0)
        if clear_corner > 0:  # the village's left sliver: De Kat's own shed ridge (release 7 painted it meadow); clear it
            xs = np.linspace(0.0, 1.0, out_w, dtype=np.float32)[None, :]
            st[..., 3] *= np.clip((xs - clear_corner) / 0.04, 0.0, 1.0)  # the turbine above it went too: it floated without its foot
        return st

    def place(st, az_c, fg, fade_deg=0.9, fade_left=None):
        sh, sw = st.shape[:2]
        wx = np.ones(sw, np.float32)
        for side, deg in (("l", fade_deg if fade_left is None else fade_left), ("r", fade_deg)):
            fp = min(int(deg * PX_PER_DEG), sw // 3)
            if fp > 1:
                ramp = 0.5 - 0.5 * np.cos(np.linspace(0, math.pi, fp, dtype=np.float32))
                if side == "l":
                    wx[:fp] = np.minimum(wx[:fp], ramp)
                else:
                    wx[-fp:] = np.minimum(wx[-fp:], ramp[::-1])
        x0 = int(round(((az_c % 360.0) * PX_PER_DEG) - sw / 2))
        cols = (x0 + np.arange(sw)) % PANO_W
        hh = min(sh, BAND)
        tgt, a = (pano_fg, acc_fg) if fg else (pano, acc)
        tgt[BAND - hh:, cols, :] += np.transpose(st[sh - hh:, :, :], (0, 1, 2)) * wx[None, :, None]
        a[BAND - hh:, cols, 0] += wx[None, :]

    # The far bank across the Zaan: the right end of the crop held De Kat's own sail tip (red, floating): cut at 0.955.
    c_2042 = im42[int(0.21 * h42):int(0.345 * h42), int(0.72 * w42):int(0.955 * w42)].astype(np.float32) / 255.0
    tree = strip(c_2065_r, 0.145 * PH_W, 0.165 * PH_H, solid_from=0.93, sky_thresh=0.044, shore_y=0.99)
    az = 0.0
    k_t = 0
    tw = tree.shape[1] / PX_PER_DEG
    while az < 360.0:
        place(tree if k_t % 2 == 0 else tree[:, ::-1].copy(), az + tw / 2, fg=False)
        az += tw - 0.9
        k_t += 1
    place(strip(c_2065_l, 0.108 * PH_W, 0.175 * PH_H, sky_thresh=0.046, shore_y=0.99), 343.5, fg=True)
    place(strip(c_2051, 0.54 * VID_W, 0.272 * VID_H, solid_from=0.80, clear_corner=0.12, sky_thresh=0.058, shore_y=0.99, keep_min_area=35, keep_thin_masts=True), 140.0, fg=True, fade_deg=1.8, fade_left=0.3)
    place(strip(c_2058, 0.217 * PH_W, 0.225 * PH_H, solid_from=0.86, boost=2.2, sky_thresh=0.048, shore_y=0.99), 212.0, fg=True)
    place(strip(c_2042, 0.235 * VID_W, 0.135 * VID_H, solid_from=0.80, boost=2.2, sky_thresh=0.056, shore_y=0.995, keep_min_area=50, keep_thin_masts=True), 258.0, fg=True)
    nzf = acc_fg[..., 0] > 1e-4
    pano_fg[nzf] /= acc_fg[nzf]
    nz = acc[..., 0] > 1e-4
    pano[nz] /= acc[nz]
    # The landmarks over the treeline by their own alpha (where a landmark is clear, the treeline shows through).
    af = pano_fg[..., 3:] * np.clip(acc_fg, 0.0, 1.0)
    ab = pano[..., 3:]
    oa = af + ab * (1.0 - af)
    rgb = (pano_fg[..., :3] * af + pano[..., :3] * ab * (1.0 - af)) / np.maximum(oa, 1e-4)
    pano = np.concatenate([rgb, oa], -1)
    if a.preview:
        bg = np.concatenate([np.full_like(pano[..., :3], [1.0, 0.0, 1.0]) * (1 - pano[..., 3:]) + pano[..., :3] * pano[..., 3:]], -1)
        Image.fromarray((np.clip(bg, 0, 1) * 255).astype(np.uint8)).save(a.preview)

    # Pack: each row samples the panorama at its own azimuths (linear across, the band row for row).
    tex = np.zeros((TEX, TEX, 4), np.float32)
    xs = np.arange(TEX, dtype=np.float32)
    for r in range(ROWS):
        az = r * ROW_DEG - ROW_MARGIN + (xs + 0.5) * ((ROW_DEG + 2 * ROW_MARGIN) / TEX)
        px = (az % 360.0) * PX_PER_DEG - 0.5
        map_x = np.tile(px[None, :], (BAND, 1)).astype(np.float32)
        map_y = np.tile(np.arange(BAND, dtype=np.float32)[:, None], (1, TEX))
        wrapped = np.concatenate([pano, pano[:, :2]], axis=1)  # the seam at north
        map_x = np.where(map_x < 0, map_x + PANO_W, map_x).astype(np.float32)
        row = cv2.remap(wrapped, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        y0 = r * PITCH + GUTTER_TOP
        tex[y0:y0 + BAND] = row
    tex[..., 3] = np.clip(tex[..., 3], 0.0, 1.0)

    # Edge-bleed colour into the clear texels so filtering never haloes white (release 7's way).
    valid = tex[..., 3] > 0.14
    rgb = tex[..., :3].copy()
    m = valid.copy()
    rgb[~m] = np.median(rgb[valid], axis=0)
    for _ in range(28):
        m8 = m.astype(np.uint8)
        dil = cv2.dilate(m8, np.ones((3, 3), np.uint8)) > 0
        grow = dil & ~m
        if not grow.any():
            break
        num = cv2.boxFilter(rgb * m8[..., None], -1, (3, 3), normalize=False)
        den = cv2.boxFilter(m8.astype(np.float32), -1, (3, 3), normalize=False)
        rgb[grow] = num[grow] / np.maximum(den[grow, None], 1e-4)
        m = dil
    tex[..., :3] = rgb

    flat_n = np.full((TEX, TEX, 3), [0.5, 0.5, 1.0], np.float32)
    save_variant_maps("env-skyline-backdrop", "default", False, tex, flat_n, np.full((TEX, TEX), 0.96, np.float32), np.ones((TEX, TEX), np.float32))

    # Phone (1024) and preview (128) tiers, as release 7 encoded them.
    phone = ROOT / "app/public/textures-phone/env-skyline-backdrop"
    prev = ROOT / "app/public/textures-preview/env-skyline-backdrop"
    phone.mkdir(parents=True, exist_ok=True)
    prev.mkdir(parents=True, exist_ok=True)
    p1k = ASSETS / "env-skyline-backdrop/basecolor_1k.png"
    subprocess.run(["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.2", "-ktx2_zstandard_level", "18",
                    "-mipmap", "-mip_clamp", "-file", str(p1k), "-output_file", str(phone / "basecolor.ktx2")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    tmp = prev / "_tmp_bc.png"
    Image.open(p1k).resize((128, 128), Image.Resampling.LANCZOS).save(tmp)
    subprocess.run(["basisu", "-ktx2", "-uastc", "-uastc_level", "2", "-ktx2_zstandard_level", "18",
                    "-file", str(tmp), "-output_file", str(prev / "basecolor.ktx2")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    tmp.unlink(missing_ok=True)

    mp = ASSETS / "env-skyline-backdrop/material.json"
    mat = json.loads(mp.read_text())
    mat.setdefault("footage_provenance", {})["release13_rows"] = {
        "method": (f"Release 7's crops at the size their lens saw (48 mm photos, 1x video; EXIF), the 2065 treeline filling the rest of the circle: {ROWS} rows of {ROW_DEG:g} deg (+{ROW_MARGIN:g} deg each side) "
                   f"in the {TEX} px texture, {PX_PER_DEG:.1f} px/deg across, {BAND / math.degrees(math.atan(BAND_TOP_M / 228.0)):.1f} "
                   f"px/deg up; rows {PITCH} px apart (gutter {GUTTER_TOP}, band {BAND} = z 0..{BAND_TOP_M:g} m, gutter {GUTTER_BOT}). "
                   "library-shader.ts LIB_SKYLINE maps the card's UVs onto the rows."),
        "script": "tools/materials/build_r13_skyline_rows.py",
    }
    mp.write_text(json.dumps(mat, indent=2) + "\n")
    cp = ASSETS / "catalog.json"
    cat = json.loads(cp.read_text())
    for i, cm in enumerate(cat["materials"]):
        if cm["id"] == "env-skyline-backdrop":
            cat["materials"][i] = mat
    cp.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"skyline rows: pano {PANO_W}x{BAND}, {PX_PER_DEG:.1f} px/deg; texture {TEX}x{TEX}, {ROWS} rows")


if __name__ == "__main__":
    main()
