#!/usr/bin/env python3
"""The drive floor's board seams as filmed, in drive-floor-boards (the floor-1 tile).

WP-21c drew each seam 9-12 mm wide with the colour at 0.28 of the board (linear) and the occlusion cut again, so on
screen they read as black slots. The real seams are thin and faint. Across seven seams of IMG_2052 (frame 1972, mm per pixel from
the solved camera) and IMG_2037 (13.71 s and 16.41 s), the seam against the board beside it is 0.43-0.88 in linear
light, median 0.64, and holds 1.7-5.9 mm of black, median about 3.

This is WP-21c's own floor recipe, which gives its maps back bit for bit, with only the seam changed: narrower, its
colour and occlusion lighter, and the groove in the normals and roughness following the colour. The boards' grain, tone,
nails and grime are as they were. Every file keeps its name and size; material.json is not touched. It writes from the
recipe, never from its own output, so running it twice changes nothing. Run it BEFORE build_surface_relief.py, which
reads these normals.

  python3 tools/materials/build_r14_floor_seams.py        (needs basisu and the material library)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/materials"), str(ROOT / "tools/texture")]
import build_wp21c_drivefloor_pbr as wp21c  # noqa: E402
from build_phone_tier import encode_phone_ktx2  # noqa: E402
from build_preview_tier import encode_preview_128  # noqa: E402
from build_r10_atlases import guard_checkout  # noqa: E402

BOARD = (0.4558431804180145, 0.4356078803539276, 0.4056470990180969)  # sRGB, WP-21c's sample of IMG_2037 f492 and f411
# The seam, in texels of the 2K tile (about 1 mm): all of it within FULL of the boards' edge, gone at EDGE.
FULL, EDGE = 1.5, 3.5
# Set on screen, not on the tile: the surface relief shades the groove as well, and the screen's tone curve deepens it.
COLOUR = 0.26  # taken from the board's linear colour in the seam
OCCLUSION = 0.08  # and from its ambient occlusion
BOARDS = 9


def boards():
    """WP-21c's boards before their seams (linear), the nail heads, and each texel's distance to a board's edge."""
    pine = np.asarray(Image.open(wp21c.ASSETS / "worn-pine-floor/basecolor_2k.png").convert("RGB"), np.float32) / 255.0
    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float32)
    soft = wp21c.srgb_to_lin(wp21c.wrap_gaussian_blur(pine, 2.2))
    grain = 0.2126 * soft[..., 0] + 0.7152 * soft[..., 1] + 0.0722 * soft[..., 2]
    grain = np.clip((grain / np.maximum(wp21c.wrap_gaussian_blur(grain, 22.0), 0.02)) ** 0.34, 0.74, 1.24)

    high = 2048.0 / BOARDS
    rng = np.random.default_rng(360)
    along, across = rng.integers(0, 2048, size=BOARDS), rng.integers(0, 2048, size=BOARDS)
    tone = np.array([0.93, 1.04, 0.96, 1.06, 0.90, 1.02, 0.95, 1.05, 0.92], np.float32)
    board = wp21c.srgb_to_lin(np.array(BOARD, np.float32))
    lin = np.zeros((2048, 2048, 3), np.float32)
    for i in range(BOARDS):
        y0, y1 = int(round(i * high)), int(round((i + 1) * high))
        slab = np.roll(np.roll(grain, int(along[i]), axis=1), int(across[i]), axis=0)[y0:y1]
        lin[y0:y1] = (board * tone[i])[None, None] * slab[..., None]
    lin *= wp21c.seamless_grime(361, grid_lo=6, grid_hi=20, strength=0.22)[..., None]

    nail = np.zeros((2048, 2048), np.float32)
    for x in (280, 960, 1640):
        for i in range(BOARDS):
            for at in (0.20, 0.80):
                nail = np.maximum(nail, np.exp(-((xx - x) ** 2 + (yy - (i + at) * high) ** 2) / 9.0))
    part = (yy % high) / high
    return lin, nail, np.minimum(part, 1.0 - part) * high


def colour(lin, nail, seam, depth):
    out = lin * (1.0 - depth * seam)[..., None] * (1.0 - 0.44 * nail)[..., None]
    return wp21c.lin_to_srgb(np.clip(out, 0.006, 0.78)).astype(np.float32)


def pbr(albedo, like):
    """WP-21c's derive_pbr for this tile, with the height range and the normals' strength taken from `like` (the maps as
    WP-21c drew them), so that lighter seams leave the boards' own bumps and roughness as they were."""
    lum = lambda c: (0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]).astype(np.float32)
    p2, p98 = np.percentile(lum(like), [2, 98])
    height = lambda c: np.clip((lum(c) - p2) / max(p98 - p2, 1e-3), 0.0, 1.0).astype(np.float32)

    def slopes(h):
        broad = wp21c.wrap_gaussian_blur(h, 8.0)
        (ax, ay), (bx, by), (cx, cy) = (wp21c.scharr_xy(v) for v in (h, wp21c.wrap_gaussian_blur(h, 2.4), broad))
        return -(0.45 * ax + 1.15 * bx + 1.55 * cx), +(0.45 * ay + 1.15 * by + 1.55 * cy), broad

    lx, ly, _ = slopes(height(like))
    strength = max(float(np.sqrt(np.mean(lx * lx + ly * ly) * 0.5)), 1e-5)
    h = height(albedo)
    nx, ny, broad = slopes(h)
    nx, ny = nx / strength * (13.5 / 127.5), ny / strength * (13.5 / 127.5)
    pine = Image.open(wp21c.ASSETS / "worn-pine-floor/normal_2k.png").convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    pine = np.asarray(pine, np.float32) / 255.0 * 2.0 - 1.0
    normal = wp21c.normalize_n(0.78 * nx + 0.22 * pine[..., 0], 0.78 * ny + 0.22 * pine[..., 1])
    worn = np.clip(0.55 * h + 0.45 * np.clip(np.abs(h - broad) * 4.0, 0.0, 1.0), 0.0, 1.0)
    rough = np.clip(0.76 + (0.95 - 0.76) * worn, 0.14, 0.99).astype(np.float32)
    ao = np.clip(1.0 - 0.50 * np.clip((broad - h) * 3.4, 0.0, 1.0), 0.42, 1.0).astype(np.float32)
    return normal, rough, ao


def maps():
    lin, nail, edge = boards()
    seam = np.clip((EDGE - edge) / (EDGE - FULL), 0.0, 1.0)
    drawn = colour(lin, nail, np.clip((5.5 - edge) / 2.8, 0.0, 1.0), 0.72)  # as WP-21c drew it
    albedo = colour(lin, nail, seam, COLOUR)
    normal, rough, _ = pbr(albedo, drawn)
    _, _, ao = pbr(colour(lin, nail, seam, 0.0), drawn)  # the grain's own hollows; the seam's share is the next line
    return albedo, normal, rough, np.clip(ao * (1.0 - OCCLUSION * seam), 0.34, 1.0).astype(np.float32)


def main() -> None:
    guard_checkout()
    manifest = json.loads((ROOT / "assets/materials/drive-floor-boards/material.json").read_text())
    files = manifest["variants"][0]["files"]
    wp21c.save_variant_maps("drive-floor-boards", "default", False, *maps())  # PNG and KTX2, 2K and 1K
    phone, preview = files["ktx2_phone"], files["ktx2_preview"]
    for channel, size in (("basecolor", phone["resolution"]), ("normal", phone["normal_resolution"]), ("orm", phone["orm_resolution"])):
        encode_phone_ktx2(ROOT / files["png_1k"][channel], ROOT / phone[channel], channel, size)
    for channel in ("basecolor", "orm"):
        encode_preview_128(ROOT / files["png_1k"][channel], ROOT / preview[channel], channel)
    print("drive-floor-boards: the seams written (2K, 1K, phone, preview)")


if __name__ == "__main__":
    main()
