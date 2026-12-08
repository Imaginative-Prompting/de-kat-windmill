#!/usr/bin/env python3
"""Visual QA preview of every WP-21 pixel quad on the 4K IMG_2036 frames before PBR processing.

Uses tools/texture/rectify.py (rectify_pixels) to draw each quad on its source frame and show
the rectified raw patch side by side in review/materials/wp21_quads_qa.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "texture"))
from rectify import read_rgb, rectify_pixels  # noqa: E402

F57 = ROOT / "review" / "texture" / "IMG_2036" / "frame-00057.png"       # 1.900 s (3840x2160)
F144 = ROOT / "local" / "material-refs" / "ref_2036_f144_bed.png"      # 4.800 s (3840x2160)
F258 = ROOT / "local" / "material-refs" / "ref_2036_f258_redstripe.png" # 8.600 s (3840x2160)

# Each quad is 4 corners (TL, TR, BR, BL) in normalized [0..1] coords -> converted to 3840x2160 px
QUADS = [
    {
        "id": "runner_face_red",
        "frame": F258,
        "source": "IMG_2036.mov frame 258 (8.600 s)",
        "quad_norm": [[0.382, 0.215], [0.625, 0.235], [0.618, 0.602], [0.380, 0.585]],
        "size": (512, 512),
    },
    {
        "id": "runner_granite_rim",
        "frame": F144,
        "source": "IMG_2036.mov frame 144 (4.800 s)",
        "quad_norm": [[0.255, 0.255], [0.365, 0.245], [0.390, 0.535], [0.275, 0.555]],
        "size": (512, 512),
    },
    {
        "id": "chalk_bed_track",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.240, 0.538], [0.390, 0.585], [0.345, 0.628], [0.235, 0.570]],
        "size": (512, 256),
    },
    {
        "id": "chalk_curb_wall",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.340, 0.680], [0.515, 0.680], [0.510, 0.875], [0.345, 0.875]],
        "size": (512, 512),
    },
    {
        "id": "chalk_curb_rim_wood",
        "frame": F258,
        "source": "IMG_2036.mov frame 258 (8.600 s)",
        "quad_norm": [[0.335, 0.622], [0.540, 0.630], [0.540, 0.668], [0.335, 0.658]],
        "size": (512, 160),
    },
    {
        "id": "floor_boards_chalk",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.030, 0.785], [0.265, 0.765], [0.310, 0.960], [0.020, 0.975]],
        "size": (512, 512),
    },
    {
        "id": "post_timber_fg",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.790, 0.040], [0.915, 0.040], [0.895, 0.430], [0.795, 0.430]],
        "size": (384, 512),
    },
    {
        "id": "post_timber_lower",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.780, 0.770], [0.910, 0.840], [0.905, 0.990], [0.785, 0.990]],
        "size": (384, 384),
    },
    {
        "id": "info_plaque",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.786, 0.448], [0.968, 0.464], [0.946, 0.858], [0.776, 0.742]],
        "size": (512, 640),
    },
    {
        "id": "danger_sign",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.114, 0.846], [0.181, 0.869], [0.178, 0.931], [0.109, 0.905]],
        "size": (512, 256),
    },
    {
        "id": "barrier_rope",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.480, 0.858], [0.765, 0.790], [0.770, 0.818], [0.484, 0.886]],
        "size": (512, 128),
    },
    {
        "id": "lamp_glass_brass",
        "frame": F57,
        "source": "IMG_2036.mov frame 57 (1.900 s)",
        "quad_norm": [[0.715, 0.195], [0.752, 0.195], [0.752, 0.295], [0.715, 0.295]],
        "size": (256, 384),
    },
]


def main() -> None:
    tiles = []
    cache = {}
    for q in QUADS:
        fp = q["frame"]
        if fp not in cache:
            cache[fp] = read_rgb(fp)
        img = cache[fp]
        h, w = img.shape[:2]
        q_px = np.array([[x * w, y * h] for x, y in q["quad_norm"]], dtype=np.float64)
        rect = rectify_pixels(img, q_px, q["size"])

        # Context crop around quad + rectified output
        tile = Image.new("RGB", (480, 220), (20, 22, 24))
        draw = ImageDraw.Draw(tile)
        ctx = Image.fromarray(img).copy()
        cd = ImageDraw.Draw(ctx)
        poly = [(float(x), float(y)) for x, y in q_px]
        cd.polygon(poly, outline=(255, 220, 40), width=10)
        ctx.thumbnail((250, 170), Image.Resampling.LANCZOS)
        tile.paste(ctx, (8, 34))

        rim = Image.fromarray(rect)
        rim.thumbnail((200, 170), Image.Resampling.LANCZOS)
        tile.paste(rim, (268, 34))
        draw.text((8, 8), f"{q['id']}  [{q['source']}]", fill=(235, 240, 245))
        tiles.append(tile)

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 488 + 8, rows * 228 + 8), (12, 14, 16))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (8 + c * 488, 8 + r * 228))
    out = ROOT / "review" / "materials" / "wp21_quads_qa.png"
    sheet.save(out, optimize=True)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
