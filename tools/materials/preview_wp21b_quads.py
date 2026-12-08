#!/usr/bin/env python3
"""Visual QA sheet & exact colour sampler for WP-21b exterior footage patches."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "texture"))
from rectify import rectify_pixels

EXT = ROOT / "local" / "material-refs" / "wp21b_ext"
F_2042 = EXT / "i2042_stage_deck.png"       # 3.00s
F_2045 = EXT / "i2045_winding_wheel.png"    # 0.55s
F_2040 = EXT / "i2040_tail_struts.png"      # 2.97s
F_2046N = EXT / "i2046_thatch_net.png"      # 0.60s
F_2046M = EXT / "i2046_thatch_moss.png"     # 4.75s
F_2051 = EXT / "i2051_sails_sharp.png"      # 3.83s
F_2038 = EXT / "i2038_sails_sharp.png"      # 0.20s
F_2058 = EXT / "IMG_2058.jpeg"              # 4032x3024
F_2065 = EXT / "IMG_2065.jpeg"              # 4032x3024


def read_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


QUADS = [
    {"id": "stage_deck_wet (IMG_2042 3.0s)", "frame": F_2042, "quad_norm": [[0.24, 0.68], [0.58, 0.68], [0.56, 0.99], [0.14, 0.99]], "size": (512, 512)},
    {"id": "stage_deck_chev (IMG_2051 3.83s)", "frame": F_2051, "quad_norm": [[0.42, 0.72], [0.68, 0.72], [0.76, 0.99], [0.34, 0.99]], "size": (512, 512)},
    {"id": "zaans_green_beam (IMG_2040 2.97s)", "frame": F_2040, "quad_norm": [[0.625, 0.440], [0.668, 0.410], [0.758, 0.620], [0.708, 0.650]], "size": (384, 512)},
    {"id": "skirt_light_green (IMG_2046 0.60s)", "frame": F_2046N, "quad_norm": [[0.46, 0.68], [0.85, 0.68], [0.85, 0.88], [0.46, 0.88]], "size": (512, 384)},
    {"id": "wheel_red_rim (IMG_2045 0.55s)", "frame": F_2045, "quad_norm": [[0.730, 0.145], [0.815, 0.195], [0.790, 0.228], [0.705, 0.178]], "size": (512, 192)},
    {"id": "rail_white_cap (IMG_2051 3.83s)", "frame": F_2051, "quad_norm": [[0.755, 0.675], [0.955, 0.895], [0.935, 0.918], [0.735, 0.695]], "size": (512, 160)},
    {"id": "thatch_mossy (IMG_2046 4.75s)", "frame": F_2046M, "quad_norm": [[0.14, 0.12], [0.48, 0.12], [0.54, 0.45], [0.08, 0.45]], "size": (512, 512)},
    {"id": "thatch_netted (IMG_2046 0.60s)", "frame": F_2046N, "quad_norm": [[0.42, 0.22], [0.86, 0.20], [0.88, 0.62], [0.38, 0.62]], "size": (512, 512)},
    {"id": "tarred_boarding (IMG_2065 photo)", "frame": F_2065, "quad_norm": [[0.545, 0.625], [0.655, 0.625], [0.655, 0.720], [0.545, 0.720]], "size": (512, 512)},
    {"id": "red_pantiles (IMG_2058 photo)", "frame": F_2058, "quad_norm": [[0.185, 0.680], [0.375, 0.680], [0.375, 0.810], [0.165, 0.810]], "size": (512, 512)},
    {"id": "drying_racks (IMG_2065 photo)", "frame": F_2065, "quad_norm": [[0.238, 0.725], [0.326, 0.725], [0.326, 0.790], [0.238, 0.790]], "size": (512, 384)},
    {"id": "dekat_sign (IMG_2065 photo)", "frame": F_2065, "quad_norm": [[0.440, 0.695], [0.503, 0.684], [0.504, 0.703], [0.441, 0.714]], "size": (512, 160)},
    {"id": "shed_door_green (IMG_2065 photo)", "frame": F_2065, "quad_norm": [[0.502, 0.710], [0.543, 0.710], [0.543, 0.785], [0.502, 0.785]], "size": (384, 512)},
    {"id": "sailcloth_brown (IMG_2038 0.20s)", "frame": F_2038, "quad_norm": [[0.145, 0.080], [0.355, 0.030], [0.370, 0.230], [0.165, 0.300]], "size": (512, 512)},
    {"id": "sailcloth_front (IMG_2065 photo)", "frame": F_2065, "quad_norm": [[0.250, 0.422], [0.365, 0.345], [0.375, 0.372], [0.262, 0.448]], "size": (512, 256)},
]


def main() -> None:
    cache = {}
    tiles = []
    for q in QUADS:
        fp = q["frame"]
        if fp not in cache:
            cache[fp] = read_rgb(fp)
        img = cache[fp]
        h, w = img.shape[:2]
        q_px = np.array([[x * w, y * h] for x, y in q["quad_norm"]], dtype=np.float64)
        rect = rectify_pixels(img, q_px, q["size"])
        med = np.median(rect.reshape(-1, 3), axis=0)
        hx = "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))
        print(f"  {q['id']:36s} median={hx}")
        ov = img.copy()
        cv2.polylines(ov, [q_px.astype(np.int32).reshape(-1, 1, 2)], True, (255, 230, 0), max(6, w // 350))
        ov_sm = cv2.resize(ov, (400, 225), interpolation=cv2.INTER_AREA)
        rc_sm = cv2.resize(rect, (300, 225), interpolation=cv2.INTER_AREA)
        cell = Image.new("RGB", (730, 275), (24, 25, 28))
        cell.paste(Image.fromarray(ov_sm), (10, 38))
        cell.paste(Image.fromarray(rc_sm), (420, 38))
        d = ImageDraw.Draw(cell)
        d.text((10, 10), f"{q['id']}   med={hx}", fill=(242, 240, 230))
        tiles.append(cell)

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 730, rows * 275), (18, 19, 22))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (c * 730, r * 275))
    out = ROOT / "review" / "materials" / "wp21b_quads_qa.png"
    sheet.save(out, optimize=True)
    print(f"Wrote {out} ({sheet.size[0]}x{sheet.size[1]})")


if __name__ == "__main__":
    main()
