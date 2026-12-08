#!/usr/bin/env python3
"""Visual QA sheet for WP-21 Part 2 rectified patches:
  - Runner granite face fidelity fix (IMG_2053 t=50.30s dead-on + IMG_2036 t=0.97s & t=8.97s)
  - Red Room pigment stains (IMG_2053 t=12.67s)
  - Chopping tub staves, red interior & iron ratchet (IMG_2053 t=76.0s & 88.67s)
  - Kapperij mortised oak beam, red-dusted floor & wall boards (IMG_2053 t=88.67s & 95.0s)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "texture"))
from rectify import rectify_pixels

P2 = ROOT / "local" / "material-refs" / "wp21_part2"
F_DEADON = P2 / "i2053_runner_deadon.png"
F_RUN_A = P2 / "i2036_runnerA_face.png"
F_RUN_B = P2 / "i2036_runnerB_face.png"
F_REDROOM = P2 / "i2053_redroom.png"
F_TUB = P2 / "i2053_chopping_tub.png"
F_KAP_W = P2 / "i2053_kapperij_wide.png"
F_KAP_C = ROOT / "local" / "material-refs" / "ref_2053_kapperij.png"


def read_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


QUADS = [
    # Circular disc bounding quad around the dead-on runner in IMG_2053 t=50.30s!
    # Stone left edge x=0.244, right edge x=0.730, top edge y=-0.045 (inscribed circle centered at (0.484, 0.315), rx=0.243, ry=0.415 -> slightly tilted ellipse)
    {
        "id": "runner_deadon_disc (IMG_2053 50.3s)",
        "frame": F_DEADON,
        "quad_norm": [[0.244, 0.000], [0.730, 0.000], [0.728, 0.725], [0.244, 0.725]],
        "size": (512, 512),
    },
    # Runner B face in IMG_2036 t=8.97s
    {
        "id": "runnerB_disc (IMG_2036 8.97s)",
        "frame": F_RUN_B,
        "quad_norm": [[0.358, 0.195], [0.640, 0.215], [0.635, 0.612], [0.356, 0.592]],
        "size": (512, 512),
    },
    # Runner A face in IMG_2036 t=0.97s
    {
        "id": "runnerA_disc (IMG_2036 0.97s)",
        "frame": F_RUN_A,
        "quad_norm": [[0.240, 0.140], [0.510, 0.115], [0.495, 0.580], [0.245, 0.598]],
        "size": (512, 512),
    },
    # Red Room ochre/red stained runner granite
    {
        "id": "redroom_runner (IMG_2053 12.67s)",
        "frame": F_REDROOM,
        "quad_norm": [[0.455, 0.420], [0.640, 0.425], [0.680, 0.680], [0.470, 0.680]],
        "size": (512, 512),
    },
    # Red Room ochre/red stained bed
    {
        "id": "redroom_bed (IMG_2053 12.67s)",
        "frame": F_REDROOM,
        "quad_norm": [[0.270, 0.660], [0.575, 0.665], [0.555, 0.910], [0.290, 0.890]],
        "size": (512, 512),
    },
    # Chopping tub exterior weathered oak staves + rusted iron hoops + orange pigment streaks
    {
        "id": "tub_staves_ext (IMG_2053 76.0s)",
        "frame": F_TUB,
        "quad_norm": [[0.415, 0.720], [0.598, 0.695], [0.610, 0.905], [0.432, 0.925]],
        "size": (512, 512),
    },
    # Chopping tub vivid red-ochre stained wood interior
    {
        "id": "tub_interior_red (IMG_2053 88.67s)",
        "frame": F_KAP_W,
        "quad_norm": [[0.345, 0.565], [0.525, 0.525], [0.525, 0.640], [0.365, 0.665]],
        "size": (512, 512),
    },
    # Chopping tub iron ratchet gear ring
    {
        "id": "tub_iron_ratchet (IMG_2053 76.0s)",
        "frame": F_TUB,
        "quad_norm": [[0.418, 0.895], [0.625, 0.865], [0.630, 0.975], [0.422, 0.990]],
        "size": (512, 256),
    },
    # Kapperij massive aged mortised oak guide beam
    {
        "id": "kapperij_beam (IMG_2053 95.0s)",
        "frame": F_KAP_C,
        "quad_norm": [[0.622, 0.048], [0.975, 0.020], [0.975, 0.365], [0.622, 0.390]],
        "size": (512, 512),
    },
    # Kapperij vertical aged oak guide post
    {
        "id": "kapperij_post (IMG_2053 95.0s)",
        "frame": F_KAP_C,
        "quad_norm": [[0.625, 0.455], [0.708, 0.455], [0.698, 0.985], [0.618, 0.985]],
        "size": (384, 512),
    },
    # Kapperij red-pigment-splashed pale floor boards
    {
        "id": "kapperij_floor_red (IMG_2053 88.67s)",
        "frame": F_KAP_W,
        "quad_norm": [[0.285, 0.900], [0.720, 0.855], [0.735, 0.995], [0.275, 0.995]],
        "size": (512, 512),
    },
    # Kapperij weathered wooden wall boarding
    {
        "id": "kapperij_wall (IMG_2053 95.0s)",
        "frame": F_KAP_C,
        "quad_norm": [[0.265, 0.030], [0.455, 0.030], [0.455, 0.275], [0.265, 0.275]],
        "size": (512, 512),
    },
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
        ov = img.copy()
        cv2.polylines(ov, [q_px.astype(np.int32).reshape(-1, 1, 2)], True, (255, 230, 0), 10)
        ov_sm = cv2.resize(ov, (440, 248), interpolation=cv2.INTER_AREA)
        rc_sm = cv2.resize(rect, (320, 320), interpolation=cv2.INTER_AREA)

        cell = Image.new("RGB", (790, 368), (24, 25, 28))
        cell.paste(Image.fromarray(ov_sm), (12, 42))
        cell.paste(Image.fromarray(rc_sm), (460, 42))
        d = ImageDraw.Draw(cell)
        d.text((12, 12), q["id"], fill=(242, 240, 230))
        tiles.append(cell)

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 790, rows * 368), (18, 19, 22))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (c * 790, r * 368))
    out = ROOT / "review" / "materials" / "wp21_part2_quads_qa.png"
    sheet.save(out, optimize=True)
    print(f"Wrote {out} ({sheet.size[0]}x{sheet.size[1]})")


if __name__ == "__main__":
    main()
