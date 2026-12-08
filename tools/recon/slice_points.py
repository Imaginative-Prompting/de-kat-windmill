"""The splat job's slice views drawn from the dense points instead: each 20 cm slab, 4 mm a pixel, the stage walk (A) in
blue, the drive piece (B) in vermillion, pixels both reach in black. A misjoin shows as the two colours running side by side.

  slice_points.py <job>/cameras.json <points.ply with a 'piece' column> <out.png> [--min-conf 0.3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from plyio import read_ply

BLUE, VERMILLION, BOTH = (0, 114, 178), (213, 94, 0), (0, 0, 0)


def render(v, P, piece):
    M, K = np.array(v["viewmat"]), np.array(v["K"])
    X = P @ M[:3, :3].T + M[:3, 3]
    m = (X[:, 2] > v["near"]) & (X[:, 2] < v["far"])
    u = np.floor(K[0, 0] * X[m, 0] / X[m, 2] + K[0, 2]).astype(int)
    w = np.floor(K[1, 1] * X[m, 1] / X[m, 2] + K[1, 2]).astype(int)
    p = piece[m]
    inside = (u >= 0) & (u < v["width"]) & (w >= 0) & (w < v["height"])
    has = np.zeros((2, v["height"], v["width"]), bool)
    for k in (0, 1):
        s = inside & (p == k)
        has[k, w[s], u[s]] = True
    img = np.full((v["height"], v["width"], 3), 255, np.uint8)
    img[has[0]] = BLUE
    img[has[1]] = VERMILLION
    img[has[0] & has[1]] = BOTH
    return img, int((inside & (p == 0)).sum()), int((inside & (p == 1)).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cameras", type=Path)
    ap.add_argument("points", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--scale", type=int, default=2)
    a = ap.parse_args()
    d = read_ply(a.points)
    keep = d["confidence"] >= a.min_conf
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)[keep]
    piece = d["piece"][keep]
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    tiles = []
    for v in json.loads(a.cameras.read_text())["views"]:
        if not v["name"].startswith("slice-"):
            continue
        img, na, nb = render(v, P, piece)
        tile = Image.fromarray(img).resize((v["width"] * a.scale, v["height"] * a.scale), Image.NEAREST)
        canvas = Image.new("RGB", (tile.width, tile.height + 34), (255, 255, 255))
        canvas.paste(tile, (0, 34))
        ImageDraw.Draw(canvas).text((6, 4), f"{v['spec']}   A {na:,}  B {nb:,}", fill=(0, 0, 0), font=font)
        tiles.append(canvas)
    W = max(t.width for t in tiles[::2]) + max(t.width for t in tiles[1::2]) + 12
    rows = [tiles[i:i + 2] for i in range(0, len(tiles), 2)]
    H = sum(max(t.height for t in r) for r in rows) + 12 * (len(rows) - 1)
    sheet = Image.new("RGB", (W, H), (150, 150, 150))
    y = 0
    for r in rows:
        x = 0
        for t in r:
            sheet.paste(t, (x, y))
            x += max(tt.width for tt in tiles[(tiles.index(t) % 2)::2]) + 12
        y += max(t.height for t in r) + 12
    sheet.save(a.out)
    print(a.out, sheet.size)


if __name__ == "__main__":
    main()
