"""Native-resolution crops of the walk-2 frames around raw walk-2 points: one sheet, each tile labelled with its frame.

  local/venv/bin/python tools/ground/crop.py <out.jpg> --at X,Y,Z [--frames 1192,1200] [--size 900] [--mark] [--auto N]

--auto N picks the N sharpest reliable frames that see the point near the middle (instead of --frames).
--mark draws the point on each crop."""
import argparse

import cv2
import numpy as np

from cams import Cam, load
from walk2 import FRAMES


def pick(cams, X, n, margin=300):
    cand = []
    for f, row in cams.items():
        if not row.get("reliable") or f % 2 or not (FRAMES / f"f{f:06d}.jpg").exists():
            continue
        c = Cam(row)
        uv, d = c.project(X)
        if d[0] < 0.3:
            continue
        u, v = uv[0]
        if margin < u < row["width"] - margin and margin < v < row["height"] - margin:
            cand.append((row.get("sharpness", 0) / max(d[0], 0.5), f))
    out = []
    for _, f in sorted(cand, reverse=True):
        if all(abs(f - g) > 20 for g in out):
            out.append(f)
        if len(out) == n:
            break
    return sorted(out)


def crop(frame, uv, size):
    img = cv2.imread(str(FRAMES / f"f{frame:06d}.jpg"))
    h, w = img.shape[:2]
    x0 = int(np.clip(uv[0] - size / 2, 0, max(0, w - size)))
    y0 = int(np.clip(uv[1] - size / 2, 0, max(0, h - size)))
    return img[y0:y0 + size, x0:x0 + size].copy(), (x0, y0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--at", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--auto", type=int, default=0)
    ap.add_argument("--size", type=int, default=900)
    ap.add_argument("--mark", action="store_true")
    ap.add_argument("--cols", type=int, default=3)
    a = ap.parse_args()
    cams = load()
    X = np.array([float(v) for v in a.at.split(",")])
    frames = [int(v) for v in a.frames.split(",")] if a.frames else pick(cams, X, a.auto or 6)
    tiles = []
    for f in frames:
        c = Cam(cams[f])
        uv, d = c.project(X)
        tile, (x0, y0) = crop(f, uv[0], a.size)
        if a.mark:
            cv2.drawMarker(tile, (int(uv[0][0] - x0), int(uv[0][1] - y0)), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.putText(tile, f"f{f} d={d[0]:.2f}m @({x0},{y0}) sharp {cams[f].get('sharpness', 0):.0f}", (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(tile)
    cols = min(a.cols, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * a.size, cols * a.size, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * a.size:r * a.size + t.shape[0], c * a.size:c * a.size + t.shape[1]] = t
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("frames", frames, "->", a.out)


if __name__ == "__main__":
    main()
