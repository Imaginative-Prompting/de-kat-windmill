"""BEFORE/AFTER sheets: one row per walk-2 frame, [the frame | our render before | our render after], each panel 1920 x 1080.

  local/venv/bin/python tools/ground/ba_sheet.py <out.jpg> <before-render-dir> <after-render-dir> <frame> [<frame> ...]

The render dirs are app/tools/track-render.mjs outputs (2053-f<frame, 6 digits>-app.png) from the same cameras."""
import sys
from pathlib import Path

import cv2
import numpy as np

from walk2 import FRAMES

W, H = 1920, 1080


def label(im, text):
    cv2.rectangle(im, (0, 0), (18 + 20 * len(text), 52), (0, 0, 0), -1)
    cv2.putText(im, text, (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def row(f, before, after):
    his = cv2.imread(str(FRAMES / f"f{f:06d}.jpg"))
    tiles = [label(cv2.resize(his, (W, H), interpolation=cv2.INTER_AREA), f"REF  2053 f{f}")]
    for tag, d in (("BEFORE", before), ("AFTER", after)):
        im = cv2.imread(str(d / f"2053-f{f:06d}-app.png"))
        if im is None:
            raise SystemExit(f"missing render: {d} f{f}")
        tiles.append(label(cv2.resize(im, (W, H)), f"{tag}  f{f}"))
    gap = np.full((H, 8, 3), 255, np.uint8)
    return np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])


def main():
    out, before, after, *frames = sys.argv[1:]
    rows = [row(int(f), Path(before), Path(after)) for f in frames]
    gap = np.full((8, rows[0].shape[1], 3), 255, np.uint8)
    img = np.vstack([x for r in rows for x in (r, gap)][:-1])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(out, img.shape[1], "x", img.shape[0])


if __name__ == "__main__":
    main()
