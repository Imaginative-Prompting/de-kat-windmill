#!/usr/bin/env python3
"""Before/after sheets at the source cameras (drive-floor work).

    local/venv/bin/python lanes/drive-r13/tools/drive/sheet.py <out> --render "before=<dir>" --render "after=<dir>" \\
        1367:1450,350,3550,1400 1383:0,500,3200,1400            (run from 27-windmill)

Each argument is a frame and the crop (the pixels, 3840x2160) round what changed.  <dir> holds app renders made by
app/tools/track-render.mjs at the same frames (2052-f<frame>-app.png, 1920x1080).  Writes per frame:
  f<frame>-full.jpg  the frame and every render, whole, two across;
  f<frame>-zoom.jpg  the crop of each, side by side or stacked, whichever suits its shape.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import cam

W, H = 1920, 1080                     # the renders' size: half of the frames


def label(img, text):
    scale = 1.0 if img.shape[1] >= 900 else 0.7
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 20, th + base + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (10, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def grid(tiles, cols, pad=6):
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * h + (rows - 1) * pad, cols * w + (cols - 1) * pad, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * (h + pad):r * (h + pad) + h, c * (w + pad):c * (w + pad) + w] = t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("shots", nargs="+", help="frame:x0,y0,x1,y1")
    ap.add_argument("--render", action="append", required=True, help="label=dir")
    ap.add_argument("--splat", type=Path, help="recon's splat views (view-drive-f<6 digits>.npz); a frame without one has no splat panel")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    renders = [r.split("=", 1) for r in a.render]
    for shot in a.shots:
        f, box = shot.split(":")
        f = int(f)
        x0, y0, x1, y1 = (int(v) for v in box.split(","))
        panels = [("the video", cam.image(f))]
        if a.splat and (a.splat / f"view-drive-f{f:06d}.npz").is_file():
            rgb = np.load(a.splat / f"view-drive-f{f:06d}.npz")["rgb"]
            panels.append(("splat", cv2.resize(rgb[:, :, ::-1], (3840, 2160), interpolation=cv2.INTER_CUBIC)))
        for name, folder in renders:
            path = Path(folder) / f"2052-f{f:06d}-app.png"       # track-render pads the frame number
            if not path.is_file():
                path = Path(folder) / f"2052-f{f}-app.png"       # earlier renders did not
            img = cv2.imread(str(path))
            if img is None:
                raise SystemExit(f"missing render {path}")
            panels.append((name, cv2.resize(img, (3840, 2160), interpolation=cv2.INTER_CUBIC)))
        full = [label(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), f"{name}  f{f}") for name, img in panels]
        cv2.imwrite(str(a.out / f"f{f}-full.jpg"), grid(full, 2), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cw, ch = x1 - x0, y1 - y0
        scale = min(1.0, 1400 / cw)
        crops = [label(cv2.resize(img[y0:y1, x0:x1], (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_AREA), name)
                 for name, img in panels]
        cv2.imwrite(str(a.out / f"f{f}-zoom.jpg"), grid(crops, 2 if cw >= ch else len(crops)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"f{f}: {a.out}/f{f}-full.jpg, f{f}-zoom.jpg")


if __name__ == "__main__":
    main()
