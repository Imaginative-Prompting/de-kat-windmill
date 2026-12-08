"""Measures tools/thatch-light.mjs' stills against the photographs inside the same masks.

    python3 tools/thatch-light.py <stills folder> --repo <the checkout with data/ and local/>

Brightness is Rec.709 luma of the 8-bit sRGB values (0..255), its spread the standard deviation; colour the mean RGB.
Masks are shrunk by a few pixels first (the cameras are solved to about 10 px at this size, and edges belong to neither).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# The mask's colours (thatch-light.mjs): which of red, green, blue are lit.
CLASSES = [("bare reed", (True, False, False)), ("netted band", (False, True, False)), ("west flat's net", (True, True, False)),
           ("tarred shed wall", (False, False, True))]
FRAMES = {
    "2065": "data/capture-2026-11-30/IMG_2065.jpeg",
    "2058": "data/capture-2026-11-30/IMG_2058.jpeg",
    "2046": "local/bake/coverage_refs/st-2046-thatch.png",
    "2042": "local/projection/exterior/frames/i2042_w2_f0093.png",
    "2051": "local/projection/exterior/frames/i2051_w2_f0195.png",
}
LUMA = np.array([0.2126, 0.7152, 0.0722])


def rgb(path: Path, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stills")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--shrink", type=int, default=9, help="size of the erosion window, px (odd)")
    a = ap.parse_args()
    stills = Path(a.stills)
    for view, frame in FRAMES.items():
        if not (stills / f"{view}.png").exists():
            continue
        app = Image.open(stills / f"{view}.png")
        size = app.size
        pictures = [("the frame", rgb(Path(a.repo) / frame, size)), ("app", rgb(stills / f"{view}.png", size))]
        for name, file in (("app albedo", "albedo"), ("app, bake off", "nobake"), ("app, haze off", "nohaze")):
            if (stills / f"{view}-{file}.png").exists():
                pictures.append((name, rgb(stills / f"{view}-{file}.png", size)))
        for trial in sorted(stills.glob(f"{view}-trial-*.png")):
            pictures.append((f"trial {trial.stem.split('-trial-')[1]}", rgb(trial, size)))
        mask = np.asarray(Image.open(stills / f"{view}-mask.png").convert("RGB").resize(size, Image.Resampling.NEAREST))
        print(f"IMG_{view}")
        if app.size[0] < 1000:
            raise SystemExit(f"{view}: unexpected size {app.size}")
        for label, lit in CLASSES:
            pure = np.ones(mask.shape[:2], dtype=bool)
            for channel, on in enumerate(lit):
                pure &= mask[..., channel] > 200 if on else mask[..., channel] < 60
            kept = np.asarray(Image.fromarray((pure * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(a.shrink))) > 0
            if kept.sum() < 200:
                print(f"  {label}: {int(kept.sum())} px, too few to measure")
                continue
            print(f"  {label} ({int(kept.sum())} px)")
            for name, picture in pictures:
                values = picture[kept]
                y = values @ LUMA
                mean = values.mean(axis=0)
                print(f"    {name:16s} {np.median(y):6.1f} median, {y.mean():6.1f} mean (spread {y.std():5.1f})   RGB {mean[0]:5.1f} {mean[1]:5.1f} {mean[2]:5.1f}")


if __name__ == "__main__":
    main()
