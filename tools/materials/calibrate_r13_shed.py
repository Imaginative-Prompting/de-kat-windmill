"""The shed's tarred walls and tiled roof, fitted to the videos (the review, 8 Dec 2026): a linear albedo gain for
each, written to app/src/render/shed-calibration.json, which the app (app/src/render/shed-surface.ts) and the bake
(blender/bake/shed_calibration.py) read.

    python3 tools/materials/calibrate_r13_shed.py --probe <stills> --repo <the checkout with data/ and local/>

WHY: both albedos were recovered from the source STILLS (tools/materials/delight_exterior_projected.py), whose tone curve pushes
darks far down; the videos are the target (director). The tar came out at about 0.007 linear, darker than any paint.

<stills> is what app/tools/surface-light.mjs wrote from a build with both gains at 1, on a model and bake that match, with
the trials one, g15, g2, g4, g8 (all four tar and roof materials at gains 1, 1.5, 2, 4, 8).

TARGETS
- from across the water: three frames of IMG_2066 (12:20), warped onto IMG_2065's pixels by a homography (same spot, same
  minute), so the app's own masks through IMG_2065's camera apply;
- from the stage: a frame of IMG_2051, for the roof (it shows no shed wall).
Each frame is brought to the app's exposure by its own sky. TAR is fitted to the shed walls from the water (the only
video of them); the drying shed's tar is reported. The ROOF is the geometric mean of the two videos, which disagree in
level (from the water the app is the lighter, from the stage the footage) and agree that the tiles are redder.

The app's tone mapper (Khronos PBR Neutral) takes an offset set by the darkest channel off dark colours, so it is undone
first; before it a pixel is linear in the gain, c = a*g + b. The line is taken and checked where its answer lies: for the
tar from gains 1 and 4 (checked at 2 and 8), for the roof from 1 and 2 (checked at 1.5; brighter tiles run into the tone
mapper's highlight shoulder). Levels are medians inside the masks, a few pixels in from their edges.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "app" / "src" / "render" / "shed-calibration.json"
LUMA = np.array([0.2126, 0.7152, 0.0722])
VIDEO_FAR = "data/capture-2026-11-30/IMG_2066.mov"
FAR_AT_S = (2.4, 2.9, 3.4)
PHOTO_FAR = "data/capture-2026-11-30/IMG_2065.jpeg"
VIDEO_STAGE = "local/projection/exterior/frames/i2051_w2_f0195.png"
SKY = {"2065": (263, 467, 370, 574), "2051": (1100, 150, 1500, 400)}  # in the app still's pixels
# surface-light.mjs's mask colours (which of red, green, blue are lit)
MASK = {"walls": (1, 0, 0), "roof": (0, 1, 0), "drying": (0, 0, 1)}
DRYING_TAR_BELOW = 30  # the drying shed's tar among its roof and chalk: the app's level at gain 1 under this
MIN_PIXELS = 800
# surface -> (the two gains the line is drawn through, the gains that check it)
RANGE = {"walls": ((1, 4), (2, 8)), "drying": ((1, 4), (2, 8)), "roof": ((1, 2), (1.5,))}
TRIAL = {1: "one", 1.5: "g15", 2: "g2", 4: "g4", 8: "g8"}


def linear(srgb):
    s = np.asarray(srgb, float) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def srgb(lin):
    v = np.clip(np.asarray(lin, float), 0, 1)
    return 255 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def offset(x: float) -> float:
    return x - 6.25 * x * x if x < 0.08 else 0.04


def tone(c):
    return c - offset(float(c.min()))


def untone(out):
    m = float(out.min())
    return out + offset(np.sqrt(m / 6.25) if m < 0.04 else m + 0.04)


def image(path: Path, size=None) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(im, float)


def warped_video(repo: Path) -> tuple[list[np.ndarray], list[dict]]:
    """IMG_2066's frames laid onto IMG_2065 at 1600x1200, and how well each fits."""
    photo = np.asarray(Image.open(repo / PHOTO_FAR).convert("RGB").resize((1600, 1200), Image.Resampling.LANCZOS))
    sift = cv2.SIFT_create(8000)
    kp, dp = sift.detectAndCompute(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), None)
    frames, fits = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for at in FAR_AT_S:
            png = Path(tmp) / f"{at}.png"
            subprocess.run(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(repo / VIDEO_FAR), "-frames:v", "1", str(png)], check=True)
            frame = cv2.resize(np.asarray(Image.open(png).convert("RGB")), (1920, 1080), interpolation=cv2.INTER_AREA)
            kv, dv = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), None)
            good = [a for a, b in cv2.BFMatcher().knnMatch(dv, dp, k=2) if a.distance < 0.7 * b.distance]
            src = np.float32([kv[m.queryIdx].pt for m in good])
            dst = np.float32([kp[m.trainIdx].pt for m in good])
            cv2.setRNGSeed(2066)
            H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
            keep = inliers.ravel() > 0
            error = np.linalg.norm(cv2.perspectiveTransform(src[None], H)[0] - dst, axis=1)[keep]
            fit = {"at_s": at, "inliers": int(keep.sum()), "median_px": round(float(np.median(error)), 2)}
            if fit["inliers"] < 200 or fit["median_px"] > 1.0:
                raise SystemExit(f"IMG_2066 at {at}s does not lie on IMG_2065: {fit}")
            frames.append(cv2.warpPerspective(frame, H, (1600, 1200), flags=cv2.INTER_LINEAR).astype(float))
            fits.append(fit)
    return frames, fits


def surface_masks(probe: Path, view: str) -> dict[str, np.ndarray]:
    mask = image(probe / f"{view}-mask.png")
    one = image(probe / f"{view}-trial-one.png", (mask.shape[1], mask.shape[0]))
    out = {}
    for name, lit in MASK.items():
        keep = np.ones(mask.shape[:2], bool)
        for channel, on in enumerate(lit):
            keep &= mask[..., channel] > 200 if on else mask[..., channel] < 60
        keep = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9))) > 0
        if name == "drying":
            keep &= one @ LUMA < DRYING_TAR_BELOW
        if keep.sum() >= MIN_PIXELS:
            out[name] = keep
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    probe, repo = Path(a.probe), Path(a.repo)
    far, fits = warped_video(repo)
    his = {"2065": far, "2051": [image(repo / VIDEO_STAGE, (1920, 1080))]}

    readings: dict[str, dict] = {}  # surface -> view -> numbers
    for view, frames in his.items():
        x0, y0, x1, y1 = SKY[view]
        app_one = image(probe / f"{view}-trial-one.png")
        app_sky = float(linear(np.median(app_one[y0:y1, x0:x1].reshape(-1, 3), axis=0)) @ LUMA)
        # per frame: its own sky sets its exposure
        scale = [app_sky / float(linear(np.median(f[y0:y1, x0:x1].reshape(-1, 3), axis=0)) @ LUMA) for f in frames]
        for surface, keep in surface_masks(probe, view).items():
            target = np.median([linear(np.median(f[keep], axis=0)) * k for f, k in zip(frames, scale)], axis=0)
            (low, high), checks = RANGE[surface]
            level = {g: untone(linear(np.median(image(probe / f"{view}-trial-{TRIAL[g]}.png")[keep], axis=0))) for g in (low, high, *checks)}
            slope = (level[high] - level[low]) / (high - low)
            rest = level[low] - slope * low
            readings.setdefault(surface, {})[view] = {
                "pixels": int(keep.sum()),
                "target": target,
                "slope": slope,
                "rest": rest,
                "solved": (untone(target) - rest) / slope,
                "app_before": np.median(app_one[keep], axis=0),
                "model_error_levels": max(float(np.abs(srgb(tone(slope * g + rest)) - srgb(tone(level[g]))).max()) for g in checks),
                "exposure": [round(k, 3) for k in scale],
            }

    mean = lambda views: np.exp(np.mean([np.log(r["solved"]) for r in views], axis=0))
    tar = np.round(readings["walls"]["2065"]["solved"], 2)
    roof = np.round(mean(readings["roof"].values()), 3)
    gain_of = {"walls": tar, "drying": tar, "roof": roof}

    report: dict[str, dict] = {}
    print(f"gains: tar {tar.tolist()}  roof {roof.tolist()}")
    print("IMG_2066 on IMG_2065: " + ", ".join(f"{f['at_s']}s {f['inliers']} inliers {f['median_px']} px" for f in fits))
    for surface, views in readings.items():
        for view, r in views.items():
            after = srgb(tone(r["slope"] * gain_of[surface] + r["rest"]))
            target = srgb(r["target"])
            report.setdefault(surface, {})[view] = {
                "pixels": r["pixels"],
                "his_rgb": np.round(target, 1).tolist(),
                "app_before_rgb": np.round(r["app_before"], 1).tolist(),
                "app_after_rgb": np.round(after, 1).tolist(),
                "solved_alone": np.round(r["solved"], 3).tolist(),
                "model_error_levels": round(r["model_error_levels"], 1),
                "exposure": r["exposure"],
            }
            print(f"  {surface:6s} {view}  footage {target @ LUMA:5.1f} {np.round(target).astype(int)}  app {r['app_before'] @ LUMA:5.1f} -> "
                  f"{after @ LUMA:5.1f} {np.round(after).astype(int)}  alone {np.round(r['solved'], 2).tolist()}  ({r['pixels']} px; line within {r['model_error_levels']:.1f})")

    Path(a.out).write_text(
        json.dumps(
            {
                "about": "Linear RGB albedo gains on the shed's tarred boards (its walls, and the dark texels of the drying "
                "shed) and on its tiled roof. Read by app/src/render/shed-surface.ts and blender/bake/shed_calibration.py.",
                "tar": tar.tolist(),
                "roof": roof.tolist(),
                "provenance": {
                    "derived_by": "tools/materials/calibrate_r13_shed.py",
                    "targets": "the videos, each against its own sky: IMG_2066 laid onto IMG_2065 (tar: the shed walls; "
                    "roof) and IMG_2051 (roof)",
                    "video_on_photo": fits,
                    "surfaces": report,
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
