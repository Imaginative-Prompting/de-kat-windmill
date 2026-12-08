"""The tower thatch's albedo gains (the review, 8 Dec 2026): linear gains on the reed photo atlas the shader
draws, written to app/src/render/reed-calibration.json (read by the shader; bare and net also by the bake). Three of them:
the bare reed above, the netted band below, and the extra tint of the net on the west flat.

    python3 tools/materials/calibrate_r13_thatch.py --probe <stills> --repo <the checkout with data/ and local/>

BARE AND NET ARE HELD (HELD below), by the review's choice; the run solves WEST so that the west flat matches the
stage frame of it with the net held. The level is that of the first fit (commit 1807265). Why not the stage fit
(--stage solves all three from the stage frames): it lifts the whole tower to light tan in the views most seen (the
opening view, the film's wide shots), where the photographs show it dark brown-grey. The app's overcast lights every face
alike and the filming day's light did not, so no albedo suits both; until the bake's light has a bright and a shaded side, the reed stays where
the most-seen views are least wrong. Run --stage again after that.

<stills> is the folder app/tools/thatch-light.mjs wrote from a build with all three gains set to 1 ON A MODEL AND BAKE
THAT MATCH (a stale bake leaves the thatch unshaded), with the trials 040, 025, 016 and 010 (neutral gains of 0.40,
0.25, 0.16, 0.10).

The stage targets are three frames of the walk round the stage. Each is brought to the app's exposure by two things in
the same frame that the app already gets right beside each other: the pale green boards under the thatch and the sky
(the geometric mean of the two ratios app/footage). The photographs IMG_2065 and IMG_2058 are reported, never fitted.

The app's tone mapper (Khronos PBR Neutral) takes an offset set by the darkest channel off dark colours, so it is undone
first; before it the pixel is linear in the gain (c = a*g + b, b the light that doesn't come off the albedo). a and b
come from the stills at gains 1 and 0.25, the other trials check them, and each channel's gain is solved per frame and
averaged (geometric mean). Levels are medians inside the masks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "app" / "src" / "render" / "reed-calibration.json"
LUMA = np.array([0.2126, 0.7152, 0.0722])
# The review's level (8 Dec): the first fit's, commit 1807265.
HELD = {"bare": [0.534, 0.707, 0.931], "net": [0.38, 0.345, 0.496]}
# The mask's colours (thatch-light.mjs): which of red, green, blue are lit.
BANDS = {"bare": (True, False, False), "net": (False, True, False), "west": (True, True, False)}
PHOTOS = {"2065": "data/capture-2026-11-30/IMG_2065.jpeg", "2058": "data/capture-2026-11-30/IMG_2058.jpeg"}
VIDEOS = {
    "2046": "local/bake/coverage_refs/st-2046-thatch.png",
    "2042": "local/projection/exterior/frames/i2042_w2_f0093.png",
    "2051": "local/projection/exterior/frames/i2051_w2_f0195.png",
}
# Per video frame, in 1920x1080: a patch of the pale green boards, and one of sky clear of everything in both.
PAINT = {"2046": (1080, 720, 1600, 830), "2042": (40, 640, 140, 760), "2051": (40, 830, 220, 900)}
SKY = {"2046": (460, 40, 560, 200), "2042": (700, 60, 800, 200), "2051": (1100, 150, 1500, 400)}
ENOUGH = 8000  # masked pixels (of the 1920x1080 still) for a frame to have a say in a gain


def linear(srgb):
    s = np.asarray(srgb, float) / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def srgb(lin):
    v = np.clip(np.asarray(lin, float), 0, 1)
    return 255 * np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def offset(x: float) -> float:
    return x - 6.25 * x * x if x < 0.08 else 0.04


def tone(c):
    """PBR Neutral below its highlight compression (these are all dark)."""
    return c - offset(float(c.min()))


def untone(out):
    m = float(out.min())
    return out + offset(np.sqrt(m / 6.25) if m < 0.04 else m + 0.04)


def image(path: Path, size) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS), float)


def masked(probe: Path, view: str, bands) -> np.ndarray:
    """The pixels of some bands in one view, a few pixels in from their edges."""
    mask = np.asarray(Image.open(probe / f"{view}-mask.png").convert("RGB"))
    keep = np.zeros(mask.shape[:2], bool)
    for band in bands:
        pure = np.ones(mask.shape[:2], bool)
        for channel, lit in enumerate(BANDS[band]):
            pure &= mask[..., channel] > 200 if lit else mask[..., channel] < 60
        keep |= np.asarray(Image.fromarray((pure * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(9))) > 0
    return keep


def level(path: Path, keep: np.ndarray) -> np.ndarray:
    """Median RGB inside the mask."""
    return np.median(image(path, (keep.shape[1], keep.shape[0]))[keep], axis=0)


def exposure(probe: Path, repo: Path) -> dict:
    """What each video frame's linear light is multiplied by to stand at the app's exposure."""
    out = {}
    for view in VIDEOS:
        his, app = image(repo / VIDEOS[view], (1920, 1080)), image(probe / f"{view}.png", (1920, 1080))
        ratio = {}
        for name, (x0, y0, x1, y1) in (("paint", PAINT[view]), ("sky", SKY[view])):
            patch = lambda im: float(np.median(linear(im[y0:y1, x0:x1]) @ LUMA))
            ratio[name] = patch(app) / patch(his)
        out[view] = {**ratio, "factor": float(np.sqrt(ratio["paint"] * ratio["sky"]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--stage", action="store_true", help="solve bare and net from the stage frames too, instead of HELD")
    a = ap.parse_args()
    probe, repo = Path(a.probe), Path(a.repo)
    shift = exposure(probe, repo)
    frames = {**PHOTOS, **VIDEOS}

    def target_of(view: str, keep: np.ndarray) -> np.ndarray:
        """The frame there as 8-bit levels, a video frame brought to the app's exposure."""
        his = level(repo / frames[view], keep)
        return his if view in PHOTOS else srgb(linear(his) * shift[view]["factor"])

    def fit(view: str, keep: np.ndarray):
        """a, b of c = a*g + b per channel, and how far the line misses the other trials (8-bit levels)."""
        one, quarter = (untone(linear(level(probe / f"{view}{name}.png", keep))) for name in ("", "-trial-025"))
        slope = (one - quarter) / 0.75
        worst = max(
            float(np.abs(srgb(tone(slope * g + (one - slope))) - level(probe / f"{view}-trial-{name}.png", keep)).max())
            for name, g in (("040", 0.40), ("016", 0.16), ("010", 0.10))
        )
        return slope, one - slope, worst

    # Each band's total gain, from the video frames that show enough of it.
    total: dict[str, np.ndarray] = {}
    fitted_on: dict[str, list[str]] = {}
    for band in BANDS:
        solved = []
        for view in VIDEOS:
            keep = masked(probe, view, [band])
            if keep.sum() < ENOUGH:
                continue
            slope, rest, _ = fit(view, keep)
            solved.append((untone(linear(target_of(view, keep))) - rest) / slope)
            fitted_on.setdefault(band, []).append(view)
        total[band] = np.exp(np.mean(np.log(solved), axis=0))
    bare, net = (np.round(total[k], 3) if a.stage else np.array(HELD[k]) for k in ("bare", "net"))
    gains = {"bare": bare, "net": net, "west": np.round(total["west"] / net, 3)}  # west on top of the net, as the shader has it
    applied = {"bare": gains["bare"], "net": gains["net"], "west": gains["net"] * gains["west"]}

    report: dict[str, dict] = {}
    for view in frames:
        for band in BANDS:
            keep = masked(probe, view, [band])
            if keep.sum() < 500:
                continue
            slope, rest, worst = fit(view, keep)
            predicted = srgb(tone(slope * applied[band] + rest))
            target = target_of(view, keep)
            report.setdefault(view, {})[band] = {
                "pixels": int(keep.sum()),
                "fitted": view in fitted_on[band] and (a.stage or band == "west"),
                "his_rgb": np.round(target, 1).tolist(),
                "predicted_rgb": np.round(predicted, 1).tolist(),
                "his_luma": round(float(target @ LUMA), 1),
                "predicted_luma": round(float(predicted @ LUMA), 1),
                "model_error_levels": round(worst, 1),
            }

    tower = {k: np.asarray(v).tolist() for k, v in gains.items()}
    Path(a.out).write_text(
        json.dumps(
            {
                "about": "Linear RGB gains on the tower thatch's reed albedo: the bare reed above, the netted band below, "
                "and the extra tint of the net on the west flat. Read by app/src/render/reed-surface.ts and "
                "blender/bake/reed_calibration.py (bare and net).",
                "tower": tower,
                "provenance": {
                    "derived_by": "tools/materials/calibrate_r13_thatch.py",
                    "targets": "bare, net and west from the stage walk (frames of IMG_2046, 2042, 2051)"
                    if a.stage
                    else "bare and net held at the review's level (commit 1807265); west from the frame of IMG_2051",
                    "exposure_by": "each video frame's pale green boards and sky; probe on a matching model and bake",
                    "exposure": {v: {k: round(x, 3) for k, x in s.items()} for v, s in shift.items()},
                    "fitted_on": fitted_on if a.stage else {"west": fitted_on["west"]},
                    "views": report,
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"gains: {tower}")
    print("exposure factor per video frame: " + ", ".join(f"{v} {s['factor']:.3f} (paint {s['paint']:.3f}, sky {s['sky']:.3f})" for v, s in shift.items()))
    for view, bands in report.items():
        for band, r in bands.items():
            kind = "photo, reported" if view in PHOTOS else "fitted" if r["fitted"] else "video, reported"
            print(f"  {view} {band:4s} footage {r['his_luma']:5.1f}  app {r['predicted_luma']:5.1f}  ({r['predicted_luma'] - r['his_luma']:+5.1f}; {kind}; {r['pixels']} px; line within {r['model_error_levels']})")


if __name__ == "__main__":
    main()
