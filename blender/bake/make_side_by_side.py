"""Generate a labeled 3-way side-by-side comparison + photometric calibration report for WP-22.

Compares:
  [1] the footage reference frame (e.g. local/material-refs/ref_2036_runners.png)
  [2] Cycles path-traced reference render (same camera, AgX)
  [3] Zero-live-lights baked preview (1K KTX2 lightmap + L2 SH probes, AgX)

Usage:
    python3 blender/bake/make_side_by_side.py \
        --area runners-n \
        --ref local/material-refs/ref_2036_runners.png \
        --cycles review/bake/runners-n_cycles_ref.png \
        --baked review/bake/runners-n_baked_preview.png \
        --out review/bake/runners_n_vs_img2036.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def photometrics(im: Image.Image) -> dict:
    arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # Center crop (runner + bed region) to avoid outer border bias
    h, w, _ = arr.shape
    ctr = arr[int(h * 0.15) : int(h * 0.85), int(w * 0.20) : int(w * 0.75)]
    ctr_lum = 0.2126 * ctr[..., 0] + 0.7152 * ctr[..., 1] + 0.0722 * ctr[..., 2]
    mean_rgb = arr.mean(axis=(0, 1))
    ctr_rgb = ctr.mean(axis=(0, 1))
    clip99 = float((arr.max(axis=-1) >= 0.99).mean() * 100.0)
    return {
        "mean_lum": round(float(lum.mean()), 3),
        "median_lum": round(float(np.median(lum)), 3),
        "p10_lum": round(float(np.percentile(lum, 10)), 3),
        "p90_lum": round(float(np.percentile(lum, 90)), 3),
        "clip99_pct": round(clip99, 2),
        "center_mean_lum": round(float(ctr_lum.mean()), 3),
        "center_median_lum": round(float(np.median(ctr_lum)), 3),
        "mean_rb": round(float(mean_rgb[0] / max(mean_rgb[2], 1e-4)), 2),
        "center_rb": round(float(ctr_rgb[0] / max(ctr_rgb[2], 1e-4)), 2),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--area", default="runners-n")
    p.add_argument("--ref", required=True)
    p.add_argument("--ref-label", default=None, help="Label for panel 1 (footage reference)")
    p.add_argument("--cycles", required=True)
    p.add_argument("--baked", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--panel-w", type=int, default=800)
    args = p.parse_args()

    im_ref = Image.open(args.ref).convert("RGB")
    im_cyc = Image.open(args.cycles).convert("RGB")
    im_bak = Image.open(args.baked).convert("RGB")

    pw = args.panel_w
    rw, rh = im_ref.size
    ph = int(round(pw * (rh / max(rw, 1))))
    ref_title = args.ref_label or f"Footage ({Path(args.ref).name})"
    panels = [
        (ref_title, im_ref.resize((pw, ph), Image.Resampling.LANCZOS)),
        ("Cycles path-traced (matched HDRI + lights)", im_cyc.resize((pw, ph), Image.Resampling.LANCZOS)),
        ("Baked 1K lightmap + SH probes (0 live lights)", im_bak.resize((pw, ph), Image.Resampling.LANCZOS)),
    ]

    metrics = [photometrics(im) for _, im in panels]

    header_h = 44
    footer_h = 56
    gap = 10
    total_w = pw * 3 + gap * 4
    total_h = header_h + ph + footer_h + gap * 2

    canvas = Image.new("RGB", (total_w, total_h), (24, 24, 26))
    draw = ImageDraw.Draw(canvas)
    font_title = load_font(19)
    font_sub = load_font(14)

    subject_labels = {
        "runners-n": "Subject (runners/bed)",
        "ground-floor-rest": "Subject (kapperij/tub)",
        "drive-floor": "Subject (drive gears)",
        "stage-exterior": "Center crop (mill/shed)",
        "upper-cap": "Subject (cap/brake wheel)",
    }
    subj_lbl = subject_labels.get(args.area, f"Center crop ({args.area})")

    for i, ((title, im), m) in enumerate(zip(panels, metrics)):
        x = gap + i * (pw + gap)
        y = header_h
        canvas.paste(im, (x, y))
        draw.text((x + 6, 12), title, fill=(240, 240, 240), font=font_title)
        line1 = f"Full Y: mean {m['mean_lum']:.3f} | med {m['median_lum']:.3f} | p10 {m['p10_lum']:.3f} | p90 {m['p90_lum']:.3f} | clip99 {m['clip99_pct']:.1f}% | R/B {m['mean_rb']:.2f}"
        line2 = f"{subj_lbl} Y: mean {m['center_mean_lum']:.3f} | med {m['center_median_lum']:.3f} | R/B {m['center_rb']:.2f}"
        draw.text((x + 6, y + ph + 8), line1, fill=(215, 220, 228), font=font_sub)
        draw.text((x + 6, y + ph + 28), line2, fill=(185, 200, 215), font=font_sub)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)

    report = {
        "area": args.area,
        "side_by_side": str(out_path),
        "reference_image": str(args.ref),
        "reference": metrics[0],
        "cycles_ref": metrics[1],
        "baked_preview": metrics[2],
        "delta_baked_vs_reference": {
            "mean_lum_diff": round(metrics[2]["mean_lum"] - metrics[0]["mean_lum"], 3),
            "median_lum_diff": round(metrics[2]["median_lum"] - metrics[0]["median_lum"], 3),
            "center_mean_lum_diff": round(metrics[2]["center_mean_lum"] - metrics[0]["center_mean_lum"], 3),
            "center_rb_diff": round(metrics[2]["center_rb"] - metrics[0]["center_rb"], 2),
        },
        "delta_baked_vs_cycles": {
            "mean_lum_diff": round(metrics[2]["mean_lum"] - metrics[1]["mean_lum"], 3),
            "center_mean_lum_diff": round(metrics[2]["center_mean_lum"] - metrics[1]["center_mean_lum"], 3),
        },
    }
    rep_path = out_path.with_suffix(".json")
    rep_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
