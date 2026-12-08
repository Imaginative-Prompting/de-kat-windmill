#!/usr/bin/env python3
"""6x6 grid luminance & R/B comparison (source frame vs APP render) for WP-22 lighting calibration.

Prints per-cell luminance (sRGB 0-255), relative error % (target: within +/-15%),
R/B ratio diff, full-frame p10/p50/p90, and clip% (target: <= the footage's + 0.5%).

Usage:
  python3 blender/bake/grid_diff.py --proof-dir review/bake/proof_r2_v3 --areas runners-n ground-floor-rest --out-json local/bake/grid_before_04a190a.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]

SHOTS = {
    "runners-n": ("2036-f57", "local/projection/2036/frame-00057.png"),
    "drive-floor": ("2037", "local/material-refs/ref_2037_drive.png"),
    "ground-floor-rest": ("2053", "local/material-refs/ref_2053_kapperij.png"),
    "stage-exterior": ("2065", "data/capture-2026-11-30/IMG_2065.jpeg"),
}


def compute_grid(img_path: Path, grid: int = 6, resize_to: tuple[int, int] | None = None) -> dict:
    im = Image.open(img_path).convert("RGB")
    if resize_to is not None and im.size != resize_to:
        im = im.resize(resize_to, Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    Y = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) * 255.0
    p10, p50, p90, p99 = [float(x) for x in np.percentile(Y, [10, 50, 90, 99])]
    clip_pct = float(np.mean(np.max(arr, axis=-1) >= 0.992) * 100.0)

    H, W = Y.shape
    ch, cw = H // grid, W // grid
    lum = np.zeros((grid, grid), dtype=np.float64)
    rb = np.zeros((grid, grid), dtype=np.float64)
    for r in range(grid):
        for c in range(grid):
            sub_y = Y[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            sub_rgb = arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            lum[r, c] = float(sub_y.mean())
            rgb_m = sub_rgb.mean(axis=(0, 1))
            rb[r, c] = float(rgb_m[0] / max(float(rgb_m[2]), 1e-3))

    return {
        "p10": round(p10, 1),
        "p50": round(p50, 1),
        "p90": round(p90, 1),
        "p99": round(p99, 1),
        "clip_pct": round(clip_pct, 2),
        "lum": np.round(lum, 1).tolist(),
        "rb": np.round(rb, 2).tolist(),
    }


def summarize_diff(his: dict, app: dict) -> dict:
    hl = np.array(his["lum"], dtype=np.float64)
    al = np.array(app["lum"], dtype=np.float64)
    hr = np.array(his["rb"], dtype=np.float64)
    ar = np.array(app["rb"], dtype=np.float64)
    pct_err = (al - hl) / np.maximum(hl, 1.0) * 100.0
    rb_err = ar - hr
    within_15 = int(np.sum(np.abs(pct_err) <= 15.0))
    total = int(pct_err.size)
    return {
        "pct_err": np.round(pct_err, 1).tolist(),
        "rb_err": np.round(rb_err, 2).tolist(),
        "within_15_count": within_15,
        "total_cells": total,
        "mean_abs_pct": round(float(np.mean(np.abs(pct_err))), 1),
        "median_abs_pct": round(float(np.median(np.abs(pct_err))), 1),
        "max_abs_pct": round(float(np.max(np.abs(pct_err))), 1),
        "rms_lum": round(float(np.sqrt(np.mean((al - hl) ** 2))), 1),
        "mean_abs_rb_err": round(float(np.mean(np.abs(rb_err))), 2),
        "clip_excess_pct": round(float(app["clip_pct"] - his["clip_pct"]), 2),
    }


def print_report(area: str, shot: str, his: dict, app: dict, diff: dict, label: str = "APP") -> None:
    print(f"\n================ {area} ({shot}) [{label}] ================")
    print(
        f"  REF : p10={his['p10']:5.1f}  p50={his['p50']:5.1f}  p90={his['p90']:5.1f}  clip={his['clip_pct']:4.2f}%"
    )
    print(
        f"  {label:4s}: p10={app['p10']:5.1f}  p50={app['p50']:5.1f}  p90={app['p90']:5.1f}  clip={app['clip_pct']:4.2f}%"
        f" (excess {diff['clip_excess_pct']:+.2f}%, target <= +0.50%)"
    )
    print(
        f"  6x6 : {diff['within_15_count']}/{diff['total_cells']} cells within +/-15%"
        f" | mean|err|={diff['mean_abs_pct']:.1f}%  med|err|={diff['median_abs_pct']:.1f}%  max|err|={diff['max_abs_pct']:.1f}%"
        f" | RMS_lum={diff['rms_lum']:.1f}  mean|dRB|={diff['mean_abs_rb_err']:.2f}"
    )
    print("  Luminance diff % (APP vs REF, the source frame) [6x6]:")
    pe = diff["pct_err"]
    hl = his["lum"]
    al = app["lum"]
    for r in range(len(pe)):
        row_s = "  ".join(f"{pe[r][c]:+5.0f}%({al[r][c]:3.0f}/{hl[r][c]:3.0f})" for c in range(len(pe[r])))
        print(f"    r{r}: {row_s}")
    print("  R/B diff (APP - REF) [6x6]:")
    re_ = diff["rb_err"]
    for r in range(len(re_)):
        row_s = "  ".join(f"{re_[r][c]:+5.2f}({app['rb'][r][c]:4.2f}/{his['rb'][r][c]:4.2f})" for c in range(len(re_[r])))
        print(f"    r{r}: {row_s}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proof-dir", required=True)
    ap.add_argument("--areas", nargs="+", default=["runners-n", "drive-floor", "ground-floor-rest", "stage-exterior"])
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    pdir = Path(args.proof_dir)
    out = {}
    for area in args.areas:
        shot, ref_rel = SHOTS[area]
        app_p = pdir / f"{shot}-app.png"
        if not app_p.exists():
            print(f"[skip] missing {app_p}")
            continue
        app_sz = Image.open(app_p).size
        his = compute_grid(REPO_ROOT / ref_rel, grid=args.grid, resize_to=app_sz)
        app = compute_grid(app_p, grid=args.grid)
        diff = summarize_diff(his, app)
        print_report(area, shot, his, app, diff)
        out[area] = {"shot": shot, "his": his, "app": app, "diff": diff}

    if args.out_json:
        op = Path(args.out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nWrote {op}")


if __name__ == "__main__":
    main()
