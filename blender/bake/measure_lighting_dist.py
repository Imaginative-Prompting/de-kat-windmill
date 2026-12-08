#!/usr/bin/env python3
"""Measure luminance distribution (p10/p50/p90, clip%, regional pools vs shadowed timber)
comparing reference frames against app renders for WP-22 lighting calibration.

Usage:
  python3 blender/bake/measure_lighting_dist.py --proof-dir review/bake/proof_df1c401_v2 --out-json local/bake/dist_before_r1.json
  python3 blender/bake/measure_lighting_dist.py --proof-dir review/bake/proof_r2 --before-json local/bake/dist_before_r1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]

AREAS = [
    (
        "runners-n",
        "2036-f57",
        "local/projection/2036/frame-00057.png",
        {
            "chalk_floor_fg": (0.10, 0.80, 0.65, 0.98),
            "runner_face_mid": (0.25, 0.22, 0.48, 0.56),
            "curb_pedestal": (0.30, 0.62, 0.60, 0.82),
            "plaque_right": (0.78, 0.48, 0.96, 0.80),
            "bg_timber_left_top": (0.02, 0.02, 0.22, 0.35),
            "bg_timber_right_top": (0.68, 0.02, 0.88, 0.30),
        },
    ),
    (
        "drive-floor",
        "2037",
        "local/material-refs/ref_2037_drive.png",
        {
            "warm_lantern_pool_ctr": (0.34, 0.40, 0.56, 0.65),
            "upper_timber_shadow": (0.02, 0.02, 0.25, 0.25),
            "right_wall_shadow": (0.75, 0.48, 0.96, 0.78),
            "right_window_rim": (0.88, 0.25, 1.00, 0.48),
            "fg_cam_wheel": (0.05, 0.62, 0.42, 0.98),
            "upper_stone_wheel": (0.45, 0.08, 0.90, 0.35),
        },
    ),
    (
        "ground-floor-rest",
        "2053",
        "local/material-refs/ref_2053_kapperij.png",
        {
            "win_wall_jambs": (0.22, 0.20, 0.34, 0.65),
            "bright_floor_pool": (0.40, 0.75, 0.62, 0.98),
            "back_corner_timber": (0.38, 0.15, 0.58, 0.50),
            "chopping_frame_top": (0.62, 0.05, 0.96, 0.38),
            "tub_rim_inside": (0.70, 0.72, 0.98, 0.98),
        },
    ),
    (
        "stage-exterior",
        "2065",
        "data/capture-2026-11-30/IMG_2065.jpeg",
        {
            "sky_upper": (0.45, 0.05, 0.95, 0.35),
            "mill_bbox": (0.20, 0.15, 0.76, 0.80),
            "under_stage_eaves": (0.28, 0.50, 0.60, 0.66),
            "shed_black_wall": (0.45, 0.58, 0.68, 0.75),
            "thatch_body": (0.32, 0.34, 0.48, 0.54),
            "water_left": (0.02, 0.78, 0.30, 0.96),
        },
    ),
]


def measure_image(img_path: Path, regions: dict[str, tuple[float, float, float, float]], resize_to: tuple[int, int] | None = None) -> dict:
    im = Image.open(img_path).convert("RGB")
    if resize_to is not None and im.size != resize_to:
        im = im.resize(resize_to, Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    Y = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) * 255.0
    p10, p25, p50, p75, p90, p99 = [float(x) for x in np.percentile(Y, [10, 25, 50, 75, 90, 99])]
    clip_pct = float(np.mean(np.max(arr, axis=-1) >= 0.992) * 100.0)

    H, W = Y.shape
    bh, bw = H // 12, W // 12
    blocks = Y[: bh * 12, : bw * 12].reshape(12, bh, 12, bw).mean(axis=(1, 3))
    blk_p10, blk_p90 = [float(x) for x in np.percentile(blocks, [10, 90])]

    hi = arr[Y >= p75]
    lo = arr[Y <= p25]

    reg_out = {}
    for rname, (x0, y0, x1, y1) in regions.items():
        r = arr[int(y0 * H) : int(y1 * H), int(x0 * W) : int(x1 * W)]
        ry = Y[int(y0 * H) : int(y1 * H), int(x0 * W) : int(x1 * W)]
        rgb = r.mean(axis=(0, 1))
        reg_out[rname] = {
            "p10": round(float(np.percentile(ry, 10)), 1),
            "p50": round(float(np.percentile(ry, 50)), 1),
            "p90": round(float(np.percentile(ry, 90)), 1),
            "mean": round(float(ry.mean()), 1),
            "rb": round(float(rgb[0] / max(float(rgb[2]), 1e-4)), 2),
        }

    return {
        "p10": round(p10, 1),
        "p25": round(p25, 1),
        "p50": round(p50, 1),
        "p75": round(p75, 1),
        "p90": round(p90, 1),
        "p99": round(p99, 1),
        "mean": round(float(Y.mean()), 1),
        "std": round(float(Y.std()), 1),
        "p90_minus_p10": round(p90 - p10, 1),
        "p90_over_p10": round(p90 / max(p10, 1.0), 2),
        "blk_p10": round(blk_p10, 1),
        "blk_p90": round(blk_p90, 1),
        "blk_ratio": round(blk_p90 / max(blk_p10, 1.0), 2),
        "clip_pct": round(clip_pct, 2),
        "hi_rb": round(float(hi[:, 0].mean() / max(float(hi[:, 2].mean()), 1e-4)), 2),
        "lo_rb": round(float(lo[:, 0].mean() / max(float(lo[:, 2].mean()), 1e-4)), 2),
        "regions": reg_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proof-dir", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--before-json", default="")
    ap.add_argument("--area", default="", help="Optional single area id to inspect")
    args = ap.parse_args()

    pdir = Path(args.proof_dir)
    before = json.loads(Path(args.before_json).read_text()) if args.before_json else None
    results = {}

    for area_id, shot_id, ref_rel, regions in AREAS:
        if args.area and args.area != area_id:
            continue
        app_path = pdir / f"{shot_id}-app.png"
        if not app_path.exists():
            print(f"[skip] missing {app_path}")
            continue
        app_sz = Image.open(app_path).size
        his = measure_image(REPO_ROOT / ref_rel, regions, resize_to=app_sz)
        app = measure_image(app_path, regions)
        results[area_id] = {"shot": shot_id, "his": his, "app": app}

        print(f"\n=== {area_id} ({shot_id}) ===")
        rows = [("HIS   ", his)]
        if before and area_id in before:
            rows.append(("BEFORE", before[area_id]["app"]))
            rows.append(("AFTER ", app))
        else:
            rows.append(("APP   ", app))
        for tag, s in rows:
            print(
                f"  {tag}: p10={s['p10']:5.1f}  p50={s['p50']:5.1f}  p90={s['p90']:5.1f}  p99={s['p99']:5.1f}"
                f" | span={s['p90_minus_p10']:5.1f} ({s['p90_over_p10']:4.2f}x) | blk={s['blk_p10']:4.1f}/{s['blk_p90']:5.1f} ({s['blk_ratio']:4.2f}x)"
                f" | clip={s['clip_pct']:4.2f}% | hiR/B={s['hi_rb']:.2f}"
            )
        print("  Regions (p50, R/B):")
        for rname in regions:
            rh = his["regions"][rname]
            ra = app["regions"][rname]
            if before and area_id in before and rname in before[area_id]["app"]["regions"]:
                rb = before[area_id]["app"]["regions"][rname]
                print(
                    f"    {rname:22s}: HIS={rh['p50']:5.1f} (R/B {rh['rb']:.2f})"
                    f" | BEFORE={rb['p50']:5.1f} ({rb['rb']:.2f})"
                    f" | AFTER={ra['p50']:5.1f} ({ra['rb']:.2f}) [err {ra['p50']-rh['p50']:+5.1f}]"
                )
            else:
                print(
                    f"    {rname:22s}: HIS={rh['p50']:5.1f} (R/B {rh['rb']:.2f})"
                    f" | APP={ra['p50']:5.1f} ({ra['rb']:.2f}) [err {ra['p50']-rh['p50']:+5.1f}]"
                )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nWrote {out_p}")


if __name__ == "__main__":
    main()
