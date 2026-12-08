#!/usr/bin/env python3
"""Reusable locked-focal pycolmap SfM runner for video camera-anchor solving.

Extracts key timestamps + dense bridge frames from any variable-frame-rate clip,
runs SIFT feature extraction with locked SIMPLE_PINHOLE intrinsics (from the clip's
measured focal length f_mm), runs sequential + loop-closure matching, and maps
sub-pixel (<1 px) rigid SfM blocks for Sim(3) registration against settled 3D geometry.

One-command usage:
  local/venv/bin/python blender/bake/run_audit_sfm.py \\
    --clip data/capture-2026-11-30/IMG_2053.mov \\
    --f-mm 15.65625 \\
    --out local/bake/audit_2053/sfm \\
    --anchors 11.0,11.5,16.5,27.0,34.75,54.5,67.1,88.75,97.5
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import shutil
import subprocess
import time

import pycolmap


def probe_duration_s(clip: pathlib.Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(clip),
        ],
        text=True,
    ).strip()
    return float(out)


def build_schedule(
    duration_s: float,
    step_s: float,
    audit_step_s: float,
    anchor_times: list[float],
    dense_ranges: list[tuple[float, float]],
) -> list[tuple[float, str]]:
    """Build deduplicated sorted list of (time_s, tag) on a 0.05s grid."""
    items: dict[int, tuple[float, str]] = {}

    def add(t: float, tag: str, priority: bool = False) -> None:
        if t < 0.0 or t > duration_s - 0.05:
            return
        key = int(round(t * 20))
        if key not in items or priority:
            items[key] = (round(t, 2), tag)

    t = 0.0
    while t <= duration_s - 0.05:
        add(t, "b", priority=False)
        t += step_s

    for lo, hi in dense_ranges:
        t = lo
        while t <= hi + 1e-6:
            add(t, "b", priority=False)
            t += step_s * 0.5

    if audit_step_s > 0:
        t = 0.0
        while t <= duration_s - 0.05:
            add(t, "a", priority=True)
            t += audit_step_s

    for ts in anchor_times:
        add(ts, "k", priority=True)

    return sorted(items.values(), key=lambda x: x[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked-focal pycolmap SfM runner for audit anchors.")
    ap.add_argument("--clip", required=True, help="Input video file (.mov/.mp4)")
    ap.add_argument("--f-mm", type=float, required=True, help="Measured horizontal 36mm-equiv focal length (mm)")
    ap.add_argument("--out", required=True, help="Output directory (creates images/, database.db, sparse/)")
    ap.add_argument("--width", type=int, default=1920, help="SfM image width (height scaled preserving aspect)")
    ap.add_argument("--height", type=int, default=1080, help="SfM image height")
    ap.add_argument("--step-s", type=float, default=0.5, help="Bridge frame step in seconds")
    ap.add_argument("--audit-step-s", type=float, default=2.0, help="Audit keyframe step in seconds")
    ap.add_argument("--anchors", default="", help="Comma-separated exact anchor timestamps in seconds")
    ap.add_argument("--dense-ranges", default="", help="Optional comma-separated lo-hi ranges for 2x denser bridges")
    ap.add_argument("--seq-overlap", type=int, default=24, help="Sequential matcher frame overlap")
    ap.add_argument("--resume-map", action="store_true", help="Reuse existing database.db and re-run loop match + mapping")
    args = ap.parse_args()

    clip = pathlib.Path(args.clip).resolve()
    out = pathlib.Path(args.out).resolve()
    img_dir = out / "images"
    sparse_dir = out / "sparse"
    db_path = out / "database.db"

    duration_s = probe_duration_s(clip)
    anchors = [float(x) for x in args.anchors.split(",") if x.strip()]
    dense_ranges: list[tuple[float, float]] = []
    for seg in args.dense_ranges.split(","):
        if "-" in seg:
            a, b = seg.split("-", 1)
            dense_ranges.append((float(a), float(b)))

    schedule = build_schedule(duration_s, args.step_s, args.audit_step_s, anchors, dense_ranges)
    fx = args.f_mm * args.width / 36.0

    t0 = time.time()
    if not args.resume_map:
        if out.exists():
            shutil.rmtree(out)
        img_dir.mkdir(parents=True)
        sparse_dir.mkdir(parents=True)

        print(f"[sfm] Extracting {len(schedule)} frames ({args.width}x{args.height}) from {clip.name} ({duration_s:.1f}s) ...")

        def grab(item: tuple[int, tuple[float, str]]) -> tuple[float, str, str]:
            idx, (ts, tag) = item
            fname = f"f{idx:04d}_{tag}_t{ts:06.2f}.jpg"
            fp = img_dir / fname
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{ts:.2f}", "-i", str(clip),
                    "-frames:v", "1", "-vf", f"scale={args.width}:{args.height}", "-q:v", "2", str(fp),
                ],
                check=True,
            )
            return ts, tag, fname

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            extracted = list(ex.map(grab, enumerate(schedule)))
        print(f"[sfm] Extracted {len(extracted)} frames in {time.time() - t0:.1f}s")

        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "SIMPLE_PINHOLE"
        reader.camera_params = f"{fx:.4f},{args.width / 2.0:.1f},{args.height / 2.0:.1f}"
        pycolmap.extract_features(
            str(db_path),
            str(img_dir),
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader,
            device=pycolmap.Device.cpu,
        )

        seq_opts = pycolmap.SequentialPairingOptions()
        seq_opts.overlap = args.seq_overlap
        seq_opts.quadratic_overlap = True
        pycolmap.match_sequential(str(db_path), pairing_options=seq_opts, device=pycolmap.Device.cpu)
    else:
        extracted = [(ts, tag, f"f{idx:04d}_{tag}_t{ts:06.2f}.jpg") for idx, (ts, tag) in enumerate(schedule)]
        if sparse_dir.exists():
            shutil.rmtree(sparse_dir)
        sparse_dir.mkdir(parents=True)

    # Loop-closure matching among all audit & anchor keyframes
    key_files = [fname for (_, tag, fname) in extracted if tag in ("a", "k")]
    pairs_file = out / "loop_pairs.txt"
    with open(pairs_file, "w") as pf:
        for i in range(len(key_files)):
            for j in range(i + 1, len(key_files)):
                pf.write(f"{key_files[i]} {key_files[j]}\n")
    imp_opts = pycolmap.ImportedPairingOptions()
    imp_opts.match_list_path = str(pairs_file)
    pycolmap.match_image_pairs(str(db_path), pairing_options=imp_opts, device=pycolmap.Device.cpu)

    map_opts = pycolmap.IncrementalPipelineOptions()
    map_opts.ba_refine_focal_length = False
    map_opts.ba_refine_principal_point = False
    map_opts.ba_refine_extra_params = False
    recs = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(sparse_dir), options=map_opts)

    summary = {"clip": clip.name, "f_mm": args.f_mm, "fx_px": round(fx, 3), "total_frames": len(extracted), "models": []}
    for mid, rec in sorted(recs.items(), key=lambda kv: -kv[1].num_reg_images()):
        reg_names = sorted(im.name for im in rec.images.values() if im.has_pose)
        reg_ts = [float(nm.split("_t")[1].removesuffix(".jpg")) for nm in reg_names]
        audit_ts = [float(nm.split("_t")[1].removesuffix(".jpg")) for nm in reg_names if "_a_t" in nm]
        anchor_ts = [float(nm.split("_t")[1].removesuffix(".jpg")) for nm in reg_names if "_k_t" in nm]
        info = {
            "id": int(mid),
            "registered": int(rec.num_reg_images()),
            "points3D": int(rec.num_points3D()),
            "mean_reproj_px": round(float(rec.compute_mean_reprojection_error()), 3),
            "t_range": [min(reg_ts), max(reg_ts)],
            "n_audit": len(audit_ts),
            "anchors": anchor_ts,
        }
        summary["models"].append(info)
        print(
            f"  model {mid}: {info['registered']:3d} imgs | {info['points3D']:5d} pts | "
            f"reproj={info['mean_reproj_px']:.3f}px | t={info['t_range']} | anchors={info['anchors']}"
        )

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[sfm] Done in {time.time() - t0:.1f}s -> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
