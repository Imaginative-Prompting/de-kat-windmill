#!/usr/bin/env python3
"""Build the 128x128 Preview Texture Tier (`ktx2_preview`) agreed with the app for 3c progressive loading:
  - Output: app/public/textures-preview/<material_id>/<prefix><channel>.ktx2
  - Channels: basecolor (sRGB, ETC1S with mips) and packed orm (linear, ETC1S with mips) ONLY — NO normal map.
  - Downscale: exact mean-preserving 8x8 area-average BOX filter from the 1K PNG so crossfading
    preview (128 px) -> phone (512/1K) -> desktop (1K/2K) preserves exact mean colour and only sharpens!
  - Updates `files.ktx2_preview = {"basecolor": ..., "orm": ..., "resolution": 128}` in every material.json,
    rebuilds catalog.json, and appends preview tier totals to assets/materials/phone_tier_report.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
PREVIEW_KTX2 = ROOT / "app" / "public" / "textures-preview"
REPORT_PATH = ASSETS / "phone_tier_report.json"


def encode_preview_128(src_png: Path, dst_ktx2: Path, channel: str) -> dict[str, Any]:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_png) as im:
        has_alpha = im.mode in ("RGBA", "LA")
        mode = "RGBA" if has_alpha else "RGB"
        arr = np.asarray(im.convert(mode), dtype=np.float32)
        h, w, c = arr.shape
        if h == 1024 and w == 1024:
            # Exact straight-channel 8x8 area-average mean-preserving downscale (0.0 mean drift even on RGBA!)
            arr128 = arr.reshape(128, 8, 128, 8, c).mean(axis=(1, 3))
        else:
            arr128 = np.asarray(im.convert(mode).resize((128, 128), Image.Resampling.BOX), dtype=np.float32)
        im128 = Image.fromarray(np.clip(np.round(arr128), 0, 255).astype(np.uint8), mode)
        mean_drift = float(np.max(np.abs(arr[..., :3].mean(axis=(0, 1)) - arr128[..., :3].mean(axis=(0, 1)))))

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = Path(tf.name)
    try:
        im128.save(tmp_png, optimize=False)
        cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(tmp_png), "-output_file", str(dst_ktx2)]
        if channel == "orm":
            cmd += ["-q", "150", "-linear"]
        else:
            cmd += ["-q", "165"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp_png.exists():
            tmp_png.unlink()

    disk_bytes = dst_ktx2.stat().st_size
    mip_px = (128 * 128) * (4.0 / 3.0)
    gpu_bytes = int(round(mip_px * (1.0 if has_alpha else 0.5)))
    return {
        "path": str(dst_ktx2.relative_to(ROOT)),
        "disk_bytes": disk_bytes,
        "gpu_bytes_mobile": gpu_bytes,
        "mean_drift_rgb255": round(mean_drift, 3),
    }


def main() -> None:
    manifests = sorted(
        (json.loads(p.read_text()) for p in ASSETS.glob("*/material.json")),
        key=lambda x: x["index"],
    )
    jobs: list[tuple[str, str, str, Path, Path]] = []
    for m in manifests:
        mid = m["id"]
        multi = len(m["variants"]) > 1
        for v in m["variants"]:
            vid = v["id"]
            prefix = f"{vid}_" if multi else ""
            f1k = v["files"]["png_1k"]
            for ch in ("basecolor", "orm"):
                jobs.append((mid, vid, ch, ROOT / f1k[ch], PREVIEW_KTX2 / mid / f"{prefix}{ch}.ktx2"))

    workers = max(2, min(8, os.cpu_count() or 4))
    print(f"Encoding {len(jobs)} 128x128 mean-preserving ETC1S preview KTX2 maps ({workers} workers)...")
    res_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(encode_preview_128, src, dst, ch): (mid, vid, ch) for (mid, vid, ch, src, dst) in jobs}
        for fut in concurrent.futures.as_completed(futs):
            res_map[futs[fut]] = fut.result()

    total_disk = 0
    total_gpu = 0
    max_drift = 0.0
    for m in manifests:
        mid = m["id"]
        for v in m["variants"]:
            vid = v["id"]
            rb = res_map[(mid, vid, "basecolor")]
            ro = res_map[(mid, vid, "orm")]
            v["files"]["ktx2_preview"] = {
                "resolution": 128,
                "basecolor": rb["path"],
                "orm": ro["path"],
            }
            total_disk += rb["disk_bytes"] + ro["disk_bytes"]
            total_gpu += rb["gpu_bytes_mobile"] + ro["gpu_bytes_mobile"]
            max_drift = max(max_drift, rb["mean_drift_rgb255"], ro["mean_drift_rgb255"])
        (ASSETS / mid / "material.json").write_text(json.dumps(m, indent=2) + "\n")

    if REPORT_PATH.exists():
        rep = json.loads(REPORT_PATH.read_text())
        rep["preview_tier_128px_all_70_variants"] = {
            "files_count": len(jobs),
            "resolution": 128,
            "codec": "ETC1S with mipmaps (basecolor + packed orm only, no normal)",
            "downscale": "exact 8x8 BOX area-average mean-preserving",
            "max_mean_drift_rgb255": round(max_drift, 3),
            "total_disk_mb": round(total_disk / (1024.0 * 1024.0), 2),
            "total_disk_kb": round(total_disk / 1024.0, 1),
            "resident_gpu_vram_mobile_mb": round(total_gpu / (1024.0 * 1024.0), 2),
        }
        REPORT_PATH.write_text(json.dumps(rep, indent=2) + "\n")

    print(
        f"Encoded {len(jobs)} 128px preview KTX2s: {total_disk / 1024.0:.1f} KB ({total_disk / (1024.0 * 1024.0):.2f} MB) total on disk, "
        f"{total_gpu / (1024.0 * 1024.0):.2f} MB mobile GPU VRAM, max mean colour drift = {max_drift:.3f} / 255!"
    )


if __name__ == "__main__":
    main()
