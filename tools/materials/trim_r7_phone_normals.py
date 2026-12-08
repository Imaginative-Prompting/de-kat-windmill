#!/usr/bin/env python3
"""Release 7 Step 2 — Trim the 5 oversized phone normal maps (~2.14 MB -> ~0.60 MB, saving ~1.54 MB)
to bring the whole-session phone texture set back under ~18.7 MB (giving tools/perf/budget.json's
fullDetailMB <= 20 MB comfortable headroom):

  - cap-brake-wheel/wallower-oak_normal.ktx2  (was 1024x1024, 578.6 KB -> 512x512, UASTC RDO 5.0)
  - drive-gear-cogs/normal.ktx2               (was 1024x1024, 527.8 KB -> 512x512, UASTC RDO 5.0)
  - cap-brake-wheel/rim-polished_normal.ktx2  (was 1024x1024, 476.0 KB -> 512x512, UASTC RDO 5.0)
  - runner-barrier-rope/rope_normal.ktx2      (was 512x512,  278.7 KB -> 512x512, UASTC RDO 5.0)
  - rope/indoor_normal.ktx2                   (was 512x512,  278.5 KB -> 512x512, UASTC RDO 5.0)

Uses conservative UASTC RDO lambda=5.0 + zstd level 18 (verified via side-by-side app close-ups
per the review's 1 Dec condition; pass --skip <key> to keep any original encode unchanged).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
PHONE = ROOT / "app" / "public" / "textures-phone"

TARGETS = [
    ("cap-brake-wheel", "wallower-oak", "wallower-oak_normal_1k.png", "wallower-oak_normal.ktx2"),
    ("drive-gear-cogs", "default", "normal_1k.png", "normal.ktx2"),
    ("cap-brake-wheel", "rim-polished", "rim-polished_normal_1k.png", "rim-polished_normal.ktx2"),
    ("runner-barrier-rope", "rope", "rope_normal_1k.png", "rope_normal.ktx2"),
    ("rope", "indoor", "indoor_normal_1k.png", "indoor_normal.ktx2"),
]


def downscale_normal_512(png_path: Path, out_tmp: Path) -> None:
    arr = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    if (h, w) == (1024, 1024):
        arr = arr.reshape(512, 2, 512, 2, 3).mean(axis=(1, 3))
    elif (h, w) != (512, 512):
        arr = np.asarray(Image.open(png_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    # Re-normalize tangent-space normal vectors after box downscale
    n = arr * 2.0 - 1.0
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    u8 = np.clip((n * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(u8, "RGB").save(out_tmp, optimize=False)


def encode_clean_phone_normal(src_png: Path, dst_ktx2: Path, rdo_l: float = 5.0) -> None:
    tmp = dst_ktx2.with_suffix(".tmp_r7n.png")
    downscale_normal_512(src_png, tmp)
    try:
        cmd = [
            "basisu", "-ktx2", "-mipmap",
            "-file", str(tmp), "-output_file", str(dst_ktx2),
            "-uastc", "-uastc_level", "2",
            "-uastc_rdo_l", str(rdo_l),
            "-uastc_rdo_d", "65536",
            "-uastc_rdo_b", "2.0",
            "-uastc_rdo_s", "16.0",
            "-ktx2_zstandard_level", "18",
            "-linear",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp.exists():
            tmp.unlink()


def update_metadata(applied_keys: set[tuple[str, str]]) -> None:
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    cat_by_id = {m["id"]: m for m in cat["materials"]}
    for mid, vid in applied_keys:
        mp = ASSETS / mid / "material.json"
        mj = json.loads(mp.read_text())
        for v in mj.get("variants", []):
            if v["id"] == vid and "ktx2_phone" in v.get("files", {}):
                v["files"]["ktx2_phone"]["normal_resolution"] = 512
        mp.write_text(json.dumps(mj, indent=2) + "\n")
        if mid in cat_by_id:
            for v in cat_by_id[mid].get("variants", []):
                if v["id"] == vid:
                    if "ktx2_phone" in v.get("files", {}):
                        v["files"]["ktx2_phone"]["normal_resolution"] = 512
                    if "ktx2_phone" in v:
                        v["ktx2_phone"]["normal_resolution"] = 512
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup-dir", type=Path, default=Path("/tmp/r7_phone_norm_orig"))
    ap.add_argument("--rdo", type=float, default=5.0)
    ap.add_argument("--skip", action="append", default=[], help="Skip <mat>/<var> (keep original)")
    ap.add_argument("--restore", action="append", default=[], help="Restore <mat>/<var> from backup")
    args = ap.parse_args()

    skip_set = set(args.skip)
    restore_set = set(args.restore)
    args.backup_dir.mkdir(parents=True, exist_ok=True)

    saved_bytes = 0
    applied: set[tuple[str, str]] = set()
    for mid, vid, png_name, ktx_name in TARGETS:
        key = f"{mid}/{vid}"
        dst = PHONE / mid / ktx_name
        bk = args.backup_dir / f"{mid}__{ktx_name}"
        if key in restore_set:
            if bk.exists():
                shutil.copy2(bk, dst)
                print(f"  [restored] {key:36s} {dst.stat().st_size/1024:6.1f} KB")
            continue
        if key in skip_set:
            print(f"  [skipped]  {key:36s} {dst.stat().st_size/1024:6.1f} KB")
            continue
        if not bk.exists():
            shutil.copy2(dst, bk)
        before = dst.stat().st_size
        encode_clean_phone_normal(ASSETS / mid / png_name, dst, rdo_l=args.rdo)
        after = dst.stat().st_size
        saved_bytes += (before - after)
        applied.add((mid, vid))
        print(f"  [trimmed]  {key:36s} {before/1024:6.1f} KB -> {after/1024:6.1f} KB (-{(before-after)/1024:5.1f} KB)")

    if applied:
        update_metadata(applied)
    print(f"Total phone normal savings: {saved_bytes/1024/1024:.2f} MB ({saved_bytes/1024:.0f} KB)")


if __name__ == "__main__":
    main()
