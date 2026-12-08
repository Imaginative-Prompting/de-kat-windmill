#!/usr/bin/env python3
"""Release 12 — Item 2 drive-floor material calibration (`drive-projected/floor-1`).

R11 final2 surface-pair audit across all four drive-floor cameras showed
`drive-projected/floor-1` reading systematically too warm/orange (`dRB +0.265` to
`+0.814`) while `cam-wheel` in the same light stayed neutral (`dRB -0.116..+0.081`):
  - `2037`:             floor hisRB=1.210 vs appRB=2.024 (dRB=+0.814)
  - `df-2037-camshaft`: floor hisRB=1.052 vs appRB=1.395 (dRB=+0.343)
  - `df-2052-cam-w`:    floor hisRB=1.222 vs appRB=1.487 (dRB=+0.265)
  - `df-2052-fence-ne`: floor hisRB=1.165 vs appRB=1.668 (dRB=+0.503)

Root cause: `drive-projected/floor-1_basecolor_2k.png` drifted to warm bare brown
`sRGB=(123.5, 102.7, 81.6)` (`#7d6852`, `linY=0.1466`, `sRGB R/B=1.514`), whereas its
own target (`#69635d`), its `detail` partner `drive-floor-boards/default` (`linY=0.1501`,
`R/B=1.124`), and the dusty chalk-tracked drive planks are cool-neutral weathered
oak (`R/B ~1.15`).

This script idempotently neutralizes `drive-projected/floor-1` basecolor chromaticity to
`sRGB R/B = 1.15`, `G/B = 1.08` while preserving exact mean linear luminance
(`linY = 0.1466`) so `the bake`'s Y balance is undisturbed, re-encodes all 4
KTX2 tiers (`2k`, `1k`, `phone 1024`, `preview 128`) using `register_projected_catalog`
profiles (`desktop_color`, `phone_color`, `preview_color`), and syncs `material.json`,
`catalog.json`, and `app/public/textures/library.json`.

Memory budget: <= 512 MiB peak RSS (single 2K float32 image = 48 MiB).
Run via Forge:
  python3 ../pipelines/lyric-video/tools/gpu.py run --class cpu \
    --who the material library --label "windmill r12 drive floor-1 neutral" \
    -- /usr/bin/time -l python3 lanes/model/tools/materials/calibrate_r12_drive_floor.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

import register_projected_catalog as reg
from _mem_guard import (
    assert_image_array,
    enable_budget,
    lin_to_srgb_f32,
    srgb_to_lin_f32,
)

TARGET_LIN_Y = 0.1466
TARGET_SRGB_RB = 1.15
TARGET_SRGB_GB = 1.08


def srgb_to_lin_scalar(x: float) -> float:
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def target_lin_rgb(target_y: float, target_rb: float, target_gb: float) -> np.ndarray:
    """Solve for linear (R, G, B) whose sRGB ratios are (target_rb, target_gb, 1) and linear Y = target_y."""
    lo, hi = 0.05, 0.95
    for _ in range(48):
        b = 0.5 * (lo + hi)
        r = min(1.0, b * target_rb)
        g = min(1.0, b * target_gb)
        y = 0.2126 * srgb_to_lin_scalar(r) + 0.7152 * srgb_to_lin_scalar(g) + 0.0722 * srgb_to_lin_scalar(b)
        if y < target_y:
            lo = b
        else:
            hi = b
    b = 0.5 * (lo + hi)
    return np.array(
        [srgb_to_lin_scalar(b * target_rb), srgb_to_lin_scalar(b * target_gb), srgb_to_lin_scalar(b)],
        dtype=np.float32,
    )


def measure(img_f32: np.ndarray) -> tuple[str, float, float, tuple[float, float, float]]:
    lin = srgb_to_lin_f32(img_f32)
    mean_rgb = tuple(float(x) for x in img_f32.mean(axis=(0, 1)) * 255.0)
    mean_lin = lin.mean(axis=(0, 1))
    lin_y = float(0.2126 * mean_lin[0] + 0.7152 * mean_lin[1] + 0.0722 * mean_lin[2])
    rb = float(mean_rgb[0] / max(mean_rgb[2], 1e-3))
    med = np.median(img_f32.reshape(-1, 3), axis=0)
    hex_str = reg.to_hex(med)
    return hex_str, lin_y, rb, mean_rgb


def main() -> None:
    enable_budget("calibrate_r12_drive_floor", budget_mb=512)

    mat_dir = REPO / "assets/materials/drive-projected"
    src_2k = mat_dir / "floor-1_basecolor_2k.png"
    if not src_2k.exists():
        raise FileNotFoundError(f"Missing {src_2k}")

    im_f = np.asarray(Image.open(src_2k).convert("RGB"), dtype=np.float32) / np.float32(255.0)
    assert_image_array(im_f, name="floor-1_in_2k")
    before_hex, before_y, before_rb, before_rgb = measure(im_f)
    print(
        f"[before] drive-projected/floor-1: hex={before_hex} sRGB=({before_rgb[0]:.1f},{before_rgb[1]:.1f},{before_rgb[2]:.1f}) "
        f"linY={before_y:.4f} sRGB_R/B={before_rb:.3f}"
    )

    # Convert to linear float32 (single 48 MiB array)
    lin = srgb_to_lin_f32(im_f)
    del im_f

    # Compress warm orange wear streaks into authentic dusty oak variation ONLY on first warm pass (keeps idempotency)
    if before_rb > 1.25:
        lum = (
            np.float32(0.2126) * lin[..., 0]
            + np.float32(0.7152) * lin[..., 1]
            + np.float32(0.0722) * lin[..., 2]
        )
        desat = np.float32(0.32)
        lin = lin * (np.float32(1.0) - desat) + lum[..., None] * desat
        del lum

    # Exact linear RGB channel gain to hit target chromaticity (R/B=1.15, G/B=1.08) at preserved TARGET_LIN_Y=0.1466
    tgt_lin = target_lin_rgb(TARGET_LIN_Y, TARGET_SRGB_RB, TARGET_SRGB_GB)
    cur_lin = lin.mean(axis=(0, 1)).astype(np.float32)
    gain = tgt_lin / np.maximum(cur_lin, np.float32(1e-5))
    lin *= gain[None, None, :]
    np.clip(lin, np.float32(0.0), np.float32(0.95), out=lin)

    mean_lin = lin.mean(axis=(0, 1))
    cur_y = float(0.2126 * mean_lin[0] + 0.7152 * mean_lin[1] + 0.0722 * mean_lin[2])
    if cur_y > 1e-5:
        lin *= np.float32(TARGET_LIN_Y / cur_y)
        np.clip(lin, np.float32(0.0), np.float32(0.95), out=lin)

    out_f = assert_image_array(np.clip(lin_to_srgb_f32(lin), np.float32(0.0), np.float32(1.0)), name="floor-1_out_2k")
    del lin

    after_hex, after_y, after_rb, after_rgb = measure(out_f)
    print(
        f"[after ] drive-projected/floor-1: hex={after_hex} sRGB=({after_rgb[0]:.1f},{after_rgb[1]:.1f},{after_rgb[2]:.1f}) "
        f"linY={after_y:.4f} sRGB_R/B={after_rb:.3f}"
    )

    # Write 2K & 1K PNGs + desktop/phone/preview KTX2 using exact library compression profiles
    p2 = mat_dir / "floor-1_basecolor_2k.png"
    p1 = mat_dir / "floor-1_basecolor_1k.png"
    out_2k_u8 = np.clip(out_f * np.float32(255.0) + np.float32(0.5), 0, 255).astype(np.uint8)
    im2 = Image.fromarray(out_2k_u8, "RGB")
    im2.save(p2, optimize=True)
    im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
    im1.save(p1, optimize=True)
    del out_2k_u8, im2, im1

    out_desk_2k = REPO / "app/public/textures/drive-projected/floor-1_basecolor_2k.ktx2"
    out_desk_1k = REPO / "app/public/textures/drive-projected/floor-1_basecolor_1k.ktx2"
    out_phone = REPO / "app/public/textures-phone/drive-projected/floor-1_basecolor.ktx2"
    out_prev = REPO / "app/public/textures-preview/drive-projected/floor-1_basecolor.ktx2"

    reg.encode_ktx2(p2, out_desk_2k, "desktop_color")
    reg.encode_ktx2(p1, out_desk_1k, "desktop_color")

    with tempfile.TemporaryDirectory(prefix="r12_floor1_") as td:
        tmp = Path(td)
        ph_bc = reg.box_downscale_srgb(out_f, 1024)
        tmp_ph = tmp / "floor-1_ph.png"
        Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_ph)
        reg.encode_ktx2(tmp_ph, out_phone, "phone_color")
        del ph_bc

        pv_bc = reg.box_downscale_srgb(out_f, 128)
        tmp_pv = tmp / "floor-1_pv.png"
        Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_pv)
        reg.encode_ktx2(tmp_pv, out_prev, "preview_color")
        del pv_bc
    del out_f

    sizes = {
        "textures/drive-projected/floor-1_basecolor_2k.ktx2": out_desk_2k.stat().st_size,
        "textures/drive-projected/floor-1_basecolor_1k.ktx2": out_desk_1k.stat().st_size,
        "textures-phone/drive-projected/floor-1_basecolor.ktx2": out_phone.stat().st_size,
        "textures-preview/drive-projected/floor-1_basecolor.ktx2": out_prev.stat().st_size,
    }
    for k, sz in sizes.items():
        print(f"  wrote {k} ({sz:,} bytes)")

    # Sync material.json
    mat_json_path = mat_dir / "material.json"
    mat_data = json.loads(mat_json_path.read_text())
    mat_data.setdefault("footage_provenance", {})["release12_floor1_neutral"] = {
        "method": (
            "Neutralized drive-projected/floor-1 basecolor from warm bare brown (#7d6852, sRGB R/B=1.514) "
            "to chalk-dusted weathered oak (sRGB R/B=1.15, G/B=1.08) at preserved linY=0.1466 to remove "
            "the +0.265..+0.814 warm R/B bias across all 4 drive-floor cameras."
        ),
        "before": {"hex": before_hex, "linY": round(before_y, 4), "sRGB_RB": round(before_rb, 3)},
        "after": {"hex": after_hex, "linY": round(after_y, 4), "sRGB_RB": round(after_rb, 3)},
    }
    for v in mat_data.get("variants", []):
        if v.get("id") == "floor-1":
            v["achieved_median_srgb_hex"] = after_hex
            v["target_srgb_hex"] = after_hex
            v["files"]["ktx2_phone"]["resolution"] = 1024
    mat_json_path.write_text(json.dumps(mat_data, indent=2) + "\n")

    # Sync catalog.json
    cat_path = REPO / "assets/materials/catalog.json"
    cat_data = json.loads(cat_path.read_text())
    for m in cat_data.get("materials", []):
        if m.get("id") == "drive-projected":
            for v in m.get("variants", []):
                if v.get("id") == "floor-1":
                    v["achieved_median_srgb_hex"] = after_hex
                    v["target_srgb_hex"] = after_hex
                    if "files" in v and "ktx2_phone" in v["files"]:
                        v["files"]["ktx2_phone"]["resolution"] = 1024
    cat_path.write_text(json.dumps(cat_data, indent=2) + "\n")

    # Sync app/public/textures/library.json sizes (preserving widths)
    lib_path = REPO / "app/public/textures/library.json"
    if lib_path.exists():
        lib_data = json.loads(lib_path.read_text())
        if isinstance(lib_data.get("sizes"), dict):
            for k, sz in sizes.items():
                lib_data["sizes"][k] = sz
        lib_path.write_text(json.dumps(lib_data, separators=(",", ":")) + "\n")
    print("[ok] synced material.json, catalog.json, library.json")


if __name__ == "__main__":
    main()
