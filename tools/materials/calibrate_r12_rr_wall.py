#!/usr/bin/env python3
"""Release 12 — Neutralize Red Room exterior timber wall (`red-room-pigment/stain-overlay`).

In `gf-2053-rr-corridor` (`5b43f73` named regions), adjacent `curb` (+3%) and `floor` (-1%)
pass under `runners-n` lighting, while `rr-wall` (`red-room-pigment/stain-overlay`, 280,792 px)
failed at `+41% Y` and `R/B 0.789 (-0.22)` vs the neutral chalk-dusted timber
`sRGB=(99,98,98)` (`Y=0.1408, R/B=1.011`).

Root cause: `red-room-pigment/stain-overlay_basecolor_2k.png` had bright sky-blue albedo
`#8f98a2` (`sRGB 141.4, 150.1, 160.1`, `linY=0.3057`, `sRGB R/B=0.883`).

This script idempotently recalibrates `red-room-pigment/stain-overlay` to weathered neutral
warm-grey horizontal timber (`linY=0.220`, `sRGB R/B=1.07`, `G/B=1.035`), preserving all
plank seams and wood grain, re-encodes all 4 KTX2 tiers via `register_projected_catalog`
profiles, and syncs `material.json`, `catalog.json`, and `app/public/textures/library.json`.

Memory budget: <= 512 MiB peak RSS.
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

TARGET_LIN_Y = 0.220
TARGET_SRGB_RB = 1.07
TARGET_SRGB_GB = 1.035


def srgb_to_lin_scalar(x: float) -> float:
    return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4


def target_lin_rgb(target_y: float, target_rb: float, target_gb: float) -> np.ndarray:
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
    enable_budget("calibrate_r12_rr_wall", budget_mb=512)

    mat_dir = REPO / "assets/materials/red-room-pigment"
    src_2k = mat_dir / "stain-overlay_basecolor_2k.png"
    if not src_2k.exists():
        raise FileNotFoundError(f"Missing {src_2k}")

    im_f = np.asarray(Image.open(src_2k).convert("RGB"), dtype=np.float32) / np.float32(255.0)
    assert_image_array(im_f, name="stain-overlay_in_2k")
    before_hex, before_y, before_rb, before_rgb = measure(im_f)
    print(
        f"[before] red-room-pigment/stain-overlay: hex={before_hex} "
        f"sRGB=({before_rgb[0]:.1f},{before_rgb[1]:.1f},{before_rgb[2]:.1f}) "
        f"linY={before_y:.4f} sRGB_R/B={before_rb:.3f}"
    )

    lin = srgb_to_lin_f32(im_f)
    del im_f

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

    out_f = assert_image_array(
        np.clip(lin_to_srgb_f32(lin), np.float32(0.0), np.float32(1.0)), name="stain-overlay_out_2k"
    )
    del lin

    after_hex, after_y, after_rb, after_rgb = measure(out_f)
    print(
        f"[after ] red-room-pigment/stain-overlay: hex={after_hex} "
        f"sRGB=({after_rgb[0]:.1f},{after_rgb[1]:.1f},{after_rgb[2]:.1f}) "
        f"linY={after_y:.4f} sRGB_R/B={after_rb:.3f}"
    )

    p2 = mat_dir / "stain-overlay_basecolor_2k.png"
    p1 = mat_dir / "stain-overlay_basecolor_1k.png"
    out_2k_u8 = np.clip(out_f * np.float32(255.0) + np.float32(0.5), 0, 255).astype(np.uint8)
    im2 = Image.fromarray(out_2k_u8, "RGB")
    im2.save(p2, optimize=True)
    im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
    im1.save(p1, optimize=True)
    del out_2k_u8, im2, im1

    out_desk_2k = REPO / "app/public/textures/red-room-pigment/stain-overlay_basecolor_2k.ktx2"
    out_desk_1k = REPO / "app/public/textures/red-room-pigment/stain-overlay_basecolor_1k.ktx2"
    out_phone = REPO / "app/public/textures-phone/red-room-pigment/stain-overlay_basecolor.ktx2"
    out_prev = REPO / "app/public/textures-preview/red-room-pigment/stain-overlay_basecolor.ktx2"

    reg.encode_ktx2(p2, out_desk_2k, "desktop_color")
    reg.encode_ktx2(p1, out_desk_1k, "desktop_color")

    with tempfile.TemporaryDirectory(prefix="r12_rrwall_") as td:
        tmp = Path(td)
        ph_bc = reg.box_downscale_srgb(out_f, 1024)
        tmp_ph = tmp / "stain-overlay_ph.png"
        Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_ph)
        reg.encode_ktx2(tmp_ph, out_phone, "phone_color")
        del ph_bc

        pv_bc = reg.box_downscale_srgb(out_f, 128)
        tmp_pv = tmp / "stain-overlay_pv.png"
        Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tmp_pv)
        reg.encode_ktx2(tmp_pv, out_prev, "preview_color")
        del pv_bc
    del out_f

    sizes = {
        "textures/red-room-pigment/stain-overlay_basecolor_2k.ktx2": out_desk_2k.stat().st_size,
        "textures/red-room-pigment/stain-overlay_basecolor_1k.ktx2": out_desk_1k.stat().st_size,
        "textures-phone/red-room-pigment/stain-overlay_basecolor.ktx2": out_phone.stat().st_size,
        "textures-preview/red-room-pigment/stain-overlay_basecolor.ktx2": out_prev.stat().st_size,
    }
    for k, sz in sizes.items():
        print(f"  wrote {k} ({sz:,} bytes)")

    mat_json_path = mat_dir / "material.json"
    mat_data = json.loads(mat_json_path.read_text())
    mat_data.setdefault("footage_provenance", {})["release12_rr_wall_neutral"] = {
        "method": (
            "Neutralized red-room-pigment/stain-overlay exterior Red Room boarding from bright blue-grey "
            "(#8f98a2, linY=0.3057, sRGB R/B=0.883) to weathered warm-neutral grey timber "
            "(linY=0.220, sRGB R/B=1.07, G/B=1.035) to fix gf-2053-rr-corridor rr-wall (+41% Y, R/B -0.22)."
        ),
        "before": {"hex": before_hex, "linY": round(before_y, 4), "sRGB_RB": round(before_rb, 3)},
        "after": {"hex": after_hex, "linY": round(after_y, 4), "sRGB_RB": round(after_rb, 3)},
    }
    for v in mat_data.get("variants", []):
        if v.get("id") == "stain-overlay":
            v["achieved_median_srgb_hex"] = after_hex
    mat_json_path.write_text(json.dumps(mat_data, indent=2) + "\n")

    cat_path = REPO / "assets/materials/catalog.json"
    cat_data = json.loads(cat_path.read_text())
    for m in cat_data.get("materials", []):
        if m.get("id") == "red-room-pigment":
            for v in m.get("variants", []):
                if v.get("id") == "stain-overlay":
                    v["achieved_median_srgb_hex"] = after_hex
    cat_path.write_text(json.dumps(cat_data, indent=2) + "\n")

    lib_path = REPO / "app/public/textures/library.json"
    if lib_path.exists():
        lib_data = json.loads(lib_path.read_text())
        if isinstance(lib_data.get("sizes"), dict):
            for k, sz in sizes.items():
                lib_data["sizes"][k] = sz
        if isinstance(lib_data.get("materials"), dict) and "red-room-pigment" in lib_data["materials"]:
            vs = lib_data["materials"]["red-room-pigment"].get("variants", {})
            if "stain-overlay" in vs:
                vs["stain-overlay"]["color"] = after_hex
        lib_path.write_text(json.dumps(lib_data, separators=(",", ":")) + "\n")
    print("[ok] synced material.json, catalog.json, library.json")


if __name__ == "__main__":
    main()
