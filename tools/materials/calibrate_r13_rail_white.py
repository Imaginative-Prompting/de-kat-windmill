#!/usr/bin/env python3
"""Calibrate ext-mill-paint/rail-white albedo chroma to physical Dutch broken white (gebroken wit)
for Release 13 per docs/decisions.md#release-13-light (the app 9162d84, approved by the review):

  - Linear chroma target: G/R = 0.91, B/R = 0.79 (derived from the 4 unclipped frames'
    sky/paint B/R = 1.351 and ground-bounce factor 0.940 -> B/R = 1 / (1.351 * 0.940) = 0.79).
  - Preserves Rec.709 linear luminance Y and paint grain texture idempotently.
  - Updates 2K/1K PNGs + 2K/1K/phone(512)/preview(128) KTX2s (basisu -validate) and
    updates assets/materials/ext-mill-paint/material.json + assets/materials/catalog.json.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MAT_DIR = ROOT / "assets" / "materials" / "ext-mill-paint"
CATALOG_JSON = ROOT / "assets" / "materials" / "catalog.json"
DESKTOP_KTX2 = ROOT / "app" / "public" / "textures" / "ext-mill-paint"
PHONE_KTX2 = ROOT / "app" / "public" / "textures-phone" / "ext-mill-paint"
PREVIEW_KTX2 = ROOT / "app" / "public" / "textures-preview" / "ext-mill-paint"

TARGET_GR = 0.91
TARGET_BR = 0.79


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def box_downscale_srgb(rgb01: np.ndarray, out_res: int) -> np.ndarray:
    f = rgb01.shape[0] // out_res
    lin = srgb_to_lin(rgb01).reshape(out_res, f, out_res, f, 3).mean(axis=(1, 3))
    return np.clip(lin_to_srgb(lin), 0.0, 1.0)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0.0, 1.0)) * 255.0)) for c in rgb01))


def encode_ktx2(png_p: Path, ktx_p: Path, mode: str) -> int:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if mode == "desktop_color":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5"]
    elif mode == "phone_color":
        cmd += ["-q", "185"]
    else:
        raise ValueError(mode)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return ktx_p.stat().st_size


def main() -> None:
    p2 = MAT_DIR / "rail-white_basecolor_2k.png"
    p1 = MAT_DIR / "rail-white_basecolor_1k.png"
    im2 = np.asarray(Image.open(p2).convert("RGB"), dtype=np.float64) / 255.0
    lin = srgb_to_lin(im2)
    m0 = lin.mean(axis=(0, 1))
    Y0 = float(0.2126 * m0[0] + 0.7152 * m0[1] + 0.0722 * m0[2])
    print(f"Before: mean_lin={m0.round(4)} Y={Y0:.4f} G/R={m0[1]/m0[0]:.4f} B/R={m0[2]/m0[0]:.4f}")

    # Iterative gain solve so post-clamp mean linear hits exact Y0, G/R=0.91, B/R=0.79 (idempotent!)
    r_target = Y0 / (0.2126 + 0.7152 * TARGET_GR + 0.0722 * TARGET_BR)
    targ = np.array([r_target, r_target * TARGET_GR, r_target * TARGET_BR], dtype=np.float64)
    gain = targ / np.maximum(m0, 1e-6)
    for _ in range(8):
        cur = np.clip(lin * gain, 0.0, 1.0)
        mc = cur.mean(axis=(0, 1))
        gain *= targ / np.maximum(mc, 1e-6)
    lin_new = np.clip(lin * gain, 0.0, 1.0)
    m1 = lin_new.mean(axis=(0, 1))
    Y1 = float(0.2126 * m1[0] + 0.7152 * m1[1] + 0.0722 * m1[2])
    srgb_2k = lin_to_srgb(lin_new)
    med_hex = to_hex(np.median(srgb_2k.reshape(-1, 3), axis=0))
    print(f"After : mean_lin={m1.round(4)} Y={Y1:.4f} G/R={m1[1]/m1[0]:.4f} B/R={m1[2]/m1[0]:.4f} med_hex={med_hex}")

    # Save 2K & 1K PNGs (box-downscaled in linear space)
    Image.fromarray(np.clip(srgb_2k * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(p2, optimize=True)
    srgb_1k = box_downscale_srgb(srgb_2k, 1024)
    Image.fromarray(np.clip(srgb_1k * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(p1, optimize=True)

    # Encode all 4 KTX2 basecolor tiers
    tmp_dir = PHONE_KTX2 / "_tmp_rw"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        k1 = encode_ktx2(p1, DESKTOP_KTX2 / "rail-white_basecolor_1k.ktx2", "desktop_color")
        k2 = encode_ktx2(p2, DESKTOP_KTX2 / "rail-white_basecolor_2k.ktx2", "phone_color")

        p_ph = tmp_dir / "rw_512.png"
        Image.fromarray(np.clip(box_downscale_srgb(srgb_2k, 512) * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(p_ph)
        kph = encode_ktx2(p_ph, PHONE_KTX2 / "rail-white_basecolor.ktx2", "phone_color")

        p_pv = tmp_dir / "rw_128.png"
        Image.fromarray(np.clip(box_downscale_srgb(srgb_2k, 128) * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(p_pv)
        kpv = encode_ktx2(p_pv, PREVIEW_KTX2 / "rail-white_basecolor.ktx2", "phone_color")
        print(f"Encoded KTX2s: 1k={k1/1024:.0f}KB 2k={k2/1024:.0f}KB phone={kph/1024:.1f}KB prev={kpv/1024:.1f}KB")
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()

    note = (
        f"R13 physical broken white (gebroken wit, docs/decisions.md#release-13-light): linear G/R={m1[1]/m1[0]:.3f}, "
        f"B/R={m1[2]/m1[0]:.3f} at preserved Y={Y1:.3f} (med {med_hex}); derived from the 4 unclipped frames' "
        f"sky/paint B/R=1.351 and ground-bounce factor 0.940."
    )

    # Update material.json in-place
    mp = MAT_DIR / "material.json"
    md = json.loads(mp.read_text())
    for v in md.get("variants", []):
        if v.get("id") == "rail-white":
            v["achieved_median_srgb_hex"] = med_hex
            v["calibration_note"] = note
    mp.write_text(json.dumps(md, indent=2) + "\n")

    # Update catalog.json in-place
    cat = json.loads(CATALOG_JSON.read_text())
    mats = cat.get("materials")
    if isinstance(mats, list):
        for m in mats:
            if m.get("id") == "ext-mill-paint":
                for v in m.get("variants", []):
                    if v.get("id") == "rail-white":
                        v["achieved_median_srgb_hex"] = med_hex
                        v["calibration_note"] = note
    elif isinstance(mats, dict) and "ext-mill-paint" in mats:
        vlist = mats["ext-mill-paint"].get("variants")
        if isinstance(vlist, list):
            for v in vlist:
                if v.get("id") == "rail-white":
                    v["achieved_median_srgb_hex"] = med_hex
                    v["calibration_note"] = note
        elif isinstance(vlist, dict) and "rail-white" in vlist:
            vlist["rail-white"]["achieved_median_srgb_hex"] = med_hex
            vlist["rail-white"]["calibration_note"] = note
    CATALOG_JSON.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Updated material.json and catalog.json: rail-white med={med_hex}")


if __name__ == "__main__":
    main()
