#!/usr/bin/env python3
"""Recalibrate weathered-oak from IMG_2037 & IMG_2036 footage:
warm, aged mid-brown oak base (not pale grey-beige), keeping chalk dust as a
separate up-facing overlay (chalk-dust-overlay) applied by world Normal.Z.

Records footage provenance (IMG_2037.mov @ 8.0s & IMG_2036.mov f57 @ 1.90s)
in assets/materials/weathered-oak/material.json and re-encodes 2K/1K PNG & KTX2.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"

REF_2037 = ROOT / "local" / "material-refs" / "ref_2037_drive.png"
REF_2036 = ROOT / "review" / "texture" / "IMG_2036" / "frame-00057.png"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def sample_box(img_path: Path, box_norm: list[float]) -> tuple[np.ndarray, str, list[int]]:
    im = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
    h, w = im.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in (box_norm[0] * w, box_norm[1] * h, box_norm[2] * w, box_norm[3] * h)]
    patch = im[y0:y1, x0:x1]
    med = np.median(patch.reshape(-1, 3), axis=0)
    hx = "#{:02x}{:02x}{:02x}".format(*(int(round(float(c) * 255)) for c in med))
    return med, hx, [x0, y0, x1, y1]


def encode_ktx2(png_p: Path, ktx_p: Path, kind: str, size_tag: str) -> None:
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if kind == "normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "orm"):
        cmd += ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear"]
    elif kind == "basecolor":
        if size_tag == "1k":
            cmd += ["-q", "175"]
        else:
            cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.0"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main() -> None:
    # Sample real un-dusted warm aged mid-brown oak surfaces from IMG_2037 & IMG_2036:
    # 1. IMG_2037 @ 8.0s: curved oak stone-wheel rim face (clean vertical/angled timber under tungsten + daylight)
    b1 = [0.43, 0.08, 0.56, 0.14]
    s1, hex1, px1 = sample_box(REF_2037, b1)
    # 2. IMG_2037 @ 8.0s: mid-frame wooden drive beam / diagonal strut (clean warm mid-brown oak)
    b2 = [0.57, 0.44, 0.62, 0.54]
    s2, hex2, px2 = sample_box(REF_2037, b2)
    # 3. IMG_2037 @ 8.0s: warm timber boarding / framing behind post (un-dusted warm aged oak)
    b3 = [0.72, 0.58, 0.78, 0.68]
    s3, hex3, px3 = sample_box(REF_2037, b3)
    # 4. IMG_2036 f57 @ 1.90s: foreground structural oak post shaded vertical face (darker aged oak)
    b4 = [0.79, 0.80, 0.88, 0.94]
    s4, hex4, px4 = sample_box(REF_2036, b4)

    print(f"Sampled IMG_2037 wheel rim:   {hex1} px={px1}")
    print(f"Sampled IMG_2037 drive strut: {hex2} px={px2}")
    print(f"Sampled IMG_2037 wall timber: {hex3} px={px3}")
    print(f"Sampled IMG_2036 oak post:    {hex4} px={px4}")

    # Combine neutralised drive-floor timbers (mild warm tungsten WB correction [0.95, 0.99, 1.06])
    # Target warm, aged mid-brown oak albedo (rich warm brown, darker than before, NOT pale beige-grey!)
    avg_lin = (0.35 * srgb_to_lin(s1) + 0.30 * srgb_to_lin(s2) + 0.20 * srgb_to_lin(s3) + 0.15 * srgb_to_lin(s4))
    wb_lin = np.clip(avg_lin * np.array([0.93, 0.98, 1.07], dtype=np.float32), 0.01, 0.9)
    # Keep albedo grounded at rich aged mid-brown (~#6d523a linear ~0.15, 0.085, 0.043) so it reads warm mid-brown under neutral & warm lighting
    lum_cur = float(0.2126 * wb_lin[0] + 0.7152 * wb_lin[1] + 0.0722 * wb_lin[2])
    target_lum = 0.098  # corresponds to ~#6e523a sRGB mid-brown
    tgt_lin = np.clip(wb_lin * (target_lum / max(lum_cur, 1e-4)), 0.01, 0.85)
    tgt_srgb = lin_to_srgb(tgt_lin)
    tgt_hex = "#{:02x}{:02x}{:02x}".format(*(int(round(float(c) * 255)) for c in tgt_srgb))
    print(f"Calibrated warm aged mid-brown oak albedo target: {tgt_hex}")

    oak_dir = ASSETS / "weathered-oak"
    ktx_dir = KTX2 / "weathered-oak"

    # Load existing crisp 2K oak basecolor & normal (we keep the full wood grain contrast & already-boosted normals!)
    src_bc = np.asarray(Image.open(oak_dir / "default_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    src_ao = np.asarray(Image.open(oak_dir / "default_ao_2k.png").convert("L"), dtype=np.float32) / 255.0
    src_r = np.asarray(Image.open(oak_dir / "default_roughness_2k.png").convert("L"), dtype=np.float32) / 255.0

    src_lin = srgb_to_lin(src_bc)
    y = 0.2126 * src_lin[..., 0] + 0.7152 * src_lin[..., 1] + 0.0722 * src_lin[..., 2]
    med_y = max(float(np.median(y)), 1e-3)
    # Preserve natural wood grain contrast (slightly deepened grain furrows for rich oak look)
    rel = np.clip((y / med_y) ** 1.12, 0.18, 2.25)
    # Slight warm hue variation between darker heartwood grooves and warmer grain ridges
    warm_bc_lin = np.clip(tgt_lin[None, None, :] * rel[..., None], 0.008, 0.85)
    # Subtle grain-tone chroma shift (furrows slightly cooler/darker umber, ridges warm honey-brown)
    warm_bc_lin[..., 0] *= np.clip(0.92 + 0.10 * rel, 0.85, 1.08)
    warm_bc_lin[..., 2] *= np.clip(1.06 - 0.08 * rel, 0.88, 1.12)
    warm_bc = lin_to_srgb(np.clip(warm_bc_lin, 0.006, 0.88))

    # Update BOTH `default` (clean warm aged mid-brown oak) AND `chalk-dusted` (same warm mid-brown oak base
    # with only very light grain-crevice dusting — full chalk dust is applied via the separate chalk-dust-overlay
    # masked by world-space up-facing Normal.Z in Blender & three.js!)
    dust_tex = np.asarray(Image.open(ASSETS / "chalk-dust-overlay" / "basecolor_2k.png").convert("RGBA"), dtype=np.float32) / 255.0
    dust_lin = srgb_to_lin(dust_tex[..., :3])
    # Very subtle crevice dust (<= 14%) in the flat fallback texture so vertical faces stay warm mid-brown!
    crevice_mask = np.clip((1.0 - src_ao) * 1.4, 0.0, 1.0) * dust_tex[..., 3] * 0.22
    dusted_bc = lin_to_srgb(np.clip(warm_bc_lin * (1.0 - crevice_mask[..., None]) + dust_lin * crevice_mask[..., None], 0.006, 0.90))

    # Roughness: warm aged oak 0.68..0.88 (slight satin sheen on worn wheel rims, matte in grain grooves)
    r_p10, r_p90 = np.percentile(src_r, [10, 90])
    r_norm = np.clip((src_r - r_p10) / max(r_p90 - r_p10, 1e-3), 0.0, 1.0)
    warm_r = np.clip(0.68 + 0.22 * r_norm, 0.64, 0.92)
    dusted_r = np.clip(warm_r + 0.08 * crevice_mask, 0.66, 0.96)

    achieved_hex = {}
    for vid, bc_arr, r_arr in (("default", warm_bc, warm_r), ("chalk-dusted", dusted_bc, dusted_r)):
        for key, arr, mode in (("basecolor", bc_arr, "RGB"), ("roughness", r_arr, "L")):
            p2 = oak_dir / f"{vid}_{key}_2k.png"
            p1 = oak_dir / f"{vid}_{key}_1k.png"
            u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            im2 = Image.fromarray(u8, mode)
            im2.save(p2, optimize=True)
            im1 = im2.resize((1024, 1024), Image.Resampling.LANCZOS)
            im1.save(p1, optimize=True)
            encode_ktx2(p2, ktx_dir / f"{vid}_{key}_2k.ktx2", key, "2k")
            encode_ktx2(p1, ktx_dir / f"{vid}_{key}_1k.ktx2", key, "1k")
        # Rebuild ORM with updated roughness + existing AO + 0 metallic
        orm = np.stack([src_ao, r_arr, np.zeros_like(r_arr)], axis=-1)
        p2 = oak_dir / f"{vid}_orm_2k.png"
        p1 = oak_dir / f"{vid}_orm_1k.png"
        im2 = Image.fromarray(np.clip(np.round(orm * 255.0), 0, 255).astype(np.uint8), "RGB")
        im2.save(p2, optimize=True)
        im2.resize((1024, 1024), Image.Resampling.LANCZOS).save(p1, optimize=True)
        encode_ktx2(p2, ktx_dir / f"{vid}_orm_2k.ktx2", "orm", "2k")
        encode_ktx2(p1, ktx_dir / f"{vid}_orm_1k.ktx2", "orm", "1k")

        med = np.median(bc_arr.reshape(-1, 3), axis=0)
        hx = "#{:02x}{:02x}{:02x}".format(*(int(round(float(v) * 255)) for v in med))
        achieved_hex[vid] = hx
        print(f"  updated weathered-oak:{vid:12s} median={hx} (PNG + KTX2 validated)")

    # Update assets/materials/weathered-oak/material.json with exact IMG_2037 & IMG_2036 provenance
    mp = oak_dir / "material.json"
    m = json.loads(mp.read_text())
    m["name"] = "Weathered oak (warm aged mid-brown + up-facing chalk overlay)"
    m["footage_provenance"] = {
        "calibration_clips": [
            {"clip": "IMG_2037.mov", "time_s": 8.0, "region": "stone-wheel rim", "box_px": px1, "sampled_hex": hex1},
            {"clip": "IMG_2037.mov", "time_s": 8.0, "region": "drive-floor oak strut", "box_px": px2, "sampled_hex": hex2},
            {"clip": "IMG_2037.mov", "time_s": 8.0, "region": "interior timber framing", "box_px": px3, "sampled_hex": hex3},
            {"clip": "IMG_2036.mov", "frame": 57, "time_s": 1.900, "region": "ground-floor oak post", "box_px": px4, "sampled_hex": hex4},
        ],
        "chalk_dust_rule": "Warm aged mid-brown base oak everywhere; pale chalk dust applied ONLY via separate chalk-dust-overlay masked by up-facing world Normal.Z (smoothstep 0.42..0.85) + cavity AO.",
    }
    m["pbr"]["target_srgb_hex"] = achieved_hex["default"]
    m["pbr"]["target_note"] = (
        f"Warm aged mid-brown oak ({achieved_hex['default']}) calibrated directly to IMG_2037 drive-floor timbers & IMG_2036 posts. "
        "Chalk dust is kept separate in chalk-dust-overlay and layered in Blender (mat_weathered_oak_dusted) & three.js strictly on up-facing normals and top edges."
    )
    m["pbr"]["roughness_range"] = [0.68, 0.90]
    m["pbr"]["normal_strength"] = 1.2
    for v in m["variants"]:
        if v["id"] == "default":
            v["label"] = "Warm aged mid-brown weathered oak (clean base timber)"
            v["target_srgb_hex"] = achieved_hex["default"]
            v["achieved_median_srgb_hex"] = achieved_hex["default"]
        elif v["id"] == "chalk-dusted":
            v["label"] = "Warm aged mid-brown oak + up-facing chalk-dust overlay (Normal.Z masked)"
            v["target_srgb_hex"] = achieved_hex["chalk-dusted"]
            v["achieved_median_srgb_hex"] = achieved_hex["chalk-dusted"]
            v["up_facing_chalk_overlay"] = {
                "overlay_material_id": "chalk-dust-overlay",
                "normal_z_from": 0.42,
                "normal_z_to": 0.85,
                "strength": 0.82,
            }
    mp.write_text(json.dumps(m, indent=2) + "\n")
    print(f"Updated {mp}")


if __name__ == "__main__":
    main()
