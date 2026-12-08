#!/usr/bin/env python3
"""Build feathered, colour-harmonized top-layer projection blend maps & KTX2s from
the grind work's WP-24 camera-projected runner-area atlases
(local/projection/runner-area/manifest.json).

For each of the 5 objects (runner-n-1, runner-n-2, bed-n [split into stone & curb],
base, floor-0):
  - Feathers the binary coverage mask smoothly inside the boundary (distance-transform
    smoothstep) so there is NO hard cutout seam against our WP-21 footage tileables.
  - Bleeds valid RGB pixels outward across the transparent border so bilinear/mipmap
    filtering never introduces dark edge fringes.
  - Derives OpenGL normal detail from the real filmed luminance gradients so projected
    pixels catch 3D lighting relief seamlessly with the underlying PBR material.
  - Computes exact linear colour-harmonization gains between each projected atlas and
    its underlying WP-21 tileable base so mask transitions are seamless.
  - Saves 1K PNGs in assets/materials/runner-projected/, validated KTX2s in
    app/public/textures/runner-projected/, and full provenance in
    assets/materials/runner-projected/blend_manifest.json.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PROJ_DIR = ROOT / "local" / "projection" / "runner-area"
ASSETS = ROOT / "assets" / "materials"
OUT_ASSETS = ASSETS / "runner-projected"
OUT_KTX2 = ROOT / "app" / "public" / "textures" / "runner-projected"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def bleed_rgb(rgb01: np.ndarray, valid_mask: np.ndarray, iters: int = 16) -> np.ndarray:
    """Iteratively bleed valid RGB pixels outward into transparent border (prevents mipmap/bilinear black fringes)."""
    out = rgb01.copy()
    m = valid_mask.astype(np.float32)
    kernel = np.array([[0.05, 0.2, 0.05], [0.2, 0.0, 0.2], [0.05, 0.2, 0.05]], dtype=np.float32)
    for _ in range(iters):
        w_sum = cv2.filter2D(m, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE)
        c_sum = np.stack([cv2.filter2D(out[..., c] * m, cv2.CV_32F, kernel, borderType=cv2.BORDER_REPLICATE) for c in range(3)], axis=-1)
        fill = (m < 0.5) & (w_sum > 1e-4)
        out[fill] = c_sum[fill] / w_sum[fill, None]
        m[fill] = 1.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def derive_normal(rgb01: np.ndarray, valid_mask: np.ndarray, normal_rms: float = 16.0) -> np.ndarray:
    lum = (0.2126 * rgb01[..., 0] + 0.7152 * rgb01[..., 1] + 0.0722 * rgb01[..., 2]).astype(np.float32)
    h_med = cv2.GaussianBlur(lum, (0, 0), sigmaX=1.8, borderType=cv2.BORDER_REPLICATE)
    h_mac = cv2.GaussianBlur(lum, (0, 0), sigmaX=5.0, borderType=cv2.BORDER_REPLICATE)
    gx0 = cv2.Scharr(lum, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gy0 = cv2.Scharr(lum, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gx1 = cv2.Scharr(h_med, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gy1 = cv2.Scharr(h_med, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gx2 = cv2.Scharr(h_mac, cv2.CV_32F, 1, 0, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    gy2 = cv2.Scharr(h_mac, cv2.CV_32F, 0, 1, scale=1.0 / 32.0, borderType=cv2.BORDER_REPLICATE)
    nx = -(0.5 * gx0 + 1.1 * gx1 + 1.3 * gx2)
    ny = +(0.5 * gy0 + 1.1 * gy1 + 1.3 * gy2)
    # Normalize RMS over covered pixels only
    sel = valid_mask > 0.5
    if np.any(sel):
        rms = float(np.sqrt(np.mean(nx[sel] ** 2 + ny[sel] ** 2) * 0.5))
        tgt = normal_rms / 127.5
        nx = nx / max(rms, 1e-5) * tgt
        ny = ny / max(rms, 1e-5) * tgt
    # Clamp & fade to flat normal outside valid area
    nx = np.where(sel, nx, 0.0)
    ny = np.where(sel, ny, 0.0)
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > 0.65, np.sqrt(0.65 / np.maximum(m2, 1e-6)), 1.0)
    nx, ny = nx * sc, ny * sc
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.1, 1.0))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1).astype(np.float32)


def encode_ktx2(png_p: Path, ktx_p: Path, is_normal: bool = False) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p), "-uastc", "-uastc_level", "2"]
    if is_normal:
        cmd += ["-normal_map", "-linear"]
    else:
        cmd += ["-uastc_rdo_l", "1.0"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def median_base_lin(rel_png: str) -> np.ndarray:
    im = np.asarray(Image.open(ROOT / rel_png).convert("RGB"), dtype=np.float32) / 255.0
    return np.median(srgb_to_lin(im).reshape(-1, 3), axis=0)


def main() -> None:
    OUT_ASSETS.mkdir(parents=True, exist_ok=True)
    OUT_KTX2.mkdir(parents=True, exist_ok=True)

    proj_manifest = json.loads((PROJ_DIR / "manifest.json").read_text())

    # Specs: (blend_id, blender_obj, albedo_file, mask_file, feather_px, base_material_png, ignore_red_for_match)
    specs = [
        ("runner-n-1", "part:runner-n-1", "runner-n-1-albedo.png", "runner-n-1-coverage.png", 14.0, "assets/materials/runner-granite-red/rim_basecolor_1k.png", True),
        ("runner-n-2", "part:runner-n-2", "runner-n-2-albedo.png", "runner-n-2-coverage.png", 14.0, "assets/materials/runner-granite-red/rim_basecolor_1k.png", True),
        ("bed-n-stone", "part:bed-n", "bed-n-albedo.png", "bed-n-stone-coverage.png", 10.0, "assets/materials/chalk-bed-curb/curb_basecolor_1k.png", False),
        ("bed-n-curb", "part:bed-n", "bed-n-albedo.png", "bed-n-curb-coverage.png", 8.0, "assets/materials/weathered-oak/chalk-dusted_basecolor_1k.png", False),
        ("base-post", "part:base", "base-albedo.png", "base-coverage.png", 12.0, "assets/materials/runner-post-timber/basecolor_1k.png", False),
        ("floor-0", "part:floor-0", "floor-0-albedo.png", "floor-0-coverage.png", 16.0, "assets/materials/runner-floor-boards/basecolor_1k.png", False),
    ]

    entries: dict[str, Any] = {}
    for bid, obj_name, alb_f, mask_f, fpx, base_png, ignore_red in specs:
        rgba = np.asarray(Image.open(PROJ_DIR / alb_f).convert("RGBA"), dtype=np.float32) / 255.0
        rgb = rgba[..., :3]
        cov = np.asarray(Image.open(PROJ_DIR / mask_f).convert("L"), dtype=np.uint8)
        valid = (cov >= 128) & (rgba[..., 3] > 0.5)

        # Bleed valid RGB outward so edges & mipmaps are 100% fringe-free!
        rgb_bled = bleed_rgb(rgb, valid, iters=18)

        # Smooth distance-transform feather strictly inside the covered region -> zero sharp edge seam!
        dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
        # Adaptive feather so thin strips (like bed-n-curb) never vanish completely
        max_d = float(dist.max()) if np.any(valid) else 1.0
        eff_f = min(fpx, max(3.0, max_d * 0.65))
        t = np.clip(dist / eff_f, 0.0, 1.0)
        alpha_soft = (t * t * (3.0 - 2.0 * t)).astype(np.float32)  # C1 smoothstep!

        # Compute colour-harmonization gain between filmed surface & underlying WP-21 tileable base!
        cov_lin = srgb_to_lin(rgb)[valid]
        if ignore_red and len(cov_lin) > 100:
            # Exclude red painted stripe pixels when matching underlying stone tone
            rch = cov_lin[:, 0] - 0.5 * (cov_lin[:, 1] + cov_lin[:, 2])
            non_red = cov_lin[rch < np.percentile(rch, 70)]
            proj_med_lin = np.median(non_red, axis=0)
        else:
            proj_med_lin = np.median(cov_lin, axis=0) if len(cov_lin) > 0 else np.array([0.3, 0.3, 0.3], dtype=np.float32)

        base_med_lin = median_base_lin(base_png)
        # Linear multiplier to harmonize the underlying tileable base right to the projected pixels' tone
        base_gain = np.clip(proj_med_lin / np.maximum(base_med_lin, 0.01), 0.55, 1.85)

        # Derive filmed normal relief map from real projected pixels
        norm_1k = derive_normal(rgb_bled, valid, normal_rms=16.0)

        out_alb = OUT_ASSETS / f"{bid}_albedo_1k.png"
        out_nrm = OUT_ASSETS / f"{bid}_normal_1k.png"
        out_ktx_a = OUT_KTX2 / f"{bid}_albedo_1k.ktx2"
        out_ktx_n = OUT_KTX2 / f"{bid}_normal_1k.ktx2"

        rgba_out = np.concatenate([rgb_bled, alpha_soft[..., None]], axis=-1)
        Image.fromarray(np.clip(np.round(rgba_out * 255.0), 0, 255).astype(np.uint8), "RGBA").save(out_alb, optimize=True)
        Image.fromarray(np.clip(np.round(norm_1k * 255.0), 0, 255).astype(np.uint8), "RGB").save(out_nrm, optimize=True)
        encode_ktx2(out_alb, out_ktx_a, is_normal=False)
        encode_ktx2(out_nrm, out_ktx_n, is_normal=True)

        entries[bid] = {
            "object": obj_name,
            "uv_layer": proj_manifest["uvLayer"],
            "source_albedo": f"local/projection/runner-area/{alb_f}",
            "source_mask": f"local/projection/runner-area/{mask_f}",
            "feather_px": round(eff_f, 2),
            "covered_texels": int(valid.sum()),
            "projected_median_srgb_hex": to_hex(lin_to_srgb(proj_med_lin)),
            "base_material_png": base_png,
            "base_harmonize_linear_gain": [round(float(x), 4) for x in base_gain],
            "albedo_png": str(out_alb.relative_to(ROOT)),
            "normal_png": str(out_nrm.relative_to(ROOT)),
            "albedo_ktx2": str(out_ktx_a.relative_to(ROOT)),
            "normal_ktx2": str(out_ktx_n.relative_to(ROOT)),
        }
        print(
            f"  built {bid:12s} covered={int(valid.sum()):6d} px  feather={eff_f:4.1f}px  "
            f"proj={to_hex(lin_to_srgb(proj_med_lin))}  base_gain={[round(float(x), 2) for x in base_gain]}  KTX2 validated"
        )

    out_manifest = {
        "wp": "WP-21 + WP-24",
        "about": "Feathered, colour-harmonized top-layer projection blend maps derived from the grind work's camera-projected runner-area atlases (local/projection/runner-area/manifest.json).",
        "source_projection_manifest": "local/projection/runner-area/manifest.json",
        "source_glb_sha256": proj_manifest["sourceSha256"],
        "clip": proj_manifest["clip"],
        "contributing_frames": [
            {"frame": f["frame"], "seconds": f["seconds"], "file": f["file"], "runner": f["runner"], "sourcePngSha256": f["sourcePngSha256"]}
            for f in proj_manifest["frames"]
        ],
        "uv_layer": proj_manifest["uvLayer"],
        "sampling": {"colorspace": "sRGB", "alpha_mode": "STRAIGHT", "extension": "CLIP"},
        "blends": entries,
    }
    (OUT_ASSETS / "blend_manifest.json").write_text(json.dumps(out_manifest, indent=2) + "\n")
    print(f"\nWrote {OUT_ASSETS / 'blend_manifest.json'}")


if __name__ == "__main__":
    main()
