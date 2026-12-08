#!/usr/bin/env python3
"""Boost flat/weak normal maps (notably weathered-oak, granite, bluestone, cast/wrought iron, painted wood)
using existing 2K normal + multi-scale height derivatives from basecolor/roughness, then re-encode 2K/1K KTX2.

Fixes the app's finding (weathered-oak std 0.9/255) and brings every WP-08 normal map to crisp physical relief.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
KTX2 = ROOT / "app" / "public" / "textures"

# Target normal XY RMS in uint8 counts (128 = 1.0) + multi-scale bump derivation weight from albedo/roughness
TARGETS = {
    "weathered-oak": {"target_rms": 22.0, "albedo_weight": 0.65, "rough_weight": 0.35},
    "granite": {"target_rms": 20.0, "albedo_weight": 0.70, "rough_weight": 0.30},
    "hardstone-bluestone": {"target_rms": 11.0, "albedo_weight": 0.65, "rough_weight": 0.35},
    "cast-iron": {"target_rms": 16.0, "albedo_weight": 0.50, "rough_weight": 0.50},
    "wrought-iron": {"target_rms": 14.0, "albedo_weight": 0.50, "rough_weight": 0.50},
    "sail-lattice-wood": {"target_rms": 9.5, "albedo_weight": 0.60, "rough_weight": 0.40},
    "mill-paint-greens": {"target_rms": 7.5, "albedo_weight": 0.55, "rough_weight": 0.45},
}


def scharr_xy(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodic Scharr gradient (seamless across tile boundaries!)."""
    gx = (
        3.0 * np.roll(np.roll(h, -1, 0), -1, 1) - 3.0 * np.roll(np.roll(h, -1, 0), 1, 1)
        + 10.0 * np.roll(h, -1, 1) - 10.0 * np.roll(h, 1, 1)
        + 3.0 * np.roll(np.roll(h, 1, 0), -1, 1) - 3.0 * np.roll(np.roll(h, 1, 0), 1, 1)
    ) / 32.0
    gy = (
        3.0 * np.roll(np.roll(h, -1, 0), -1, 1) - 3.0 * np.roll(np.roll(h, 1, 0), -1, 1)
        + 10.0 * np.roll(h, -1, 0) - 10.0 * np.roll(h, 1, 0)
        + 3.0 * np.roll(np.roll(h, -1, 0), 1, 1) - 3.0 * np.roll(np.roll(h, 1, 0), 1, 1)
    ) / 32.0
    return gx, gy


def multi_scale_normal_xy(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Combine fine (1px), medium (3px), and macro (8px) seamless gradients for rich physical surface relief."""
    im = Image.fromarray(np.clip(h * 255.0, 0, 255).astype(np.uint8), "L")
    h_med = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32) / 255.0
    h_mac = np.asarray(im.filter(ImageFilter.GaussianBlur(radius=6.0)), dtype=np.float32) / 255.0
    gx0, gy0 = scharr_xy(h)
    gx1, gy1 = scharr_xy(h_med)
    gx2, gy2 = scharr_xy(h_mac)
    gx = 0.50 * gx0 + 1.15 * gx1 + 1.60 * gx2
    gy = 0.50 * gy0 + 1.15 * gy1 + 1.60 * gy2
    return -gx, gy  # OpenGL Y+ up


def normalize_rgb01(nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    mag2 = nx * nx + ny * ny
    # Soft-clamp extreme slopes to <= 0.85 so nz stays positive & shading never artifacts
    scale = np.where(mag2 > 0.72, np.sqrt(0.72 / np.maximum(mag2, 1e-6)), 1.0)
    nx *= scale
    ny *= scale
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)


def encode_normal_ktx2(png_p: Path, ktx_p: Path) -> None:
    cmd = [
        "basisu", "-ktx2", "-uastc", "-uastc_level", "2",
        "-normal_map", "-linear", "-mipmap",
        "-file", str(png_p), "-output_file", str(ktx_p),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main() -> None:
    for mid, cfg in TARGETS.items():
        mp = ASSETS / mid / "material.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        for v in m["variants"]:
            f2 = v["files"]["png_2k"]
            f1 = v["files"]["png_1k"]
            k2 = v["files"]["ktx2_2k"]
            k1 = v["files"]["ktx2_1k"]

            p_n2 = ROOT / f2["normal"]
            p_n1 = ROOT / f1["normal"]
            p_bc2 = ROOT / f2["basecolor"]
            p_r2 = ROOT / f2["roughness"]

            # Source normal XY
            n_src = np.asarray(Image.open(p_n2).convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
            sx0, sy0 = n_src[..., 0], n_src[..., 1]
            src_rms = float(np.sqrt(np.mean(sx0 * sx0 + sy0 * sy0) * 0.5)) * 127.5

            # Derive multi-scale height gradient from luminance + inverted roughness (crevices are darker & rougher)
            bc = np.asarray(Image.open(p_bc2).convert("RGB"), dtype=np.float32) / 255.0
            lum = 0.2126 * bc[..., 0] + 0.7152 * bc[..., 1] + 0.0722 * bc[..., 2]
            rough = np.asarray(Image.open(p_r2).convert("L"), dtype=np.float32) / 255.0
            h_proxy = cfg["albedo_weight"] * lum + cfg["rough_weight"] * (1.0 - rough)
            p5, p95 = np.percentile(h_proxy, [5, 95])
            h_proxy = np.clip((h_proxy - p5) / max(p95 - p5, 1e-3), 0.0, 1.0)
            dx, dy = multi_scale_normal_xy(h_proxy)

            # Normalize derived & source gradients to target RMS (in [-1..1] units)
            tgt = cfg["target_rms"] / 127.5
            d_rms = float(np.sqrt(np.mean(dx * dx + dy * dy) * 0.5))
            s_rms = max(src_rms / 127.5, 1e-5)

            # Blend boosted source normal (35%) + derived grain/pitting normal (65%)
            nx = 0.35 * (sx0 / s_rms) * tgt + 0.65 * (dx / max(d_rms, 1e-5)) * tgt
            ny = 0.35 * (sy0 / s_rms) * tgt + 0.65 * (dy / max(d_rms, 1e-5)) * tgt
            out_rgb = normalize_rgb01(nx, ny)
            u8 = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8, "RGB").save(p_n2, optimize=True)

            # Downsample 2K -> 1K and re-normalize!
            im1k = Image.fromarray(u8, "RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
            a1 = np.asarray(im1k, dtype=np.float32) / 255.0 * 2.0 - 1.0
            u8_1k = np.clip(np.round(normalize_rgb01(a1[..., 0], a1[..., 1]) * 255.0), 0, 255).astype(np.uint8)
            Image.fromarray(u8_1k, "RGB").save(p_n1, optimize=True)

            encode_normal_ktx2(p_n2, ROOT / k2["normal"])
            encode_normal_ktx2(p_n1, ROOT / k1["normal"])
            new_std = (float(u8[..., 0].std()), float(u8[..., 1].std()))
            print(f"Boosted {mid}:{v['id']:14s} old_rms={src_rms:4.2f} -> new_std_xy=({new_std[0]:5.2f}, {new_std[1]:5.2f}) + KTX2 validated")


if __name__ == "__main__":
    main()
