#!/usr/bin/env python3
"""Build WP-15 Batch 2 textures & manifest for the Zaan (water ripples, CC0 polder grass, reed card atlas).

Outputs:
  - assets/env/zaan.json (tracked manifest: Blender + Three.js water params, grass, reed clusters)
  - app/public/env/zaan.json (runtime copy)
  - assets/env/water/zaan_ripples_normal_1k.png + zaan_ripples_detail_normal_1k.png (out of git)
  - app/public/env/water/zaan_ripples_normal_1k.ktx2 + zaan_ripples_detail_normal_1k.ktx2
  - assets/env/foliage/polder_grass_*_2k/1k.png + app/public/env/foliage/polder_grass_*_1k/2k.ktx2
  - assets/env/foliage/reed_card_{basecolor,normal,roughness}_1k.png + app/public/env/foliage/*.ktx2
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
ENV_ASSETS = ROOT / "assets" / "env"
ENV_WEB = ROOT / "app" / "public" / "env"
UA = {"User-Agent": "DeKatWindmillEnvPipeline/1.0"}


def http_json(url: str) -> Any:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dst)
    return dst


def encode_ktx2(png_path: Path, ktx2_path: Path, kind: str, has_alpha: bool = False) -> None:
    ktx2_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_path), "-output_file", str(ktx2_path)]
    if kind == "normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "orm"):
        cmd += ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear"]
    elif kind == "basecolor":
        if has_alpha:
            cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.0"]
        else:
            cmd += ["-q", "160"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx2_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def generate_water_ripple_normal(size: int, seed: int, aniso_x: float, aniso_y: float, strength: float, out_png: Path, out_ktx2: Path) -> None:
    """Synthesize a seamlessly tileable directional wind-ripple height field -> OpenGL normal map (CC0)."""
    rng = np.random.default_rng(seed)
    h_spec = np.zeros((size, size), dtype=np.complex64)
    ky = np.fft.fftfreq(size) * size
    kx = np.fft.fftfreq(size) * size
    KX, KY = np.meshgrid(kx, ky)
    # Anisotropic Phillips-like capillary/chop spectrum (wind-aligned waves wider across wind)
    K = np.sqrt((KX * aniso_x) ** 2 + (KY * aniso_y) ** 2)
    mask = (K >= 3.0) & (K <= size * 0.22)
    amp = np.zeros_like(K, dtype=np.float32)
    amp[mask] = (K[mask] ** -1.65) * np.exp(-((K[mask] / (size * 0.14)) ** 2))
    # Slight directional preference for river wind ripples
    angle = np.arctan2(KY, KX)
    dir_weight = 0.45 + 0.55 * (np.cos(angle) ** 2)
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(size, size)).astype(np.float32)
    h_spec = (amp * dir_weight * np.exp(1j * phase)).astype(np.complex64)
    h = np.fft.ifft2(h_spec).real.astype(np.float32)
    h = (h - h.mean()) / max(h.std(), 1e-6)

    # Periodic central differences -> OpenGL tangent-space normal calibrated to real Beaufort 4-5 chop (RMS slope ~0.16)
    dhdx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    dhdy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5
    rms = float(np.sqrt(np.mean(dhdx * dhdx + dhdy * dhdy)))
    scale_g = strength / max(rms, 1e-6)
    nx = -dhdx * scale_g
    ny = dhdy * scale_g  # OpenGL Y+ up
    nz = np.ones_like(nx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(out_png, optimize=True)
    encode_ktx2(out_png, out_ktx2, kind="normal")
    print(f"Generated water ripple normal: {out_png.name} + {out_ktx2.name}")


def build_polder_grass() -> dict[str, Any]:
    """Download Poly Haven CC0 'withered_grass', grade to the 30 Nov Zaan bank/polder grass, encode KTX2, clean source."""
    asset_id = "withered_grass"
    fol_a = ENV_ASSETS / "foliage"
    fol_w = ENV_WEB / "foliage"
    src_dir = fol_a / "source_grass"
    fol_a.mkdir(parents=True, exist_ok=True)
    fol_w.mkdir(parents=True, exist_ok=True)

    info = http_json(f"https://api.polyhaven.com/info/{asset_id}")
    files = http_json(f"https://api.polyhaven.com/files/{asset_id}")
    raw = {}
    for role, key in (("diffuse", "Diffuse"), ("normal", "nor_gl"), ("roughness", "Rough"), ("ao", "AO")):
        if key in files and "2k" in files[key]:
            rb = files[key]["2k"]
            fmt = "png" if "png" in rb else "jpg"
            dst = src_dir / f"{asset_id}_{role}.{fmt}"
            download_file(rb[fmt]["url"], dst)
            raw[role] = dst

    # Grade albedo toward late-Nov Zaan polder/bank grass (#4f5736) preserving golden withered blades + damp green
    im_bc = Image.open(raw["diffuse"]).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    arr = np.asarray(im_bc, dtype=np.float32) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    tgt_srgb = np.array([0x4F / 255.0, 0x57 / 255.0, 0x36 / 255.0], dtype=np.float32)
    tgt_lin = np.where(tgt_srgb <= 0.04045, tgt_srgb / 12.92, ((tgt_srgb + 0.055) / 1.055) ** 2.4)
    w_lum = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    y = np.sum(lin * w_lum, axis=-1, keepdims=True)
    ym = max(float(np.median(y)), 0.02)
    med_rgb = np.maximum(np.median(lin.reshape(-1, 3), axis=0), 0.01)
    chroma_dev = np.clip((lin / np.maximum(y, 0.01)) / (med_rgb / ym), 0.65, 1.45)
    out_lin = np.clip(tgt_lin[None, None, :] * np.clip(y / ym, 0.1, 2.5) * (0.45 + 0.55 * chroma_dev), 0.008, 0.9)
    out_srgb = np.where(out_lin <= 0.0031308, out_lin * 12.92, 1.055 * (out_lin ** (1.0 / 2.4)) - 0.055)

    p_bc_2k = fol_a / "polder_grass_basecolor_2k.png"
    p_bc_1k = fol_a / "polder_grass_basecolor_1k.png"
    Image.fromarray(np.clip(out_srgb * 255, 0, 255).astype(np.uint8), "RGB").save(p_bc_2k, optimize=True)
    Image.open(p_bc_2k).resize((1024, 1024), Image.Resampling.LANCZOS).save(p_bc_1k, optimize=True)

    # Normal, roughness, AO
    im_n = Image.open(raw["normal"]).convert("RGB").resize((2048, 2048), Image.Resampling.LANCZOS)
    p_n_2k = fol_a / "polder_grass_normal_2k.png"
    p_n_1k = fol_a / "polder_grass_normal_1k.png"
    im_n.save(p_n_2k, optimize=True)
    im_n.resize((1024, 1024), Image.Resampling.LANCZOS).save(p_n_1k, optimize=True)

    im_r = Image.open(raw["roughness"]).convert("L").resize((2048, 2048), Image.Resampling.LANCZOS)
    r_arr = np.asarray(im_r, dtype=np.float32) / 255.0
    p2, p98 = np.percentile(r_arr, [2, 98])
    r_arr = np.clip(0.80 + 0.17 * np.clip((r_arr - p2) / max(p98 - p2, 1e-3), 0, 1), 0.78, 0.98)
    p_r_2k = fol_a / "polder_grass_roughness_2k.png"
    p_r_1k = fol_a / "polder_grass_roughness_1k.png"
    Image.fromarray((r_arr * 255).astype(np.uint8), "L").save(p_r_2k, optimize=True)
    Image.open(p_r_2k).resize((1024, 1024), Image.Resampling.LANCZOS).save(p_r_1k, optimize=True)

    im_ao = Image.open(raw["ao"]).convert("L").resize((2048, 2048), Image.Resampling.LANCZOS)
    ao_arr = np.asarray(im_ao, dtype=np.float32) / 255.0
    p_ao_2k = fol_a / "polder_grass_ao_2k.png"
    p_ao_1k = fol_a / "polder_grass_ao_1k.png"
    im_ao.save(p_ao_2k, optimize=True)
    im_ao.resize((1024, 1024), Image.Resampling.LANCZOS).save(p_ao_1k, optimize=True)

    orm = np.stack([ao_arr, r_arr, np.zeros_like(r_arr)], axis=-1)
    p_orm_1k = fol_a / "polder_grass_orm_1k.png"
    Image.fromarray(np.clip(orm * 255, 0, 255).astype(np.uint8), "RGB").resize((1024, 1024), Image.Resampling.LANCZOS).save(p_orm_1k, optimize=True)

    # Encode 1K phone/web KTX2 (lightweight!)
    encode_ktx2(p_bc_1k, fol_w / "polder_grass_basecolor_1k.ktx2", "basecolor", has_alpha=False)
    encode_ktx2(p_n_1k, fol_w / "polder_grass_normal_1k.ktx2", "normal")
    encode_ktx2(p_orm_1k, fol_w / "polder_grass_orm_1k.ktx2", "orm")

    shutil.rmtree(src_dir, ignore_errors=True)
    print("Built CC0 polder grass PBR + 1K KTX2 and cleaned source cache")
    return {
        "source": {
            "provider": "Poly Haven",
            "asset_id": asset_id,
            "url": f"https://polyhaven.com/a/{asset_id}",
            "license": "CC0 1.0 Universal",
            "authors": list(info.get("authors", {}).keys()),
        },
        "scale_m": [2.0, 2.0],
        "sampled_footage_hex": {"bank_grass_IMG_2058": "#3f4629", "polder_IMG_2045": "#7b7b5c", "calibrated_albedo": "#4f5736"},
        "roughness_range": [0.80, 0.97],
        "blender_material": "mat_polder_grass",
        "files": {
            "png_2k": {
                "basecolor": "assets/env/foliage/polder_grass_basecolor_2k.png",
                "normal": "assets/env/foliage/polder_grass_normal_2k.png",
                "roughness": "assets/env/foliage/polder_grass_roughness_2k.png",
                "ao": "assets/env/foliage/polder_grass_ao_2k.png",
            },
            "ktx2_1k": {
                "basecolor": "app/public/env/foliage/polder_grass_basecolor_1k.ktx2",
                "normal": "app/public/env/foliage/polder_grass_normal_1k.ktx2",
                "orm": "app/public/env/foliage/polder_grass_orm_1k.ktx2",
            },
        },
    }


def build_reed_card_atlas() -> dict[str, Any]:
    """Generate a crisp 1024x1024 CC0 botanical winter Phragmites reed card atlas (RGBA + normal + roughness + KTX2).

    Colours sampled directly from the 30 Nov Zaan bank reeds (IMG_2058 / IMG_2065):
    dark olive-brown lower stems (#3f3520), golden-ochre dry winter culms & leaves (#8f794d - #a68f5e),
    silvery-buff feathery seed plumes (#b5a78b).
    """
    S = 1024
    # Render at 2x supersampling for crisp anti-aliased silhouettes and plumes
    W, H = S * 2, S * 2
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    height_img = Image.new("L", (W, H), 0)
    rough_img = Image.new("L", (W, H), 232)

    draw = ImageDraw.Draw(img)
    hdraw = ImageDraw.Draw(height_img)
    rdraw = ImageDraw.Draw(rough_img)

    rng = np.random.default_rng(271130)

    # 3 dense overlapping botanical reed clumps side by side across [0..W] so crossed cards look organic
    n_stems = 135
    stems = []
    for _ in range(n_stems):
        x_base = float(rng.uniform(0.03 * W, 0.97 * W))
        # Vary height: tall plumed reeds + medium leafy reeds + short broken reeds
        h_frac = float(rng.uniform(0.38, 0.93))
        lean = float(rng.uniform(-0.11, 0.11) * W)
        bend = float(rng.uniform(-0.04, 0.04) * W)
        thick = float(rng.uniform(4.5, 9.5))
        depth_shade = float(rng.uniform(0.62, 1.15))
        has_plume = (h_frac > 0.64) and (rng.random() < 0.68)
        stems.append((depth_shade, x_base, h_frac, lean, bend, thick, has_plume))

    # Draw back-to-front by depth_shade so bright foreground culms overlap dark inner stems
    stems.sort(key=lambda t: t[0])

    for depth_shade, x_base, h_frac, lean, bend, thick, has_plume in stems:
        y_base = H - 2
        y_top = H - int(h_frac * H)
        n_seg = 14
        pts = []
        for i in range(n_seg + 1):
            u = i / n_seg
            x = x_base + lean * (u ** 1.25) + bend * math.sin(u * math.pi)
            y = y_base - u * (y_base - y_top)
            pts.append((x, y, u))

        # Draw arched narrow reed leaves branching off stem nodes
        n_leaves = int(rng.integers(3, 7))
        for _ in range(n_leaves):
            idx = int(rng.integers(2, n_seg - 2))
            lx0, ly0, lu = pts[idx]
            side = -1.0 if rng.random() < 0.5 else 1.0
            llen = float(rng.uniform(0.07, 0.17) * W)
            droop = float(rng.uniform(0.03, 0.12) * H)
            lw = float(rng.uniform(5.0, 10.5))
            lpts = []
            for j in range(7):
                v = j / 6.0
                lx = lx0 + side * llen * v
                ly = ly0 - llen * 0.35 * v + droop * (v ** 1.8)
                lpts.append((lx, ly))
            # Leaf colour: golden-tan to olive-brown
            warm = float(rng.uniform(0.88, 1.12)) * depth_shade
            col_l = (
                int(np.clip(126 * warm * (0.72 + 0.35 * lu), 24, 215)),
                int(np.clip(108 * warm * (0.70 + 0.35 * lu), 22, 195)),
                int(np.clip(68 * warm * (0.65 + 0.35 * lu), 15, 145)),
                255,
            )
            for j in range(len(lpts) - 1):
                w_cur = max(2, int(lw * (1.0 - 0.72 * (j / 6.0))))
                draw.line([lpts[j], lpts[j + 1]], fill=col_l, width=w_cur)
                hdraw.line([lpts[j], lpts[j + 1]], fill=int(np.clip(145 * depth_shade, 40, 235)), width=w_cur)
                rdraw.line([lpts[j], lpts[j + 1]], fill=222, width=w_cur)

        # Draw main stem (darker damp olive-brown near waterline, warm golden-ochre higher up)
        for i in range(n_seg):
            x0, y0, u0 = pts[i]
            x1, y1, u1 = pts[i + 1]
            u = 0.5 * (u0 + u1)
            r = int(np.clip((68 + 82 * u) * depth_shade, 22, 220))
            g = int(np.clip((58 + 70 * u) * depth_shade, 20, 195))
            b = int(np.clip((34 + 44 * u) * depth_shade, 14, 140))
            w_cur = max(2, int(thick * (1.0 - 0.55 * u)))
            draw.line([(x0, y0), (x1, y1)], fill=(r, g, b, 255), width=w_cur)
            hdraw.line([(x0, y0), (x1, y1)], fill=int(np.clip(180 * depth_shade, 60, 250)), width=w_cur)
            rdraw.line([(x0, y0), (x1, y1)], fill=208, width=w_cur)

        # Feathery silvery-tan seed plume at the tip of tall winter reeds
        if has_plume:
            px0, py0, _ = pts[-1]
            p_dir = 1.0 if lean >= 0 else -1.0
            p_len = float(rng.uniform(0.06, 0.12) * H)
            for _ in range(28):
                t = float(rng.uniform(0.0, 1.0))
                spread = float(rng.uniform(-1.0, 1.0)) * (1.0 - 0.45 * t) * 34.0
                fx0 = px0 + p_dir * t * 22.0
                fy0 = py0 + t * p_len * 0.75
                fx1 = fx0 + spread + p_dir * float(rng.uniform(8.0, 28.0))
                fy1 = fy0 - float(rng.uniform(8.0, 32.0)) * (1.0 - 0.35 * t)
                ps = depth_shade * float(rng.uniform(0.88, 1.12))
                pcol = (
                    int(np.clip(164 * ps, 55, 228)),
                    int(np.clip(148 * ps, 48, 212)),
                    int(np.clip(118 * ps, 36, 185)),
                    235,
                )
                draw.line([(fx0, fy0), (fx1, fy1)], fill=pcol, width=3)
                hdraw.line([(fx0, fy0), (fx1, fy1)], fill=int(np.clip(165 * ps, 70, 235)), width=3)
                rdraw.line([(fx0, fy0), (fx1, fy1)], fill=244, width=3)

    # Downsample cleanly to 1024x1024
    rgba_1k = img.resize((S, S), Image.Resampling.LANCZOS)
    # Dilate RGB into transparent pixels slightly (prevents dark halo fringes during mipmapping!)
    arr_rgba = np.asarray(rgba_1k, dtype=np.uint8)
    rgb_dil = Image.fromarray(arr_rgba[..., :3], "RGB").filter(ImageFilter.MaxFilter(5))
    arr_rgb_dil = np.asarray(rgb_dil, dtype=np.uint8)
    alpha = arr_rgba[..., 3:4]
    clean_rgb = np.where(alpha > 20, arr_rgba[..., :3], arr_rgb_dil)
    final_rgba = np.concatenate([clean_rgb, alpha], axis=-1)

    fol_a = ENV_ASSETS / "foliage"
    fol_w = ENV_WEB / "foliage"
    p_bc = fol_a / "reed_card_basecolor_1k.png"
    Image.fromarray(final_rgba, "RGBA").save(p_bc, optimize=True)

    # Normal map from supersampled stem height field
    h_1k = np.asarray(height_img.resize((S, S), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    dx = (np.roll(h_1k, -1, axis=1) - np.roll(h_1k, 1, axis=1)) * 2.2
    dy = (np.roll(h_1k, -1, axis=0) - np.roll(h_1k, 1, axis=0)) * 2.2
    nx, ny, nz = -dx, dy, np.ones_like(dx)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    n_rgb = np.stack([nx * inv_l * 0.5 + 0.5, ny * inv_l * 0.5 + 0.5, nz * inv_l * 0.5 + 0.5], axis=-1)
    p_n = fol_a / "reed_card_normal_1k.png"
    Image.fromarray(np.clip(n_rgb * 255, 0, 255).astype(np.uint8), "RGB").save(p_n, optimize=True)

    p_r = fol_a / "reed_card_roughness_1k.png"
    rough_img.resize((S, S), Image.Resampling.LANCZOS).save(p_r, optimize=True)

    encode_ktx2(p_bc, fol_w / "reed_card_basecolor_1k.ktx2", "basecolor", has_alpha=True)
    encode_ktx2(p_n, fol_w / "reed_card_normal_1k.ktx2", "normal")
    encode_ktx2(p_r, fol_w / "reed_card_roughness_1k.ktx2", "roughness")
    print("Generated CC0 winter Phragmites reed card atlas (1K RGBA + normal + roughness + KTX2)")

    return {
        "source": {
            "provider": "Original procedural botanical synthesis (De Kat WP-15)",
            "license": "CC0 1.0 Universal",
            "colour_sampled_from": ["IMG_2058.jpeg (#3a3221 mass)", "IMG_2065.jpeg (#4d4129 mass, golden-tan winter culms & plumes)"],
        },
        "card_physical_m": [1.35, 1.45],
        "alpha_mode": "MASK",
        "alpha_cutoff": 0.42,
        "double_sided": True,
        "blender_material": "mat_zaan_reeds",
        "files": {
            "png_1k": {
                "basecolor": "assets/env/foliage/reed_card_basecolor_1k.png",
                "normal": "assets/env/foliage/reed_card_normal_1k.png",
                "roughness": "assets/env/foliage/reed_card_roughness_1k.png",
            },
            "ktx2_1k": {
                "basecolor": "app/public/env/foliage/reed_card_basecolor_1k.ktx2",
                "normal": "app/public/env/foliage/reed_card_normal_1k.ktx2",
                "roughness": "app/public/env/foliage/reed_card_roughness_1k.ktx2",
            },
        },
    }


def main() -> None:
    water_a = ENV_ASSETS / "water"
    water_w = ENV_WEB / "water"
    generate_water_ripple_normal(
        1024, seed=2065, aniso_x=0.65, aniso_y=1.65, strength=0.22,
        out_png=water_a / "zaan_ripples_normal_1k.png",
        out_ktx2=water_w / "zaan_ripples_normal_1k.ktx2",
    )
    generate_water_ripple_normal(
        1024, seed=2058, aniso_x=1.35, aniso_y=0.85, strength=0.16,
        out_png=water_a / "zaan_ripples_detail_normal_1k.png",
        out_ktx2=water_w / "zaan_ripples_detail_normal_1k.ktx2",
    )

    grass = build_polder_grass()
    reeds = build_reed_card_atlas()

    zaan_manifest = {
        "project": "De Kat (Zaanse Schans) — WP-15 The Zaan (Water, Bank Reeds, Polder Grass)",
        "water_level_z_m": -0.36,
        "water": {
            "description": "The Zaan river: opaque murky peat-olive shallow river water (#22251c deep absorption) reflecting the overcast grey Dutch sky (#878b93-#97a0af) across wind-driven capillary ripples.",
            "footage_samples": {
                "open_sky_reflection_IMG_2065": "#97a0af",
                "open_sky_reflection_IMG_2058": "#878b93",
                "mill_shadow_water_IMG_2065": "#262619",
            },
            "source": {
                "provider": "Original spectral wind-ripple normal synthesis (De Kat WP-15)",
                "license": "CC0 1.0 Universal",
            },
            "blender": {
                "material_name": "mat_zaan_water",
                "base_color_linear": [0.022, 0.026, 0.018],
                "base_color_srgb_hex": "#25291f",
                "roughness": 0.11,
                "ior": 1.333,
                "specular_ior_level": 0.55,
                "normal_tile_m": [3.2, 3.2],
                "normal_strength": 0.65,
                "detail_tile_m": [1.1, 1.1],
                "detail_strength": 0.42,
            },
            "threejs": {
                "material_type": "MeshPhysicalMaterial",
                "color": "#24281e",
                "roughness": 0.12,
                "metalness": 0.0,
                "ior": 1.333,
                "reflectivity": 0.58,
                "envMapIntensity": 1.15,
                "clearcoat": 0.35,
                "clearcoatRoughness": 0.07,
                "normalMap_url": "/env/water/zaan_ripples_normal_1k.ktx2",
                "normalRepeat_per_m": 0.3125,
                "normalScale": [0.58, 0.58],
                "detailNormalMap_url": "/env/water/zaan_ripples_detail_normal_1k.ktx2",
                "detailRepeat_per_m": 0.91,
                "wind_animation": {
                    "base_scroll_m_per_s": [0.20, 0.07],
                    "detail_scroll_m_per_s": [-0.12, 0.24],
                    "beaufort_scale_note": "Scale normalScale linearly from 0.18 (Bft 1) to 0.85 (Bft 6) and scroll speed with wind_m_s / 6.0",
                },
            },
            "files": {
                "png_1k": {
                    "normal": "assets/env/water/zaan_ripples_normal_1k.png",
                    "detail_normal": "assets/env/water/zaan_ripples_detail_normal_1k.png",
                },
                "ktx2_1k": {
                    "normal": "app/public/env/water/zaan_ripples_normal_1k.ktx2",
                    "detail_normal": "app/public/env/water/zaan_ripples_detail_normal_1k.ktx2",
                },
            },
        },
        "grass": grass,
        "reeds": {
            **reeds,
            "glb": "app/public/env/foliage/reed_clusters.glb",
            "blend": "blender/props/zaan_env.blend",
            "clusters": [
                {"name": "reed_cluster_tall", "height_m": 1.55, "width_m": 1.35, "lod0_tris": 36, "lod1_tris": 8, "use": "Main Zaan water-edge reed beds (foreground IMG_2058 / IMG_2065)"},
                {"name": "reed_cluster_medium", "height_m": 1.20, "width_m": 1.25, "lod0_tris": 24, "lod1_tris": 8, "use": "Mid-bank & jetty edge reed clumps"},
                {"name": "reed_cluster_edge", "height_m": 0.90, "width_m": 1.10, "lod0_tris": 18, "lod1_tris": 4, "use": "Sparse bank transition clumps into grass"},
            ],
        },
    }

    (ENV_ASSETS / "zaan.json").write_text(json.dumps(zaan_manifest, indent=2) + "\n")
    (ENV_WEB / "zaan.json").write_text(json.dumps(zaan_manifest, indent=2) + "\n")
    print("Wrote assets/env/zaan.json and app/public/env/zaan.json")


if __name__ == "__main__":
    main()
