#!/usr/bin/env python3
"""Build WP-08 PBR textures (2K + 1K PNG and KTX2) + material.json from CC0 sources & footage colours.

Usage:
  python3 tools/materials/build_pbr.py --batch 1
  python3 tools/materials/build_pbr.py --materials weathered-oak reed-thatch
  python3 tools/materials/build_pbr.py --all
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import MATERIALS, MATERIALS_BY_ID

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "assets" / "materials"
KTX2_DIR = ROOT / "app" / "public" / "textures"
SAMPLES_JSON = ROOT / "local" / "material-refs" / "colour_samples.json"

UA = {"User-Agent": "DeKatWindmillMaterialPipeline/1.0"}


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


def fetch_polyhaven(asset_id: str, cache_dir: Path) -> dict[str, Any]:
    """Download 2K maps for a Poly Haven CC0 texture asset."""
    adir = cache_dir / f"ph_{asset_id}"
    adir.mkdir(parents=True, exist_ok=True)
    meta_path = adir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        info = http_json(f"https://api.polyhaven.com/info/{asset_id}")
        files = http_json(f"https://api.polyhaven.com/files/{asset_id}")
        meta = {
            "provider": "Poly Haven",
            "asset_id": asset_id,
            "url": f"https://polyhaven.com/a/{asset_id}",
            "license": "CC0 1.0 Universal",
            "authors": list(info.get("authors", {}).keys()),
            "dimensions_mm": info.get("dimensions"),
            "files_raw": {},
        }
        want_maps = {
            "diffuse": ["Diffuse"],
            "normal": ["nor_gl"],
            "roughness": ["Rough"],
            "ao": ["AO"],
            "metallic": ["Metal"],
            "displacement": ["Displacement"],
        }
        for role, keys in want_maps.items():
            for k in keys:
                if k in files and "2k" in files[k]:
                    res_block = files[k]["2k"]
                    fmt = "png" if "png" in res_block else ("jpg" if "jpg" in res_block else None)
                    if fmt:
                        url = res_block[fmt]["url"]
                        fname = f"{asset_id}_{role}_2k.{fmt}"
                        meta["files_raw"][role] = {"url": url, "file": fname}
                        break
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    paths: dict[str, Path] = {}
    for role, info in meta["files_raw"].items():
        dst = adir / info["file"]
        download_file(info["url"], dst)
        paths[role] = dst
    meta["paths"] = paths
    return meta


def fetch_ambientcg(asset_id: str, cache_dir: Path) -> dict[str, Any]:
    """Download 2K-PNG (fallback 2K-JPG) zip for an ambientCG CC0 texture asset."""
    adir = cache_dir / f"acg_{asset_id}"
    adir.mkdir(parents=True, exist_ok=True)
    meta_path = adir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    else:
        data = http_json(f"https://ambientcg.com/api/v2/full_json?id={asset_id}&include=downloadData")
        asset = data["foundAssets"][0]
        downloads = asset["downloadFolders"]["default"]["downloadFiletypeCategories"]["zip"]["downloads"]
        chosen = None
        for pref in ("2K-PNG", "2K-JPG", "1K-PNG", "1K-JPG"):
            for d in downloads:
                if d.get("attribute") == pref:
                    chosen = d
                    break
            if chosen:
                break
        if chosen is None:
            raise RuntimeError(f"No 2K zip found for ambientCG {asset_id}")
        meta = {
            "provider": "ambientCG",
            "asset_id": asset_id,
            "url": f"https://ambientcg.com/view?id={asset_id}",
            "license": "CC0 1.0 Universal",
            "authors": ["Lennart Demes (ambientCG)"],
            "zip_attribute": chosen["attribute"],
            "zip_url": chosen["fullDownloadPath"],
            "zip_file": f"{asset_id}_{chosen['attribute']}.zip",
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    zpath = adir / meta["zip_file"]
    download_file(meta["zip_url"], zpath)

    extracted_dir = adir / "extracted"
    if not extracted_dir.exists() or not any(extracted_dir.iterdir()):
        extracted_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(extracted_dir)

    paths: dict[str, Path] = {}
    for p in sorted(extracted_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
            continue
        stem = p.stem.lower()
        if "_color" in stem:
            paths["diffuse"] = p
        elif "_normalgl" in stem:
            paths["normal"] = p
        elif "_roughness" in stem:
            paths["roughness"] = p
        elif "_ambientocclusion" in stem:
            paths["ao"] = p
        elif "_metalness" in stem:
            paths["metallic"] = p
        elif "_opacity" in stem:
            paths["opacity"] = p
        elif "_displacement" in stem:
            paths["displacement"] = p
    meta["paths"] = paths
    return meta


def fetch_source(src: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    if src["provider"] == "polyhaven":
        return fetch_polyhaven(src["asset_id"], cache_dir)
    if src["provider"] == "ambientcg":
        return fetch_ambientcg(src["asset_id"], cache_dir)
    raise ValueError(f"Unknown provider: {src['provider']}")


# ---------------------------------------------------------------------------
# Color & PBR image math
# ---------------------------------------------------------------------------

def hex_to_srgb01(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def load_rgb(path: Path, size: int = 2048) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def load_gray(path: Path, size: int = 2048) -> np.ndarray:
    im = Image.open(path).convert("L")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def save_rgb_png(arr: np.ndarray, path: Path) -> None:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path, optimize=True)


def save_rgba_png(arr: np.ndarray, path: Path) -> None:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="RGBA").save(path, optimize=True)


def save_gray_png(arr: np.ndarray, path: Path) -> None:
    u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode="L").save(path, optimize=True)


def normalize_normal_map(norm01: np.ndarray) -> np.ndarray:
    """Re-normalize an OpenGL normal map in [0, 1] space."""
    v = norm01 * 2.0 - 1.0
    v[..., 2] = np.maximum(v[..., 2], 0.05)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v / np.maximum(length, 1e-6)
    return np.clip(v * 0.5 + 0.5, 0.0, 1.0)


def blend_normals_rnm(n1_01: np.ndarray, n2_01: np.ndarray, weight: float = 0.5) -> np.ndarray:
    """Blend two OpenGL normal maps using partial-derivative blending."""
    a = n1_01 * 2.0 - 1.0
    b = n2_01 * 2.0 - 1.0
    xy = a[..., :2] * (1.0 - weight) + b[..., :2] * weight
    z = np.sqrt(np.clip(1.0 - np.sum(xy * xy, axis=-1, keepdims=True), 0.01, 1.0))
    v = np.concatenate([xy, z], axis=-1)
    return normalize_normal_map(v * 0.5 + 0.5)


def grade_albedo(
    src_srgb: np.ndarray,
    target_hex: str,
    chroma_preserve: float = 0.35,
    luma_contrast: float = 1.0,
) -> np.ndarray:
    """Colour-grade a CC0 sRGB texture toward target_hex while preserving natural grain & micro-variation.

    Works in linear RGB:
    - Computes source luminance Y and relative detail ratio (Y / mean(Y))^luma_contrast.
    - Blends source chromaticity deviation (src_lin / Y) with pure target chromaticity via chroma_preserve.
    - Scales cleanly so the median output colour matches target_hex in linear space.
    """
    src_lin = srgb_to_linear(src_srgb)
    tgt_lin = srgb_to_linear(hex_to_srgb01(target_hex))

    w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    src_y = np.sum(src_lin * w, axis=-1, keepdims=True)
    src_y_med = float(np.median(src_y))
    src_y_med = max(src_y_med, 0.02)

    # Relative luminance texture detail around 1.0
    rel_y = np.clip(src_y / src_y_med, 0.08, 2.8)
    rel_y = rel_y ** luma_contrast

    # Source local chromatic variation around its own median chromaticity
    src_med_rgb = np.maximum(np.median(src_lin.reshape(-1, 3), axis=0), 0.01)
    src_chroma_dev = (src_lin / np.maximum(src_y, 0.01)) / (src_med_rgb / src_y_med)
    src_chroma_dev = np.clip(src_chroma_dev, 0.6, 1.5)

    # Blend source local hue variation with uniform target chromaticity
    chroma_factor = (1.0 - chroma_preserve) + chroma_preserve * src_chroma_dev
    out_lin = tgt_lin[None, None, :] * rel_y * chroma_factor

    # Gentle soft-shoulder highlight clamp to keep PBR albedo physically valid
    out_lin = np.clip(out_lin, 0.008, 0.92)
    return linear_to_srgb(out_lin)


def remap_roughness(src_r: np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    """Remap a CC0 roughness map cleanly into [r_min, r_max] using 2nd-98th percentile normalization."""
    p2, p98 = np.percentile(src_r, [2, 98])
    if p98 - p2 < 1e-3:
        return np.full_like(src_r, 0.5 * (r_min + r_max))
    norm = np.clip((src_r - p2) / (p98 - p2), 0.0, 1.0)
    return np.clip(r_min + norm * (r_max - r_min), 0.04, 0.99)


def tile_array(arr: np.ndarray, reps: int, size: int = 2048) -> np.ndarray:
    """Tile a square texture reps x reps times and resample cleanly back to size x size."""
    small = max(64, size // reps)
    if arr.ndim == 2:
        im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), mode="L")
        im = im.resize((small, small), Image.Resampling.LANCZOS)
        sub = np.asarray(im, dtype=np.float32) / 255.0
        tiled = np.tile(sub, (reps, reps))
        out = Image.fromarray(np.clip(tiled * 255, 0, 255).astype(np.uint8), mode="L").resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(out, dtype=np.float32) / 255.0
    else:
        im = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), mode="RGB")
        im = im.resize((small, small), Image.Resampling.LANCZOS)
        sub = np.asarray(im, dtype=np.float32) / 255.0
        tiled = np.tile(sub, (reps, reps, 1))
        out = Image.fromarray(np.clip(tiled * 255, 0, 255).astype(np.uint8), mode="RGB").resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(out, dtype=np.float32) / 255.0


def periodic_fbm(size: int, freqs: list[tuple[int, int, float, float]]) -> np.ndarray:
    """Deterministic seamlessly-tileable 2D low-frequency field in [0, 1] for organic moss/dust/weathering."""
    t = np.linspace(0.0, 2.0 * math.pi, size, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(t, t, indexing="ij")
    acc = np.zeros((size, size), dtype=np.float32)
    amp_sum = 0.0
    for fx, fy, phase, amp in freqs:
        acc += amp * np.sin(fx * xx + fy * yy + phase)
        amp_sum += abs(amp)
    acc = (acc / max(amp_sum, 1e-5)) * 0.5 + 0.5
    return np.clip(acc, 0.0, 1.0)


def add_sailcloth_seams(
    albedo: np.ndarray,
    normal: np.ndarray,
    ao: np.ndarray,
    rough: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Add authentic vertical sailcloth breadth seam + subtle double-stitching along x=0 and x=0.5."""
    h, w, _ = albedo.shape
    xs = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)
    # Distance to nearest seam at x=0.0 or x=0.5
    d0 = np.minimum(xs, 1.0 - xs)
    d1 = np.abs(xs - 0.5)
    d = np.minimum(d0, d1)

    # Folded lap seam (~1.2 cm wide on 0.8 m tile => ~0.015 in UV)
    seam_mask = np.exp(-((d / 0.008) ** 2))
    groove = np.exp(-(((d - 0.009) / 0.0025) ** 2))

    # Darken slightly in seam crease, raise normal along seam edge
    albedo = albedo.copy()
    albedo *= (1.0 - 0.14 * groove[None, :, None] - 0.05 * seam_mask[None, :, None])
    ao = np.clip(ao * (1.0 - 0.22 * groove[None, :]), 0.0, 1.0)

    # Normal bump across seam
    nx_delta = np.where((xs < 0.02) | ((xs > 0.48) & (xs < 0.50)), 0.18, -0.18) * groove
    n = normal * 2.0 - 1.0
    n[..., 0] = np.clip(n[..., 0] + nx_delta[None, :], -0.95, 0.95)
    normal = normalize_normal_map(n * 0.5 + 0.5)
    return np.clip(albedo, 0.0, 1.0), normal, ao, rough


def encode_ktx2(png_path: Path, ktx2_path: Path, kind: str, size_tag: str, has_alpha: bool = False) -> None:
    """Encode a PNG to spec-valid KTX2 (Basis Universal) and validate it."""
    ktx2_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_path), "-output_file", str(ktx2_path)]
    if kind == "normal":
        # Normal maps MUST be UASTC linear (never ETC1S)
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind in ("roughness", "ao", "metallic", "orm"):
        # Linear PBR data maps: UASTC+Zstd preserves channel accuracy without chroma bleed
        cmd += ["-uastc", "-uastc_level", "1", "-uastc_rdo_l", "1.2", "-linear"]
    elif kind == "basecolor":
        if size_tag == "1k" and not has_alpha:
            # Compact ETC1S for 1K phone textures
            cmd += ["-q", "160"]
        else:
            # High-fidelity UASTC+Zstd for 2K desktop & RGBA alpha overlays
            cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.0"]
    else:
        raise ValueError(f"Unknown texture kind: {kind}")

    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    # Validate generated KTX2 file
    subprocess.run(["basisu", "-validate", str(ktx2_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def resize_2k_to_1k(src_png: Path, dst_png: Path, is_normal: bool = False) -> None:
    im = Image.open(src_png)
    im1k = im.resize((1024, 1024), Image.Resampling.LANCZOS)
    if is_normal:
        arr = np.asarray(im1k.convert("RGB"), dtype=np.float32) / 255.0
        arr = normalize_normal_map(arr)
        save_rgb_png(arr, dst_png)
    else:
        im1k.save(dst_png, optimize=True)


def build_material(spec: dict[str, Any], colour_samples: dict[str, Any]) -> dict[str, Any]:
    mid = spec["id"]
    mat_dir = ASSETS_DIR / mid
    src_cache = mat_dir / "source"
    ktx_dir = KTX2_DIR / mid
    mat_dir.mkdir(parents=True, exist_ok=True)
    ktx_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== [{spec['index']:02d}/15] Building {mid} ({spec['name']}) ===")
    primary = fetch_source(spec["source"], src_cache)
    secondary = fetch_source(spec["secondary_source"], src_cache) if "secondary_source" in spec else None

    p_paths = primary["paths"]
    s_paths = secondary["paths"] if secondary else {}

    # Load base 2K CC0 maps
    S = 2048
    if mid in ("chalk-dust-overlay", "pigment-stain-overlay"):
        # Primary is SurfaceImperfections (mask), secondary is Plaster (powdery base + normal + roughness)
        imp_path = p_paths.get("roughness") or p_paths.get("diffuse") or p_paths.get("opacity")
        mask_raw = load_gray(imp_path, S)
        # Normalize fine dust/splatter imperfection mask + multiply by organic low-frequency drift/stain patches
        p10, p95 = np.percentile(mask_raw, [12, 95])
        fine = np.clip((mask_raw - p10) / max(p95 - p10, 1e-3), 0.0, 1.0)
        if mid == "chalk-dust-overlay":
            drift = periodic_fbm(S, [(1, 0, 0.3, 0.45), (0, 1, 1.5, 0.40), (2, -1, 2.1, 0.30), (-2, 2, 0.7, 0.20)])
            # Distinct powdery chalk drifts (0.88 opaque) fading into wispy dusted wood (~0.10)
            combined = 0.52 * fine + 0.65 * drift
            alpha_mask = np.clip((combined - 0.18) / 0.72, 0.05, 0.92)
        else:
            splat = periodic_fbm(S, [(1, 1, 0.6, 0.45), (-2, 1, 1.9, 0.35), (2, -2, 0.4, 0.25), (3, 1, 2.6, 0.15)])
            # Concentrated pigment buildup (0.94 opaque) with organic stained timber edges (~0.12)
            combined = 0.48 * fine + 0.72 * splat
            alpha_mask = np.clip((combined - 0.16) / 0.68, 0.08, 0.94)

        src_albedo = load_rgb(s_paths["diffuse"], S)
        src_normal = normalize_normal_map(load_rgb(s_paths["normal"], S))
        src_rough = load_gray(s_paths["roughness"], S)
        src_ao = np.clip(1.0 - 0.15 * alpha_mask, 0.8, 1.0)
        src_metal = None
    else:
        src_albedo = load_rgb(p_paths["diffuse"], S)
        src_normal = normalize_normal_map(load_rgb(p_paths["normal"], S))
        src_rough = load_gray(p_paths["roughness"], S)
        src_ao = load_gray(p_paths["ao"], S) if "ao" in p_paths else np.ones((S, S), dtype=np.float32)
        src_metal = load_gray(p_paths["metallic"], S) if "metallic" in p_paths else None
        alpha_mask = None

    # Special secondary texture blends
    if mid == "weathered-oak" and secondary:
        # Blend aged dark_wood normal & roughness micro-weathering into grey_oak_veneer_01
        n2 = normalize_normal_map(load_rgb(s_paths["normal"], S))
        r2 = load_gray(s_paths["roughness"], S)
        ao2 = load_gray(s_paths["ao"], S) if "ao" in s_paths else np.ones((S, S), dtype=np.float32)
        src_normal = blend_normals_rnm(src_normal, n2, weight=0.45)
        src_rough = 0.55 * src_rough + 0.45 * r2
        src_ao = np.minimum(src_ao, 0.4 + 0.6 * ao2)

    if mid == "cotton-sailcloth":
        # Poly Haven rough_linen is 27 cm x 27 cm; tile 3x3 for an 80 cm sail breadth tile!
        src_albedo = tile_array(src_albedo, 3, S)
        src_normal = normalize_normal_map(tile_array(src_normal, 3, S))
        src_rough = tile_array(src_rough, 3, S)
        src_ao = tile_array(src_ao, 3, S)

    if mid == "reed-thatch":
        # Poly Haven thatch_roof_angled is 540 mm x 540 mm directional cut-butt reed; tile 3x3 = 1.62 m x 1.62 m!
        src_albedo = tile_array(src_albedo, 3, S)
        src_normal = normalize_normal_map(tile_array(src_normal, 3, S))
        src_rough = tile_array(src_rough, 3, S)
        src_ao = tile_array(src_ao, 3, S)

    # Calibrate roughness
    r_min, r_max = spec["pbr"]["roughness_range"]
    base_rough = remap_roughness(src_rough, r_min, r_max)

    # Metallic map (for cast-iron and wrought-iron)
    base_metal_val = float(spec["pbr"]["metallic"])
    has_metal_map = base_metal_val > 0.0
    if has_metal_map:
        if src_metal is not None:
            # Keep rust/scale lower metallic (~0.25) and bare iron metallic (~base_metal_val)
            metal_map = np.clip(0.25 + (base_metal_val - 0.25) * src_metal, 0.0, 0.98)
        else:
            metal_map = np.full((S, S), base_metal_val, dtype=np.float32)
    else:
        metal_map = np.zeros((S, S), dtype=np.float32)

    # Process each variant
    variants_out = []
    for var in spec["variants"]:
        vid = var["id"]
        prefix = "" if (len(spec["variants"]) == 1 and vid == "default") else f"{vid}_"

        albedo_v = src_albedo.copy()
        normal_v = src_normal.copy()
        rough_v = base_rough.copy()
        ao_v = src_ao.copy()

        # Colour grading per material category
        if mid in ("mill-paint-greens", "sail-lattice-wood"):
            # Alkyd painted timber: subtle wood grain variation, high paint colour fidelity
            albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.10, luma_contrast=0.35)
        elif mid == "cotton-sailcloth":
            if vid == "orange-white":
                # Alternating traditional Dutch summer orange & off-white canvas stripes (4 panels per 0.8 m tile)
                orange_canvas = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.18, luma_contrast=0.85)
                white_canvas = grade_albedo(albedo_v, var["stripe_srgb_hex"], chroma_preserve=0.12, luma_contrast=0.75)
                xs = np.linspace(0.0, 1.0, S, endpoint=False, dtype=np.float32)
                stripe = ((np.floor(xs * 2.0).astype(np.int32)) % 2 == 0).astype(np.float32)
                # Soft 2px woven edge transition
                albedo_v = stripe[None, :, None] * orange_canvas + (1.0 - stripe[None, :, None]) * white_canvas
            else:
                albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.22, luma_contrast=0.90)
            albedo_v, normal_v, ao_v, rough_v = add_sailcloth_seams(albedo_v, normal_v, ao_v, rough_v)
        elif mid == "weathered-oak":
            if vid == "chalk-dusted":
                # Pale grey-brown weathered oak heavily dusted with chalk in crevices & patchy surface wear (IMG_2036/2037)
                base_oak = grade_albedo(albedo_v, spec["pbr"]["target_srgb_hex"], chroma_preserve=0.22, luma_contrast=0.90)
                chalk_col = srgb_to_linear(hex_to_srgb01(var["chalk_srgb_hex"]))[None, None, :]
                oak_lin = srgb_to_linear(base_oak)
                # Chalk collects in grain grooves (low AO / darker checks) + broad patchy floor/drive dust
                crevice = np.clip((0.92 - ao_v) * 2.2, 0.0, 1.0)
                patch = periodic_fbm(S, [(1, 0, 0.4, 0.4), (0, 1, 1.7, 0.35), (2, 1, 2.3, 0.3), (-1, 2, 0.9, 0.25), (3, -2, 1.1, 0.15)])
                dust_mask = np.clip(0.28 + 0.36 * patch + 0.35 * crevice, 0.0, 0.78)
                albedo_v = linear_to_srgb(oak_lin * (1.0 - dust_mask[..., None]) + chalk_col * dust_mask[..., None])
                rough_v = np.clip(rough_v * (1.0 - 0.55 * dust_mask) + 0.95 * (0.55 * dust_mask), 0.78, 0.97)
            else:
                # Clean weathered oak for cap & upper floors (pale cool-neutral aged oak)
                albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.22, luma_contrast=0.92)
        elif mid == "reed-thatch":
            # Warm weathered Dutch brown directional reed stems + subtle horizontal bundle course shading + moss/weathering patches
            base_reed = grade_albedo(albedo_v, spec["pbr"]["target_srgb_hex"], chroma_preserve=0.35, luma_contrast=1.08)
            reed_lin = srgb_to_linear(base_reed)

            # Subtle horizontal bundle-course weathering bands (~5 courses per 1.62 m = ~32 cm courses) + vertical rain streaks
            t_y = np.linspace(0.0, 2.0 * math.pi, S, endpoint=False, dtype=np.float32)
            t_x = np.linspace(0.0, 2.0 * math.pi, S, endpoint=False, dtype=np.float32)
            course_wave = (0.5 + 0.5 * np.sin(5.0 * t_y + 0.4 * np.sin(3.0 * t_y)))[:, None]
            streak = periodic_fbm(S, [(3, 0, 0.5, 0.45), (5, 1, 1.8, 0.30), (-4, 1, 2.7, 0.25)])
            moss_field = periodic_fbm(S, [(1, 1, 0.2, 0.45), (-2, 1, 1.9, 0.35), (2, -2, 0.8, 0.25), (3, 2, 2.4, 0.15)])
            moss_mask = np.clip((moss_field - 0.54) / 0.34, 0.0, 1.0) * 0.42
            # Subtle silvery bleached tips on sun/rain weathered patches
            silver_mask = np.clip((streak - 0.62) / 0.32, 0.0, 1.0) * 0.20

            moss_lin = srgb_to_linear(hex_to_srgb01(var.get("moss_srgb_hex", "#4a5136")))[None, None, :]
            silver_lin = srgb_to_linear(hex_to_srgb01("#736b60"))[None, None, :]
            # Modulate bundle course shadow (~12% subtle variation across courses)
            course_mod = (0.91 + 0.16 * course_wave)[..., None]
            reed_lin = reed_lin * course_mod
            reed_lin = reed_lin * (1.0 - moss_mask[..., None]) + moss_lin * moss_mask[..., None]
            reed_lin = reed_lin * (1.0 - silver_mask[..., None]) + silver_lin * silver_mask[..., None]
            albedo_v = linear_to_srgb(np.clip(reed_lin, 0.008, 0.90))
            # Slightly rougher in mossy patches, crisp directional variation along stems
            rough_v = np.clip(rough_v + 0.05 * moss_mask - 0.04 * (1.0 - course_wave), 0.80, 0.99)

            if vid == "netted":
                # Composite CC0 ambientCG Net004A tiled 7x7 over 1.62 m (~23 cm net tile -> ~2-3 cm mesh cells, like IMG_2040/2046!)
                net_op = load_gray(s_paths["opacity"], S)
                net_n = normalize_normal_map(load_rgb(s_paths["normal"], S))
                net_op_t = tile_array(net_op, 7, S)
                net_n_t = normalize_normal_map(tile_array(net_n, 7, S))
                net_alpha = np.clip((net_op_t - 0.14) / 0.62, 0.0, 1.0) * 0.85
                net_col = hex_to_srgb01(var["net_srgb_hex"])[None, None, :]
                net_var = 0.85 + 0.30 * np.mean(albedo_v, axis=-1, keepdims=True)
                net_rgb = np.clip(net_col * net_var, 0.0, 1.0)
                a_lin = srgb_to_linear(albedo_v)
                n_lin = srgb_to_linear(net_rgb)
                blended_lin = a_lin * (1.0 - net_alpha[..., None]) * np.array([0.82, 0.94, 0.84], dtype=np.float32) + n_lin * net_alpha[..., None]
                albedo_v = linear_to_srgb(blended_lin)
                rough_v = rough_v * (1.0 - net_alpha) + 0.56 * net_alpha
                ao_v = np.clip(ao_v * (1.0 - 0.14 * net_alpha), 0.0, 1.0)
                n_base = normal_v * 2.0 - 1.0
                n_net = net_n_t * 2.0 - 1.0
                n_mix = n_base * (1.0 - 0.60 * net_alpha[..., None]) + n_net * (0.60 * net_alpha[..., None])
                normal_v = normalize_normal_map(n_mix * 0.5 + 0.5)
        elif mid in ("cast-iron", "wrought-iron"):
            albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.50, luma_contrast=1.0)
        elif mid == "black-tarred-boarding":
            albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.25, luma_contrast=0.85)
        elif mid == "red-pantiles":
            albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.55, luma_contrast=1.05)
        elif mid in ("chalk-dust-overlay", "pigment-stain-overlay"):
            albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.18, luma_contrast=0.55)
        else:
            albedo_v = grade_albedo(albedo_v, var["target_srgb_hex"], chroma_preserve=0.45, luma_contrast=1.0)

        # Save 2K & 1K PNGs + encode KTX2
        has_alpha = alpha_mask is not None
        p_bc_2k = mat_dir / f"{prefix}basecolor_2k.png"
        p_bc_1k = mat_dir / f"{prefix}basecolor_1k.png"
        if has_alpha:
            rgba = np.concatenate([albedo_v, alpha_mask[..., None]], axis=-1)
            save_rgba_png(rgba, p_bc_2k)
        else:
            save_rgb_png(albedo_v, p_bc_2k)
        resize_2k_to_1k(p_bc_2k, p_bc_1k, is_normal=False)

        p_n_2k = mat_dir / f"{prefix}normal_2k.png"
        p_n_1k = mat_dir / f"{prefix}normal_1k.png"
        save_rgb_png(normal_v, p_n_2k)
        resize_2k_to_1k(p_n_2k, p_n_1k, is_normal=True)

        p_r_2k = mat_dir / f"{prefix}roughness_2k.png"
        p_r_1k = mat_dir / f"{prefix}roughness_1k.png"
        save_gray_png(rough_v, p_r_2k)
        resize_2k_to_1k(p_r_2k, p_r_1k)

        p_ao_2k = mat_dir / f"{prefix}ao_2k.png"
        p_ao_1k = mat_dir / f"{prefix}ao_1k.png"
        save_gray_png(ao_v, p_ao_2k)
        resize_2k_to_1k(p_ao_2k, p_ao_1k)

        p_orm_2k = mat_dir / f"{prefix}orm_2k.png"
        p_orm_1k = mat_dir / f"{prefix}orm_1k.png"
        orm = np.stack([ao_v, rough_v, metal_map], axis=-1)
        save_rgb_png(orm, p_orm_2k)
        resize_2k_to_1k(p_orm_2k, p_orm_1k)

        file_map = {
            "png_2k": {
                "basecolor": str(p_bc_2k.relative_to(ROOT)),
                "normal": str(p_n_2k.relative_to(ROOT)),
                "roughness": str(p_r_2k.relative_to(ROOT)),
                "ao": str(p_ao_2k.relative_to(ROOT)),
                "orm": str(p_orm_2k.relative_to(ROOT)),
            },
            "png_1k": {
                "basecolor": str(p_bc_1k.relative_to(ROOT)),
                "normal": str(p_n_1k.relative_to(ROOT)),
                "roughness": str(p_r_1k.relative_to(ROOT)),
                "ao": str(p_ao_1k.relative_to(ROOT)),
                "orm": str(p_orm_1k.relative_to(ROOT)),
            },
            "ktx2_2k": {},
            "ktx2_1k": {},
        }

        if has_metal_map:
            p_m_2k = mat_dir / f"{prefix}metallic_2k.png"
            p_m_1k = mat_dir / f"{prefix}metallic_1k.png"
            save_gray_png(metal_map, p_m_2k)
            resize_2k_to_1k(p_m_2k, p_m_1k)
            file_map["png_2k"]["metallic"] = str(p_m_2k.relative_to(ROOT))
            file_map["png_1k"]["metallic"] = str(p_m_1k.relative_to(ROOT))

        # Encode KTX2 (desktop 2K + phone 1K)
        encode_jobs = [
            ("basecolor", p_bc_2k, ktx_dir / f"{prefix}basecolor_2k.ktx2", "2k"),
            ("basecolor", p_bc_1k, ktx_dir / f"{prefix}basecolor_1k.ktx2", "1k"),
            ("normal", p_n_2k, ktx_dir / f"{prefix}normal_2k.ktx2", "2k"),
            ("normal", p_n_1k, ktx_dir / f"{prefix}normal_1k.ktx2", "1k"),
            ("roughness", p_r_2k, ktx_dir / f"{prefix}roughness_2k.ktx2", "2k"),
            ("roughness", p_r_1k, ktx_dir / f"{prefix}roughness_1k.ktx2", "1k"),
            ("ao", p_ao_2k, ktx_dir / f"{prefix}ao_2k.ktx2", "2k"),
            ("ao", p_ao_1k, ktx_dir / f"{prefix}ao_1k.ktx2", "1k"),
            ("orm", p_orm_2k, ktx_dir / f"{prefix}orm_2k.ktx2", "2k"),
            ("orm", p_orm_1k, ktx_dir / f"{prefix}orm_1k.ktx2", "1k"),
        ]
        if has_metal_map:
            encode_jobs += [
                ("metallic", mat_dir / f"{prefix}metallic_2k.png", ktx_dir / f"{prefix}metallic_2k.ktx2", "2k"),
                ("metallic", mat_dir / f"{prefix}metallic_1k.png", ktx_dir / f"{prefix}metallic_1k.ktx2", "1k"),
            ]
        for kind, src_p, dst_k, stag in encode_jobs:
            encode_ktx2(src_p, dst_k, kind, stag, has_alpha=(has_alpha and kind == "basecolor"))
            file_map[f"ktx2_{stag}"][kind] = str(dst_k.relative_to(ROOT))

        # Compute achieved median albedo hex for verification
        med_rgb = np.median(albedo_v.reshape(-1, 3), axis=0)
        med_hex = "#{:02x}{:02x}{:02x}".format(*(int(round(float(v) * 255)) for v in med_rgb))
        print(f"  variant={vid:14s} target={var['target_srgb_hex']} achieved={med_hex} ktx2={len(encode_jobs)} validated")

        variants_out.append({
            "id": vid,
            "label": var["label"],
            "blender_name": var["blender_name"],
            "target_srgb_hex": var["target_srgb_hex"],
            "achieved_median_srgb_hex": med_hex,
            "files": file_map,
        })

    # Collect provenance & footage colour samples
    sources_record = [
        {
            "role": "primary",
            "provider": primary["provider"],
            "asset_id": primary["asset_id"],
            "url": primary["url"],
            "license": primary["license"],
            "authors": primary.get("authors", []),
            "source_dimensions_mm": primary.get("dimensions_mm"),
        }
    ]
    if secondary:
        sources_record.append({
            "role": spec["secondary_source"].get("role", "secondary"),
            "provider": secondary["provider"],
            "asset_id": secondary["asset_id"],
            "url": secondary["url"],
            "license": secondary["license"],
            "authors": secondary.get("authors", []),
            "source_dimensions_mm": secondary.get("dimensions_mm"),
        })

    footage_refs = []
    for sk in spec["footage_sample_keys"]:
        if sk in colour_samples:
            s = colour_samples[sk]
            footage_refs.append({
                "sample_key": sk,
                "source_file": s["source_file"],
                "crop_norm": s["crop_norm"],
                "sampled_srgb_hex": s["srgb_hex"],
                "sampled_linear_rgb": s["linear_rgb"],
                "note": s["note"],
            })

    manifest = {
        "index": spec["index"],
        "batch": spec["batch"],
        "id": mid,
        "name": spec["name"],
        "where_used": spec["where_used"],
        "contract_parts": spec["contract_parts"],
        "scale_m": spec["scale_m"],
        "scale_notes": spec["scale_notes"],
        "sources": sources_record,
        "colour_references": footage_refs,
        "footage_ref_image": spec["footage_ref_image"],
        "footage_ref_box": spec["footage_ref_box"],
        "pbr": spec["pbr"],
        "variants": variants_out,
        "blender_library": "blender/materials/windmill_materials.blend",
        "ktx2_encoding": {
            "tool": "basisu 2.50.0",
            "desktop_2k": "UASTC LDR 4x4 + Zstandard supercompression, mipmaps, sRGB (basecolor) / linear (normal, roughness, ao, orm, metallic)",
            "phone_1k": "ETC1S q=160 (opaque basecolor) / UASTC+Zstd (RGBA basecolor & linear PBR/normal maps), mipmaps",
        },
    }
    (mat_dir / "material.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # Disk housekeeping (the review rule): remove downloaded raw CC0 originals/zips once processed;
    # every source URL & asset_id is recorded in material.json and re-downloadable.
    if src_cache.exists():
        shutil.rmtree(src_cache)
    return manifest


def write_catalog() -> None:
    """Write a top-level catalog.json summarizing all built materials."""
    entries = []
    for m in MATERIALS:
        p = ASSETS_DIR / m["id"] / "material.json"
        if p.exists():
            d = json.loads(p.read_text())
            entries.append({
                "index": d["index"],
                "id": d["id"],
                "name": d["name"],
                "scale_m": d["scale_m"],
                "alpha_mode": d["pbr"]["alpha_mode"],
                "double_sided": d["pbr"]["double_sided"],
                "variants": [
                    {
                        "id": v["id"],
                        "blender_name": v["blender_name"],
                        "ktx2_2k": v["files"]["ktx2_2k"],
                        "ktx2_1k": v["files"]["ktx2_1k"],
                    }
                    for v in d["variants"]
                ],
                "manifest": f"assets/materials/{d['id']}/material.json",
            })
    cat = {
        "project": "De Kat (Zaanse Schans) — WP-08 PBR Material Library",
        "license_summary": "All source textures CC0 1.0 Universal (Poly Haven, ambientCG); colour-graded from the 30 Nov 2026 De Kat footage",
        "blender_library": "blender/materials/windmill_materials.blend",
        "materials": entries,
    }
    (ASSETS_DIR / "catalog.json").write_text(json.dumps(cat, indent=2) + "\n")
    (KTX2_DIR / "manifest.json").write_text(json.dumps(cat, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, choices=[1, 2, 3, 4], help="Build one batch of ~4 materials")
    ap.add_argument("--materials", nargs="+", help="Build specific material IDs")
    ap.add_argument("--all", action="store_true", help="Build all 15 materials")
    args = ap.parse_args()

    colour_samples = json.loads(SAMPLES_JSON.read_text()) if SAMPLES_JSON.exists() else {}

    if args.materials:
        selected = [MATERIALS_BY_ID[m] for m in args.materials]
    elif args.batch:
        selected = [m for m in MATERIALS if m["batch"] == args.batch]
    elif args.all:
        selected = MATERIALS
    else:
        ap.error("Specify --batch N, --materials ..., or --all")

    for spec in selected:
        build_material(spec, colour_samples)
    write_catalog()
    print(f"\nBuilt {len(selected)} material(s) and updated catalog.json")


if __name__ == "__main__":
    main()
