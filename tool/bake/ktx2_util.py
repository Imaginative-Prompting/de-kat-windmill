"""HDR-to-sRGB-PNG & KTX2 (Basis Universal) encoding helpers for baked lightmaps.

Generalized from the bake's blender/bake/ktx2_util.py (WP-22, De Kat).

Zero external Python dependencies beyond numpy (works inside Blender's bundled Python AND system Python).

Encoding design for Three.js MeshStandardMaterial.lightMap:
  - Cycles DIFFUSE (direct+indirect, color=False) outputs linear irradiance / pi.
  - We find a clean HDR peak scale `hdr_scale` (so values up to `hdr_scale` survive without clipping).
  - Normalized linear value `v = clamp(L / hdr_scale, 0, 1)` is encoded with sRGB transfer into 8-bit PNG
    (giving ~10-bit shadow precision and hardware GPU sRGB-to-linear decode with zero custom shader code).
  - BasisU compresses:
      * 2K desktop: UASTC LDR 4x4 + Zstandard supercompression, mipmaps, sRGB (rdo_l=1.0)
      * 1K phone:   UASTC LDR 4x4 + Zstandard supercompression, mipmaps, sRGB (rdo_l=2.0, ~615-1060 KB/area;
                    eliminates ETC1S 4x4 mauve/green chroma mottling on low-texel-density interior walls)
  - In Three.js:
      tex.colorSpace = THREE.SRGBColorSpace;
      mat.lightMap = tex;
      mat.lightMapIntensity = hdr_scale * Math.PI;
"""
from __future__ import annotations

import math
import struct
import subprocess
import zlib
from pathlib import Path
import numpy as np


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Standard IEC 61966-2-1 linear-to-sRGB transfer curve on [0, 1]."""
    x = np.clip(lin, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Standard IEC 61966-2-1 sRGB-to-linear transfer curve on [0, 1]."""
    x = np.clip(srgb, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def write_png_rgb(path: Path, u8_rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 RGB numpy array to a valid 8-bit RGB PNG (no PIL required)."""
    assert u8_rgb.dtype == np.uint8 and u8_rgb.ndim == 3 and u8_rgb.shape[2] == 3
    h, w, _ = u8_rgb.shape
    path.parent.mkdir(parents=True, exist_ok=True)

    # Prepend filter byte 0 (None) to every scanline
    raw = np.zeros((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 1:] = u8_rgb.reshape(h, w * 3)
    compressed = zlib.compress(raw.tobytes(), level=6)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", compressed) + chunk(b"IEND", b"")
    path.write_bytes(png)


def downsample_box_linear(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Physically correct area-average downsample of linear float array (H, W, C) to (out_h, out_w, C)."""
    h, w, c = arr.shape
    if h == out_h and w == out_w:
        return arr.copy()
    if h % out_h == 0 and w % out_w == 0:
        fh, fw = h // out_h, w // out_w
        return arr.reshape(out_h, fh, out_w, fw, c).mean(axis=(1, 3))
    # General bilinear fallback
    ys = np.linspace(0, h - 1, out_h)
    xs = np.linspace(0, w - 1, out_w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    top = arr[y0][:, x0] * (1 - wx) + arr[y0][:, x1] * wx
    bot = arr[y1][:, x0] * (1 - wx) + arr[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def choose_hdr_scale(
    lin_rgb: np.ndarray,
    valid_mask: np.ndarray | None = None,
    percentile: float = 99.8,
    max_scale: float | None = 3.5,
) -> float:
    """Choose a clean HDR encoding ceiling from linear lightmap data (minimum 1.0).

    Capping max_scale prevents unseen bright exterior faces (on interior areas that include
    part:shed or part:thatch) from inflating hdr_scale to 9..21x and crushing dark interior
    shadows into 1..4 LSBs where ETC1S 1K quantization shows chroma blocks.
    """
    vals = lin_rgb[valid_mask] if valid_mask is not None and np.any(valid_mask) else lin_rgb.reshape(-1, 3)
    if vals.size == 0:
        return 1.0
    peak = float(np.percentile(vals, percentile))
    scale = max(1.0, math.ceil(peak * 4.0) / 4.0)
    if max_scale is not None:
        scale = min(scale, float(max_scale))
    return round(scale, 3)


def save_lightmap_pngs(
    lin_rgb_top_down: np.ndarray,
    hdr_scale: float,
    out_2k_png: Path,
    out_1k_png: Path,
    res_phone: int = 1024,
) -> dict:
    """Encode linear HDR lightmap (H, W, 3) top-down to 2K and 1K sRGB 8-bit PNGs."""
    srgb_2k = linear_to_srgb(lin_rgb_top_down / hdr_scale)
    u8_2k = np.clip(np.round(srgb_2k * 255.0), 0, 255).astype(np.uint8)
    write_png_rgb(out_2k_png, u8_2k)

    lin_1k = downsample_box_linear(lin_rgb_top_down, res_phone, res_phone)
    srgb_1k = linear_to_srgb(lin_1k / hdr_scale)
    u8_1k = np.clip(np.round(srgb_1k * 255.0), 0, 255).astype(np.uint8)
    write_png_rgb(out_1k_png, u8_1k)

    return {
        "hdr_scale": hdr_scale,
        "threejs_lightMapIntensity": round(hdr_scale * math.pi, 6),
        "clipped_fraction": float(np.mean(lin_rgb_top_down > hdr_scale)),
    }


def encode_ktx2_lightmap(png_path: Path, ktx2_path: Path, variant: str) -> int:
    """Encode an sRGB lightmap PNG to spec-valid KTX2 via basisu and validate it.

    variant:
      - '2k': UASTC LDR 4x4 + Zstandard supercompression (rdo_l=1.0), mipmaps, sRGB
      - '1k': UASTC LDR 4x4 + Zstandard supercompression (rdo_l=2.0), mipmaps, sRGB
              (eliminates ETC1S 4x4 mauve/green chroma mottling across all 5 areas while
               staying well inside WP-29 phone budgets: ~4.1 MB total across all 5 areas)
    Returns output file size in bytes.
    """
    ktx2_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_path), "-output_file", str(ktx2_path)]
    if variant == "1k":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "2.0"]
    elif variant == "2k":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.0"]
    else:
        raise ValueError(f"Unknown lightmap variant: {variant}")

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"basisu encode failed ({png_path}): {proc.stderr}\n{proc.stdout}")

    val = subprocess.run(["basisu", "-validate", str(ktx2_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if val.returncode != 0:
        raise RuntimeError(f"basisu validate failed ({ktx2_path}): {val.stderr}\n{val.stdout}")

    return ktx2_path.stat().st_size
