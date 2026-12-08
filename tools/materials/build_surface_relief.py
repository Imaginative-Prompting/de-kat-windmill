"""Recover surface relief from the library's registered PBR maps.

One packed atlas per device tier. R is relative height, G is local cavity visibility,
B is roughness. The material's full normal map still supplies sub-texel grain.
The manifest records the estimated physical depth and the atlas slot for each variant.
"""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "app/public/textures/relief"
COLS, ROWS = 16, 8


def depth_mm(material, variant):
    name = f"{material}/{variant}"
    if any(key in name for key in ("skyline", "window-glass", "glazing", "signage", "plaque", "dekat-sign", "overlay")):
        return 0.0
    if "water" in name:
        return 12.0
    if "pantile" in name or "shed-roof" in name:
        return 22.0
    if "thatch" in name or "rope" in name:
        return 5.0
    if "iron" in name or "lamp" in name:
        return 0.7
    if "cloth" in name or "paint" in name:
        return 0.8
    if any(word in name for word in ("floor", "deck", "cladding", "boarding")):
        return 5.0
    return 2.8


def plane(path, mode, size):
    with Image.open(path) as src:
        return np.asarray(src.convert(mode).resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32) / 255


def reconstruct(files, source, size, projected):
    normal = plane(source / files["normal"], "RGB", size) * 2 - 1
    rough = plane(source / files["roughness"], "L", size)
    ao = plane(source / files["ao"], "L", size)
    # Screen rows run down. The library's input normals are OpenGL (+Y up).
    nz = np.maximum(normal[..., 2], 0.25)
    dx, dy = -normal[..., 0] / nz, normal[..., 1] / nz
    # Reflect a projection's edges before integration. Tileable UVs use periodic boundaries.
    if projected:
        dx = np.block([[dx, -dx[:, ::-1]], [dx[::-1], -dx[::-1, ::-1]]])
        dy = np.block([[dy, dy[:, ::-1]], [-dy[::-1], -dy[::-1, ::-1]]])
    kx = 2 * np.pi * np.fft.rfftfreq(dx.shape[1])[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(dx.shape[0])[:, None]
    # Screened Poisson integration: omit broad changes in exposure/shape already represented by geometry.
    denominator = kx*kx + ky*ky + (2*np.pi/(size*0.22))**2
    spectrum = -1j * (kx*np.fft.rfft2(dx) + ky*np.fft.rfft2(dy)) / denominator
    h = np.fft.irfft2(spectrum, s=dx.shape, axes=(0, 1))[:size, :size]
    low, high = np.quantile(h, (0.015, 0.985))
    # A genuinely smooth map stays smooth. Quantisation noise must never become a carved plate.
    h = np.clip((h - (low+high)*0.5) / max(high-low, 0.12) + 0.5, 0, 1)
    blur = gaussian_filter(h, size*0.023, mode="nearest" if projected else "wrap")
    cavity = np.clip(1-0.55*np.maximum(0,blur-h), 0.7, 1)
    return np.uint8(np.clip(np.stack((h, cavity * (0.82 + 0.18*ao), rough), axis=-1), 0, 1)*255+0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT, help="checkout holding the matching authored PNGs")
    args = parser.parse_args()
    cards = [json.loads(p.read_text()) for p in sorted((ROOT/"assets/materials").glob("*/material.json"))]
    # Variants with full-resolution height in their own ORM require no atlas cell.
    variants = [(m["id"], v) for m in cards for v in m["variants"] if not v.get("orm_height_mm")]
    if len(variants) > COLS*ROWS:
        raise ValueError("Expand the relief atlas grid for this library.")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    index = {"grid": [COLS, ROWS], "surfaces": {}}
    with tempfile.TemporaryDirectory(dir=PUBLIC) as work:
        tmp = Path(work)
        for tier, cell in [("phone", 128), ("desktop", 256)]:
            atlas = Image.new("RGB", (COLS*cell, ROWS*cell), (128,255,192))
            pad = cell//16
            for i, (material, v) in enumerate(variants):
                name = f"{material}/{v['id']}"
                depth = depth_mm(material, v["id"])
                index["surfaces"][name] = {"cell": i, "depth_mm": depth}
                fields = v["files"]["png_1k"]
                data = reconstruct(fields, args.source_root, cell-2*pad, material.endswith("-projected"))
                # Padding lets the GPU sample across the repeat at grazing angles without drawing another variant.
                data = np.pad(data, ((pad,pad),(pad,pad),(0,0)), mode="edge" if material.endswith("-projected") else "wrap")
                atlas.paste(Image.fromarray(data), ((i%COLS)*cell, (i//COLS)*cell))
            png, encoded = tmp/f"{tier}.png", tmp/f"{tier}.ktx2"
            atlas.save(png)
            subprocess.run(["basisu", "-ktx2", "-linear", "-mipmap", "-mip_linear", "-q", "150", "-comp_level", "1",
                            "-max_threads", "4", "-file", str(png), "-output_file", str(encoded)], check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["basisu", "-validate", str(encoded)], check=True, stdout=subprocess.DEVNULL)
            print(f"{tier}: {len(variants)} registered surfaces, {encoded.stat().st_size} bytes", flush=True)
        (tmp/"index.json").write_text(json.dumps(index, separators=(",", ":"))+"\n")
        for name in ["phone.ktx2", "desktop.ktx2", "index.json"]:
            os.replace(tmp/name, PUBLIC/name)


if __name__ == "__main__":
    main()
