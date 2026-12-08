#!/usr/bin/env python3
"""Build the `weathered-oak/chalk-whitened` variant (`mat_weathered_oak_chalk_whitened`)
for the north chalk-runner carriage timber (part:runner-frame-n yoke, tie beams, diagonal
brace, scraper post, and part:sweeps-n).

Unlike `weathered-oak/chalk-dusted` (which keeps vertical faces dark brown #6d543e and
only dusts up-facing Normal.Z > 0.42 ledges), the runner carriage rotates continuously
inside the champagne-chalk dust cloud and is coated pale chalk-whitened oak on every face
(IMG_2036 f3/f57/f273 yoke median #c8ae92..#dabca2 under warm tungsten -> D65
albedo #c6baa4 with oak grain softly visible through the matte chalk crust).

Outputs:
  - 2K + 1K PNGs in assets/materials/weathered-oak/chalk-whitened_*_{2k,1k}.png
  - 2K + 1K desktop KTX2 in app/public/textures/weathered-oak/
  - Compact 512 phone KTX2 in app/public/textures-phone/weathered-oak/ (~130 KB total)
  - 128 px preview KTX2 in app/public/textures-preview/weathered-oak/
  - Updates assets/materials/weathered-oak/material.json and assets/materials/catalog.json
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OAK_DIR = ROOT / "assets" / "materials" / "weathered-oak"
CHALK_DIR = ROOT / "assets" / "materials" / "chalk-dust-overlay"
TEX_DIR = ROOT / "app" / "public" / "textures" / "weathered-oak"
PHONE_DIR = ROOT / "app" / "public" / "textures-phone" / "weathered-oak"
PREV_DIR = ROOT / "app" / "public" / "textures-preview" / "weathered-oak"
CATALOG_JSON = ROOT / "assets" / "materials" / "catalog.json"

TARGET_SRGB = np.array([0xC6, 0xBA, 0xA4], dtype=np.float32) / 255.0  # #c6baa4
TARGET_HEX = "#c6baa4"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def box_downscale(arr: np.ndarray, out_res: int, is_srgb: bool = False) -> np.ndarray:
    h, w = arr.shape[:2]
    if (h, w) == (out_res, out_res):
        return arr
    work = srgb_to_lin(arr) if is_srgb else arr
    f = h // out_res
    if h % out_res == 0 and w % out_res == 0:
        if work.ndim == 3:
            res = work.reshape(out_res, f, out_res, f, work.shape[2]).mean(axis=(1, 3))
        else:
            res = work.reshape(out_res, f, out_res, f).mean(axis=(1, 3))
    else:
        im = Image.fromarray(np.clip(work * 255.0 + 0.5, 0, 255).astype(np.uint8))
        res = np.asarray(im.resize((out_res, out_res), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return lin_to_srgb(res) if is_srgb else res


def save_png(arr: np.ndarray, path: Path, mode: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(u8, mode).save(path, optimize=True)


def encode_uastc(src_png: Path, dst_ktx2: Path, is_linear: bool, rdo_l: float = 1.0) -> int:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "basisu", "-ktx2", "-mipmap", "-file", str(src_png), "-output_file", str(dst_ktx2),
        "-uastc", "-uastc_level", "2",
        "-uastc_rdo_l", str(rdo_l), "-ktx2_zstandard_level", "18",
    ]
    if is_linear:
        cmd.append("-linear")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dst_ktx2.stat().st_size


def encode_etc1s(src_png: Path, dst_ktx2: Path, quality: int, is_linear: bool) -> int:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "basisu", "-ktx2", "-mipmap", "-file", str(src_png), "-output_file", str(dst_ktx2),
        "-q", str(quality),
    ]
    if is_linear:
        cmd.append("-linear")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return dst_ktx2.stat().st_size


def encode_tight_normal_phone(src_arr_2k: np.ndarray, dst_ktx2: Path, res: int = 512, rdo_l: float = 12.0) -> int:
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    arr = box_downscale(src_arr_2k, res, is_srgb=False)
    vn = arr * 2.0 - 1.0
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
    arr = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
    tmp = dst_ktx2.with_suffix(".tmp.png")
    save_png(arr, tmp, "RGB")
    try:
        cmd = [
            "basisu", "-ktx2", "-mipmap", "-file", str(tmp), "-output_file", str(dst_ktx2),
            "-uastc", "-uastc_level", "2",
            "-uastc_rdo_l", str(rdo_l), "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0",
            "-ktx2_zstandard_level", "18", "-linear",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["basisu", "-validate", str(dst_ktx2)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dst_ktx2.stat().st_size


def main() -> None:
    # Load 2K oak base maps and 2K champagne-chalk overlay maps
    oak_rgb = np.asarray(Image.open(OAK_DIR / "default_basecolor_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    oak_nrm = np.asarray(Image.open(OAK_DIR / "default_normal_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    oak_rgh = np.asarray(Image.open(OAK_DIR / "default_roughness_2k.png").convert("L"), dtype=np.float32) / 255.0
    oak_ao = np.asarray(Image.open(OAK_DIR / "default_ao_2k.png").convert("L"), dtype=np.float32) / 255.0

    chk_rgba = np.asarray(Image.open(CHALK_DIR / "basecolor_2k.png").convert("RGBA"), dtype=np.float32) / 255.0
    chk_rgb = chk_rgba[..., :3]
    chk_alpha = chk_rgba[..., 3]
    chk_nrm = np.asarray(Image.open(CHALK_DIR / "normal_2k.png").convert("RGB"), dtype=np.float32) / 255.0
    chk_rgh = np.asarray(Image.open(CHALK_DIR / "roughness_2k.png").convert("L"), dtype=np.float32) / 255.0

    # Linear-space blend: pale chalk crust across all faces, thickest in rough grain pores & patches,
    # letting warm aged oak fibres softly read through ridges just like IMG_2036 yoke timber.
    oak_lin = srgb_to_lin(oak_rgb)
    chk_lin = srgb_to_lin(chk_rgb)
    oak_luma = 0.2126 * oak_lin[..., 0] + 0.7152 * oak_lin[..., 1] + 0.0722 * oak_lin[..., 2]
    luma_lo, luma_hi = np.percentile(oak_luma, [5, 95])
    grain_norm = np.clip((oak_luma - luma_lo) / max(luma_hi - luma_lo, 1e-4), 0.0, 1.0)

    # Slight pale-oak wood bleaching + heavy powdery chalk mask (0.62..0.88)
    bleached_oak_lin = np.clip(oak_lin * np.array([2.25, 2.30, 2.35], dtype=np.float32), 0.0, 1.0)
    chalk_cov = np.clip(0.66 + 0.14 * (1.0 - grain_norm) + 0.10 * (chk_alpha - np.median(chk_alpha)), 0.56, 0.90)
    out_lin = bleached_oak_lin * (1.0 - chalk_cov[..., None]) + chk_lin * chalk_cov[..., None]

    # Calibrate median sRGB cleanly to TARGET_SRGB (#c6baa4) in linear space while keeping natural wood grain contrast
    target_lin = srgb_to_lin(TARGET_SRGB)
    med_lin = np.median(out_lin.reshape(-1, 3), axis=0)
    out_lin = np.clip(out_lin * (target_lin / np.maximum(med_lin, 1e-4)), 0.0, 1.0)
    out_srgb_2k = lin_to_srgb(out_lin)

    achieved_med = np.median(out_srgb_2k.reshape(-1, 3), axis=0)
    achieved_hex = "#{:02x}{:02x}{:02x}".format(*(achieved_med * 255.0 + 0.5).astype(int))
    print(f"Basecolor median sRGB: {achieved_hex} (target {TARGET_HEX})")

    # Normal: blend oak timber grain (70%) + chalk micro-grain (30%) and renormalize
    vn_oak = oak_nrm * 2.0 - 1.0
    vn_chk = chk_nrm * 2.0 - 1.0
    vn = np.stack([
        0.70 * vn_oak[..., 0] + 0.30 * vn_chk[..., 0],
        0.70 * vn_oak[..., 1] + 0.30 * vn_chk[..., 1],
        0.70 * vn_oak[..., 2] + 0.30 * vn_chk[..., 2],
    ], axis=-1)
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
    out_nrm_2k = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)

    # Roughness: powdery matte chalk-whitened timber (0.84..0.96)
    out_rgh_2k = np.clip(0.32 * oak_rgh + 0.68 * chk_rgh, 0.84, 0.96)

    # AO: slightly lifted in crevices where white chalk fills splits (0.58..1.0)
    out_ao_2k = np.clip(0.68 * oak_ao + 0.32, 0.58, 1.0)

    def make_orm(ao: np.ndarray, rgh: np.ndarray) -> np.ndarray:
        return np.stack([ao, rgh, np.zeros_like(ao)], axis=-1)

    out_orm_2k = make_orm(out_ao_2k, out_rgh_2k)

    # Save 2K & 1K PNGs + desktop KTX2
    for res_tag, dim in (("2k", 2048), ("1k", 1024)):
        bc = out_srgb_2k if dim == 2048 else box_downscale(out_srgb_2k, dim, is_srgb=True)
        nm = out_nrm_2k if dim == 2048 else box_downscale(out_nrm_2k, dim, is_srgb=False)
        if dim != 2048:
            v = nm * 2.0 - 1.0
            v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
            nm = np.clip(v * 0.5 + 0.5, 0.0, 1.0)
        rg = out_rgh_2k if dim == 2048 else box_downscale(out_rgh_2k, dim, is_srgb=False)
        ao = out_ao_2k if dim == 2048 else box_downscale(out_ao_2k, dim, is_srgb=False)
        orm = make_orm(ao, rg)

        p_bc = OAK_DIR / f"chalk-whitened_basecolor_{res_tag}.png"
        p_nm = OAK_DIR / f"chalk-whitened_normal_{res_tag}.png"
        p_rg = OAK_DIR / f"chalk-whitened_roughness_{res_tag}.png"
        p_ao = OAK_DIR / f"chalk-whitened_ao_{res_tag}.png"
        p_orm = OAK_DIR / f"chalk-whitened_orm_{res_tag}.png"

        save_png(bc, p_bc, "RGB")
        save_png(nm, p_nm, "RGB")
        save_png(rg, p_rg, "L")
        save_png(ao, p_ao, "L")
        save_png(orm, p_orm, "RGB")

        if res_tag == "2k":
            encode_uastc(p_bc, TEX_DIR / "chalk-whitened_basecolor_2k.ktx2", is_linear=False)
            encode_uastc(p_nm, TEX_DIR / "chalk-whitened_normal_2k.ktx2", is_linear=True)
            encode_uastc(p_rg, TEX_DIR / "chalk-whitened_roughness_2k.ktx2", is_linear=True)
            encode_uastc(p_ao, TEX_DIR / "chalk-whitened_ao_2k.ktx2", is_linear=True)
            encode_uastc(p_orm, TEX_DIR / "chalk-whitened_orm_2k.ktx2", is_linear=True)
        else:
            encode_etc1s(p_bc, TEX_DIR / "chalk-whitened_basecolor_1k.ktx2", quality=160, is_linear=False)
            encode_uastc(p_nm, TEX_DIR / "chalk-whitened_normal_1k.ktx2", is_linear=True)
            encode_uastc(p_rg, TEX_DIR / "chalk-whitened_roughness_1k.ktx2", is_linear=True)
            encode_uastc(p_ao, TEX_DIR / "chalk-whitened_ao_1k.ktx2", is_linear=True)
            encode_uastc(p_orm, TEX_DIR / "chalk-whitened_orm_1k.ktx2", is_linear=True)

    # Compact phone 512 tier + preview 128 tier
    bc_512 = box_downscale(out_srgb_2k, 512, is_srgb=True)
    orm_512 = make_orm(box_downscale(out_ao_2k, 512), box_downscale(out_rgh_2k, 512))
    tmp_bc512 = PHONE_DIR / "_tmp_bc512.png"
    tmp_orm512 = PHONE_DIR / "_tmp_orm512.png"
    save_png(bc_512, tmp_bc512, "RGB")
    save_png(orm_512, tmp_orm512, "RGB")
    try:
        sz_bc = encode_etc1s(tmp_bc512, PHONE_DIR / "chalk-whitened_basecolor.ktx2", quality=160, is_linear=False)
        sz_orm = encode_etc1s(tmp_orm512, PHONE_DIR / "chalk-whitened_orm.ktx2", quality=160, is_linear=True)
        sz_nm = encode_tight_normal_phone(out_nrm_2k, PHONE_DIR / "chalk-whitened_normal.ktx2", res=512, rdo_l=12.0)
    finally:
        for t in (tmp_bc512, tmp_orm512):
            if t.exists():
                t.unlink()
    print(f"Phone 512 tier sizes: basecolor={sz_bc/1024:.1f} KB, orm={sz_orm/1024:.1f} KB, normal={sz_nm/1024:.1f} KB (total={(sz_bc+sz_orm+sz_nm)/1024:.1f} KB)")

    bc_128 = box_downscale(out_srgb_2k, 128, is_srgb=True)
    orm_128 = make_orm(box_downscale(out_ao_2k, 128), box_downscale(out_rgh_2k, 128))
    tmp_bc128 = PREV_DIR / "_tmp_bc128.png"
    tmp_orm128 = PREV_DIR / "_tmp_orm128.png"
    save_png(bc_128, tmp_bc128, "RGB")
    save_png(orm_128, tmp_orm128, "RGB")
    try:
        encode_etc1s(tmp_bc128, PREV_DIR / "chalk-whitened_basecolor.ktx2", quality=140, is_linear=False)
        encode_etc1s(tmp_orm128, PREV_DIR / "chalk-whitened_orm.ktx2", quality=140, is_linear=True)
    finally:
        for t in (tmp_bc128, tmp_orm128):
            if t.exists():
                t.unlink()

    # Update assets/materials/weathered-oak/material.json and assets/materials/catalog.json
    variant_entry = {
        "id": "chalk-whitened",
        "label": "Pale chalk-whitened oak carriage timber (all-over chalk crust over oak grain, for north runner frame & sweeps)",
        "blender_name": "mat_weathered_oak_chalk_whitened",
        "target_srgb_hex": TARGET_HEX,
        "achieved_median_srgb_hex": achieved_hex,
        "files": {
            "png_2k": {
                "basecolor": "assets/materials/weathered-oak/chalk-whitened_basecolor_2k.png",
                "normal": "assets/materials/weathered-oak/chalk-whitened_normal_2k.png",
                "roughness": "assets/materials/weathered-oak/chalk-whitened_roughness_2k.png",
                "ao": "assets/materials/weathered-oak/chalk-whitened_ao_2k.png",
                "orm": "assets/materials/weathered-oak/chalk-whitened_orm_2k.png",
            },
            "png_1k": {
                "basecolor": "assets/materials/weathered-oak/chalk-whitened_basecolor_1k.png",
                "normal": "assets/materials/weathered-oak/chalk-whitened_normal_1k.png",
                "roughness": "assets/materials/weathered-oak/chalk-whitened_roughness_1k.png",
                "ao": "assets/materials/weathered-oak/chalk-whitened_ao_1k.png",
                "orm": "assets/materials/weathered-oak/chalk-whitened_orm_1k.png",
            },
            "ktx2_2k": {
                "basecolor": "app/public/textures/weathered-oak/chalk-whitened_basecolor_2k.ktx2",
                "normal": "app/public/textures/weathered-oak/chalk-whitened_normal_2k.ktx2",
                "roughness": "app/public/textures/weathered-oak/chalk-whitened_roughness_2k.ktx2",
                "ao": "app/public/textures/weathered-oak/chalk-whitened_ao_2k.ktx2",
                "orm": "app/public/textures/weathered-oak/chalk-whitened_orm_2k.ktx2",
            },
            "ktx2_1k": {
                "basecolor": "app/public/textures/weathered-oak/chalk-whitened_basecolor_1k.ktx2",
                "normal": "app/public/textures/weathered-oak/chalk-whitened_normal_1k.ktx2",
                "roughness": "app/public/textures/weathered-oak/chalk-whitened_roughness_1k.ktx2",
                "ao": "app/public/textures/weathered-oak/chalk-whitened_ao_1k.ktx2",
                "orm": "app/public/textures/weathered-oak/chalk-whitened_orm_1k.ktx2",
            },
            "ktx2_phone": {
                "resolution": 512,
                "normal_resolution": 512,
                "basecolor": "app/public/textures-phone/weathered-oak/chalk-whitened_basecolor.ktx2",
                "normal": "app/public/textures-phone/weathered-oak/chalk-whitened_normal.ktx2",
                "orm": "app/public/textures-phone/weathered-oak/chalk-whitened_orm.ktx2",
            },
            "ktx2_preview": {
                "resolution": 128,
                "basecolor": "app/public/textures-preview/weathered-oak/chalk-whitened_basecolor.ktx2",
                "orm": "app/public/textures-preview/weathered-oak/chalk-whitened_orm.ktx2",
            },
        },
        "up_facing_chalk_overlay": {
            "overlay_material_id": "chalk-dust-overlay",
            "normal_z_from": 0.48,
            "normal_z_to": 0.88,
            "strength": 0.35,
        },
    }

    man_path = OAK_DIR / "material.json"
    man = json.loads(man_path.read_text())
    if "sweeps-n" not in man.get("contract_parts", []):
        man["contract_parts"].append("sweeps-n")
    variants = [v for v in man["variants"] if v["id"] != "chalk-whitened"]
    variants.append(variant_entry)
    man["variants"] = variants

    # Add IMG_2036 yoke beam footage provenance entry if not already present
    clips = man.setdefault("footage_provenance", {}).setdefault("calibration_clips", [])
    if not any(c.get("region") == "north runner carriage yoke beam (chalk-whitened oak)" for c in clips):
        clips.append({
            "clip": "IMG_2036.mov",
            "frame": 57,
            "time_s": 1.9,
            "region": "north runner carriage yoke beam (chalk-whitened oak)",
            "box_px": [900, 100, 1750, 270],
            "sampled_hex": "#c8ae92",
        })
    man_path.write_text(json.dumps(man, indent=2) + "\n")

    cat = json.loads(CATALOG_JSON.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "weathered-oak":
            cat["materials"][i] = man
            break
    CATALOG_JSON.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Updated {man_path} and {CATALOG_JSON} (weathered-oak now has {len(man['variants'])} variants).")


if __name__ == "__main__":
    main()
