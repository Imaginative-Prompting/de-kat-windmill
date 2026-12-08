#!/usr/bin/env python3
"""Build feathered, colour-harmonized top-layer projection blend maps & KTX2s (Desktop 1K + Phone 512)
for WP-24b:
  - Area (a) Drive Floor (IMG_2037): assets/materials/drive-projected/ + app/public/textures{,-phone}/drive-projected/
  - Area (b) Kapperij & Red Room (IMG_2053): assets/materials/kapperij-projected/ + app/public/textures{,-phone}/kapperij-projected/

Follows build_runner_projection_blend.py's exact feathering, RGB edge-bleeding, filmed normal derivation,
and linear tileable harmonization contract.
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
ASSETS = ROOT / "assets" / "materials"
DESKTOP_KTX2 = ROOT / "app" / "public" / "textures"
PHONE_KTX2 = ROOT / "app" / "public" / "textures-phone"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def bleed_rgb(rgb01: np.ndarray, valid_mask: np.ndarray, iters: int = 18) -> np.ndarray:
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


def derive_normal(rgb01: np.ndarray, valid_mask: np.ndarray, normal_rms: float = 15.0) -> np.ndarray:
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
    sel = valid_mask > 0.5
    if np.any(sel):
        rms = float(np.sqrt(np.mean(nx[sel] ** 2 + ny[sel] ** 2) * 0.5))
        tgt = normal_rms / 127.5
        nx = nx / max(rms, 1e-5) * tgt
        ny = ny / max(rms, 1e-5) * tgt
    nx = np.where(sel, nx, 0.0)
    ny = np.where(sel, ny, 0.0)
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > 0.65, np.sqrt(0.65 / np.maximum(m2, 1e-6)), 1.0)
    nx, ny = nx * sc, ny * sc
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.1, 1.0))
    return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1).astype(np.float32)


def encode_desktop_ktx2(png_p: Path, ktx_p: Path, is_normal: bool = False) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p), "-uastc", "-uastc_level", "2"]
    if is_normal:
        cmd += ["-normal_map", "-linear"]
    else:
        cmd += ["-uastc_rdo_l", "1.5"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def encode_phone_ktx2(png_p: Path, ktx_p: Path, is_normal: bool = False, res: int = 512) -> int:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(png_p)
    if im.size != (res, res):
        if im.mode == "RGBA":
            # Straight-channel downscale to keep crisp feathered alpha!
            arr = np.asarray(im, dtype=np.float32).reshape(res, im.size[1] // res, res, im.size[0] // res, 4).mean(axis=(1, 3))
            im = Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), "RGBA")
        else:
            im = im.resize((res, res), Image.Resampling.LANCZOS)
    tmp = ktx_p.with_suffix(".tmp.png")
    im.save(tmp, optimize=False)
    try:
        cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(tmp), "-output_file", str(ktx_p)]
        if is_normal:
            cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "9.0", "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0", "-ktx2_zstandard_level", "18", "-linear"]
        else:
            cmd += ["-q", "175"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    finally:
        if tmp.exists():
            tmp.unlink()
    return ktx_p.stat().st_size


def median_base_lin(rel_png: str) -> np.ndarray:
    im = np.asarray(Image.open(ROOT / rel_png).convert("RGB"), dtype=np.float32) / 255.0
    return np.median(srgb_to_lin(im).reshape(-1, 3), axis=0)


def process_area(area_slug: str, proj_dir: Path, specs: list[tuple[str, str, float, str]]) -> None:
    out_assets = ASSETS / area_slug
    out_desk = DESKTOP_KTX2 / area_slug
    out_phone = PHONE_KTX2 / area_slug
    out_assets.mkdir(parents=True, exist_ok=True)
    out_desk.mkdir(parents=True, exist_ok=True)
    out_phone.mkdir(parents=True, exist_ok=True)

    proj_manifest = json.loads((proj_dir / "manifest.json").read_text())
    entries: dict[str, Any] = {}
    phone_bytes = 0

    for bid, obj_name, fpx, base_png in specs:
        if obj_name not in proj_manifest.get("objects", {}):
            print(f"  [skip] {bid}: not present in {proj_dir / 'manifest.json'}")
            continue
        obj_entry = proj_manifest["objects"][obj_name]
        rgba = np.asarray(Image.open(proj_dir / obj_entry["albedo"]).convert("RGBA"), dtype=np.float32) / 255.0
        cov = np.asarray(Image.open(proj_dir / obj_entry["coverage"]).convert("L"), dtype=np.uint8)
        valid = (cov >= 128) & (rgba[..., 3] > 0.5)
        if not np.any(valid):
            continue

        rgb_bled = bleed_rgb(rgba[..., :3], valid, iters=18)
        dist = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
        max_d = float(dist.max())
        eff_f = min(fpx, max(3.0, max_d * 0.65))
        t = np.clip(dist / eff_f, 0.0, 1.0)
        alpha_soft = (t * t * (3.0 - 2.0 * t)).astype(np.float32)

        cov_lin = srgb_to_lin(rgba[..., :3])[valid]
        proj_med_lin = np.median(cov_lin, axis=0)
        base_med_lin = median_base_lin(base_png)
        base_gain = np.clip(proj_med_lin / np.maximum(base_med_lin, 0.01), 0.60, 1.75)

        norm_1k = derive_normal(rgb_bled, valid, normal_rms=15.0)
        albedo_rgba = np.dstack([rgb_bled, alpha_soft])

        p_alb = out_assets / f"{bid}_albedo_1k.png"
        p_nrm = out_assets / f"{bid}_normal_1k.png"
        Image.fromarray(np.clip(albedo_rgba * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(p_alb, optimize=True)
        Image.fromarray(np.clip(norm_1k * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(p_nrm, optimize=True)

        k_alb = out_desk / f"{bid}_albedo_1k.ktx2"
        k_nrm = out_desk / f"{bid}_normal_1k.ktx2"
        encode_desktop_ktx2(p_alb, k_alb, is_normal=False)
        encode_desktop_ktx2(p_nrm, k_nrm, is_normal=True)

        kp_alb = out_phone / f"{bid}_albedo.ktx2"
        kp_nrm = out_phone / f"{bid}_normal.ktx2"
        b_a = encode_phone_ktx2(p_alb, kp_alb, is_normal=False, res=512)
        b_n = encode_phone_ktx2(p_nrm, kp_nrm, is_normal=True, res=512)
        phone_bytes += b_a + b_n

        entries[bid] = {
            "object": obj_name,
            "uv_layer": proj_manifest["uvLayer"],
            "albedo_png": str(p_alb.relative_to(ROOT)),
            "normal_png": str(p_nrm.relative_to(ROOT)),
            "albedo_ktx2": str(k_alb.relative_to(ROOT)),
            "normal_ktx2": str(k_nrm.relative_to(ROOT)),
            "ktx2_phone": {
                "albedo": str(kp_alb.relative_to(ROOT)),
                "normal": str(kp_nrm.relative_to(ROOT)),
                "albedo_res": 512,
                "normal_res": 512,
            },
            "covered_texels": int(valid.sum()),
            "feather_px": round(eff_f, 1),
            "projected_median_srgb": to_hex(np.median(rgba[..., :3][valid], axis=0)),
            "base_tileable_png": base_png,
            "base_harmonize_gain_linear": [round(float(x), 3) for x in base_gain],
        }
        print(f"  [{area_slug}] {bid:16s}: {int(valid.sum()):6d} texels | feather={eff_f:4.1f}px | med={entries[bid]['projected_median_srgb']} | phone={(b_a+b_n)/1024:.0f} KB")

    manifest_out = {
        "about": f"WP-24b feathered camera-projection top-layer blends ({area_slug}), harmonized over WP-21 tileables.",
        "source_glb": proj_manifest["sourceGlb"],
        "source_glb_sha256": proj_manifest["sourceSha256"],
        "clip": proj_manifest["clip"],
        "uv_layer": proj_manifest["uvLayer"],
        "phone_tier_total_kb": round(phone_bytes / 1024.0, 1),
        "blends": entries,
    }
    (out_assets / "blend_manifest.json").write_text(json.dumps(manifest_out, indent=2) + "\n")
    print(f"Wrote {out_assets / 'blend_manifest.json'} (phone tier total: {phone_bytes/1024/1024:.2f} MB)")


def main() -> None:
    drive_specs = [
        ("stone-wheel-n", "part:stone-wheel-n", 10.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png"),
        ("stone-wheel-s", "part:stone-wheel-s", 10.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png"),
        ("lantern", "part:lantern", 8.0, "assets/materials/drive-oak-gears/warm-rim_basecolor_1k.png"),
        ("lower-wallower", "part:lower-wallower", 10.0, "assets/materials/drive-oak-gears/pale-dusted_basecolor_1k.png"),
        ("cam-wheel", "part:cam-wheel", 10.0, "assets/materials/drive-oak-gears/pale-dusted_basecolor_1k.png"),
        ("upright-shaft", "part:upright-shaft", 8.0, "assets/materials/drive-upright-shaft/basecolor_1k.png"),
        ("floor-1", "part:floor-1", 14.0, "assets/materials/drive-floor-boards/basecolor_1k.png"),
    ]
    kapperij_specs = [
        ("tub", "part:tub", 10.0, "assets/materials/chopping-tub/staves_basecolor_1k.png"),
        ("kapperij-frame", "part:kapperij-frame", 12.0, "assets/materials/kapperij-timber/beam_basecolor_1k.png"),
        ("stamperpotten", "part:stamperpotten", 10.0, "assets/materials/kapperij-timber/beam_basecolor_1k.png"),
        ("runner-s-1", "part:runner-s-1", 12.0, "assets/materials/red-room-pigment/runner-ochre_basecolor_1k.png"),
        ("runner-s-2", "part:runner-s-2", 12.0, "assets/materials/red-room-pigment/runner-ochre_basecolor_1k.png"),
        ("bed-s", "part:bed-s", 14.0, "assets/materials/red-room-pigment/bed-ochre_basecolor_1k.png"),
    ]
    if (ROOT / "local/projection/drive-floor/manifest.json").exists():
        process_area("drive-projected", ROOT / "local/projection/drive-floor", drive_specs)
    if (ROOT / "local/projection/kapperij-redroom/manifest.json").exists():
        process_area("kapperij-projected", ROOT / "local/projection/kapperij-redroom", kapperij_specs)


if __name__ == "__main__":
    main()
