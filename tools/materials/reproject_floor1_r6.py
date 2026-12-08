#!/usr/bin/env python3
"""Release 6 — Re-project drive-projected/floor-1 onto the model build's R6 Drop 1 (5f3eb73) flush-hole floor-1 mesh.

Rasterizes exact UV0 world coordinates of part:floor-1 from blender/out/mill-grey.glb, projects clean
IMG_2037 floor views (excluding visitors, yellow apron & railing pickets), blends seamlessly with
footage-derived drive-floor-boards pine planks (zero smear or hole-edge stretch), and declares
drive-floor-boards/default as its detail partner for the app's detail blend.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
CAM_PATH = ROOT / "local/projection/drive-floor/cameras.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, recolor_wood, srgb_to_lin, tileable_fbm
from rework_release6_redroom import extract_prim_data, rasterize_world_pos_nrm, rodrigues_to_mat, save_variant


def main() -> None:
    print("=== [Release 6] Re-projecting drive-projected/floor-1 onto 5f3eb73 flush-hole floor-1 ===")
    gltf, bin_data = load_glb(GLB_PATH)
    cam_doc = json.loads(CAM_PATH.read_text())
    K = np.asarray(cam_doc["K"], dtype=np.float64)

    pw, nw, uv, tri = extract_prim_data(gltf, bin_data, "part:floor-1", "floor-1")
    pbuf, nbuf, valid = rasterize_world_pos_nrm(pw, nw, uv, tri, size=1024)
    print(f"  floor-1 valid UV0 texels: {int(valid.sum())}")

    # Load crisp drive-floor-boards tileable pine planks (tiled 4x across ~8 m octagon floor -> exact 2.0 m plank scale!)
    dfb = ASSETS / "drive-floor-boards"
    def tile4(path, mode):
        im = Image.open(path).convert(mode).resize((256, 256), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.float32) / 255.0
        return np.tile(a, (4, 4, 1) if a.ndim == 3 else (4, 4))

    plank_bc = tile4(dfb / "basecolor_1k.png", "RGB")
    plank_nm = tile4(dfb / "normal_1k.png", "RGB")
    plank_rg = tile4(dfb / "roughness_1k.png", "L")
    plank_ao = tile4(dfb / "ao_1k.png", "L")

    # Project floor-1 from solved drive-floor frames (preferring tilted floor frames + f00246)
    S = 1024
    acc_lin = np.zeros((S, S, 3), dtype=np.float64)
    acc_w = np.zeros((S, S), dtype=np.float64)
    for fr in cam_doc["frames"]:
        img_p = ROOT / fr["file_rel"]
        if not img_p.exists():
            continue
        fkey = fr["key"]
        if fkey not in ("f00354", "f00363", "f00246", "ref2037"):
            continue
        img = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.float32) / 255.0
        H, W, _ = img.shape
        R_cv = rodrigues_to_mat(fr["rvec"])
        t_cv = np.asarray(fr["tvec"], dtype=np.float64)
        cam_pos = -R_cv.T @ t_cv

        pc = pbuf @ R_cv.T + t_cv[None, None, :]
        z = pc[..., 2]
        u = K[0, 0] * (pc[..., 0] / np.maximum(z, 1e-4)) + K[0, 2]
        v = K[1, 1] * (pc[..., 1] / np.maximum(z, 1e-4)) + K[1, 2]

        vdir = cam_pos[None, None, :] - pbuf
        vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-8)
        cos_inc = np.sum(nbuf * vdir, axis=-1)

        # Top-facing floor planks only (nbuf.z > 0.5)
        ok = valid & (nbuf[..., 2] > 0.5) & (z > 0.8) & (z < 6.8) & (u >= 30) & (u < W - 30) & (v >= 30) & (v < H - 30) & (cos_inc > 0.22)
        if fkey in ("f00354", "f00363"):
            # Tilted floor frames: exclude upper visitors, apron & fence slats
            ok &= (v > 0.50 * H)
        else:
            # Level frames: exclude fence/apron foreground clutter
            ok &= (v > 0.78 * H) & ((u < 0.34 * W) | (u > 0.80 * W))

        ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
        vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
        samp = img[vi, ui]
        r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
        # Exclude bright yellow apron, vivid blue visitor jacket, and crushed shadows
        ok &= ~((r_c > 0.52) & (g_c > 0.40) & (b_c < 0.22))
        ok &= ~((b_c > 0.30) & (b_c > 1.3 * r_c))
        lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
        ok &= (lum > 0.12) & (lum < 0.88)

        w_f = np.where(ok, np.clip(cos_inc, 0.0, 1.0) ** 2 * (1.3 if fkey in ("f00354", "f00363") else 0.7), 0.0)
        acc_lin += srgb_to_lin(samp) * w_f[..., None]
        acc_w += w_f

    cov = acc_w > 1e-5
    print(f"  floor-1 projected texels: {int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1.0):.1f}%)")

    # Warm chalk-dusted oak/pine base matching drive floor in IMG_2037 (#7d6954) with subtle chalk foot-traffic drift
    drift = np.clip(0.5 + 0.30 * tileable_fbm(S, 20379, [(3.0, 3.0, 0.6), (9.0, 9.0, 0.4)]), 0.0, 1.0)
    chalk_c = np.array([0.76, 0.71, 0.64], dtype=np.float32)[None, None, :]
    base_bc = recolor_wood(plank_bc, "#7c6752", contrast=1.02)
    dust_w = np.clip(0.08 + 0.18 * drift, 0.05, 0.28) * (nbuf[..., 2] > 0.5).astype(np.float32)
    base_bc = np.clip(base_bc * (1.0 - dust_w[..., None]) + chalk_c * dust_w[..., None], 0.03, 0.90)

    if cov.sum() > 200:
        proj_lin = np.zeros_like(acc_lin)
        proj_lin[cov] = acc_lin[cov] / acc_w[cov, None]
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.49, 0.41, 0.33], dtype=np.float32))
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.55, 2.2)
        proj_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.02, 0.88))
        # Infuse crisp plank grain HF detail into projected patches
        pl_l = 0.2126 * plank_bc[..., 0] + 0.7152 * plank_bc[..., 1] + 0.0722 * plank_bc[..., 2]
        pl_hf = pl_l / np.maximum(gaussian_filter(pl_l, sigma=5.0), 0.08)
        proj_crisp = np.clip(proj_srgb * (0.60 + 0.40 * pl_hf[..., None]), 0.02, 0.90).astype(np.float32)
        proj_bled = bleed_channels(proj_crisp, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.62
        out_bc = np.clip(base_bc * (1.0 - a[..., None]) + proj_bled * a[..., None], 0.02, 0.90).astype(np.float32)
    else:
        out_bc = base_bc.astype(np.float32)

    out_bc = bleed_channels(out_bc, valid, iters=16)
    out_rg = np.clip(0.76 + 0.14 * plank_rg + 0.08 * dust_w, 0.68, 0.95).astype(np.float32)
    out_ao = np.clip(0.84 + 0.16 * plank_ao, 0.72, 1.0).astype(np.float32)
    save_variant(
        "drive-projected", "floor-1", True, out_bc, plank_nm, out_rg, out_ao, ph_c=1024, ph_n=512,
        detail={"material": "drive-floor-boards", "variant": "default", "strength": 1.0},
    )
    print("Done re-projecting drive-projected/floor-1!")


if __name__ == "__main__":
    main()
