#!/usr/bin/env python3
"""Release 7 — Single-pass re-projection of exterior-projected/stage-skirt onto 40882ee
(moved visitor door Flat 1 -> Flat 2, new closed door on Flat 4, preserving all R7 upgrades on
stage-deck, thatch-body, shed-walls, shed-roof, cam-wheel, runner-n-2, stage-door-blue, skyline-360).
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
CAM_PATH = ROOT / "local/projection/exterior/cameras.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
from reproject_drop2_stage_r6 import (
    extract_ext_prim,
    project_exterior_cams,
    rasterize_ext_uv0,
)
from rework_release6_drive_gears import (
    bleed_channels,
    lin_to_srgb,
    load_glb,
    recolor_wood,
    srgb_to_lin,
    tileable_fbm,
)
from rework_release6_redroom import save_variant


def main() -> None:
    gltf, bin_data = load_glb(GLB_PATH)
    cams = json.loads(CAM_PATH.read_text())
    S = 1024

    print("--- R7 exterior-projected/stage-skirt (40882ee: door Flat 2 + Flat 4) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:weeg", "stage-skirt")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)
    proj_lin, cov = project_exterior_cams(pbuf, nbuf, valid, cams, ["i2051_f0195", "i2042_f0093"], role="stage-skirt")
    print(f"  stage-skirt valid={int(valid.sum())} projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    sk_bc = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    sk_nm = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    sk_rg = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    sk_ao = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    base_sk = recolor_wood(sk_bc, "#bdeeb5", contrast=0.90)
    sk_pat = tileable_fbm(S, 20515, [(4.0, 2.0, 0.6), (12.0, 6.0, 0.4)]) * 0.05
    base_sk = np.clip(base_sk * (1.0 + sk_pat[..., None]), 0.05, 0.96).astype(np.float32)

    if cov.sum() > 200:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.74, 0.93, 0.71], dtype=np.float32))
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.4)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.15, 0.96)).astype(np.float32)
        p_bled = bleed_channels(p_srgb, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.55
        sk_out_bc = np.clip(base_sk * (1.0 - a[..., None]) + p_bled * a[..., None], 0.05, 0.96).astype(np.float32)
    else:
        sk_out_bc = base_sk

    plinth_mask = valid & (pbuf[..., 2] < 7.265)
    if plinth_mask.sum() > 50:
        print(f"  stage-skirt plinth pixels painted dark tarred charcoal: {int(plinth_mask.sum())}")
        plinth_col = np.array([0.11, 0.105, 0.10], dtype=np.float32)[None, None, :]
        sk_out_bc[plinth_mask] = plinth_col * (1.0 + 0.08 * sk_pat[plinth_mask, None])

    sk_out_bc = bleed_channels(sk_out_bc, valid, iters=18)
    sk_out_rg = np.clip(0.58 + 0.14 * sk_rg, 0.48, 0.76).astype(np.float32)
    sk_out_ao = np.clip(0.90 + 0.10 * sk_ao, 0.80, 1.0).astype(np.float32)
    save_variant(
        "exterior-projected", "stage-skirt", True, sk_out_bc, sk_nm, sk_out_rg, sk_out_ao, ph_c=512, ph_n=512,
        detail={"material": "ext-mill-paint", "variant": "skirt-green", "strength": 1.0},
    )

    ep_p = ASSETS / "exterior-projected/material.json"
    ep = json.loads(ep_p.read_text())
    ep.setdefault("footage_provenance", {})["release7_stage_skirt_reprojection"] = {
        "method": "Re-projected exterior-projected/stage-skirt onto 40882ee (visitor door moved Flat 1 -> Flat 2, closed door added on Flat 4) from solved i2051_f0195 + i2042_f0093 cameras, masking dark frames, red brackets, and green netting.",
        "source_glb": "blender/out/mill-grey.glb (40882ee)",
    }
    ep_p.write_text(json.dumps(ep, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = ep
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Done R7 stage-skirt re-projection!")


if __name__ == "__main__":
    main()
