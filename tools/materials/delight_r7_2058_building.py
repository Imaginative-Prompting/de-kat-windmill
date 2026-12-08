#!/usr/bin/env python3
"""Release 7 Item (1) — De-light IMG_2058's projected building charts against final stage-exterior bake (38a6ef6).

Diagnosis on review/engine/proof-r6-final/2058 (eroded building mask n=59,098 px; overall app p50=41.6 vs the footage's 30.1):
  - shed-walls (63.6% of mask, PNG top half row < 512 = East & North walls): app p50=36.7 vs the footage's 28.1 (1.31x)
  - shed-roof  (15.5% of mask, PNG top half row < 512 = East roof slope):    app p50=36.4 vs the footage's 28.1 (1.30x)
  - thatch-body (20.9% of mask, NE/upper cone facing 2058 az ~ +65 deg):     app p50=74.2 vs the footage's 34.8 (2.13x)

Because wp24c_uv packs 2058's East/North shed charts strictly in PNG rows [0..511] and 2065's West/South charts
strictly in PNG rows [512..1023], we de-light ONLY 2058's charts (+ a smooth NE-facing upper-cone weight on
thatch-body), bringing 2058 building p50 from 41.6 -> ~30 while leaving 2065 (Lab L* 10.8 vs the footage's 10.6) and
2051's lower SW thatch belt completely untouched!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"

sys.path.insert(0, str(ROOT / "tools/materials"))
from reproject_drop2_stage_r6 import extract_ext_prim, rasterize_ext_uv0
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, srgb_to_lin
from rework_release6_redroom import save_variant


BACKUP_DIR = ROOT / "local/material-refs/r7_2058_pre_delight"


def load_maps(mat_id: str, var_id: str):
    d = ASSETS / mat_id
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bk = BACKUP_DIR / f"{var_id}_basecolor_1k.png"
    src_bc = d / f"{var_id}_basecolor_1k.png"
    if not bk.exists():
        Image.open(src_bc).save(bk)
    bc = np.asarray(Image.open(bk).convert("RGB"), dtype=np.float32) / 255.0
    nm = np.asarray(Image.open(d / f"{var_id}_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    rg = np.asarray(Image.open(d / f"{var_id}_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(d / f"{var_id}_ao_1k.png").convert("L"), dtype=np.float32) / 255.0
    return bc, nm, rg, ao


def main() -> None:
    print("=== [Release 7 Item 1] De-lighting 2058 projected building charts against 38a6ef6 ===")
    ep_p = ASSETS / "exterior-projected/material.json"
    ep = json.loads(ep_p.read_text())
    det_by_var = {v["id"]: v.get("detail") for v in ep["variants"]}
    S = 1024

    # 1. exterior-projected/shed-walls — top half ONLY (rows 0..511 = East + North walls seen in 2058; zero change to 2065 rows 512..1023!)
    sw_bc, sw_nm, sw_rg, sw_ao = load_maps("exterior-projected", "shed-walls")
    sw_lin = srgb_to_lin(sw_bc)
    row_idx = np.arange(S, dtype=np.float32)[:, None]
    # Smooth transition strictly at row 508..516 (between v_blender 0.48 and 0.52 gutter!)
    w_2058_half = np.clip((514.0 - row_idx) / 8.0, 0.0, 1.0)
    sw_lum = 0.2126 * sw_bc[..., 0] + 0.7152 * sw_bc[..., 1] + 0.0722 * sw_bc[..., 2]
    # De-light dark tarred boarding (0.50x lin ~ 0.73x sRGB) while keeping white window frames / green trim natural (0.78x lin)
    t_bright = np.clip((sw_lum - 0.30) / 0.25, 0.0, 1.0)
    sw_gain = 1.0 - w_2058_half * (0.50 * (1.0 - t_bright) + 0.22 * t_bright)
    sw_out_bc = np.clip(lin_to_srgb(sw_lin * sw_gain[..., None]), 0.0, 1.0).astype(np.float32)
    print(f"  shed-walls top(2058) med sRGB: {np.median(sw_bc[:500]):.3f} -> {np.median(sw_out_bc[:500]):.3f} | bot(2065): {np.median(sw_bc[524:]):.3f} -> {np.median(sw_out_bc[524:]):.3f}")
    save_variant("exterior-projected", "shed-walls", True, sw_out_bc, sw_nm, sw_rg, sw_ao, ph_c=1024, ph_n=512, detail=det_by_var.get("shed-walls"))

    # 2. exterior-projected/shed-roof — top half ONLY (rows 0..511 = East roof slope seen in 2058; zero change to 2065 West slope rows 512..1023!)
    sr_bc, sr_nm, sr_rg, sr_ao = load_maps("exterior-projected", "shed-roof")
    sr_lin = srgb_to_lin(sr_bc)
    sr_gain = 1.0 - w_2058_half * 0.50  # 0.50x lin (~0.73x sRGB) on East roof slope ONLY
    sr_out_bc = np.clip(lin_to_srgb(sr_lin * sr_gain[..., None]), 0.0, 1.0).astype(np.float32)
    print(f"  shed-roof  top(2058) med sRGB: {np.median(sr_bc[:500]):.3f} -> {np.median(sr_out_bc[:500]):.3f} | bot(2065): {np.median(sr_bc[524:]):.3f} -> {np.median(sr_out_bc[524:]):.3f}")
    save_variant("exterior-projected", "shed-roof", True, sr_out_bc, sr_nm, sr_rg, sr_ao, ph_c=1024, ph_n=512, detail=det_by_var.get("shed-roof"))

    # 3. exterior-projected/thatch-body — de-light ONLY the 2058-facing NE upper cone (az ~ +65 deg, z > 8.8 m)
    # Leaves 2051's SW lower belt (az ~ -175..-100 deg) and 2065's S/SE faces (az ~ -130..-30 deg) completely untouched!
    gltf, bin_data = load_glb(GLB_PATH)
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:thatch", "thatch-body")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)

    th_bc, th_nm, th_rg, th_ao = load_maps("exterior-projected", "thatch-body")
    th_lin = srgb_to_lin(th_bc)
    az = np.arctan2(pbuf[..., 1], pbuf[..., 0])  # Blender atan2(y, x); 2058 cam at (17.1, 37.5) => +65.5 deg
    az_2058 = math.radians(65.5)
    cos_ne = np.cos(az - az_2058)
    w_az = np.clip((cos_ne - 0.05) / 0.95, 0.0, 1.0) ** 1.15
    w_z = np.clip((pbuf[..., 2] - 8.5) / 1.8, 0.0, 1.0)
    w_th = np.where(valid, w_az * (0.35 + 0.65 * w_z), 0.0).astype(np.float32)
    w_th = gaussian_filter(w_th, sigma=12.0)
    w_th = np.clip(w_th / max(float(w_th.max()), 1e-5), 0.0, 1.0)
    # 0.36x linear (~0.63x sRGB) at peak NE upper thatch facing 2058 (drops 74.2 -> ~46 while keeping 2042 ~66 and 2051/2065 untouched!)
    th_gain = 1.0 - 0.64 * w_th
    th_out_bc = np.clip(lin_to_srgb(th_lin * th_gain[..., None]), 0.0, 1.0).astype(np.float32)
    th_out_bc = bleed_channels(th_out_bc, valid, iters=12)
    ne_m = valid & (w_th > 0.5)
    sw_m = valid & (w_th < 0.05)
    print(f"  thatch     NE(2058)  med sRGB: {np.median(th_bc[ne_m]):.3f} -> {np.median(th_out_bc[ne_m]):.3f} | SW/S(2051/2065): {np.median(th_bc[sw_m]):.3f} -> {np.median(th_out_bc[sw_m]):.3f}")
    save_variant("exterior-projected", "thatch-body", True, th_out_bc, th_nm, th_rg, th_ao, ph_c=1024, ph_n=512, detail=det_by_var.get("thatch-body"))

    # Record provenance
    ep = json.loads(ep_p.read_text())
    ep.setdefault("footage_provenance", {})["release7_2058_building_delight"] = {
        "method": "De-lit 2058-visible shed-walls (East/North top half), shed-roof (East slope top half), and thatch-body (NE upper cone facing az +65.5 deg) against final stage-exterior bake (38a6ef6), leaving 2065 West/South charts and 2051 SW lower thatch untouched.",
        "reference": "review/engine/proof-r6-final/2058 (app p50 41.6 vs the footage's 30.1)",
    }
    ep_p.write_text(json.dumps(ep, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = ep
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Done Release 7 Item (1) 2058 building de-light!")


if __name__ == "__main__":
    main()
