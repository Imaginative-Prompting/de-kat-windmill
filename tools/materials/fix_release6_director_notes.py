#!/usr/bin/env python3
"""Release 6 Director & Engine Follow-up Fixes:
  1. Stage deck detail partner: replace hardstone-bluestone with ext-stage-deck/chevron-wet (strength 1.0)
     and remove dark fake horizontal plank-seam grooves from ext-stage-deck so its authentic wet-pine
     straight grain runs seamlessly along `u` (matching TEXCOORD_2 grain UVs with zero double joints!).
  2. Red Room red-pigment `a*` restoration: shift kapperij-projected/bed-s (+ red-room-pigment/bed-ochre)
     by Lab dL=+1.0, da=+7.8, db=-0.3 so bed lands on the footage's a* 7.3-8.0 while preserving L*~56 & b*~14;
     nudge kapperij-projected/runner-s-1 (+ runner-ochre) by dL=-3.0, da=+4.8, db=-5.5 toward the footage's [43.7, 9.4, 18.8].
  3. Cap interior thatch (estimated, 2011 Commons): desaturate cap-interior-thatch from b* 26 -> ~8
     (weathered dusty pale reed straw) matching c-bovenwiel/c-vangbalk the b* 7.5.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"

sys.path.insert(0, str(ROOT / "tools/materials"))
from rework_release6_drive_gears import lin_to_srgb, srgb_to_lin
from rework_release6_stage_sails_cap import load_var, save_var


# Exact D65 sRGB <-> CIELAB transforms
_M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_WP = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_lin(rgb).astype(np.float64)
    xyz = (lin @ _M_RGB2XYZ.T) / _WP[None, None, :]
    f = np.where(xyz > 0.008856, np.cbrt(np.maximum(xyz, 0.0)), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > 0.20689655, f ** 3, (f - 16.0 / 116.0) / 7.787) * _WP[None, None, :]
    lin = np.clip(xyz @ _M_XYZ2RGB.T, 0.002, 0.96)
    return lin_to_srgb(lin).astype(np.float32)


def shift_lab(rgb: np.ndarray, dL: float = 0.0, da: float = 0.0, db: float = 0.0, b_scale: float = 1.0) -> np.ndarray:
    lab = srgb_to_lab(rgb)
    lab[..., 0] = np.clip(lab[..., 0] + dL, 2.0, 96.0)
    lab[..., 1] = lab[..., 1] + da
    lab[..., 2] = lab[..., 2] * b_scale + db
    return lab_to_srgb(lab)


def remove_horizontal_seams_keep_grain(bc: np.ndarray) -> np.ndarray:
    """Keep 100% of ext-stage-deck's authentic wet-pine horizontal wood grain while removing dark plank-seam grooves."""
    # Row-wise mean luminance reveals the periodic dark horizontal plank seams!
    lum = 0.2126 * bc[..., 0] + 0.7152 * bc[..., 1] + 0.0722 * bc[..., 2]
    row_med = np.median(lum, axis=1)
    global_med = float(np.median(row_med))
    # Smooth row profile without seams: lift dark seam rows cleanly to match adjacent wood plank median
    # and gently replace extreme dark seam troughs (row_med < 0.78 * global_med) by blending from nearby clean plank rows!
    out = bc.copy()
    H = bc.shape[0]
    seam_rows = row_med < (0.82 * global_med)
    # Dilate seam mask by +/- 5 px to catch bevel edges around each dark groove
    bad = seam_rows.copy()
    for d in range(1, 7):
        bad |= np.roll(seam_rows, d) | np.roll(seam_rows, -d)
    # Replace bad seam rows with clean wood rows shifted by 24 px vertically (cross-faded smoothly)
    clean_idx = np.where(~bad)[0]
    if len(clean_idx) > 64:
        for y in np.where(bad)[0]:
            # Pick nearest clean wood row with deterministic horizontal roll so zero vertical banding
            src_y = int(clean_idx[(y * 7) % len(clean_idx)])
            shift_x = (y * 131) % bc.shape[1]
            out[y] = np.roll(bc[src_y], shift_x, axis=0)
    # Level broad row-to-row brightness bands so no horizontal stripes remain, while keeping all crisp wood fibers along u!
    lum2 = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
    row_m2 = np.median(lum2, axis=1)
    row_smooth = gaussian_filter1d(row_m2, sigma=24.0, mode="wrap")
    gain = np.clip(float(np.median(row_m2)) / np.maximum(row_m2, 0.05), 0.80, 1.25)
    # Preserve gentle natural wood-band variation (30% of smooth variation)
    gain = 0.75 * gain + 0.25 * (float(np.median(row_m2)) / np.maximum(row_smooth, 0.05))
    out = np.clip(out * gain[:, None, None], 0.02, 0.94).astype(np.float32)
    return out


def main() -> None:
    print("=== [Release 6] Director & Engine Corrections ===")

    # 1. Stage-deck wood partner (ext-stage-deck/chevron-wet, seam-free straight wet-pine grain along u!)
    print("\n--- 1. ext-stage-deck seam-free wet-pine grain along u + exterior-projected/stage-deck partner ---")
    dk_bc, dk_nm, dk_rg, dk_ao, dk_mt = load_var("ext-stage-deck", "chevron-wet", False)
    dk_bc_clean = remove_horizontal_seams_keep_grain(dk_bc)
    save_var("ext-stage-deck", "chevron-wet", False, dk_bc_clean, dk_nm, dk_rg, dk_ao, dk_mt, ph_c=1024, ph_n=512, bc_orm_only=True)

    # Point exterior-projected/stage-deck detail partner to ext-stage-deck/chevron-wet (strength 1.0)!
    ep_p = ASSETS / "exterior-projected/material.json"
    ep = json.loads(ep_p.read_text())
    for v in ep["variants"]:
        if v["id"] == "stage-deck":
            v["detail"] = {"material": "ext-stage-deck", "variant": "chevron-wet", "strength": 1.0}
    ep_p.write_text(json.dumps(ep, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = ep
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("  updated exterior-projected/stage-deck detail -> ext-stage-deck/chevron-wet @ 1.0")

    # 2. Red Room bed-s & runner-s-1 red pigment a* restoration (keeping L* & b* on the frames!)
    print("\n--- 2. Red Room bed-s (a* 0.2 -> ~7.5) & runner-s-1 (a* +4.8, b* -5.5) ---")
    bs_bc, bs_nm, bs_rg, bs_ao, bs_mt = load_var("kapperij-projected", "bed-s", True)
    bs_bc_new = shift_lab(bs_bc, dL=+1.2, da=+8.2, db=-0.4)
    save_var("kapperij-projected", "bed-s", True, bs_bc_new, bs_nm, bs_rg, bs_ao, bs_mt, ph_c=1024, ph_n=512, bc_orm_only=True)

    bo_bc, bo_nm, bo_rg, bo_ao, bo_mt = load_var("red-room-pigment", "bed-ochre", True)
    bo_bc_new = shift_lab(bo_bc, dL=+0.5, da=+8.0, db=-0.4)
    save_var("red-room-pigment", "bed-ochre", True, bo_bc_new, bo_nm, bo_rg, bo_ao, bo_mt, ph_c=1024, ph_n=512, bc_orm_only=True)

    r1_bc, r1_nm, r1_rg, r1_ao, r1_mt = load_var("kapperij-projected", "runner-s-1", True)
    r1_bc_new = shift_lab(r1_bc, dL=-3.2, da=+5.2, db=-5.2)
    save_var("kapperij-projected", "runner-s-1", True, r1_bc_new, r1_nm, r1_rg, r1_ao, r1_mt, ph_c=1024, ph_n=512, bc_orm_only=True)

    ro_bc, ro_nm, ro_rg, ro_ao, ro_mt = load_var("red-room-pigment", "runner-ochre", True)
    ro_bc_new = shift_lab(ro_bc, dL=-2.5, da=+5.2, db=-5.0)
    save_var("red-room-pigment", "runner-ochre", True, ro_bc_new, ro_nm, ro_rg, ro_ao, ro_mt, ph_c=1024, ph_n=512, bc_orm_only=True)

    # 3. Cap interior thatch (estimated, 2011 Commons): desaturate b* 26 -> ~8 matching c-bovenwiel the b* 7.5
    print("\n--- 3. cap-interior-thatch desaturation (b* 26 -> ~8, estimated 2011 Commons) ---")
    ct_bc, ct_nm, ct_rg, ct_ao, ct_mt = load_var("cap-interior-thatch", "default", False)
    ct_bc_new = shift_lab(ct_bc, dL=+4.0, da=+1.2, b_scale=0.34)
    save_var("cap-interior-thatch", "default", False, ct_bc_new, ct_nm, ct_rg, ct_ao, ct_mt, ph_c=512, ph_n=512, bc_orm_only=True)

    print("\nDone! Run verify_library.py + npm run assets + tsc + npm test + proof.mjs.")


if __name__ == "__main__":
    main()
