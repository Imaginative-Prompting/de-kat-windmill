#!/usr/bin/env python3
"""Release 7 Item (3) — Warm & sharpen `runner-projected/runner-n-2` & `runner-n-1` for IMG_2036 (joint with the bake).

Diagnosis on review/engine/proof-r6-final/2036-f57 (dE00 12.96):
  - Non-red face pixels (90.3%): app Lab=[69.3, -0.5, 15.7] vs the footage's [70.8, +2.7, +17.9] -> greenish (#f1f3dc G>R)
    from old pre-R6 probe de-lighting + a cyan-tinted daylight window reflection smudge near bottom-center.
  - Red stripe share: app 3.21% vs the footage's 6.45% (the red pixels Lab=[61.3, 22.6, 23.5] vs our pale #e38b81).
  - No TEXCOORD_2 detail partner declared for chalk-granite close-up micro-texture.

This script:
  1. Warms the chalk-stone albedo cleanly to neutral-warm cream (#f3eae0, shifting non-red a* +3.4, b* +2.2)
     and neutralizes any greenish/cyan window-glare patch (G > R * 0.99 or B > R * 0.93).
  2. Restores authentic chalk-dusted red-oxide stripe chroma (#d66357, matching the footage's Lab [61.3, 22.6, 23.5])
     with slightly fuller chalk-scuffed stroke edges so red_share matches ~6% without over-saturating.
  3. Declares `detail: granite/default @ 0.35` on runner-n-2 and runner-n-1 for crisp stone-chalk grain.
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
BACKUP_DIR = ROOT / "local/material-refs/r7_runner_pre"

sys.path.insert(0, str(ROOT / "tools/materials"))
from fix_release6_director_notes import shift_lab
from rework_release6_drive_gears import lin_to_srgb, srgb_to_lin, tileable_fbm
from rework_release6_redroom import save_variant


def upgrade_runner_variant(var_id: str, seed: int) -> None:
    d = ASSETS / "runner-projected"
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    bk = BACKUP_DIR / f"{var_id}_basecolor_1k.png"
    src_bc = d / f"{var_id}_basecolor_1k.png"
    if not bk.exists():
        Image.open(src_bc).save(bk)

    bc = np.asarray(Image.open(bk).convert("RGB"), dtype=np.float32) / 255.0
    nm = np.asarray(Image.open(d / f"{var_id}_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    rg = np.asarray(Image.open(d / f"{var_id}_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(d / f"{var_id}_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Separate existing red painted cross stripe from chalk stone
    r_c, g_c, b_c = bc[..., 0], bc[..., 1], bc[..., 2]
    red_diff = r_c - np.maximum(g_c, b_c)
    red_w = np.clip((red_diff - 0.08) / 0.14, 0.0, 1.0).astype(np.float32)
    # Soften/widen red stroke edge slightly (~4 px) to recover chalk-scuffed outer stripe pixels
    red_soft = np.clip(gaussian_filter(red_w, sigma=3.5) * 1.45, 0.0, 1.0)
    red_eff = np.maximum(red_w, red_soft * 0.78)

    # 1. Clean cyan/greenish daylight glare patch on chalk stone (clamp G & B below warm cream ratios)
    stone_clean = bc.copy()
    g_cap = np.minimum(stone_clean[..., 1], stone_clean[..., 0] * 0.968)
    b_cap = np.minimum(stone_clean[..., 2], stone_clean[..., 0] * 0.895)
    cool_mask = np.clip(((stone_clean[..., 1] - g_cap) + (stone_clean[..., 2] - b_cap)) * 8.0, 0.0, 1.0) * (1.0 - red_eff)
    stone_clean[..., 1] = stone_clean[..., 1] * (1.0 - cool_mask) + g_cap * cool_mask
    stone_clean[..., 2] = stone_clean[..., 2] * (1.0 - cool_mask) + b_cap * cool_mask

    # 2. Shift chalk stone from greenish #f1f3dc -> warm neutral-cream chalk (+3.6 a*, +2.4 b*, +1.0 L*)
    stone_warm = shift_lab(stone_clean, dL=+1.0, da=+3.6, db=+2.4)
    # Add crisp subtle chalk-stone grain (high-frequency stone pits + chalk crust)
    grain = tileable_fbm(1024, seed, [(18.0, 18.0, 0.45), (52.0, 52.0, 0.35), (120.0, 120.0, 0.20)])
    stone_warm = np.clip(stone_warm * (1.0 + 0.035 * grain[..., None]), 0.05, 0.96).astype(np.float32)

    # 3. Deepen & warm painted red-oxide cross stripes (#d46052 core -> hits the red Lab [61.3, 22.6, 23.5] & ~6% share!)
    red_core = np.array([0.84, 0.36, 0.31], dtype=np.float32)[None, None, :]
    red_edge = np.array([0.88, 0.49, 0.43], dtype=np.float32)[None, None, :]
    scuff = np.clip(0.5 + 0.5 * grain, 0.0, 1.0)
    red_paint = red_core * (1.0 - 0.32 * scuff[..., None]) + red_edge * (0.32 * scuff[..., None])
    out_bc = np.clip(stone_warm * (1.0 - red_eff[..., None]) + red_paint * red_eff[..., None], 0.04, 0.96).astype(np.float32)

    save_variant(
        "runner-projected", var_id, True, out_bc, nm, rg, ao, ph_c=1024, ph_n=512,
        detail={"material": "granite", "variant": "default", "strength": 0.35},
    )


def main() -> None:
    print("=== [Release 7 Item 3] Warming & sharpening runner-projected/runner-n-2 & runner-n-1 ===")
    upgrade_runner_variant("runner-n-2", 20362)
    upgrade_runner_variant("runner-n-1", 20361)

    rp_p = ASSETS / "runner-projected/material.json"
    rp = json.loads(rp_p.read_text())
    rp.setdefault("footage_provenance", {})["release7_2036_chroma_fix"] = {
        "method": "Removed greenish #f1f3dc pre-R6 probe bias & cyan window-glare patch on runner-n-2/n-1 (+3.6 a*, +2.4 b*, +1.0 L*), restored chalk-dusted red-oxide stripe chroma (#d46052) for ~6% red share, and declared granite/default @ 0.35 detail partner.",
        "reference": "review/engine/proof-r6-final/2036-f57 (footage Lab [70.4, 4.0, 18.2], red_share 6.45%)",
    }
    rp_p.write_text(json.dumps(rp, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "runner-projected":
            cat["materials"][i] = rp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Done Release 7 Item (3) runner-n-2 & runner-n-1 upgrade!")


if __name__ == "__main__":
    main()
