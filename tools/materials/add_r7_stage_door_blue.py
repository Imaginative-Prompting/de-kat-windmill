#!/usr/bin/env python3
"""Release 7 — Add `ext-mill-paint/stage-door-blue` sampled from native 4K IMG_2052 t=25s (`local/bake/r6_refs/2052_t25.png`)
for the wide-open stage door leaf (pale sky-blue/grey painted batten timber, median #a9b8c1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"

sys.path.insert(0, str(ROOT / "tools/materials"))
from rework_release6_drive_gears import recolor_wood, tileable_fbm
from rework_release6_redroom import save_variant


def main() -> None:
    print("=== [Release 7] Adding ext-mill-paint/stage-door-blue from native 4K 2052_t25.png ===")
    ref = np.asarray(Image.open(ROOT / "local/bake/r6_refs/2052_t25.png").convert("RGB"), dtype=np.float32)
    H, W, _ = ref.shape
    patch = ref[int(0.25 * H):int(0.75 * H), int(0.02 * W):int(0.14 * W)]
    med = np.median(patch.reshape(-1, 3), axis=0)
    hex_str = "#%02x%02x%02x" % tuple(int(round(c)) for c in med)
    print(f"  2052_t25 door leaf native sample: RGB={med.round(1).tolist()} ({hex_str})")

    # Start from ext-mill-paint/rail-white wood brushwork maps (crisp exterior painted timber grain!)
    d = ASSETS / "ext-mill-paint"
    rw_bc = np.asarray(Image.open(d / "rail-white_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    rw_nm = np.asarray(Image.open(d / "rail-white_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    rw_rg = np.asarray(Image.open(d / "rail-white_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    rw_ao = np.asarray(Image.open(d / "rail-white_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Recolor to pale sky-blue/grey (#a9b8c1) with subtle exterior brushwork & soft weather variation
    S = 1024
    brush = tileable_fbm(S, 205225, [(2.0, 14.0, 0.55), (5.0, 32.0, 0.30), (14.0, 64.0, 0.15)])
    bc = recolor_wood(rw_bc, hex_str, contrast=0.72)
    bc = np.clip(bc * (1.0 + 0.032 * brush[..., None]), 0.05, 0.95).astype(np.float32)
    # Semi-matte exterior Dutch linseed oil paint (0.44..0.62)
    rg = np.clip(0.48 + 0.14 * rw_rg + 0.03 * brush, 0.40, 0.66).astype(np.float32)
    ao = np.clip(0.92 + 0.08 * rw_ao, 0.84, 1.0).astype(np.float32)

    # Register variant in ext-mill-paint/material.json and catalog.json before save_variant writes all resolutions + KTX2s!
    mp = d / "material.json"
    m = json.loads(mp.read_text())
    vid = "stage-door-blue"
    if not any(v["id"] == vid for v in m["variants"]):
        m["variants"].append({
            "id": vid,
            "label": "Stage door leaf pale sky-blue/grey painted timber (IMG_2052 t=25s)",
            "blender_name": "mat_ext_stage_door_blue",
            "achieved_median_srgb_hex": hex_str,
            "frame_swatch_hex": hex_str,
            "frame_swatch_note": "IMG_2052 t=25s open stage door leaf (x=2..14%, y=25..75%)",
            "files": {
                "png_2k": {k: f"assets/materials/ext-mill-paint/{vid}_{k}_2k.png" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "png_1k": {k: f"assets/materials/ext-mill-paint/{vid}_{k}_1k.png" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "ktx2_2k": {k: f"app/public/textures/ext-mill-paint/{vid}_{k}_2k.ktx2" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "ktx2_1k": {k: f"app/public/textures/ext-mill-paint/{vid}_{k}_1k.ktx2" for k in ("basecolor", "normal", "roughness", "ao", "orm")},
                "ktx2_phone": {
                    "resolution": 512,
                    "normal_resolution": 512,
                    "basecolor": f"app/public/textures-phone/ext-mill-paint/{vid}_basecolor.ktx2",
                    "normal": f"app/public/textures-phone/ext-mill-paint/{vid}_normal.ktx2",
                    "orm": f"app/public/textures-phone/ext-mill-paint/{vid}_orm.ktx2",
                },
                "ktx2_preview": {
                    "resolution": 128,
                    "basecolor": f"app/public/textures-preview/ext-mill-paint/{vid}_basecolor.ktx2",
                    "orm": f"app/public/textures-preview/ext-mill-paint/{vid}_orm.ktx2",
                },
            },
        })
    m.setdefault("footage_provenance", {})["stage_door_blue"] = {
        "file": "local/bake/r6_refs/2052_t25.png",
        "region_norm": [0.02, 0.25, 0.14, 0.75],
        "sampled_hex": hex_str,
    }
    mp.write_text(json.dumps(m, indent=2) + "\n")

    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, cm in enumerate(cat["materials"]):
        if cm["id"] == "ext-mill-paint":
            cat["materials"][i] = m
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")

    # Generate all PNG + KTX2 tiers (phone 512/512 keeps phone session well under 20 MB!)
    save_variant("ext-mill-paint", vid, True, bc, rw_nm, rg, ao, ph_c=512, ph_n=512)
    print("Done! ext-mill-paint/stage-door-blue registered & encoded.")


if __name__ == "__main__":
    main()
