#!/usr/bin/env python3
"""Release 13 — the stage door's cheek: the dark olive gloss green and its bright red edge band
(`ext-mill-paint/door-cheek-green`, `ext-mill-paint/door-cheek-red`).

Read off IMG_2052 where the cheek, the band and the sage wall boards share one frame: green #385036, band #a60b1c, sage
#93bc77 (the same render had the old materials at #0e5142 and #740f1d beside sage #86af7d). The albedos are the ones
whose renders land on the colours once the sage's own difference is taken out.

Normal and ORM are made exactly as stage-door-blue's, so the asset step lists them once (byte-identical) and a phone
downloads only the two flat colour maps. Run where assets/materials/ext-mill-paint holds rail-white's 1K PNGs (the
main checkout), then `npm run build`.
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

VARIANTS = (
    ("door-cheek-green", "#3e5b47", "#385036", "Stage door cheek: dark olive gloss green (IMG_2052)"),
    ("door-cheek-red", "#cc121d", "#a60b1c", "Stage door cheek: bright red edge band (IMG_2052)"),
)


def entry(vid: str, hex_str: str, frame_hex: str, label: str) -> dict:
    maps = ("basecolor", "normal", "roughness", "ao", "orm")
    return {
        "id": vid,
        "label": label,
        "blender_name": "mat_ext_" + vid.replace("-", "_"),
        "target_srgb_hex": hex_str,
        "achieved_median_srgb_hex": hex_str,
        "frame_swatch_hex": frame_hex,
        "frame_swatch_note": "IMG_2052, the stage door's cheek under the netted eave end",
        "files": {
            "png_2k": {k: f"assets/materials/ext-mill-paint/{vid}_{k}_2k.png" for k in maps},
            "png_1k": {k: f"assets/materials/ext-mill-paint/{vid}_{k}_1k.png" for k in maps},
            "ktx2_2k": {k: f"app/public/textures/ext-mill-paint/{vid}_{k}_2k.ktx2" for k in maps},
            "ktx2_1k": {k: f"app/public/textures/ext-mill-paint/{vid}_{k}_1k.ktx2" for k in maps},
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
    }


def main() -> None:
    d = ASSETS / "ext-mill-paint"
    rw = {k: np.asarray(Image.open(d / f"rail-white_{k}_1k.png").convert(m), dtype=np.float32) / 255.0
          for k, m in (("basecolor", "RGB"), ("normal", "RGB"), ("roughness", "L"), ("ao", "L"))}
    # stage-door-blue's brushwork, roughness and occlusion, to the byte
    brush = tileable_fbm(1024, 205225, [(2.0, 14.0, 0.55), (5.0, 32.0, 0.30), (14.0, 64.0, 0.15)])
    rg = np.clip(0.48 + 0.14 * rw["roughness"] + 0.03 * brush, 0.40, 0.66).astype(np.float32)
    ao = np.clip(0.92 + 0.08 * rw["ao"], 0.84, 1.0).astype(np.float32)
    for vid, hex_str, frame_hex, label in VARIANTS:
        # a smooth, well-painted board: the grain only just shows
        bc = recolor_wood(rw["basecolor"], hex_str, contrast=0.18).astype(np.float32)
        mp = d / "material.json"
        m = json.loads(mp.read_text())
        m["variants"] = [v for v in m["variants"] if v["id"] != vid] + [entry(vid, hex_str, frame_hex, label)]
        mp.write_text(json.dumps(m, indent=2) + "\n")
        cat_p = ASSETS / "catalog.json"
        cat = json.loads(cat_p.read_text())
        for cm in cat["materials"]:
            if cm["id"] == "ext-mill-paint":
                cm["variants"] = [v for v in cm["variants"] if v["id"] != vid] + [entry(vid, hex_str, frame_hex, label)]
        cat_p.write_text(json.dumps(cat, indent=2) + "\n")
        save_variant("ext-mill-paint", vid, True, bc, rw["normal"], rg, ao, ph_c=512, ph_n=512)
        print(f"ext-mill-paint/{vid} {hex_str} written")


if __name__ == "__main__":
    main()
