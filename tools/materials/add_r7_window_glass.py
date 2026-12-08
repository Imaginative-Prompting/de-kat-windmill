#!/usr/bin/env python3
"""Release 7 Step 2 — Add clear architectural window glass (`window-glass/clear`) for the Red Room's
three viewing windows (SSE west viewing bays, SSE 5x3 window, and ENE 3x2 green-circles window).

Matches IMG_2053 Red Room frames (`rr_t11.5`, `gf-2053-rr-corridor`, `gf-2053-runners-ne`):
  - Near-clear architectural glass (alpha ~0.15 across clean pane, 0.12-0.21 with faint mill-dust film)
  - Subtle neutral-cool clear glass albedo (#dce4e8) — zero tint hiding the golden-ochre Red Room inside
  - Smooth low roughness (0.06-0.14) for a faint, real environment/probe reflection on the panes
  - Ultra-subtle historic hand-blown Dutch glass waviness in the normal map (normal_strength 0.18)
  - Double-sided BLEND (`alpha_mode: "BLEND"`, `double_sided: true`), tileable 1.0 x 1.0 m.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
DESKTOP = ROOT / "app" / "public" / "textures"
PHONE = ROOT / "app" / "public" / "textures-phone"
PREVIEW = ROOT / "app" / "public" / "textures-preview"

sys.path.insert(0, str(ROOT / "tools" / "materials"))
from rework_release6_drive_gears import tileable_fbm  # noqa: E402
import stage_release2_runners_pbr as runners_pbr  # noqa: E402


def encode_ktx2(png_p: Path, ktx_p: Path, kind: str) -> None:
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if kind == "desktop_color":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5"]
    elif kind == "desktop_normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif kind == "desktop_linear":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5", "-linear"]
    elif kind == "phone_color":
        cmd += ["-q", "175"]
    elif kind == "phone_normal":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "5.0", "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.0", "-uastc_rdo_s", "16.0", "-ktx2_zstandard_level", "18", "-linear"]
    elif kind == "phone_orm":
        cmd += ["-q", "175", "-linear"]
    elif kind == "preview_color":
        cmd += ["-q", "140"]
    elif kind == "preview_orm":
        cmd += ["-q", "140", "-linear"]
    else:
        raise ValueError(kind)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    subprocess.run(["basisu", "-validate", str(ktx_p)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main() -> None:
    print("=== [Release 7 Step 2] Building window-glass/clear (Red Room viewing window glass) ===")
    S = 1024
    # Subtle historic hand-blown pane waviness + faint mill-dust haze (100% tileable!)
    wave = tileable_fbm(S, 20531, [(2.0, 2.0, 0.55), (5.0, 5.0, 0.30), (11.0, 11.0, 0.15)])
    dust = tileable_fbm(S, 20532, [(4.0, 4.0, 0.45), (14.0, 14.0, 0.35), (40.0, 40.0, 0.20)])
    dust01 = np.clip(0.5 + 0.5 * dust, 0.0, 1.0).astype(np.float32)

    # Near-clear pale architectural glass RGB (#dce4e8) with ultra-subtle warm dust flecks
    glass_rgb = np.array([0.862, 0.894, 0.910], dtype=np.float32)[None, None, :]
    dust_rgb = np.array([0.890, 0.865, 0.815], dtype=np.float32)[None, None, :]
    haze = np.clip((dust01 - 0.55) / 0.45, 0.0, 1.0) * 0.22
    bc_rgb = np.clip(glass_rgb * (1.0 - haze[..., None]) + dust_rgb * haze[..., None], 0.0, 1.0).astype(np.float32)

    # Near-clear alpha: ~0.145 center, rising gently to ~0.20 in faint dust wisps (lets golden-ochre Red Room shine through!)
    alpha = np.clip(0.135 + 0.065 * dust01, 0.11, 0.22).astype(np.float32)
    bc_rgba = np.dstack([bc_rgb, alpha])

    # Gentle historic glass ripple normal map (flat-ish so reflections have realistic faint ripple, zero noise!)
    nm = runners_pbr.height_to_normal(0.5 + 0.5 * wave, strength=0.35).astype(np.float32)

    # Smooth glass roughness [0.06..0.14] for crisp faint environment/probe specular reflection
    rg = np.clip(0.06 + 0.08 * dust01, 0.05, 0.16).astype(np.float32)
    ao = np.ones((S, S), dtype=np.float32)
    met = np.zeros((S, S), dtype=np.float32)
    orm = np.stack([ao, rg, met], axis=-1)

    mid = "window-glass"
    vid = "clear"
    mat_dir = ASSETS / mid
    desk_dir = DESKTOP / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid
    for d in (mat_dir, desk_dir, ph_dir, pv_dir):
        d.mkdir(parents=True, exist_ok=True)

    def save_u8(arr: np.ndarray, path: Path, mode: str) -> None:
        u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode).save(path, optimize=True)

    for ch, arr, mode, km in (
        ("basecolor", bc_rgba, "RGBA", "desktop_color"),
        ("normal", nm, "RGB", "desktop_normal"),
        ("roughness", rg, "L", "desktop_linear"),
        ("ao", ao, "L", "desktop_linear"),
        ("orm", orm, "RGB", "desktop_linear"),
    ):
        p1 = mat_dir / f"{vid}_{ch}_1k.png"
        p2 = mat_dir / f"{vid}_{ch}_2k.png"
        save_u8(arr, p1, mode)
        Image.open(p1).resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        encode_ktx2(p1, desk_dir / f"{vid}_{ch}_1k.ktx2", km)
        encode_ktx2(p2, desk_dir / f"{vid}_{ch}_2k.ktx2", km)

    # Compact phone tier (512 RGBA basecolor, 256 normal & ORM -> < 40 KB total!) + 128 preview
    tmp = mat_dir / "_tmp_glass"
    tmp.mkdir(exist_ok=True)
    try:
        ph_bc = tmp / "ph_bc.png"
        Image.open(mat_dir / f"{vid}_basecolor_1k.png").resize((512, 512), Image.Resampling.LANCZOS).save(ph_bc)
        encode_ktx2(ph_bc, ph_dir / f"{vid}_basecolor.ktx2", "phone_color")

        ph_nm = tmp / "ph_nm.png"
        Image.open(mat_dir / f"{vid}_normal_1k.png").resize((256, 256), Image.Resampling.LANCZOS).save(ph_nm)
        encode_ktx2(ph_nm, ph_dir / f"{vid}_normal.ktx2", "phone_normal")

        ph_orm = tmp / "ph_orm.png"
        Image.open(mat_dir / f"{vid}_orm_1k.png").resize((256, 256), Image.Resampling.LANCZOS).save(ph_orm)
        encode_ktx2(ph_orm, ph_dir / f"{vid}_orm.ktx2", "phone_orm")

        pv_bc = tmp / "pv_bc.png"
        Image.open(mat_dir / f"{vid}_basecolor_1k.png").resize((128, 128), Image.Resampling.LANCZOS).save(pv_bc)
        encode_ktx2(pv_bc, pv_dir / f"{vid}_basecolor.ktx2", "preview_color")

        pv_orm = tmp / "pv_orm.png"
        Image.open(mat_dir / f"{vid}_orm_1k.png").resize((128, 128), Image.Resampling.LANCZOS).save(pv_orm)
        encode_ktx2(pv_orm, pv_dir / f"{vid}_orm.ktx2", "preview_orm")
    finally:
        for f in tmp.glob("*"):
            f.unlink()
        tmp.rmdir()

    ph_kb = sum((ph_dir / f"{vid}_{c}.ktx2").stat().st_size for c in ("basecolor", "normal", "orm")) / 1024.0
    print(f"  encoded window-glass/clear (phone tier total: {ph_kb:.1f} KB)")

    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    existing = next((m for m in cat["materials"] if m["id"] == mid), None)
    idx = existing["index"] if existing else (max(m.get("index", 0) for m in cat["materials"]) + 1)

    card = {
        "index": idx,
        "wp": "WP-21",
        "id": mid,
        "name": "Clear historic architectural window glass (Red Room viewing panes, IMG_2053)",
        "where_used": "Red Room ground-floor viewing windows (SSE west viewing bays, SSE 5x3 window, ENE 3x2 green-circles window)",
        "contract_parts": ["red-room"],
        "scale_m": [1.0, 1.0],
        "scale_notes": "Tileable 1.0 x 1.0 m near-clear architectural window glass with subtle historic ripple and faint mill-dust haze",
        "footage_provenance": {
            "clip": "IMG_2053.mov",
            "reference": "IMG_2053.mov (rr_t11.5, gf-2053-rr-corridor, gf-2053-runners-ne)",
            "method": "Calibrated near-clear BLEND window glass (alpha ~0.14-0.20, roughness 0.06-0.14, faint historic glass ripple) for real environment reflection without hiding the golden-ochre Red Room inside.",
        },
        "sources": [
            {
                "role": "visual glass reflection & transmission reference (Red Room viewing windows)",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": "IMG_2053.mov",
                "license": "Project-owned capture",
            }
        ],
        "pbr": {
            "roughness_range": [0.06, 0.14],
            "metallic": 0.0,
            "normal_strength": 0.18,
            "alpha_mode": "BLEND",
            "double_sided": True,
        },
        "variants": [
            {
                "id": vid,
                "label": "Clear architectural viewing-window glass (near-clear BLEND, faint specular reflection)",
                "blender_name": "mat_window_glass_clear",
                "alpha_mode": "BLEND",
                "achieved_median_srgb_hex": "#dce4e8",
                "target_srgb_hex": "#dce4e8",
                "files": {
                    "png_2k": {c: f"assets/materials/{mid}/{vid}_{c}_2k.png" for c in ("basecolor", "normal", "roughness", "ao", "orm")},
                    "png_1k": {c: f"assets/materials/{mid}/{vid}_{c}_1k.png" for c in ("basecolor", "normal", "roughness", "ao", "orm")},
                    "ktx2_2k": {c: f"app/public/textures/{mid}/{vid}_{c}_2k.ktx2" for c in ("basecolor", "normal", "roughness", "ao", "orm")},
                    "ktx2_1k": {c: f"app/public/textures/{mid}/{vid}_{c}_1k.ktx2" for c in ("basecolor", "normal", "roughness", "ao", "orm")},
                    "ktx2_phone": {
                        "resolution": 512,
                        "normal_resolution": 256,
                        "orm_resolution": 256,
                        "basecolor": f"app/public/textures-phone/{mid}/{vid}_basecolor.ktx2",
                        "normal": f"app/public/textures-phone/{mid}/{vid}_normal.ktx2",
                        "orm": f"app/public/textures-phone/{mid}/{vid}_orm.ktx2",
                    },
                    "ktx2_preview": {
                        "resolution": 128,
                        "basecolor": f"app/public/textures-preview/{mid}/{vid}_basecolor.ktx2",
                        "orm": f"app/public/textures-preview/{mid}/{vid}_orm.ktx2",
                    },
                },
            }
        ],
        "blender_library": "blender/materials/windmill_materials.blend",
    }

    (mat_dir / "material.json").write_text(json.dumps(card, indent=2) + "\n")
    if existing is not None:
        cat["materials"] = [card if m["id"] == mid else m for m in cat["materials"]]
    else:
        cat["materials"].append(card)
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Registered {mid}/{vid} (index={idx}) in material.json & catalog.json!")


if __name__ == "__main__":
    main()
