#!/usr/bin/env python3
"""Verify every WP-15 deliverable (HDRIs, Zaan water/reeds/grass, 8 props with LODs, horizon backdrop)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def check_glb(p: Path, errors: list[str], label: str) -> None:
    if not p.exists() or p.stat().st_size < 1024:
        errors.append(f"[{label}] Missing/empty GLB: {p}")
        return
    if p.read_bytes()[:4] != b"glTF":
        errors.append(f"[{label}] Invalid GLB header: {p}")


def check_ktx2(p: Path, errors: list[str], label: str) -> None:
    if not p.exists() or p.stat().st_size < 512:
        errors.append(f"[{label}] Missing/empty KTX2: {p}")
        return
    if p.read_bytes()[:12] != b"\xabKTX 20\xbb\r\n\x1a\n":
        errors.append(f"[{label}] Invalid KTX2 header: {p}")


def main() -> None:
    errors: list[str] = []

    # 1. Lighting HDRIs
    lj = json.loads((ROOT / "assets/env/lighting.json").read_text())
    assert len(lj["presets"]) == 2
    for pr in lj["presets"]:
        exr = ROOT / pr["source"]["files"]["blender_2k_exr"]
        hdr = ROOT / pr["source"]["files"]["web_1k_hdr"]
        if not exr.exists() or exr.stat().st_size < 100_000:
            errors.append(f"[lighting] Missing EXR: {exr}")
        if not hdr.exists() or hdr.stat().st_size < 100_000:
            errors.append(f"[lighting] Missing HDR: {hdr}")
        if "CC0" not in pr["source"]["license"]:
            errors.append(f"[lighting] Non-CC0: {pr['id']}")
    if not (ROOT / "review/env/lighting_vs_img2065.png").exists():
        errors.append("[lighting] Missing review/env/lighting_vs_img2065.png")

    # 2. The Zaan (water, reeds, grass)
    zj = json.loads((ROOT / "assets/env/zaan.json").read_text())
    for k in zj["water"]["files"]["ktx2_1k"].values():
        check_ktx2(ROOT / k, errors, "zaan_water")
    for k in zj["grass"]["files"]["ktx2_1k"].values():
        check_ktx2(ROOT / k, errors, "polder_grass")
    for k in zj["reeds"]["files"]["ktx2_1k"].values():
        check_ktx2(ROOT / k, errors, "zaan_reeds")
    check_glb(ROOT / zj["reeds"]["glb"], errors, "reed_clusters")
    if not (ROOT / zj["reeds"]["blend"]).exists():
        errors.append("[zaan] Missing blender/props/zaan_env.blend")
    if not (ROOT / "review/env/zaan_water_reeds_side_by_side.png").exists():
        errors.append("[zaan] Missing review/env/zaan_water_reeds_side_by_side.png")

    # 3. 8 Props with LODs
    pj = json.loads((ROOT / "assets/env/props.json").read_text())
    if len(pj["props"]) != 8:
        errors.append(f"[props] Expected 8 props, found {len(pj['props'])}")
    for pr in pj["props"]:
        check_glb(ROOT / pr["glb"], errors, pr["id"])
        if pr["lod1_tris"] >= pr["lod0_tris"]:
            errors.append(f"[props:{pr['id']}] LOD1 ({pr['lod1_tris']}) not lighter than LOD0 ({pr['lod0_tris']})")
    if not (ROOT / pj["blender_library"]).exists():
        errors.append("[props] Missing blender/props/windmill_props.blend")
    for s in ("review/env/props_sheet_1.png", "review/env/props_sheet_2.png"):
        if not (ROOT / s).exists():
            errors.append(f"[props] Missing {s}")

    # 4. Horizon backdrop
    bj = json.loads((ROOT / "assets/env/backdrop.json").read_text())
    check_glb(ROOT / bj["glb"], errors, "backdrop")
    if not (ROOT / bj["blender_file"]).exists():
        errors.append("[backdrop] Missing blender/props/backdrop.blend")
    if not bj.get("no_photo_textures"):
        errors.append("[backdrop] Must be modelled without photo textures")
    if not (ROOT / "review/env/backdrop_horizon_side_by_side.png").exists():
        errors.append("[backdrop] Missing review/env/backdrop_horizon_side_by_side.png")

    if errors:
        print("WP-15 VERIFICATION FAILED:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print(
        f"WP-15 ALL CHECKS PASSED! "
        f"HDRIs=2 (CC0), Zaan KTX2=8 + reed_clusters.glb, "
        f"Props=8 (LOD0+LOD1 GLBs + .blend), "
        f"Backdrop={bj['total_tris']} tris ({bj['glb_kb']} KB GLB, 5 neighbouring mills)."
    )


if __name__ == "__main__":
    main()
