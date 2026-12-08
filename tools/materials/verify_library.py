#!/usr/bin/env python3
"""Verify every WP-08 + WP-21 gate criterion across all 22 materials (manifests, provenance, PNGs, KTX2, Blender lib, stills).

Run:
  python3 tools/materials/verify_library.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import enable_budget  # noqa: E402
ASSETS_DIR = ROOT / "assets" / "materials"
KTX2_DIR = ROOT / "app" / "public" / "textures"
REVIEW_DIR = ROOT / "review" / "materials"
BLEND_LIB = ROOT / "blender" / "materials" / "windmill_materials.blend"


def _read_magic12(path: Path) -> bytes:
    """Read only the 12-byte KTX2 header without loading multi-MB files into RAM."""
    with path.open("rb") as fh:
        return fh.read(12)


def main() -> None:
    enable_budget("verify_library", budget_mb=256)
    errors: list[str] = []
    total_variants = 0
    total_ktx2 = 0
    total_png = 0

    if not BLEND_LIB.exists():
        errors.append(f"Missing Blender library: {BLEND_LIB}")

    manifests = sorted((json.loads(p.read_text()) for p in ASSETS_DIR.glob("*/material.json")), key=lambda x: x["index"])
    if len(manifests) < 41:
        errors.append(f"Expected >= 41 materials (15 WP-08 + 10 WP-21 + 6 WP-21b + 5 WP-21c + 5 WP-21d), found {len(manifests)}")

    for m in manifests:
        mid = m["id"]
        is_wp21 = str(m.get("wp", "")).startswith(("WP-21", "WP-24"))

        # Check no leftover raw source/ cache on disk
        if (ASSETS_DIR / mid / "source").exists():
            errors.append(f"[{mid}] Leftover raw source/ cache still on disk")

        # Check provenance
        if not m.get("sources"):
            errors.append(f"[{mid}] No sources recorded")
        if is_wp21:
            if not m.get("footage_provenance"):
                errors.append(f"[{mid}] WP-21 material missing footage_provenance")
        else:
            for s in m.get("sources", []):
                if "CC0" not in s.get("license", ""):
                    errors.append(f"[{mid}] Non-CC0 license: {s}")
                if not s.get("url"):
                    errors.append(f"[{mid}] Missing source URL: {s}")
            if not m.get("colour_references"):
                errors.append(f"[{mid}] Missing colour_references")
            for req_img in (REVIEW_DIR / f"{mid}.png", REVIEW_DIR / f"{mid}_side_by_side.png"):
                if not req_img.exists() or req_img.stat().st_size < 10_000:
                    errors.append(f"[{mid}] Missing or empty review still: {req_img}")

        # Check physical scale
        sc = m.get("scale_m")
        if not (isinstance(sc, list) and len(sc) == 2 and all(isinstance(x, (int, float)) and x > 0 for x in sc)):
            errors.append(f"[{mid}] Invalid scale_m: {sc}")

        # Check every variant's 2K/1K PNGs and 2K/1K KTX2 files
        for v in m.get("variants", []):
            total_variants += 1
            files = v["files"]
            for res, expected_dim in (("2k", 2048), ("1k", 1024)):
                for ch in ("basecolor", "normal", "roughness", "ao", "orm"):
                    p = ROOT / files[f"png_{res}"][ch]
                    if not p.exists():
                        errors.append(f"[{mid}:{v['id']}] Missing PNG {p}")
                    else:
                        with Image.open(p) as im:
                            if im.size != (expected_dim, expected_dim):
                                errors.append(f"[{mid}:{v['id']}] Wrong PNG size {p}: {im.size} != {expected_dim}")
                        total_png += 1

                    k = ROOT / files[f"ktx2_{res}"][ch]
                    if not k.exists() or k.stat().st_size < 512:
                        errors.append(f"[{mid}:{v['id']}] Missing/empty KTX2 {k}")
                    else:
                        if _read_magic12(k) != b"\xabKTX 20\xbb\r\n\x1a\n":
                            errors.append(f"[{mid}:{v['id']}] Invalid KTX2 magic header: {k}")
                        total_ktx2 += 1

                for opt_ch in ("metallic", "emissive"):
                    if opt_ch in files[f"png_{res}"]:
                        op = ROOT / files[f"png_{res}"][opt_ch]
                        if not op.exists():
                            errors.append(f"[{mid}:{v['id']}] Missing {opt_ch} PNG {op}")
                        else:
                            total_png += 1
                        kp = ROOT / files[f"ktx2_{res}"][opt_ch]
                        if not kp.exists() or _read_magic12(kp) != b"\xabKTX 20\xbb\r\n\x1a\n":
                            errors.append(f"[{mid}:{v['id']}] Invalid {opt_ch} KTX2: {kp}")
                        else:
                            total_ktx2 += 1

    # Check WP-21 + WP-21b + WP-21c gate stills
    for gate_img in (
        REVIEW_DIR / "wp21_runners_side_by_side_img2036.png",
        REVIEW_DIR / "wp21_materials_sheet.png",
        REVIEW_DIR / "wp21_groundfloor_img2053_side_by_side.png",
        REVIEW_DIR / "wp21_part2_materials_sheet.png",
        REVIEW_DIR / "wp21_runner_projection_f57_side_by_side.png",
        REVIEW_DIR / "wp21b_exterior_side_by_side.png",
        REVIEW_DIR / "wp21b_exterior_materials_sheet.png",
        REVIEW_DIR / "wp21c_drivefloor_img2037_side_by_side.png",
        REVIEW_DIR / "wp21c_drivefloor_materials_sheet.png",
        REVIEW_DIR / "wp21d_surroundings_img2065_side_by_side.png",
        REVIEW_DIR / "wp21d_surroundings_materials_sheet.png",
    ):
        if not gate_img.exists() or gate_img.stat().st_size < 10_000:
            errors.append(f"[WP-21] Missing or empty gate still: {gate_img}")

    expected_mats = sorted(v["blender_name"] for m in manifests for v in m["variants"])
    print(f"Verified {len(manifests)} materials, {total_variants} variants, {total_png} PNGs, {total_ktx2} KTX2 files.")
    print(f"Expected Blender materials ({len(expected_mats)}): {', '.join(expected_mats)}")

    if errors:
        print("\nFAILURES:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    print("ALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
