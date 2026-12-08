#!/usr/bin/env python3
"""Rebuild assets/materials/catalog.json from all assets/materials/*/material.json manifests,
preserving all existing catalog material IDs and variant IDs per docs/contract.md.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
CATALOG = ASSETS / "catalog.json"


def main() -> None:
    prev_ids: set[tuple[str, str]] = set()
    if CATALOG.exists():
        old = json.loads(CATALOG.read_text())
        for m in old.get("materials", []):
            for v in m.get("variants", []):
                prev_ids.add((m["id"], v["id"]))

    manifests = sorted(
        (json.loads(p.read_text()) for p in ASSETS.glob("*/material.json")),
        key=lambda x: x["index"],
    )

    entries = []
    new_ids: set[tuple[str, str]] = set()
    for m in manifests:
        pbr = m.get("pbr", {})
        mat_alpha = pbr.get("alpha_mode", "OPAQUE")
        vars_out = []
        for v in m["variants"]:
            new_ids.add((m["id"], v["id"]))
            var_entry = {
                "id": v["id"],
                "blender_name": v["blender_name"],
                "alpha_mode": v.get("alpha_mode", mat_alpha),
                "ktx2_2k": v["files"]["ktx2_2k"],
                "ktx2_1k": v["files"]["ktx2_1k"],
            }
            if "ktx2_phone" in v["files"]:
                var_entry["ktx2_phone"] = v["files"]["ktx2_phone"]
            if "ktx2_preview" in v["files"]:
                var_entry["ktx2_preview"] = v["files"]["ktx2_preview"]
            if "estimation_status" in v:
                var_entry["estimation_status"] = v["estimation_status"]
            if "physical_size_m" in v:
                var_entry["physical_size_m"] = v["physical_size_m"]
            vars_out.append(var_entry)
        mat_entry = {
            "index": m["index"],
            "wp": m.get("wp", "WP-08"),
            "id": m["id"],
            "name": m["name"],
            "scale_m": m["scale_m"],
            "alpha_mode": mat_alpha,
            "double_sided": bool(pbr.get("double_sided", False)),
            "variants": vars_out,
            "manifest": f"assets/materials/{m['id']}/material.json",
        }
        if "estimation_status" in m:
            mat_entry["estimation_status"] = m["estimation_status"]
        entries.append(mat_entry)

    # Enforce contract: never drop or rename an existing (material_id, variant_id)!
    dropped = prev_ids - new_ids
    if dropped:
        raise SystemExit(f"CONTRACT VIOLATION: previously published catalog IDs missing: {sorted(dropped)}")

    cat = {
        "project": "De Kat (Zaanse Schans) — WP-08 + WP-21/21b/21c/21d/21e/21f PBR Material Library",
        "license_summary": "WP-08: CC0 1.0 Universal graded to the 30 Nov footage. WP-21..21e: Rectified from the 4K interior/exterior footage + CC0 fine-grain micro-detail. WP-21f (upper floors & cap): footage-based maps re-colored to match Wikimedia Commons De Kat interior photos (Rasbak CC BY-SA 3.0; APK CC BY-SA 4.0; color statistics only, no pixels) + estimated windshaft iron.",
        "blender_library": "blender/materials/windmill_materials.blend",
        "dust_overlay_groups": ["NG_ChalkDustOverlay", "NG_OchreDustOverlay"],
        "materials": entries,
    }
    CATALOG.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Rebuilt {CATALOG.relative_to(ROOT)}: {len(entries)} materials, {len(new_ids)} variants (0 dropped, +{len(new_ids - prev_ids)} added).")


if __name__ == "__main__":
    main()
