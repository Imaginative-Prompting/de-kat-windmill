#!/usr/bin/env python3
"""Build the <= 40 MB Phone Texture Tier for the De Kat material library (41 materials / 70 variants + runner-projected).

Specification:
  - Packs occlusion (R), roughness (G), and metalness (B) into ONE ORM map (no separate ao/roughness/metallic/height).
  - ETC1S (Basis LZ) for basecolor (sRGB), ORM (linear), and emissive (sRGB).
  - UASTC (with RDO) ONLY for normal maps (linear tangent-space OpenGL).
  - Resolution policy:
      * 1024x1024 (1K) for hero surfaces (runners, bed, curb, ground-floor boards/posts/tub, drive-floor gears/cogs/shaft/floor,
        stage deck, reed thatch, tarred shed, pantiles, weathered oak, readable 3000 kg info plaque, skyline horizon).
      * 512x512 for small, solid-paint, hardware, or distant parts (iron, brass, lamp glass, rope, DANGER sign, DE KAT sign,
        drying racks, mill paints, sailcloth, lattice, overlays, stone trim, water, reeds, quay, dyke).
  - Desktop tiers (`app/public/textures/**` 2K & 1K) remain 100% untouched.
  - Phone tier outputs to `app/public/textures-phone/<material_id>/<prefix><channel>.ktx2` (configurable via --layout).
  - Measures exact disk size (MB) AND resident GPU VRAM (MB, full mipchain) across iOS ASTC / BCn / uncompressed targets,
    writing `assets/materials/phone_tier_report.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import basisu_threads_for_workers, cap_workers, enable_budget, run_basisu  # noqa: E402
ASSETS = ROOT / "assets" / "materials"
DESKTOP_KTX2 = ROOT / "app" / "public" / "textures"
PHONE_KTX2 = ROOT / "app" / "public" / "textures-phone"
REPORT_OUT = ASSETS / "phone_tier_report.json"

# Active hero surfaces keeping 1024x1024 (1K) ETC1S basecolor + ORM on phones:
HERO_1K_MATERIALS: set[str] = {
    "runner-granite-red",
    "red-room-pigment",
    "chalk-bed-curb",
    "runner-floor-boards",
    "runner-post-timber",
    "drive-oak-gears",
    "drive-gear-cogs",
    "drive-upright-shaft",
    "drive-floor-boards",
    "ext-stage-deck",
    "ext-reed-thatch",
    "env-skyline-backdrop",
}

# STRICT 1K normal map whitelist (per director budget: keep 1K normals ONLY on hero runners, bed, curb,
# gears, and stage deck; ALL non-hero surfaces use crisp 512x512 UASTC normals + stronger RDO + zstd 18!).
HERO_1K_NORMALS: set[tuple[str, str]] = {
    ("runner-granite-red", "face"),
    ("runner-granite-red", "face-red"),
    ("runner-granite-red", "rim"),
    ("red-room-pigment", "runner-red"),
    ("chalk-bed-curb", "bed"),
    ("chalk-bed-curb", "curb"),
    ("drive-oak-gears", "warm-rim"),
    ("drive-oak-gears", "pale-dusted"),
    ("drive-gear-cogs", "default"),
    ("ext-stage-deck", "chevron-wet"),
    ("cap-brake-wheel", "rim-polished"),
    ("cap-brake-wheel", "wallower-oak"),
}

# Variant-level overrides for mixed materials (basecolor/ORM resolution).
VARIANT_RES_OVERRIDE: dict[tuple[str, str], int] = {
    ("ext-shed-cladding", "tarred-boarding"): 1024,
    ("ext-shed-cladding", "red-pantiles"): 1024,
    ("ext-shed-cladding", "shed-door"): 1024,
    ("ext-shed-cladding", "drying-racks"): 512,
    ("runner-info-plaque", "default"): 1024,
    ("runner-barrier-rope", "danger-sign"): 512,
    ("cap-interior-thatch", "default"): 1024,
    ("cap-brake-wheel", "rim-polished"): 1024,
    ("cap-brake-wheel", "wallower-oak"): 1024,
    ("cap-structural-timber", "upper-floor-pine"): 1024,
    ("cap-structural-timber", "frame-oak"): 512,
    ("cap-structural-timber", "curb-greased"): 512,
    ("cap-brake-blocks", "charred-elm"): 512,
    ("cap-brake-blocks", "lever-oak"): 512,
    ("cap-windshaft-iron", "default"): 512,
    ("chopping-tub", "wood-staves"): 1024,
    ("chopping-tub", "interior-wood"): 512,
    ("chopping-tub", "iron-ratchet"): 512,
    ("kapperij-timber", "beam-dark"): 1024,
    ("kapperij-timber", "floor-stained"): 1024,
    ("kapperij-timber", "wall-wood"): 512,
}


def target_resolution(mat_id: str, var_id: str, channel: str = "basecolor") -> int:
    if channel == "normal":
        return 1024 if (mat_id, var_id) in HERO_1K_NORMALS else 512
    if (mat_id, var_id) in VARIANT_RES_OVERRIDE:
        return VARIANT_RES_OVERRIDE[(mat_id, var_id)]
    return 1024 if mat_id in HERO_1K_MATERIALS else 512


def normalize_normal_image(im: Image.Image) -> Image.Image:
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 * 2.0 - 1.0
    nx, ny = a[..., 0], a[..., 1]
    m2 = nx * nx + ny * ny
    sc = np.where(m2 > 0.72, np.sqrt(0.72 / np.maximum(m2, 1e-6)), 1.0)
    nx, ny = nx * sc, ny * sc
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.04, 1.0))
    out = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return Image.fromarray(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8), "RGB")


def encode_phone_ktx2(src_png: Path, dst_ktx2: Path, channel: str, res: int, *, basisu_threads: int = 2) -> dict[str, Any]:
    """Resize source PNG cleanly to `res` (if needed) and encode as phone-tier KTX2, then validate."""
    dst_ktx2.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_png) as im:
        has_alpha = im.mode in ("RGBA", "LA")
        needs_resize = im.size != (res, res)
        if needs_resize:
            im_r = im.resize((res, res), Image.Resampling.LANCZOS)
            if channel == "normal":
                im_r = normalize_normal_image(im_r)
        else:
            im_r = im.copy()

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = Path(tf.name)
    try:
        im_r.save(tmp_png, optimize=False)
        cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(tmp_png), "-output_file", str(dst_ktx2)]
        if channel == "normal":
            # UASTC ONLY for normals — stronger RDO + Zstd level 18 supercompression!
            # 1K hero normals (runners, bed, curb, gears, deck): rdo_l 7.0; 512 non-hero normals: rdo_l 9.0.
            rdo_l = "7.0" if res >= 1024 else "9.0"
            rdo_b = "2.2" if res >= 1024 else "2.5"
            cmd += [
                "-uastc", "-uastc_level", "2",
                "-uastc_rdo_l", rdo_l, "-uastc_rdo_d", "65536",
                "-uastc_rdo_b", rdo_b, "-uastc_rdo_s", "24.0",
                "-ktx2_zstandard_level", "18",
                "-linear",
            ]
            codec = "UASTC"
        elif channel == "orm":
            # Packed Occlusion (R) + Roughness (G) + Metalness (B) in ONE ETC1S map!
            cmd += ["-q", "160", "-linear"]
            codec = "ETC1S"
        elif channel == "emissive":
            cmd += ["-q", "160"]
            codec = "ETC1S"
        else:  # basecolor
            cmd += ["-q", "175"]
            codec = "ETC1S"

        run_basisu(cmd, max_threads=basisu_threads)
        run_basisu(["basisu", "-validate", str(dst_ktx2)])
    finally:
        if tmp_png.exists():
            tmp_png.unlink()

    disk_bytes = dst_ktx2.stat().st_size
    # Resident GPU memory with full mipmap chain (sum_{k=0..n} 1/4^k = 4/3):
    # - UASTC transcodes to ASTC 4x4 (iOS/Android) or BC7 (desktop) = 1.0 byte/pixel (8 bpp).
    # - ETC1S RGB transcodes to ETC2 RGB / BC1 = 0.5 byte/pixel (4 bpp); ETC1S RGBA to ETC2 RGBA / BC3 / ASTC 4x4 = 1.0 byte/pixel (8 bpp).
    mip_pixels = (res * res) * (4.0 / 3.0)
    bpp_bytes_ios = 1.0 if (codec == "UASTC" or has_alpha) else 0.5
    gpu_bytes_compressed = int(round(mip_pixels * bpp_bytes_ios))
    gpu_bytes_rgba8 = int(round(mip_pixels * 4.0))

    return {
        "path": str(dst_ktx2.relative_to(ROOT)),
        "channel": channel,
        "resolution": res,
        "codec": codec,
        "has_alpha": has_alpha,
        "disk_bytes": disk_bytes,
        "gpu_bytes_mobile_etc2_astc": gpu_bytes_compressed,
        "gpu_bytes_rgba8_fallback": gpu_bytes_rgba8,
    }


def main() -> None:
    enable_budget("build_phone_tier", budget_mb=1024)
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2,
                    help="Bounded worker pool (clamped to <=2; total basisu threads <=4)")
    ap.add_argument("--layout", choices=("folder", "suffix"), default="folder",
                    help="folder: app/public/textures-phone/<id>/<prefix><ch>.ktx2; suffix: app/public/textures/<id>/<prefix><ch>_phone.ktx2")
    args = ap.parse_args()
    workers = cap_workers(args.workers)
    b_threads = basisu_threads_for_workers(workers)

    manifests = sorted(
        (json.loads(p.read_text()) for p in ASSETS.glob("*/material.json")),
        key=lambda x: x["index"],
    )

    jobs: list[tuple[str, str, str, Path, Path, int]] = []
    # Also compute desktop 1K & 2K totals for direct comparison!
    desktop_1k_bytes = 0
    desktop_2k_bytes = 0
    desktop_1k_gpu_bytes = 0

    for m in manifests:
        mid = m["id"]
        multi = len(m["variants"]) > 1
        for v in m["variants"]:
            vid = v["id"]
            prefix = f"{vid}_" if multi else ""
            res = target_resolution(mid, vid)
            f1k = v["files"]["png_1k"]
            k1k = v["files"]["ktx2_1k"]
            k2k = v["files"]["ktx2_2k"]

            for ch, relp in k1k.items():
                p = ROOT / relp
                if p.exists():
                    desktop_1k_bytes += p.stat().st_size
                    # Desktop 1K had UASTC on normal/roughness/ao/orm + ETC1S on basecolor
                    bpp = 0.5 if ch == "basecolor" else 1.0
                    desktop_1k_gpu_bytes += int(round(1024 * 1024 * (4.0 / 3.0) * bpp))
            for ch, relp in k2k.items():
                p = ROOT / relp
                if p.exists():
                    desktop_2k_bytes += p.stat().st_size

            # Phone tier ships ONLY basecolor, normal, packed orm, and optional emissive! (NO separate ao/roughness/metallic/height!)
            phone_channels = ["basecolor", "normal", "orm"]
            if "emissive" in f1k:
                phone_channels.append("emissive")

            for ch in phone_channels:
                ch_res = target_resolution(mid, vid, ch)
                src_png = ROOT / f1k[ch]
                if args.layout == "folder":
                    dst_ktx2 = PHONE_KTX2 / mid / f"{prefix}{ch}.ktx2"
                else:
                    dst_ktx2 = DESKTOP_KTX2 / mid / f"{prefix}{ch}_phone.ktx2"
                jobs.append((mid, vid, ch, src_png, dst_ktx2, ch_res))

    # Also include the 6 feathered WP-24 runner-area camera-projected maps (512 on phone, ETC1S albedo RGBA + UASTC normal!)
    proj_manifest_p = ASSETS / "runner-projected" / "blend_manifest.json"
    proj_jobs: list[tuple[str, str, Path, Path, int]] = []
    if proj_manifest_p.exists():
        pm = json.loads(proj_manifest_p.read_text())
        for bid, entry in pm.get("blends", {}).items():
            # Runners 1 & 2 are hero close-ups -> 1024 ETC1S RGBA + 512 UASTC normal; curb/stone/post/floor -> 512
            res_a = 1024 if bid.startswith("runner-n-") else 512
            res_n = 512
            for ch_key, src_key, res_ch in (("basecolor", "albedo_png", res_a), ("normal", "normal_png", res_n)):
                src_p = ROOT / entry[src_key]
                dst_p = (PHONE_KTX2 / "runner-projected" / f"{bid}_{ch_key}.ktx2") if args.layout == "folder" else (DESKTOP_KTX2 / "runner-projected" / f"{bid}_{ch_key}_phone.ktx2")
                proj_jobs.append((bid, ch_key, src_p, dst_p, res_ch))

    print(f"Encoding {len(jobs)} catalog phone-tier KTX2 maps + {len(proj_jobs)} runner-projected phone maps ({workers} workers x {b_threads} basisu threads)...")
    results: dict[tuple[str, str, str], dict[str, Any]] = {}
    proj_results: dict[tuple[str, str], dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(encode_phone_ktx2, src, dst, ch, res, basisu_threads=b_threads): (mid, vid, ch)
            for (mid, vid, ch, src, dst, res) in jobs
        }
        pfuts = {
            ex.submit(encode_phone_ktx2, src, dst, ch, res, basisu_threads=b_threads): (bid, ch)
            for (bid, ch, src, dst, res) in proj_jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            key = futs[fut]
            results[key] = fut.result()
        for fut in concurrent.futures.as_completed(pfuts):
            key = pfuts[fut]
            proj_results[key] = fut.result()

    # Update every material.json with its `ktx2_phone` mapping & summarize exact disk + GPU VRAM totals!
    total_phone_bytes = 0
    total_phone_gpu_mobile = 0
    total_phone_gpu_rgba8 = 0
    per_material_summary = []

    for m in manifests:
        mid = m["id"]
        m_disk = 0
        m_gpu = 0
        for v in m["variants"]:
            vid = v["id"]
            res = target_resolution(mid, vid, "basecolor")
            res_n = target_resolution(mid, vid, "normal")
            p_map: dict[str, Any] = {"resolution": res, "normal_resolution": res_n}
            v_disk = 0
            v_gpu = 0
            for ch in ("basecolor", "normal", "orm", "emissive"):
                if (mid, vid, ch) in results:
                    r = results[(mid, vid, ch)]
                    p_map[ch] = r["path"]
                    v_disk += r["disk_bytes"]
                    v_gpu += r["gpu_bytes_mobile_etc2_astc"]
                    total_phone_bytes += r["disk_bytes"]
                    total_phone_gpu_mobile += r["gpu_bytes_mobile_etc2_astc"]
                    total_phone_gpu_rgba8 += r["gpu_bytes_rgba8_fallback"]
            v["files"]["ktx2_phone"] = p_map
            m_disk += v_disk
            m_gpu += v_gpu
        (ASSETS / mid / "material.json").write_text(json.dumps(m, indent=2) + "\n")
        per_material_summary.append({
            "index": m["index"],
            "id": mid,
            "wp": m.get("wp", "WP-08"),
            "variants": len(m["variants"]),
            "resolutions": sorted({target_resolution(mid, v["id"]) for v in m["variants"]}),
            "disk_kb": round(m_disk / 1024.0, 1),
            "gpu_mobile_mb": round(m_gpu / (1024.0 * 1024.0), 2),
        })

    proj_disk = sum(r["disk_bytes"] for r in proj_results.values())
    proj_gpu = sum(r["gpu_bytes_mobile_etc2_astc"] for r in proj_results.values())

    # Update runner-projected/blend_manifest.json with phone paths too
    if proj_manifest_p.exists():
        pm = json.loads(proj_manifest_p.read_text())
        for bid, entry in pm.get("blends", {}).items():
            entry["ktx2_phone"] = {
                "albedo": proj_results[(bid, "basecolor")]["path"],
                "normal": proj_results[(bid, "normal")]["path"],
                "albedo_res": proj_results[(bid, "basecolor")]["resolution"],
                "normal_res": proj_results[(bid, "normal")]["resolution"],
            }
        proj_manifest_p.write_text(json.dumps(pm, indent=2) + "\n")

    # Measure exact subset actively worn by blender/out/mill.glb (from glTF materials[*].extras.library)!
    worn_pairs: set[tuple[str, str]] = set()
    glb_p = ROOT / "blender" / "out" / "mill.glb"
    if glb_p.exists():
        import struct
        raw = glb_p.read_bytes()
        if raw[:4] == b"glTF":
            jlen = struct.unpack("<I", raw[12:16])[0]
            gltf = json.loads(raw[20:20 + jlen].decode("utf-8"))
            for gm in gltf.get("materials", []):
                lib_ex = gm.get("extras", {}).get("library")
                if isinstance(lib_ex, dict) and "material" in lib_ex and "variant" in lib_ex:
                    worn_pairs.add((lib_ex["material"], lib_ex["variant"]))
    # Also add WP-21d surroundings, WP-21e signage, and WP-21f upper-cap materials that the mill wears
    worn_pairs.update({
        ("env-zaan-water", "default"),
        ("env-foreground-reeds", "default"),
        ("env-quay-timber", "default"),
        ("env-dyke-grass-path", "dyke-grass"),
        ("env-dyke-grass-path", "dyke-path"),
        ("env-skyline-backdrop", "default"),
        ("mill-signage", "drive-exit-board"),
        ("mill-signage", "drive-exit-light"),
        ("mill-signage", "stage-door-danger"),
        ("mill-signage", "drive-krommenie-board"),
        ("mill-signage", "drive-wall-panorama"),
        ("mill-signage", "drive-wall-notice"),
        ("mill-signage", "ground-verfwaren-board"),
        ("cap-interior-thatch", "default"),
        ("cap-brake-wheel", "rim-polished"),
        ("cap-brake-wheel", "wallower-oak"),
        ("cap-brake-blocks", "charred-elm"),
        ("cap-brake-blocks", "lever-oak"),
        ("cap-structural-timber", "frame-oak"),
        ("cap-structural-timber", "curb-greased"),
        ("cap-structural-timber", "upper-floor-pine"),
        ("cap-windshaft-iron", "default"),
    })
    worn_disk = 0
    worn_gpu = 0
    worn_norm_disk = 0
    glb_only_disk = 0
    glb_only_norm_disk = 0
    glb_only_pairs: set[tuple[str, str]] = set()
    if glb_p.exists():
        import struct
        raw = glb_p.read_bytes()
        if raw[:4] == b"glTF":
            jlen = struct.unpack("<I", raw[12:16])[0]
            gltf = json.loads(raw[20:20 + jlen].decode("utf-8"))
            for gm in gltf.get("materials", []):
                lib_ex = gm.get("extras", {}).get("library")
                if isinstance(lib_ex, dict) and "material" in lib_ex and "variant" in lib_ex:
                    glb_only_pairs.add((lib_ex["material"], lib_ex["variant"]))
    for (mid, vid, ch), r in results.items():
        if (mid, vid) in worn_pairs:
            worn_disk += r["disk_bytes"]
            worn_gpu += r["gpu_bytes_mobile_etc2_astc"]
            if ch == "normal":
                worn_norm_disk += r["disk_bytes"]
        if (mid, vid) in glb_only_pairs:
            glb_only_disk += r["disk_bytes"]
            if ch == "normal":
                glb_only_norm_disk += r["disk_bytes"]

    cat_norm_disk = sum(r["disk_bytes"] for (mid, vid, ch), r in results.items() if ch == "normal")

    report = {
        "layout": args.layout,
        "phone_dir": "app/public/textures-phone" if args.layout == "folder" else "app/public/textures (*_phone.ktx2)",
        "compression_policy": {
            "basecolor": "ETC1S (Basis LZ -q 175, sRGB, mipmapped)",
            "orm": "Packed single map (R=AO, G=Roughness, B=Metallic) — ETC1S (Basis LZ -q 160, linear, mipmapped)",
            "normal": "UASTC (-uastc_level 2, 1K hero rdo_l=7.0 / 512 non-hero rdo_l=9.0, rdo_d=65536, Zstd level 18, linear, mipmapped)",
            "emissive": "ETC1S (Basis LZ -q 160, sRGB, mipmapped)",
            "dropped_channels": ["separate ao", "separate roughness", "separate metallic", "height/displacement"],
        },
        "resolution_policy": {
            "hero_1k_materials": sorted(HERO_1K_MATERIALS),
            "hero_1k_normals": sorted(f"{m}:{v}" for m, v in HERO_1K_NORMALS),
            "variant_overrides": {f"{k[0]}:{k[1]}": v for k, v in VARIANT_RES_OVERRIDE.items()},
            "default_small_distant_res": 512,
        },
        "totals_mill_glb_currently_worn": {
            "variant_count": len(glb_only_pairs),
            "phone_tier_disk_mb": round(glb_only_disk / (1024.0 * 1024.0), 2),
            "normals_only_disk_mb": round(glb_only_norm_disk / (1024.0 * 1024.0), 2),
        },
        "totals_model_worn_plus_surroundings": {
            "worn_variant_count": len(worn_pairs),
            "phone_tier_disk_mb": round(worn_disk / (1024.0 * 1024.0), 2),
            "normals_only_disk_mb": round(worn_norm_disk / (1024.0 * 1024.0), 2),
            "phone_tier_plus_runner_projected_disk_mb": round((worn_disk + proj_disk) / (1024.0 * 1024.0), 2),
            "phone_tier_ceiling_mb": 40.0,
            "under_ceiling": (worn_disk + proj_disk) <= 40.0 * 1024 * 1024,
            "resident_gpu_vram_mobile_etc2_astc_mb": round(worn_gpu / (1024.0 * 1024.0), 2),
            "resident_gpu_vram_plus_projected_mb": round((worn_gpu + proj_gpu) / (1024.0 * 1024.0), 2),
        },
        "totals_catalog_41_materials_70_variants": {
            "material_count": len(manifests),
            "variant_count": sum(len(m["variants"]) for m in manifests),
            "phone_tier_disk_mb": round(total_phone_bytes / (1024.0 * 1024.0), 2),
            "normals_only_disk_mb": round(cat_norm_disk / (1024.0 * 1024.0), 2),
            "phone_tier_plus_runner_projected_disk_mb": round((total_phone_bytes + proj_disk) / (1024.0 * 1024.0), 2),
            "phone_tier_ceiling_mb": 40.0,
            "under_ceiling": (total_phone_bytes + proj_disk) <= 40.0 * 1024 * 1024,
            "desktop_1k_disk_mb": round(desktop_1k_bytes / (1024.0 * 1024.0), 2),
            "desktop_2k_disk_mb": round(desktop_2k_bytes / (1024.0 * 1024.0), 2),
            "savings_vs_desktop_1k_pct": round((1.0 - total_phone_bytes / max(desktop_1k_bytes, 1)) * 100.0, 1),
            "resident_gpu_vram_mobile_etc2_astc_mb": round(total_phone_gpu_mobile / (1024.0 * 1024.0), 2),
            "resident_gpu_vram_plus_projected_mb": round((total_phone_gpu_mobile + proj_gpu) / (1024.0 * 1024.0), 2),
            "resident_gpu_vram_rgba8_uncompressed_mb": round(total_phone_gpu_rgba8 / (1024.0 * 1024.0), 2),
            "desktop_1k_resident_gpu_vram_mb": round(desktop_1k_gpu_bytes / (1024.0 * 1024.0), 2),
        },
        "runner_projected_6_blends": {
            "disk_mb": round(proj_disk / (1024.0 * 1024.0), 2),
            "gpu_mobile_mb": round(proj_gpu / (1024.0 * 1024.0), 2),
        },
        "per_material": per_material_summary,
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2) + "\n")

    tg = report["totals_mill_glb_currently_worn"]
    tw = report["totals_model_worn_plus_surroundings"]
    t = report["totals_catalog_41_materials_70_variants"]
    print("\n=== PHONE TEXTURE TIER SUMMARY ===")
    print(f"  Current mill.glb ({tg['variant_count']} variants) Phone Disk          : {tg['phone_tier_disk_mb']:.2f} MB  (normals only: {tg['normals_only_disk_mb']:.2f} MB)")
    print(f"  Model-Worn ({tw['worn_variant_count']} variants + env/sign/cap) Disk  : {tw['phone_tier_disk_mb']:.2f} MB  (normals: {tw['normals_only_disk_mb']:.2f} MB; +projected: {tw['phone_tier_plus_runner_projected_disk_mb']:.2f} MB, <=40 MB: {'PASS' if tw['under_ceiling'] else 'FAIL'})")
    print(f"  Model-Worn Resident GPU VRAM (Mobile ETC2/ASTC)      : {tw['resident_gpu_vram_mobile_etc2_astc_mb']:.2f} MB  (+projected: {tw['resident_gpu_vram_plus_projected_mb']:.2f} MB)")
    print(f"  Full Catalog ({t['material_count']} materials / {t['variant_count']} variants) Phone Disk : {t['phone_tier_disk_mb']:.2f} MB  (normals: {t['normals_only_disk_mb']:.2f} MB; +projected: {t['phone_tier_plus_runner_projected_disk_mb']:.2f} MB, <=40 MB: {'PASS' if t['under_ceiling'] else 'FAIL'}; vs Desktop 1K: {t['desktop_1k_disk_mb']:.2f} MB, -{t['savings_vs_desktop_1k_pct']}%)")
    print(f"  Full Catalog Resident GPU VRAM (Mobile ETC2/ASTC)    : {t['resident_gpu_vram_mobile_etc2_astc_mb']:.2f} MB  (+projected: {t['resident_gpu_vram_plus_projected_mb']:.2f} MB; Desktop 1K VRAM: {t['desktop_1k_resident_gpu_vram_mb']:.2f} MB)")
    print(f"  Wrote {REPORT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
