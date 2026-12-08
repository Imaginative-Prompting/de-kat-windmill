#!/usr/bin/env python3
"""Bake complete opaque 0..1-chart PBR textures (basecolor, normal, roughness, ao, orm)
across all 4 tiers (2K/1K desktop, phone, 128px preview) for all three camera-projected
material families and register them cleanly in assets/materials/catalog.json:

  - Index 48: runner-projected   (IMG_2036, 6 variants: runner-n-1, runner-n-2, bed-n-stone, bed-n-curb, base-post, floor-0)
  - Index 49: drive-projected    (IMG_2037, 7 variants: stone-wheel-n, stone-wheel-s, lantern, lower-wallower, cam-wheel, upright-shaft, floor-1)
  - Index 50: kapperij-projected (IMG_2053, 5 variants: tub, kapperij-frame, stamperpotten, runner-s-1, bed-s)

Why opaque full-atlas PBR maps?
  app/src/render/library.ts dresses every mesh with ONE opaque Triplanar(uv=true) material
  sampling TEXCOORD_0 (`basecolor`, `orm`, `normal`) with progressive 128px preview -> phone -> 1K/2K.
  Compositing each feathered straight-alpha camera projection over its harmonized tileable PBR
  across the full 0..1 `UVMap_Footage` atlas means:
    - Filmed faces display the exact camera-projected marks, wear & pigment
    - Unfilmed faces (back sides, hubs, occluded faces) seamlessly wear the harmonized tileable PBR
    - Zero black/empty texels, zero shader changes required in app/src/render/library.ts
    - Original straight-alpha `*_albedo_1k.png` + `blend_manifest.json` remain intact for Blender.

Also writes `assets/materials/projection_mapping.json` for `the model build` so `build_mill.py`
can assign `extras.library = { material, variant }` (no `uv_scale_m` for 0..1 charts) + `TEXCOORD_0`
via procedural `runner_uv.assign()` / `wp24b_uv.assign()`.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "materials"))
from _mem_guard import assert_image_array, enable_budget, lin_to_srgb_f32, load_rgb_f32, load_rgba_f32, release, run_basisu, srgb_to_lin_f32  # noqa: E402
ASSETS = ROOT / "assets" / "materials"
DESKTOP_KTX2 = ROOT / "app" / "public" / "textures"
PHONE_KTX2 = ROOT / "app" / "public" / "textures-phone"
PREVIEW_KTX2 = ROOT / "app" / "public" / "textures-preview"
CATALOG_JSON = ASSETS / "catalog.json"


def srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return srgb_to_lin_f32(x)


def lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return lin_to_srgb_f32(x)


def to_hex(rgb01: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb01))


def tile_image(path: Path, tiles: int, size: int = 1024, mode: str = "RGB") -> np.ndarray:
    with Image.open(path) as raw:
        im = raw.convert(mode)
        cell = max(64, size // tiles)
        small = np.asarray(im.resize((cell, cell), Image.Resampling.LANCZOS), dtype=np.float32) / np.float32(255.0)
    if small.ndim == 2:
        tiled = np.tile(small, (tiles, tiles))
    else:
        tiled = np.tile(small, (tiles, tiles, 1))
    if tiled.shape[0] != size or tiled.shape[1] != size:
        tiled = cv2.resize(tiled, (size, size), interpolation=cv2.INTER_LINEAR)
    return assert_image_array(tiled.astype(np.float32), name="tile_image")


def encode_ktx2(png_p: Path, ktx_p: Path, mode: str, *, max_threads: int | None = None) -> int:
    """Encode KTX2 matching build_phone_tier.py / build_materials.py conventions (bounded threads)."""
    ktx_p.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["basisu", "-ktx2", "-mipmap", "-file", str(png_p), "-output_file", str(ktx_p)]
    if mode == "desktop_color":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5"]
    elif mode == "desktop_linear":
        cmd += ["-uastc", "-uastc_level", "2", "-uastc_rdo_l", "1.5", "-linear"]
    elif mode == "desktop_normal":
        cmd += ["-uastc", "-uastc_level", "2", "-normal_map", "-linear"]
    elif mode == "phone_color":
        cmd += ["-q", "185"]
    elif mode == "phone_orm":
        cmd += ["-q", "160", "-linear"]
    elif mode == "phone_normal":
        cmd += [
            "-uastc", "-uastc_level", "2",
            "-uastc_rdo_l", "9.0", "-uastc_rdo_d", "65536", "-uastc_rdo_b", "2.5", "-uastc_rdo_s", "24.0",
            "-ktx2_zstandard_level", "18", "-linear",
        ]
    elif mode == "preview_color":
        cmd += ["-q", "185"]
    elif mode == "preview_orm":
        cmd += ["-q", "160", "-linear"]
    else:
        raise ValueError(f"Unknown KTX2 mode: {mode}")
    run_basisu(cmd, max_threads=max_threads)
    run_basisu(["basisu", "-validate", str(ktx_p)])
    return ktx_p.stat().st_size


def box_downscale_srgb(rgb01: np.ndarray, out_res: int) -> np.ndarray:
    """Mean-preserving linear-light box downscale so preview matches 1K/phone mean colour identically."""
    h, w = rgb01.shape[:2]
    f = h // out_res
    lin = srgb_to_lin(rgb01)
    lin_s = lin.reshape(out_res, f, out_res, f, 3).mean(axis=(1, 3))
    return np.clip(lin_to_srgb(lin_s), 0.0, 1.0)


def box_downscale_linear(arr: np.ndarray, out_res: int) -> np.ndarray:
    h, w = arr.shape[:2]
    f = h // out_res
    if arr.ndim == 2:
        return arr.reshape(out_res, f, out_res, f).mean(axis=(1, 3))
    return arr.reshape(out_res, f, out_res, f, arr.shape[2]).mean(axis=(1, 3))


def save_and_encode_variant(
    mat_id: str,
    var_id: str,
    base_prefix_1k: Path,
    overlay_alb_png: Path,
    overlay_nrm_png: Path,
    gain_lin: list[float],
    tiles: int,
    phone_color_res: int,
    phone_normal_res: int,
    blender_name: str,
    label: str,
    part_name: str,
    clip: str,
    covered_texels: int,
) -> tuple[dict[str, Any], int, int]:
    """Composite feathered projection over harmonized tiled PBR -> write 2K/1K PNGs + all 4 KTX2 tiers."""
    out_mat = ASSETS / mat_id
    out_desk = DESKTOP_KTX2 / mat_id
    out_phone = PHONE_KTX2 / mat_id
    out_prev = PREVIEW_KTX2 / mat_id
    for d in (out_mat, out_desk, out_phone, out_prev):
        d.mkdir(parents=True, exist_ok=True)

    # Locate underlying tileable 1K maps from base_prefix_1k (e.g. .../rim_basecolor_1k.png -> prefix .../rim_)
    stem = base_prefix_1k.name
    if stem.endswith("basecolor_1k.png"):
        pref = stem[: -len("basecolor_1k.png")]
    else:
        raise ValueError(f"Unexpected basecolor filename: {base_prefix_1k}")
    bdir = base_prefix_1k.parent
    p_base_bc = bdir / f"{pref}basecolor_1k.png"
    p_base_nrm = bdir / f"{pref}normal_1k.png"
    p_base_rgh = bdir / f"{pref}roughness_1k.png"
    p_base_ao = bdir / f"{pref}ao_1k.png"

    # 1. Tile underlying PBR maps onto the 1024x1024 0..1 chart
    base_bc = tile_image(p_base_bc, tiles, 1024, "RGB")
    base_nrm = tile_image(p_base_nrm, tiles, 1024, "RGB")
    base_rgh = tile_image(p_base_rgh, tiles, 1024, "L")
    base_ao = tile_image(p_base_ao, tiles, 1024, "L")

    # Apply harmonization gain so unprojected areas match filmed tone seamlessly without blowouts
    if mat_id == "runner-projected" and var_id in ("runner-n-1", "runner-n-2"):
        g_soft = np.clip([float(x) for x in gain_lin], 0.75, 1.78).astype(np.float32)
    else:
        g_soft = np.clip([0.5 + 0.5 * float(x) for x in gain_lin], 0.70, 1.45).astype(np.float32)
    base_lin = np.clip(srgb_to_lin(base_bc) * g_soft[None, None, :], 0.0, 1.0)

    # For chopping tub (wp24b_uv.py): bottom half v in [0.02, 0.46] (rows y >= 532) is weathered outer staves,
    # while top half v in [0.50, 0.98] (rows y < 532) is tub-inner + tub-rim + inner floor -> red dyewood interior!
    if mat_id == "kapperij-projected" and var_id == "tub":
        tub_dir = ASSETS / "chopping-tub"
        int_bc = tile_image(tub_dir / "interior-red_basecolor_1k.png", tiles, 1024, "RGB")
        int_nrm = tile_image(tub_dir / "interior-red_normal_1k.png", tiles, 1024, "RGB")
        int_rgh = tile_image(tub_dir / "interior-red_roughness_1k.png", tiles, 1024, "L")
        int_ao = tile_image(tub_dir / "interior-red_ao_1k.png", tiles, 1024, "L")
        split_y = 532  # v = 1 - 532/1024 = 0.480 (cleanly between tub-outer <= 0.46 and tub-inner/rim >= 0.50)
        base_lin[:split_y] = np.clip(srgb_to_lin(int_bc[:split_y]), 0.0, 1.0)
        base_nrm[:split_y] = int_nrm[:split_y]
        base_rgh[:split_y] = int_rgh[:split_y]
        base_ao[:split_y] = int_ao[:split_y]

    # 2. Load feathered straight-alpha camera projection & filmed tangent normal
    ov_rgba = np.asarray(Image.open(overlay_alb_png).convert("RGBA"), dtype=np.float32) / 255.0
    if ov_rgba.shape[:2] != (1024, 1024):
        ov_rgba = cv2.resize(ov_rgba, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    ov_lin = srgb_to_lin(ov_rgba[..., :3])
    alpha = np.clip(ov_rgba[..., 3:4], 0.0, 1.0)

    ov_nrm = np.asarray(Image.open(overlay_nrm_png).convert("RGB"), dtype=np.float32) / 255.0
    if ov_nrm.shape[:2] != (1024, 1024):
        ov_nrm = cv2.resize(ov_nrm, (1024, 1024), interpolation=cv2.INTER_LINEAR)

    # 3. Linear-light composite basecolor & tangent-space composite normal!
    comp_lin = (1.0 - alpha) * base_lin + alpha * ov_lin
    comp_srgb = np.clip(lin_to_srgb(comp_lin), 0.0, 1.0)

    # Blend normals (75% projected relief where alpha=1, keeping fine stone/grain texture)
    bn = base_nrm * 2.0 - 1.0
    on = ov_nrm * 2.0 - 1.0
    na = alpha * 0.75
    cn = (1.0 - na) * bn + na * on
    cn /= np.maximum(np.linalg.norm(cn, axis=-1, keepdims=True), 1e-6)
    comp_nrm = np.clip(cn * 0.5 + 0.5, 0.0, 1.0)

    # Subtle AO crevice modulation from filmed luminance where alpha > 0
    ov_lum = 0.2126 * ov_rgba[..., 0] + 0.7152 * ov_rgba[..., 1] + 0.0722 * ov_rgba[..., 2]
    med_lum = float(np.median(ov_lum[alpha[..., 0] > 0.5])) if np.any(alpha[..., 0] > 0.5) else 0.5
    filmed_ao = np.clip(0.85 + 0.25 * (ov_lum / max(med_lum, 0.05) - 0.5), 0.65, 1.0)
    comp_ao = np.clip((1.0 - alpha[..., 0]) * base_ao + alpha[..., 0] * (0.55 * base_ao + 0.45 * filmed_ao), 0.0, 1.0)
    comp_rgh = np.clip(base_rgh, 0.0, 1.0)
    comp_orm = np.stack([comp_ao, comp_rgh, np.zeros_like(comp_ao)], axis=-1)

    med_hex = to_hex(np.median(comp_srgb.reshape(-1, 3), axis=0))

    # 4. Save 1K & 2K PNGs (matching verify_library.py exact contract)
    imgs_1k = {
        "basecolor": Image.fromarray(np.clip(comp_srgb * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "normal": Image.fromarray(np.clip(comp_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
        "roughness": Image.fromarray(np.clip(comp_rgh * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "ao": Image.fromarray(np.clip(comp_ao * 255.0 + 0.5, 0, 255).astype(np.uint8), "L"),
        "orm": Image.fromarray(np.clip(comp_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB"),
    }

    files: dict[str, Any] = {"png_2k": {}, "png_1k": {}, "ktx2_2k": {}, "ktx2_1k": {}, "ktx2_phone": {}, "ktx2_preview": {}}

    for ch, im1 in imgs_1k.items():
        p1 = out_mat / f"{var_id}_{ch}_1k.png"
        p2 = out_mat / f"{var_id}_{ch}_2k.png"
        im1.save(p1, optimize=True)
        im1.resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        files["png_1k"][ch] = str(p1.relative_to(ROOT))
        files["png_2k"][ch] = str(p2.relative_to(ROOT))

        k1 = out_desk / f"{var_id}_{ch}_1k.ktx2"
        k2 = out_desk / f"{var_id}_{ch}_2k.ktx2"
        kmode = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        encode_ktx2(p1, k1, kmode)
        # 2K KTX2: keep ETC1S for non-normal to stay compact on disk, UASTC for normal
        kmode2 = "desktop_normal" if ch == "normal" else ("phone_color" if ch == "basecolor" else "phone_orm")
        encode_ktx2(p2, k2, kmode2)
        files["ktx2_1k"][ch] = str(k1.relative_to(ROOT))
        files["ktx2_2k"][ch] = str(k2.relative_to(ROOT))

    # 5. Phone tier (ETC1S basecolor & ORM, tight UASTC+zstd normal)
    phone_bytes = 0
    tmp_dir = out_phone / "_tmp"
    tmp_dir.mkdir(exist_ok=True)
    try:
        # basecolor
        ph_bc = comp_srgb if phone_color_res == 1024 else box_downscale_srgb(comp_srgb, phone_color_res)
        t_bc = tmp_dir / f"{var_id}_bc.png"
        Image.fromarray(np.clip(ph_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_bc)
        kp_bc = out_phone / f"{var_id}_basecolor.ktx2"
        phone_bytes += encode_ktx2(t_bc, kp_bc, "phone_color")

        # orm (512 on phone)
        ph_orm = box_downscale_linear(comp_orm, 512)
        t_orm = tmp_dir / f"{var_id}_orm.png"
        Image.fromarray(np.clip(ph_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_orm)
        kp_orm = out_phone / f"{var_id}_orm.ktx2"
        phone_bytes += encode_ktx2(t_orm, kp_orm, "phone_orm")

        # normal
        ph_nrm = comp_nrm if phone_normal_res == 1024 else box_downscale_linear(comp_nrm, phone_normal_res)
        if phone_normal_res != 1024:
            vn = ph_nrm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nrm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        t_nrm = tmp_dir / f"{var_id}_nrm.png"
        Image.fromarray(np.clip(ph_nrm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(t_nrm)
        kp_nrm = out_phone / f"{var_id}_normal.ktx2"
        phone_bytes += encode_ktx2(t_nrm, kp_nrm, "phone_normal")

        files["ktx2_phone"] = {
            "resolution": phone_color_res,
            "normal_resolution": phone_normal_res,
            "basecolor": str(kp_bc.relative_to(ROOT)),
            "normal": str(kp_nrm.relative_to(ROOT)),
            "orm": str(kp_orm.relative_to(ROOT)),
        }

        # 6. 128px Preview tier (mean-preserving linear-light box downscale, ETC1S basecolor + orm)
        prev_bytes = 0
        pv_bc = box_downscale_srgb(comp_srgb, 128)
        pv_orm = box_downscale_linear(comp_orm, 128)
        tp_bc = tmp_dir / f"{var_id}_pv_bc.png"
        tp_orm = tmp_dir / f"{var_id}_pv_orm.png"
        Image.fromarray(np.clip(pv_bc * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_bc)
        Image.fromarray(np.clip(pv_orm * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGB").save(tp_orm)
        kv_bc = out_prev / f"{var_id}_basecolor.ktx2"
        kv_orm = out_prev / f"{var_id}_orm.ktx2"
        prev_bytes += encode_ktx2(tp_bc, kv_bc, "preview_color")
        prev_bytes += encode_ktx2(tp_orm, kv_orm, "preview_orm")
        files["ktx2_preview"] = {
            "resolution": 128,
            "basecolor": str(kv_bc.relative_to(ROOT)),
            "orm": str(kv_orm.relative_to(ROOT)),
        }
    finally:
        for f in tmp_dir.glob("*"):
            f.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()

    variant_doc = {
        "id": var_id,
        "label": label,
        "blender_name": blender_name,
        "target_object": part_name,
        "uv_layer": "UVMap_Footage",
        "uv_chart": "0..1 non-overlapping camera-projection atlas (omit uv_scale_m in extras.library)",
        "covered_texels": covered_texels,
        "footage_clip": clip,
        "achieved_median_srgb_hex": med_hex,
        "target_srgb_hex": med_hex,
        "files": files,
    }
    print(f"  [{mat_id}/{var_id:15s}] med={med_hex} | phone={phone_bytes/1024:5.0f} KB ({phone_color_res}/{phone_normal_res}) | prev={prev_bytes/1024:4.1f} KB")
    return variant_doc, phone_bytes, prev_bytes


def build_family(
    index: int,
    wp: str,
    mat_id: str,
    name: str,
    where_used: str,
    clip: str,
    uv_module: str,
    uv_blend: str,
    blend_manifest_path: Path,
    roughness_range: list[float],
    variant_specs: list[tuple[str, int, int, int, str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """variant_specs: (var_id, tiles, phone_color_res, phone_normal_res, blender_name, label)"""
    bm = json.loads(blend_manifest_path.read_text())
    blends = bm["blends"]

    variants = []
    mapping_rows = []
    tot_phone = 0
    tot_prev = 0
    contract_parts = []
    footage_prov: dict[str, Any] = {
        "clip": clip,
        "source_glb_sha256": bm.get("source_glb_sha256", ""),
        "uv_layer": bm.get("uv_layer", "UVMap_Footage"),
        "uv_module": uv_module,
        "blend_manifest": str(blend_manifest_path.relative_to(ROOT)),
    }

    for var_id, tiles, ph_c, ph_n, bname, label in variant_specs:
        if var_id not in blends:
            print(f"  [skip] {mat_id}/{var_id} not in {blend_manifest_path.name}")
            continue
        be = blends[var_id]
        base_png = ROOT / be.get("base_material_png", be.get("base_tileable_png"))
        if mat_id == "kapperij-projected" and var_id == "tub":
            # Avoid repeating horizontal hoop stripes from chopping-tub/staves when tiling across 0..1 chart
            base_png = ASSETS / "kapperij-timber" / "beam_basecolor_1k.png"
        gain = be.get("base_harmonize_linear_gain", be.get("base_harmonize_gain_linear", [1.0, 1.0, 1.0]))
        ov_alb = ROOT / be["albedo_png"]
        ov_nrm = ROOT / be["normal_png"]
        part_name = be["object"]
        short_part = part_name.replace("part:", "")
        if short_part not in contract_parts:
            contract_parts.append(short_part)

        vdoc, pb, pvb = save_and_encode_variant(
            mat_id=mat_id,
            var_id=var_id,
            base_prefix_1k=base_png,
            overlay_alb_png=ov_alb,
            overlay_nrm_png=ov_nrm,
            gain_lin=gain,
            tiles=tiles,
            phone_color_res=ph_c,
            phone_normal_res=ph_n,
            blender_name=bname,
            label=label,
            part_name=part_name,
            clip=clip,
            covered_texels=int(be.get("covered_texels", 0)),
        )
        variants.append(vdoc)
        tot_phone += pb
        tot_prev += pvb
        mapping_rows.append(
            {
                "part": part_name,
                "extras_library": {"material": mat_id, "variant": var_id},
                "omit_uv_scale_m": True,
                "uv_layer": "UVMap_Footage",
                "uv_module": uv_module,
                "uv_blend": uv_blend,
                "covered_texels": int(be.get("covered_texels", 0)),
                "clip": clip,
            }
        )

    mat_doc = {
        "index": index,
        "wp": wp,
        "id": mat_id,
        "name": name,
        "where_used": where_used,
        "contract_parts": contract_parts,
        "scale_m": [1.0, 1.0],
        "scale_notes": "0..1 non-overlapping camera-projection UV chart (UVMap_Footage); omit uv_scale_m in GLB extras.library so app/src/render/uv-density.ts checks non-degeneracy only",
        "footage_provenance": footage_prov,
        "sources": [
            {
                "role": f"primary multi-frame 4K camera projection ({clip})",
                "provider": "Imaginative Prompting footage, 30 Nov 2026",
                "asset_id": clip,
                "license": "Project-owned capture",
            }
        ],
        "pbr": {
            "roughness_range": roughness_range,
            "metallic": 0.0,
            "normal_strength": 1.0,
            "alpha_mode": "OPAQUE",
            "double_sided": False,
        },
        "variants": variants,
        "blender_library": "blender/materials/windmill_materials.blend",
    }

    mat_json_p = ASSETS / mat_id / "material.json"
    mat_json_p.write_text(json.dumps(mat_doc, indent=2) + "\n")
    print(f"Wrote {mat_json_p.relative_to(ROOT)} ({len(variants)} variants | phone={tot_phone/1024/1024:.2f} MB | prev={tot_prev/1024:.1f} KB)\n")
    return mat_doc, mapping_rows


def catalog_entry_from_mat(m: dict[str, Any]) -> dict[str, Any]:
    pbr = m["pbr"]
    return {
        "index": m["index"],
        "wp": m["wp"],
        "id": m["id"],
        "name": m["name"],
        "scale_m": m["scale_m"],
        "alpha_mode": pbr.get("alpha_mode", "OPAQUE"),
        "double_sided": bool(pbr.get("double_sided", False)),
        "variants": [
            {
                "id": v["id"],
                "blender_name": v["blender_name"],
                "alpha_mode": v.get("alpha_mode", pbr.get("alpha_mode", "OPAQUE")),
                "ktx2_2k": v["files"]["ktx2_2k"],
                "ktx2_1k": v["files"]["ktx2_1k"],
                "ktx2_phone": v["files"]["ktx2_phone"],
                "ktx2_preview": v["files"]["ktx2_preview"],
            }
            for v in m["variants"]
        ],
        "manifest": f"assets/materials/{m['id']}/material.json",
    }


def main() -> None:
    import sys
    only = set(a for a in sys.argv[1:] if not a.startswith("-"))
    new_mats = []
    all_mappings: dict[str, Any] = {}

    # 1. Index 48: runner-projected (IMG_2036, WP-24)
    if not only or "runner-projected" in only:
        m48, map48 = build_family(
            index=48,
            wp="WP-24",
            mat_id="runner-projected",
            name="North chalk-runners area camera-projected PBR (IMG_2036, red-marked faces)",
            where_used="part:runner-n-1, part:runner-n-2 (hero red-marked runner stones), part:bed-n (stone + curb), part:base posts, part:floor-0",
            clip="IMG_2036.mov",
            uv_module="blender/projection/runner_uv.py:assign(obj)",
            uv_blend="local/projection/runner-area/runners-uv.blend",
            blend_manifest_path=ASSETS / "runner-projected" / "blend_manifest.json",
            roughness_range=[0.74, 0.96],
            variant_specs=[
                ("runner-n-1", 2, 1024, 512, "mat_proj_runner_n_1", "North runner stone 1 with filmed IMG_2036 red marks & chalk grain (0..1 UVMap_Footage)"),
                ("runner-n-2", 2, 1024, 512, "mat_proj_runner_n_2", "North runner stone 2 with filmed IMG_2036 red marks & chalk grain (0..1 UVMap_Footage)"),
                ("bed-n-stone", 3, 512, 512, "mat_proj_bed_n_stone", "North bed stone with filmed IMG_2036 chalk bed surface (0..1 UVMap_Footage)"),
                ("bed-n-curb", 3, 512, 512, "mat_proj_bed_n_curb", "North bed oak curb with filmed IMG_2036 chalk dust (0..1 UVMap_Footage)"),
                ("base-post", 4, 512, 512, "mat_proj_base_post", "Ground-floor main post with filmed IMG_2036 grain & chalk (0..1 UVMap_Footage)"),
                ("floor-0", 5, 512, 512, "mat_proj_floor_0", "Ground-floor boards around north bed with filmed IMG_2036 chalk wear (0..1 UVMap_Footage)"),
            ],
        )
        new_mats.append(m48)
        all_mappings["runner-projected"] = map48

    # 2. Index 49: drive-projected (IMG_2037, WP-24b)
    if not only or "drive-projected" in only:
        m49, map49 = build_family(
            index=49,
            wp="WP-24b",
            mat_id="drive-projected",
            name="Drive-floor gears & floorboards camera-projected PBR (IMG_2037)",
            where_used="part:stone-wheel-n, part:stone-wheel-s, part:lantern, part:lower-wallower, part:cam-wheel, part:upright-shaft, part:floor-1",
            clip="IMG_2037.mov",
            uv_module="blender/projection/wp24b_uv.py:assign(obj, part_name)",
            uv_blend="local/projection/drive-floor/drive-uv.blend",
            blend_manifest_path=ASSETS / "drive-projected" / "blend_manifest.json",
            roughness_range=[0.66, 0.94],
            variant_specs=[
                ("stone-wheel-n", 3, 1024, 512, "mat_proj_stone_wheel_n", "North stone wheel with filmed IMG_2037 oak wear (0..1 UVMap_Footage)"),
                ("stone-wheel-s", 3, 512, 512, "mat_proj_stone_wheel_s", "South stone wheel with filmed IMG_2037 oak wear (0..1 UVMap_Footage)"),
                ("lantern", 3, 512, 512, "mat_proj_lantern", "Drive-floor lantern pinion with filmed IMG_2037 timber & dust (0..1 UVMap_Footage)"),
                ("lower-wallower", 3, 1024, 512, "mat_proj_lower_wallower", "Lower wallower crown wheel with filmed IMG_2037 chalky wear (0..1 UVMap_Footage)"),
                ("cam-wheel", 3, 512, 512, "mat_proj_cam_wheel", "Cam wheel with filmed IMG_2037 dusty oak (0..1 UVMap_Footage)"),
                ("upright-shaft", 4, 512, 512, "mat_proj_upright_shaft", "Upright king shaft with filmed IMG_2037 dark seasoned oak (0..1 UVMap_Footage)"),
                ("floor-1", 5, 512, 512, "mat_proj_floor_1", "Drive-floor planks with filmed IMG_2037 dusty foot-wear (0..1 UVMap_Footage)"),
            ],
        )
        new_mats.append(m49)
        all_mappings["drive-projected"] = map49

    # 3. Index 50: kapperij-projected (IMG_2053, WP-24b)
    if not only or "kapperij-projected" in only:
        m50, map50 = build_family(
            index=50,
            wp="WP-24b",
            mat_id="kapperij-projected",
            name="Kapperij & Red Room camera-projected PBR (IMG_2053)",
            where_used="part:tub, part:kapperij-frame, part:stamperpotten, part:runner-s-1, part:bed-s",
            clip="IMG_2053.mov",
            uv_module="blender/projection/wp24b_uv.py:assign(obj, part_name)",
            uv_blend="local/projection/kapperij-redroom/kapperij-uv.blend",
            blend_manifest_path=ASSETS / "kapperij-projected" / "blend_manifest.json",
            roughness_range=[0.68, 0.96],
            variant_specs=[
                ("tub", 3, 1024, 512, "mat_proj_tub", "Kapperij chopping tub staves & red pigment rim from IMG_2053 (0..1 UVMap_Footage)"),
                ("kapperij-frame", 3, 512, 512, "mat_proj_kapperij_frame", "Kapperij timber frame posts & header from IMG_2053 (0..1 UVMap_Footage)"),
                ("stamperpotten", 3, 512, 512, "mat_proj_stamperpotten", "Stamperpotten timber trough & uprights from IMG_2053 (0..1 UVMap_Footage)"),
                ("runner-s-1", 3, 1024, 512, "mat_proj_runner_s_1", "Red Room south runner stone 1 with filmed IMG_2053 ochre coating (0..1 UVMap_Footage)"),
                ("bed-s", 3, 512, 512, "mat_proj_bed_s", "Red Room ochre pigment bed with filmed IMG_2053 cracks & curb (0..1 UVMap_Footage)"),
            ],
        )
        new_mats.append(m50)
        all_mappings["kapperij-projected"] = map50

    # Update assets/materials/catalog.json idempotently (preserve any skipped family from existing manifest)
    updated_ids = {m["id"] for m in new_mats}
    cat = json.loads(CATALOG_JSON.read_text())
    existing = [m for m in cat["materials"] if m["id"] not in updated_ids]
    for m in new_mats:
        existing.append(catalog_entry_from_mat(m))
    existing.sort(key=lambda x: x["index"])
    cat["materials"] = existing
    CATALOG_JSON.write_text(json.dumps(cat, indent=2) + "\n")
    print(f"Updated {CATALOG_JSON.relative_to(ROOT)} -> {len(existing)} catalog materials total!")

    # Preserve existing mappings for families not re-built in this --only run
    map_p = ASSETS / "projection_mapping.json"
    if only and map_p.exists():
        prev_areas = json.loads(map_p.read_text()).get("areas", {})
        for k, v in prev_areas.items():
            if k not in all_mappings:
                all_mappings[k] = v

    # Write machine-readable mapping for the model build!
    mapping_doc = {
        "about": "Camera-projected PBR catalog mapping for the model build (WP-24 / WP-24b). Assign extras.library = {material, variant} WITHOUT uv_scale_m, and write the procedural UVMap_Footage chart into TEXCOORD_0 so app/src/render/library.ts renders the filmed faces & seamlessly blended backs directly.",
        "contract_notes": [
            "Omit uv_scale_m on projected materials: TEXCOORD_0 carries a 0..1 non-overlapping UV chart, so app/src/render/uv-density.ts checks non-degeneracy only (0% degenerate).",
            "PRIORITY 1 (2036-f57 north runners with the red diagonal marks): On part:runner-n-1 slot `grey-runner-n-face` -> extras.library = {material: 'runner-projected', variant: 'runner-n-1'} (no uv_scale_m), and on part:runner-n-2 slot `grey-runner-n-face-a` -> extras.library = {material: 'runner-projected', variant: 'runner-n-2'} (no uv_scale_m). Write TEXCOORD_0 on those flat-face slots directly from local vertex coordinates matching blender/projection/runner_uv.py: `u = 0.5 + 0.475 * local.y / runner_r`, `v = 0.5 + 0.475 * local.x / runner_r` where `runner_r = dims['runners.n']['diameter'] / 2` (0.90 m). Keep slot 0 (`grey-runner-n-rim`) on runner-granite-red/rim and slot 2 (`grey-iron`) on wrought-iron!",
            "For drive-projected & kapperij-projected: call `from blender.projection.wp24b_uv import assign; assign(obj, part_short_name)` which generates 0%-degenerate 0..1 UVs for 100% of faces (copy `UVMap_Footage` onto `TEXCOORD_0` for projected stone/wood/floor slots; keep iron band/hoop/cog slots on iron/wood as needed).",
            "Use the procedural UV chart generators (not vertex-indexed *-uv.npz) so UVs stay valid across any mesh subdivision/bevel updates.",
        ],
        "runner_face_uv_formula": {
            "applies_to": [
                {"part": "part:runner-n-1", "slot": "grey-runner-n-face", "extras_library": {"material": "runner-projected", "variant": "runner-n-1"}},
                {"part": "part:runner-n-2", "slot": "grey-runner-n-face-a", "extras_library": {"material": "runner-projected", "variant": "runner-n-2"}},
            ],
            "runner_r_source": "blender/dimensions.json -> dims['runners.n']['diameter'] / 2 (0.90 m)",
            "blender_uv_formula": "u = 0.5 + 0.475 * local.y / runner_r; v = 0.5 + 0.475 * local.x / runner_r",
            "omit_uv_scale_m": True,
        },
        "areas": all_mappings,
    }
    map_p = ASSETS / "projection_mapping.json"
    map_p.write_text(json.dumps(mapping_doc, indent=2) + "\n")
    print(f"Wrote {map_p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
