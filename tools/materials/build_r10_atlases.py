#!/usr/bin/env python3
"""Release 10 Draw-Call Step 2 — Build zero-bleed 2K signage & GF partition atlases:

  1. mill-signage/signs-atlas (`mat_sign_r10_atlas`, 2K desktop / 1K phone):
     Packs all 8 opaque interior signs into a 3x3 layout (with 8 px edge-extruded gutters for zero mip bleed):
       - Row 0 (top,    v=0.667..1.000): ground-verfwaren-board (cols 0..2 double-wide!), drive-exit-board (col 2)
       - Row 1 (mid,    v=0.333..0.667): drive-krommenie-board (col 0), drive-wall-panorama (col 1), runner-info-plaque (col 2)
       - Row 2 (bottom, v=0.000..0.333): drive-wall-notice (col 0), drive-exit-light (col 1), danger-sign (col 2)
     Replaces 8 separate single-quad materials with 1 shared material (-7 to -8 draw calls, ~2.5 MB VRAM saved!).

  2. mill-signage/gf-displays-atlas (`mat_sign_gf_displays_atlas`, 2K desktop / 1K phone):
     Packs gf-south-cabinets (top half, v=0.504..0.996) + gf-east-ne-boards (bottom half, v=0.004..0.496) -> -1 draw call!

  3. ground-projected/gf-partitions (`mat_proj_gf_partitions`, 2K desktop / 1K phone):
     Packs gf-east-partition (top half, v=0.504..0.996) + gf-south-partition (bottom half, v=0.004..0.496) -> -1 draw call!

Always runs `node app/tools/public-guard.ts --materials --root <checkout>` BEFORE writing any file!
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
KTX2 = ROOT / "app/public/textures"
PHONE = ROOT / "app/public/textures-phone"
PREVIEW = ROOT / "app/public/textures-preview"

sys.path.insert(0, str(ROOT / "tools/materials"))
import register_exterior_projected as reg_ext  # noqa: E402
from rework_release6_drive_gears import to_hex  # noqa: E402


def guard_checkout() -> None:
    guard = ROOT / "app/tools/public-guard.ts"
    if not guard.exists():
        sys.exit(f"Missing public-guard.ts at {guard}")
    r = subprocess.run(["node", str(guard), "--materials", "--root", str(ROOT)], cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit("refusing to write: this checkout's material folders aren't its own")


def load_channel(mat_id: str, prefix: str, ch: str, mode: str, fallback_val: tuple[float, ...], prefer_2k: bool = True) -> Image.Image:
    base = ASSETS / mat_id
    for res in (("2k", "1k") if prefer_2k else ("1k", "2k")):
        p = base / f"{prefix}{ch}_{res}.png"
        if p.exists():
            return Image.open(p).convert(mode)
    # Fallback solid image
    col = tuple(int(round(v * 255)) for v in fallback_val)
    return Image.new(mode, (512, 512), col[0] if mode == "L" else col)


def paste_with_gutter(canvas: np.ndarray, tile_img: Image.Image, x0: int, y0: int, x1: int, y1: int, pad: int = 8) -> tuple[float, float, float, float]:
    """Paste tile into inner [x0+pad..x1-pad, y0+pad..y1-pad] and edge-replicate into the gutter.
    Returns exact glTF UV rect (u0, v0, u1, v1) with v=0 at bottom and v=1 at top!
    """
    H, W = canvas.shape[:2]
    iw, ih = (x1 - x0) - 2 * pad, (y1 - y0) - 2 * pad
    resized = np.asarray(tile_img.resize((iw, ih), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    if canvas.ndim == 2 and resized.ndim == 3:
        resized = resized[..., 0]
    ix0, iy0, ix1, iy1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    canvas[iy0:iy1, ix0:ix1] = resized
    # Edge-replicate left/right then top/bottom into gutter for zero mipmap bleed!
    for p in range(1, pad + 1):
        canvas[iy0:iy1, ix0 - p] = canvas[iy0:iy1, ix0]
        canvas[iy0:iy1, ix1 - 1 + p] = canvas[iy0:iy1, ix1 - 1]
    for p in range(1, pad + 1):
        canvas[iy0 - p, x0:x1] = canvas[iy0, x0:x1]
        canvas[iy1 - 1 + p, x0:x1] = canvas[iy1 - 1, x0:x1]
    # Exact glTF UV bounds (inset by 0.5 texel so bilinear never touches outer edge)
    u0 = (ix0 + 0.5) / float(W)
    u1 = (ix1 - 0.5) / float(W)
    v1 = 1.0 - (iy0 + 0.5) / float(H)
    v0 = 1.0 - (iy1 - 0.5) / float(H)
    return (round(u0, 6), round(v0, 6), round(u1, 6), round(v1, 6))


def save_atlas_variant(
    mid: str,
    vid: str,
    label: str,
    blender_name: str,
    bc2k: np.ndarray,
    nm2k: np.ndarray,
    rg2k: np.ndarray,
    ao2k: np.ndarray,
    ph_c: int = 1024,
    ph_n: int = 512,
    ph_orm_s: int = 512,
) -> None:
    mat_dir = ASSETS / mid
    desk_dir = KTX2 / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid
    for d in (mat_dir, desk_dir, ph_dir, pv_dir):
        d.mkdir(parents=True, exist_ok=True)
    prefix = f"{vid}_"
    met2k = np.zeros_like(rg2k)
    orm2k = np.stack([ao2k, rg2k, met2k], axis=-1)

    for ch, arr2k, mode in (
        ("basecolor", bc2k, "RGB"),
        ("normal", nm2k, "RGB"),
        ("roughness", rg2k, "L"),
        ("ao", ao2k, "L"),
        ("orm", orm2k, "RGB"),
    ):
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        reg_ext.save_png(arr2k, p2, mode)
        Image.open(p2).resize((1024, 1024), Image.Resampling.LANCZOS).save(p1, optimize=True)
        km = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        reg_ext.encode_ktx2(p2, desk_dir / f"{prefix}{ch}_2k.ktx2", km)
        reg_ext.encode_ktx2(p1, desk_dir / f"{prefix}{ch}_1k.ktx2", km)

    tmp = ph_dir / f"_tmp_atlas_{vid}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        ph_bc = reg_ext.box_downscale_srgb(bc2k, ph_c)
        ph_nm = reg_ext.box_downscale_linear(nm2k, ph_n)
        vn = ph_nm * 2.0 - 1.0
        vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
        ph_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        ph_orm = reg_ext.box_downscale_linear(orm2k, ph_orm_s)
        pv_bc = reg_ext.box_downscale_srgb(bc2k, 128)
        pv_orm = reg_ext.box_downscale_linear(orm2k, 128)
        for fname, arr, dst, km in (
            ("bc.png", ph_bc, ph_dir / f"{prefix}basecolor.ktx2", "phone_color"),
            ("nm.png", ph_nm, ph_dir / f"{prefix}normal.ktx2", "phone_normal"),
            ("orm.png", ph_orm, ph_dir / f"{prefix}orm.ktx2", "phone_orm"),
            ("pv_bc.png", pv_bc, pv_dir / f"{prefix}basecolor.ktx2", "preview_color"),
            ("pv_orm.png", pv_orm, pv_dir / f"{prefix}orm.ktx2", "preview_orm"),
        ):
            tp = tmp / fname
            reg_ext.save_png(arr, tp, "RGB")
            reg_ext.encode_ktx2(tp, dst, km)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    med_hex = to_hex(np.median(bc2k.reshape(-1, 3), axis=0))
    var_entry = {
        "id": vid,
        "label": label,
        "blender_name": blender_name,
        "alpha_mode": "OPAQUE",
        "achieved_median_srgb_hex": med_hex,
        "median_hex": med_hex,
        "files": {
            "png_2k": {ch: f"assets/materials/{mid}/{prefix}{ch}_2k.png" for ch in ("basecolor", "normal", "roughness", "ao", "orm")},
            "png_1k": {ch: f"assets/materials/{mid}/{prefix}{ch}_1k.png" for ch in ("basecolor", "normal", "roughness", "ao", "orm")},
            "ktx2_2k": {ch: f"app/public/textures/{mid}/{prefix}{ch}_2k.ktx2" for ch in ("basecolor", "normal", "roughness", "ao", "orm")},
            "ktx2_1k": {ch: f"app/public/textures/{mid}/{prefix}{ch}_1k.ktx2" for ch in ("basecolor", "normal", "roughness", "ao", "orm")},
            "ktx2_phone": {
                "resolution": ph_c,
                "normal_resolution": ph_n,
                "orm_resolution": ph_orm_s,
                "basecolor": f"app/public/textures-phone/{mid}/{prefix}basecolor.ktx2",
                "normal": f"app/public/textures-phone/{mid}/{prefix}normal.ktx2",
                "orm": f"app/public/textures-phone/{mid}/{prefix}orm.ktx2",
            },
            "ktx2_preview": {
                "resolution": 128,
                "basecolor": f"app/public/textures-preview/{mid}/{prefix}basecolor.ktx2",
                "orm": f"app/public/textures-preview/{mid}/{prefix}orm.ktx2",
            },
        },
    }

    m_path = mat_dir / "material.json"
    mj = json.loads(m_path.read_text())
    existing = [i for i, v in enumerate(mj.get("variants", [])) if v["id"] == vid]
    if existing:
        mj["variants"][existing[0]] = var_entry
    else:
        mj.setdefault("variants", []).append(var_entry)
    m_path.write_text(json.dumps(mj, indent=2) + "\n")

    cat_path = ASSETS / "catalog.json"
    cj = json.loads(cat_path.read_text())
    for idx_m, m in enumerate(cj["materials"]):
        if m["id"] == mid:
            cj["materials"][idx_m] = mj
            break
    cat_path.write_text(json.dumps(cj, indent=2) + "\n")
    print(f"  saved {mid}/{vid:22s} med={med_hex} phone={ph_c}/{ph_n}")


def build_signs_atlas() -> dict[str, tuple[float, float, float, float]]:
    print("\n--- 1. mill-signage/signs-atlas (8 opaque interior signs -> 1 2K atlas) ---")
    S = 2048
    bc = np.zeros((S, S, 3), dtype=np.float32)
    nm = np.zeros((S, S, 3), dtype=np.float32); nm[..., 0] = 0.5; nm[..., 1] = 0.5; nm[..., 2] = 1.0
    rg = np.full((S, S), 0.72, dtype=np.float32)
    ao = np.ones((S, S), dtype=np.float32)

    # 3x3 layout: x cuts [0, 682, 1365, 2048], y cuts [0, 682, 1365, 2048]
    xs = [0, 682, 1365, 2048]
    ys = [0, 682, 1365, 2048]
    specs = [
        ("ground-verfwaren-board", "mill-signage", "ground-verfwaren-board_", xs[0], ys[0], xs[2], ys[1]),
        ("drive-exit-board",       "mill-signage", "drive-exit-board_",       xs[2], ys[0], xs[3], ys[1]),
        ("drive-krommenie-board",  "mill-signage", "drive-krommenie-board_",  xs[0], ys[1], xs[1], ys[2]),
        ("drive-wall-panorama",    "mill-signage", "drive-wall-panorama_",    xs[1], ys[1], xs[2], ys[2]),
        ("runner-info-plaque",     "runner-info-plaque", "",                  xs[2], ys[1], xs[3], ys[2]),
        ("drive-wall-notice",      "mill-signage", "drive-wall-notice_",      xs[0], ys[2], xs[1], ys[3]),
        ("drive-exit-light",       "mill-signage", "drive-exit-light_",       xs[1], ys[2], xs[2], ys[3]),
        ("danger-sign",            "runner-barrier-rope", "danger-sign_",     xs[2], ys[2], xs[3], ys[3]),
    ]
    uvs = {}
    for key, src_mat, src_pre, x0, y0, x1, y1 in specs:
        uvs[key] = paste_with_gutter(bc, load_channel(src_mat, src_pre, "basecolor", "RGB", (0.5, 0.5, 0.5)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(nm, load_channel(src_mat, src_pre, "normal", "RGB", (0.5, 0.5, 1.0)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(rg, load_channel(src_mat, src_pre, "roughness", "L", (0.72,)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(ao, load_channel(src_mat, src_pre, "ao", "L", (1.0,)), x0, y0, x1, y1, pad=8)
    save_atlas_variant("mill-signage", "signs-atlas", "Unified opaque mill signage atlas (8 signs)", "mat_sign_r10_atlas", bc, nm, rg, ao, ph_c=1024, ph_n=512, ph_orm_s=512)
    return uvs


def build_gf_displays_atlas() -> dict[str, tuple[float, float, float, float]]:
    print("\n--- 2. mill-signage/gf-displays-atlas (gf-south-cabinets + gf-east-ne-boards -> 1 2K atlas) ---")
    S = 2048
    bc = np.zeros((S, S, 3), dtype=np.float32)
    nm = np.zeros((S, S, 3), dtype=np.float32); nm[..., 0] = 0.5; nm[..., 1] = 0.5; nm[..., 2] = 1.0
    rg = np.full((S, S), 0.72, dtype=np.float32)
    ao = np.ones((S, S), dtype=np.float32)
    specs = [
        ("gf-south-cabinets", "mill-signage", "gf-south-cabinets_", 0, 0, S, S // 2),
        ("gf-east-ne-boards", "mill-signage", "gf-east-ne-boards_", 0, S // 2, S, S),
    ]
    uvs = {}
    for key, src_mat, src_pre, x0, y0, x1, y1 in specs:
        uvs[key] = paste_with_gutter(bc, load_channel(src_mat, src_pre, "basecolor", "RGB", (0.5, 0.5, 0.5)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(nm, load_channel(src_mat, src_pre, "normal", "RGB", (0.5, 0.5, 1.0)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(rg, load_channel(src_mat, src_pre, "roughness", "L", (0.72,)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(ao, load_channel(src_mat, src_pre, "ao", "L", (1.0,)), x0, y0, x1, y1, pad=8)
    save_atlas_variant("mill-signage", "gf-displays-atlas", "Ground-floor south cabinets + NE boards combined atlas", "mat_sign_gf_displays_atlas", bc, nm, rg, ao, ph_c=1024, ph_n=512, ph_orm_s=512)
    return uvs


def build_gf_partitions_atlas() -> dict[str, tuple[float, float, float, float]]:
    print("\n--- 3. ground-projected/gf-partitions (gf-east-partition + gf-south-partition -> 1 2K atlas) ---")
    S = 2048
    bc = np.zeros((S, S, 3), dtype=np.float32)
    nm = np.zeros((S, S, 3), dtype=np.float32); nm[..., 0] = 0.5; nm[..., 1] = 0.5; nm[..., 2] = 1.0
    rg = np.full((S, S), 0.85, dtype=np.float32)
    ao = np.ones((S, S), dtype=np.float32)
    specs = [
        ("gf-east-partition",  "ground-projected", "gf-east-partition_",  0, 0, S, S // 2),
        ("gf-south-partition", "ground-projected", "gf-south-partition_", 0, S // 2, S, S),
    ]
    uvs = {}
    for key, src_mat, src_pre, x0, y0, x1, y1 in specs:
        uvs[key] = paste_with_gutter(bc, load_channel(src_mat, src_pre, "basecolor", "RGB", (0.5, 0.5, 0.5)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(nm, load_channel(src_mat, src_pre, "normal", "RGB", (0.5, 0.5, 1.0)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(rg, load_channel(src_mat, src_pre, "roughness", "L", (0.85,)), x0, y0, x1, y1, pad=8)
        paste_with_gutter(ao, load_channel(src_mat, src_pre, "ao", "L", (1.0,)), x0, y0, x1, y1, pad=8)
    save_atlas_variant("ground-projected", "gf-partitions", "Ground-floor projected East + South partition walls atlas", "mat_proj_gf_partitions", bc, nm, rg, ao, ph_c=1024, ph_n=512, ph_orm_s=512)
    return uvs


def main() -> None:
    guard_checkout()
    uv_signs = build_signs_atlas()
    uv_disp = build_gf_displays_atlas()
    uv_part = build_gf_partitions_atlas()
    print("\n=== EXACT ATLAS UV RECTS (u0, v0, u1, v1) ===")
    print("SIGNS_ATLAS_UVS =", json.dumps(uv_signs, indent=2))
    print("GF_DISPLAYS_UVS =", json.dumps(uv_disp, indent=2))
    print("GF_PARTITIONS_UVS =", json.dumps(uv_part, indent=2))


if __name__ == "__main__":
    main()
