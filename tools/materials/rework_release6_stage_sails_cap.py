#!/usr/bin/env python3
"""Release 6 Areas (2), (3) & Stage Detail Partners:
  - Stage close-up (IMG_2042/2051): calibrate exterior-projected stage-skirt, thatch-body & stage-deck close-range
    levels + declare tileable detail partners (ext-mill-paint/skirt-green, ext-reed-thatch/netted @ strength 2,
    hardstone-bluestone/default @ strength 0.65 isotropic wet-wood speckle) for the app's detail blend.
  - Area (2) Sails up close (IMG_2042/2051): woven heavy canvas warp/weft + seam stains on ext-sailcloth-brown
    (preserving calibrated #383433 median!), dark bark-brown timber grain on sail-lattice-wood, subtle wet brush
    sheen on ext-mill-paint/{zaans-green,rail-white,skirt-green}.
  - Area (3) Cap interior & upper floors (2011 Commons photos — explicitly marked `estimated`): burnished glossy
    cap-brake-wheel/rim-polished, rich wallower-oak, charred-elm brake blocks, waxy tallow-greased curb-greased,
    dusty upper-floor-pine, crisp golden cap-interior-thatch, and oiled sand-cast cap-windshaft-iron.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
KTX2 = ROOT / "app/public/textures"
PHONE = ROOT / "app/public/textures-phone"
PREVIEW = ROOT / "app/public/textures-preview"

sys.path.insert(0, str(ROOT / "tools/materials"))
import register_exterior_projected as reg_ext
from rework_release6_drive_gears import lin_to_srgb, recolor_wood, srgb_to_lin, tileable_fbm, to_hex


def height_to_normal(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    gx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.clip(np.stack([nx / ln * 0.5 + 0.5, ny / ln * 0.5 + 0.5, nz / ln * 0.5 + 0.5], axis=-1), 0.0, 1.0).astype(np.float32)


def blend_normals(n1: np.ndarray, n2: np.ndarray, w2: float = 0.45) -> np.ndarray:
    v1 = n1 * 2.0 - 1.0
    v2 = n2 * 2.0 - 1.0
    v = np.stack([v1[..., 0] + w2 * v2[..., 0], v1[..., 1] + w2 * v2[..., 1], v1[..., 2]], axis=-1)
    v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    return np.clip(v * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)


def load_var(mid: str, vid: str, multi: bool):
    d = ASSETS / mid
    p = f"{vid}_" if multi else ""
    bc = np.asarray(Image.open(d / f"{p}basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    nm = np.asarray(Image.open(d / f"{p}normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    rg = np.asarray(Image.open(d / f"{p}roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    ao = np.asarray(Image.open(d / f"{p}ao_1k.png").convert("L"), dtype=np.float32) / 255.0
    mp = d / f"{p}metallic_1k.png"
    mt = (np.asarray(Image.open(mp).convert("L"), dtype=np.float32) / 255.0) if mp.exists() else None
    return bc, nm, rg, ao, mt


def save_var(
    mid: str,
    vid: str,
    multi: bool,
    bc: np.ndarray,
    nm: np.ndarray,
    rg: np.ndarray,
    ao: np.ndarray,
    mt: np.ndarray | None = None,
    ph_c: int = 512,
    ph_n: int = 512,
    bc_orm_only: bool = False,
    detail: dict | None = None,
    estimated_commons_note: str | None = None,
):
    mat_dir = ASSETS / mid
    desk_dir = KTX2 / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid
    prefix = f"{vid}_" if multi else ""
    met = np.zeros_like(rg) if mt is None else mt
    orm = np.stack([ao, rg, met], axis=-1)

    channels = [("basecolor", bc, "RGB"), ("roughness", rg, "L"), ("ao", ao, "L"), ("orm", orm, "RGB")]
    if not bc_orm_only:
        channels.append(("normal", nm, "RGB"))
    if mt is not None:
        channels.append(("metallic", met, "L"))

    for ch, arr, mode in channels:
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        reg_ext.save_png(arr, p1, mode)
        Image.open(p1).resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        km = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        reg_ext.encode_ktx2(p1, desk_dir / f"{prefix}{ch}_1k.ktx2", km)
        reg_ext.encode_ktx2(p2, desk_dir / f"{prefix}{ch}_2k.ktx2", km)

    tmp = ph_dir / f"_tmp_r6_{vid}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        ph_bc = bc if ph_c == 1024 else reg_ext.box_downscale_srgb(bc, ph_c)
        ph_orm = reg_ext.box_downscale_linear(orm, 512)
        pv_bc = reg_ext.box_downscale_srgb(bc, 128)
        pv_orm = reg_ext.box_downscale_linear(orm, 128)
        items = [
            ("bc.png", ph_bc, ph_dir / f"{prefix}basecolor.ktx2", "phone_color"),
            ("orm.png", ph_orm, ph_dir / f"{prefix}orm.ktx2", "phone_orm"),
            ("pv_bc.png", pv_bc, pv_dir / f"{prefix}basecolor.ktx2", "preview_color"),
            ("pv_orm.png", pv_orm, pv_dir / f"{prefix}orm.ktx2", "preview_orm"),
        ]
        if not bc_orm_only:
            ph_nm = nm if ph_n == 1024 else reg_ext.box_downscale_linear(nm, ph_n)
            if ph_n != 1024:
                vn = ph_nm * 2.0 - 1.0
                vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
                ph_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
            items.append(("nm.png", ph_nm, ph_dir / f"{prefix}normal.ktx2", "phone_normal"))
        for fname, arr, dst, km in items:
            tp = tmp / fname
            reg_ext.save_png(arr, tp, "RGB")
            reg_ext.encode_ktx2(tp, dst, km)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    med_hex = to_hex(np.median(bc.reshape(-1, 3), axis=0))
    m_path = mat_dir / "material.json"
    mj = json.loads(m_path.read_text())
    if estimated_commons_note:
        mj["confidence"] = "estimated"
        mj.setdefault("footage_provenance", {})["release6_commons_2011"] = {
            "confidence": "estimated",
            "note": estimated_commons_note,
        }
    for v in mj.get("variants", []):
        if v["id"] == vid:
            if "achieved_median_srgb_hex" in v:
                v["achieved_median_srgb_hex"] = med_hex
            if "median_hex" in v:
                v["median_hex"] = med_hex
            if detail is not None:
                v["detail"] = detail
            if estimated_commons_note:
                v["confidence"] = "estimated"
    m_path.write_text(json.dumps(mj, indent=2) + "\n")

    cat_path = ASSETS / "catalog.json"
    cj = json.loads(cat_path.read_text())
    for i, m in enumerate(cj["materials"]):
        if m["id"] == mid:
            cj["materials"][i] = mj
            break
    cat_path.write_text(json.dumps(cj, indent=2) + "\n")
    print(f"  saved {mid}/{vid:18s} med={med_hex} rg={float(np.median(rg)):.2f} detail={detail}")


def main() -> None:
    print("=== [Release 6] Stage Close-Up & Detail Partners + Area (2) Sails + Area (3) Cap (estimated) ===")

    # -------------------------------------------------------------------------
    # 1. Stage close-up de-lit levels + Detail Partners on exterior-projected
    #    (Leaves shed-walls, shed-roof, drying-shed untouched so 2058/2065 match stays rock-solid!)
    # -------------------------------------------------------------------------
    print("\n--- 1. exterior-projected stage close-up levels & detail partners ---")
    for vid, gain_lin, detail in (
        ("stage-skirt", 1.55, {"material": "ext-mill-paint", "variant": "skirt-green", "strength": 1.0}),
        ("thatch-body", 1.85, {"material": "ext-reed-thatch", "variant": "netted", "strength": 2.0}),
        ("stage-deck",  1.65, {"material": "hardstone-bluestone", "variant": "default", "strength": 0.65}),
    ):
        bc, nm, rg, ao, mt = load_var("exterior-projected", vid, True)
        bc_new = lin_to_srgb(np.clip(srgb_to_lin(bc) * gain_lin, 0.004, 0.88)).astype(np.float32)
        ph_c = 1024 if vid in ("thatch-body", "stage-deck") else 512
        save_var("exterior-projected", vid, True, bc_new, nm, rg, ao, mt, ph_c=ph_c, ph_n=512, bc_orm_only=True, detail=detail)

    # -------------------------------------------------------------------------
    # 2. Area (2) — Sails up close (IMG_2042 / IMG_2051): canvas weave & stains, lattice wood, stock paint
    # -------------------------------------------------------------------------
    print("\n--- 2. Area (2) Sails up close (IMG_2042 / IMG_2051) ---")
    # 2a. ext-sailcloth-brown: preserve exact calibrated #383433 median (2065/2058 match!) while adding
    #     crisp heavy cotton canvas warp/weft weave, subtle stitched panel seams, and rain/batten weathering!
    S = 1024
    y, x = np.mgrid[0:S, 0:S].astype(np.float32)
    # 0.8 m tile -> 128 threads/tile (~6 mm coarse twill/basket weave visible up close in 2051/2042!)
    warp = np.sin(2.0 * np.pi * x * 160.0 / S)
    weft = np.sin(2.0 * np.pi * y * 160.0 / S)
    weave = 0.55 * warp + 0.45 * weft + 0.25 * warp * weft
    # Subtle stitched cloth panel seam lines (every 0.4 m = 512 px) + faint batten rub marks
    seam_d = np.minimum(np.abs((y % 512.0) - 256.0), 256.0)
    seam = np.exp(-((seam_d) / 3.5) ** 2)
    stain = tileable_fbm(S, 20511, [(2.0, 3.0, 0.55), (6.0, 8.0, 0.30), (18.0, 18.0, 0.15)])
    # Keep exact #383433 median reflectance!
    base_sail = np.array([0x38 / 255.0, 0x34 / 255.0, 0x33 / 255.0], dtype=np.float32)[None, None, :]
    sail_mod = 1.0 + 0.095 * weave + 0.13 * stain - 0.16 * seam
    sail_bc = np.clip(base_sail * sail_mod[..., None], 0.06, 0.42).astype(np.float32)
    # Re-center median to exact #383433 so 2058/2065 sail/sky stays identical!
    sail_bc = recolor_wood(sail_bc, "#383433", contrast=1.0)
    sail_h = 0.5 + 0.30 * weave - 0.25 * seam + 0.12 * stain
    sail_nm = height_to_normal(sail_h, strength=1.8)
    sail_rg = np.clip(0.88 - 0.05 * stain + 0.04 * seam, 0.80, 0.96).astype(np.float32)
    sail_ao = np.clip(0.92 + 0.05 * weave - 0.12 * seam, 0.72, 1.0).astype(np.float32)
    save_var("ext-sailcloth-brown", "default", False, sail_bc, sail_nm, sail_rg, sail_ao, ph_c=512, ph_n=512)

    # 2b. sail-lattice-wood: dark bark-brown weathered timber (#2c241f, fixing flat greenish #212624!) with crisp grain
    _, _, _, _, _ = load_var("sail-lattice-wood", "default", False)
    oak_bc = np.asarray(Image.open(ASSETS / "drive-upright-shaft/basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    oak_nm = np.asarray(Image.open(ASSETS / "drive-upright-shaft/normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    oak_rg = np.asarray(Image.open(ASSETS / "drive-upright-shaft/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    oak_ao = np.asarray(Image.open(ASSETS / "drive-upright-shaft/ao_1k.png").convert("L"), dtype=np.float32) / 255.0
    lat_bc = recolor_wood(oak_bc, "#2d2520", contrast=1.12)
    lat_rg = np.clip(0.64 + 0.16 * oak_rg, 0.58, 0.84).astype(np.float32)
    lat_ao = np.clip(0.84 + 0.16 * oak_ao, 0.72, 1.0).astype(np.float32)
    save_var("sail-lattice-wood", "default", False, lat_bc, oak_nm, lat_rg, lat_ao, ph_c=512, ph_n=512)

    # 2c. ext-mill-paint/{zaans-green, rail-white, skirt-green}: subtle weathered hand-brushed paint & wet rain sheen
    brush = tileable_fbm(S, 20512, [(1.0, 14.0, 0.55), (3.0, 38.0, 0.45)])
    weather = tileable_fbm(S, 20513, [(3.0, 3.0, 0.60), (9.0, 9.0, 0.40)])
    for vid, target_hx, rg_lo, rg_hi in (
        ("zaans-green", "#126a58", 0.36, 0.54),
        ("rail-white",  "#dce3e7", 0.38, 0.56),
        ("skirt-green", "#a2d49b", 0.52, 0.72),
    ):
        bc, nm, rg, ao, mt = load_var("ext-mill-paint", vid, True)
        bc_n = recolor_wood(np.clip(bc * (1.0 + 0.045 * brush[..., None] + 0.04 * weather[..., None]), 0.02, 0.96), target_hx, contrast=1.0)
        nm_n = blend_normals(nm, height_to_normal(brush * 0.5 + 0.5, strength=0.65), w2=0.35)
        rg_n = np.clip(0.5 * (rg_lo + rg_hi) + 0.5 * (rg_hi - rg_lo) * weather, rg_lo, rg_hi).astype(np.float32)
        save_var("ext-mill-paint", vid, True, bc_n, nm_n, rg_n, ao, mt, ph_c=512, ph_n=512)

    # -------------------------------------------------------------------------
    # 3. Area (3) — Cap interior & upper floors vs 2011 Commons photos (explicitly marked `estimated`!)
    # -------------------------------------------------------------------------
    print("\n--- 3. Area (3) Cap interior & upper floors (2011 Commons — marked estimated) ---")
    commons_note = "Calibrated from 2011 Wikimedia Commons RCE interior photos of Molen De Kat (bovenwiel, bovenbonkelaar, vangbalk, boventafelement, pentegel bovenas); the 30 Nov 2026 capture did not ascend above the stage."

    # 3a. cap-brake-wheel/rim-polished: dark friction-charred burnished glossy brake rim (rg ~ 0.34!)
    bc, nm, rg, ao, mt = load_var("cap-brake-wheel", "rim-polished", True)
    cb_w = tileable_fbm(S, 20111, [(2.0, 8.0, 0.6), (6.0, 22.0, 0.4)])
    rim_bc = recolor_wood(bc, "#3e2d20", contrast=1.08)
    rim_rg = np.clip(0.32 + 0.14 * rg + 0.08 * cb_w, 0.24, 0.48).astype(np.float32)
    save_var("cap-brake-wheel", "rim-polished", True, rim_bc, nm, rim_rg, ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    # 3b. cap-brake-wheel/wallower-oak: rich warm oiled golden-chestnut oak (rg ~ 0.62!)
    bc, nm, rg, ao, mt = load_var("cap-brake-wheel", "wallower-oak", True)
    wal_bc = recolor_wood(bc, "#8f6944", contrast=1.06)
    wal_rg = np.clip(0.56 + 0.16 * rg, 0.50, 0.74).astype(np.float32)
    save_var("cap-brake-wheel", "wallower-oak", True, wal_bc, nm, wal_rg, ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    # 3c. cap-brake-blocks/charred-elm: friction-charred dark umber brake shoe elm (rg ~ 0.52!)
    bc, nm, rg, ao, mt = load_var("cap-brake-blocks", "charred-elm", True)
    elm_bc = recolor_wood(bc, "#4e3b2e", contrast=0.92)
    elm_rg = np.clip(0.46 + 0.18 * rg, 0.40, 0.68).astype(np.float32)
    save_var("cap-brake-blocks", "charred-elm", True, elm_bc, nm, elm_rg, ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    # 3d. cap-structural-timber/curb-greased: waxy tallow-greased sliding curb (rg ~ 0.34!)
    bc, nm, rg, ao, mt = load_var("cap-structural-timber", "curb-greased", True)
    curb_bc = recolor_wood(bc, "#392e26", contrast=1.02)
    curb_rg = np.clip(0.30 + 0.14 * rg + 0.07 * cb_w, 0.24, 0.46).astype(np.float32)
    save_var("cap-structural-timber", "curb-greased", True, curb_bc, nm, curb_rg, ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    # 3e. cap-structural-timber/upper-floor-pine: warm dusty pale grey-taupe upper-floor pine planks
    bc, nm, rg, ao, mt = load_var("cap-structural-timber", "upper-floor-pine", True)
    up_bc = recolor_wood(bc, "#8c8274", contrast=0.96)
    up_rg = np.clip(0.80 + 0.10 * rg, 0.78, 0.94).astype(np.float32)
    save_var("cap-structural-timber", "upper-floor-pine", True, up_bc, nm, up_rg, ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    # 3f. cap-interior-thatch/default: crisp warm golden interior straw bundles & laths
    bc, nm, rg, ao, mt = load_var("cap-interior-thatch", "default", False)
    th_bc = recolor_wood(bc, "#967d54", contrast=1.05)
    save_var("cap-interior-thatch", "default", False, th_bc, nm, np.clip(rg, 0.84, 0.96).astype(np.float32), ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    # 3g. cap-windshaft-iron/default: sand-cast dark oiled cast iron with subtle grease sheen variation
    bc, nm, rg, ao, mt = load_var("cap-windshaft-iron", "default", False)
    cast_n = tileable_fbm(S, 20112, [(6.0, 6.0, 0.55), (24.0, 24.0, 0.45)])
    wi_bc = recolor_wood(np.clip(bc * (1.0 + 0.07 * cast_n[..., None]), 0.04, 0.55), "#3b3533", contrast=1.0)
    wi_rg = np.clip(0.42 + 0.12 * cast_n, 0.32, 0.56).astype(np.float32)
    save_var("cap-windshaft-iron", "default", False, wi_bc, nm, wi_rg, ao, mt, ph_c=512, ph_n=512, bc_orm_only=True, estimated_commons_note=commons_note)

    print("\nDone! Run verify_library.py + cd app && npm run assets + proof.mjs on 2042-f93,2051-f195,2058,2065.")


if __name__ == "__main__":
    main()
