#!/usr/bin/env python3
"""Release 7 Drop 2 (52b57af) — Re-project kapperij-projected/{tub, kapperij-frame, stamperpotten}
onto Drop 2's resized tapered chopping tub (0.98/0.90 m, 1.03 m ratchet, 1.52 m front guide breast,
0.22 m chisel pitch) from the bake's Step-0 IMG_2053 solve (`cameras_2053_director.json`,
f=15.656 mm, tub_rim=34.8 px) and freshly tracked IMG_2053 kapperij frames (`local/projection/r7_kapperij/`).

Strictly updates ONLY `tub`, `kapperij-frame`, and `stamperpotten` inside `kapperij-projected`,
leaving the Red Room runner/bed variants (`runner-s-1`, `runner-s-2`, `bed-s`) untouched until
Step 1's ground-floor N/S swap lands.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
PROJ_DIR = ROOT / "local" / "projection" / "r7_kapperij"
WEAR_DIR = PROJ_DIR / "wear_masks"
GLB_PATH = ROOT / "blender" / "out" / "mill-grey.glb"

sys.path.insert(0, str(ROOT / "tools" / "materials"))
sys.path.insert(0, str(ROOT / "tools" / "projection"))

import build_wp24b_projection_blends as bld  # noqa: E402
import fuse_area as fa  # noqa: E402
import register_projected_catalog as reg  # noqa: E402
import stage_release2_runners_pbr as runners_pbr  # noqa: E402
from rework_release6_redroom import save_variant  # noqa: E402


def load_wear_masks(obj_name: str, size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (ao_3d, up_dust, edge_wear, height_norm) all float32 [0..1] from Drop-2 Cycles bakes."""
    wp = WEAR_DIR / f"{obj_name}_wear.png"
    hp = WEAR_DIR / f"{obj_name}_height.png"
    if not wp.exists():
        raise FileNotFoundError(f"Missing Drop-2 wear mask: {wp}")
    w_rgb = np.asarray(Image.open(wp).convert("RGB").resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
    ao_3d = w_rgb[..., 0]
    up_dust = w_rgb[..., 1]
    ao_blur = cv2.GaussianBlur(ao_3d, (0, 0), 7.0)
    edge_wear = np.clip((ao_3d - ao_blur) * 4.8, 0.0, 1.0)
    h_norm = (
        np.asarray(Image.open(hp).convert("L").resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
        if hp.exists()
        else np.ones((size, size), np.float32)
    )
    return ao_3d, up_dust, edge_wear, h_norm


def load_obs_map(
    name: str,
    frame_keys: list[str],
    images: dict[str, np.ndarray],
    size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample BVH-visible observations across `frame_keys` into (srgb[S,S,3], valid[S,S], group[S,S])."""
    total = size * size
    acc_lin = np.zeros((total, 3), dtype=np.float64)
    acc_w = np.zeros(total, dtype=np.float64)
    grp_map = np.zeros(total, dtype=np.uint8)

    for rank, fkey in enumerate(frame_keys):
        obs_p = PROJ_DIR / "observations" / f"{name}-{fkey}.npz"
        if not obs_p.exists() or fkey not in images:
            continue
        with np.load(obs_p) as obs:
            idx = obs["idx"]
            if not len(idx):
                continue
            rgb_lin = fa.read_pixel(images[fkey], obs["uv"])
            srgb = fa.encode(rgb_lin).astype(np.float32) / 255.0
            r, g, b = srgb[:, 0], srgb[:, 1], srgb[:, 2]
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
            grp = obs["group"]

            # Universal anti-bleed colour gates (reject white hoist ropes, pale floorboards, blown windows, crushed shadows)
            keep = (lum > 0.09) & (lum < 0.62) & ~((lum > 0.45) & (sat < 0.14))
            if name == "tub":
                # Interior/rim (group 7/8): require warm terracotta-red chroma so zero dark chisel or grey floor leaks in!
                is_int = (grp == 7) | (grp == 8)
                ok_int = (r > 1.32 * b) & (r > 1.12 * g) & (lum > 0.12) & (lum < 0.62)
                # Outer staves (group 6): weathered brown/grey-ochre oak, reject bright floor / pale highlight / green model
                ok_out = (lum > 0.11) & (lum < 0.54) & ~((g > 1.08 * r) & (g > 1.08 * b)) & ~((b > 0.96 * r) & (lum > 0.36))
                keep &= np.where(is_int, ok_int, ok_out)
            elif name == "kapperij-frame":
                # Aged chestnut/oak timber only: reject cool grey/white rope, window panes, bright floorboards
                keep &= (r > 1.14 * b) & (lum > 0.10) & (lum < 0.50)

            if not np.any(keep):
                continue
            idx_k = idx[keep]
            # Primary frame gets higher weight so multi-frame overlap never ghosts
            pref = 1.6 if rank == 0 else 0.75
            w_k = obs["weight"][keep].astype(np.float64) * pref
            np.add.at(acc_lin, idx_k, rgb_lin[keep].astype(np.float64) * w_k[:, None])
            np.add.at(acc_w, idx_k, w_k)
            grp_map[idx_k] = grp[keep]

    valid = acc_w > 1e-6
    lin_2d = np.zeros((total, 3), dtype=np.float32)
    lin_2d[valid] = (acc_lin[valid] / acc_w[valid, None]).astype(np.float32)
    srgb_2d = np.clip(reg.lin_to_srgb(lin_2d), 0.0, 1.0).reshape(size, size, 3)
    return srgb_2d, valid.reshape(size, size), grp_map.reshape(size, size)


def erode_and_feather(
    valid: np.ndarray,
    erode_px: int,
    feather_px: float,
    max_alpha: float,
    min_area: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Erode mask inward to eliminate silhouette/fringe bleed, then compute smooth C1 feathered alpha."""
    m = valid.astype(np.uint8)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k)
    # Remove tiny isolated specks that cause blotches
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    clean = np.zeros_like(m)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[lbl == i] = 1
    valid_clean = clean > 0
    if not np.any(valid_clean):
        return valid_clean, np.zeros(valid.shape, dtype=np.float32)
    dist = cv2.distanceTransform(clean, cv2.DIST_L2, 5)
    eff_f = min(feather_px, max(4.0, float(dist.max()) * 0.65))
    t = np.clip(dist / eff_f, 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t) * max_alpha).astype(np.float32)
    return valid_clean, alpha


def apply_weathering(
    var_id: str,
    comp_srgb: np.ndarray,
    comp_nrm: np.ndarray,
    comp_rgh: np.ndarray,
    comp_ao: np.ndarray,
    alpha_proj: np.ndarray,
    prof: dict[str, Any],
    tub_int_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    size = comp_srgb.shape[0]
    ao_3d, up_dust, edge_wear, h_norm = load_wear_masks(var_id, size)
    seed = int(prof["seed"])

    dust_noise = runners_pbr.tileable_fbm(size, [(6, 0.45), (18, 0.35), (48, 0.20)], seed=seed)
    grime_noise = runners_pbr.tileable_fbm(size, [(8, 0.50), (24, 0.35), (64, 0.15)], seed=seed + 30)
    wear_noise = runners_pbr.tileable_fbm(size, [(12, 0.50), (36, 0.50)], seed=seed + 60)

    srgb = comp_srgb.copy()
    if prof.get("target_rgb") is not None:
        cur_med = np.median(srgb.reshape(-1, 3), axis=0)
        tgt = np.array(prof["target_rgb"], dtype=np.float32)
        gain = np.clip(tgt / np.maximum(cur_med, 0.05), 0.55, 1.85)
        srgb = np.clip(reg.lin_to_srgb(reg.srgb_to_lin(srgb) * (gain ** 2.2)[None, None, :]), 0.0, 1.0)

    proj_scale = 1.0 - 0.35 * alpha_proj

    crevice = np.clip((0.92 - ao_3d) / 0.72, 0.0, 1.0) ** 1.35
    grime_w = np.clip(crevice * prof["grime_str"] * (0.65 + 0.55 * grime_noise) * proj_scale, 0.0, 0.78)

    floor_w = np.zeros((size, size), dtype=np.float32)
    if prof["floor_str"] > 0.0:
        low_band = np.clip((0.26 - h_norm) / 0.26, 0.0, 1.0) ** 1.4
        floor_w = np.clip(low_band * prof["floor_str"] * (0.60 + 0.65 * grime_noise), 0.0, 0.65)
    if tub_int_mask is not None:
        floor_w *= (1.0 - tub_int_mask)
        grime_w *= (1.0 - 0.60 * tub_int_mask)

    total_grime = np.clip(np.maximum(grime_w, floor_w), 0.0, 0.80)
    grime_rgb = np.array(prof["grime_rgb"], dtype=np.float32)
    srgb = (1.0 - total_grime[..., None]) * srgb + total_grime[..., None] * grime_rgb[None, None, :]

    edge_w = np.clip(edge_wear * prof["edge_str"] * (0.55 + 0.65 * wear_noise) * (1.0 - 0.6 * total_grime), 0.0, 0.38)
    if tub_int_mask is not None:
        edge_w *= (1.0 - 0.55 * tub_int_mask)
    edge_col = np.clip(srgb * 1.22 + 0.06, 0.0, 1.0)
    srgb = (1.0 - edge_w[..., None]) * srgb + edge_w[..., None] * edge_col

    dust_w = np.clip(up_dust * prof["dust_str"] * (0.45 + 0.85 * dust_noise) * proj_scale, 0.0, 0.68)
    if tub_int_mask is not None:
        dust_w *= (1.0 - 0.72 * tub_int_mask)
    dust_rgb = np.array(prof["dust_rgb"], dtype=np.float32)
    srgb = (1.0 - dust_w[..., None]) * srgb + dust_w[..., None] * dust_rgb[None, None, :]

    srgb = np.clip(srgb * (0.95 + 0.10 * grime_noise[..., None]), 0.0, 1.0)

    new_ao = np.clip(comp_ao * (0.42 + 0.58 * ao_3d) * (1.0 - 0.32 * floor_w), 0.30, 1.0)
    new_rgh = np.clip(comp_rgh + 0.13 * dust_w + 0.06 * total_grime - 0.08 * edge_w, 0.58, 0.96)
    dust_nrm = runners_pbr.height_to_normal(0.55 * dust_noise + 0.45 * grime_noise, strength=1.1)
    new_nrm = runners_pbr.blend_normals(comp_nrm, dust_nrm, np.clip(dust_w * 0.32 + total_grime * 0.18, 0.0, 0.32))
    return srgb, new_nrm, new_rgh, new_ao


def build_tub(images: dict[str, np.ndarray]) -> int:
    print("  [1/3] Re-projecting kapperij-projected/tub (Drop-2 tapered tub)...")
    size = 1024
    # Base tileables: pure vertical oak stave grain (kapperij-timber/beam — NO baked black hoops, since
    # Drop 2 has real 3D wrought-iron hoops!) + brick-red dyewood interior (top half y < 532)
    wood_dir = ASSETS / "kapperij-timber"
    stave_dir = ASSETS / "chopping-tub"
    base_bc = reg.tile_image(wood_dir / "beam_basecolor_1k.png", 3, size, "RGB")
    base_nrm = reg.tile_image(wood_dir / "beam_normal_1k.png", 3, size, "RGB")
    base_rgh = reg.tile_image(wood_dir / "beam_roughness_1k.png", 3, size, "L")
    base_ao = reg.tile_image(wood_dir / "beam_ao_1k.png", 3, size, "L")

    # Calibrate outer staves to IMG_2053 weathered grey-brown oak staves (#5a4c3e)
    stave_med = np.median(base_bc[532:].reshape(-1, 3), axis=0)
    tgt_stave = np.array([0.365, 0.308, 0.252], dtype=np.float32)
    stave_gain = np.clip(tgt_stave / np.maximum(stave_med, 0.05), 0.60, 1.75)
    base_lin = np.clip(reg.srgb_to_lin(base_bc) * (stave_gain ** 2.2)[None, None, :], 0.0, 1.0)

    # Subtle authentic horizontal ochre-dust & red-oxide bands on outer tub staves (seen in frame-02220/02670)
    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]  # y=532..1023 maps v=0.48..0.0 (top..bottom of outer wall)
    band_noise = runners_pbr.tileable_fbm(size, [(4, 0.55), (14, 0.45)], seed=711)
    # Mid-height warm ochre band (~y=680..750) and lower brick-red band (~y=860..910)
    ochre_band = np.exp(-0.5 * ((yy - 0.69) / 0.032) ** 2) * (0.20 + 0.25 * band_noise)
    red_band = np.exp(-0.5 * ((yy - 0.86) / 0.022) ** 2) * (0.24 + 0.28 * band_noise)
    ochre_lin = reg.srgb_to_lin(np.array([0.62, 0.44, 0.24], dtype=np.float32))[None, None, :]
    red_lin = reg.srgb_to_lin(np.array([0.68, 0.26, 0.16], dtype=np.float32))[None, None, :]
    outer_mask = (np.arange(size)[:, None] >= 532).astype(np.float32)
    base_lin = base_lin * (1.0 - ochre_band[..., None] * outer_mask[..., None]) + ochre_lin * (ochre_band[..., None] * outer_mask[..., None])
    base_lin = base_lin * (1.0 - red_band[..., None] * outer_mask[..., None]) + red_lin * (red_band[..., None] * outer_mask[..., None])

    # Top half (y < 532): terracotta/dyewood brick-red interior & rim bevel
    split_y = 532
    int_bc = reg.tile_image(stave_dir / "interior-red_basecolor_1k.png", 3, size, "RGB")[:split_y]
    int_med = np.median(int_bc.reshape(-1, 3), axis=0)
    tgt_int = np.array([0.525, 0.215, 0.132], dtype=np.float32)  # rich matte terracotta/dyewood brick-red (#863722)
    int_gain = np.clip(tgt_int / np.maximum(int_med, 0.05), 0.65, 1.65)
    base_lin[:split_y] = np.clip(reg.srgb_to_lin(int_bc) * (int_gain ** 2.2)[None, None, :], 0.0, 1.0)
    base_nrm[:split_y] = reg.tile_image(stave_dir / "interior-red_normal_1k.png", 3, size, "RGB")[:split_y]
    base_rgh[:split_y] = reg.tile_image(stave_dir / "interior-red_roughness_1k.png", 3, size, "L")[:split_y]
    base_ao[:split_y] = reg.tile_image(stave_dir / "interior-red_ao_1k.png", 3, size, "L")[:split_y]

    tub_int_mask = np.zeros((size, size), dtype=np.float32)
    tub_int_mask[:split_y] = 1.0

    # Sample tightly registered Drop-2 BVH observations (kap_f02670 primary + ref2053_kap + kap_f02220)
    proj_srgb, raw_valid, grp_map = load_obs_map("tub", ["kap_f02670", "ref2053_kap", "kap_f02220"], images, size)
    # Process outer and inner/rim masks separately so they never cross the split_y=532 seam!
    valid_out, alpha_out = erode_and_feather(raw_valid & (np.arange(size)[:, None] >= split_y + 8), erode_px=7, feather_px=16.0, max_alpha=0.72, min_area=64)
    valid_in, alpha_in = erode_and_feather(raw_valid & (np.arange(size)[:, None] < split_y - 4), erode_px=2, feather_px=10.0, max_alpha=0.62, min_area=24)
    valid_all = valid_out | valid_in
    alpha_soft = np.maximum(alpha_out, alpha_in)

    # White-balance projected outer & inner patches independently to match Drop-2 de-lit base (zero sudden patch seam!)
    proj_bal = proj_srgb.copy()
    for m_sub, tgt_sub in ((valid_out, tgt_stave), (valid_in, tgt_int)):
        if m_sub.sum() > 200:
            cur_m = np.median(proj_bal[m_sub], axis=0)
            wb = np.clip(tgt_sub / np.maximum(cur_m, 0.05), 0.65, 1.55)
            proj_bal[m_sub] = np.clip(reg.lin_to_srgb(reg.srgb_to_lin(proj_bal[m_sub]) * (wb ** 2.0)[None, :]), 0.02, 0.92)

    rgb_bled = bld.bleed_rgb(proj_bal, valid_all, iters=20)
    # Preserve crisp wood stave HF grain inside projected patches so close-up staves never blur
    base_srgb_tmp = np.clip(reg.lin_to_srgb(base_lin), 0.0, 1.0)
    b_lum = 0.2126 * base_srgb_tmp[..., 0] + 0.7152 * base_srgb_tmp[..., 1] + 0.0722 * base_srgb_tmp[..., 2]
    b_hf = b_lum / np.maximum(cv2.GaussianBlur(b_lum, (0, 0), 4.5), 0.06)
    rgb_crisp = np.clip(rgb_bled * (0.65 + 0.35 * b_hf[..., None]), 0.02, 0.94)

    ov_lin = reg.srgb_to_lin(rgb_crisp)
    a3 = alpha_soft[..., None]
    comp_srgb = np.clip(reg.lin_to_srgb((1.0 - a3) * base_lin + a3 * ov_lin), 0.0, 1.0)

    ov_nrm = bld.derive_normal(rgb_crisp, valid_all, normal_rms=13.0)
    bn, on = base_nrm * 2.0 - 1.0, ov_nrm * 2.0 - 1.0
    na = a3 * 0.60
    cn = (1.0 - na) * bn + na * on
    cn /= np.maximum(np.linalg.norm(cn, axis=-1, keepdims=True), 1e-6)
    comp_nrm = np.clip(cn * 0.5 + 0.5, 0.0, 1.0)

    comp_ao = np.clip(base_ao, 0.0, 1.0)
    comp_rgh = np.clip(base_rgh, 0.0, 1.0)

    prof = {
        "target_rgb": None,
        "dust_rgb": (0.76, 0.44, 0.30),  # terracotta dyewood pigment dust on tub rim
        "grime_rgb": (0.16, 0.125, 0.10),
        "dust_str": 0.30,
        "grime_str": 0.52,
        "edge_str": 0.20,
        "floor_str": 0.38,
        "seed": 711,
    }
    bc, nm, rg, ao = apply_weathering("tub", comp_srgb, comp_nrm, comp_rgh, comp_ao, alpha_soft, prof, tub_int_mask=tub_int_mask)

    # Also keep straight-alpha overlay PNGs updated for completeness
    Image.fromarray(np.clip(np.dstack([rgb_crisp, alpha_soft]) * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(
        ASSETS / "kapperij-projected" / "tub_albedo_1k.png", optimize=True
    )

    save_variant(
        "kapperij-projected", "tub", True, bc, nm, rg, ao, ph_c=1024, ph_n=512,
        detail={"material": "kapperij-timber", "variant": "beam", "strength": 0.75},
    )
    print(f"    tub covered texels: out={int(valid_out.sum())} in={int(valid_in.sum())} total={int(valid_all.sum())}")
    return int(valid_all.sum())


def build_kapperij_frame(images: dict[str, np.ndarray]) -> int:
    print("  [2/3] Re-projecting kapperij-projected/kapperij-frame (Drop-2 1.52 m breast & cheek posts)...")
    size = 1024
    kt_dir = ASSETS / "kapperij-timber"
    base_bc = reg.tile_image(kt_dir / "beam_basecolor_1k.png", 3, size, "RGB")
    base_nrm = reg.tile_image(kt_dir / "beam_normal_1k.png", 3, size, "RGB")
    base_rgh = reg.tile_image(kt_dir / "beam_roughness_1k.png", 3, size, "L")
    base_ao = reg.tile_image(kt_dir / "beam_ao_1k.png", 3, size, "L")

    # Calibrate aged chestnut-oak base to the ref_2053_kapperij / frame-02220 cheek posts (#58412f)
    tgt_wood = np.array([0.365, 0.275, 0.200], dtype=np.float32)
    b_med = np.median(base_bc.reshape(-1, 3), axis=0)
    b_gain = np.clip(tgt_wood / np.maximum(b_med, 0.05), 0.65, 1.65)
    base_lin = np.clip(reg.srgb_to_lin(base_bc) * (b_gain ** 2.2)[None, None, :], 0.0, 1.0)

    proj_srgb, raw_valid, _ = load_obs_map("kapperij-frame", ["kap_f02220", "ref2053_kap", "kap_f02670"], images, size)
    valid_clean, alpha_soft = erode_and_feather(raw_valid, erode_px=2, feather_px=10.0, max_alpha=0.65, min_area=24)

    if valid_clean.sum() > 200:
        proj_bal = proj_srgb.copy()
        cur_m = np.median(proj_bal[valid_clean], axis=0)
        wb = np.clip(tgt_wood / np.maximum(cur_m, 0.05), 0.65, 1.55)
        proj_bal[valid_clean] = np.clip(reg.lin_to_srgb(reg.srgb_to_lin(proj_bal[valid_clean]) * (wb ** 2.0)[None, :]), 0.02, 0.90)
        rgb_bled = bld.bleed_rgb(proj_bal, valid_clean, iters=18)
        base_srgb_tmp = np.clip(reg.lin_to_srgb(base_lin), 0.0, 1.0)
        b_lum = 0.2126 * base_srgb_tmp[..., 0] + 0.7152 * base_srgb_tmp[..., 1] + 0.0722 * base_srgb_tmp[..., 2]
        b_hf = b_lum / np.maximum(cv2.GaussianBlur(b_lum, (0, 0), 4.5), 0.06)
        rgb_crisp = np.clip(rgb_bled * (0.65 + 0.35 * b_hf[..., None]), 0.02, 0.92)
        ov_nrm = bld.derive_normal(rgb_crisp, valid_clean, normal_rms=13.0)
    else:
        rgb_crisp = np.clip(reg.lin_to_srgb(base_lin), 0.0, 1.0)
        alpha_soft = np.zeros((size, size), dtype=np.float32)
        ov_nrm = base_nrm.copy()

    ov_lin = reg.srgb_to_lin(rgb_crisp)
    a3 = alpha_soft[..., None]
    comp_srgb = np.clip(reg.lin_to_srgb((1.0 - a3) * base_lin + a3 * ov_lin), 0.0, 1.0)

    bn, on = base_nrm * 2.0 - 1.0, ov_nrm * 2.0 - 1.0
    na = a3 * 0.55
    cn = (1.0 - na) * bn + na * on
    cn /= np.maximum(np.linalg.norm(cn, axis=-1, keepdims=True), 1e-6)
    comp_nrm = np.clip(cn * 0.5 + 0.5, 0.0, 1.0)

    prof = {
        "target_rgb": None,
        "dust_rgb": (0.80, 0.745, 0.66),
        "grime_rgb": (0.165, 0.130, 0.100),
        "dust_str": 0.36,
        "grime_str": 0.56,
        "edge_str": 0.22,
        "floor_str": 0.44,
        "seed": 712,
    }
    bc, nm, rg, ao = apply_weathering("kapperij-frame", comp_srgb, comp_nrm, base_rgh, base_ao, alpha_soft, prof)

    Image.fromarray(np.clip(np.dstack([rgb_crisp, alpha_soft]) * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(
        ASSETS / "kapperij-projected" / "kapperij-frame_albedo_1k.png", optimize=True
    )

    save_variant(
        "kapperij-projected", "kapperij-frame", True, bc, nm, rg, ao, ph_c=512, ph_n=512,
        detail={"material": "kapperij-timber", "variant": "beam", "strength": 0.85},
    )
    print(f"    kapperij-frame covered texels: {int(valid_clean.sum())}")
    return int(valid_clean.sum())


def build_stamperpotten() -> int:
    print("  [3/3] Rebuilding kapperij-projected/stamperpotten (Drop-2 3D wear + footage-calibrated warm honey-ochre oak)...")
    size = 1024
    kt_dir = ASSETS / "kapperij-timber"
    base_bc = reg.tile_image(kt_dir / "beam_basecolor_1k.png", 3, size, "RGB")
    base_nrm = reg.tile_image(kt_dir / "beam_normal_1k.png", 3, size, "RGB")
    base_rgh = reg.tile_image(kt_dir / "beam_roughness_1k.png", 3, size, "L")
    base_ao = reg.tile_image(kt_dir / "beam_ao_1k.png", 3, size, "L")

    alpha_zero = np.zeros((size, size), dtype=np.float32)
    prof = {
        "target_rgb": (0.455, 0.365, 0.280),  # warm honey-ochre mortar chest oak seen in gf-2053-kap-machine
        "dust_rgb": (0.805, 0.735, 0.635),
        "grime_rgb": (0.165, 0.130, 0.100),
        "dust_str": 0.42,
        "grime_str": 0.60,
        "edge_str": 0.25,
        "floor_str": 0.42,
        "seed": 713,
    }
    bc, nm, rg, ao = apply_weathering("stamperpotten", base_bc, base_nrm, base_rgh, base_ao, alpha_zero, prof)

    Image.fromarray(np.clip(np.dstack([bc, alpha_zero]) * 255.0 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(
        ASSETS / "kapperij-projected" / "stamperpotten_albedo_1k.png", optimize=True
    )

    save_variant(
        "kapperij-projected", "stamperpotten", True, bc, nm, rg, ao, ph_c=512, ph_n=512,
        detail={"material": "kapperij-timber", "variant": "beam", "strength": 0.85},
    )
    return 0


def update_metadata(cov_counts: dict[str, int]) -> None:
    glb_sha = hashlib.sha256(GLB_PATH.read_bytes()).hexdigest()
    m_path = ASSETS / "kapperij-projected" / "material.json"
    mj = json.loads(m_path.read_text())
    mj.setdefault("footage_provenance", {})["release7_drop2_kapperij"] = {
        "method": (
            "Re-projected tub & kapperij-frame and re-baked 3D Cycles wear/AO/dust masks for tub, "
            "kapperij-frame, and stamperpotten onto Drop 2 (52b57af, resized tapered chopping tub "
            "0.98/0.90 m, 1.52 m guide breast, 0.22 m chisel pitch) from Step-0 IMG_2053 solve "
            "(cameras_2053_director.json, f=15.656 mm, tub_rim=34.8 px) with strict rope/window/"
            "floor/chisel colour gates and detail partner (kapperij-timber/beam)."
        ),
        "source_glb_sha256": glb_sha,
        "reference": "IMG_2053.mov (ref2053_kap, kap_f02220, kap_f02670) + local/bake/cameras_2053_director.json",
    }
    labels = {
        "tub": "Release 7 Drop-2 IMG_2053 tapered chopping tub + terracotta-red interior + 3D grime/dust",
        "kapperij-frame": "Release 7 Drop-2 IMG_2053 kapperij 1.52 m guide frame + 3D grime/dust/wear",
        "stamperpotten": "Release 7 Drop-2 stamperpotten mortar chest (anti-ghosted oak + 3D grime/dust/wear)",
    }
    policies = {
        "tub": "multi_gated",
        "kapperij-frame": "multi_gated",
        "stamperpotten": "fallback",
    }
    for v in mj.get("variants", []):
        vid = v["id"]
        if vid in cov_counts:
            v["covered_texels"] = int(cov_counts[vid])
            v["label"] = labels[vid]
            v["projection_policy"] = policies[vid]
    m_path.write_text(json.dumps(mj, indent=2) + "\n")
    print(f"Updated {m_path} (release7_drop2_kapperij, glb_sha={glb_sha[:12]}...)")


def main() -> None:
    print("=== [Release 7 Drop 2] Re-projecting kapperij-projected/{tub, kapperij-frame, stamperpotten} ===")
    cam_doc = json.loads((PROJ_DIR / "cameras.json").read_text())
    images: dict[str, np.ndarray] = {}
    for fr in cam_doc["frames"]:
        im = cv2.imread(str(ROOT / fr["file_rel"]))
        if im is None:
            raise FileNotFoundError(ROOT / fr["file_rel"])
        images[str(fr["key"])] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    cov_counts = {
        "tub": build_tub(images),
        "kapperij-frame": build_kapperij_frame(images),
        "stamperpotten": build_stamperpotten(),
    }
    update_metadata(cov_counts)
    print("Done re-projecting Drop-2 kapperij!")


if __name__ == "__main__":
    main()
