#!/usr/bin/env python3
"""Release 8 — Re-project exterior-projected/{shed-walls, shed-roof, drying-shed} onto
the model build's fa06903 (+0.88 m ENE site-origin shift + north/east opening fix) using
the bake's octagon-only exterior cameras (`blender/bake/cameras_exterior_octagon_only.json`:
2058 @ 48 mm, 2065 @ 48 mm, ext-2068 @ 125.22 mm).

Key hygiene upgrades:
  1. shed-walls: dynamically masks ALL GLB shed openings/signs (obj:door-shed-*, obj:window-shed-*,
     obj:sign-dekat, obj:sign-stage-dekat) plus rejects Zaans-green stage posts/fascia, sky, water,
     and reeds so ONLY genuine weathered dark-tarred boarding projects; preserves R7 2058 top-half
     de-light calibration and 2065 bottom-half reflectance.
  2. shed-roof: rejects grey/blue sail & sky streaks, white trim, and green fascia so both East
     (top half, R7 2058 de-lit) and West (bottom half) slopes are pure weathered terracotta pantiles.
  3. drying-shed: projects 2065 + ext-2068 cleanly onto pantile roof (top half), crisp white chalk
     racks (bottom-left), and dark tarred walls (bottom-right, ghost-rack free).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
CAM_PATH = ROOT / "blender/bake/cameras_exterior_octagon_only.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
sys.path.insert(0, str(ROOT / "blender/bake"))
from solve_2036_camera import cam_R_from_ypr
from register_exterior_projected import make_base_pack
from reproject_drop2_stage_r6 import extract_ext_prim, rasterize_ext_uv0
from reproject_r7_drop2_ext import collect_glb_window_boxes, mask_boxes_3d
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, srgb_to_lin
from rework_release6_redroom import save_variant


def collect_occluder_tris(gltf: dict, bin_data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Collect Blender Z-up world-space vertices & triangle indices of exterior meshes for camera z-buffer occlusion."""
    from rework_release6_drive_gears import get_acc
    nodes = gltf.get("nodes", [])
    parent: dict[int, int] = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    def node_mat(idx: int) -> np.ndarray:
        n = nodes[idx]
        if "matrix" in n:
            M = np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
        else:
            M = np.eye(4, dtype=np.float64)
            if "scale" in n:
                M[:3, :3] = np.diag(n["scale"])
            if "rotation" in n:
                x, y, z, w = n["rotation"]
                R = np.array([
                    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                ], dtype=np.float64)
                M[:3, :3] = R @ M[:3, :3]
            if "translation" in n:
                M[:3, 3] = n["translation"]
        return node_mat(parent[idx]) @ M if idx in parent else M

    G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    verts_list = []
    tris_list = []
    v_off = 0
    EXT_OCCLUDERS = (
        "part:body", "part:stage", "part:shed", "part:drying-shed",
        "part:sails", "part:cap", "part:crane", "part:dock", "part:quay",
        "obj:door-shed-", "obj:window-shed-", "obj:sign-dekat", "obj:sign-stage-dekat",
    )
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        name = node.get("name", "")
        if not any(name == p or name.startswith(p) for p in EXT_OCCLUDERS):
            continue
        M = G2B @ node_mat(ni)
        mesh = gltf["meshes"][node["mesh"]]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "POSITION" not in attrs:
                continue
            pos = get_acc(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
            pw = (np.hstack([pos, np.ones((len(pos), 1))]) @ M.T)[:, :3]
            if "indices" in prim:
                idx = get_acc(gltf, bin_data, prim["indices"]).astype(np.int32).reshape(-1, 3)
            else:
                idx = np.arange(len(pos), dtype=np.int32).reshape(-1, 3)
            verts_list.append(pw)
            tris_list.append(idx + v_off)
            v_off += len(pw)
    return np.vstack(verts_list), np.vstack(tris_list)


def build_cam_zbuffer(
    occ_v: np.ndarray,
    occ_t: np.ndarray,
    pos: np.ndarray,
    R: np.ndarray,
    f_mm: float,
    W: int,
    H: int,
    scale: float = 0.25,
) -> tuple[np.ndarray, int, int, float]:
    """Rasterize fast camera-space z-buffer at `scale` resolution so occluded wall/roof pixels are masked out."""
    w = max(64, int(round(W * scale)))
    h = max(64, int(round(H * scale)))
    fx = (f_mm / 36.0) * w
    pc = (occ_v - pos[None, :]) @ R.T
    z = -pc[:, 2]
    zbuf = np.full((h, w), np.inf, dtype=np.float32)

    t0, t1, t2 = occ_t[:, 0], occ_t[:, 1], occ_t[:, 2]
    z0, z1, z2 = z[t0], z[t1], z[t2]
    vis = (z0 > 0.5) & (z1 > 0.5) & (z2 > 0.5)
    t0, t1, t2 = t0[vis], t1[vis], t2[vis]
    z0, z1, z2 = z0[vis], z1[vis], z2[vis]

    u0 = w * 0.5 + fx * (pc[t0, 0] / z0)
    v0 = h * 0.5 - fx * (pc[t0, 1] / z0)
    u1 = w * 0.5 + fx * (pc[t1, 0] / z1)
    v1 = h * 0.5 - fx * (pc[t1, 1] / z1)
    u2 = w * 0.5 + fx * (pc[t2, 0] / z2)
    v2 = h * 0.5 - fx * (pc[t2, 1] / z2)

    x_min = np.maximum(0, np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32))
    x_max = np.minimum(w - 1, np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32))
    y_min = np.maximum(0, np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32))
    y_max = np.minimum(h - 1, np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32))

    in_img = (x_max >= x_min) & (y_max >= y_min)
    idxs = np.nonzero(in_img)[0]
    for i in idxs:
        ax, ay, bx, by, cx, cy = u0[i], v0[i], u1[i], v1[i], u2[i], v2[i]
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-3:
            continue
        xs = np.arange(x_min[i], x_max[i] + 1, dtype=np.float32) + 0.5
        ys = np.arange(y_min[i], y_max[i] + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / area
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue
        zt = (w0 * z0[i] + w1 * z1[i] + w2 * z2[i]).astype(np.float32)
        sub = zbuf[y_min[i] : y_max[i] + 1, x_min[i] : x_max[i] + 1]
        upd = inside & (zt < sub)
        if np.any(upd):
            sub[upd] = zt[upd]
    return zbuf, w, h, scale


def project_oct_cams(
    pbuf: np.ndarray,
    nbuf: np.ndarray,
    valid: np.ndarray,
    cams: dict,
    cam_keys: list[str],
    role: str,
    zbufs: dict[str, tuple[np.ndarray, int, int, float]],
    excl_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project octagon-only exterior cameras (`2058`, `2065`, `ext-2068`) onto UV0 with z-buffer occlusion."""
    S = pbuf.shape[0]
    acc_lin = np.zeros((S, S, 3), dtype=np.float64)
    acc_w = np.zeros((S, S), dtype=np.float64)

    for k in cam_keys:
        c = cams[k]
        img_path = ROOT / "data/capture-2026-11-30" / c["file"]
        im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        img = np.asarray(im, dtype=np.float32) / 255.0
        H, W, _ = img.shape
        pos = np.asarray(c["pos"], dtype=np.float64)
        R = cam_R_from_ypr(*c["ypr"])
        fx = (float(c["f_mm"]) / 36.0) * W

        pc = (pbuf - pos[None, None, :]) @ R.T
        z = -pc[..., 2]
        u = W * 0.5 + fx * (pc[..., 0] / np.maximum(z, 1e-4))
        v = H * 0.5 - fx * (pc[..., 1] / np.maximum(z, 1e-4))

        vdir = pos[None, None, :] - pbuf
        dist = np.maximum(np.linalg.norm(vdir, axis=-1), 1e-4)
        vdir /= dist[..., None]
        cos_inc = np.sum(nbuf * vdir, axis=-1)

        ok = valid & (z > 2.0) & (u >= 25) & (u < W - 25) & (v >= 25) & (v < H - 25) & (cos_inc > 0.28)
        if excl_mask is not None:
            ok &= ~excl_mask

        # Camera-space z-buffer visibility test (rejects octagon/sail/drying-shed/stage occlusion!)
        zbuf, zw, zh, zscale = zbufs[k]
        zu = np.clip(np.round(u * zscale).astype(np.int32), 0, zw - 1)
        zv = np.clip(np.round(v * zscale).astype(np.int32), 0, zh - 1)
        # Check 3x3 minimum depth around projected pixel to guard edges of occluders (sails, octagon, stage posts)
        z_min_occ = zbuf[zv, zu]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                z_min_occ = np.minimum(z_min_occ, zbuf[np.clip(zv + dy, 0, zh - 1), np.clip(zu + dx, 0, zw - 1)])
        ok &= (z <= z_min_occ + 0.45)

        ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
        vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
        samp = img[vi, ui]
        r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
        lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c

        if role == "shed-walls":
            # Dark tarred horizontal clapboards (cool-overcast neutral-cool charcoal: B >= 0.96*G and B >= 0.96*R):
            # reject ANY greenish/olive post/fascia residue (g > b*1.01), warm brown/red streaks, bright visitors/signs (>=0.19), and bottom reeds
            bad = (
                (lum >= 0.19)
                | (lum <= 0.015)
                | (g_c > b_c * 1.01)                           # Zaans green / olive stage posts, fascia, shutters, foliage
                | (r_c > b_c * 1.04)                           # warm brown/red shutters, sails, pantiles, skin/jackets
                | (pbuf[..., 2] < 1.10)                        # foreground reeds / visitors / dock rim along bottom
            ) & valid
            bad_d = binary_dilation(binary_opening(bad, iterations=1), iterations=5) | bad
            ok &= ~bad_d
        elif role == "shed-roof":
            # Weathered warm terracotta clay pantiles: reject dark shadow blotches (<0.14), bright sky/glare (>0.52), grey/blue/green
            bad = (
                (lum >= 0.52)
                | (lum <= 0.14)
                | (r_c < g_c * 1.08)                           # non-terracotta grey/blue/green sail or sky streaks
                | (b_c > g_c * 1.00)                           # cool blue/grey sail reflections
                | (g_c - r_c > 0.025)                          # green bargeboards/stage posts
            ) & valid
            bad_d = binary_dilation(binary_opening(bad, iterations=1), iterations=5) | bad
            ok &= ~bad_d
        elif role == "drying-shed":
            # Top half (row < 512): terracotta pantiles; bottom-left: keep tileable chalk racks; bottom-right: dark tarred wall
            S2 = S // 2
            top_m = np.zeros((S, S), dtype=bool)
            top_m[:S2, :] = True
            bot_r = np.zeros((S, S), dtype=bool)
            bot_r[S2:, S2:] = True
            bad_roof = top_m & (
                (lum >= 0.54) | (lum <= 0.12) | (r_c < g_c * 1.04) | (b_c > g_c * 1.02)
            )
            bad_wall = bot_r & (
                (lum >= 0.24)
                | (lum <= 0.015)
                | ((g_c - r_c > 0.035) & (g_c > b_c * 1.05))
                | (r_c - g_c > 0.06)
            )
            bad = (bad_roof | bad_wall) & valid
            bad_d = binary_dilation(binary_opening(bad, iterations=1), iterations=3) | bad
            ok &= (~bad_d) & (top_m | bot_r)

        # Weight closer high-res 48mm views slightly higher than far 125mm 2068
        cam_w = 1.4 if k in ("2058", "2065") else 0.9
        w_f = np.where(ok, np.clip(cos_inc, 0.0, 1.0) ** 2 * cam_w, 0.0)
        acc_lin += srgb_to_lin(samp) * w_f[..., None]
        acc_w += w_f

    cov = acc_w > 1e-6
    proj_lin = np.zeros_like(acc_lin)
    proj_lin[cov] = acc_lin[cov] / acc_w[cov, None]
    return proj_lin, cov


def main() -> None:
    gltf, bin_data = load_glb(GLB_PATH)
    cam_doc = json.loads(CAM_PATH.read_text())
    cams = cam_doc["cameras"]
    S = 1024
    ep_p = ASSETS / "exterior-projected/material.json"
    ep = json.loads(ep_p.read_text())
    det_by_var = {v["id"]: v.get("detail") for v in ep["variants"]}

    shed_boxes = collect_glb_window_boxes(
        gltf, bin_data,
        ("obj:door-shed-", "obj:window-shed-", "obj:sign-dekat", "obj:sign-stage-dekat"),
    )
    print(f"Loaded {len(shed_boxes)} shed opening/sign exclusion boxes from {GLB_PATH.name}")

    occ_v, occ_t = collect_occluder_tris(gltf, bin_data)
    print(f"Building exterior camera z-buffers ({len(occ_t)} occluder tris)...")
    zbufs: dict[str, tuple[np.ndarray, int, int, float]] = {}
    for k in ("2058", "2065", "ext-2068"):
        c = cams[k]
        im_sz = ImageOps.exif_transpose(Image.open(ROOT / "data/capture-2026-11-30" / c["file"])).size
        W, H = im_sz
        pos = np.asarray(c["pos"], dtype=np.float64)
        R = cam_R_from_ypr(*c["ypr"])
        zbufs[k] = build_cam_zbuffer(occ_v, occ_t, pos, R, float(c["f_mm"]), W, H, scale=0.16)
    print("Built z-buffers for 2058, 2065, ext-2068.")

    # Smooth row transition for R7 2058 East/North top-half de-light (rows 0..511 = 2058; 512..1023 = 2065/2068)
    row_idx = np.arange(S, dtype=np.float32)[:, None]
    w_2058_half = np.clip((514.0 - row_idx) / 8.0, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 1. exterior-projected/shed-walls
    # ------------------------------------------------------------------
    print("\n--- 1. R8 exterior-projected/shed-walls (fa06903 + openings) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:shed", "shed-walls")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)
    excl_sw = mask_boxes_3d(pbuf, valid, shed_boxes, pad_xy=0.55, pad_z=0.35)
    proj_lin, cov = project_oct_cams(pbuf, nbuf, valid, cams, ["2058", "2065", "ext-2068"], role="shed-walls", zbufs=zbufs, excl_mask=excl_sw)
    if cov.sum() > 200:
        cov = binary_erosion(binary_opening(cov, iterations=1), iterations=3)
    print(f"  shed-walls valid={int(valid.sum())} clean_projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    base_sw = make_base_pack("shed-walls", size=S)
    sw_base_bc = base_sw["bc"].copy()
    if cov.sum() > 200:
        med_p = np.median(proj_lin[cov], axis=0)
        # Match exact cool-charcoal tarred boarding hue of base_sw so projected islands never leave a warm/olive blotch!
        tgt_l = np.median(srgb_to_lin(sw_base_bc).reshape(-1, 3), axis=0).astype(np.float32)
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.2)
        p_lin = np.clip(proj_lin * wb[None, None, :], tgt_l[None, None, :] * 0.72, tgt_l[None, None, :] * 1.28)
        # Keep projected chroma neutral-cool (suppress any residual green/olive tint from nearby posts)
        p_lum = (0.2126 * p_lin[..., 0] + 0.7152 * p_lin[..., 1] + 0.0722 * p_lin[..., 2])[..., None]
        tgt_unit = tgt_l / max(float(0.2126 * tgt_l[0] + 0.7152 * tgt_l[1] + 0.0722 * tgt_l[2]), 1e-5)
        p_lin = 0.25 * p_lin + 0.75 * (p_lum * tgt_unit[None, None, :])
        p_srgb = lin_to_srgb(p_lin).astype(np.float32)
        # Preserve crisp horizontal clapboard HF from tileable tarred boarding
        tl = 0.2126 * sw_base_bc[..., 0] + 0.7152 * sw_base_bc[..., 1] + 0.0722 * sw_base_bc[..., 2]
        t_hf = tl / np.maximum(gaussian_filter(tl, sigma=4.0), 0.04)
        p_crisp = np.clip(p_srgb * (0.65 + 0.35 * t_hf[..., None]), 0.02, 0.24).astype(np.float32)
        p_bled = bleed_channels(p_crisp, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / max(float(a.max()), 1e-5), 0.0, 1.0) * 0.55
        sw_mid = np.clip(sw_base_bc * (1.0 - a[..., None]) + p_bled * a[..., None], 0.02, 0.45).astype(np.float32)
    else:
        sw_mid = sw_base_bc

    # Apply calibrated R7 2058 top-half de-light (0.50x lin on East/North walls; 2065 bottom half untouched)
    sw_gain = 1.0 - w_2058_half * 0.45
    sw_out_bc = np.clip(lin_to_srgb(srgb_to_lin(sw_mid) * sw_gain[..., None]), 0.02, 0.55).astype(np.float32)
    print(f"  shed-walls top(2058) med sRGB={np.median(sw_out_bc[:500]):.3f} | bot(2065) med sRGB={np.median(sw_out_bc[524:]):.3f}")
    save_variant("exterior-projected", "shed-walls", True, sw_out_bc, base_sw["nm"], base_sw["rg"], base_sw["ao"], ph_c=1024, ph_n=512, detail=det_by_var.get("shed-walls"))

    # ------------------------------------------------------------------
    # 2. exterior-projected/shed-roof
    # ------------------------------------------------------------------
    print("\n--- 2. R8 exterior-projected/shed-roof (fa06903) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:shed", "shed-roof")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)
    proj_lin, cov = project_oct_cams(pbuf, nbuf, valid, cams, ["2058", "2065", "ext-2068"], role="shed-roof", zbufs=zbufs)
    if cov.sum() > 200:
        cov = binary_erosion(binary_opening(cov, iterations=2), iterations=4)
    print(f"  shed-roof valid={int(valid.sum())} clean_projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    base_sr = make_base_pack("shed-roof", size=S)
    sr_base_bc = base_sr["bc"].copy()
    if cov.sum() > 200:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.46, 0.28, 0.19], dtype=np.float32))
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.2)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.04, 0.36)).astype(np.float32)
        tl = 0.2126 * sr_base_bc[..., 0] + 0.7152 * sr_base_bc[..., 1] + 0.0722 * sr_base_bc[..., 2]
        t_hf = tl / np.maximum(gaussian_filter(tl, sigma=4.0), 0.05)
        p_crisp = np.clip(p_srgb * (0.60 + 0.40 * t_hf[..., None]), 0.03, 0.70).astype(np.float32)
        p_bled = bleed_channels(p_crisp, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / max(float(a.max()), 1e-5), 0.0, 1.0) * 0.50
        sr_mid = np.clip(sr_base_bc * (1.0 - a[..., None]) + p_bled * a[..., None], 0.03, 0.72).astype(np.float32)
    else:
        sr_mid = sr_base_bc

    sr_gain = 1.0 - w_2058_half * 0.50
    sr_out_bc = np.clip(lin_to_srgb(srgb_to_lin(sr_mid) * sr_gain[..., None]), 0.02, 0.72).astype(np.float32)
    print(f"  shed-roof  top(2058) med sRGB={np.median(sr_out_bc[:500]):.3f} | bot(2065) med sRGB={np.median(sr_out_bc[524:]):.3f}")
    save_variant("exterior-projected", "shed-roof", True, sr_out_bc, base_sr["nm"], base_sr["rg"], base_sr["ao"], ph_c=1024, ph_n=512, detail=det_by_var.get("shed-roof"))

    # ------------------------------------------------------------------
    # 3. exterior-projected/drying-shed
    # ------------------------------------------------------------------
    print("\n--- 3. R8 exterior-projected/drying-shed (fa06903) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:drying-shed", "drying-shed")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)
    proj_lin, cov = project_oct_cams(pbuf, nbuf, valid, cams, ["2065", "ext-2068"], role="drying-shed", zbufs=zbufs)
    if cov.sum() > 200:
        cov = binary_erosion(binary_opening(cov, iterations=1), iterations=3)
    print(f"  drying-shed valid={int(valid.sum())} clean_projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    base_ds = make_base_pack("drying-shed", size=S)
    ds_out_bc = base_ds["bc"].copy()
    S2 = S // 2
    # Blend pantile roof (top half) and dark tarred wall (bottom-right) separately so chalk racks (bottom-left) stay razor sharp!
    for label, sub_m, tgt_rgb in [
        ("roof", (np.arange(S)[:, None] < S2) & cov, [0.44, 0.27, 0.18]),
        ("wall", (np.arange(S)[:, None] >= S2) & (np.arange(S)[None, :] >= S2) & cov, [0.14, 0.13, 0.12]),
    ]:
        if sub_m.sum() > 150:
            med_p = np.median(proj_lin[sub_m], axis=0)
            tgt_l = srgb_to_lin(np.array(tgt_rgb, dtype=np.float32))
            wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.2)
            p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.01, 0.65)).astype(np.float32)
            p_bled = bleed_channels(p_srgb, sub_m, iters=14)
            a = gaussian_filter(sub_m.astype(np.float32), sigma=8.0)
            a = np.clip(a / max(float(a.max()), 1e-5), 0.0, 1.0) * 0.50
            # Keep strictly inside its half/quadrant
            q_mask = (np.arange(S)[:, None] < S2) if label == "roof" else ((np.arange(S)[:, None] >= S2) & (np.arange(S)[None, :] >= S2))
            a = np.where(q_mask, a, 0.0)
            ds_out_bc = np.clip(ds_out_bc * (1.0 - a[..., None]) + p_bled * a[..., None], 0.02, 0.92).astype(np.float32)

    print(f"  drying-shed roof med sRGB={np.median(ds_out_bc[:500]):.3f} | racks={np.median(ds_out_bc[524:, :500]):.3f} | walls={np.median(ds_out_bc[524:, 524:]):.3f}")
    save_variant("exterior-projected", "drying-shed", True, ds_out_bc, base_ds["nm"], base_ds["rg"], base_ds["ao"], ph_c=1024, ph_n=512, detail=det_by_var.get("drying-shed"))

    ep = json.loads(ep_p.read_text())
    ep.setdefault("footage_provenance", {})["release8_fa06903_shed_reprojection"] = {
        "method": "Re-projected exterior-projected/{shed-walls, shed-roof, drying-shed} onto fa06903 (+0.88 m ENE site-origin shift + corrected north/east shed openings) from octagon-only exterior cameras (24c17b1: 2058 @ 48mm, 2065 @ 48mm, ext-2068 @ 125.22mm); dynamically masked all shed doors/windows/signs and rejected sail/sky/green-fascia streaks while preserving R7 2058 top-half de-light calibration.",
        "cameras": "blender/bake/cameras_exterior_octagon_only.json (24c17b1)",
    }
    ep_p.write_text(json.dumps(ep, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = ep
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("\nDone R8 shed-walls, shed-roof & drying-shed re-projection!")


if __name__ == "__main__":
    main()
