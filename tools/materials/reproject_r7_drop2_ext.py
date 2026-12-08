#!/usr/bin/env python3
"""Release 7 Drop 2 (52b57af) — Combined single-pass re-projection of exterior-projected/{stage-skirt, thatch-body}
onto 52b57af (Flat-2/Flat-4 doors, Flat-7 weeg brackets, SE gate, upper thatch windows F3/F7), preserving our
calibrated R7 2058 NE upper cone de-light AND R7 2051 SW lower netted-reed lift + green bird-net detail partner.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, binary_opening, gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
CAM_PATH = ROOT / "local/projection/exterior/cameras.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
from reproject_drop2_stage_r6 import (
    extract_ext_prim,
    project_exterior_cams,
    rasterize_ext_uv0,
    sample_tiled_by_uv2,
)
from rework_release6_drive_gears import (
    bleed_channels,
    lin_to_srgb,
    load_glb,
    recolor_wood,
    srgb_to_lin,
    tileable_fbm,
)
from rework_release6_redroom import save_variant


def tile_n(path: Path, mode: str, S: int, nx: int, ny: int) -> np.ndarray:
    im = Image.open(path).convert(mode).resize((max(64, S // nx), max(64, S // ny)), Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.float32) / 255.0
    t = np.tile(a, (ny + 1, nx + 1, 1) if a.ndim == 3 else (ny + 1, nx + 1))
    return t[:S, :S]


def collect_glb_window_boxes(gltf: dict, bin_data: bytes, prefixes: tuple[str, ...]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return `(node_name, pmin_blender, pmax_blender)` for all matching GLB window/door/bracket nodes."""
    nodes = gltf.get("nodes", [])
    parent = {}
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
    out = []
    for idx, n in enumerate(nodes):
        nm = n.get("name", "")
        if not nm.startswith(prefixes) or "mesh" not in n:
            continue
        M = G2B @ node_mat(idx)
        pts = []
        for pr in gltf["meshes"][n["mesh"]]["primitives"]:
            acc = gltf["accessors"][pr["attributes"]["POSITION"]]
            bv = gltf["bufferViews"][acc["bufferView"]]
            off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            v = np.frombuffer(bin_data, dtype=np.float32, count=acc["count"] * 3, offset=off).reshape(-1, 3)
            vh = np.hstack([v, np.ones((len(v), 1))])
            pts.append((M @ vh.T).T[:, :3])
        if pts:
            P = np.vstack(pts)
            out.append((nm, P.min(axis=0), P.max(axis=0)))
    return out


def mask_boxes_3d(pbuf: np.ndarray, valid: np.ndarray, boxes: list[tuple[str, np.ndarray, np.ndarray]], pad_xy: float, pad_z: float) -> np.ndarray:
    m = np.zeros(valid.shape, dtype=bool)
    for _, mn, mx in boxes:
        m |= (
            valid
            & (pbuf[..., 0] >= mn[0] - pad_xy) & (pbuf[..., 0] <= mx[0] + pad_xy)
            & (pbuf[..., 1] >= mn[1] - pad_xy) & (pbuf[..., 1] <= mx[1] + pad_xy)
            & (pbuf[..., 2] >= mn[2] - pad_z) & (pbuf[..., 2] <= mx[2] + pad_z)
        )
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-skirt", action="store_true", help="Re-project only exterior-projected/stage-skirt.")
    args = ap.parse_args()

    gltf, bin_data = load_glb(GLB_PATH)
    cams = json.loads(CAM_PATH.read_text())
    S = 1024
    skirt_boxes = collect_glb_window_boxes(gltf, bin_data, ("obj:window-flat-", "obj:door-flat-", "obj:weeg-bracket-"))
    thatch_boxes = collect_glb_window_boxes(gltf, bin_data, ("obj:window-thatch-",))
    print(f"Loaded {len(skirt_boxes)} skirt opening/bracket boxes & {len(thatch_boxes)} thatch window boxes from {GLB_PATH.name}")

    # ------------------------------------------------------------------
    # 1. exterior-projected/stage-skirt onto cd8199d (d9c17167)
    #    - Skip Flat-0 seam-wrapping wide triangles (u-span > 0.25) so Flat 0
    #      cannot paint ghost vertical post/tailpole shadows across other flats.
    #    - Mask out ALL current GLB stage windows, doors & Flat-7 brackets PLUS
    #      legacy pre-cd8199d window-flat-0 (s=0.64 -> 0.59) and bracket zones so ZERO ghost shadows remain.
    #    - Reject cast shadows & dark foreground silhouettes so clapboards stay clean pale Zaans mint.
    # ------------------------------------------------------------------
    print("--- 1. R8 exterior-projected/stage-skirt (cd8199d) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:weeg", "stage-skirt")
    u_span = uv0[tri, 0].max(axis=1) - uv0[tri, 0].min(axis=1)
    tri_clean = tri[u_span <= 0.25]
    print(f"  stage-skirt tris: total={len(tri)}, non-seam-wrapping={len(tri_clean)}")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri_clean, size=S)
    proj_lin, cov = project_exterior_cams(pbuf, nbuf, valid, cams, ["i2051_f0195", "i2042_f0093"], role="stage-skirt")

    # Mask out ALL current window-flat-*, door-flat-*, weeg-bracket-* footprints (+ generous pad for moved s=0.64->0.59!)
    brk_mask = (
        mask_boxes_3d(pbuf, valid, skirt_boxes, pad_xy=0.45, pad_z=0.25)
        | (valid & (pbuf[..., 0] > 2.85) & (pbuf[..., 1] > 0.85))
        | (valid & (np.hypot(pbuf[..., 0] - 1.30, pbuf[..., 1] - 3.76) < 0.70))  # pre-cd8199d window-flat-0 s=0.64
    )
    cov &= ~brk_mask

    # Reject cast shadows / dark vertical silhouettes / specular glare on mint clapboards
    if cov.sum() > 200:
        p_lum = 0.2126 * proj_lin[..., 0] + 0.7152 * proj_lin[..., 1] + 0.0722 * proj_lin[..., 2]
        med_lum = float(np.median(p_lum[cov]))
        cov &= (p_lum >= 0.84 * med_lum) & (p_lum <= 1.18 * med_lum)
        cov = binary_erosion(binary_opening(cov, iterations=2), iterations=4)
    print(f"  stage-skirt valid={int(valid.sum())} clean_projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    sk_bc = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    sk_nm = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    sk_rg = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    sk_ao = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    base_sk = recolor_wood(sk_bc, "#bdeeb5", contrast=0.90)
    sk_pat = tileable_fbm(S, 20515, [(4.0, 2.0, 0.6), (12.0, 6.0, 0.4)]) * 0.045
    base_sk = np.clip(base_sk * (1.0 + sk_pat[..., None]), 0.05, 0.96).astype(np.float32)

    if cov.sum() > 200:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.742, 0.928, 0.710], dtype=np.float32))
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.4)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.35, 0.96)).astype(np.float32)
        # Keep projected variation subtle & shadow-free around pale Zaans mint target
        p_srgb = np.clip(p_srgb, np.array([0.64, 0.82, 0.61], dtype=np.float32), np.array([0.84, 0.97, 0.80], dtype=np.float32))
        p_bled = bleed_channels(p_srgb, cov, iters=24)
        a = gaussian_filter(cov.astype(np.float32), sigma=12.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.35
        sk_out_bc = np.clip(base_sk * (1.0 - a[..., None]) + p_bled * a[..., None], 0.05, 0.96).astype(np.float32)
    else:
        sk_out_bc = base_sk

    plinth_mask = valid & (pbuf[..., 2] < 7.265)
    if plinth_mask.sum() > 50:
        plinth_col = np.array([0.11, 0.105, 0.10], dtype=np.float32)[None, None, :]
        sk_out_bc[plinth_mask] = plinth_col * (1.0 + 0.08 * sk_pat[plinth_mask, None])

    # Keep full-canvas continuous clapboard base_sk everywhere (no bleed_channels wiping ~valid UV seam strips!)
    sk_out_rg = np.clip(0.58 + 0.14 * sk_rg, 0.48, 0.76).astype(np.float32)
    sk_out_ao = np.clip(0.90 + 0.10 * sk_ao, 0.80, 1.0).astype(np.float32)
    print(f"  stage-skirt final median RGB={np.round(np.median(sk_out_bc.reshape(-1, 3), axis=0), 4)} std={np.round(sk_out_bc.reshape(-1, 3).std(axis=0), 4)}")
    save_variant(
        "exterior-projected", "stage-skirt", True, sk_out_bc, sk_nm, sk_out_rg, sk_out_ao, ph_c=512, ph_n=512,
        detail={"material": "ext-mill-paint", "variant": "skirt-green", "strength": 1.0},
    )

    if args.only_skirt:
        ep_p = ASSETS / "exterior-projected/material.json"
        ep = json.loads(ep_p.read_text())
        ep.setdefault("footage_provenance", {})["release7_793ea4e_stage_skirt"] = {
            "method": "Re-masked exterior-projected/stage-skirt on 793ea4e (ed6a1d08): skipped Flat-0 seam-wrapping wide triangles (u-span>0.25), masked both old & new Flat-7 weeg bracket footprints (obj:weeg-bracket-flat-7-1/2), and rejected cast-shadow/foreground-post pixels so painted pale Zaans mint clapboards are completely ghost-free.",
            "source_glb": "blender/out/mill-grey.glb (793ea4e, ed6a1d08)",
        }
        ep_p.write_text(json.dumps(ep, indent=2) + "\n")
        cat_p = ASSETS / "catalog.json"
        cat = json.loads(cat_p.read_text())
        for i, m in enumerate(cat["materials"]):
            if m["id"] == "exterior-projected":
                cat["materials"][i] = ep
                break
        cat_p.write_text(json.dumps(cat, indent=2) + "\n")
        print("Done R7 793ea4e stage-skirt re-mask!")
        return

    # ------------------------------------------------------------------
    # 2. exterior-projected/thatch-body onto cd8199d (d9c17167):
    #    - Flats 0, 2, 3, 4, 7 thatch windows (0 & 3 moved, 2 added in cd8199d!)
    #    - Dynamic 3D ghost-window exclusion from current GLB + legacy pre-cd8199d zones
    #    - Preserves calibrated R7 2058 NE upper cone de-light + R7 2051 SW lower netted belt lift!
    # ------------------------------------------------------------------
    print("\n--- 2. R8 exterior-projected/thatch-body (cd8199d) ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:thatch", "thatch-body")
    u_span_th = uv0[tri, 0].max(axis=1) - uv0[tri, 0].min(axis=1)
    tri_th = tri[u_span_th <= 0.25]
    print(f"  thatch-body tris: total={len(tri)}, non-seam-wrapping={len(tri_th)}")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri_th, size=S)
    proj_lin, cov = project_exterior_cams(pbuf, nbuf, valid, cams, ["i2051_f0195", "i2042_f0093", "2065", "2058"], role="thatch-body")
    # Exclude ALL current cd8199d thatch windows (flats 0, 2, 3, 4, 7) + generous margin for photo-reprojection offset & old pre-cd8199d flat-0/flat-3 window positions!
    az_deg_th = np.degrees(np.arctan2(pbuf[..., 1], pbuf[..., 0]))
    z_th = pbuf[..., 2]
    th_win_mask = (
        mask_boxes_3d(pbuf, valid, thatch_boxes, pad_xy=0.75, pad_z=0.55)
        | (valid & (az_deg_th >= 45.0) & (az_deg_th <= 95.0) & (z_th >= 9.30) & (z_th <= 12.10))     # Flat 0 old + new
        | (valid & (az_deg_th >= 135.0) & (az_deg_th <= 180.0) & (z_th >= 9.30) & (z_th <= 11.40))   # Flat 2 new
        | (valid & (az_deg_th >= -180.0) & (az_deg_th <= -135.0) & (z_th >= 12.00) & (z_th <= 14.00)) # Flat 3 moved
        | (valid & (az_deg_th >= -135.0) & (az_deg_th <= -85.0) & (z_th >= 9.80) & (z_th <= 12.20))  # Flat 4
        | (valid & (az_deg_th >= 0.0) & (az_deg_th <= 50.0) & (z_th >= 12.00) & (z_th <= 14.00))     # Flat 7
    )
    cov &= ~th_win_mask
    if cov.sum() > 200:
        cov = binary_erosion(binary_opening(cov, iterations=1), iterations=3)
    print(f"  thatch-body valid={int(valid.sum())} clean_projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    net_tile_bc = np.asarray(Image.open(ASSETS / "ext-reed-thatch/netted_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    net_tile_nm = np.asarray(Image.open(ASSETS / "ext-reed-thatch/netted_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    net_bc = tile_n(ASSETS / "ext-reed-thatch/netted_basecolor_1k.png", "RGB", S, 12, 4)
    net_nm = tile_n(ASSETS / "ext-reed-thatch/netted_normal_1k.png", "RGB", S, 12, 4)
    net_rg = tile_n(ASSETS / "ext-reed-thatch/netted_roughness_1k.png", "L", S, 12, 4)
    net_ao = tile_n(ASSETS / "ext-reed-thatch/netted_ao_1k.png", "L", S, 12, 4)
    mos_bc = tile_n(ASSETS / "ext-reed-thatch/mossy_basecolor_1k.png", "RGB", S, 12, 4)
    mos_nm = tile_n(ASSETS / "ext-reed-thatch/mossy_normal_1k.png", "RGB", S, 12, 4)

    # Fill ~valid UV seam strips (Flat 0 seam-wrapping strip u=0..0.125) with smooth analytic z_m & az
    # derived from valid rows/cols so ALL 8 flats have crisp continuous netted-lower + mossy-upper reed thatch!
    valid_cols = valid.any(axis=0)
    valid_rows = valid.any(axis=1)
    z_m = pbuf[..., 2].copy()
    row_z = np.array([float(np.median(z_m[r, valid[r]])) if valid[r].any() else np.nan for r in range(S)], dtype=np.float32)
    ok_r = np.where(~np.isnan(row_z))[0]
    row_z = np.interp(np.arange(S), ok_r, row_z[ok_r]).astype(np.float32)
    z_m = np.where(valid, z_m, row_z[:, None])

    az = np.arctan2(pbuf[..., 1], pbuf[..., 0]).astype(np.float32)
    col_az = np.array([float(np.arctan2(np.median(np.sin(az[valid[:, c], c])), np.median(np.cos(az[valid[:, c], c])))) if valid[:, c].any() else np.nan for c in range(S)], dtype=np.float32)
    ok_c = np.where(~np.isnan(col_az))[0]
    col_unw = np.unwrap(col_az[ok_c])
    col_az_full = np.interp(np.arange(S), ok_c, col_unw).astype(np.float32)
    az = np.where(valid, az, col_az_full[None, :])

    upper_w = np.clip((z_m - 10.0) / 0.9, 0.0, 1.0)
    mos_clean = np.minimum(mos_bc, np.percentile(mos_bc, 90, axis=(0, 1))[None, None, :])
    net_clean = np.minimum(net_bc, np.percentile(net_bc, 92, axis=(0, 1))[None, None, :])
    th_weath = tileable_fbm(S, 20651, [(3.0, 2.0, 0.55), (8.0, 5.0, 0.30), (19.0, 11.0, 0.15)]) * 0.14
    lo_bc = recolor_wood(net_clean, "#5a5c47", contrast=0.96)
    hi_bc = recolor_wood(mos_clean, "#625546", contrast=0.96)
    base_th = np.clip((lo_bc * (1.0 - upper_w[..., None]) + hi_bc * upper_w[..., None]) * (1.0 + th_weath[..., None]), 0.03, 0.78).astype(np.float32)
    th_nm = (net_nm * (1.0 - upper_w[..., None]) + mos_nm * upper_w[..., None]).astype(np.float32)

    if cov.sum() > 300:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.365, 0.345, 0.285], dtype=np.float32))
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.45, 2.6)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.02, 0.72))
        tl = 0.2126 * base_th[..., 0] + 0.7152 * base_th[..., 1] + 0.0722 * base_th[..., 2]
        t_hf = tl / np.maximum(gaussian_filter(tl, sigma=4.0), 0.08)
        p_crisp = np.clip(p_srgb * (0.60 + 0.40 * t_hf[..., None]), 0.02, 0.76).astype(np.float32)
        p_bled = bleed_channels(p_crisp, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.65
        th_mid = np.clip(base_th * (1.0 - a[..., None]) + p_bled * a[..., None], 0.02, 0.78).astype(np.float32)
    else:
        th_mid = base_th

    # Apply calibrated R7 2058 NE upper cone de-light (az +65.5 deg -> 0.36x lin at peak NE upper thatch)
    cos_ne = np.cos(az - math.radians(65.5))
    w_ne = ((np.clip((cos_ne - 0.05) / 0.95, 0.0, 1.0) ** 1.15) * (0.35 + 0.65 * np.clip((z_m - 8.5) / 1.8, 0.0, 1.0))).astype(np.float32)
    w_ne = gaussian_filter(w_ne, sigma=12.0)
    w_ne = np.clip(w_ne / max(float(w_ne.max()), 1e-5), 0.0, 1.0)
    th_delit_lin = srgb_to_lin(th_mid) * (1.0 - 0.64 * w_ne)[..., None]

    # Apply calibrated R7 2051 SW lower netted belt lift + crisp green bird-net UV2 weave!
    # For ~valid Flat-0 seam strip, fall back to tiled net_bc / net_nm so netted lower belt stays crisp everywhere!
    net_uv2 = np.where(valid[..., None], sample_tiled_by_uv2(net_tile_bc, gbuf, scale_u=2.2, scale_v=2.2), net_bc)
    net_nm2 = np.where(valid[..., None], sample_tiled_by_uv2(net_tile_nm, gbuf, scale_u=2.2, scale_v=2.2), net_nm)
    cos_sw = np.cos(az - math.radians(-175.0))
    w_2051_az = np.clip((cos_sw - 0.15) / 0.85, 0.0, 1.0) ** 1.1
    w_lower_net = np.clip((10.8 - z_m) / 1.2, 0.0, 1.0)
    w_2051_lift = (w_2051_az * (0.45 + 0.55 * w_lower_net)).astype(np.float32)
    w_2051_lift = gaussian_filter(w_2051_lift, sigma=10.0)
    w_2051_lift = np.clip(w_2051_lift / max(float(w_2051_lift.max()), 1e-5), 0.0, 1.0)
    w_net_blend = (w_lower_net * (0.45 + 0.45 * w_2051_az)).astype(np.float32)

    net_lin = srgb_to_lin(net_uv2)
    sw_boost = 1.0 + 1.35 * w_2051_lift
    comp_lin = (th_delit_lin * (1.0 - w_net_blend[..., None]) + net_lin * w_net_blend[..., None]) * sw_boost[..., None]
    th_out_bc = np.clip(lin_to_srgb(np.clip(comp_lin, 0.005, 0.88)), 0.02, 0.92).astype(np.float32)
    th_out_nm = (th_nm * (1.0 - w_net_blend[..., None]) + net_nm2 * w_net_blend[..., None]).astype(np.float32)
    th_out_rg = np.clip(0.88 + 0.08 * net_rg, 0.84, 0.97).astype(np.float32)
    th_out_ao = np.clip(0.84 + 0.16 * net_ao, 0.70, 1.0).astype(np.float32)
    print(f"  thatch-body NE(2058) med sRGB={np.median(th_out_bc[valid & (w_ne > 0.5)]):.3f} | SW(2051) med sRGB={np.median(th_out_bc[valid & (w_2051_lift > 0.5)]):.3f}")
    save_variant(
        "exterior-projected", "thatch-body", True, th_out_bc, th_out_nm, th_out_rg, th_out_ao, ph_c=1024, ph_n=512,
        detail={"material": "ext-reed-thatch", "variant": "netted", "strength": 2.2},
    )

    ep_p = ASSETS / "exterior-projected/material.json"
    ep = json.loads(ep_p.read_text())
    ep.setdefault("footage_provenance", {})["release8_cd8199d_reprojection"] = {
        "method": "Release 8 (cd8199d / d9c17167) ghost-window & seam re-mask of exterior-projected/{stage-skirt, thatch-body}: skipped seam-wrapping wide triangles (u-span>0.25), dynamically masked ALL current GLB stage/thatch windows & doors (window-thatch-flat-0/2/3/4/7, window-flat-0/3, door-flat-2/4, weeg-bracket-flat-7-1/2) plus pre-cd8199d moved window footprints (window-thatch-flat-0/3, window-flat-0 s=0.64->0.59), preserving calibrated R7 2058 NE upper cone de-light and R7 2051 SW lower netted belt lift.",
        "source_glb": "blender/out/mill-grey.glb (cd8199d, d9c17167)",
    }
    ep_p.write_text(json.dumps(ep, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = ep
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("Done R8 cd8199d stage-skirt + thatch-body re-projection!")


if __name__ == "__main__":
    main()
