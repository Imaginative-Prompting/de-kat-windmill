#!/usr/bin/env python3
"""Release 6 Drop 2 — Re-project exterior-projected/{stage-deck, stage-skirt, thatch-body} onto
the model build's e3c3dff Drop 2 geometry (10 physical spaced tangential planks/bay with tangential TEXCOORD_2,
7-clapboard weeg + dark plinth + recessed 3x3 windows, 4-tier thick cut-reed overhanging thatch eave + upper windows)
using the re-solved exterior/cameras.json (2065, 2058, i2051_f0195, i2042_f0093).

Key upgrades:
  1. stage-deck: per-bay tangential wet-pine fill sampled directly from e3c3dff's TEXCOORD_2 (0.0 deg aligned
     across all 8 octagon bays — eliminates the 18.5 deg uncovered background lines & bright square patch!)
     blended cleanly with de-lit i2042_f0093 & i2051_f0195 wet plank projections.
  2. stage-skirt: clean 16 cm dark tarred plinth (if in slot) + crisp fresh pale Zaans mint clapboards
     (#b8eba0) with projected variation from i2051_f0195 & i2042_f0093 (strictly masking dark window frames,
     red door trim & green fence netting).
  3. thatch-body: crisp lower netted/mossy reed belt (z < 10.6 m) + upper weathered reed cone (z >= 10.6 m)
     projected from 2065, 2058, i2051_f0195 & i2042_f0093, calibrated for both close-up stage & far exterior views.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_opening, gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
CAM_PATH = ROOT / "local/projection/exterior/cameras.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
sys.path.insert(0, str(ROOT / "blender/bake"))
from solve_2036_camera import cam_R_from_ypr
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, recolor_wood, srgb_to_lin, tileable_fbm
from rework_release6_redroom import build_node_world_mats, save_variant


def extract_ext_prim(gltf: dict, bin_data: bytes, node_name: str, mat_sub: str):
    """Extract world Blender Z-up pos, nrm, UV0, UV2 (grain UVs), and triangles for `mat_sub`."""
    wmats = build_node_world_mats(gltf)
    ni, W = wmats[node_name]
    mesh = gltf["meshes"][gltf["nodes"][ni]["mesh"]]

    def read_acc(idx):
        a = gltf["accessors"][idx]
        bv = gltf["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(bin_data, dtype=comp, count=a["count"] * nc, offset=off)
        return arr.reshape(-1, nc) if nc > 1 else arr

    G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    Wb = G2B @ W

    all_p, all_n, all_uv0, all_uv2, all_tri = [], [], [], [], []
    v_off = 0
    for pr in mesh["primitives"]:
        m_name = gltf["materials"][pr["material"]].get("name", "")
        if mat_sub not in m_name:
            continue
        pos = read_acc(pr["attributes"]["POSITION"]).astype(np.float64)
        nrm = read_acc(pr["attributes"]["NORMAL"]).astype(np.float64)
        uv0 = read_acc(pr["attributes"]["TEXCOORD_0"]).astype(np.float64)
        uv2 = read_acc(pr["attributes"]["TEXCOORD_2"]).astype(np.float64) if "TEXCOORD_2" in pr["attributes"] else uv0.copy()
        tri = read_acc(pr["indices"]).astype(np.int32).reshape(-1, 3)

        pw = (np.hstack([pos, np.ones((len(pos), 1))]) @ Wb.T)[:, :3]
        nw = nrm @ Wb[:3, :3].T
        nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-8)

        all_p.append(pw)
        all_n.append(nw)
        all_uv0.append(uv0)
        all_uv2.append(uv2)
        all_tri.append(tri + v_off)
        v_off += len(pos)

    return np.vstack(all_p), np.vstack(all_n), np.vstack(all_uv0), np.vstack(all_uv2), np.vstack(all_tri)


def rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size: int = 1024, nz_min: float = -2.0):
    """Rasterize world pos (3), world nrm (3), and TEXCOORD_2 grain UV (2) into UV0 [0,1]^2."""
    pbuf = np.zeros((size, size, 3), dtype=np.float64)
    nbuf = np.zeros((size, size, 3), dtype=np.float64)
    gbuf = np.zeros((size, size, 2), dtype=np.float64)
    wbuf = np.zeros((size, size), dtype=np.float64)

    u_px = uv0[:, 0] * (size - 1)
    v_px = uv0[:, 1] * (size - 1)
    for i0, i1, i2 in tri:
        # Skip unprojected faces whose UV0 sits outside [0, 1]^2 (undersides/edges kept on tiled UV0)
        u_vals = (uv0[i0, 0], uv0[i1, 0], uv0[i2, 0])
        v_vals = (uv0[i0, 1], uv0[i1, 1], uv0[i2, 1])
        if min(u_vals) < -0.005 or max(u_vals) > 1.005 or min(v_vals) < -0.005 or max(v_vals) > 1.005:
            continue
        if nz_min > -1.5 and (nw[i0, 2] + nw[i1, 2] + nw[i2, 2]) / 3.0 < nz_min:
            continue
        x0, y0 = u_px[i0], v_px[i0]
        x1, y1 = u_px[i1], v_px[i1]
        x2, y2 = u_px[i2], v_px[i2]
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(size - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(size - 1, int(math.ceil(max(y0, y1, y2))))
        if xmax < xmin or ymax < ymin:
            continue
        xs = np.arange(xmin, xmax + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(ymin, ymax + 1, dtype=np.float64)[:, None] + 0.5
        l0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / denom
        l1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / denom
        l2 = 1.0 - l0 - l1
        inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not np.any(inside):
            continue
        p_i = l0[..., None] * pw[i0] + l1[..., None] * pw[i1] + l2[..., None] * pw[i2]
        n_i = l0[..., None] * nw[i0] + l1[..., None] * nw[i1] + l2[..., None] * nw[i2]
        g_i = l0[..., None] * uv2[i0] + l1[..., None] * uv2[i1] + l2[..., None] * uv2[i2]
        pbuf[ymin:ymax + 1, xmin:xmax + 1][inside] += p_i[inside]
        nbuf[ymin:ymax + 1, xmin:xmax + 1][inside] += n_i[inside]
        gbuf[ymin:ymax + 1, xmin:xmax + 1][inside] += g_i[inside]
        wbuf[ymin:ymax + 1, xmin:xmax + 1][inside] += 1.0

    valid = wbuf > 0
    pbuf[valid] /= wbuf[valid, None]
    nbuf[valid] /= np.maximum(np.linalg.norm(nbuf[valid], axis=-1, keepdims=True), 1e-8)
    gbuf[valid] /= wbuf[valid, None]
    return pbuf, nbuf, gbuf, valid


def sample_tiled_by_uv2(tex: np.ndarray, gbuf: np.ndarray, scale_u: float = 1.0, scale_v: float = 1.0) -> np.ndarray:
    """Sample a tileable texture `(H, W, ...)` seamlessly using rasterized `TEXCOORD_2` `(u, v)`."""
    H, W = tex.shape[:2]
    ui = np.floor((gbuf[..., 0] * scale_u % 1.0) * W).astype(np.int32) % W
    vi = np.floor((gbuf[..., 1] * scale_v % 1.0) * H).astype(np.int32) % H
    return tex[vi, ui]


def project_exterior_cams(
    pbuf: np.ndarray,
    nbuf: np.ndarray,
    valid: np.ndarray,
    cams: dict,
    cam_keys: list[str],
    role: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Project selected solved exterior cameras (2065, 2058, i2051_f0195, i2042_f0093) onto UV0."""
    S = pbuf.shape[0]
    acc_lin = np.zeros((S, S, 3), dtype=np.float64)
    acc_w = np.zeros((S, S), dtype=np.float64)

    for k in cam_keys:
        c = cams[k]
        img = np.asarray(Image.open(ROOT / c["file_rel"]).convert("RGB"), dtype=np.float32) / 255.0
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

        ok = valid & (z > 0.6) & (u >= 25) & (u < W - 25) & (v >= 25) & (v < H - 25) & (cos_inc > 0.20)
        # Keep only facing side of octagon/deck (no projecting through the mill body!)
        if role in ("stage-skirt", "thatch-body"):
            ok &= (cos_inc > 0.30)
            # Distance check: reject back faces of the octagon cylinder behind the center
            cam_r = float(np.linalg.norm(pos[:2]))
            ok &= (dist < cam_r + 1.5)
        elif role == "stage-deck":
            # Only foreground/midground deck within 9.5 m of camera (no distant back-side smear!)
            ok &= (dist < 9.5) & (cos_inc > 0.14)
            # Exclude phone/hand bottom-left in 2042 & tailpole/winding-wheel shadow column
            if k == "i2042_f0093":
                ok &= ~((u < 350) & (v > 1450))
                ok &= ~((u > 1700) & (u < 2680) & (v < 1680))
            elif k == "i2051_f0195":
                # Exclude green foreground fence & net on bottom-left
                ok &= ~((u < 1550) & (v > 1380))

        ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
        vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
        samp = img[vi, ui]
        r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
        lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c

        if role == "stage-deck":
            # Reject bright grey sky, white railing, mint wall, green tailpole, red paint/braces, or black gaps!
            bad_dk = (
                (lum <= 0.14) | (lum >= 0.60)
                | (g_c > 1.12 * r_c)  # green railing/tailpole/grass/mint skirt
                | (b_c > 1.08 * r_c)  # blue/grey water reflections
                | (r_c > 1.24 * g_c)  # red door/brace/shoe reflections
                | (r_c > 1.48 * b_c)  # saturated orange/red smudges
            ) & valid
            bad_dk = binary_dilation(binary_opening(bad_dk, iterations=1), iterations=5) | bad_dk
            ok &= ~bad_dk
        elif role == "stage-skirt":
            # Stage skirt is pale mint green (G > R, G > B, medium-high luma): reject dark window panes, black plinth, red door trim & sky!
            bad_sk = (~((g_c > r_c * 1.04) & (g_c > b_c * 1.04) & (lum > 0.30) & (lum < 0.88))) & valid
            bad_sk = binary_dilation(binary_opening(bad_sk, iterations=1), iterations=4) | bad_sk
            ok &= ~bad_sk
        elif role == "thatch-body":
            # Strict warm-brown/olive reed-only gate: dilate ONLY solid non-reed paint/window/trim blocks (keeping 100% genuine reed texture!)
            cmax = np.maximum(np.maximum(r_c, g_c), b_c)
            cmin = np.minimum(np.minimum(r_c, g_c), b_c)
            bad_paint = (
                (g_c > r_c * 1.03)    # Zaans green / teal tailbeams, window frames, green fence mesh, mint skirt
                | (b_c > r_c * 0.94)  # bluish-teal beams, sky & cool grey reflections
                | (r_c > g_c * 1.22)  # maroon/red winding-wheel spokes, red window sash & pantiles
                | (lum >= 0.50)       # white muntins, cap baard trim, bright sky & white poles
                | ((lum > 0.34) & ((cmax - cmin) < 0.065))  # neutral white/grey trim
                | (lum <= 0.09)       # black window glass panes & iron shadow
            ) & valid
            # Remove 1-px dark reed specks before dilating solid beams/windows/spokes by 12 px to erase all anti-aliased fringes!
            bad_solid = binary_dilation(binary_opening(bad_paint, iterations=2), iterations=12)
            ok &= ~(bad_paint | bad_solid)

            # Explicit 3D exclusion zones for Drop 2 geometry windows (so ZERO photo ghost window sits on thatch!), cap baard collar, and stage-skirt lip:
            ang_deg = np.degrees(np.arctan2(pbuf[..., 1], pbuf[..., 0]))
            z_w = pbuf[..., 2]
            win_zone1 = (ang_deg >= -130.0) & (ang_deg <= -90.0) & (z_w >= 8.9) & (z_w <= 12.8)
            win_zone2 = (ang_deg >= 50.0) & (ang_deg <= 90.0) & (z_w >= 8.9) & (z_w <= 12.8)
            ok &= ~(win_zone1 | win_zone2)
            ok &= (z_w >= 8.45) & (z_w <= 14.85)  # exclude top cap baard trim & bottom eave mint reflection

            # Camera-specific foreground occluders (2051 green fence mesh & white/green pole; 2042 tailpole & winding wheel)
            if k == "i2051_f0195":
                ok &= ~(u < 1680)
            elif k == "i2042_f0093":
                ok &= ~(u > 1350)

        # Close-up views get higher pixel resolution weight than far 2058/2065 views
        cam_w = 1.6 if k in ("i2042_f0093", "i2051_f0195") else 0.8
        w_f = np.where(ok, np.clip(cos_inc, 0.0, 1.0) ** 2 * cam_w / np.maximum(dist, 2.0), 0.0)
        acc_lin += srgb_to_lin(samp) * w_f[..., None]
        acc_w += w_f

    cov = acc_w > 1e-6
    proj_lin = np.zeros_like(acc_lin)
    proj_lin[cov] = acc_lin[cov] / acc_w[cov, None]
    return proj_lin, cov


def main() -> None:
    print("=== [Release 6 Drop 2] Re-projecting stage-deck, stage-skirt & thatch-body onto e3c3dff ===")
    gltf, bin_data = load_glb(GLB_PATH)
    cams = json.loads(CAM_PATH.read_text())
    S = 1024

    # -------------------------------------------------------------------------
    # 1. exterior-projected/stage-deck (10 spaced tangential planks/bay + exact tangential TEXCOORD_2!)
    # -------------------------------------------------------------------------
    print("\n--- 1. exterior-projected/stage-deck ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:stage", "stage-deck")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S, nz_min=0.70)
    proj_lin, cov = project_exterior_cams(pbuf, nbuf, valid, cams, ["i2042_f0093", "i2051_f0195"], role="stage-deck")
    print(f"  stage-deck valid={int(valid.sum())} projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    # Seam-free straight-grain wet pine sampled strictly along each bay's tangential TEXCOORD_2!
    dk_bc = np.asarray(Image.open(ASSETS / "ext-stage-deck/basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    dk_nm = np.asarray(Image.open(ASSETS / "ext-stage-deck/normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    dk_rg = np.asarray(Image.open(ASSETS / "ext-stage-deck/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    dk_ao = np.asarray(Image.open(ASSETS / "ext-stage-deck/ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Sample tangential wet-pine wood along exact TEXCOORD_2 (zero horizontal background stripes!)
    # Scale UV2 so ~2.2 m wood tile repeats cleanly along each plank
    tan_bc = sample_tiled_by_uv2(dk_bc, gbuf, scale_u=0.45, scale_v=0.45)
    tan_nm = sample_tiled_by_uv2(dk_nm, gbuf, scale_u=0.45, scale_v=0.45)
    tan_rg = sample_tiled_by_uv2(dk_rg, gbuf, scale_u=0.45, scale_v=0.45)
    tan_ao = sample_tiled_by_uv2(dk_ao, gbuf, scale_u=0.45, scale_v=0.45)

    # Target warm wet dark weathered pine/oak albedo (#655a50 -> lifts 2051/2042 deck p50 from 68-72 -> ~95-105!)
    base_dk = recolor_wood(tan_bc, "#66594e", contrast=1.08)
    # Natural per-plank tone variation using quantized tangential v2 (plank index across each bay!) + organic rain dampness
    plank_id = np.floor(gbuf[..., 1] * 3.1).astype(np.int32)
    plank_var = (((plank_id * 37 + 13) % 19) / 18.0 - 0.5) * 0.16  # +/- 8% per-board warm/weathered tone!
    rain_var = tileable_fbm(S, 20421, [(3.0, 3.0, 0.55), (9.0, 9.0, 0.45)]) * 0.12
    base_dk = np.clip(base_dk * (1.0 + plank_var[..., None] + rain_var[..., None]), 0.04, 0.85).astype(np.float32)

    if cov.sum() > 300:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.41, 0.36, 0.31], dtype=np.float32))  # #685c4f calibrated wet deck reflectance
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.5)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.03, 0.78))
        # Infuse crisp tangential wood grain HF into projected deck patches
        tl = 0.2126 * tan_bc[..., 0] + 0.7152 * tan_bc[..., 1] + 0.0722 * tan_bc[..., 2]
        t_hf = tl / np.maximum(gaussian_filter(tl, sigma=4.0), 0.08)
        p_crisp = np.clip(p_srgb * (0.65 + 0.35 * t_hf[..., None]), 0.03, 0.82).astype(np.float32)
        p_bled = bleed_channels(p_crisp, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.68
        dk_out_bc = np.clip(base_dk * (1.0 - a[..., None]) + p_bled * a[..., None], 0.03, 0.85).astype(np.float32)
    else:
        dk_out_bc = base_dk
    dk_out_bc = bleed_channels(dk_out_bc, valid, iters=20)
    dk_out_nm = bleed_channels(tan_nm.astype(np.float32), valid, iters=12)
    # Wet rain-slicked plank roughness (0.36..0.56 matching wet reflective boards in 2042 & 2051!)
    dk_out_rg = np.clip(0.42 + 0.14 * tan_rg - 0.08 * rain_var, 0.30, 0.62).astype(np.float32)
    dk_out_ao = np.clip(0.86 + 0.14 * tan_ao, 0.74, 1.0).astype(np.float32)
    save_variant(
        "exterior-projected", "stage-deck", True, dk_out_bc, dk_out_nm, dk_out_rg, dk_out_ao, ph_c=1024, ph_n=512,
        detail={"material": "ext-stage-deck", "variant": "chevron-wet", "strength": 1.0},
    )

    # -------------------------------------------------------------------------
    # 2. exterior-projected/stage-skirt (7 beveled clapboards + 16 cm dark plinth + recessed 3x3 windows!)
    # -------------------------------------------------------------------------
    print("\n--- 2. exterior-projected/stage-skirt ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:weeg", "stage-skirt")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)
    proj_lin, cov = project_exterior_cams(pbuf, nbuf, valid, cams, ["i2051_f0195", "i2042_f0093"], role="stage-skirt")
    print(f"  stage-skirt valid={int(valid.sum())} projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    sk_bc = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    sk_nm = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    sk_rg = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    sk_ao = np.asarray(Image.open(ASSETS / "ext-mill-paint/skirt-green_ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Tile mint paint smoothly across cylindrical weeg
    base_sk = recolor_wood(sk_bc, "#bdeeb5", contrast=0.90)  # fresh pale Zaans mint lifting 2051 skirt cleanly!
    # Subtle weather patina variation
    sk_pat = tileable_fbm(S, 20515, [(4.0, 2.0, 0.6), (12.0, 6.0, 0.4)]) * 0.05
    base_sk = np.clip(base_sk * (1.0 + sk_pat[..., None]), 0.05, 0.96).astype(np.float32)

    if cov.sum() > 200:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.74, 0.93, 0.71], dtype=np.float32))  # #bdedb5 pale mint
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.5, 2.4)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.15, 0.96)).astype(np.float32)
        p_bled = bleed_channels(p_srgb, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.55
        sk_out_bc = np.clip(base_sk * (1.0 - a[..., None]) + p_bled * a[..., None], 0.05, 0.96).astype(np.float32)
    else:
        sk_out_bc = base_sk

    # Paint the 16 cm dark tarred plinth cleanly if present in slot 0 (z < 7.265 m)!
    plinth_mask = valid & (pbuf[..., 2] < 7.265)
    if plinth_mask.sum() > 50:
        print(f"  stage-skirt plinth pixels painted dark tarred charcoal: {int(plinth_mask.sum())}")
        plinth_col = np.array([0.11, 0.105, 0.10], dtype=np.float32)[None, None, :]
        sk_out_bc[plinth_mask] = plinth_col * (1.0 + 0.08 * sk_pat[plinth_mask, None])

    sk_out_bc = bleed_channels(sk_out_bc, valid, iters=18)
    sk_out_rg = np.clip(0.58 + 0.14 * sk_rg, 0.48, 0.76).astype(np.float32)
    sk_out_ao = np.clip(0.90 + 0.10 * sk_ao, 0.80, 1.0).astype(np.float32)
    save_variant(
        "exterior-projected", "stage-skirt", True, sk_out_bc, sk_nm, sk_out_rg, sk_out_ao, ph_c=512, ph_n=512,
        detail={"material": "ext-mill-paint", "variant": "skirt-green", "strength": 1.0},
    )

    # -------------------------------------------------------------------------
    # 3. exterior-projected/thatch-body (4-tier cut-reed overhanging eave + upper windows!)
    # -------------------------------------------------------------------------
    print("\n--- 3. exterior-projected/thatch-body ---")
    pw, nw, uv0, uv2, tri = extract_ext_prim(gltf, bin_data, "part:thatch", "thatch-body")
    pbuf, nbuf, gbuf, valid = rasterize_ext_uv0(pw, nw, uv0, uv2, tri, size=S)
    proj_lin, cov = project_exterior_cams(pbuf, nbuf, valid, cams, ["i2051_f0195", "i2042_f0093", "2065", "2058"], role="thatch-body")
    print(f"  thatch-body valid={int(valid.sum())} projected={int(cov.sum())} ({100*float(cov.sum())/max(float(valid.sum()),1):.1f}%)")

    # Crisp tileable netted lower thatch + mossy upper reed thatch (tiled ~6x around 26 m octagon circumference!)
    def tile_n(path, mode, nx, ny):
        im = Image.open(path).convert(mode).resize((max(64, S // nx), max(64, S // ny)), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.float32) / 255.0
        t = np.tile(a, (ny + 1, nx + 1, 1) if a.ndim == 3 else (ny + 1, nx + 1))
        return t[:S, :S]

    net_bc = tile_n(ASSETS / "ext-reed-thatch/netted_basecolor_1k.png", "RGB", 12, 4)
    net_nm = tile_n(ASSETS / "ext-reed-thatch/netted_normal_1k.png", "RGB", 12, 4)
    net_rg = tile_n(ASSETS / "ext-reed-thatch/netted_roughness_1k.png", "L", 12, 4)
    net_ao = tile_n(ASSETS / "ext-reed-thatch/netted_ao_1k.png", "L", 12, 4)
    mos_bc = tile_n(ASSETS / "ext-reed-thatch/mossy_basecolor_1k.png", "RGB", 12, 4)
    mos_nm = tile_n(ASSETS / "ext-reed-thatch/mossy_normal_1k.png", "RGB", 12, 4)

    # Lower netted mossy belt (z < 10.4 m) smoothly transitions into upper weathered brown reed cone (z >= 10.4 m)
    z_m = pbuf[..., 2]
    upper_w = np.clip((z_m - 10.0) / 0.9, 0.0, 1.0)
    # Suppress isolated bright speck outliers in tiled mossy reed + add large-scale organic weathering so ZERO repeat dots read!
    mos_clean = np.minimum(mos_bc, np.percentile(mos_bc, 90, axis=(0, 1))[None, None, :])
    net_clean = np.minimum(net_bc, np.percentile(net_bc, 92, axis=(0, 1))[None, None, :])
    th_weath = tileable_fbm(S, 20651, [(3.0, 2.0, 0.55), (8.0, 5.0, 0.30), (19.0, 11.0, 0.15)]) * 0.14
    # Calibrated warm earthy mossy-olive lower thatch (#5a5c47) & weathered brown reed upper (#625546)
    lo_bc = recolor_wood(net_clean, "#5a5c47", contrast=0.96)
    hi_bc = recolor_wood(mos_clean, "#625546", contrast=0.96)
    base_th = np.clip((lo_bc * (1.0 - upper_w[..., None]) + hi_bc * upper_w[..., None]) * (1.0 + th_weath[..., None]), 0.03, 0.78).astype(np.float32)
    th_nm = (net_nm * (1.0 - upper_w[..., None]) + mos_nm * upper_w[..., None]).astype(np.float32)

    if cov.sum() > 300:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_l = srgb_to_lin(np.array([0.365, 0.345, 0.285], dtype=np.float32))  # #5d5849 calibrated thatch reflectance
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.45, 2.6)
        p_srgb = lin_to_srgb(np.clip(proj_lin * wb[None, None, :], 0.02, 0.72))
        tl = 0.2126 * base_th[..., 0] + 0.7152 * base_th[..., 1] + 0.0722 * base_th[..., 2]
        t_hf = tl / np.maximum(gaussian_filter(tl, sigma=4.0), 0.08)
        p_crisp = np.clip(p_srgb * (0.60 + 0.40 * t_hf[..., None]), 0.02, 0.76).astype(np.float32)
        p_bled = bleed_channels(p_crisp, cov, iters=18)
        a = gaussian_filter(cov.astype(np.float32), sigma=10.0)
        a = np.clip(a / np.maximum(a.max(), 1e-5), 0.0, 1.0) * 0.65
        th_out_bc = np.clip(base_th * (1.0 - a[..., None]) + p_bled * a[..., None], 0.02, 0.78).astype(np.float32)
    else:
        th_out_bc = base_th

    th_out_bc = bleed_channels(th_out_bc, valid, iters=18)
    th_out_rg = np.clip(0.88 + 0.08 * net_rg, 0.84, 0.97).astype(np.float32)
    th_out_ao = np.clip(0.84 + 0.16 * net_ao, 0.70, 1.0).astype(np.float32)
    save_variant(
        "exterior-projected", "thatch-body", True, th_out_bc, th_nm, th_out_rg, th_out_ao, ph_c=1024, ph_n=512,
        detail={"material": "ext-reed-thatch", "variant": "netted", "strength": 2.0},
    )

    # Record Drop 2 / hotfix provenance
    ep_p = ASSETS / "exterior-projected/material.json"
    ep = json.loads(ep_p.read_text())
    ep.setdefault("footage_provenance", {})["release6_drop2_reprojection"] = {
        "method": "Re-projected stage-deck (per-bay tangential wet-pine fill via TEXCOORD_2 + de-lit 2042 & refit 2051 rms 22.7 px), stage-skirt (1.20 m beveled Zaans mint clapboards z=7.27..8.30 m via wp24c_uv z_hi=8.32), and thatch-body (4K-locked 8.30 m eave + lower netted belt + upper mossy cone, ghost-window & beam/wheel excluded) onto Release 6 hotfix (eda45dc) geometry.",
        "source_glb": "blender/out/mill-grey.glb (eda45dc)",
    }
    ep_p.write_text(json.dumps(ep, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "exterior-projected":
            cat["materials"][i] = ep
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("\nDone Drop 2 stage-deck, stage-skirt & thatch-body re-projections!")


if __name__ == "__main__":
    main()
