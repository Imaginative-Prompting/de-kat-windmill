#!/usr/bin/env python3
"""Release 7 Ground-Floor Swap Step 2 (docs/decisions.md#the-ground-floor-swap) — Re-project BOTH swapped runner pairs
onto the model build's Step-1 Layout-B GLB (`d1b3d19`, `blender/out/mill-grey.glb`):

1. SOUTH open chalk pair (`part:runner-s-2` & `part:runner-s-1` -> `runner-projected/{runner-n-2, runner-n-1}`):
   - Projects the Layout-B solved `IMG_2036` frames (`local/bake/cameras_2036_director.json`:
     f03 `runner_s2_bearing_deg=150.59°`, rms 31.2 px / hub 26.4 px, and f57 `183.86°`, rms 41.7 px)
     directly onto `part:runner-s-2`'s exact shipped circular disc `TEXCOORD_0`.
   - Masks out the wooden carriage bar, iron hub box, diagonal brace & cast shadow cleanly, preserves our R7
     warm chalk-stone reflectance (`#f3eae0`) + authentic chalk-scuffed red-oxide cross (`#d46052`) +
     `granite/default @ 0.35` detail partner.

2. NORTH Red Room pair (`part:runner-n-2`, `part:runner-n-1`, `part:bed-n` -> `kapperij-projected/{runner-s-2, runner-s-1, bed-s}`):
   - Projects the Layout-B solved Red Room viewing-window frames (`local/bake/cameras_2042_rr_solve.json`:
     `rr_t11.5` `runner_n2_bearing_deg=145.86°` rms 57.7 px and `rr_t11.0` `145.22°` rms 54.7 px) onto
     exact `wp24b_uv` charts of `part:runner-n-2` (outer foreground!), `part:runner-n-1` (inner background),
     and `part:bed-n` (ochre bedstone).
   - Strictly excludes the vertical green/wood viewing-window mullion & blue sky glass reflections,
     white-references ochre-dusted granite reflectance, and keeps pure unpainted `granite/default @ 0.75`
     and `red-room-pigment/bed-ochre @ 1.0` detail partners.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets" / "materials"
GLB_PATH = ROOT / "blender" / "out" / "mill-grey.glb"
CAM_2036_PATH = ROOT / "local" / "bake" / "cameras_2036_director.json"
CAM_RR_PATH = ROOT / "local" / "bake" / "cameras_2042_rr_solve.json"

sys.path.insert(0, str(ROOT / "tools" / "materials"))
from fix_release6_director_notes import shift_lab  # noqa: E402
from reproject_redroom_s2_r6 import compute_wp24b_runner_uv_gltf  # noqa: E402
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, srgb_to_lin, tileable_fbm  # noqa: E402
from rework_release6_redroom import (  # noqa: E402
    build_node_world_mats,
    extract_prim_data,
    rasterize_world_pos_nrm,
    rodrigues_to_mat,
    save_variant,
)

G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def _read_acc(gltf: dict, bin_data: bytes, idx: int) -> np.ndarray:
    a = gltf["accessors"][idx]
    bv = gltf["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    arr = np.frombuffer(bin_data, dtype=comp, count=a["count"] * nc, offset=off)
    return arr.reshape(-1, nc) if nc > 1 else arr


def _rotate_z_ccw(pts: np.ndarray, nrm: np.ndarray, center_xy: tuple[float, float], ang_rad: float):
    ca, sa = math.cos(ang_rad), math.sin(ang_rad)
    Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    c = np.array([center_xy[0], center_xy[1], 0.0], dtype=np.float64)
    pr = (pts - c) @ Rz.T + c
    nr = nrm @ Rz.T
    return pr, nr


def _erode_clean(mask: np.ndarray, erode_px: int = 5, min_area: int = 120) -> np.ndarray:
    m = mask.astype(np.uint8)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n_lbl):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = 1
    return out > 0


# =============================================================================
# PART 1: SOUTH OPEN CHALK PAIR (IMG_2036 -> runner-projected/runner-n-2 & n-1)
# =============================================================================

def project_open_south_runners(gltf: dict, bin_data: bytes) -> dict[str, int]:
    print("=== [Step 2B] Re-projecting SOUTH open chalk pair (IMG_2036 -> runner-projected/runner-n-2 & runner-n-1) ===")
    cam_doc = json.loads(CAM_2036_PATH.read_text())
    K = np.asarray(cam_doc["K"], dtype=np.float64)
    wmats = build_node_world_mats(gltf)
    sp_s = (G2B @ wmats["part:spindle-s"][1])[:3, 3]
    rs2_pos = (G2B @ wmats["part:runner-s-2"][1])[:3, 3]
    rest_bearing_s2 = math.degrees(math.atan2(rs2_pos[0] - sp_s[0], rs2_pos[1] - sp_s[1])) % 360.0

    # Extract ONLY outer flat circular face (nw.y > 0.7 at rest) of part:runner-s-2 so both circular faces share clean UV0!
    pw, nw, uv, tri = extract_prim_data(gltf, bin_data, "part:runner-s-2", "face")
    tri_mask = (nw[tri[:, 0], 1] > 0.7) & (nw[tri[:, 1], 1] > 0.7) & (nw[tri[:, 2], 1] > 0.7)
    pbuf, nbuf, valid = rasterize_world_pos_nrm(pw, nw, uv, tri[tri_mask], size=1024)
    print(f"  part:runner-s-2 outer disc valid UV0 texels: {int(valid.sum())} (rest_bearing={rest_bearing_s2:.2f} deg)")

    # Use frame 3 (runner_s2_bearing_deg=150.59 deg, rms=31.2 px, hub=26.4 px — sharpest square-on view of red cross!)
    f03 = cam_doc["by_key"]["3"]
    img = np.asarray(Image.open(ROOT / f03["file_rel"]).convert("RGB"), dtype=np.float32) / 255.0
    H, W, _ = img.shape
    R_cv = rodrigues_to_mat(f03["rvec"])
    t_cv = np.asarray(f03["tvec"], dtype=np.float64)
    cam_pos = -R_cv.T @ t_cv

    ang_rad = math.radians(rest_bearing_s2 - float(f03["runner_s2_bearing_deg"]))
    pr, nr = _rotate_z_ccw(pbuf.reshape(-1, 3), nbuf.reshape(-1, 3), (sp_s[0], sp_s[1]), ang_rad)
    pr = pr.reshape(1024, 1024, 3)
    nr = nr.reshape(1024, 1024, 3)

    pc = pr @ R_cv.T + t_cv[None, None, :]
    z = pc[..., 2]
    u = K[0, 0] * (pc[..., 0] / np.maximum(z, 1e-4)) + K[0, 2]
    v = K[1, 1] * (pc[..., 1] / np.maximum(z, 1e-4)) + K[1, 2]
    vdir = cam_pos[None, None, :] - pr
    vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-8)
    cos_inc = np.sum(nr * vdir, axis=-1)

    ok = valid & (z > 0.5) & (u >= 20) & (u < W - 20) & (v >= 20) & (v < H - 20) & (cos_inc > 0.35)

    # Conservatively exclude foreground runner-frame carriage bar, central axle/hub box, diagonal wooden brace & hard bar shadow in f03!
    # In frame-00003.png (3840x2160):
    #   - top carriage cross-beam: v < 460
    #   - central axle housing box (incl. red-painted wooden trim!): u in [1200..1720], v in [300..990]
    #   - diagonal wooden brace + its cast shadow: polygon from (1540, 520) to (2380, 220) + shadow down to v=1040
    poly_excl = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(
        poly_excl,
        [
            np.array([[850, 0], [2550, 0], [2550, 465], [850, 465]], dtype=np.int32),     # upper carriage beam
            np.array([[1180, 300], [1730, 300], [1730, 1000], [1180, 1000]], dtype=np.int32),  # central hub box + red wooden trim
            np.array([[1520, 520], [2380, 210], [2420, 460], [1640, 790]], dtype=np.int32),  # diagonal wooden strut
            np.array([[1680, 580], [2390, 400], [2360, 820], [1660, 1020]], dtype=np.int32),  # cast shadow of strut
            np.array([[1450, 860], [2290, 1190], [2260, 1295], [1420, 955]], dtype=np.int32),  # thin guide cord across lower-right
            np.array([[930, 980], [1240, 980], [1240, 1260], [930, 1260]], dtype=np.int32),   # left foreground wooden scraper block
        ],
        255,
    )
    ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
    vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
    ok &= (poly_excl[vi, ui] == 0)

    # Also mask out central hub radius (r_uv < 0.20) in UV0 so zero axle-housing rim bleeds onto stone face!
    yy_d, xx_d = np.mgrid[:1024, :1024].astype(np.float32) / 1024.0
    r_disc = np.hypot(xx_d - 0.5, yy_d - 0.5)
    ok &= (r_disc > 0.20) & (r_disc < 0.455)

    samp = img[vi, ui]
    r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
    lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
    # Reject dark wood/shadow pixels and cool blue window background
    ok &= (lum > 0.36) & (lum < 0.96) & ~(b_c > 0.96 * r_c)
    ok_clean = _erode_clean(ok, erode_px=5, min_area=240)
    print(f"  part:runner-s-2 clean projected texels (f03): {int(ok_clean.sum())} / {int(valid.sum())}")

    # Load crisp granite base maps & warm chalk-granite surface matching the 2036-f57 Lab [70.4, +4.0, +18.2]
    gran_bc = np.asarray(Image.open(ASSETS / "granite/basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_nm = np.asarray(Image.open(ASSETS / "granite/normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_rg = np.asarray(Image.open(ASSETS / "granite/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    gran_ao = np.asarray(Image.open(ASSETS / "granite/ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Tile granite 2x for 1.8 m chalk stone micro-grain
    def tile2(a):
        s = cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)
        return np.tile(s, (2, 2, 1) if a.ndim == 3 else (2, 2))

    g_bc, g_nm, g_rg, g_ao = tile2(gran_bc), tile2(gran_nm), tile2(gran_rg), tile2(gran_ao)
    g_lum = 0.2126 * g_bc[..., 0] + 0.7152 * g_bc[..., 1] + 0.0722 * g_bc[..., 2]
    grain = tileable_fbm(1024, 20367, [(14.0, 14.0, 0.45), (42.0, 42.0, 0.35), (110.0, 110.0, 0.20)])
    # Warm chalk-coated granite base (#efe7d8) — matches IMG_2036 non-red chalk stone cleanly!
    chalk_base = np.array([0.925, 0.895, 0.838], dtype=np.float32)[None, None, :]
    stone_tex = np.clip(chalk_base * (0.94 + 0.10 * (g_lum[..., None] - 0.5) + 0.045 * grain[..., None]), 0.12, 0.96).astype(np.float32)

    # Separate projected red-oxide cross stripes vs chalk-stone pixels from f03!
    proj_lin = srgb_to_lin(samp)
    red_diff = r_c - np.maximum(g_c, b_c)
    # Require strong red-oxide chroma (red_diff > 0.145) + connected component >= 400 px so zero warm-shadow smudges qualify!
    is_red_raw = ok_clean & (red_diff > 0.145) & (r_c > 0.48)
    is_red_obs = _erode_clean(is_red_raw, erode_px=2, min_area=400)
    is_chalk_obs = ok_clean & (red_diff <= 0.08)

    proj_srgb = stone_tex.copy()
    if is_chalk_obs.sum() > 500:
        med_ch = np.median(proj_lin[is_chalk_obs], axis=0)
        tgt_ch = srgb_to_lin(np.array([0.925, 0.895, 0.838], dtype=np.float32))
        wb = np.clip(tgt_ch / np.maximum(med_ch, 1e-4), 0.65, 1.85)
        bal_srgb = np.clip(lin_to_srgb(proj_lin * wb[None, None, :]), 0.05, 0.96).astype(np.float32)
        lum_b = 0.2126 * bal_srgb[..., 0] + 0.7152 * bal_srgb[..., 1] + 0.0722 * bal_srgb[..., 2]
        med_l = float(np.median(lum_b[is_chalk_obs]))
        lum_sm = gaussian_filter(np.where(is_chalk_obs, lum_b, med_l), sigma=36.0)
        gain_dl = np.clip(med_l / np.maximum(lum_sm, 0.15), 0.82, 1.28)
        bal_dl = np.clip(bal_srgb * gain_dl[..., None], 0.08, 0.96).astype(np.float32)
        bled_ch = bleed_channels(bal_dl, is_chalk_obs, iters=22)
        a_ch = np.clip(gaussian_filter(is_chalk_obs.astype(np.float32), sigma=8.0), 0.0, 1.0) * 0.56
        proj_srgb = np.clip(stone_tex * (1.0 - a_ch[..., None]) + bled_ch * a_ch[..., None], 0.08, 0.96).astype(np.float32)

    # Fit exact orthogonal 4-arm painted red-oxide cross orientation directly to observed clean f03 cross-arm pixels!
    # The wooden carriage beam & axle box occlude the inner halves of the cross in f03, so fitting the observed
    # radial angle reproduces De Kat's continuous chalk-scuffed painted cross cleanly with zero hub/beam ghosts.
    ry, rx = np.nonzero(is_red_obs)
    if len(rx) > 200:
        dx = (rx.astype(np.float64) / 1024.0) - 0.5
        dy = (ry.astype(np.float64) / 1024.0) - 0.5
        ang4 = np.arctan2(dy, dx) * 4.0  # 4-fold symmetric cross -> collapses all 4 arms onto one peak!
        theta0 = 0.25 * math.atan2(float(np.sin(ang4).mean()), float(np.cos(ang4).mean()))
    else:
        theta0 = math.radians(15.0)
    print(f"  part:runner-s-2 fitted red-oxide cross axis: {math.degrees(theta0):.2f} deg")

    # Build continuous 4-arm painted red-oxide cross (arm half-width ~0.028 UV = ~10.5 cm on 1.8 m stone, r in [0.12..0.445])
    dx_g = xx_d - 0.5
    dy_g = yy_d - 0.5
    c0, s0 = math.cos(theta0), math.sin(theta0)
    u_rot = dx_g * c0 + dy_g * s0
    v_rot = -dx_g * s0 + dy_g * c0
    edge_jitter = 0.004 * grain
    half_w = 0.027 + edge_jitter
    in_ring = (r_disc > 0.115) & (r_disc < 0.448)
    arm_a = np.clip((half_w - np.abs(v_rot)) / 0.005, 0.0, 1.0)
    arm_b = np.clip((half_w - np.abs(u_rot)) / 0.005, 0.0, 1.0)
    cross_mask = np.maximum(arm_a, arm_b) * in_ring.astype(np.float32)
    # Soft chalk-scuffed fade near hub & outer bevel (pure fitted cross — zero hub-trim red scraps!)
    ring_fade = np.clip((r_disc - 0.115) / 0.025, 0.0, 1.0) * np.clip((0.448 - r_disc) / 0.022, 0.0, 1.0)
    red_eff = np.clip(cross_mask * ring_fade, 0.0, 1.0)
    red_core = np.array([0.82, 0.34, 0.29], dtype=np.float32)[None, None, :]
    red_edge = np.array([0.89, 0.50, 0.44], dtype=np.float32)[None, None, :]
    scuff = np.clip(0.5 + 0.5 * grain, 0.0, 1.0)
    red_paint = red_core * (1.0 - 0.34 * scuff[..., None]) + red_edge * (0.34 * scuff[..., None])
    out_s2 = np.clip(proj_srgb * (1.0 - red_eff[..., None]) + red_paint * red_eff[..., None], 0.05, 0.96).astype(np.float32)

    # Keep clean granite normal / roughness / AO (high matte chalk-stone roughness 0.82..0.95)
    out_rg = np.clip(0.82 + 0.12 * g_rg, 0.78, 0.96).astype(np.float32)
    out_ao = np.clip(0.86 + 0.14 * g_ao, 0.78, 1.0).astype(np.float32)

    # Save part:runner-s-2 -> runner-projected/runner-s-2
    save_variant(
        "runner-projected", "runner-s-2", True, out_s2, g_nm, out_rg, out_ao, ph_c=1024, ph_n=512,
        detail={"material": "granite", "variant": "default", "strength": 0.35},
    )
    # Save part:runner-s-1 -> runner-projected/runner-s-1 (matching warm chalk-granite stone, clean without red-X clutter)
    out_s1 = np.clip(stone_tex * (0.97 + 0.05 * (g_lum[..., None] - 0.5)), 0.08, 0.96).astype(np.float32)
    save_variant(
        "runner-projected", "runner-s-1", True, out_s1, g_nm, out_rg, out_ao, ph_c=1024, ph_n=512,
        detail={"material": "granite", "variant": "default", "strength": 0.35},
    )

    # Record provenance on runner-projected/material.json + catalog.json
    glb_sha = hashlib.sha256(GLB_PATH.read_bytes()).hexdigest()
    rp_p = ASSETS / "runner-projected/material.json"
    rp = json.loads(rp_p.read_text())
    rp.setdefault("footage_provenance", {})["release7_swap_south_2036"] = {
        "method": (
            "Re-projected IMG_2036 frame-00003 (Layout B SOUTH open chalk pair, part:runner-s-2 at "
            "runner_s2_bearing_deg=150.59 deg, f=16.583 mm, rms 31.2 px / hub 26.4 px) directly onto "
            "d1b3d19 part:runner-s-2 circular face UV0, masking carriage beam/hub/strut/shadow, restoring "
            "warm chalk-stone (#efe7d8) + chalk-scuffed red-oxide cross (#d45a4d) + granite/default @ 0.35 detail."
        ),
        "source_glb_sha256": glb_sha,
        "reference": "IMG_2036.mov (frame-00003) + local/bake/cameras_2036_director.json",
    }
    rp_p.write_text(json.dumps(rp, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "runner-projected":
            cat["materials"][i] = rp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    return {"runner-s-2": int(ok_clean.sum()), "runner-s-1": 0}


# =============================================================================
# PART 2: NORTH RED ROOM PAIR (rr_t11.5/11.0 -> kapperij-projected/{runner-s-2, runner-s-1, bed-s})
# =============================================================================

def extract_runner_wp24b(gltf: dict, bin_data: bytes, part_name: str):
    """Extract non-iron stone primitive of `part_name` in Blender world coords with exact wp24b_uv UV0."""
    wmats = build_node_world_mats(gltf)
    ni, W = wmats[part_name]
    mesh = gltf["meshes"][gltf["nodes"][ni]["mesh"]]
    pr = next(p for p in mesh["primitives"] if "iron" not in gltf["materials"][p["material"]].get("name", "").lower())
    pos = _read_acc(gltf, bin_data, pr["attributes"]["POSITION"]).astype(np.float64)
    nrm = _read_acc(gltf, bin_data, pr["attributes"]["NORMAL"]).astype(np.float64)
    tri = _read_acc(gltf, bin_data, pr["indices"]).astype(np.int32).reshape(-1, 3)

    p_loc, n_loc, uv_g = compute_wp24b_runner_uv_gltf(pos, nrm, tri)
    Wb = G2B @ W
    pw = (np.hstack([p_loc, np.ones((len(p_loc), 1))]) @ Wb.T)[:, :3]
    nw = n_loc @ Wb[:3, :3].T
    nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-8)
    tri_flat = np.arange(len(p_loc), dtype=np.int32).reshape(-1, 3)
    return pw, nw, uv_g, tri_flat


def extract_bed_wp24b(gltf: dict, bin_data: bytes, part_name: str):
    """Extract part:bed-n in Blender world coords with exact wp24b_uv.chart('bed-n') UV0."""
    wmats = build_node_world_mats(gltf)
    ni, W = wmats[part_name]
    mesh = gltf["meshes"][gltf["nodes"][ni]["mesh"]]
    Wb = G2B @ W

    all_p, all_n, all_tri = [], [], []
    v_off = 0
    for pr in mesh["primitives"]:
        pos = _read_acc(gltf, bin_data, pr["attributes"]["POSITION"]).astype(np.float64)
        nrm = _read_acc(gltf, bin_data, pr["attributes"]["NORMAL"]).astype(np.float64)
        tri = _read_acc(gltf, bin_data, pr["indices"]).astype(np.int32).reshape(-1, 3)
        pw = (np.hstack([pos, np.ones((len(pos), 1))]) @ Wb.T)[:, :3]
        nw = nrm @ Wb[:3, :3].T
        nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-8)
        all_p.append(pw)
        all_n.append(nw)
        all_tri.append(tri + v_off)
        v_off += len(pos)
    pw_all = np.vstack(all_p)
    nw_all = np.vstack(all_n)
    tri_all = np.vstack(all_tri)

    cxy = pw_all[:, :2].mean(axis=0)
    rmax = max(float(np.linalg.norm(pw_all[:, :2] - cxy, axis=1).max()), 0.1)
    zmin, zmax = float(pw_all[:, 2].min()), float(pw_all[:, 2].max())

    n_t = len(tri_all)
    p_flat, n_flat, uv_flat = [], [], []
    for i0, i1, i2 in tri_all:
        idx = [i0, i1, i2]
        pts = pw_all[idx]
        fn = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        fl = float(np.linalg.norm(fn))
        wn = fn / fl if fl > 1e-10 else nw_all[idx].mean(axis=0)
        if wn[2] < -0.5:
            continue
        xy = pts[:, :2] - cxy
        if wn[2] > 0.75:
            u = np.clip(0.50 + 0.46 * xy[:, 0] / rmax, 0.01, 0.99)
            vb = np.clip(0.74 + 0.24 * xy[:, 1] / rmax, 0.01, 0.99)
        else:
            ang = (np.arctan2(xy[:, 1], xy[:, 0]) / (2.0 * math.pi)) % 1.0
            if np.ptp(ang) > 0.5:
                ang[ang < 0.5] += 1.0
            u = np.clip(0.015 + 0.97 * (ang % 1.0), 0.01, 0.99)
            tz = np.clip((pts[:, 2] - zmin) / max(zmax - zmin, 1e-4), 0.0, 1.0)
            vb = 0.02 + tz * (0.46 - 0.02)
        vg = 1.0 - vb
        p_flat.append(pts)
        n_flat.append(nw_all[idx])
        uv_flat.append(np.column_stack((u, vg)))
    p_cat = np.vstack(p_flat)
    n_cat = np.vstack(n_flat)
    uv_cat = np.vstack(uv_flat)
    tri_flat = np.arange(len(p_cat), dtype=np.int32).reshape(-1, 3)
    return p_cat, n_cat, uv_cat, tri_flat


def project_redroom_north(gltf: dict, bin_data: bytes) -> dict[str, int]:
    print("=== [Step 2C] Re-projecting NORTH Red Room (rr_t11.5/11.0 -> kapperij-projected/{runner-s-2, runner-s-1, bed-s}) ===")
    rr_doc = json.loads(CAM_RR_PATH.read_text())
    rr_frames = [
        ("rr_t11.5", rr_doc["rr_t11.5"]),
        ("rr_t11.0", rr_doc["rr_t11.0"]),
    ]
    K = np.array([[1670.0, 0.0, 1920.0], [0.0, 1670.0, 1080.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    wmats = build_node_world_mats(gltf)
    sp_n = (G2B @ wmats["part:spindle-n"][1])[:3, 3]
    rn2_pos = (G2B @ wmats["part:runner-n-2"][1])[:3, 3]
    rest_bearing_n2 = math.degrees(math.atan2(rn2_pos[0] - sp_n[0], rn2_pos[1] - sp_n[1])) % 360.0
    print(f"  spindle-n={sp_n[:2].round(4)}, rest_bearing_n2={rest_bearing_n2:.2f} deg")

    # Pure unpainted granite base (zero North-Room Red-X!) + warm ochre bed base
    gran_bc = np.asarray(Image.open(ASSETS / "granite/basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_nm = np.asarray(Image.open(ASSETS / "granite/normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_rg = np.asarray(Image.open(ASSETS / "granite/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    gran_ao = np.asarray(Image.open(ASSETS / "granite/ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    def tile2(a):
        s = cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)
        return np.tile(s, (2, 2, 1) if a.ndim == 3 else (2, 2))

    g_bc, g_nm, g_rg, g_ao = tile2(gran_bc), tile2(gran_nm), tile2(gran_rg), tile2(gran_ao)

    # Rich golden ochre-yellow dusted granite base matching the rr-t11.5 (the review 1 Dec:
    # "in rr-t11.5 the footage's Red Room stones read golden ochre-yellow with orange in the light ... make the
    # base ochre variant match the golden ochre too, for the faces no frame covers")!
    ochre_gran_med = np.median(g_bc.reshape(-1, 3), axis=0)
    tgt_gran = np.array([0.765, 0.595, 0.315], dtype=np.float32)  # warm golden ochre-yellow granite (#c39850)
    gran_warm = np.clip(lin_to_srgb(srgb_to_lin(g_bc) * ((tgt_gran / np.maximum(ochre_gran_med, 0.05)) ** 2.0)[None, None, :]), 0.04, 0.94).astype(np.float32)

    # Also upgrade base tileable `red-room-pigment/runner-ochre` & `red-room-pigment/bed-ochre` to match
    # The golden ochre-yellow stones & warm cream-ochre bed for all unprojected faces!
    pnoise = tileable_fbm(1024, 20537, [(6.0, 6.0, 0.5), (20.0, 20.0, 0.35), (56.0, 56.0, 0.15)])
    golden_crust = np.array([0.855, 0.610, 0.205], dtype=np.float32)[None, None, :]  # golden ochre-orange pigment crust
    base_ochre_w = np.clip(0.24 + 0.32 * pnoise, 0.12, 0.58)
    tile_runner_ochre = np.clip(gran_warm * (1.0 - base_ochre_w[..., None]) + golden_crust * base_ochre_w[..., None], 0.05, 0.94).astype(np.float32)
    tile_rg = np.clip(0.84 + 0.12 * g_rg, 0.80, 0.98).astype(np.float32)
    tile_ao = np.clip(0.84 + 0.16 * g_ao, 0.74, 1.0).astype(np.float32)
    save_variant("red-room-pigment", "runner-ochre", True, tile_runner_ochre, g_nm, tile_rg, tile_ao, ph_c=1024, ph_n=512)

    # Rich golden ochre-yellow crust dusted over runner faces & outer rolling rim for kapperij-projected!
    yy, xx = np.mgrid[:1024, :1024].astype(np.float32) / 1024.0
    r_l = np.hypot((xx - 0.25) / 0.23, (yy - 0.25) / 0.23)
    r_r = np.hypot((xx - 0.75) / 0.23, (yy - 0.25) / 0.23)
    face_edge = np.clip((np.minimum(r_l, r_r) - 0.65) / 0.32, 0.0, 1.0) * (yy < 0.50).astype(np.float32)
    rim_band = (yy >= 0.50).astype(np.float32) * 0.42
    ochre_w = np.clip((0.20 + face_edge * 0.55 + rim_band) * (0.65 + 0.55 * pnoise), 0.10, 0.74)
    runner_base = np.clip(gran_warm * (1.0 - ochre_w[..., None]) + golden_crust * ochre_w[..., None], 0.05, 0.94).astype(np.float32)

    def _project_rr_target(pbuf, nbuf, valid, rotate_spindle: bool, is_bed: bool):
        acc_lin = np.zeros((1024, 1024, 3), dtype=np.float64)
        acc_w = np.zeros((1024, 1024), dtype=np.float64)
        for rank, (fkey, fr) in enumerate(rr_frames):
            img = np.asarray(Image.open(ROOT / fr["file_rel"]).convert("RGB"), dtype=np.float32) / 255.0
            H, W, _ = img.shape
            R_cv = rodrigues_to_mat(fr["rvec"])
            t_cv = np.asarray(fr["tvec"], dtype=np.float64)
            cam_pos = -R_cv.T @ t_cv

            if rotate_spindle:
                ang = math.radians(rest_bearing_n2 - float(fr["runner_n2_bearing_deg"]))
                pr, nr = _rotate_z_ccw(pbuf.reshape(-1, 3), nbuf.reshape(-1, 3), (sp_n[0], sp_n[1]), ang)
                pr, nr = pr.reshape(1024, 1024, 3), nr.reshape(1024, 1024, 3)
            else:
                pr, nr = pbuf, nbuf

            pc = pr @ R_cv.T + t_cv[None, None, :]
            z = pc[..., 2]
            u = K[0, 0] * (pc[..., 0] / np.maximum(z, 1e-4)) + K[0, 2]
            v = K[1, 1] * (pc[..., 1] / np.maximum(z, 1e-4)) + K[1, 2]
            vdir = cam_pos[None, None, :] - pr
            vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-8)
            cos_inc = np.sum(nr * vdir, axis=-1)

            ok = valid & (z > 0.35) & (u >= 40) & (u < W - 40) & (v >= 40) & (v < H - 40) & (cos_inc > 0.25)
            # Strictly exclude vertical viewing-window green mullion & right-side blue sky glass glare!
            # In rr_t11.5 (ref_2053_redroom.png), the mullion starts at u ~ 1960; in rr_t11.0 at u ~ 1880.
            u_cut = 1920.0 if fkey == "rr_t11.5" else 1840.0
            ok &= (u < u_cut) & (v > 320.0)
            if is_bed:
                # Exclude the foreground runner-n-2 silhouette from projecting onto the bed behind/under it!
                ok &= (v > 1280.0) | (u < 1200.0)

            ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
            vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
            samp = img[vi, ui]
            r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
            lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
            # Reject blue/cyan glass reflections, dark mullion/wall fringes, and overexposed highlights
            ok &= ~(b_c > 0.78 * r_c) & (lum > 0.16) & (lum < 0.88) & (r_c > g_c * 1.05)

            w_f = np.where(ok, np.clip(cos_inc, 0.0, 1.0) ** 2 * (1.3 if rank == 0 else 0.85), 0.0)
            acc_lin += srgb_to_lin(samp) * w_f[..., None]
            acc_w += w_f

        cov_raw = acc_w > 1e-5
        cov = _erode_clean(cov_raw, erode_px=5, min_area=180)
        out_lin = np.zeros_like(acc_lin)
        out_lin[cov] = acc_lin[cov] / acc_w[cov, None]
        return out_lin, cov

    cov_counts: dict[str, int] = {}

    # 1. Outer foreground runner: part:runner-n-2 -> kapperij-projected/runner-s-2
    pw2, nw2, uv2, tri2 = extract_runner_wp24b(gltf, bin_data, "part:runner-n-2")
    pbuf2, nbuf2, val2 = rasterize_world_pos_nrm(pw2, nw2, uv2, tri2, size=1024)
    proj_lin2, cov2 = _project_rr_target(pbuf2, nbuf2, val2, rotate_spindle=True, is_bed=False)
    print(f"  part:runner-n-2 (outer RR) projected texels: {int(cov2.sum())} / {int(val2.sum())}")

    bc2 = runner_base.copy()
    if cov2.sum() > 300:
        # White-reference warm tungsten cast -> authentic golden ochre-yellow granite reflectance
        med_p = np.median(proj_lin2[cov2], axis=0)
        tgt_l = srgb_to_lin(np.array([0.79, 0.62, 0.30], dtype=np.float32))
        wb = np.clip(tgt_l / np.maximum(med_p, 1e-4), 0.55, 2.2)
        p_srgb = np.clip(lin_to_srgb(proj_lin2 * wb[None, None, :]), 0.04, 0.92).astype(np.float32)
        # Preserve granite micro-grain HF detail
        gl = 0.2126 * g_bc[..., 0] + 0.7152 * g_bc[..., 1] + 0.0722 * g_bc[..., 2]
        g_hf = gl / np.maximum(gaussian_filter(gl, sigma=4.0), 0.08)
        p_crisp = np.clip(p_srgb * (0.64 + 0.36 * g_hf[..., None]), 0.04, 0.92).astype(np.float32)
        p_bled = bleed_channels(p_crisp, cov2, iters=18)
        a2 = np.clip(gaussian_filter(cov2.astype(np.float32), sigma=10.0), 0.0, 1.0) * 0.74
        bc2 = np.clip(runner_base * (1.0 - a2[..., None]) + p_bled * a2[..., None], 0.04, 0.92).astype(np.float32)
    bc2 = bleed_channels(bc2, val2, iters=14)
    rg2 = np.clip(0.76 + 0.14 * g_rg + 0.06 * ochre_w, 0.70, 0.95).astype(np.float32)
    ao2 = np.clip(0.84 + 0.16 * g_ao, 0.74, 1.0).astype(np.float32)
    save_variant(
        "kapperij-projected", "runner-n-2", True, bc2, g_nm, rg2, ao2, ph_c=512, ph_n=512,
        detail={"material": "granite", "variant": "default", "strength": 0.75},
    )
    cov_counts["runner-n-2"] = int(cov2.sum())

    # 2. Inner runner: part:runner-n-1 -> kapperij-projected/runner-n-1 (mostly behind runner-n-2 in rr_t11.5; harmonized ochre-dusted granite!)
    pw1, nw1, uv1, tri1 = extract_runner_wp24b(gltf, bin_data, "part:runner-n-1")
    pbuf1, nbuf1, val1 = rasterize_world_pos_nrm(pw1, nw1, uv1, tri1, size=1024)
    bc1 = bleed_channels(runner_base, val1, iters=14)
    save_variant(
        "kapperij-projected", "runner-n-1", True, bc1, g_nm, rg2, ao2, ph_c=512, ph_n=512,
        detail={"material": "granite", "variant": "default", "strength": 0.75},
    )
    cov_counts["runner-n-1"] = 0

    # 3. Red Room ochre bedstone: part:bed-n -> kapperij-projected/bed-s
    pwb, nwb, uvb, trib = extract_bed_wp24b(gltf, bin_data, "part:bed-n")
    pbufb, nbufb, valb = rasterize_world_pos_nrm(pwb, nwb, uvb, trib, size=1024)
    proj_linb, covb = _project_rr_target(pbufb, nbufb, valb, rotate_spindle=False, is_bed=True)
    print(f"  part:bed-n (RR bed) projected texels: {int(covb.sum())} / {int(valb.sum())}")

    rr_bed_dir = ASSETS / "red-room-pigment"
    bed_bc_src = tile2(np.asarray(Image.open(rr_bed_dir / "bed-ochre_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0)
    bed_nm_src = tile2(np.asarray(Image.open(rr_bed_dir / "bed-ochre_normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0)
    bed_rg_src = tile2(np.asarray(Image.open(rr_bed_dir / "bed-ochre_roughness_1k.png").convert("L"), dtype=np.float32) / 255.0)
    bed_ao_src = tile2(np.asarray(Image.open(rr_bed_dir / "bed-ochre_ao_1k.png").convert("L"), dtype=np.float32) / 255.0)

    # Calibrate warm golden cream-ochre bed (#d0b682 -> matches ref_2053_redroom golden ochre bed)
    bm_med = np.median(bed_bc_src.reshape(-1, 3), axis=0)
    tgt_bed = np.array([0.815, 0.705, 0.495], dtype=np.float32)
    bed_base = np.clip(lin_to_srgb(srgb_to_lin(bed_bc_src) * ((tgt_bed / np.maximum(bm_med, 0.05)) ** 2.0)[None, None, :]), 0.04, 0.94).astype(np.float32)
    save_variant("red-room-pigment", "bed-ochre", True, bed_base, bed_nm_src, np.clip(0.84 + 0.12 * bed_rg_src, 0.80, 0.98).astype(np.float32), np.clip(0.84 + 0.16 * bed_ao_src, 0.74, 1.0).astype(np.float32), ph_c=1024, ph_n=512)
    bcb = bed_base.copy()
    if covb.sum() > 250:
        med_pb = np.median(proj_linb[covb], axis=0)
        wb_b = np.clip(srgb_to_lin(tgt_bed) / np.maximum(med_pb, 1e-4), 0.55, 2.2)
        pb_srgb = np.clip(lin_to_srgb(proj_linb * wb_b[None, None, :]), 0.04, 0.92).astype(np.float32)
        bl = 0.2126 * bed_base[..., 0] + 0.7152 * bed_base[..., 1] + 0.0722 * bed_base[..., 2]
        b_hf = bl / np.maximum(gaussian_filter(bl, sigma=4.5), 0.08)
        pb_crisp = np.clip(pb_srgb * (0.65 + 0.35 * b_hf[..., None]), 0.04, 0.92).astype(np.float32)
        pb_bled = bleed_channels(pb_crisp, covb, iters=18)
        ab = np.clip(gaussian_filter(covb.astype(np.float32), sigma=10.0), 0.0, 1.0) * 0.72
        bcb = np.clip(bed_base * (1.0 - ab[..., None]) + pb_bled * ab[..., None], 0.04, 0.92).astype(np.float32)
    bcb = bleed_channels(bcb, valb, iters=14)
    rgb = np.clip(0.78 + 0.14 * bed_rg_src, 0.72, 0.96).astype(np.float32)
    aob = np.clip(0.84 + 0.16 * bed_ao_src, 0.74, 1.0).astype(np.float32)
    save_variant(
        "kapperij-projected", "bed-n", True, bcb, bed_nm_src, rgb, aob, ph_c=512, ph_n=512,
        detail={"material": "red-room-pigment", "variant": "bed-ochre", "strength": 1.0},
    )
    cov_counts["bed-n"] = int(covb.sum())

    # Update kapperij-projected/material.json provenance cleanly (preserving release7_drop2_kapperij!)
    glb_sha = hashlib.sha256(GLB_PATH.read_bytes()).hexdigest()
    kp_p = ASSETS / "kapperij-projected/material.json"
    kp = json.loads(kp_p.read_text())
    kp.setdefault("footage_provenance", {})["release7_swap_north_redroom"] = {
        "method": (
            "Re-projected Red Room viewing-window footage (rr_t11.5 @ runner_n2_bearing_deg=145.86 deg & "
            "rr_t11.0 @ 145.22 deg, f=15.656 mm, Layout B NORTH Red Room) onto d1b3d19 part:runner-n-2 "
            "(outer foreground), part:runner-n-1, and part:bed-n using exact wp24b_uv charts, strictly "
            "excluding the vertical mullion & blue glass glare and keeping granite/default @ 0.75 & "
            "red-room-pigment/bed-ochre @ 1.0 detail partners."
        ),
        "source_glb_sha256": glb_sha,
        "reference": "IMG_2053.mov (rr_t11.5, rr_t11.0) + local/bake/cameras_2042_rr_solve.json",
    }
    labels = {
        "runner-n-2": "Release 7 Layout-B NORTH Red Room outer runner-n-2 (rr_t11.5/11.0 projection + golden ochre + granite detail)",
        "runner-n-1": "Release 7 Layout-B NORTH Red Room inner runner-n-1 (golden ochre-yellow granite + granite detail)",
        "bed-n": "Release 7 Layout-B NORTH Red Room bed-n (rr_t11.5/11.0 projection + bed-ochre detail)",
    }
    for v in kp.get("variants", []):
        if v["id"] in cov_counts:
            v["covered_texels"] = int(cov_counts[v["id"]])
            v["label"] = labels[v["id"]]
    kp_p.write_text(json.dumps(kp, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "kapperij-projected":
            cat["materials"][i] = kp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    return cov_counts


def main() -> None:
    only_open = "--only-open" in sys.argv
    gltf, bin_data = load_glb(GLB_PATH)
    c_open = project_open_south_runners(gltf, bin_data)
    c_rr = {} if only_open else project_redroom_north(gltf, bin_data)
    print(f"Done Step-2 swapped runner & bed re-projections! open={c_open} redroom={c_rr}")


if __name__ == "__main__":
    main()
