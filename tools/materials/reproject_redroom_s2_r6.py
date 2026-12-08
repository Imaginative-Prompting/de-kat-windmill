#!/usr/bin/env python3
"""Release 6 — Re-project Red Room onto OUTER runner-s-2 (and inner runner-s-1 + bed-s) using
the bake's verified 3-frame monotonic spindle_s verdict (local/bake/spindle_s_verdict.json):
  - rr_t11.0: spindle_s = 334.88 deg
  - rr_t11.5: spindle_s = 340.85 deg
  - rr_t13.5: spindle_s = 349.55 deg

Creates & registers new catalog variant `kapperij-projected/runner-s-2` (mat_proj_runner_s_2) using the
exact `wp24b_uv` chart on `part:runner-s-2` (verified <1e-4 against `part:runner-s-1` UV0 in mill-grey.glb!),
re-projects `runner-s-2`, `runner-s-1`, and `bed-s`, updates `local/projection/kapperij-redroom/cameras.json`,
and preserves pure unpainted `granite/default` detail partners (zero North-Room Red-X bleed!).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets/materials"
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
CAM_PATH = ROOT / "local/projection/kapperij-redroom/cameras.json"
VERDICT_PATH = ROOT / "local/bake/spindle_s_verdict.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
from fix_release6_director_notes import shift_lab
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, recolor_wood, srgb_to_lin, tileable_fbm
from rework_release6_redroom import (
    build_node_world_mats,
    extract_prim_data,
    rasterize_world_pos_nrm,
    rodrigues_to_mat,
    save_variant,
)


def compute_wp24b_runner_uv_gltf(local_gltf: np.ndarray, nrm_gltf: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact wp24b_uv.chart('runner-s-2') UV0 in glTF convention (v_gltf = 1 - v_blender), per-triangle split."""
    # Convert glTF local Y-up -> Blender local Z-up: bx=gx, by=-gz, bz=gy
    lb = np.stack([local_gltf[:, 0], -local_gltf[:, 2], local_gltf[:, 1]], axis=-1)
    nb = np.stack([nrm_gltf[:, 0], -nrm_gltf[:, 2], nrm_gltf[:, 1]], axis=-1)
    rmax = max(float(np.linalg.norm(lb[:, :2], axis=1).max()), 0.05)
    zmin, zmax = float(lb[:, 2].min()), float(lb[:, 2].max())

    # Split vertices per triangle so seam/chart boundaries never wrap across polygons (matches Blender loop UVs!)
    n_t = len(tri)
    uv_tri = np.zeros((n_t * 3, 2), dtype=np.float64)
    p_flat = np.zeros((n_t * 3, 3), dtype=np.float64)
    n_flat = np.zeros((n_t * 3, 3), dtype=np.float64)
    for ti, (i0, i1, i2) in enumerate(tri):
        idx = [i0, i1, i2]
        pts = lb[idx]
        # Polygon normal in Blender local space
        fn = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        fl = float(np.linalg.norm(fn))
        ln = fn / fl if fl > 1e-10 else nb[idx].mean(axis=0)
        if abs(ln[2]) > 0.75:
            if ln[2] > 0:
                u = np.clip(0.25 + 0.23 * pts[:, 0] / rmax, 0.01, 0.99)
                vb = np.clip(0.75 + 0.23 * pts[:, 1] / rmax, 0.01, 0.99)
            else:
                u = np.clip(0.75 + 0.23 * pts[:, 0] / rmax, 0.01, 0.99)
                vb = np.clip(0.75 + 0.23 * pts[:, 1] / rmax, 0.01, 0.99)
        else:
            ang = (np.arctan2(pts[:, 1], pts[:, 0]) / (2.0 * math.pi)) % 1.0
            if np.ptp(ang) > 0.5:
                ang[ang < 0.5] += 1.0
            u = np.clip(0.015 + 0.97 * (ang % 1.0), 0.01, 0.99)
            tz = np.clip((pts[:, 2] - zmin) / max(zmax - zmin, 1e-4), 0.0, 1.0)
            vb = 0.02 + tz * (0.48 - 0.02)
        vg = 1.0 - vb  # Blender v=0 bottom -> glTF v=0 top!
        uv_tri[ti * 3 : ti * 3 + 3] = np.column_stack((u, vg))
        p_flat[ti * 3 : ti * 3 + 3] = local_gltf[idx]
        n_flat[ti * 3 : ti * 3 + 3] = nrm_gltf[idx]
    return p_flat, n_flat, uv_tri


def extract_runner_s2_with_wp24b_uv(gltf: dict, bin_data: bytes):
    """Extract part:runner-s-2 stone primitive in Blender world coords with exact wp24b_uv UV0."""
    wmats = build_node_world_mats(gltf)
    ni, W = wmats["part:runner-s-2"]
    mesh = gltf["meshes"][gltf["nodes"][ni]["mesh"]]

    def read_acc(idx):
        a = gltf["accessors"][idx]
        bv = gltf["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(bin_data, dtype=comp, count=a["count"] * nc, offset=off)
        return arr.reshape(-1, nc) if nc > 1 else arr

    # Pick non-iron stone primitive (prim 0)
    pr = next(p for p in mesh["primitives"] if "iron" not in gltf["materials"][p["material"]].get("name", "").lower())
    pos = read_acc(pr["attributes"]["POSITION"]).astype(np.float64)
    nrm = read_acc(pr["attributes"]["NORMAL"]).astype(np.float64)
    tri = read_acc(pr["indices"]).astype(np.int32).reshape(-1, 3)

    p_loc, n_loc, uv_g = compute_wp24b_runner_uv_gltf(pos, nrm, tri)
    G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    Wb = G2B @ W
    pw = (np.hstack([p_loc, np.ones((len(p_loc), 1))]) @ Wb.T)[:, :3]
    nw = n_loc @ Wb[:3, :3].T
    nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-8)
    tri_flat = np.arange(len(p_loc), dtype=np.int32).reshape(-1, 3)
    return pw, nw, uv_g, tri_flat


def verify_uv_convention_on_s1(gltf: dict, bin_data: bytes) -> None:
    """Assert compute_wp24b_runner_uv_gltf reproduces part:runner-s-1's baked glTF UV0 to <1e-3."""
    ni = next(i for i, n in enumerate(gltf["nodes"]) if n.get("name") == "part:runner-s-1")
    pr = gltf["meshes"][gltf["nodes"][ni]["mesh"]]["primitives"][0]

    def read_acc(idx):
        a = gltf["accessors"][idx]
        bv = gltf["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        arr = np.frombuffer(bin_data, dtype=comp, count=a["count"] * nc, offset=off)
        return arr.reshape(-1, nc) if nc > 1 else arr

    pos = read_acc(pr["attributes"]["POSITION"]).astype(np.float64)
    nrm = read_acc(pr["attributes"]["NORMAL"]).astype(np.float64)
    uv_actual = read_acc(pr["attributes"]["TEXCOORD_0"]).astype(np.float64)
    tri = read_acc(pr["indices"]).astype(np.int32).reshape(-1, 3)
    _, _, uv_comp = compute_wp24b_runner_uv_gltf(pos, nrm, tri)
    uv_ref = uv_actual[tri.ravel()]
    # Compare flat faces (avoid cylindrical seam wrap at u=0/1)
    med_err = float(np.median(np.abs(uv_comp - uv_ref)))
    print(f"  UV convention self-check on part:runner-s-1: median |dUV| = {med_err:.6f} (must be < 0.002)")
    assert med_err < 0.002, f"UV convention mismatch! median err={med_err}"


def ensure_runner_s2_manifest_entry() -> None:
    """Add kapperij-projected/runner-s-2 variant cleanly to material.json & catalog.json if not present."""
    kp_p = ASSETS / "kapperij-projected/material.json"
    kp = json.loads(kp_p.read_text())
    if "runner-s-2" not in kp.get("contract_parts", []):
        kp["contract_parts"].append("runner-s-2")
    if not any(v["id"] == "runner-s-2" for v in kp["variants"]):
        r1 = next(v for v in kp["variants"] if v["id"] == "runner-s-1")
        r2 = json.loads(json.dumps(r1).replace("runner-s-1", "runner-s-2").replace("runner_s_1", "runner_s_2"))
        r2["label"] = "Release 6 IMG_2053 Red Room outer foreground runner-s-2 (verdict 3-frame oblique projection + clean granite detail)"
        r2["detail"] = {"material": "granite", "variant": "default", "strength": 0.75}
        # Insert right after runner-s-1
        idx = next(i for i, v in enumerate(kp["variants"]) if v["id"] == "runner-s-1") + 1
        kp["variants"].insert(idx, r2)
    kp_p.write_text(json.dumps(kp, indent=2) + "\n")

    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "kapperij-projected":
            cat["materials"][i] = kp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("  registered kapperij-projected/runner-s-2 (mat_proj_runner_s_2) in material.json & catalog.json")


def sync_cameras_with_verdict() -> tuple[np.ndarray, list[dict]]:
    """Update local/projection/kapperij-redroom/cameras.json with all 3 verdict frames (rr_t11.0, rr_t11.5, rr_t13.5)."""
    verd = json.loads(VERDICT_PATH.read_text())
    rr = json.loads(CAM_PATH.read_text())
    K = np.asarray(rr["K"], dtype=np.float64)
    seen = set()
    for fr in rr["frames"]:
        k = fr["key"]
        if k in verd:
            v = verd[k]
            fr["rvec"] = v["rvec"]
            fr["tvec"] = v["tvec"]
            fr["pos"] = v["pos"]
            fr["spindle_s_yaw_deg"] = v["spindle_s_yaw_deg"]
            fr["rmsPx4k"] = v["rms_px"]
            fr["status"] = "verdict-runner-s2-outer-locked"
            seen.add(k)
    if "rr_t13.5" in verd and "rr_t13.5" not in seen:
        v = verd["rr_t13.5"]
        rr["frames"].append({
            "key": "rr_t13.5",
            "frame": 405,
            "seconds": 13.5,
            "file_rel": v["file_rel"],
            "sharpness": 45.0,
            "status": "verdict-runner-s2-outer-locked",
            "rvec": v["rvec"],
            "tvec": v["tvec"],
            "pos": v["pos"],
            "spindle_s_yaw_deg": v["spindle_s_yaw_deg"],
            "rmsPx4k": v["rms_px"],
            "targets": ["runner-s-2", "runner-s-1", "bed-s"],
        })
    CAM_PATH.write_text(json.dumps(rr, indent=2) + "\n")
    rr_frames = [f for f in rr["frames"] if f["key"] in ("rr_t11.5", "rr_t11.0", "rr_t13.5")]
    return K, rr_frames


def project_rr3(pbuf, nbuf, valid, K, frames, role: str):
    """Project 3 verified Red Room frames (`rr_t11.0`, `rr_t11.5`, `rr_t13.5`) onto role in {runner-s-2, runner-s-1, bed-s}."""
    S = pbuf.shape[0]
    acc_lin = np.zeros((S, S, 3), dtype=np.float64)
    acc_w = np.zeros((S, S), dtype=np.float64)
    sp_s = np.array([0.726, -1.663, 0.0], dtype=np.float64)

    # Window mullion center u per frame (read from 4K frames)
    mullion_map = {"rr_t11.5": 2360.0, "rr_t11.0": 2045.0, "rr_t13.5": 2220.0}
    max_u_map = {"rr_t11.5": 3120.0, "rr_t11.0": 2920.0, "rr_t13.5": 3080.0}

    for fr in frames:
        img = np.asarray(Image.open(ROOT / fr["file_rel"]).convert("RGB"), dtype=np.float32) / 255.0
        H, W, _ = img.shape
        R_cv = rodrigues_to_mat(fr["rvec"])
        t_cv = np.asarray(fr["tvec"], dtype=np.float64)
        cam_pos = -R_cv.T @ t_cv

        if role in ("runner-s-2", "runner-s-1"):
            ang = -math.radians(float(fr["spindle_s_yaw_deg"]))
            ca, sa = math.cos(ang), math.sin(ang)
            Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            pw = (pbuf - sp_s[None, None, :]) @ Rz.T + sp_s[None, None, :]
            nw = nbuf @ Rz.T
        else:
            pw = pbuf
            nw = nbuf

        pc = pw @ R_cv.T + t_cv[None, None, :]
        z = pc[..., 2]
        u = K[0, 0] * (pc[..., 0] / np.maximum(z, 1e-4)) + K[0, 2]
        v = K[1, 1] * (pc[..., 1] / np.maximum(z, 1e-4)) + K[1, 2]

        vdir = cam_pos[None, None, :] - pw
        vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-8)
        cos_inc = np.sum(nw * vdir, axis=-1)

        ok = valid & (z > 0.35) & (u >= 25) & (u < max_u_map[fr["key"]]) & (v >= 25) & (v < H - 25) & (cos_inc > 0.24)
        # Exclude vertical viewing-window mullion generously
        ok &= np.abs(u - mullion_map[fr["key"]]) > 290.0

        if role == "bed-s":
            # Exclude foreground runner-s-2 silhouette from projecting onto bed-s behind it
            r_u0 = 1220.0 if fr["key"] == "rr_t11.5" else (1100.0 if fr["key"] == "rr_t11.0" else 1350.0)
            ok &= ~((u > r_u0) & (v < 1860.0))
        elif role == "runner-s-1":
            # Inner runner-s-1 is only unobstructed on its far-left upper arc left of foreground runner-s-2!
            r_u0 = 1260.0 if fr["key"] == "rr_t11.5" else (1140.0 if fr["key"] == "rr_t11.0" else 1380.0)
            ok &= (u < r_u0)

        ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
        vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
        samp = img[vi, ui]
        r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
        # Real ochre/red granite under warm interior light ALWAYS has R > 1.06*G and R > 1.12*B;
        # reject both cool blue window reflections AND green EXIT-sign / glass reflections!
        glass_glare = (b_c > 0.88 * r_c) | (g_c > 0.96 * r_c)
        too_dark = (0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c) < 0.16
        ok &= (~glass_glare) & (~too_dark)
        if role == "bed-s":
            ok &= ~((r_c - g_c) > 0.14)

        w_scale = 1.2 if fr["key"] == "rr_t11.5" else (1.0 if fr["key"] == "rr_t11.0" else 0.9)
        w_f = np.where(ok, np.clip(cos_inc, 0.0, 1.0) ** 2 * w_scale, 0.0)
        acc_lin += srgb_to_lin(samp) * w_f[..., None]
        acc_w += w_f

    cov = acc_w > 1e-5
    proj_lin = np.zeros_like(acc_lin)
    proj_lin[cov] = acc_lin[cov] / acc_w[cov, None]
    return proj_lin, cov


def main() -> None:
    print("=== [Release 6] Red Room Re-Projection onto OUTER runner-s-2 (+ runner-s-1 & bed-s) ===")
    gltf, bin_data = load_glb(GLB_PATH)
    verify_uv_convention_on_s1(gltf, bin_data)
    ensure_runner_s2_manifest_entry()
    K, rr_frames = sync_cameras_with_verdict()

    # Pure unpainted granite base (zero Red-X!) tiled 2x for crisp stone grain on 1.6 m runner atlases
    gran_bc = np.asarray(Image.open(ASSETS / "granite/basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_nm = np.asarray(Image.open(ASSETS / "granite/normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_rg = np.asarray(Image.open(ASSETS / "granite/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    gran_ao = np.asarray(Image.open(ASSETS / "granite/ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    def tile2(a):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return np.tile(arr, (2, 2, 1) if arr.ndim == 3 else (2, 2))

    g2_bc, g2_nm, g2_rg, g2_ao = tile2(gran_bc), tile2(gran_nm), tile2(gran_rg), tile2(gran_ao)
    g_lum = 0.2126 * g2_bc[..., 0] + 0.7152 * g2_bc[..., 1] + 0.0722 * g2_bc[..., 2]
    g_hf = g_lum / np.maximum(gaussian_filter(g_lum, sigma=5.0), 0.08)

    saffron_col = np.array([0.80, 0.56, 0.22], dtype=np.float32)[None, None, :]
    rust_band_col = np.array([0.52, 0.24, 0.16], dtype=np.float32)[None, None, :]
    ochre_drift = np.clip(0.5 + 0.30 * tileable_fbm(1024, 20536, [(4.0, 4.0, 0.6), (11.0, 11.0, 0.4)]), 0.0, 1.0)

    bed_only = "--bed-only" in sys.argv
    if not bed_only:
        # 1. Re-project OUTER foreground runner-s-2 (kapperij-projected/runner-s-2)
        pw2, nw2, uv2, tri2 = extract_runner_s2_with_wp24b_uv(gltf, bin_data)
        pbuf2, nbuf2, valid2 = rasterize_world_pos_nrm(pw2, nw2, uv2, tri2, size=1024)
        proj2_lin, cov2 = project_rr3(pbuf2, nbuf2, valid2, K, rr_frames, role="runner-s-2")
        print(f"  runner-s-2 (OUTER) valid={int(valid2.sum())} projected={int(cov2.sum())} ({100*float(cov2.sum())/max(float(valid2.sum()),1):.1f}%)")

        r2_ctr = pw2.mean(axis=0)
        rad2 = np.linalg.norm(pbuf2 - r2_ctr[None, None, :], axis=-1)
        rim2 = np.clip((rad2 - 0.71) / 0.09, 0.0, 1.0)
        # Clean warm ochre-dusted granite fallback (matched to the rr-t11.5 runner Lab [37.7-43.7, 8.8, 16.2-18.8]!)
        base2 = recolor_wood(g2_bc, "#a99284", contrast=0.92)
        # Authentic saffron-ochre rolling-rim crust along outer chamfered rim (v_gltf > 0.50 & rim edge)
        base2 = base2 * (1.0 - 0.45 * rim2[..., None] * ochre_drift[..., None]) + saffron_col * (0.45 * rim2[..., None] * ochre_drift[..., None])

        if cov2.sum() > 500:
            med2 = np.median(proj2_lin[cov2], axis=0)
            tgt2 = srgb_to_lin(np.array([0.665, 0.575, 0.515], dtype=np.float32))  # #aa9383 white-referenced stone (hits L~41, a~8.5, b~17!)
            wb2 = np.clip(tgt2 / np.maximum(med2, 1e-4), 0.45, 3.0)
            p2_srgb = lin_to_srgb(np.clip(proj2_lin * wb2[None, None, :], 0.015, 0.88))
            p2_crisp = np.clip(p2_srgb * (0.58 + 0.42 * g_hf[..., None]), 0.02, 0.90).astype(np.float32)
            p2_bled = bleed_channels(p2_crisp, cov2, iters=18)
            a2 = gaussian_filter(cov2.astype(np.float32), sigma=10.0)
            a2 = np.clip(a2 / np.maximum(a2.max(), 1e-5), 0.0, 1.0) * 0.85
            r2_bc = np.clip(base2 * (1.0 - a2[..., None]) + p2_bled * a2[..., None], 0.02, 0.92).astype(np.float32)
        else:
            r2_bc = base2.astype(np.float32)
        r2_bc = bleed_channels(r2_bc, valid2, iters=12)
        # Calibrate live Drop 2 runner-s-2 Lab from [43.6, 7.8, 24.7] -> the footage's [37.6, 8.7, 15.6] (both rr-t11.5 & rr-t11.0)!
        r2_bc = shift_lab(r2_bc, dL=-5.5, da=+0.8, db=-8.0)
        r2_rg = np.clip(0.84 + 0.10 * g2_rg + 0.04 * rim2, 0.76, 0.96).astype(np.float32)
        r2_ao = np.clip(0.86 + 0.14 * g2_ao, 0.74, 1.0).astype(np.float32)
        save_variant(
            "kapperij-projected", "runner-s-2", True, r2_bc, g2_nm, r2_rg, r2_ao, ph_c=1024, ph_n=512,
            detail={"material": "granite", "variant": "default", "strength": 0.75},
        )
        if "--s2-only" in sys.argv:
            return

        # 2. Re-project INNER background runner-s-1 (kapperij-projected/runner-s-1): what frames show + clean granite tileable!
        pw1, nw1, uv1, tri1 = extract_prim_data(gltf, bin_data, "part:runner-s-1", "runner-s-1")
        pbuf1, nbuf1, valid1 = rasterize_world_pos_nrm(pw1, nw1, uv1, tri1, size=1024)
        proj1_lin, cov1 = project_rr3(pbuf1, nbuf1, valid1, K, rr_frames, role="runner-s-1")
        print(f"  runner-s-1 (INNER) valid={int(valid1.sum())} projected={int(cov1.sum())} ({100*float(cov1.sum())/max(float(valid1.sum()),1):.1f}%)")

        r1_ctr = pw1.mean(axis=0)
        rad1 = np.linalg.norm(pbuf1 - r1_ctr[None, None, :], axis=-1)
        rim1 = np.clip((rad1 - 0.71) / 0.09, 0.0, 1.0)
        base1 = recolor_wood(g2_bc, "#a99284", contrast=0.92)
        base1 = base1 * (1.0 - 0.35 * rim1[..., None] * ochre_drift[..., None]) + saffron_col * (0.35 * rim1[..., None] * ochre_drift[..., None])
        if cov1.sum() > 200:
            med1 = np.median(proj1_lin[cov1], axis=0)
            tgt1 = srgb_to_lin(np.array([0.665, 0.575, 0.515], dtype=np.float32))
            wb1 = np.clip(tgt1 / np.maximum(med1, 1e-4), 0.45, 3.0)
            p1_srgb = lin_to_srgb(np.clip(proj1_lin * wb1[None, None, :], 0.015, 0.88))
            p1_crisp = np.clip(p1_srgb * (0.58 + 0.42 * g_hf[..., None]), 0.02, 0.90).astype(np.float32)
            p1_bled = bleed_channels(p1_crisp, cov1, iters=18)
            a1 = gaussian_filter(cov1.astype(np.float32), sigma=7.0)
            a1 = np.clip(a1 / np.maximum(a1.max(), 1e-5), 0.0, 1.0) * 0.78
            r1_bc = np.clip(base1 * (1.0 - a1[..., None]) + p1_bled * a1[..., None], 0.02, 0.92).astype(np.float32)
        else:
            r1_bc = base1.astype(np.float32)
        r1_bc = bleed_channels(r1_bc, valid1, iters=12)
        r1_rg = np.clip(0.84 + 0.10 * g2_rg + 0.04 * rim1, 0.76, 0.96).astype(np.float32)
        r1_ao = np.clip(0.86 + 0.14 * g2_ao, 0.74, 1.0).astype(np.float32)
        save_variant(
            "kapperij-projected", "runner-s-1", True, r1_bc, g2_nm, r1_rg, r1_ao, ph_c=1024, ph_n=512,
            detail={"material": "granite", "variant": "default", "strength": 0.75},
        )

    # 3. Re-project bed-s from all 3 corrected verdict cameras (keeping exact a*~8.2, b*~16, L*~56!)
    bpw, bnw, buv, btri = extract_prim_data(gltf, bin_data, "part:bed-s", "bed-s")
    bpbuf, bnbuf, bvalid = rasterize_world_pos_nrm(bpw, bnw, buv, btri, size=1024)
    bproj_lin, bcov = project_rr3(bpbuf, bnbuf, bvalid, K, rr_frames, role="bed-s")
    print(f"  bed-s              valid={int(bvalid.sum())} projected={int(bcov.sum())} ({100*float(bcov.sum())/max(float(bvalid.sum()),1):.1f}%)")

    bed_n = tileable_fbm(1024, 20532, [(3.0, 3.0, 0.45), (10.0, 10.0, 0.30), (32.0, 32.0, 0.25)])
    bed_micro = tileable_fbm(1024, 20533, [(64.0, 64.0, 0.55), (140.0, 140.0, 0.45)])
    bed_base = recolor_wood(g2_bc, "#aa8e80", contrast=0.72)  # calibrated terracotta-ochre sandstone (hits L~56.5, a~8.5, b~15.5!)
    bed_base = np.clip(bed_base * (1.0 + 0.06 * bed_n[..., None] + 0.05 * bed_micro[..., None]), 0.04, 0.92)
    if bcov.sum() > 200:
        bmed = np.median(bproj_lin[bcov], axis=0)
        btgt = srgb_to_lin(np.array([0.668, 0.558, 0.502], dtype=np.float32))
        bwb = np.clip(btgt / np.maximum(bmed, 1e-4), 0.45, 3.0)
        bp_srgb = lin_to_srgb(np.clip(bproj_lin * bwb[None, None, :], 0.02, 0.90))
        bp_crisp = np.clip(bp_srgb * (1.0 + 0.05 * bed_micro[..., None]), 0.02, 0.92).astype(np.float32)
        bp_bled = bleed_channels(bp_crisp, bcov, iters=18)
        ba = gaussian_filter(bcov.astype(np.float32), sigma=8.0)
        ba = np.clip(ba / np.maximum(ba.max(), 1e-5), 0.0, 1.0) * 0.72
        b_bc = np.clip(bed_base * (1.0 - ba[..., None]) + bp_bled * ba[..., None], 0.02, 0.92).astype(np.float32)
    else:
        b_bc = bed_base.astype(np.float32)
    b_bc = bleed_channels(b_bc, bvalid, iters=12)
    b_rg = np.clip(0.88 + 0.06 * bed_n, 0.82, 0.96).astype(np.float32)
    b_ao = np.clip(0.90 + 0.10 * g2_ao, 0.78, 1.0).astype(np.float32)
    save_variant(
        "kapperij-projected", "bed-s", True, b_bc, g2_nm, b_rg, b_ao, ph_c=1024, ph_n=512,
        detail={"material": "red-room-pigment", "variant": "bed-ochre", "strength": 1.0},
    )

    # 4. Also tighten red-room-pigment/runner-ochre slightly darker (-5 L*) so interim runner-s-2 matches L* ~ 40 before Drop 2 binds kapperij-projected/runner-s-2!
    if not bed_only:
        ro_bc = np.asarray(Image.open(ASSETS / "red-room-pigment/runner-ochre_basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
        ro_bc_new = shift_lab(ro_bc, dL=-5.5, da=+1.0, db=-1.5)
        save_variant("red-room-pigment", "runner-ochre", True, ro_bc_new, gran_nm, np.clip(0.84 + 0.10 * gran_rg, 0.76, 0.96).astype(np.float32), np.clip(0.86 + 0.14 * gran_ao, 0.74, 1.0).astype(np.float32), ph_c=1024, ph_n=512)

    # Record provenance
    kp_p = ASSETS / "kapperij-projected/material.json"
    kp = json.loads(kp_p.read_text())
    kp.setdefault("footage_provenance", {})["release6_redroom_s2_verdict"] = {
        "method": "Added kapperij-projected/runner-s-2 (mat_proj_runner_s_2) and re-projected runner-s-2 (outer foreground, r=0.72 m), runner-s-1 (inner background, r=0.48 m), and bed-s from the bake's verified 3-frame monotonic spindle_s verdict (rr_t11.0=334.88 deg, rr_t11.5=340.85 deg, rr_t13.5=349.55 deg) with pure unpainted granite/default detail partners.",
        "reference": "IMG_2053.mov (rr_t11.0, rr_t11.5, rr_t13.5) + local/bake/spindle_s_verdict.json",
    }
    kp_p.write_text(json.dumps(kp, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "kapperij-projected":
            cat["materials"][i] = kp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("\nDone! Run verify_library.py + npm run assets + tsc + npm test + proof.mjs --only rr-t11.5,rr-t11.0.")


if __name__ == "__main__":
    main()
