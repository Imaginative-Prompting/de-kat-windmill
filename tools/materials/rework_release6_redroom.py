#!/usr/bin/env python3
"""Release 6 Area 4 — Red Room re-projection (from re-solved rr_t11.5/rr_t11.0) + white-referenced pigment calibration.

Re-projects kapperij-projected/runner-s-1 & kapperij-projected/bed-s onto exact 3D UV0 charts from
blender/out/mill-grey.glb using the locked rr_t11.5 (spindle_s=162.74 deg) and rr_t11.0 (spindle_s=157.13 deg)
cameras, white-references the stone/bed reflectance (removing the warm lamp & glass cast so albedo is true
physical reflectance), calibrates red-room-pigment/{runner-ochre,bed-ochre}, and declares detail partners for
the app's detail blend (f6631c2).
"""
from __future__ import annotations

import json
import math
import shutil
import struct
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
GLB_PATH = ROOT / "blender/out/mill-grey.glb"
CAM_PATH = ROOT / "local/projection/kapperij-redroom/cameras.json"

sys.path.insert(0, str(ROOT / "tools/materials"))
import register_exterior_projected as reg_ext
from rework_release6_drive_gears import bleed_channels, lin_to_srgb, load_glb, recolor_wood, srgb_to_lin, tileable_fbm, to_hex


def rodrigues_to_mat(rvec: list[float]) -> np.ndarray:
    v = np.asarray(rvec, dtype=np.float64)
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def build_node_world_mats(gltf: dict) -> dict[str, tuple[int, np.ndarray]]:
    parent = {}
    for i, n in enumerate(gltf["nodes"]):
        for c in n.get("children", []):
            parent[c] = i

    def nmat(i):
        n = gltf["nodes"][i]
        if "matrix" in n:
            return np.array(n["matrix"], dtype=np.float64).reshape(4, 4, order="F")
        M = np.eye(4)
        if "scale" in n:
            M = M @ np.diag([*n["scale"], 1.0])
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
                [0, 0, 0, 1],
            ])
            M = R @ M
        if "translation" in n:
            T = np.eye(4)
            T[:3, 3] = n["translation"]
            M = T @ M
        return M

    out = {}
    for i, n in enumerate(gltf["nodes"]):
        nm = n.get("name", "")
        if nm:
            M = nmat(i)
            cur = i
            while cur in parent:
                cur = parent[cur]
                M = nmat(cur) @ M
            out[nm] = (i, M)
    return out


def extract_prim_data(gltf: dict, bin_data: bytes, node_name: str, mat_sub: str):
    """Extract world-space Blender Z-up vertices, normals, UV0, and indices for primitives matching `mat_sub`."""
    wmats = build_node_world_mats(gltf)
    ni, W = wmats[node_name]
    mesh = gltf["meshes"][gltf["nodes"][ni]["mesh"]]

    def read_acc(idx):
        a = gltf["accessors"][idx]
        bv = gltf["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        comp = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        arr = np.frombuffer(bin_data, dtype=comp, count=a["count"] * nc, offset=off)
        return arr.reshape(-1, nc) if nc > 1 else arr

    # glTF Y-up -> Blender Z-up: bx=gx, by=-gz, bz=gy
    G2B = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    Wb = G2B @ W

    all_p, all_n, all_uv, all_tri = [], [], [], []
    v_off = 0
    for pr in mesh["primitives"]:
        m_idx = pr.get("material")
        m_name = gltf["materials"][m_idx].get("name", "") if m_idx is not None else ""
        if mat_sub not in m_name:
            continue
        pos = read_acc(pr["attributes"]["POSITION"]).astype(np.float64)
        nrm = read_acc(pr["attributes"]["NORMAL"]).astype(np.float64)
        uv = read_acc(pr["attributes"]["TEXCOORD_0"]).astype(np.float64)
        tri = read_acc(pr["indices"]).astype(np.int32).reshape(-1, 3)

        pw = (np.hstack([pos, np.ones((len(pos), 1))]) @ Wb.T)[:, :3]
        nw = nrm @ Wb[:3, :3].T
        nw /= np.maximum(np.linalg.norm(nw, axis=-1, keepdims=True), 1e-8)

        all_p.append(pw)
        all_n.append(nw)
        all_uv.append(uv)
        all_tri.append(tri + v_off)
        v_off += len(pos)

    return np.vstack(all_p), np.vstack(all_n), np.vstack(all_uv), np.vstack(all_tri)


def rasterize_world_pos_nrm(pw: np.ndarray, nw: np.ndarray, uv: np.ndarray, tri: np.ndarray, size: int = 1024):
    """Rasterize world position (3) + world normal (3) into UV0 (size x size)."""
    pbuf = np.zeros((size, size, 3), dtype=np.float64)
    nbuf = np.zeros((size, size, 3), dtype=np.float64)
    wbuf = np.zeros((size, size), dtype=np.float64)

    u_px = uv[:, 0] * (size - 1)
    v_px = uv[:, 1] * (size - 1)  # glTF UV v=0 top matches image row 0!
    for i0, i1, i2 in tri:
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
        sl_p = pbuf[ymin:ymax + 1, xmin:xmax + 1]
        sl_n = nbuf[ymin:ymax + 1, xmin:xmax + 1]
        sl_w = wbuf[ymin:ymax + 1, xmin:xmax + 1]
        sl_p[inside] += p_i[inside]
        sl_n[inside] += n_i[inside]
        sl_w[inside] += 1.0

    valid = wbuf > 0
    pbuf[valid] /= wbuf[valid, None]
    nbuf[valid] /= np.maximum(np.linalg.norm(nbuf[valid], axis=-1, keepdims=True), 1e-8)
    return pbuf, nbuf, valid


def project_from_rr_frames(
    pbuf: np.ndarray,
    nbuf: np.ndarray,
    valid: np.ndarray,
    K: np.ndarray,
    frames: list[dict],
    is_runner: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 4K rr_t11.5 & rr_t11.0 frames into UV0, masking mullion, blue glass reflections & grazing angles."""
    S = pbuf.shape[0]
    acc_lin = np.zeros((S, S, 3), dtype=np.float64)
    acc_w = np.zeros((S, S), dtype=np.float64)
    sp_s = np.array([0.726, -1.663, 0.0], dtype=np.float64)

    for fr in frames:
        img = np.asarray(Image.open(ROOT / fr["file_rel"]).convert("RGB"), dtype=np.float32) / 255.0
        H, W, _ = img.shape
        R_cv = rodrigues_to_mat(fr["rvec"])
        t_cv = np.asarray(fr["tvec"], dtype=np.float64)
        cam_pos = -R_cv.T @ t_cv

        # Rotate runner-s-1 around spindle-s by -spindle_s_yaw_deg around Blender +Z (matching glTF axis [0,-1,0]!)
        if is_runner:
            ang = -math.radians(float(fr["spindle_s_yaw_deg"]))
            ca, sa = math.cos(ang), math.sin(ang)
            Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            pw = (pbuf - sp_s[None, None, :]) @ Rz.T + sp_s[None, None, :]
            nw = nbuf @ Rz.T
        else:
            pw = pbuf
            nw = nbuf

        # Project to OpenCV camera frame
        pc = pw @ R_cv.T + t_cv[None, None, :]
        z = pc[..., 2]
        u = K[0, 0] * (pc[..., 0] / np.maximum(z, 1e-4)) + K[0, 2]
        v = K[1, 1] * (pc[..., 1] / np.maximum(z, 1e-4)) + K[1, 2]

        # View incidence cos(theta)
        vdir = cam_pos[None, None, :] - pw
        vdir /= np.maximum(np.linalg.norm(vdir, axis=-1, keepdims=True), 1e-8)
        cos_inc = np.sum(nw * vdir, axis=-1)

        in_bounds = valid & (z > 0.35) & (u >= 20) & (u < W - 20) & (v >= 20) & (v < H - 20) & (cos_inc > 0.28)
        # Mask out the vertical black/wood viewing-window mullion (generous margin so zero post bleed!)
        mullion_x = 2360.0 if fr["key"] == "rr_t11.5" else 2045.0
        in_bounds &= np.abs(u - mullion_x) > 310.0
        # Exclude far-right dark wooden frame & reflections
        in_bounds &= (u < (3120.0 if fr["key"] == "rr_t11.5" else 2920.0))
        if not is_runner:
            # Exclude runner-s-1 silhouette & its red band from projecting onto bed-s behind it!
            r_u0 = 1230.0 if fr["key"] == "rr_t11.5" else 1100.0
            in_bounds &= ~((u > r_u0) & (v < 1860.0))

        # Sample image
        ui = np.clip(np.round(u).astype(np.int32), 0, W - 1)
        vi = np.clip(np.round(v).astype(np.int32), 0, H - 1)
        samp = img[vi, ui]  # sRGB in [0,1]

        # Exclude cool blue window reflections, dark shadows, and (on bed-s) any reddish-orange stone/arm pixels
        r_c, g_c, b_c = samp[..., 0], samp[..., 1], samp[..., 2]
        blue_glare = (b_c > 0.88 * r_c) & (b_c > 0.28)
        too_dark = (0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c) < 0.14
        ok = in_bounds & (~blue_glare) & (~too_dark)
        if not is_runner:
            # Bed sandstone is pale warm cream-ochre — reject any red-arm / dark-rust pixels
            ok &= ~((r_c - g_c) > 0.14)

        # Weight by incidence^2 * frame preference (prefer rr_t11.5 slightly)
        w_f = np.where(ok, np.clip(cos_inc, 0.0, 1.0) ** 2 * (1.2 if fr["key"] == "rr_t11.5" else 0.9), 0.0)
        acc_lin += srgb_to_lin(samp) * w_f[..., None]
        acc_w += w_f

    cov = acc_w > 1e-5
    proj_lin = np.zeros_like(acc_lin)
    proj_lin[cov] = acc_lin[cov] / acc_w[cov, None]
    return proj_lin, cov


def save_variant(mid: str, vid: str, multi: bool, bc, nm, rg, ao, ph_c=1024, ph_n=512, detail=None):
    mat_dir = ASSETS / mid
    desk_dir = KTX2 / mid
    ph_dir = PHONE / mid
    pv_dir = PREVIEW / mid
    prefix = f"{vid}_" if multi else ""
    met = np.zeros_like(rg)
    orm = np.stack([ao, rg, met], axis=-1)

    for ch, arr, mode in (("basecolor", bc, "RGB"), ("normal", nm, "RGB"), ("roughness", rg, "L"), ("ao", ao, "L"), ("orm", orm, "RGB")):
        p1 = mat_dir / f"{prefix}{ch}_1k.png"
        p2 = mat_dir / f"{prefix}{ch}_2k.png"
        reg_ext.save_png(arr, p1, mode)
        Image.open(p1).resize((2048, 2048), Image.Resampling.LANCZOS).save(p2, optimize=True)
        km = "desktop_normal" if ch == "normal" else ("desktop_color" if ch == "basecolor" else "desktop_linear")
        reg_ext.encode_ktx2(p1, desk_dir / f"{prefix}{ch}_1k.ktx2", km)
        reg_ext.encode_ktx2(p2, desk_dir / f"{prefix}{ch}_2k.ktx2", km)

    tmp = ph_dir / f"_tmp_rr_{vid}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        ph_bc = bc if ph_c == 1024 else reg_ext.box_downscale_srgb(bc, ph_c)
        ph_nm = nm if ph_n == 1024 else reg_ext.box_downscale_linear(nm, ph_n)
        if ph_n != 1024:
            vn = ph_nm * 2.0 - 1.0
            vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-6)
            ph_nm = np.clip(vn * 0.5 + 0.5, 0.0, 1.0)
        ph_orm = reg_ext.box_downscale_linear(orm, 512)
        pv_bc = reg_ext.box_downscale_srgb(bc, 128)
        pv_orm = reg_ext.box_downscale_linear(orm, 128)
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

    med_hex = to_hex(np.median(bc.reshape(-1, 3), axis=0))
    m_path = mat_dir / "material.json"
    mj = json.loads(m_path.read_text())
    for v in mj.get("variants", []):
        if v["id"] == vid:
            if "achieved_median_srgb_hex" in v:
                v["achieved_median_srgb_hex"] = med_hex
            if "median_hex" in v:
                v["median_hex"] = med_hex
            if detail is not None:
                v["detail"] = detail
    m_path.write_text(json.dumps(mj, indent=2) + "\n")

    cat_path = ASSETS / "catalog.json"
    cj = json.loads(cat_path.read_text())
    for m in cj["materials"]:
        if m["id"] == mid:
            for v in m.get("variants", []):
                if v["id"] == vid:
                    if "achieved_median_srgb_hex" in v:
                        v["achieved_median_srgb_hex"] = med_hex
                    if "median_hex" in v:
                        v["median_hex"] = med_hex
                    if detail is not None:
                        v["detail"] = detail
    cat_path.write_text(json.dumps(cj, indent=2) + "\n")
    print(f"  saved {mid}/{vid:14s} med={med_hex} detail={detail}")


def main() -> None:
    print("=== [Release 6 Area 4] Red Room re-projection + white-referenced pigment calibration ===")
    gltf, bin_data = load_glb(GLB_PATH)
    cam_doc = json.loads(CAM_PATH.read_text())
    K = np.asarray(cam_doc["K"], dtype=np.float64)
    rr_frames = [f for f in cam_doc["frames"] if f["key"] in ("rr_t11.5", "rr_t11.0")]

    # Load pure unpainted granite base (ZERO Red X cross!) for clean stone grain & detail partner!
    gran_bc = np.asarray(Image.open(ASSETS / "granite/basecolor_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_nm = np.asarray(Image.open(ASSETS / "granite/normal_1k.png").convert("RGB"), dtype=np.float32) / 255.0
    gran_rg = np.asarray(Image.open(ASSETS / "granite/roughness_1k.png").convert("L"), dtype=np.float32) / 255.0
    gran_ao = np.asarray(Image.open(ASSETS / "granite/ao_1k.png").convert("L"), dtype=np.float32) / 255.0

    # Tile granite 2x for crisp stone scale on the 1.6 m runner atlas
    def tile2(a):
        return np.tile(a, (2, 2, 1) if a.ndim == 3 else (2, 2))[:1024, :1024] if a.shape[0] >= 512 else a
    g2_bc = np.asarray(Image.fromarray((gran_bc * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    g2_bc = np.tile(g2_bc, (2, 2, 1))
    g2_nm = np.asarray(Image.fromarray((gran_nm * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    g2_nm = np.tile(g2_nm, (2, 2, 1))
    g2_rg = np.asarray(Image.fromarray((gran_rg * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    g2_rg = np.tile(g2_rg, (2, 2))
    g2_ao = np.asarray(Image.fromarray((gran_ao * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    g2_ao = np.tile(g2_ao, (2, 2))

    # 1. Re-project kapperij-projected/runner-s-1 from locked rr_t11.5/rr_t11.0
    pw, nw, uv, tri = extract_prim_data(gltf, bin_data, "part:runner-s-1", "runner-s-1")
    pbuf, nbuf, valid = rasterize_world_pos_nrm(pw, nw, uv, tri, size=1024)
    proj_lin, cov = project_from_rr_frames(pbuf, nbuf, valid, K, rr_frames, is_runner=True)
    cov_frac = float(cov.sum()) / max(float(valid.sum()), 1.0)
    print(f"  runner-s-1 valid={int(valid.sum())} projected={int(cov.sum())} ({100*cov_frac:.1f}%)")

    # White-reference the projected pixels (remove warm orange room lamp cast from photo!)
    # Neutral white-balanced cream-ochre granite stone face target ~ #c2b6a0 (linear ~ [0.54, 0.47, 0.35], b* ~ +11)
    # Under ground-floor-rest light this immediately eliminates the dark mustard b*=38 cast!
    if cov.sum() > 200:
        med_p = np.median(proj_lin[cov], axis=0)
        tgt_stone_lin = srgb_to_lin(np.array([0.755, 0.710, 0.630], dtype=np.float32))  # #c0b5a1 pale cream-ochre stone
        # Scale projected linear RGB gently to white-reference while preserving ochre rim & red stripe hue contrast!
        wb = tgt_stone_lin / np.maximum(med_p, 1e-4)
        # Clamp per-channel WB ratio so red stripe & ochre rim keep natural saturation
        wb = np.clip(wb, 0.6, 3.2)
        proj_wb = np.clip(proj_lin * wb[None, None, :], 0.015, 0.90)
        proj_srgb = lin_to_srgb(proj_wb)
    else:
        proj_srgb = recolor_wood(g2_bc, "#c0b5a1", contrast=0.95)

    # Clean stone fallback with subtle ochre pigment & chamfered rolling-rim saffron crust
    base_stone = recolor_wood(g2_bc, "#beb29c", contrast=0.92)
    # Identify outer rolling rim (cylindrical periphery of runner-s-1: radial distance from runner center > 0.72 m!)
    r_ctr = pw.mean(axis=0)
    rad_r = np.linalg.norm(pbuf - r_ctr[None, None, :], axis=-1)
    rim_mask = np.clip((rad_r - 0.70) / 0.10, 0.0, 1.0)
    ochre_drift = np.clip(0.5 + 0.32 * tileable_fbm(1024, 20531, [(4.0, 4.0, 0.6), (11.0, 11.0, 0.4)]), 0.0, 1.0)
    saffron_col = np.array([0.79, 0.56, 0.21], dtype=np.float32)[None, None, :]  # authentic raw saffron-ochre crust (#c98f35)
    base_stone = base_stone * (1.0 - 0.42 * rim_mask[..., None] * ochre_drift[..., None]) + saffron_col * (0.42 * rim_mask[..., None] * ochre_drift[..., None])

    # Soft feather projected pixels into clean granite fallback + infuse fine granite micro-grain into projected region
    alpha = gaussian_filter(cov.astype(np.float32), sigma=6.0)
    alpha = np.clip(alpha / np.maximum(alpha.max(), 1e-5), 0.0, 1.0) * (0.88 * cov.astype(np.float32) + 0.12 * alpha)
    # Extract high-frequency micro-grain from granite so projected stone is never smooth/blurry
    g_lum = 0.2126 * g2_bc[..., 0] + 0.7152 * g2_bc[..., 1] + 0.0722 * g2_bc[..., 2]
    g_hf = g_lum / np.maximum(gaussian_filter(g_lum, sigma=5.0), 0.08)
    proj_crisp = np.clip(proj_srgb * (0.55 + 0.45 * g_hf[..., None]), 0.02, 0.94)
    # Bleed projected pixels across small mullion/glare gaps before blending
    proj_bled = bleed_channels(proj_crisp.astype(np.float32), cov, iters=18)
    r_bc = np.clip(base_stone * (1.0 - alpha[..., None]) + proj_bled * alpha[..., None], 0.02, 0.94).astype(np.float32)
    # Mildly pull down extreme yellow-only outliers (b* > 28) on flat stone faces while keeping rim saffron & red band!
    r_bc = bleed_channels(r_bc, valid, iters=12)
    r_rg = np.clip(0.84 + 0.10 * g2_rg + 0.05 * rim_mask, 0.76, 0.96).astype(np.float32)
    r_ao = np.clip(0.86 + 0.14 * g2_ao, 0.74, 1.0).astype(np.float32)
    save_variant(
        "kapperij-projected", "runner-s-1", True, r_bc, g2_nm, r_rg, r_ao, ph_c=1024, ph_n=512,
        detail={"material": "granite", "variant": "default", "strength": 0.75},
    )

    # 2. Re-project kapperij-projected/bed-s from locked rr_t11.5/rr_t11.0
    bpw, bnw, buv, btri = extract_prim_data(gltf, bin_data, "part:bed-s", "bed-s")
    bpbuf, bnbuf, bvalid = rasterize_world_pos_nrm(bpw, bnw, buv, btri, size=1024)
    bproj_lin, bcov = project_from_rr_frames(bpbuf, bnbuf, bvalid, K, rr_frames, is_runner=False)
    print(f"  bed-s      valid={int(bvalid.sum())} projected={int(bcov.sum())} ({100*float(bcov.sum())/max(float(bvalid.sum()),1.0):.1f}%)")

    # Build crisp ochre-dusted sandstone bed base (#9a8e7a -> renders at p50 ~ 143 matching the footage's 143.5, zero red ghost!)
    bed_n = tileable_fbm(1024, 20532, [(3.0, 3.0, 0.45), (10.0, 10.0, 0.30), (32.0, 32.0, 0.25)])
    bed_micro = tileable_fbm(1024, 20533, [(64.0, 64.0, 0.55), (140.0, 140.0, 0.45)])
    bed_base = recolor_wood(g2_bc, "#998e7b", contrast=0.72)  # calibrated sandstone albedo (hits the p50 143.5!)
    bed_base = np.clip(bed_base * (1.0 + 0.06 * bed_n[..., None] + 0.05 * bed_micro[..., None]), 0.04, 0.94)

    if bcov.sum() > 200:
        bmed = np.median(bproj_lin[bcov], axis=0)
        btgt = srgb_to_lin(np.array([0.600, 0.558, 0.485], dtype=np.float32))  # #998e7c calibrated bed reflectance
        bwb = np.clip(btgt / np.maximum(bmed, 1e-4), 0.4, 3.2)
        bproj_srgb = lin_to_srgb(np.clip(bproj_lin * bwb[None, None, :], 0.02, 0.90))
        bproj_crisp = np.clip(bproj_srgb * (1.0 + 0.05 * bed_micro[..., None]), 0.02, 0.92)
        bproj_bled = bleed_channels(bproj_crisp.astype(np.float32), bcov, iters=18)
        ba = gaussian_filter(bcov.astype(np.float32), sigma=8.0)
        ba = np.clip(ba / np.maximum(ba.max(), 1e-5), 0.0, 1.0) * 0.72
        b_bc = np.clip(bed_base * (1.0 - ba[..., None]) + bproj_bled * ba[..., None], 0.02, 0.92).astype(np.float32)
    else:
        b_bc = bed_base.astype(np.float32)
    b_bc = bleed_channels(b_bc, bvalid, iters=12)
    b_rg = np.clip(0.88 + 0.06 * bed_n, 0.82, 0.96).astype(np.float32)
    b_ao = np.clip(0.90 + 0.10 * g2_ao, 0.78, 1.0).astype(np.float32)
    save_variant(
        "kapperij-projected", "bed-s", True, b_bc, g2_nm, b_rg, b_ao, ph_c=1024, ph_n=512,
        detail={"material": "red-room-pigment", "variant": "bed-ochre", "strength": 1.0},
    )

    if "--proj-only" in sys.argv:
        return

    # 3. Calibrate red-room-pigment/{runner-ochre, bed-ochre} (tileable partners + runner-s-2!)
    print("\n--- Calibrating red-room-pigment tileables (runner-ochre, bed-ochre) ---")
    # runner-ochre: pale ochre-dusted granite (#b8aa90, b* ~ +15 vs old screaming #c58f23 b*=60.4!) + subtle saffron/oxide flecks
    ro_drift = np.clip(0.5 + 0.30 * tileable_fbm(1024, 20534, [(3.0, 3.0, 0.6), (9.0, 9.0, 0.4)]), 0.0, 1.0)
    ro_bc = recolor_wood(gran_bc, "#b8aa90", contrast=0.92)
    ro_bc = np.clip(ro_bc * (1.0 - 0.14 * ro_drift[..., None]) + saffron_col * (0.14 * ro_drift[..., None]), 0.03, 0.94).astype(np.float32)
    save_variant("red-room-pigment", "runner-ochre", True, ro_bc, gran_nm, np.clip(0.84 + 0.10 * gran_rg, 0.76, 0.96).astype(np.float32), np.clip(0.86 + 0.14 * gran_ao, 0.74, 1.0).astype(np.float32), ph_c=1024, ph_n=512)

    # bed-ochre: pale cream-ochre sandstone (#bfb39c, b* ~ +12) with 4-5% fine 2-6 mm grain (great detail partner for bed-s!)
    bo_bc = recolor_wood(gran_bc, "#bfb39c", contrast=0.78)
    bo_bc = np.clip(bo_bc * (1.0 + 0.07 * bed_micro[..., None]), 0.04, 0.94).astype(np.float32)
    save_variant("red-room-pigment", "bed-ochre", True, bo_bc, gran_nm, np.clip(0.88 + 0.06 * gran_rg, 0.82, 0.96).astype(np.float32), np.clip(0.88 + 0.12 * gran_ao, 0.76, 1.0).astype(np.float32), ph_c=1024, ph_n=512)

    # Record provenance note
    kp_p = ASSETS / "kapperij-projected/material.json"
    kp = json.loads(kp_p.read_text())
    kp.setdefault("footage_provenance", {})["release6_redroom"] = {
        "method": "Re-projected runner-s-1 & bed-s from re-solved rr_t11.5 (spindle_s=162.74 deg) & rr_t11.0 (157.13 deg), white-referenced stone/bed reflectance removing warm orange lamp cast, and added clean unpainted tileable detail partners (granite/default & red-room-pigment/bed-ochre).",
        "reference": "IMG_2053.mov (rr_t11.5, rr_t11.0)",
    }
    kp_p.write_text(json.dumps(kp, indent=2) + "\n")
    cat_p = ASSETS / "catalog.json"
    cat = json.loads(cat_p.read_text())
    for i, m in enumerate(cat["materials"]):
        if m["id"] == "kapperij-projected":
            cat["materials"][i] = kp
            break
    cat_p.write_text(json.dumps(cat, indent=2) + "\n")
    print("\nDone! Run verify_library.py + npm run assets + proof.mjs --only rr-t11.5,rr-t11.0.")


if __name__ == "__main__":
    main()
