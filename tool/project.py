"""Project reliable native keyframes onto fitted wall planes with person masking, de-lighting and held-out verification."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from ingest import config_digest, digest, write_report
from fit_geometry import load_points
from world import check_metric_certified


def srgb_to_linear(rgb01):
    return np.where(rgb01 <= 0.04045, rgb01 / 12.92, np.power(np.maximum((rgb01 + 0.055) / 1.055, 0.0), 2.4)).astype(np.float32)


def linear_to_srgb_u8(lin):
    x = np.clip(lin, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def detect_people_mask(rgb_u8):
    """CPU HOG person detector on downscaled frame; returns boolean mask (True = person/exclude)."""
    h, w = rgb_u8.shape[:2]
    scale = min(1.0, 960.0 / max(w, h))
    small = cv2.resize(rgb_u8, (max(64, round(w * scale)), max(64, round(h * scale))), interpolation=cv2.INTER_AREA)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.08)
    mask = np.zeros((h, w), dtype=bool)
    boxes = []
    for (x, y, bw, bh), wt in zip(rects, weights):
        if float(wt) < 0.55:
            continue
        x0 = max(0, int((x - 0.08 * bw) / scale))
        y0 = max(0, int((y - 0.05 * bh) / scale))
        x1 = min(w, int((x + 1.08 * bw) / scale))
        y1 = min(h, int((y + 1.05 * bh) / scale))
        mask[y0:y1, x0:x1] = True
        boxes.append([x0, y0, x1, y1])
    return mask, boxes


def evaluate_probes_on_wall(probes_doc, e0, e1, nv, z_min, z_max, shape, surface_offset_m=0.08):
    """Evaluate a baked 3D Three.js L2 SH light-probe grid onto a wall plane -> linear RGB irradiance / pi (h_s, w_s, 3)."""
    nx, ny, nz = [int(v) for v in probes_doc["resolution"]]
    bmin = np.asarray(probes_doc["bounds_min"], dtype=np.float64)
    bmax = np.asarray(probes_doc["bounds_max"], dtype=np.float64)
    probes = np.asarray(probes_doc["probes"], dtype=np.float64)
    if probes.shape != (nx * ny * nz, 9, 3):
        raise ValueError(f"probes.json shape {probes.shape} does not match resolution {(nx, ny, nz)}")
    grid = probes.reshape((nz, ny, nx, 9, 3))

    h_px, w_px = shape
    h_s = min(h_px, 128)
    w_s = min(w_px, 256)
    L = float(np.linalg.norm(e1 - e0))
    td = (e1 - e0) / max(L, 1e-6)
    s_vals = (np.arange(w_s, dtype=np.float64) + 0.5) * (L / w_s)
    z_vals = z_max - (np.arange(h_s, dtype=np.float64) + 0.5) * ((z_max - z_min) / h_s)
    xy = e0[None, :] + s_vals[:, None] * td[None, :] + surface_offset_m * nv[None, :]
    # Convert Blender Z-up (x_b, y_b, z_b) -> glTF Y-up (x_gl=x_b, y_gl=z_b, z_gl=-y_b)
    gx = np.broadcast_to(xy[None, :, 0], (h_s, w_s))
    gy = np.broadcast_to(z_vals[:, None], (h_s, w_s))
    gz = np.broadcast_to(-xy[None, :, 1], (h_s, w_s))

    span = np.maximum(bmax - bmin, 1e-6)
    cell_centered = bool(probes_doc.get("cell_centered", True))
    if cell_centered:
        ux = (gx - bmin[0]) / span[0] * nx - 0.5
        uy = (gy - bmin[1]) / span[1] * ny - 0.5
        uz = (gz - bmin[2]) / span[2] * nz - 0.5
    else:
        ux = (gx - bmin[0]) / span[0] * max(1, nx - 1)
        uy = (gy - bmin[1]) / span[1] * max(1, ny - 1)
        uz = (gz - bmin[2]) / span[2] * max(1, nz - 1)

    ux = np.clip(ux, 0.0, max(0, nx - 1))
    uy = np.clip(uy, 0.0, max(0, ny - 1))
    uz = np.clip(uz, 0.0, max(0, nz - 1))
    ix0 = np.floor(ux).astype(np.int32)
    iy0 = np.floor(uy).astype(np.int32)
    iz0 = np.floor(uz).astype(np.int32)
    ix1 = np.minimum(ix0 + 1, nx - 1)
    iy1 = np.minimum(iy0 + 1, ny - 1)
    iz1 = np.minimum(iz0 + 1, nz - 1)
    fx = (ux - ix0)[..., None, None]
    fy = (uy - iy0)[..., None, None]
    fz = (uz - iz0)[..., None, None]

    c000 = grid[iz0, iy0, ix0]
    c100 = grid[iz0, iy0, ix1]
    c010 = grid[iz0, iy1, ix0]
    c110 = grid[iz0, iy1, ix1]
    c001 = grid[iz1, iy0, ix0]
    c101 = grid[iz1, iy0, ix1]
    c011 = grid[iz1, iy1, ix0]
    c111 = grid[iz1, iy1, ix1]

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    sh = c0 * (1.0 - fz) + c1 * fz  # (h_s, w_s, 9, 3)

    # Three.js shGetIrradianceAt(n_gl, sh) / pi (matches tool/bake/sh_probes.py verbatim).
    n_gl = np.array([float(nv[0]), 0.0, float(-nv[1])], dtype=np.float64)
    n_gl /= max(float(np.linalg.norm(n_gl)), 1e-8)
    x, y, z = n_gl[0], n_gl[1], n_gl[2]
    w_sh = np.array([
        0.886227,
        2.0 * 0.511664 * y,
        2.0 * 0.511664 * z,
        2.0 * 0.511664 * x,
        2.0 * 0.429043 * x * y,
        2.0 * 0.429043 * y * z,
        0.743125 * z * z - 0.247708,
        2.0 * 0.429043 * x * z,
        0.429043 * (x * x - y * y),
    ], dtype=np.float64) / math.pi
    irr = np.tensordot(sh, w_sh, axes=([2], [0]))  # (h_s, w_s, 3)
    return np.maximum(irr, 0.0).astype(np.float32)


def _resolve_bake_probes(work, floor_id, fcfg, spec_dir, probes_override=None, bake_area_override=None):
    """Locate baked room SH probes.json from CLI override, project.json, or latest .capture/bake/<area>/run-*/."""
    if probes_override:
        p = Path(probes_override).resolve(strict=True)
        return p, dict(kind="cli_probes", path=str(p), sha256=digest(p))
    if fcfg.get("bake_probes"):
        p = (spec_dir / fcfg["bake_probes"]).resolve(strict=True)
        return p, dict(kind="config_probes", path=str(p), sha256=digest(p))
    area = bake_area_override or fcfg.get("bake_area")
    bake_root = work / "bake"
    if not bake_root.is_dir():
        return None, None
    area_dirs = []
    if area:
        ad = bake_root / area
        if ad.is_dir():
            area_dirs.append(ad)
    else:
        for cand in sorted(bake_root.iterdir()):
            if cand.is_dir() and (cand.name == floor_id or cand.name.startswith(floor_id + "-")):
                area_dirs.append(cand)
    best = None
    for ad in area_dirs:
        for rp in sorted(ad.glob("run-*/probes.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True):
            bj = rp.parent / "bake.json"
            is_pass = False
            if bj.is_file():
                try:
                    is_pass = json.loads(bj.read_text()).get("verdict") == "pass"
                except (OSError, ValueError):
                    is_pass = False
            key = (1 if is_pass else 0, rp.stat().st_mtime_ns)
            if best is None or key > best[0]:
                best = (key, rp, ad.name)
    if best is None:
        return None, None
    _, p, aname = best
    return p, dict(kind="auto_bake_probes", bake_area=aname, path=str(p), sha256=digest(p))


def delight_wall(lin_rgb, mask, strength=0.45, bake_irradiance=None, irradiance_label="baked irradiance"):
    """Remove low-frequency lighting gradient in linear light (or divide by a baked irradiance map)."""
    out = lin_rgb.copy()
    valid = mask > 0
    if not valid.any():
        return out, "no covered texels"
    if bake_irradiance is not None:
        irr = cv2.resize(bake_irradiance.astype(np.float32), (lin_rgb.shape[1], lin_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        if irr.ndim == 2:
            irr = irr[..., None]
        med = float(np.median(irr[valid]))
        if med > 1e-6:
            gain = np.clip(med / np.maximum(irr, med * 0.25), 0.45, 2.2)
            out[valid] = np.clip(lin_rgb[valid] * (1.0 - strength + strength * gain[valid]), 0.0, 1.0)
            return out, f"{irradiance_label} division (strength={strength:.2f})"
    if strength <= 0:
        return out, "source lighting retained (strength=0)"
    luma = np.maximum(0.2126 * lin_rgb[..., 0] + 0.7152 * lin_rgb[..., 1] + 0.0722 * lin_rgb[..., 2], 0.004)
    log_y = np.log(luma)
    lo, hi = np.percentile(log_y[valid], [8, 92])
    clipped = np.clip(log_y, lo, hi)
    sigma = max(12.0, min(lin_rgb.shape[:2]) * 0.14)
    w_blur = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    s_blur = cv2.GaussianBlur(clipped * valid.astype(np.float32), (0, 0), sigma)
    centre = float(np.median(log_y[valid]))
    local = np.divide(s_blur, w_blur, out=np.full_like(s_blur, centre), where=w_blur > 1e-5)
    gain = np.exp(np.clip((centre - local) * strength, math.log(0.65), math.log(1.65)))
    out[valid] = np.clip(lin_rgb[valid] * gain[valid, None], 0.0, 1.0)
    return out, f"normalized-convolution linear de-lighting (strength={strength:.2f}, sigma={sigma:.1f}px)"


def _wall_grid(e0, e1, z_min, z_max, ppm, max_edge=3072):
    L = float(np.linalg.norm(e1 - e0))
    H_m = float(z_max - z_min)
    if L <= 0.1 or H_m <= 0.1:
        raise ValueError("Wall dimensions must be positive")
    scale = min(1.0, max_edge / max(L * ppm, H_m * ppm))
    w_px = max(32, int(round(L * ppm * scale)))
    h_px = max(32, int(round(H_m * ppm * scale)))
    td = (e1 - e0) / L
    # Texel centres: u in [0, L] left-to-right, z in [z_max -> z_min] top-to-bottom.
    s_vals = (np.arange(w_px, dtype=np.float64) + 0.5) * (L / w_px)
    z_vals = z_max - (np.arange(h_px, dtype=np.float64) + 0.5) * (H_m / h_px)
    xy = e0[None, :] + s_vals[:, None] * td[None, :]  # (w_px, 2)
    X = np.broadcast_to(xy[None, :, 0], (h_px, w_px))
    Y = np.broadcast_to(xy[None, :, 1], (h_px, w_px))
    Z = np.broadcast_to(z_vals[:, None], (h_px, w_px))
    pts3 = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    return pts3, (h_px, w_px), L, H_m


def _in_pinhole_fov(p_cam, K, iw, ih, pad=1.20):
    """Gate normalized camera rays before distorted projectPoints so radial distortion cannot fold back off-screen points."""
    z = p_cam[:, 2]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    xn = p_cam[:, 0] / np.maximum(z, 1e-6)
    yn = p_cam[:, 1] / np.maximum(z, 1e-6)
    max_x_pos = pad * (iw - cx) / max(fx, 1.0)
    max_x_neg = pad * cx / max(fx, 1.0)
    max_y_pos = pad * (ih - cy) / max(fy, 1.0)
    max_y_neg = pad * cy / max(fy, 1.0)
    return (z > 0.25) & (xn >= -max_x_neg) & (xn <= max_x_pos) & (yn >= -max_y_neg) & (yn <= max_y_pos)


def _foreground_depth_grid(fg_pts, cam, cell_px=32):
    """Build a coarse minimum-depth grid of 3D cloud points strictly in front of the wall in cam's image."""
    if fg_pts is None or len(fg_pts) == 0:
        return None
    iw, ih = int(cam["width"]), int(cam["height"])
    gw = max(1, int(math.ceil(iw / cell_px)))
    gh = max(1, int(math.ceil(ih / cell_px)))
    rvec = np.asarray(cam["rvec"], dtype=np.float64)
    tvec = np.asarray(cam["tvec"], dtype=np.float64)
    K = np.asarray(cam["K"], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    p_cam = (fg_pts @ R.T) + tvec[None, :]
    in_z = _in_pinhole_fov(p_cam, K, iw, ih, pad=1.15)
    if not in_z.any():
        return None
    pts_f = fg_pts[in_z]
    z_f = p_cam[in_z, 2].astype(np.float32)
    dc = np.asarray(cam.get("distCoeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    uv, _ = cv2.projectPoints(pts_f, rvec, tvec, K, dc)
    uv = uv.reshape(-1, 2)
    gx = np.floor(uv[:, 0] / cell_px).astype(np.int32)
    gy = np.floor(uv[:, 1] / cell_px).astype(np.int32)
    in_b = (gx >= 0) & (gx < gw) & (gy >= 0) & (gy < gh)
    if not in_b.any():
        return None
    gx, gy, z_f = gx[in_b], gy[in_b], z_f[in_b]
    cnt = np.zeros((gh, gw), dtype=np.int32)
    np.add.at(cnt, (gy, gx), 1)
    min_z = np.full((gh, gw), 1e6, dtype=np.float32)
    np.minimum.at(min_z, (gy, gx), z_f)
    # Require a dense foreground cluster (>= 6 points in 3x3 cell window and >= 2 in cell) so sparse noise doesn't punch holes.
    cnt_nb = cv2.boxFilter(cnt.astype(np.float32), -1, (3, 3), normalize=False)
    valid = (cnt >= 2) & (cnt_nb >= 6.0)
    z_clean = np.where(valid, min_z, 1e6).astype(np.float32)
    # Dilate solid foreground occluders by 1 cell (~32px in 4K) using min-filter (erode) to seal small gaps.
    z_dil = cv2.erode(z_clean, np.ones((3, 3), dtype=np.uint8))
    return (z_dil, cell_px, iw, ih)


def _query_fg_occlusion(fg_grid, u_cal, v_cal, z_wall, margin_m=0.45):
    """Return boolean array (True = occluded by foreground cloud geometry)."""
    if fg_grid is None:
        return np.zeros(len(z_wall), dtype=bool)
    z_dil, cell_px, iw, ih = fg_grid
    gh, gw = z_dil.shape
    gx = np.clip(np.floor(u_cal / cell_px).astype(np.int32), 0, gw - 1)
    gy = np.clip(np.floor(v_cal / cell_px).astype(np.int32), 0, gh - 1)
    fg_z = z_dil[gy, gx]
    return (fg_z < 1e5) & (z_wall > fg_z + margin_m)


def _other_walls_occlusion(pos, pts_vis, other_walls):
    """Exact ray-quad occlusion against other fitted walls on the same floor (prevents step-out/corner bleed)."""
    if not other_walls or len(pts_vis) == 0:
        return np.zeros(len(pts_vis), dtype=bool)
    blocked = np.zeros(len(pts_vis), dtype=bool)
    d = pts_vis - pos[None, :]
    for ow in other_walls:
        e0_o, td_o, L_o, nv_o, z0_o, z1_o = ow
        denom = d[:, :2] @ nv_o
        valid_d = np.abs(denom) > 1e-6
        t = np.zeros(len(pts_vis), dtype=np.float64)
        num = float((e0_o - pos[:2]) @ nv_o)
        t[valid_d] = num / denom[valid_d]
        hit = valid_d & (t > 0.02) & (t < 0.98)
        if not hit.any():
            continue
        hp = pos[None, :] + t[hit, None] * d[hit]
        s = (hp[:, :2] - e0_o[None, :]) @ td_o
        in_quad = (s >= -0.02) & (s <= L_o + 0.02) & (hp[:, 2] >= z0_o) & (hp[:, 2] <= z1_o)
        if in_quad.any():
            idx_h = np.flatnonzero(hit)[in_quad]
            blocked[idx_h] = True
    return blocked


def _project_view(pts3, shape, wall_normal3, cam, rgb_u8, person_mask=None, fg_grid=None,
                  other_walls=None, min_cos=0.32, max_dist=10.0, border=12):
    """Project 3D wall texels into one calibrated distorted camera; returns (idx_vis, lin_rgb, weight, occ_count)."""
    h_px, w_px = shape
    pos = np.asarray(cam["pos"], dtype=np.float64)
    vec = pos[None, :] - pts3
    dist = np.linalg.norm(vec, axis=1)
    cos_inc = (vec @ wall_normal3) / np.maximum(dist, 1e-6)
    in_front = (cos_inc >= min_cos) & (dist >= 0.45) & (dist <= max_dist)
    if not in_front.any():
        return None
    rvec = np.asarray(cam["rvec"], dtype=np.float64)
    tvec = np.asarray(cam["tvec"], dtype=np.float64)
    K = np.asarray(cam["K"], dtype=np.float64)
    R, _ = cv2.Rodrigues(rvec)
    p_cam = (pts3[in_front] @ R.T) + tvec[None, :]
    z_ok = _in_pinhole_fov(p_cam, K, int(cam["width"]), int(cam["height"]), pad=1.18)
    if not z_ok.any():
        return None
    idx_front = np.flatnonzero(in_front)[z_ok]
    z_front = p_cam[z_ok, 2]
    dist_c = np.asarray(cam.get("distCoeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    uv, _ = cv2.projectPoints(pts3[idx_front], rvec, tvec, K, dist_c)
    uv = uv.reshape(-1, 2)
    ih, iw = rgb_u8.shape[:2]
    sx = iw / float(cam["width"])
    sy = ih / float(cam["height"])
    u = uv[:, 0] * sx
    v = uv[:, 1] * sy
    in_img = (u >= border) & (u < iw - border - 1) & (v >= border) & (v < ih - border - 1)
    if not in_img.any():
        return None
    idx_vis = idx_front[in_img]
    u_cal = uv[in_img, 0]
    v_cal = uv[in_img, 1]
    z_vis = z_front[in_img]
    u_vis = u[in_img].astype(np.float32)
    v_vis = v[in_img].astype(np.float32)
    occ_count = 0
    if other_walls:
        w_blk = _other_walls_occlusion(pos, pts3[idx_vis], other_walls)
        if w_blk.any():
            occ_count += int(w_blk.sum())
            keep_w = ~w_blk
            if not keep_w.any():
                return None
            idx_vis = idx_vis[keep_w]
            u_cal = u_cal[keep_w]
            v_cal = v_cal[keep_w]
            z_vis = z_vis[keep_w]
            u_vis = u_vis[keep_w]
            v_vis = v_vis[keep_w]
    if fg_grid is not None:
        occ = _query_fg_occlusion(fg_grid, u_cal, v_cal, z_vis)
        occ_count += int(occ.sum())
        keep_fg = ~occ
        if not keep_fg.any():
            return None
        idx_vis = idx_vis[keep_fg]
        u_vis = u_vis[keep_fg]
        v_vis = v_vis[keep_fg]
    if person_mask is not None:
        keep = ~person_mask[np.rint(v_vis).astype(int), np.rint(u_vis).astype(int)]
        if not keep.any():
            return None
        idx_vis = idx_vis[keep]
        u_vis = u_vis[keep]
        v_vis = v_vis[keep]

    # Bilinear sample in linear light via cv2.remap (chunked < SHRT_MAX to satisfy OpenCV remap limits).
    lin_img = srgb_to_linear(rgb_u8.astype(np.float32) / 255.0)
    n_vis = len(u_vis)
    chunk = 16384
    parts = []
    for off in range(0, n_vis, chunk):
        u_c = u_vis[off:off + chunk].reshape(1, -1)
        v_c = v_vis[off:off + chunk].reshape(1, -1)
        parts.append(cv2.remap(lin_img, u_c, v_c, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)[0])
    sampled = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    sharp = max(1.0, float(cam.get("sharpness", 50.0)))
    edge_d = np.minimum.reduce([u_vis - border, (iw - border - 1) - u_vis,
                                v_vis - border, (ih - border - 1) - v_vis])
    edge_w = np.clip(edge_d / max(24.0, iw * 0.04), 0.05, 1.0)
    # Prefer face-on sharp views at comfortable mid-range (~1.8-4m) over both extreme grazing/far views and ultra-close (<1m) relief distortion.
    eff_d = np.maximum(dist[idx_vis], 1.8)
    w_vis = (cos_inc[idx_vis] ** 2) * sharp / (eff_d ** 2.0) * edge_w
    return idx_vis, sampled.astype(np.float32), w_vis.astype(np.float32), occ_count


def project_wall(wall_cfg, keyframes, frames_root, out_dir, ppm=256, max_edge=3072,
                 delight_strength=0.45, mask_people=True, max_views=18, bake_irradiance=None,
                 bake_probes_doc=None, irradiance_meta=None, cloud_pts=None, other_walls=None):
    """Project reliable keyframes onto one wall plane, hold out an independent view, fuse, de-light and check."""
    e0 = np.asarray(wall_cfg["endpoints_xy"][0], dtype=np.float64)
    e1 = np.asarray(wall_cfg["endpoints_xy"][1], dtype=np.float64)
    nv = np.asarray(wall_cfg["inward_normal"], dtype=np.float64)
    nv = nv / np.linalg.norm(nv)
    # Orient e0 -> e1 left-to-right when standing inside the room facing the wall (normal toward viewer):
    # Viewer looks along -nv, up=+Z -> screen right = (-nv) x (+Z) = (-ny, nx).
    right_dir = np.array([-nv[1], nv[0]], dtype=np.float64)
    if (e1 - e0) @ right_dir < 0:
        e0, e1 = e1, e0
    z_min, z_max = float(wall_cfg["z_range_m"][0]), float(wall_cfg["z_range_m"][1])
    pts3, shape, L_m, H_m = _wall_grid(e0, e1, z_min, z_max, ppm, max_edge=max_edge)
    h_px, w_px = shape
    total_texels = h_px * w_px
    nv3 = np.array([nv[0], nv[1], 0.0], dtype=np.float64)

    # Extract 3D foreground cloud points strictly on the room side of this wall (> 0.55 m in front of plane,
    # keeping wall relief like frames, TV, battens, doors and shallow cabinets intact).
    fg_pts = None
    if cloud_pts is not None and len(cloud_pts) > 0:
        d_plane = (cloud_pts[:, :2] - e0[None, :]) @ nv
        fg_mask = d_plane > 0.55
        if fg_mask.any():
            fg_pts = cloud_pts[fg_mask]

    # Pre-score candidate keyframes on a uniform 2D sample grid of the wall, including foreground occlusion.
    sy_idx = np.linspace(0, h_px - 1, min(18, h_px)).astype(int)
    sx_idx = np.linspace(0, w_px - 1, min(32, w_px)).astype(int)
    gy_s, gx_s = np.meshgrid(sy_idx, sx_idx, indexing="ij")
    sample_pts = pts3[(gy_s * w_px + gx_s).ravel()]
    n_samp = len(sample_pts)

    candidates = []
    fg_grids = {}
    for kf in keyframes:
        if kf.get("reliable") is False or kf.get("blurred"):
            continue
        pos = np.asarray(kf["pos"], dtype=np.float64)
        # Must stand on the inward side of the wall (at least 0.35 m off plane so close corridor walks still project).
        if float((pos[:2] - e0) @ nv) < 0.35:
            continue
        vec = pos[None, :] - sample_pts
        dist = np.linalg.norm(vec, axis=1)
        cos_i = (vec @ nv3) / np.maximum(dist, 1e-6)
        ok = (cos_i >= 0.32) & (dist >= 0.35) & (dist <= 10.0)
        if not ok.any():
            continue
        rvec = np.asarray(kf["rvec"], dtype=np.float64)
        tvec = np.asarray(kf["tvec"], dtype=np.float64)
        K = np.asarray(kf["K"], dtype=np.float64)
        R, _ = cv2.Rodrigues(rvec)
        pc = (sample_pts[ok] @ R.T) + tvec[None, :]
        z_ok = _in_pinhole_fov(pc, K, int(kf["width"]), int(kf["height"]), pad=1.18)
        if not z_ok.any():
            continue
        idx_ok = np.flatnonzero(ok)[z_ok]
        z_ok_vals = pc[z_ok, 2]
        dc = np.asarray(kf.get("distCoeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
        uv, _ = cv2.projectPoints(sample_pts[idx_ok], rvec, tvec, K, dc)
        uv = uv.reshape(-1, 2)
        in_im = (uv[:, 0] >= 12) & (uv[:, 0] < kf["width"] - 12) & (uv[:, 1] >= 12) & (uv[:, 1] < kf["height"] - 12)
        n_in_im = int(in_im.sum())
        if n_in_im < max(4, int(0.03 * n_samp)):
            continue
        idx_im = idx_ok[in_im]
        u_im, v_im, z_im = uv[in_im, 0], uv[in_im, 1], z_ok_vals[in_im]
        kf_key = (kf.get("clip"), kf["frame"])
        fg_grid = _foreground_depth_grid(fg_pts, kf) if fg_pts is not None else None
        fg_grids[kf_key] = fg_grid
        occ = _query_fg_occlusion(fg_grid, u_im, v_im, z_im) if fg_grid is not None else np.zeros(n_in_im, dtype=bool)
        if other_walls:
            occ = occ | _other_walls_occlusion(pos, sample_pts[idx_im], other_walls)
        unocc = ~occ
        n_unocc = int(unocc.sum())
        unocc_frac = n_unocc / float(n_in_im)
        unocc_cov = n_unocc / float(n_samp)
        if n_unocc < max(3, int(0.025 * n_samp)):
            continue
        idx_u = idx_im[unocc]
        sharp = max(1.0, float(kf.get("sharpness", 50.0)))
        eff_d = np.maximum(dist[idx_u], 1.8)
        q_vec = np.zeros(n_samp, dtype=np.float32)
        q_vec[idx_u] = ((cos_i[idx_u] ** 2) * sharp / (eff_d ** 2.0)).astype(np.float32)
        mean_d = float(np.mean(dist[idx_u]))
        candidates.append(dict(
            kf=kf, kf_key=kf_key, q_vec=q_vec, total_q=float(q_vec.sum()),
            unocc_frac=unocc_frac, unocc_cov=unocc_cov, mean_dist=mean_d,
        ))

    if not candidates:
        raise ValueError(f"Wall {wall_cfg['id']}: no reliable keyframes see this wall")

    # Prefer views that aren't overwhelmingly blocked by foreground machinery (>= 25% unoccluded);
    # per-texel foreground culling still removes occluded pixels, while allowing broad views to cover upper/mid bays.
    clean_cands = [c for c in candidates if c["unocc_frac"] >= 0.25]
    pool = clean_cands if len(clean_cands) >= 3 else candidates

    # Greedy spatial-coverage + close-range sharpness selection (keeps full wall covered and multi-view redundant).
    selected = []
    cov_cnt = np.zeros(n_samp, dtype=np.float32)
    best_q = np.zeros(n_samp, dtype=np.float32)
    remaining = list(pool)
    while remaining and len(selected) < max_views + 1:
        best_i = -1
        best_gain = -1.0
        for i, c in enumerate(remaining):
            kf = c["kf"]
            if any(abs(kf["frame"] - s["kf"]["frame"]) < 3 and kf.get("clip") == s["kf"].get("clip") for s in selected):
                continue
            qv = c["q_vec"]
            gain = float(np.sum(qv / (1.0 + 0.70 * cov_cnt) + 0.65 * np.maximum(0.0, qv - best_q))) * (0.5 + 0.5 * c["unocc_frac"])
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0 or best_gain <= 0:
            break
        pick = remaining.pop(best_i)
        selected.append(pick)
        cov_cnt += (pick["q_vec"] > 0).astype(np.float32)
        best_q = np.maximum(best_q, pick["q_vec"])

    if not selected:
        raise ValueError(f"Wall {wall_cfg['id']}: no reliable keyframes selected")

    # Precompute sample-grid mask for exclude_boxes_m so held-out selection prefers views outside excluded prop boxes.
    excl_boxes_cfg = wall_cfg.get("exclude_boxes_m") or []
    sample_excl = np.zeros(n_samp, dtype=bool)
    if excl_boxes_cfg:
        s_samp = (gx_s.ravel().astype(np.float64) + 0.5) * (L_m / w_px)
        z_samp = z_max - (gy_s.ravel().astype(np.float64) + 0.5) * (H_m / h_px)
        for box in excl_boxes_cfg:
            s0, s1, zb0, zb1 = [float(v) for v in box[:4]]
            sample_excl |= ((s_samp >= min(s0, s1)) & (s_samp <= max(s0, s1)) &
                            (z_samp >= min(zb0, zb1)) & (z_samp <= max(zb0, zb1)))

    # Reserve 1 independent held-out keyframe from the clean selected views (prefer broad unexcluded wall coverage).
    held_out_kf = None
    fuse_picks = list(selected)
    if len(selected) >= 3:
        ho_scores = []
        for i in range(1, len(selected)):
            c = selected[i]
            if c["unocc_frac"] < 0.50:
                continue
            other_cov = cov_cnt - (c["q_vec"] > 0).astype(np.float32)
            vis_mask = (c["q_vec"] > 0) & (~sample_excl)
            unexcl_cov = float(vis_mask.sum()) / max(1, int((~sample_excl).sum()))
            overlap_frac = float(np.mean(other_cov[vis_mask] >= 2)) if vis_mask.any() else 0.0
            if unexcl_cov >= 0.12 and overlap_frac >= 0.50:
                sharp_f = math.sqrt(max(1.0, float(c["kf"].get("sharpness", 20.0))))
                ho_scores.append((unexcl_cov * c["unocc_frac"] * overlap_frac * sharp_f, i))
        ho_idx = max(ho_scores, key=lambda x: x[0])[1] if ho_scores else 1
        held_out_kf = selected[ho_idx]["kf"]
        fuse_picks = [s for i, s in enumerate(selected) if i != ho_idx]

    def load_frame(kf):
        root_dir = kf.get("_frames_root") or frames_root
        img_path = root_dir / Path(kf["name"]).name if root_dir else Path(kf["file"])
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Keyframe image not found: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pmask, pboxes = detect_people_mask(rgb) if mask_people else (None, [])
        return img_path, rgb, pmask, pboxes

    # Project all fusion views onto the wall grid.
    obs_list = []
    used_frames = []
    total_people_boxes = 0
    total_occ_texels = 0
    for pick in fuse_picks:
        kf = pick["kf"]
        img_path, rgb, pmask, pboxes = load_frame(kf)
        total_people_boxes += len(pboxes)
        fg_grid = fg_grids.get(pick["kf_key"])
        proj = _project_view(pts3, shape, nv3, kf, rgb, person_mask=pmask, fg_grid=fg_grid, other_walls=other_walls)
        if proj is None:
            continue
        idx_vis, sampled, w_vis, occ_n = proj
        total_occ_texels += occ_n
        obs_list.append((kf, idx_vis, sampled, w_vis))
        used_frames.append(dict(
            clip=kf.get("clip"), frame=kf["frame"], pts=kf.get("pts"), time_s=kf.get("time_s"),
            sharpness=kf.get("sharpness"), mean_dist_m=round(pick["mean_dist"], 2),
            unoccluded_frac=round(pick["unocc_frac"], 3), people_masked=len(pboxes),
            occluded_texels=occ_n, covered_texels=int(len(idx_vis)),
            image_sha256=digest(img_path),
        ))
    if not obs_list:
        raise ValueError(f"Wall {wall_cfg['id']}: zero visible texels after masking")

    # Multi-view robust fusion:
    # 1. Per-texel unweighted median in linear light (where >= 3 views cover) rejects transient occluders/people.
    # 2. Among consistent inlier views, emphasize sharpest close face-on view (w^2.5) with smooth spatial blending.
    view_count = np.zeros(total_texels, dtype=np.uint16)
    for _, idx_vis, _, _ in obs_list:
        view_count[idx_vis] += 1
    active = np.flatnonzero(view_count > 0)
    n_views = len(obs_list)
    n_act = len(active)
    colors = np.full((n_views, n_act, 3), np.nan, dtype=np.float32)
    weights = np.zeros((n_views, n_act), dtype=np.float32)
    for vi, (_, idx_vis, sampled, w_vis) in enumerate(obs_list):
        pos_in_act = np.searchsorted(active, idx_vis)
        colors[vi, pos_in_act] = sampled
        weights[vi, pos_in_act] = w_vis

    # Compute per-texel median across non-NaN views to reject transient foreground occluders without NaN warnings.
    med_rgb = np.nanmedian(colors, axis=0)  # (n_act, 3)
    valid_c = np.isfinite(colors[..., 0])
    diff_raw = np.mean(np.abs(np.where(valid_c[..., None], colors - med_rgb[None, :, :], 0.0)), axis=2)
    diff = np.where(valid_c, diff_raw, np.nan)
    multi = view_count[active] >= 3
    outlier = multi[None, :] & valid_c & (diff > 0.14)
    clean_w = np.where(outlier, 0.0, weights)
    zero_w = (clean_w.sum(axis=0) <= 0) & (weights.sum(axis=0) > 0)
    if zero_w.any():
        clean_w[:, zero_w] = weights[:, zero_w]

    # Sharpness/angle best-view emphasis (power 2.5) keeps text & grain crisp while smoothly blending transitions.
    w_norm = clean_w / np.maximum(clean_w.max(axis=0, keepdims=True), 1e-8)
    sharp_w = np.power(w_norm, 2.5) * (clean_w > 0)
    num = np.zeros((total_texels, 3), dtype=np.float32)
    den = np.zeros(total_texels, dtype=np.float32)
    for vi in range(n_views):
        v_mask = sharp_w[vi] > 0
        if not v_mask.any():
            continue
        w_map = np.zeros(total_texels, dtype=np.float32)
        w_map[active[v_mask]] = sharp_w[vi, v_mask]
        w_2d = cv2.GaussianBlur(w_map.reshape(h_px, w_px), (0, 0), 3.0).ravel()
        eff_w = w_2d[active[v_mask]]
        num[active[v_mask]] += colors[vi, v_mask] * eff_w[:, None]
        den[active[v_mask]] += eff_w

    fused_lin = np.zeros((total_texels, 3), dtype=np.float32)
    good = den > 1e-8
    fused_lin[good] = num[good] / den[good, None]
    fused_lin = fused_lin.reshape(h_px, w_px, 3)
    cov_mask = (good.reshape(h_px, w_px).astype(np.uint8)) * 255

    # Optional wall-plane prop-exclusion boxes [s0, s1, z0, z1] in metres (left-to-right s in [0, L_m], z in [z_min, z_max])
    # let a materials lane exclude proud 3D props (cabinets, wheels, visitors) so the wall behind them stays clean/transparent.
    excl_boxes = wall_cfg.get("exclude_boxes_m") or []
    excluded_texels = 0
    if excl_boxes:
        s_grid = (np.arange(w_px, dtype=np.float64) + 0.5) * (L_m / w_px)
        z_grid = z_max - (np.arange(h_px, dtype=np.float64) + 0.5) * (H_m / h_px)
        ex_mask = np.zeros((h_px, w_px), dtype=bool)
        for box in excl_boxes:
            s0, s1, zb0, zb1 = [float(v) for v in box[:4]]
            ex_mask |= ((s_grid[None, :] >= min(s0, s1)) & (s_grid[None, :] <= max(s0, s1)) &
                        (z_grid[:, None] >= min(zb0, zb1)) & (z_grid[:, None] <= max(zb0, zb1)))
        excluded_texels = int((ex_mask & (cov_mask > 0)).sum())
        cov_mask[ex_mask] = 0
        fused_lin[ex_mask] = 0.0

    irr_label = "baked irradiance map"
    if bake_irradiance is None and bake_probes_doc is not None:
        bake_irradiance = evaluate_probes_on_wall(bake_probes_doc, e0, e1, nv, z_min, z_max, shape)
        area_tag = (irradiance_meta or {}).get("bake_area")
        irr_label = f"baked SH probe irradiance ({area_tag})" if area_tag else "baked SH probe irradiance"

    albedo_lin, delight_method = delight_wall(
        fused_lin, cov_mask, strength=delight_strength, bake_irradiance=bake_irradiance, irradiance_label=irr_label,
    )
    obs_u8 = linear_to_srgb_u8(fused_lin)
    alb_u8 = linear_to_srgb_u8(albedo_lin)

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack([obs_u8, cov_mask])).save(out_dir / "observed.png")
    Image.fromarray(np.dstack([alb_u8, cov_mask])).save(out_dir / "albedo.png")
    Image.fromarray(cov_mask).save(out_dir / "coverage.png")
    vc_2d = view_count.reshape(h_px, w_px)
    vc_vis = np.clip(vc_2d.astype(np.float32) / max(1.0, float(vc_2d.max())) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(vc_vis).save(out_dir / "views.png")
    irr_file = None
    irr_stats = None
    if bake_irradiance is not None:
        irr_full = cv2.resize(bake_irradiance.astype(np.float32), (w_px, h_px), interpolation=cv2.INTER_LINEAR)
        if irr_full.ndim == 2:
            irr_full = np.repeat(irr_full[..., None], 3, axis=-1)
        med_i = float(np.median(irr_full[cov_mask > 0])) if (cov_mask > 0).any() else float(np.median(irr_full))
        vis_scale = 0.5 / max(med_i, 1e-5)
        irr_u8 = linear_to_srgb_u8(np.clip(irr_full * vis_scale, 0.0, 1.0))
        Image.fromarray(irr_u8).save(out_dir / "irradiance.png")
        irr_file = "irradiance.png"
        irr_stats = dict(
            min_rgb=[round(float(v), 4) for v in irr_full.min(axis=(0, 1))],
            median_rgb=[round(float(v), 4) for v in np.median(irr_full.reshape(-1, 3), axis=0)],
            max_rgb=[round(float(v), 4) for v in irr_full.max(axis=(0, 1))],
        )

    # Held-out appearance verification on the reserved independent unoccluded keyframe!
    held_out_report = None
    if held_out_kf is not None:
        ho_path, ho_rgb, ho_pmask, ho_pboxes = load_frame(held_out_kf)
        ho_fg = fg_grids.get((held_out_kf.get("clip"), held_out_kf["frame"]))
        ho_proj = _project_view(pts3, shape, nv3, held_out_kf, ho_rgb, person_mask=ho_pmask, fg_grid=ho_fg, other_walls=other_walls)
        if ho_proj is not None:
            ho_idx, ho_samp, _, ho_occ = ho_proj
            ho_lin = np.zeros((total_texels, 3), dtype=np.float32)
            ho_vis = np.zeros(total_texels, dtype=bool)
            ho_lin[ho_idx] = ho_samp
            ho_vis[ho_idx] = True
            ho_lin_2d = ho_lin.reshape(h_px, w_px, 3)
            ho_vis_2d = ho_vis.reshape(h_px, w_px)
            mutual = (cov_mask > 0) & ho_vis_2d
            if int(mutual.sum()) >= 100:
                ho_srgb = linear_to_srgb_u8(ho_lin_2d).astype(np.float32) / 255.0
                obs_f = obs_u8.astype(np.float32) / 255.0
                exp_ratio = float(np.mean(ho_srgb[mutual]) / max(float(np.mean(obs_f[mutual])), 1e-5))
                scale_o = float(np.mean(obs_f[mutual]) / max(float(np.mean(ho_srgb[mutual])), 1e-5))
                matched_ho = np.clip(ho_srgb * scale_o, 0.0, 1.0)
                diff_obs = np.abs(obs_f[mutual] - matched_ho[mutual])
                mean_abs = float(np.mean(diff_obs))
                p95_abs = float(np.percentile(diff_obs, 95))
                y_a = (0.2126 * obs_f[mutual, 0] + 0.7152 * obs_f[mutual, 1] + 0.0722 * obs_f[mutual, 2])
                y_b = (0.2126 * matched_ho[mutual, 0] + 0.7152 * matched_ho[mutual, 1] + 0.0722 * matched_ho[mutual, 2])
                corr = 1.0 if (np.std(y_a) < 1e-4 and np.std(y_b) < 1e-4) else (
                    0.0 if (np.std(y_a) < 1e-4 or np.std(y_b) < 1e-4) else float(np.corrcoef(y_a, y_b)[0, 1]))
                ok = bool(mean_abs <= 0.14 and corr >= 0.45)
                ho_u8 = linear_to_srgb_u8(ho_lin_2d)
                ho_u8[~ho_vis_2d] = 28
                obs_bg = obs_u8.copy(); obs_bg[cov_mask == 0] = 28
                alb_bg = alb_u8.copy(); alb_bg[cov_mask == 0] = 28
                sep = np.full((6, w_px, 3), [213, 94, 0], dtype=np.uint8)
                Image.fromarray(np.concatenate([obs_bg, sep, alb_bg, sep, ho_u8], axis=0)).save(out_dir / "heldout-compare.png")
                held_out_report = dict(
                    clip=held_out_kf.get("clip"),
                    frame=held_out_kf["frame"],
                    pts=held_out_kf.get("pts"),
                    time_s=held_out_kf.get("time_s"),
                    image_sha256=digest(ho_path),
                    people_masked=len(ho_pboxes),
                    occluded_texels=ho_occ,
                    mutual_texels=int(mutual.sum()),
                    mutual_coverage_pct=round(float(mutual.sum()) / total_texels * 100.0, 1),
                    exposure_ratio=round(exp_ratio, 3),
                    mean_abs_rgb_01=round(mean_abs, 4),
                    p95_abs_rgb_01=round(p95_abs, 4),
                    luminance_corr=round(corr, 4),
                    within_tolerance=ok,
                    compare_file="heldout-compare.png",
                )

    cov_pct = round(float((cov_mask > 0).sum()) / total_texels * 100.0, 1)
    multi_pct = round(float((vc_2d >= 2).sum()) / total_texels * 100.0, 1)
    verdict = ("pass" if (held_out_report and held_out_report["within_tolerance"] and cov_pct >= 20.0)
               else "review" if (held_out_report and not held_out_report["within_tolerance"])
               else "candidate")
    return dict(
        id=wall_cfg["id"],
        model_object=wall_cfg.get("model_object"),
        verdict=verdict,
        endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                      [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
        inward_normal=[round(float(nv[0]), 5), round(float(nv[1]), 5)],
        size_m=[round(L_m, 3), round(H_m, 3)],
        z_range_m=[z_min, z_max],
        atlas_size=[w_px, h_px],
        pixels_per_metre=round(w_px / L_m, 1),
        coverage_pct=cov_pct,
        multiview_coverage_pct=multi_pct,
        max_views_per_texel=int(vc_2d.max()),
        views_fused=len(used_frames),
        foreground_cloud_points=int(len(fg_pts)) if fg_pts is not None else 0,
        occluded_texels_culled=total_occ_texels,
        prop_excluded_texels=excluded_texels,
        people_boxes_masked=total_people_boxes,
        delight_method=delight_method,
        irradiance_source=irradiance_meta,
        irradiance_stats_linear=irr_stats,
        files=dict(
            observed="observed.png", albedo="albedo.png", coverage="coverage.png", views="views.png",
            **({"irradiance": irr_file} if irr_file else {}),
        ),
        map_sha256=dict(
            observed=digest(out_dir / "observed.png"),
            albedo=digest(out_dir / "albedo.png"),
            coverage=digest(out_dir / "coverage.png"),
        ),
        held_out=held_out_report,
        frames_used=used_frames,
    )


def run_project_stage(cfg, root, work, floor_id, input_path=None, probes_path=None, bake_area=None):
    t0 = time.monotonic()
    project_dir = work.parent
    spec_path = (input_path or (project_dir / "project.json")).resolve(strict=True)
    spec = json.loads(spec_path.read_text())
    floors_spec = spec.get("floors", {})
    if floor_id not in floors_spec:
        raise ValueError(f"Floor '{floor_id}' not configured in {spec_path.name}")
    fcfg = floors_spec[floor_id]
    spec_dir = spec_path.parent

    # Load all reliable keyframes and optional 3D occlusion point clouds from configured tracks.
    keyframes = []
    track_meta = []
    cloud_parts = []
    for tr in fcfg["tracks"]:
        kf_path = (spec_dir / tr["keyframes"]).resolve(strict=True)
        fd_path = (spec_dir / tr["frames_dir"]).resolve(strict=True)
        doc = json.loads(kf_path.read_text())
        rows = doc.get("frames", doc.get("keyframes", doc)) if isinstance(doc, dict) else doc
        rel_frames = [r["frame"] for r in rows if r.get("reliable") is not False and "frame" in r]
        check_metric_certified(work, tr["clip"], frames_used=rel_frames,
                               segment_id=tr.get("segment"), floor_id=floor_id)
        for r in rows:
            entry = dict(r)
            entry.setdefault("clip", tr["clip"])
            entry["_frames_root"] = fd_path
            keyframes.append(entry)
        pts_path = None
        if tr.get("points"):
            pts_path = (spec_dir / tr["points"]).resolve(strict=True)
        else:
            for cand in (kf_path.parent / "points.ply", kf_path.parent.parent / "points.ply"):
                if cand.exists():
                    pts_path = cand.resolve()
                    break
        pts_sha = None
        pts_n = 0
        if pts_path is not None:
            pts_arr = load_points(pts_path)
            if len(pts_arr) > 0:
                cloud_parts.append(pts_arr)
                pts_sha = digest(pts_path)
                pts_n = int(len(pts_arr))
        track_meta.append(dict(
            clip=tr["clip"], keyframes_sha256=digest(kf_path), count=len(rows),
            points_sha256=pts_sha, points_count=pts_n,
        ))
    cloud_pts = np.vstack(cloud_parts) if cloud_parts else None

    # Resolve walls: explicit list in project.json OR loaded from latest geometry plan.json!
    walls_cfg = list(fcfg.get("walls") or [])
    plan_sha = None
    if not walls_cfg:
        plan_rel = fcfg.get("plan")
        if plan_rel:
            plan_path = (spec_dir / plan_rel).resolve(strict=True)
        else:
            candidates = sorted((work / "geometry" / floor_id).glob("run-*/plan.json"),
                                key=lambda p: p.stat().st_mtime_ns, reverse=True)
            if not candidates:
                raise ValueError(f"No walls specified and no geometry plan.json found for {floor_id}")
            plan_path = candidates[0]
        plan_doc = json.loads(plan_path.read_text())
        plan_sha = digest(plan_path)
        z_floor = float(fcfg.get("z_floor_m", plan_doc.get("z_floor_m", 0.0)))
        wall_h = float(fcfg.get("wall_height_m", 2.8))
        for w in plan_doc.get("walls", []):
            if w.get("role") == "cabinet-front":
                continue
            walls_cfg.append(dict(
                id=w["id"],
                endpoints_xy=w.get("extended_endpoints_xy") or w["observed_endpoints_xy"],
                inward_normal=w["inward_normal"],
                z_range_m=[z_floor, z_floor + wall_h],
            ))

    ppm = float(fcfg.get("pixels_per_metre", 256))
    max_edge = int(fcfg.get("max_atlas_edge", 3072))
    delight_strength = float(fcfg.get("delight_strength", 0.45))
    mask_people = bool(fcfg.get("mask_people", True))
    max_views = int(fcfg.get("max_views_per_wall", 16))

    floor_probes_path, floor_irr_meta = _resolve_bake_probes(
        work, floor_id, fcfg, spec_dir, probes_override=probes_path, bake_area_override=bake_area,
    )
    floor_probes_doc = json.loads(floor_probes_path.read_text()) if floor_probes_path else None

    base = work / "project" / floor_id
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as td:
        out = Path(td) / "bundle"
        out.mkdir()
        # Precompute 3D wall quads so each wall culls rays occluded by other walls on the same floor.
        wall_quads = []
        for wcfg in walls_cfg:
            we0 = np.asarray(wcfg["endpoints_xy"][0], dtype=np.float64)
            we1 = np.asarray(wcfg["endpoints_xy"][1], dtype=np.float64)
            wL = float(np.linalg.norm(we1 - we0))
            wtd = (we1 - we0) / max(wL, 1e-6)
            wnv = np.asarray(wcfg["inward_normal"], dtype=np.float64)
            wnv = wnv / np.linalg.norm(wnv)
            wall_quads.append((we0, wtd, wL, wnv, float(wcfg["z_range_m"][0]), float(wcfg["z_range_m"][1])))
        wall_reports = []
        for wi, wcfg in enumerate(walls_cfg):
            bake_irr = None
            w_probes_doc = floor_probes_doc
            w_irr_meta = floor_irr_meta
            if wcfg.get("bake_irradiance"):
                irr_path = (spec_dir / wcfg["bake_irradiance"]).resolve(strict=True)
                bake_irr = np.asarray(Image.open(irr_path).convert("RGB"), dtype=np.float32) / 255.0
                w_probes_doc = None
                w_irr_meta = dict(kind="wall_irradiance_png", path=str(irr_path), sha256=digest(irr_path))
            elif wcfg.get("bake_probes"):
                wp = (spec_dir / wcfg["bake_probes"]).resolve(strict=True)
                w_probes_doc = json.loads(wp.read_text())
                w_irr_meta = dict(kind="wall_probes_json", path=str(wp), sha256=digest(wp))
            first_root = keyframes[0]["_frames_root"] if keyframes else None
            other_w = [q for j, q in enumerate(wall_quads) if j != wi]
            wrep = project_wall(
                wcfg, keyframes, first_root, out / wcfg["id"],
                ppm=ppm, max_edge=max_edge, delight_strength=delight_strength,
                mask_people=mask_people, max_views=max_views, bake_irradiance=bake_irr,
                bake_probes_doc=w_probes_doc, irradiance_meta=w_irr_meta,
                cloud_pts=cloud_pts, other_walls=other_w,
            )
            wall_reports.append(wrep)
        failed = any(w["verdict"] == "review" for w in wall_reports)
        all_pass = bool(wall_reports) and all(w["verdict"] == "pass" for w in wall_reports)
        verdict = "review" if failed else ("pass" if all_pass else "candidate")
        report = dict(
            schema="capture-wall-projection-v1",
            project=cfg["id"],
            floor=floor_id,
            config_sha256=config_digest(cfg),
            spec_sha256=digest(spec_path),
            plan_sha256=plan_sha,
            bake_irradiance=floor_irr_meta,
            elapsed_s=round(time.monotonic() - t0, 3),
            verdict=verdict,
            tracks=track_meta,
            walls=wall_reports,
        )
        write_report(out / "projection.json", report)
        final = base / ("run-" + uuid4().hex[:12])
        out.rename(final)

    summary_bits = [
        f"{w['id']} ({w['atlas_size'][0]}x{w['atlas_size'][1]}, cov {w['coverage_pct']}%, "
        f"ho={w['held_out']['mean_abs_rgb_01'] if w['held_out'] else 'none'}/{w['held_out']['luminance_corr'] if w['held_out'] else 'none'}, {w['verdict']})"
        for w in wall_reports
    ]
    print(f"project ({floor_id}): {verdict}; {'; '.join(summary_bits)}; {final / 'projection.json'}", flush=True)
    if verdict == "review":
        raise ValueError(f"Wall projection held-out check requires review: {final / 'projection.json'}")
    return final / "projection.json"
