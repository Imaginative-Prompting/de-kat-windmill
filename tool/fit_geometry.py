"""Fit vertical RANSAC wall planes, corner intersections and inventory openings from a reliable track cloud."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ingest import config_digest, digest, write_report
from world import check_metric_certified

# Okabe-Ito colour-blind-safe palette (RGB).
OI_DARK_BLUE = (0, 114, 178)
OI_SKY = (86, 180, 233)
OI_ORANGE = (230, 159, 0)
OI_VERMILION = (213, 94, 0)
OI_GREEN = (0, 158, 115)
OI_PURPLE = (204, 121, 167)


def load_points(path):
    """Load world-space XYZ points from binary/ASCII PLY, .npy, or JSON [[x,y,z], ...]."""
    suf = path.suffix.lower()
    if suf == ".npy":
        arr = np.load(path)
        return np.asarray(arr[:, :3], dtype=np.float64)
    if suf == ".json":
        data = json.loads(path.read_text())
        arr = data["points"] if isinstance(data, dict) else data
        return np.asarray(arr, dtype=np.float64)[:, :3]
    if suf != ".ply":
        raise ValueError(f"Unsupported point cloud format: {path.name}")
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"{path.name}: malformed PLY header")
    header = raw[:idx].decode("ascii", errors="replace").splitlines()
    fmt = None
    count = 0
    props = []
    in_vertex = False
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                count = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            props.append((parts[1], parts[2]))
    body = raw[idx + len(marker):]
    if fmt == "ascii":
        rows = []
        for line in body.decode("ascii").splitlines()[:count]:
            vals = line.split()
            if len(vals) >= 3:
                rows.append((float(vals[0]), float(vals[1]), float(vals[2])))
        return np.asarray(rows, dtype=np.float64)
    if fmt != "binary_little_endian":
        raise ValueError(f"{path.name}: unsupported PLY format {fmt}")
    type_map = {
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
        "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
        "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
        "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
    }
    dt = np.dtype([(name, type_map[ptype]) for ptype, name in props])
    arr = np.frombuffer(body, dtype=dt, count=count)
    return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)


def load_reliable_cameras(path, clip_id, z_floor=None):
    """Load reliable world-space cameras keyed by zero-based presentation frame ordinal."""
    doc = json.loads(path.read_text())
    entries = doc.get("frames") if isinstance(doc, dict) else doc
    if entries is None:
        entries = doc.get("cameras", [])
    if isinstance(entries, dict):
        entries = list(entries.values())
    reliable = {}
    total = 0
    for c in entries:
        if not isinstance(c, dict):
            continue
        total += 1
        if c.get("reliable") is False or c.get("registered") is False or c.get("aligned") is False:
            continue
        if not c.get("pos") or c.get("frame") is None:
            continue
        if z_floor is not None:
            cz = float(c["pos"][2])
            if not (z_floor - 0.5 <= cz <= z_floor + 3.2):
                continue
        row = dict(c)
        row.setdefault("clip", clip_id)
        reliable[int(c["frame"])] = row
    return reliable, total


def _contiguous_runs(proj, z_vals, bin_m=0.20, min_pts=2, max_gap_bins=7, min_bin_z=0.35):
    if len(proj) < 12:
        return []
    p0, p1 = float(proj.min()), float(proj.max())
    nb = max(1, int(math.ceil((p1 - p0) / bin_m)))
    bi = np.clip(((proj - p0) / bin_m).astype(int), 0, nb - 1)
    cnt = np.bincount(bi, minlength=nb)
    occ = np.zeros(nb, dtype=bool)
    for b in np.where(cnt >= min_pts)[0]:
        zb = z_vals[bi == b]
        if float(zb.max() - zb.min()) >= min_bin_z:
            occ[b] = True
    runs, i = [], 0
    while i < nb:
        if not occ[i]:
            i += 1
            continue
        s = last = i
        i += 1
        while i < nb:
            if occ[i]:
                last = i
                i += 1
            elif i - last <= max_gap_bins:
                i += 1
            else:
                break
        runs.append((p0 + s * bin_m, p0 + (last + 1) * bin_m))
    return runs


def _planar_split_runs(sub_xy, sub_z, nv, td, d0, bin_m=0.20, min_pts=2, max_gap_bins=6, min_bin_z=0.35):
    """Split out locally planar wall runs by rejecting bins overwhelmed by adjacent 3D volumetric clutter."""
    dn = (sub_xy @ nv) - d0
    core_m = np.abs(dn) <= 0.065
    if int(core_m.sum()) < 10:
        return []
    proj_c = sub_xy[core_m] @ td
    z_c = sub_z[core_m]
    p0, p1 = float(proj_c.min()), float(proj_c.max())
    nb = max(1, int(math.ceil((p1 - p0) / bin_m)))
    bi_c = np.clip(((proj_c - p0) / bin_m).astype(int), 0, nb - 1)
    cnt_c = np.bincount(bi_c, minlength=nb)
    flank_m = (np.abs(dn) > 0.085) & (np.abs(dn) <= 0.30)
    cnt_f = np.zeros(nb, dtype=int)
    if flank_m.any():
        pf = sub_xy[flank_m] @ td
        in_f = (pf >= p0) & (pf <= p1)
        if in_f.any():
            cnt_f = np.bincount(np.clip(((pf[in_f] - p0) / bin_m).astype(int), 0, nb - 1), minlength=nb)
    occ = np.zeros(nb, dtype=bool)
    for b in np.where(cnt_c >= min_pts)[0]:
        if cnt_f[b] >= 4 and (cnt_c[b] / 0.13) < 1.3 * (cnt_f[b] / 0.43):
            continue
        zb = z_c[bi_c == b]
        if float(zb.max() - zb.min()) >= min_bin_z:
            occ[b] = True
    runs, i = [], 0
    while i < nb:
        if not occ[i]:
            i += 1
            continue
        s = last = i
        i += 1
        while i < nb:
            if occ[i]:
                last = i
                i += 1
            elif i - last <= max_gap_bins:
                i += 1
            else:
                break
        runs.append((p0 + s * bin_m, p0 + (last + 1) * bin_m))
    return runs


def _cameras_cross(e0, e1, cam_xy, margin=0.22):
    if len(cam_xy) == 0:
        return False
    v = e1 - e0
    L = float(np.linalg.norm(v))
    if L < 1e-3:
        return True
    td = v / L
    nd = np.array([-td[1], td[0]])
    rel = cam_xy - e0
    s = rel @ td
    d = rel @ nd
    in_s = (s >= 0.15) & (s <= L - 0.15)
    pos = int(np.sum(in_s & (d > margin)))
    neg = int(np.sum(in_s & (d < -margin)))
    on_wall = int(np.sum(in_s & (np.abs(d) < 0.16)))
    min_cross = max(2, min(6, len(cam_xy) // 40))
    return (pos >= min_cross and neg >= min_cross) or on_wall >= max(3, min(8, len(cam_xy) // 30))


def _eval_slab(raw_xy, raw_z, z_lo, z_hi, e0, e1, nv_in, core_tol=0.06):
    L = float(np.linalg.norm(e1 - e0))
    td = (e1 - e0) / max(L, 1e-9)
    s = (raw_xy - e0) @ td
    d = (raw_xy - e0) @ nv_in
    in_s = (s >= 0.0) & (s <= L)
    core = np.sum(in_s & (np.abs(d) <= 0.05)) / 0.10
    front = np.sum(in_s & (d > 0.08) & (d <= 0.30)) / 0.22
    back = np.sum(in_s & (d < -0.08) & (d >= -0.30)) / 0.22
    flank = (front + back) / 2.0
    contrast = float(core / max(flank, 1.0))
    front_ratio = float(core / max(front, 1.0))
    cm = in_s & (np.abs(d) <= core_tol)
    n = int(cm.sum())
    if n == 0:
        return dict(inliers=0, rms_cm=99.0, p90_cm=99.0, contrast=0.0, front_ratio=0.0,
                    fill=0.0, z_range_m=[z_lo, z_hi])
    sc, zc = s[cm], raw_z[cm]
    nb_s = max(1, int(math.ceil(L / 0.20)))
    nb_z = max(1, int(math.ceil(max(0.3, z_hi - z_lo) / 0.30)))
    occ = len(set(zip(np.clip((sc / 0.20).astype(int), 0, nb_s - 1),
                      np.clip(((zc - z_lo) / 0.30).astype(int), 0, nb_z - 1))))
    fill = float(occ / (nb_s * nb_z))
    rms_cm = float(np.sqrt(np.mean(d[cm] ** 2)) * 100.0)
    p90_cm = float(np.percentile(np.abs(d[cm]), 90) * 100.0)
    return dict(inliers=n, rms_cm=round(rms_cm, 2), p90_cm=round(p90_cm, 2),
                contrast=round(contrast, 2), front_ratio=round(front_ratio, 2),
                fill=round(fill, 3), z_range_m=[round(float(zc.min()), 3), round(float(zc.max()), 3)])


def _local_uv(xy, frame_cfg):
    if not frame_cfg:
        return None
    th = math.radians(float(frame_cfg["bearing_deg"]))
    ox, oy = frame_cfg.get("origin_xy", [0.0, 0.0])
    dx, dy = float(xy[0]) - ox, float(xy[1]) - oy
    u = dx * math.cos(th) + dy * math.sin(th)
    v = -dx * math.sin(th) + dy * math.cos(th)
    return [round(u, 3), round(v, 3)]


def _build_traj_segs(cameras_by_clip, max_frame_gap=10, max_step_m=1.2):
    """Build consecutive reliable camera XY segments for true non-crossing wall checks."""
    sp0, sp1 = [], []
    for cam_map in cameras_by_clip.values():
        f_sorted = sorted(cam_map.keys())
        for i in range(len(f_sorted) - 1):
            if f_sorted[i + 1] - f_sorted[i] > max_frame_gap:
                continue
            p0 = np.asarray(cam_map[f_sorted[i]]["pos"][:2], dtype=np.float64)
            p1 = np.asarray(cam_map[f_sorted[i + 1]]["pos"][:2], dtype=np.float64)
            if float(np.linalg.norm(p1 - p0)) <= max_step_m:
                sp0.append(p0)
                sp1.append(p1)
    if not sp0:
        return None
    return (np.asarray(sp0, dtype=np.float64), np.asarray(sp1, dtype=np.float64))


def _recompute_corners_and_spans(walls, corner_max_ext_m=3.5, local_frame=None):
    """Compute wall-wall corner intersections and update extended_endpoints_xy / extended_span_m."""
    corners = []
    ext_bounds = {w["id"]: [0.0, w["length_m"]] for w in walls}
    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            wi, wj = walls[i], walls[j]
            if wi["role"] == "cabinet-front" or wj["role"] == "cabinet-front":
                continue
            ang_deg = math.degrees(math.acos(float(np.clip(abs(wi["_nv"] @ wj["_nv"]), 0.0, 1.0))))
            if not (55.0 <= ang_deg <= 125.0):
                continue
            A = np.vstack([wi["_nv"], wj["_nv"]])
            b = np.array([wi["_nv"] @ wi["_e0"], wj["_nv"] @ wj["_e0"]])
            xy_c = np.linalg.solve(A, b)
            si = float((xy_c - wi["_e0"]) @ wi["_td"])
            sj = float((xy_c - wj["_e0"]) @ wj["_td"])
            ext_i = max(0.0, -si, si - wi["length_m"])
            ext_j = max(0.0, -sj, sj - wj["length_m"])
            if max(ext_i, ext_j) <= corner_max_ext_m:
                c_entry = dict(
                    id=f"corner-{len(corners) + 1}",
                    walls=[wi["id"], wj["id"]],
                    xy_m=[round(float(xy_c[0]), 3), round(float(xy_c[1]), 3)],
                    angle_deg=round(ang_deg, 1),
                    extrapolation_m=[round(ext_i, 3), round(ext_j, 3)],
                )
                if local_frame:
                    c_entry["local_uv"] = _local_uv(xy_c, local_frame)
                corners.append(c_entry)
                ext_bounds[wi["id"]][0] = min(ext_bounds[wi["id"]][0], si)
                ext_bounds[wi["id"]][1] = max(ext_bounds[wi["id"]][1], si)
                ext_bounds[wj["id"]][0] = min(ext_bounds[wj["id"]][0], sj)
                ext_bounds[wj["id"]][1] = max(ext_bounds[wj["id"]][1], sj)

    for w in walls:
        s0, s1 = ext_bounds[w["id"]]
        xe0 = w["_e0"] + s0 * w["_td"]
        xe1 = w["_e0"] + s1 * w["_td"]
        w["extended_endpoints_xy"] = [[round(float(xe0[0]), 3), round(float(xe0[1]), 3)],
                                      [round(float(xe1[0]), 3), round(float(xe1[1]), 3)]]
        w["extended_span_m"] = [round(s0, 3), round(s1, 3)]
        if local_frame:
            uv0, uv1 = _local_uv(w["_e0"], local_frame), _local_uv(w["_e1"], local_frame)
            w["local_uv"] = dict(observed=[uv0, uv1],
                                 u_range=[round(min(uv0[0], uv1[0]), 3), round(max(uv0[0], uv1[0]), 3)],
                                 v_range=[round(min(uv0[1], uv1[1]), 3), round(max(uv0[1], uv1[1]), 3)])
    return corners


def fit_walls_from_cloud(pts, cam_xy, z_floor=0.0, height_band=(0.40, 2.60), params=None, local_frame=None, traj_segs=None):
    """Extract vertical wall planes from a reliable 3D world cloud via multi-angle Hough + trimmed PCA."""
    cfg = {
        "voxel_m": 0.06,
        "min_length_m": 1.25,
        "min_inliers": 200,
        "max_rms_cm": 4.5,
        "min_fill": 0.30,
        "min_contrast": 2.8,
        "min_front_ratio": 10.0,
        "inlier_tol_m": 0.06,
        "slab_clear_m": 0.14,
        "max_walls": 14,
        "corner_max_ext_m": 3.5,
        "max_gap_bins": 7,
        **(params or {}),
    }
    z_lo = z_floor + float(height_band[0])
    z_hi = z_floor + float(height_band[1])
    band = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)]
    if len(band) < cfg["min_inliers"]:
        raise ValueError(f"Only {len(band)} cloud points in wall height band [{z_lo:.2f}, {z_hi:.2f}] m")
    raw_xy, raw_z = band[:, :2], band[:, 2]

    # 3D voxel downsampling so dense close-up areas do not drown out sparse boundary walls.
    vox = np.floor(band / cfg["voxel_m"]).astype(np.int64)
    _, uidx = np.unique(vox, axis=0, return_index=True)
    vp = band[uidx]

    # Filter to vertically tall columns (0.20 m XY cells with >= 0.55 m vertical span).
    cxy = np.floor(vp[:, :2] / 0.20).astype(np.int64)
    cells = {}
    for i, (cx, cy) in enumerate(cxy):
        cells.setdefault((int(cx), int(cy)), []).append(i)
    tall_idx = [i for idxs in cells.values()
                if len(idxs) >= 3 and (vp[idxs, 2].max() - vp[idxs, 2].min()) >= 0.55
                for i in idxs]
    tvp = vp[tall_idx] if len(tall_idx) >= 60 else vp

    cam_med = np.median(cam_xy, axis=0) if len(cam_xy) else np.median(raw_xy, axis=0)
    n_ang = 90
    angles = np.linspace(0.0, math.pi, n_ang, endpoint=False)
    N_mat = np.column_stack([np.cos(angles), np.sin(angles)])
    T_mat = np.column_stack([-np.sin(angles), np.cos(angles)])

    min_vox = max(25, min(55, cfg["min_inliers"] // 4))
    active = np.ones(len(tvp), dtype=bool)
    walls = []

    passes = [
        ("dense", min_vox, cfg["min_inliers"], cfg["max_rms_cm"], cfg["min_fill"], cfg["min_contrast"], True),
        ("sparse", max(20, min_vox // 2), max(75, cfg["min_inliers"] // 3), min(3.5, cfg["max_rms_cm"]),
         min(0.24, cfg["min_fill"]), max(6.0, cfg["min_contrast"] * 2.0), False),
    ]
    for pass_name, p_min_vox, p_min_inl, p_max_rms, p_min_fill, p_min_con, allow_fr in passes:
        while len(walls) < cfg["max_walls"]:
            idx = np.where(active)[0]
            if len(idx) < p_min_vox:
                break
            sub_xy = tvp[idx, :2]
            sub_z = tvp[idx, 2]
            proj_all = sub_xy @ N_mat.T
            peaks = []
            for ai in range(n_ang):
                col = proj_all[:, ai]
                cmin = float(col.min())
                bins = np.floor((col - cmin) / 0.08).astype(int)
                bc = np.bincount(bins)
                for b in range(len(bc)):
                    if bc[b] < p_min_vox:
                        continue
                    if (b > 0 and bc[b] < bc[b - 1]) or (b + 1 < len(bc) and bc[b] < bc[b + 1]):
                        continue
                    peaks.append((int(bc[b]), ai, cmin + (b + 0.5) * 0.08))
            peaks.sort(reverse=True)
            tested = []
            best = None
            for _, ai, d0 in peaks:
                nv, td = N_mat[ai], T_mat[ai]
                if any(abs(nv @ tn) > 0.996 and abs(d0 - td0 * np.sign(nv @ tn)) < 0.18 for tn, td0 in tested):
                    continue
                tested.append((nv, d0))
                inl = np.abs(proj_all[:, ai] - d0) <= 0.065
                if int(inl.sum()) < p_min_vox:
                    continue
                runs = _contiguous_runs(sub_xy[inl] @ td, sub_z[inl], max_gap_bins=cfg["max_gap_bins"])
                extra_split_checked = False
                for r0, r1 in list(runs):
                    L = r1 - r0
                    if L < cfg["min_length_m"]:
                        continue
                    seg_m = inl & (sub_xy @ td >= r0) & (sub_xy @ td <= r1)
                    if int(seg_m.sum()) < p_min_vox:
                        continue
                    e0 = d0 * nv + r0 * td
                    e1 = d0 * nv + r1 * td
                    if _cameras_cross(e0, e1, cam_xy):
                        continue
                    nv_in = nv if (cam_med - 0.5 * (e0 + e1)) @ nv >= 0 else -nv
                    st = _eval_slab(raw_xy, raw_z, z_lo, z_hi, e0, e1, nv_in, cfg["inlier_tol_m"])
                    is_sharp = (st["contrast"] >= p_min_con) or (
                        allow_fr and st["front_ratio"] >= cfg["min_front_ratio"] and st["fill"] >= 0.45)
                    if not is_sharp and L >= 2.5 and not extra_split_checked:
                        # A sharp interior wall may have been glued to adjacent 3D clutter; try locally-planar splitting.
                        extra_split_checked = True
                        near_p = np.abs(proj_all[:, ai] - d0) <= 0.35
                        for sr0, sr1 in _planar_split_runs(sub_xy[near_p], sub_z[near_p], nv, td, d0, max_gap_bins=6):
                            sL = sr1 - sr0
                            if sL < cfg["min_length_m"]:
                                continue
                            s_seg = inl & (sub_xy @ td >= sr0) & (sub_xy @ td <= sr1)
                            if int(s_seg.sum()) < p_min_vox:
                                continue
                            se0 = d0 * nv + sr0 * td
                            se1 = d0 * nv + sr1 * td
                            if _cameras_cross(se0, se1, cam_xy):
                                continue
                            snv_in = nv if (cam_med - 0.5 * (se0 + se1)) @ nv >= 0 else -nv
                            sst = _eval_slab(raw_xy, raw_z, z_lo, z_hi, se0, se1, snv_in, cfg["inlier_tol_m"])
                            if (sst["inliers"] >= p_min_inl and sst["rms_cm"] <= p_max_rms
                                    and sst["fill"] >= p_min_fill and sst["contrast"] >= p_min_con):
                                sscore = min(sst["contrast"], 8.0) * math.sqrt(sst["inliers"]) * sst["fill"] * (1.0 + 0.25 * min(sL, 8.0))
                                if best is None or sscore > best[0]:
                                    best = (sscore, nv, td, d0, sr0, sr1)
                        continue
                    if st["inliers"] < p_min_inl or st["rms_cm"] > p_max_rms or st["fill"] < p_min_fill:
                        continue
                    if not is_sharp:
                        continue
                    score = min(st["contrast"], 8.0) * math.sqrt(st["inliers"]) * st["fill"] * (1.0 + 0.25 * min(L, 8.0))
                    if best is None or score > best[0]:
                        best = (score, nv, td, d0, r0, r1)
            if best is None:
                break
            _, nv, td, d0, r0, r1 = best
            e0_i = d0 * nv + r0 * td
            e1_i = d0 * nv + r1 * td
            L_i = float(np.linalg.norm(e1_i - e0_i))
            s_raw = (raw_xy - e0_i) @ td
            d_raw = np.abs((raw_xy - e0_i) @ nv)
            m_raw = (s_raw >= -0.15) & (s_raw <= L_i + 0.15) & (d_raw <= 0.08)
            for tol in (0.07, cfg["inlier_tol_m"]):
                pts_m = raw_xy[m_raw]
                if len(pts_m) < 20:
                    break
                mean = pts_m.mean(axis=0)
                _, _, vt = np.linalg.svd(pts_m - mean, full_matrices=False)
                td = vt[0]
                nv = np.array([-td[1], td[0]])
                s_lo = min((e0_i - mean) @ td, (e1_i - mean) @ td)
                s_hi = max((e0_i - mean) @ td, (e1_i - mean) @ td)
                s_raw = (raw_xy - mean) @ td
                d_raw = np.abs((raw_xy - mean) @ nv)
                m_raw = (s_raw >= s_lo - 0.15) & (s_raw <= s_hi + 0.15) & (d_raw <= tol)
            f_pts = raw_xy[m_raw]
            if len(f_pts) < p_min_inl:
                break
            sp = (f_pts - mean) @ td
            e0 = mean + float(np.percentile(sp, 1)) * td
            e1 = mean + float(np.percentile(sp, 99)) * td
            L = float(np.linalg.norm(e1 - e0))
            if L < cfg["min_length_m"]:
                break
            td = (e1 - e0) / L
            nv_in = nv if (cam_med - 0.5 * (e0 + e1)) @ nv >= 0 else -nv
            st = _eval_slab(raw_xy, raw_z, z_lo, z_hi, e0, e1, nv_in, cfg["inlier_tol_m"])
            walls.append(dict(
                id=f"wall-{len(walls) + 1}",
                _e0=e0, _e1=e1, _td=td, _nv=nv_in,
                observed_endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                                       [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
                extended_endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                                       [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
                inward_normal=[round(float(nv_in[0]), 5), round(float(nv_in[1]), 5)],
                plane_offset_m=round(float(nv_in @ e0), 4),
                length_m=round(L, 3),
                role="boundary",
                **st,
            ))
            sa = (tvp[:, :2] - e0) @ td
            da = np.abs((tvp[:, :2] - e0) @ nv_in)
            active &= ~((sa >= -0.15) & (sa <= L + 0.15) & (da <= cfg["slab_clear_m"]))

    # Classify parallel cabinet fronts (0.20..0.60 m proud of a longer parallel wall) vs interior/boundary walls.
    for i, wi in enumerate(walls):
        for j, wj in enumerate(walls):
            if i == j:
                continue
            if abs(wi["_nv"] @ wj["_nv"]) < math.cos(math.radians(10.0)):
                continue
            mid_i = 0.5 * (wi["_e0"] + wi["_e1"])
            proud = float((mid_i - wj["_e0"]) @ wj["_nv"])
            if not (0.18 <= proud <= 0.65):
                continue
            s0 = float((wi["_e0"] - wj["_e0"]) @ wj["_td"])
            s1 = float((wi["_e1"] - wj["_e0"]) @ wj["_td"])
            overlap = min(max(s0, s1), wj["length_m"]) - max(min(s0, s1), 0.0)
            if overlap >= 0.8 and wj["inliers"] >= wi["inliers"] * 0.8:
                wi["role"] = "cabinet-front"
                wi["host_wall"] = wj["id"]
                wi["proud_m"] = round(proud, 3)
                break

    corners = _recompute_corners_and_spans(walls, cfg["corner_max_ext_m"], local_frame=local_frame)

    # Dominant axis (weighted circular mean of 2*angle mod pi).
    dom_deg = None
    if walls:
        ang_w = np.array([math.atan2(w["_td"][1], w["_td"][0]) % (math.pi / 2) for w in walls])
        wts = np.array([w["inliers"] for w in walls], dtype=float)
        dom_deg = round(math.degrees(0.25 * math.atan2(np.sum(wts * np.sin(4 * ang_w)),
                                                       np.sum(wts * np.cos(4 * ang_w)))) % 90.0, 2)
    return walls, corners, dom_deg, band


def _ray_from_pixel(cam, px, py, img_w, img_h):
    u = px * (cam["width"] / img_w)
    v = py * (cam["height"] / img_h)
    K = np.array(cam["K"], dtype=np.float64)
    dist = np.array(cam.get("distCoeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    pt = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64), K, dist)[0, 0]
    ray_cam = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    R, _ = cv2.Rodrigues(np.array(cam["rvec"], dtype=np.float64))
    ray_world = R.T @ ray_cam
    ray_world /= np.linalg.norm(ray_world)
    return np.array(cam["pos"], dtype=np.float64), ray_world


def _is_removed_item(it):
    if str(it.get("status", "")).lower() == "removed":
        return True
    if str(it.get("plan_status", "")).lower() == "removed":
        return True
    mod = it.get("model")
    if isinstance(mod, dict) and str(mod.get("status", "")).lower() == "removed":
        return True
    return False


def _fit_contact_walls(inventory_docs, walls, cameras_by_clip, band_pts, z_floor=0.0, height_band=(0.40, 2.60),
                       cam_xy=None, traj_segs=None, local_frame=None, opening_points=None):
    """Add cloud-verified sparse walls or collinear multi-door contact-inferred walls for unhosted reliable doors."""
    if not inventory_docs and not opening_points:
        return []
    host_walls = [w for w in walls if w["role"] != "cabinet-front"]
    unhosted = []  # list of dicts: {id, pts_xy (N,2), cam_pos (M,2)}
    items = []
    if inventory_docs:
        items = list(inventory_docs[0][1].get("items", []))

    for it in items:
        if it.get("kind") != "door" or _is_removed_item(it):
            continue
        iid = it["id"]
        cand_pps = [p for p in it.get("plan_points", []) if isinstance(p.get("frame"), int)]
        if opening_points and iid in opening_points:
            cand_pps.extend(p for p in opening_points[iid] if isinstance(p.get("frame"), int))
        fpts, cpos = [], []
        for pp in cand_pps:
            clip = str(pp.get("clip", "")).removesuffix(".mov").removesuffix(".mp4")
            cam = cameras_by_clip.get(clip, {}).get(pp["frame"])
            if not cam:
                continue
            iw, ih = pp["image_size"]
            row_fpts = []
            for px, py in pp["pixels"]:
                orig, rd = _ray_from_pixel(cam, px, py, iw, ih)
                if rd[2] < -0.02:
                    t_fl = (z_floor - orig[2]) / rd[2]
                    if 0.3 < t_fl < 20.0:
                        row_fpts.append(orig[:2] + t_fl * rd[:2])
            if len(row_fpts) >= 2:
                fpts.extend(row_fpts)
                cpos.append(np.asarray(cam["pos"][:2], dtype=np.float64))
        if len(fpts) < 2:
            continue
        pts_arr = np.asarray(fpts, dtype=np.float64)
        mid = pts_arr.mean(axis=0)
        # Check whether an existing wall already lies within 0.32 m of these floor contacts.
        near_existing = False
        for w in host_walls:
            s_lo, s_hi = w["extended_span_m"]
            s_m = float((mid - w["_e0"]) @ w["_td"])
            d_m = float(np.mean(np.abs((pts_arr - w["_e0"]) @ w["_nv"])))
            if d_m <= 0.32 and (s_lo - 1.0 <= s_m <= s_hi + 1.0):
                near_existing = True
                break
        if not near_existing:
            unhosted.append(dict(id=iid, pts=pts_arr, cams=np.asarray(cpos, dtype=np.float64)))

    if not unhosted:
        return []

    raw_xy = band_pts[:, :2] if len(band_pts) else np.zeros((0, 2), dtype=np.float64)
    raw_z = band_pts[:, 2] if len(band_pts) else np.zeros((0,), dtype=np.float64)
    z_lo = z_floor + float(height_band[0])
    z_hi = z_floor + float(height_band[1])
    cam_xy_arr = cam_xy if cam_xy is not None else np.zeros((0, 2), dtype=np.float64)
    added = []
    remaining = []

    # Exclude cloud points already belonging to an existing fitted wall so sparse contact-guided fitting stays clean.
    free_mask = np.ones(len(raw_xy), dtype=bool)
    for w in host_walls:
        sw = (raw_xy - w["_e0"]) @ w["_td"]
        dw = np.abs((raw_xy - w["_e0"]) @ w["_nv"])
        free_mask &= ~((sw >= -0.15) & (sw <= w["length_m"] + 0.15) & (dw <= 0.14))
    free_xy = raw_xy[free_mask]

    # Pass A: Check whether each unhosted door's floor-contact line is supported by >= 45 sharp free cloud points.
    for item in unhosted:
        pts_d = item["pts"]
        mean = pts_d.mean(axis=0)
        _, _, vt = np.linalg.svd(pts_d - mean, full_matrices=False)
        td = vt[0]
        nv = np.array([-td[1], td[0]])
        cam_avg = item["cams"].mean(axis=0)
        if (cam_avg - mean) @ nv < 0:
            nv = -nv
        if len(free_xy) >= 45:
            s_c = (free_xy - mean) @ td
            d_c = np.abs((free_xy - mean) @ nv)
            m = (s_c >= -1.8) & (s_c <= 1.8) & (d_c <= 0.25)
            if int(m.sum()) >= 45:
                pm = free_xy[m]
                for tol in (0.14, 0.08):
                    if len(pm) < 40:
                        break
                    m2 = pm.mean(axis=0)
                    _, _, vt2 = np.linalg.svd(pm - m2, full_matrices=False)
                    td2 = vt2[0]
                    nv2 = np.array([-td2[1], td2[0]])
                    if (cam_avg - m2) @ nv2 < 0:
                        nv2 = -nv2
                    s2 = (free_xy - m2) @ td2
                    d2 = np.abs((free_xy - m2) @ nv2)
                    s_lo_c, s_hi_c = float(np.percentile((pm - m2) @ td2, 1)), float(np.percentile((pm - m2) @ td2, 99))
                    pm = free_xy[(s2 >= s_lo_c - 0.25) & (s2 <= s_hi_c + 0.25) & (d2 <= tol)]
                if len(pm) >= 45:
                    m2 = pm.mean(axis=0)
                    _, _, vt2 = np.linalg.svd(pm - m2, full_matrices=False)
                    td2 = vt2[0]
                    nv2 = np.array([-td2[1], td2[0]])
                    if (cam_avg - m2) @ nv2 < 0:
                        nv2 = -nv2
                    sp = (pm - m2) @ td2
                    sd = (pts_d - m2) @ td2
                    s_start = min(float(np.percentile(sp, 1)), float(sd.min()) - 0.25)
                    s_end = max(float(np.percentile(sp, 99)), float(sd.max()) + 0.25)
                    e0 = m2 + s_start * td2
                    e1 = m2 + s_end * td2
                    L = float(np.linalg.norm(e1 - e0))
                    td2 = (e1 - e0) / max(L, 1e-6)
                    door_resid = float(np.mean(np.abs((pts_d - e0) @ nv2)))
                    st = _eval_slab(raw_xy, raw_z, z_lo, z_hi, e0, e1, nv2, 0.08)
                    if (L >= 1.25 and door_resid <= 0.30 and st["inliers"] >= 45
                            and st["rms_cm"] <= 4.5 and st["contrast"] >= 2.5
                            and not _cameras_cross(e0, e1, cam_xy_arr)):
                        w = dict(
                            id=f"wall-{len(walls) + len(added) + 1}",
                            _e0=e0, _e1=e1, _td=td2, _nv=nv2,
                            observed_endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                                                   [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
                            extended_endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                                                   [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
                            inward_normal=[round(float(nv2[0]), 5), round(float(nv2[1]), 5)],
                            plane_offset_m=round(float(nv2 @ e0), 4),
                            length_m=round(L, 3),
                            role="boundary",
                            source="cloud_contact_guided",
                            guided_by=[item["id"]],
                            **st,
                        )
                        added.append(w)
                        continue
        remaining.append(item)

    # Pass B: Group remaining unhosted doors with collinear multi-frame floor contacts into a contact-inferred wall.
    used = set()
    for i, a in enumerate(remaining):
        if i in used:
            continue
        group = [i]
        for j in range(i + 1, len(remaining)):
            if j in used:
                continue
            comb = np.vstack([remaining[k]["pts"] for k in group + [j]])
            mean = comb.mean(axis=0)
            _, _, vt = np.linalg.svd(comb - mean, full_matrices=False)
            td = vt[0]
            nv = np.array([-td[1], td[0]])
            rms = float(np.sqrt(np.mean(((comb - mean) @ nv) ** 2)))
            max_r = float(np.max(np.abs((comb - mean) @ nv)))
            if rms <= 0.14 and max_r <= 0.28:
                group.append(j)
        if len(group) < 2:
            continue
        comb = np.vstack([remaining[k]["pts"] for k in group])
        cams = np.vstack([remaining[k]["cams"] for k in group])
        mean = comb.mean(axis=0)
        _, _, vt = np.linalg.svd(comb - mean, full_matrices=False)
        td = vt[0]
        nv = np.array([-td[1], td[0]])
        if (cams.mean(axis=0) - mean) @ nv < 0:
            nv = -nv
        sp = (comb - mean) @ td
        e0 = mean + (float(sp.min()) - 0.35) * td
        e1 = mean + (float(sp.max()) + 0.35) * td
        L = float(np.linalg.norm(e1 - e0))
        if L < 1.35 or _cameras_cross(e0, e1, cam_xy_arr):
            continue
        td = (e1 - e0) / L
        resid_cm = np.abs((comb - e0) @ nv) * 100.0
        w = dict(
            id=f"wall-{len(walls) + len(added) + 1}",
            _e0=e0, _e1=e1, _td=td, _nv=nv,
            observed_endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                                   [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
            extended_endpoints_xy=[[round(float(e0[0]), 3), round(float(e0[1]), 3)],
                                   [round(float(e1[0]), 3), round(float(e1[1]), 3)]],
            inward_normal=[round(float(nv[0]), 5), round(float(nv[1]), 5)],
            plane_offset_m=round(float(nv @ e0), 4),
            length_m=round(L, 3),
            role="contact-inferred",
            source="door_floor_contacts",
            guided_by=[remaining[k]["id"] for k in group],
            inliers=int(len(comb)),
            rms_cm=round(float(np.sqrt(np.mean(resid_cm ** 2))), 2),
            p90_cm=round(float(np.percentile(resid_cm, 90)), 2),
            contrast=0.0,
            front_ratio=0.0,
            fill=0.0,
            z_range_m=[round(z_lo, 3), round(z_hi, 3)],
        )
        added.append(w)
        used.update(group)

    return added


def place_openings_from_inventory(inventory_docs, walls, cameras_by_clip, z_floor=0.0, opening_points=None):
    """Place doors and windows onto fitted walls by intersecting reliable camera rays with wall planes."""
    host_walls = [w for w in walls if w["role"] != "cabinet-front"]
    openings = []
    seen_ids = set()

    # Build a lookup of verified plan_points from fallback docs by (item id / alias) if primary lacks frames.
    fallback_pps = {}
    for doc_path, doc in inventory_docs[1:]:
        for it in doc.get("items", []):
            pps = [p for p in it.get("plan_points", []) if isinstance(p.get("frame"), int)]
            if pps:
                fallback_pps.setdefault(it["id"], []).extend((doc_path.name, p) for p in pps)

    primary_path, primary_doc = inventory_docs[0]
    for it in primary_doc.get("items", []):
        if it.get("kind") not in ("door", "window"):
            continue
        if _is_removed_item(it):
            continue
        iid = it["id"]
        if iid in seen_ids:
            continue
        seen_ids.add(iid)
        cand_pps = [(primary_path.name, p) for p in it.get("plan_points", []) if isinstance(p.get("frame"), int)]
        if opening_points and iid in opening_points:
            cand_pps.extend(("fit.json:opening_points", p) for p in opening_points[iid] if isinstance(p.get("frame"), int))
        if not cand_pps:
            for alias in it.get("aliases", []) + [iid]:
                if alias in fallback_pps:
                    cand_pps.extend(fallback_pps[alias])
        if not cand_pps:
            openings.append(dict(id=iid, kind=it["kind"], status="unplaced",
                                 reason="No plan_points with verified frame ordinal"))
            continue

        obs_hits = []
        skipped_unreliable = 0
        for src_name, pp in cand_pps:
            clip = str(pp.get("clip", "")).removesuffix(".mov").removesuffix(".mp4")
            cam_map = cameras_by_clip.get(clip, {})
            frame = pp.get("frame")
            if frame not in cam_map:
                skipped_unreliable += 1
                continue
            cam = cam_map[frame]
            iw, ih = pp["image_size"]
            floor_pts = []
            if it["kind"] == "door" and not pp.get("non_floor"):
                for px, py in pp["pixels"]:
                    orig, rd = _ray_from_pixel(cam, px, py, iw, ih)
                    if rd[2] < -0.02:
                        t_fl = (z_floor - orig[2]) / rd[2]
                        if 0.3 < t_fl < 20.0:
                            floor_pts.append(orig[:2] + t_fl * rd[:2])
            best = None
            for w in host_walls:
                s_lo, s_hi = w["extended_span_m"]
                s_pad = 0.6 if it["kind"] == "door" else 0.35
                w_pts = []
                for px, py in pp["pixels"]:
                    orig, rd = _ray_from_pixel(cam, px, py, iw, ih)
                    denom = float(rd[:2] @ w["_nv"])
                    if abs(denom) < 0.08:
                        continue
                    t = float(((w["_e0"] - orig[:2]) @ w["_nv"]) / denom)
                    if not (0.3 < t < 20.0):
                        continue
                    p3 = orig + t * rd
                    s = float((p3[:2] - w["_e0"]) @ w["_td"])
                    if (s_lo - s_pad <= s <= s_hi + s_pad) and (z_floor - 0.5 <= p3[2] <= z_floor + 3.5):
                        w_pts.append((s, float(p3[2]), t))
                if floor_pts and it["kind"] == "door" and len(floor_pts) == len(pp["pixels"]):
                    # Project floor-contact 3D points orthogonally onto the wall to avoid grazing-angle ray slide.
                    err_m = float(np.mean([abs((fp - w["_e0"]) @ w["_nv"]) for fp in floor_pts]))
                    if err_m > 0.45:
                        continue
                    s_fl = [float((fp - w["_e0"]) @ w["_td"]) for fp in floor_pts]
                    if not all(s_lo - s_pad <= s <= s_hi + s_pad for s in s_fl):
                        continue
                    w_pts = [(s, float(z_floor), float(np.linalg.norm(fp - np.asarray(cam["pos"][:2]))))
                             for s, fp in zip(s_fl, floor_pts)]
                else:
                    if len(w_pts) != len(pp["pixels"]):
                        continue
                    if floor_pts and it["kind"] == "door":
                        err_m = float(np.mean([abs((fp - w["_e0"]) @ w["_nv"]) for fp in floor_pts]))
                        if err_m > 0.45:
                            continue
                    else:
                        # Prefer the front-most wall plane along the ray (smallest ray depth t).
                        err_m = float(np.mean([t for _, _, t in w_pts])) * 0.02
                if best is None or err_m < best[0]:
                    best = (err_m, w, w_pts, src_name, clip, frame, len(pp["pixels"]), pp.get("labels"))
            if best:
                obs_hits.append(best)

        if not obs_hits:
            all_unreliable = (skipped_unreliable == len(cand_pps))
            reason = ("All verified plan_points fall on unreliable/untracked camera frames"
                      if all_unreliable else "Rays did not intersect any fitted wall within tolerance")
            openings.append(dict(id=iid, kind=it["kind"], status="unplaced", reason=reason))
            continue

        # Choose the wall with the most observations (tie-break: smallest mean error).
        by_wall = {}
        for h in obs_hits:
            by_wall.setdefault(h[1]["id"], []).append(h)
        best_wid = max(by_wall, key=lambda wid: (len(by_wall[wid]), -np.mean([x[0] for x in by_wall[wid]])))
        chosen = by_wall[best_wid]
        w = chosen[0][1]
        s_starts = [min(p[0] for p in h[2]) for h in chosen]
        s_ends = [max(p[0] for p in h[2]) for h in chosen]
        z_mins = [min(p[1] for p in h[2]) for h in chosen]
        z_maxs = [max(p[1] for p in h[2]) for h in chosen]
        s0 = float(np.median(s_starts))
        s1 = float(np.median(s_ends))
        p0 = w["_e0"] + s0 * w["_td"]
        p1 = w["_e0"] + s1 * w["_td"]
        center = 0.5 * (p0 + p1)
        width_m = round(max(0.0, s1 - s0), 3)
        labels = [lbl for h in chosen if h[7] for lbl in h[7]]
        resid_cm = round(float(np.mean([h[0] for h in chosen]) * 100.0), 1) if it["kind"] == "door" else 0.0
        entry = dict(
            id=iid,
            kind=it["kind"],
            status="placed",
            source="opening_points" if any("opening_points" in h[3] for h in chosen) else "plan_points",
            wall_id=best_wid,
            along_wall_m=[round(s0, 3), round(s1, 3)],
            width_m=width_m,
            span_xy=[[round(float(p0[0]), 3), round(float(p0[1]), 3)],
                     [round(float(p1[0]), 3), round(float(p1[1]), 3)]],
            center_xy=[round(float(center[0]), 3), round(float(center[1]), 3)],
            z_range_m=[round(float(np.median(z_mins)), 3), round(float(np.median(z_maxs)), 3)],
            wall_residual_cm=resid_cm,
            pixel_counts=[h[6] for h in chosen],
            frames_used=[f"{h[4]}:f{h[5]} ({h[3]})" for h in chosen],
        )
        if labels:
            entry["pixel_labels"] = labels
        if width_m < 0.20:
            entry["width_status"] = "point_anchor_only"
            entry["width_note"] = (
                f"Measured span ({width_m:.2f} m) is a point or narrow mark, not a full opening width; "
                "verify full jamb-to-jamb width on a native frame before cutting."
            )
        elif it["kind"] == "door" and width_m < 0.70:
            entry["width_status"] = "narrow_span_check_partial_leaf_or_occlusion"
            entry["width_note"] = (
                f"Measured span ({width_m:.2f} m) is narrower than a standard door (>= 0.70 m); "
                "plan_points may mark one leaf or an occluded edge rather than the full opening — check native frame."
            )
        else:
            entry["width_status"] = "measured_span"
        openings.append(entry)
    return openings


def _evidence_frames_for_item(it, cameras_by_clip):
    """Extract reliable (clip, frame) pairs referenced by an inventory item's evidence records."""
    out = set()
    for ev in it.get("evidence") or []:
        clip = str(ev.get("clip", ev.get("media", ""))).removesuffix(".mov").removesuffix(".mp4")
        cam_map = cameras_by_clip.get(clip)
        if not cam_map:
            continue
        if isinstance(ev.get("frame"), int):
            f0 = int(ev["frame"])
            f1 = int(ev.get("end_frame", f0))
            for f in range(f0, min(f1, f0 + 90) + 1, 5):
                if f in cam_map:
                    out.add((clip, f))
        for fr in ev.get("frame_refs") or []:
            if isinstance(fr.get("frame"), int) and fr["frame"] in cam_map:
                out.add((clip, int(fr["frame"])))
        # Match time_s / times_s to nearest reliable frame by camera time_s if available
        times = []
        if isinstance(ev.get("times_s"), list):
            times.extend(float(t) for t in ev["times_s"] if isinstance(t, (int, float)))
        elif isinstance(ev.get("time_s"), (int, float)):
            t0 = float(ev["time_s"])
            t1 = float(ev.get("end_s", t0)) if isinstance(ev.get("end_s"), (int, float)) else t0
            times.append(0.5 * (t0 + t1))
        if times:
            cam_times = [(f, float(c["time_s"])) for f, c in cam_map.items() if isinstance(c.get("time_s"), (int, float))]
            if cam_times:
                for t_val in times[:8]:
                    best_f, best_dt = min(((f, abs(ct - t_val)) for f, ct in cam_times), key=lambda x: x[1])
                    if best_dt <= 1.0:
                        out.add((clip, best_f))
    return sorted(out)


def detect_daylight_openings(walls, openings, inventory_docs, cameras_by_clip, frames_by_clip, pts,
                             z_floor=0.0, height_band=(0.40, 2.60)):
    """Automatically detect bright exterior daylight windows on fitted boundary walls from reliable frames."""
    if not frames_by_clip:
        return openings
    from project import _foreground_depth_grid, _query_fg_occlusion

    # Sample evenly spaced reliable frames per clip (up to ~160 frames per clip -> < 3 s CPU total).
    sampled_cams = []
    for clip, fdir in frames_by_clip.items():
        cam_map = cameras_by_clip.get(clip, {})
        if not cam_map:
            continue
        f_sorted = sorted(cam_map.keys())
        step = max(1, len(f_sorted) // 160)
        for f in f_sorted[::step]:
            fp = fdir / f"f{f + 1:06d}.jpg"
            if fp.is_file():
                sampled_cams.append((clip, f, cam_map[f], fp))
    if not sampled_cams:
        return openings

    img_cache = {}
    def get_img(fp):
        key = str(fp)
        if key not in img_cache:
            im = cv2.imread(key)
            img_cache[key] = im
        return img_cache[key]

    z_hi = z_floor + float(height_band[1])
    cell = 0.10
    blobs = []

    # Index cabinet-front spans on their host walls so bright white cabinets/posters aren't misread as daylight windows.
    cab_spans_by_host = {}
    for w in walls:
        if w.get("role") == "cabinet-front" and w.get("host_wall"):
            hw = next((x for x in walls if x["id"] == w["host_wall"]), None)
            if hw is not None:
                cs0 = float((w["_e0"] - hw["_e0"]) @ hw["_td"])
                cs1 = float((w["_e1"] - hw["_e0"]) @ hw["_td"])
                cab_spans_by_host.setdefault(hw["id"], []).append((min(cs0, cs1), max(cs0, cs1)))

    cam_med_all = (np.median(np.array([c["pos"][:2] for cm in cameras_by_clip.values() for c in cm.values()]), axis=0)
                   if any(cameras_by_clip.values()) else np.zeros(2))

    for w in walls:
        if w.get("role") != "boundary":
            continue
        # Search across observed span plus extension toward any non-parallel wall intersection up to 5.5 m away
        # (so exterior windows sitting beyond a gap along a perimeter wall are still found).
        es0, es1 = w["extended_span_m"]
        s_lo, s_hi = es0, es1
        for ow in walls:
            if ow["id"] == w["id"] or ow.get("role") == "cabinet-front":
                continue
            ang = math.degrees(math.acos(float(np.clip(abs(w["_nv"] @ ow["_nv"]), 0.0, 1.0))))
            if not (55.0 <= ang <= 125.0):
                continue
            A = np.vstack([w["_nv"], ow["_nv"]])
            b = np.array([w["_nv"] @ w["_e0"], ow["_nv"] @ ow["_e0"]])
            xy_c = np.linalg.solve(A, b)
            sw = float((xy_c - w["_e0"]) @ w["_td"])
            sow = float((xy_c - ow["_e0"]) @ ow["_td"])
            ext_w = max(0.0, -sw, sw - w["length_m"])
            ext_ow = max(0.0, -sow, sow - ow["length_m"])
            if ext_w <= 5.5 and ext_ow <= 2.0:
                s_lo = min(s_lo, sw)
                s_hi = max(s_hi, sw)
        s_lo = max(s_lo, -5.5)
        s_hi = min(s_hi, w["length_m"] + 5.5)
        L_span = s_hi - s_lo
        if L_span < 0.8:
            continue
        e0_w, td, nv = w["_e0"], w["_td"], w["_nv"]
        nv3 = np.array([nv[0], nv[1], 0.0], dtype=np.float64)
        e0_s = e0_w + s_lo * td
        ns = int(math.ceil(L_span / cell))
        nz = int(math.ceil((z_hi - z_floor) / cell))
        s_vals = (np.arange(ns, dtype=np.float64) + 0.5) * cell
        z_vals = z_floor + (np.arange(nz, dtype=np.float64) + 0.5) * cell
        xy = e0_s[None, :] + s_vals[:, None] * td[None, :]
        pts3 = np.stack([
            np.broadcast_to(xy[None, :, 0], (nz, ns)),
            np.broadcast_to(xy[None, :, 1], (nz, ns)),
            np.broadcast_to(z_vals[:, None], (nz, ns)),
        ], axis=-1).reshape(-1, 3)

        fg_pts = pts[((pts[:, :2] - e0_w) @ nv) > 0.35] if len(pts) else None
        # Compute per-wall median cloud density (pts/m^2) so dense white plaster/posters aren't misclassified as windows.
        wall_dens = 0.0
        if len(pts):
            sp_all = (pts[:, :2] - e0_w) @ td
            dp_all = np.abs((pts[:, :2] - e0_w) @ nv)
            zp_all = pts[:, 2]
            on_wall_m = (sp_all >= 0.0) & (sp_all <= w["length_m"]) & (zp_all >= z_floor + 0.4) & (zp_all <= z_hi) & (dp_all <= 0.10)
            wall_area = max(0.5, w["length_m"] * max(0.5, z_hi - z_floor - 0.4))
            wall_dens = float(on_wall_m.sum()) / wall_area
        luma_lists = [[] for _ in range(ns * nz)]
        for clip, f, cam, fp in sampled_cams:
            pos = np.asarray(cam["pos"], dtype=np.float64)
            vec = pos[None, :] - pts3
            dist = np.linalg.norm(vec, axis=1)
            cos_i = (vec @ nv3) / np.maximum(dist, 1e-6)
            in_f = (cos_i >= 0.30) & (dist >= 0.45) & (dist <= 9.2)
            if int(in_f.sum()) < 15:
                continue
            rvec = np.asarray(cam["rvec"], dtype=np.float64)
            tvec = np.asarray(cam["tvec"], dtype=np.float64)
            K = np.asarray(cam["K"], dtype=np.float64)
            dc = np.asarray(cam.get("distCoeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
            R, _ = cv2.Rodrigues(rvec)
            pc = (pts3[in_f] @ R.T) + tvec[None, :]
            ok_z = pc[:, 2] > 0.3
            if not ok_z.any():
                continue
            idx_f = np.flatnonzero(in_f)[ok_z]
            uv_p, _ = cv2.projectPoints(pts3[idx_f], rvec, tvec, K, dc)
            uv_p = uv_p.reshape(-1, 2)
            img = get_img(fp)
            if img is None:
                continue
            ih, iw = img.shape[:2]
            ux = uv_p[:, 0] * (iw / cam["width"])
            uy = uv_p[:, 1] * (ih / cam["height"])
            in_b = (ux >= 8) & (ux < iw - 8) & (uy >= 8) & (uy < ih - 8)
            if not in_b.any():
                continue
            if fg_pts is not None and len(fg_pts) > 0:
                fg_grid = _foreground_depth_grid(fg_pts, cam, cell_px=32)
                occ = _query_fg_occlusion(fg_grid, uv_p[in_b, 0], uv_p[in_b, 1], pc[ok_z, 2][in_b], margin_m=0.45)
                keep = ~occ
                if not keep.any():
                    continue
                idx_b = idx_f[in_b][keep]
                px = np.round(ux[in_b][keep]).astype(int)
                py = np.round(uy[in_b][keep]).astype(int)
            else:
                idx_b = idx_f[in_b]
                px = np.round(ux[in_b]).astype(int)
                py = np.round(uy[in_b]).astype(int)
            bgr = img[py, px].astype(np.float32) / 255.0
            luma = 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]
            for k_i, lv in zip(idx_b, luma):
                luma_lists[k_i].append(float(lv))

        med = np.full(ns * nz, -1.0, dtype=np.float32)
        p80 = np.full(ns * nz, -1.0, dtype=np.float32)
        cnt = np.zeros(ns * nz, dtype=np.int32)
        for k_i, arr in enumerate(luma_lists):
            cnt[k_i] = len(arr)
            if len(arr) >= 3:
                med[k_i] = float(np.median(arr))
                p80[k_i] = float(np.percentile(arr, 80))
        med2d = med.reshape(nz, ns)
        p80_2d = p80.reshape(nz, ns)
        cnt2d = cnt.reshape(nz, ns)
        valid = cnt2d >= 3
        if int(valid.sum()) < 20:
            continue
        wall_bg = float(np.median(med2d[valid]))
        # True outdoor daylight threshold: near-saturated sky/daylight well above wall background and above sill (>= 0.50 m).
        thr_med = max(0.68, wall_bg + 0.34)
        thr_p80 = max(0.79, wall_bg + 0.45)
        sill_row = int(math.floor(0.50 / cell))
        mask = (((med2d >= thr_med) | (p80_2d >= thr_p80)) & valid).astype(np.uint8)
        mask[:sill_row, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 2), dtype=np.uint8))
        nlab, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for li in range(1, nlab):
            x, y, bw, bh, area = stats[li]
            bs0 = s_lo + x * cell
            bs1 = s_lo + (x + bw) * cell
            bz0 = z_floor + y * cell
            bz1 = z_floor + (y + bh) * cell
            w_m = bs1 - bs0
            h_m = bz1 - bz0
            if w_m < 0.38 or h_m < 0.38 or w_m > 2.60 or area < 12:
                continue
            peak_luma = float(p80_2d[y:y + bh, x:x + bw].max())
            if peak_luma < 0.82:
                continue
            # Reject blobs occluded behind a cabinet-front on this wall.
            if any(min(bs1, c1) - max(bs0, c0) > 0.30 * w_m for c0, c1 in cab_spans_by_host.get(w["id"], [])):
                continue
            # Reject solid bright plaster/posters whose interior cloud density greatly exceeds the wall average.
            if len(pts) and wall_dens > 10.0:
                m_in = ((sp_all >= bs0 + 0.10) & (sp_all <= bs1 - 0.10)
                        & (zp_all >= bz0 + 0.10) & (zp_all <= bz1 - 0.10) & (dp_all <= 0.10))
                area_in = max(0.05, (w_m - 0.20) * (h_m - 0.20))
                blob_dens = float(m_in.sum()) / area_in
                if blob_dens > max(700.0, wall_dens * 2.2):
                    continue
            # Skip if overlapping an already-placed opening on this wall.
            overlaps_existing = any(
                o.get("status") == "placed" and o.get("wall_id") == w["id"]
                and min(bs1, o["along_wall_m"][1]) - max(bs0, o["along_wall_m"][0]) > 0.15
                for o in openings
            )
            if overlaps_existing:
                continue
            p0 = e0_w + bs0 * td
            p1 = e0_w + bs1 * td
            ctr = 0.5 * (p0 + p1)
            # Reject interior planes that have another fitted perimeter wall behind them along -nv (daylight shines from behind).
            out_dir = -nv
            has_wall_behind = False
            for ow in walls:
                if ow["id"] == w["id"] or ow.get("role") == "cabinet-front":
                    continue
                denom_b = float(out_dir @ ow["_nv"])
                if abs(denom_b) < 0.25:
                    continue
                t_b = float(((ow["_e0"] - ctr) @ ow["_nv"]) / denom_b)
                if 0.20 < t_b < 3.5:
                    hp = ctr + t_b * out_dir
                    s_b = float((hp - ow["_e0"]) @ ow["_td"])
                    if ow["extended_span_m"][0] - 0.5 <= s_b <= ow["extended_span_m"][1] + 0.5:
                        has_wall_behind = True
                        break
            if has_wall_behind:
                continue
            blobs.append(dict(
                wall=w, wall_id=w["id"], s0=bs0, s1=bs1, z0=bz0, z1=bz1,
                width_m=round(w_m, 3), height_m=round(h_m, 3),
                p0=p0, p1=p1, ctr=ctr, cz=0.5 * (bz0 + bz1),
                views=int(cnt2d[y:y + bh, x:x + bw].max()),
                peak_luma=round(peak_luma, 3),
            ))

    if not blobs:
        return openings

    # Deduplicate overlapping daylight blobs across intersecting walls (keep the outermost perimeter wall).
    blobs.sort(key=lambda b: (-float(np.linalg.norm(b["ctr"] - cam_med_all)), -b["wall"]["length_m"]))
    dedup_blobs = []
    for b in blobs:
        if any(b["wall_id"] != k["wall_id"] and float(np.linalg.norm(b["ctr"] - k["ctr"])) < 0.90
               for k in dedup_blobs):
            continue
        dedup_blobs.append(b)
    blobs = dedup_blobs

    # Match detected daylight blobs to unplaced inventory windows via their evidence frames (verified bright in-frame).
    inv_by_id = {}
    if inventory_docs:
        for it in inventory_docs[0][1].get("items", []):
            inv_by_id[it["id"]] = it

    unplaced_win_idx = [i for i, o in enumerate(openings) if o.get("kind") == "window" and o.get("status") != "placed"]
    ev_frames_by_idx = {i: _evidence_frames_for_item(inv_by_id.get(openings[i]["id"], {}), cameras_by_clip)
                        for i in unplaced_win_idx}

    def blob_score_for_ev(blob, ev_list):
        if not ev_list:
            return 0.0
        pt3 = np.array([blob["ctr"][0], blob["ctr"][1], blob["cz"]], dtype=np.float64)
        nv3 = np.array([blob["wall"]["_nv"][0], blob["wall"]["_nv"][1], 0.0], dtype=np.float64)
        score = 0.0
        for clip, f in ev_list:
            cam = cameras_by_clip.get(clip, {}).get(f)
            fdir = frames_by_clip.get(clip)
            if not cam or not fdir:
                continue
            pos = np.asarray(cam["pos"], dtype=np.float64)
            vec = pos - pt3
            dist = float(np.linalg.norm(vec))
            if dist < 0.4 or dist > 9.5 or float((vec @ nv3) / dist) < 0.25:
                continue
            rvec = np.asarray(cam["rvec"], dtype=np.float64)
            tvec = np.asarray(cam["tvec"], dtype=np.float64)
            K = np.asarray(cam["K"], dtype=np.float64)
            dc = np.asarray(cam.get("distCoeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
            R, _ = cv2.Rodrigues(rvec)
            pc = R @ pt3 + tvec
            if pc[2] <= 0.3:
                continue
            uv_p, _ = cv2.projectPoints(pt3.reshape(1, 3), rvec, tvec, K, dc)
            u, v = float(uv_p[0, 0, 0]), float(uv_p[0, 0, 1])
            if not (10 <= u <= cam["width"] - 10 and 10 <= v <= cam["height"] - 10):
                continue
            fp = fdir / f"f{f + 1:06d}.jpg"
            img = get_img(fp) if fp.is_file() else None
            if img is not None:
                ih, iw = img.shape[:2]
                px = int(round(u * iw / cam["width"]))
                py = int(round(v * ih / cam["height"]))
                patch = img[max(0, py - 14):min(ih, py + 15), max(0, px - 14):min(iw, px + 15)].astype(np.float32) / 255.0
                if patch.size:
                    pl = 0.114 * patch[..., 0] + 0.587 * patch[..., 1] + 0.299 * patch[..., 2]
                    if float(np.percentile(pl, 85)) < 0.72:
                        continue
            # Prefer blobs centered in the evidence frame over peripheral ones.
            rn = math.hypot((u / cam["width"]) - 0.5, (v / cam["height"]) - 0.5)
            score += max(0.25, 1.0 - rn)
        return score

    assigned_blobs = {}
    used_win_counts = {}
    for bi, b in enumerate(blobs):
        best_i, best_sc = None, 0
        for wi in unplaced_win_idx:
            sc = blob_score_for_ev(b, ev_frames_by_idx[wi])
            if sc > best_sc:
                best_sc = sc
                best_i = wi
        if best_i is not None and best_sc >= 1:
            assigned_blobs[bi] = best_i
            used_win_counts[best_i] = used_win_counts.get(best_i, 0) + 1

    # Upgrade matched inventory windows and append extra panes / unmatched auto-detected daylight windows.
    placed_primary = set()
    auto_count = 0
    for bi, b in enumerate(blobs):
        entry_common = dict(
            kind="window",
            status="placed",
            source="auto_daylight_aperture",
            wall_id=b["wall_id"],
            along_wall_m=[round(b["s0"], 3), round(b["s1"], 3)],
            width_m=b["width_m"],
            span_xy=[[round(float(b["p0"][0]), 3), round(float(b["p0"][1]), 3)],
                     [round(float(b["p1"][0]), 3), round(float(b["p1"][1]), 3)]],
            center_xy=[round(float(b["ctr"][0]), 3), round(float(b["ctr"][1]), 3)],
            z_range_m=[round(b["z0"], 3), round(b["z1"], 3)],
            wall_residual_cm=0.0,
            views_supporting=b["views"],
            peak_luma=b["peak_luma"],
            width_status="measured_span",
        )
        if bi in assigned_blobs:
            wi = assigned_blobs[bi]
            base_id = openings[wi]["id"]
            if wi not in placed_primary:
                placed_primary.add(wi)
                openings[wi] = dict(id=base_id, **entry_common)
            else:
                # Second daylight pane matched to a double-window inventory item (e.g. kapperij double).
                pane_idx = sum(1 for o in openings if o["id"].startswith(base_id)) + 1
                openings.append(dict(id=f"{base_id}-pane{pane_idx}", parent_id=base_id, **entry_common))
        else:
            auto_count += 1
            openings.append(dict(id=f"auto-window-{b['wall_id']}-{auto_count}", **entry_common))

    return openings


def render_plan_png(out_path, floor_id, band_pts, cam_xy, walls, corners, openings):
    """Render an Okabe-Ito top-down architectural plan PNG (North up, metres grid)."""
    size = 1280
    pad = 90
    all_xy = [band_pts[:, :2]]
    if len(cam_xy):
        all_xy.append(cam_xy)
    for w in walls:
        all_xy.append(np.array(w["extended_endpoints_xy"]))
    cat = np.vstack(all_xy)
    x_min, y_min = np.percentile(cat, 1, axis=0) - 1.2
    x_max, y_max = np.percentile(cat, 99, axis=0) + 1.8
    span = max(float(x_max - x_min), float(y_max - y_min), 2.0)
    scale = (size - 2 * pad) / span
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    def to_px(xy):
        px = size / 2.0 + (xy[0] - cx) * scale
        py = size / 2.0 - (xy[1] - cy) * scale  # +Y north = up
        return int(round(px)), int(round(py))

    im = Image.new("RGB", (size, size), (248, 249, 251))
    draw = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
        title_font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 18)
    except OSError:
        font = title_font = ImageFont.load_default()

    # 1 m grid
    for gx in range(int(math.floor(x_min)), int(math.ceil(x_max)) + 1):
        p0, p1 = to_px((gx, y_min)), to_px((gx, y_max))
        draw.line([p0, p1], fill=(226, 230, 236), width=1)
        draw.text((p0[0] + 2, size - pad + 6), f"{gx}m", fill=(110, 118, 130), font=font)
    for gy in range(int(math.floor(y_min)), int(math.ceil(y_max)) + 1):
        p0, p1 = to_px((x_min, gy)), to_px((x_max, gy))
        draw.line([p0, p1], fill=(226, 230, 236), width=1)
        draw.text((10, p0[1] - 7), f"{gy}m", fill=(110, 118, 130), font=font)

    # Cloud points (subsampled to <= 30k for clean rendering)
    step = max(1, len(band_pts) // 30000)
    for x, y in band_pts[::step, :2]:
        px, py = to_px((x, y))
        if 0 <= px < size and 0 <= py < size:
            im.putpixel((px, py), (186, 194, 204))

    # Reliable cameras
    for x, y in cam_xy[::max(1, len(cam_xy) // 400)]:
        px, py = to_px((x, y))
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=OI_SKY)

    def put_label(px, py, text, col):
        lx = px - len(text) * 8 - 8 if px > size - 220 else px + 6
        draw.text((max(10, lx), py), text, fill=col, font=font)

    # Fitted walls (extrapolated faint, observed thick)
    for w in walls:
        col = (OI_ORANGE if w["role"] == "cabinet-front"
               else (OI_SKY if w["role"] == "contact-inferred" else OI_DARK_BLUE))
        xe0, xe1 = to_px(w["extended_endpoints_xy"][0]), to_px(w["extended_endpoints_xy"][1])
        oe0, oe1 = to_px(w["observed_endpoints_xy"][0]), to_px(w["observed_endpoints_xy"][1])
        draw.line([xe0, xe1], fill=(175, 200, 222), width=2)
        draw.line([oe0, oe1], fill=col, width=5)
        mid = ((oe0[0] + oe1[0]) // 2, (oe0[1] + oe1[1]) // 2)
        suffix = (" [cabinet]" if w["role"] == "cabinet-front"
                  else (" [contacts]" if w["role"] == "contact-inferred" else ""))
        tag = f"{w['id']} ({w['rms_cm']:.1f}cm){suffix}"
        put_label(mid[0], mid[1] - 14, tag, col)

    # Corners
    for c in corners:
        px, py = to_px(c["xy_m"])
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], outline=OI_PURPLE, width=2)
        put_label(px, py - 6, f"{c['id']} ({c['xy_m'][0]:+.2f},{c['xy_m'][1]:+.2f})", OI_PURPLE)

    # Placed openings
    for op in openings:
        if op.get("status") != "placed":
            continue
        col = OI_VERMILION if op["kind"] == "door" else OI_GREEN
        p0, p1 = to_px(op["span_xy"][0]), to_px(op["span_xy"][1])
        draw.line([p0, p1], fill=col, width=7)
        pc = to_px(op["center_xy"])
        put_label(pc[0], pc[1] + 4, op["id"], col)

    placed_n = sum(1 for o in openings if o.get("status") == "placed")
    draw.text((pad, 18), f"Wall & opening fit: {floor_id}  |  {len(walls)} walls, {len(corners)} corners, {placed_n}/{len(openings)} openings  |  North up",
              fill=(25, 30, 38), font=title_font)
    im.save(out_path)


def run_geometry_fit(cfg, root, work, floor_id, input_path=None):
    t0 = time.monotonic()
    project_dir = work.parent
    spec_path = (input_path or (project_dir / "fit.json")).resolve(strict=True)
    spec = json.loads(spec_path.read_text())
    floors_spec = spec.get("floors", {})
    if floor_id not in floors_spec:
        raise ValueError(f"Floor '{floor_id}' not configured in {spec_path.name}")
    fcfg = floors_spec[floor_id]
    spec_dir = spec_path.parent

    z_floor = float(fcfg.get("z_floor_m", 0.0))
    height_band = tuple(fcfg.get("height_band_m", [0.40, 2.60]))
    local_frame = fcfg.get("local_frame")

    all_pts = []
    cam_xy_list = []
    cameras_by_clip = {}
    frames_by_clip = {}
    track_meta = []
    for tr in fcfg["tracks"]:
        p_path = (spec_dir / tr["points"]).resolve(strict=True)
        c_path = (spec_dir / tr["cameras"]).resolve(strict=True)
        pts = load_points(p_path)
        rel_cams, total_cams = load_reliable_cameras(c_path, tr["clip"], z_floor=z_floor)
        check_metric_certified(work, tr["clip"], frames_used=list(rel_cams.keys()),
                               segment_id=tr.get("segment"), floor_id=floor_id)
        all_pts.append(pts)
        if rel_cams:
            cam_xy_list.append(np.array([c["pos"][:2] for c in rel_cams.values()], dtype=np.float64))
        cameras_by_clip[tr["clip"]] = rel_cams
        if tr.get("frames_dir"):
            fd = (spec_dir / tr["frames_dir"]).resolve(strict=True)
            frames_by_clip[tr["clip"]] = fd
        else:
            f_cands = sorted((work / "frames" / tr["clip"]).glob("v1-*/frames"),
                             key=lambda p: p.stat().st_mtime_ns, reverse=True)
            if f_cands:
                frames_by_clip[tr["clip"]] = f_cands[0]
        track_meta.append(dict(
            clip=tr["clip"],
            points_sha256=digest(p_path),
            cameras_sha256=digest(c_path),
            cloud_points=int(len(pts)),
            reliable_cameras=len(rel_cams),
            total_cameras=total_cams,
        ))

    merged_pts = np.vstack(all_pts)
    merged_cams = np.vstack(cam_xy_list) if cam_xy_list else np.zeros((0, 2), dtype=np.float64)
    traj_segs = _build_traj_segs(cameras_by_clip)

    walls, corners, dom_deg, band_pts = fit_walls_from_cloud(
        merged_pts, merged_cams, z_floor=z_floor, height_band=height_band,
        params=fcfg.get("params"), local_frame=local_frame, traj_segs=traj_segs,
    )

    inventory_docs = []
    inv_meta = []
    if fcfg.get("inventory"):
        paths = [fcfg["inventory"], *(fcfg.get("fallback_inventories") or [])]
        for rel in paths:
            ip = (spec_dir / rel).resolve(strict=True)
            inventory_docs.append((ip, json.loads(ip.read_text())))
            inv_meta.append(dict(file=rel, sha256=digest(ip)))

    opening_points = fcfg.get("opening_points") or {}
    added_walls = _fit_contact_walls(
        inventory_docs, walls, cameras_by_clip, band_pts, z_floor=z_floor, height_band=height_band,
        cam_xy=merged_cams, traj_segs=traj_segs, local_frame=local_frame, opening_points=opening_points,
    )
    if added_walls:
        walls.extend(added_walls)
        max_ext = float((fcfg.get("params") or {}).get("corner_max_ext_m", 3.5))
        corners = _recompute_corners_and_spans(walls, corner_max_ext_m=max_ext, local_frame=local_frame)

    openings = (place_openings_from_inventory(inventory_docs, walls, cameras_by_clip, z_floor=z_floor,
                                              opening_points=opening_points)
                if inventory_docs else [])
    if fcfg.get("detect_daylight_windows", True) and frames_by_clip:
        openings = detect_daylight_openings(
            walls, openings, inventory_docs, cameras_by_clip, frames_by_clip, merged_pts,
            z_floor=z_floor, height_band=height_band,
        )

    # Strip internal numpy arrays before serializing JSON.
    clean_walls = [{k: v for k, v in w.items() if not k.startswith("_")} for w in walls]
    placed_openings = sum(1 for o in openings if o.get("status") == "placed")
    report = dict(
        schema="capture-wall-plan-v1",
        project=cfg["id"],
        floor=floor_id,
        config_sha256=config_digest(cfg),
        spec_sha256=digest(spec_path),
        elapsed_s=round(time.monotonic() - t0, 3),
        z_floor_m=z_floor,
        height_band_m=list(height_band),
        local_frame=local_frame,
        dominant_axis_deg=dom_deg,
        tracks=track_meta,
        inventories=inv_meta,
        summary=dict(
            walls=len(clean_walls),
            boundary_walls=sum(1 for w in clean_walls if w["role"] == "boundary"),
            contact_inferred_walls=sum(1 for w in clean_walls if w["role"] == "contact-inferred"),
            cabinet_fronts=sum(1 for w in clean_walls if w["role"] == "cabinet-front"),
            corners=len(corners),
            openings_total=len(openings),
            openings_placed=placed_openings,
            median_wall_rms_cm=round(float(np.median([w["rms_cm"] for w in clean_walls])), 2) if clean_walls else None,
        ),
        walls=clean_walls,
        corners=corners,
        openings=openings,
        verdict="pass" if clean_walls else "incomplete",
    )

    base = work / "geometry" / floor_id
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as td:
        out = Path(td) / "bundle"
        out.mkdir()
        write_report(out / "plan.json", report)
        render_plan_png(out / "plan.png", floor_id, band_pts, merged_cams, clean_walls, corners, openings)
        final = base / ("run-" + uuid4().hex[:12])
        out.rename(final)
    print(f"geometry ({floor_id}): {report['verdict']}; {len(clean_walls)} walls (median RMS {report['summary']['median_wall_rms_cm']} cm), "
          f"{len(corners)} corners, {placed_openings}/{len(openings)} openings placed; {final / 'plan.json'}", flush=True)
    if report["verdict"] != "pass":
        raise ValueError(f"No wall planes fitted for {floor_id}")
    return final / "plan.json"
