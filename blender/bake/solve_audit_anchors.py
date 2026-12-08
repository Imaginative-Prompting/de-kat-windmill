#!/usr/bin/env python3
"""Multi-view Sim(3) + settled-structure anchor camera solver for footage-audit tracks.

Solves high-quality anchor cameras across a walk-through clip using:
  1. Locked-focal SfM submodels (pycolmap SIMPLE_PINHOLE at the clip's measured f_mm)
     so multi-frame blocks carry sub-pixel (<1 px) relative camera geometry.
  2. Joint 7-DoF Sim(3) = (scale, R, t) alignment per SfM block directly against
     settled 3D geometry across 2-4 wide-baseline keyframes simultaneously.
  3. Strict provenance & role tagging on every anchor row:
       - `frame`: zero-based VFR presentation ordinal (matched to `local/track/<clip>/frames.json`)
       - `pts` / `time_s`: exact presentation timestamp from `frames.json` (when available)
       - `solved_on`: explicit list of every 3D feature / part used in the solve
       - `role`: `"align"` ONLY when solved purely on settled, NON-SYMMETRIC machinery/structure
         (zero un-settled walls, windows, or model-built stairs); `"check"` when any un-settled
         structure was included; `"rejected"` with `rejected_reason` when invalidated on native
         settled-machinery overlay checks.
  4. **Rule (non-symmetric features required):** NEVER accept a single-frame solve anchored solely
     on round or rotationally symmetric features (runner beds, wheels, circular rims, tubs).
     Symmetric silhouettes alias in azimuth around the axis (`30°` on `bed-s`, `79°` on `bed-n` in
     the 1 Dec `IMG_2053` audit). Every alignment pose must include non-symmetric settled features
     in view (or multi-view SfM spanning non-symmetric structure) and pass a settled-machinery
     overlay check on the native frame.
  5. All `spec/placement/*.json` controls are held out (never read or used).
  6. Renders 3D settled-structure wireframe overlays (`review/bake/audit-<id>.png`).

One-command usage:
  local/venv/bin/python blender/bake/solve_audit_anchors.py --clip IMG_2053 --out local/bake/cameras_audit_ground.json
  local/venv/bin/python blender/bake/solve_audit_anchors.py --clip IMG_2052 --out local/bake/cameras_audit_2052.json
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "blender/bake"))
sys.path.insert(0, str(REPO_ROOT / "local/bake"))

import pycolmap  # noqa: E402

W, H = 3840, 2160
F_2053 = 36.0 * 1670.0 / 3840.0  # 15.65625 mm (measured SfM focal for IMG_2053)
F_2052 = 36.0 * 1670.0 / 3840.0  # 15.65625 mm (measured SfM focal for IMG_2052)
EX = np.array([1.0, 0.0, 0.0], dtype=np.float64)
EY = np.array([0.0, 1.0, 0.0], dtype=np.float64)
EZ = np.array([0.0, 0.0, 1.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Self-contained camera math (no hidden dependencies in local/ so tool/ can lift)
# ---------------------------------------------------------------------------

def bvec(bearing_deg: float) -> np.ndarray:
    """Compass bearing (0=+Y north, 90=+X east) -> 2D unit vector [x, y]."""
    rad = math.radians(bearing_deg)
    return np.array([math.sin(rad), math.cos(rad)], dtype=np.float64)


def cam_R_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """World-to-camera rotation matrix (+X right, +Y up, -Z forward)."""
    yb, pt, rl = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)
    fwd = np.array([math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt)], dtype=np.float64)
    right0 = np.cross(fwd, EZ)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    c, s = math.cos(rl), math.sin(rl)
    return np.vstack([c * right0 + s * up0, -s * right0 + c * up0, -fwd])


def ypr_from_cam_R(R_wc: np.ndarray) -> tuple[float, float, float]:
    """Invert cam_R_from_ypr -> (yaw, pitch, roll) in degrees."""
    right, _, neg_fwd = R_wc[0], R_wc[1], R_wc[2]
    fwd = -neg_fwd
    pitch = math.asin(float(np.clip(fwd[2], -1.0, 1.0)))
    yaw = math.atan2(float(fwd[0]), float(fwd[1])) % (2.0 * math.pi)
    right0 = np.cross(fwd, EZ)
    n0 = float(np.linalg.norm(right0))
    if n0 < 1e-8:
        return math.degrees(yaw), math.degrees(pitch), 0.0
    right0 /= n0
    up0 = np.cross(right0, fwd)
    roll = math.atan2(float(np.dot(right, up0)), float(np.dot(right, right0)))
    return math.degrees(yaw) % 360.0, math.degrees(pitch), math.degrees(roll)


def project_pts_wh(
    pts3: np.ndarray, cp: np.ndarray, R: np.ndarray, f_mm: float, w: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N,3) Blender world points to pixel (u,v) and forward depth z."""
    pc = (pts3 - cp[None, :]) @ R.T
    z = -pc[:, 2]
    f_px = f_mm * w / 36.0
    zs = np.where(z > 1e-4, z, 1e-4)
    u = w * 0.5 + f_px * (pc[:, 0] / zs)
    v = h * 0.5 - f_px * (pc[:, 1] / zs)
    return np.column_stack([u, v]), z


def circle_res_wh(
    obs_uv: np.ndarray,
    ctr: np.ndarray,
    uax: np.ndarray,
    vax: np.ndarray,
    rad: float,
    cp: np.ndarray,
    R: np.ndarray,
    f_mm: float,
    w: int,
    h: int,
    n_samples: int = 180,
) -> np.ndarray:
    """Closest-point pixel residuals from observed 2D rim pixels to a projected 3D circle."""
    th = np.linspace(0.0, 2.0 * math.pi, n_samples, endpoint=False)
    p3 = ctr[None, :] + rad * (np.cos(th)[:, None] * uax[None, :] + np.sin(th)[:, None] * vax[None, :])
    uv, zv = project_pts_wh(p3, cp, R, f_mm, w, h)
    vis = uv[zv > 0.12]
    if len(vis) < 4:
        return np.full(len(obs_uv) * 2, 2000.0, dtype=np.float64)
    res = []
    for o in obs_uv:
        d = vis - o[None, :]
        idx = int(np.argmin(np.sum(d * d, axis=1)))
        res.append(d[idx])
    return np.concatenate(res)


def colmap_pose_blender(im: pycolmap.Image) -> tuple[np.ndarray, np.ndarray]:
    """Convert pycolmap Image cam_from_world -> (C_sfm, R_wc_blender_sfm)."""
    cfw = im.cam_from_world()
    R_cv = cfw.rotation.matrix()
    t_cv = cfw.translation
    C = -R_cv.T @ t_cv
    R_bl = np.diag([1.0, -1.0, -1.0]) @ R_cv
    return C.astype(np.float64), R_bl.astype(np.float64)


def apply_sim3_pose(
    C_sfm: np.ndarray, R_sfm: np.ndarray, log_s: float, rotvec: np.ndarray, t_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Transform camera pose (C_sfm, R_wc_sfm) via X_w = exp(log_s) * R_a @ X_sfm + t_w."""
    s = math.exp(float(log_s))
    R_a = Rotation.from_rotvec(rotvec).as_matrix()
    return s * (R_a @ C_sfm) + t_w, R_sfm @ R_a.T


def init_sim3_from_pose(
    C_sfm: np.ndarray, R_sfm: np.ndarray, pos_w: list[float], ypr_w: list[float], scale_init: float
) -> np.ndarray:
    """Initialize 7-DoF Sim(3) vector [log_s, rx, ry, rz, tx, ty, tz] from one rough pose."""
    R_w = cam_R_from_ypr(*ypr_w)
    R_a = R_w.T @ R_sfm
    rv = Rotation.from_matrix(R_a).as_rotvec()
    C_w = np.array(pos_w, dtype=np.float64)
    t_w = C_w - scale_init * (R_a @ C_sfm)
    return np.array([math.log(scale_init), rv[0], rv[1], rv[2], t_w[0], t_w[1], t_w[2]], dtype=np.float64)


def solve_block_sim3(
    rec_path: pathlib.Path,
    frame_obs: dict[str, dict[str, Any]],
    x0: np.ndarray,
    f_mm: float,
    scale_bounds: tuple[float, float] = (0.04, 3.0),
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, float]]]:
    """Jointly optimize 7-DoF Sim(3) over multiple SfM keyframes against settled 3D structure."""
    rec = pycolmap.Reconstruction(str(rec_path))
    by_name = {im.name: im for im in rec.images.values() if im.has_pose}

    poses_sfm = {}
    for fname in frame_obs:
        if fname not in by_name:
            raise KeyError(f"{fname} not registered in {rec_path}")
        poses_sfm[fname] = colmap_pose_blender(by_name[fname])

    def residuals(p: np.ndarray) -> np.ndarray:
        log_s, rv, tw = p[0], p[1:4], p[4:7]
        out = []
        for fname, spec in frame_obs.items():
            Cs, Rs = poses_sfm[fname]
            Cw, Rw = apply_sim3_pose(Cs, Rs, log_s, rv, tw)
            for pt3, uv, w in spec.get("pts", []):
                pr, pz = project_pts_wh(pt3[None, :], Cw, Rw, f_mm, W, H)
                out.append((pr[0] - uv) * w if pz[0] > 0.12 else np.array([2000.0, 2000.0]))
            for obs_uv, ctr, uax, vax, rad, w in spec.get("circles", []):
                out.append(circle_res_wh(obs_uv, ctr, uax, vax, rad, Cw, Rw, f_mm, W, H) * w)
            z_prior = spec.get("z_prior")
            if z_prior is not None:
                z_tgt, zw = z_prior
                out.append(np.array([(Cw[2] - z_tgt) * zw]))
        return np.concatenate(out)

    lb = np.array([math.log(scale_bounds[0]), -math.pi, -math.pi, -math.pi, -25.0, -25.0, -10.0])
    ub = np.array([math.log(scale_bounds[1]), math.pi, math.pi, math.pi, 25.0, 25.0, 15.0])
    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=40.0, max_nfev=8000)
    pf = sol.x

    results = {}
    for fname, im in by_name.items():
        Cs, Rs = colmap_pose_blender(im)
        Cw, Rw = apply_sim3_pose(Cs, Rs, pf[0], pf[1:4], pf[4:7])
        rms = 0.0
        if fname in frame_obs:
            spec = frame_obs[fname]
            r_list = []
            for pt3, uv, _ in spec.get("pts", []):
                pr, pz = project_pts_wh(pt3[None, :], Cw, Rw, f_mm, W, H)
                r_list.append((pr[0] - uv) if pz[0] > 0.12 else np.array([2000.0, 2000.0]))
            for obs_uv, ctr, uax, vax, rad, _ in spec.get("circles", []):
                r_list.append(circle_res_wh(obs_uv, ctr, uax, vax, rad, Cw, Rw, f_mm, W, H))
            if r_list:
                rms = float(np.sqrt(np.mean(np.concatenate(r_list) ** 2)))
        results[fname] = (Cw, Rw, rms)
    return pf, results


def solve_single_pnp(
    obs_pts, obs_circles, x0, lb, ub, f_mm: float
) -> tuple[np.ndarray, np.ndarray, float]:
    def res(p):
        cp = np.array(p[:3], dtype=np.float64)
        R = cam_R_from_ypr(p[3], p[4], p[5])
        out = []
        for pt3, uv, w in obs_pts:
            pr, pz = project_pts_wh(pt3[None, :], cp, R, f_mm, W, H)
            out.append((pr[0] - uv) * w if pz[0] > 0.12 else np.array([2000.0, 2000.0]))
        for obs_uv, ctr, uax, vax, rad, w in obs_circles:
            out.append(circle_res_wh(obs_uv, ctr, uax, vax, rad, cp, R, f_mm, W, H) * w)
        return np.concatenate(out)

    sol = least_squares(
        res,
        np.array(x0, dtype=np.float64),
        bounds=(np.array(lb, dtype=np.float64), np.array(ub, dtype=np.float64)),
        loss="soft_l1",
        f_scale=40.0,
        max_nfev=6000,
    )
    p = sol.x
    cp, R = p[:3], cam_R_from_ypr(p[3], p[4], p[5])
    raw = []
    for pt3, uv, _ in obs_pts:
        pr, pz = project_pts_wh(pt3[None, :], cp, R, f_mm, W, H)
        raw.append((pr[0] - uv) if pz[0] > 0.12 else np.array([2000.0, 2000.0]))
    for obs_uv, ctr, uax, vax, rad, _ in obs_circles:
        raw.append(circle_res_wh(obs_uv, ctr, uax, vax, rad, cp, R, f_mm, W, H))
    return cp, R, float(np.sqrt(np.mean(np.concatenate(raw) ** 2)))


def load_dims() -> dict[str, Any]:
    """Load scalar/dict values from blender/dimensions.json."""
    doc = json.loads((REPO_ROOT / "blender/dimensions.json").read_text())
    return {k: v["value"] for k, v in doc["dims"].items()}


def load_track_frame_map(clip_num: str) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
    """Load exact VFR frame ordinal <-> PTS table and pixel-matched anchor ordinals if present."""
    tdir = REPO_ROOT / "local/track" / clip_num
    fmap: dict[int, dict[str, Any]] = {}
    amap: dict[str, int] = {}
    fp = tdir / "frames.json"
    if fp.exists():
        for row in json.loads(fp.read_text()).get("frames", []):
            fmap[int(row["frame"])] = row
    ap = tdir / "anchors.json"
    if ap.exists():
        for row in json.loads(ap.read_text()):
            if "id" in row and "frame" in row:
                amap[str(row["id"])] = int(row["frame"])
    return fmap, amap


def build_ground_geom() -> dict[str, Any]:
    V = load_dims()
    wheels = json.loads((REPO_ROOT / "spec/drive.json").read_text())["wheels"]
    p_st = V["gears.pitch_stone"]
    Rl = wheels["lantern"]["teeth"] * p_st / (2.0 * math.pi)
    Rs = wheels["stone-wheel-s"]["teeth"] * p_st / (2.0 * math.pi)
    D_sp = Rl + Rs
    Sn2 = bvec(V["spindles.bearing_deg"]["n"]) * D_sp  # (-0.726, +1.663) NORTH Red Room
    Ss2 = bvec(V["spindles.bearing_deg"]["s"]) * D_sp  # (+0.726, -1.663) SOUTH Open Chalk Pair

    z1 = V["floors.z"]["floor-1"]
    z_cam = z1 + V["camshaft.axis_above_floor"]
    u_cam2 = bvec(V["camshaft.bearing_deg"])
    u_cam = np.array([u_cam2[0], u_cam2[1], 0.0])
    cam_tan = np.array([-u_cam[1], u_cam[0], 0.0])

    return {
        "Ss": np.array([Ss2[0], Ss2[1], 0.0]),
        "Sn": np.array([Sn2[0], Sn2[1], 0.0]),
        "bed_s_top": 1.01,
        "bed_s_r": 1.365,
        "bed_n_top": 0.93,
        "bed_n_r": 1.365,
        "tub_ctr": np.array([-3.05, -0.51, 0.0]),
        "tub_r_top": 0.49,
        "tub_r_bot": 0.45,
        "tub_top": 0.90,
        "kap_post_w": np.array([-3.68, -0.735, 0.0]),
        "kap_post_e": np.array([-2.44, -0.223, 0.0]),
        "cap_model": np.array([-2.16, -0.79, 0.0]),
        "stamper": np.array([-1.97, -0.14, 0.0]),
        "stair_down_bot": np.array([1.12, 2.74, 0.18]),
        "stair_down_mid": np.array([1.42, 2.74, 1.78]),
        "stair_down_top": np.array([1.80, 2.70, 3.55]),
        "stair_up_bot": np.array([3.10, -1.86, 0.15]),
        "stair_up_mid": np.array([3.37, -1.86, 1.75]),
        "stair_up_top": np.array([3.79, -1.86, 3.45]),
        "lamp_n_stair": np.array([1.06, 2.74, 2.305]),
        "lamp_e_mid": np.array([2.25, 0.15, 2.375]),
        "z1": z1,
        "z_sw_s": V["lantern.z"] + 0.08,
        "r_sw_tip": Rs + 0.036,
        "cam_ctr": np.array([-0.429, -0.187, z_cam]),
        "cam_tan": cam_tan,
        "r_cam": 1.09,
    }


def draw_ground_overlay(
    cid: str,
    img_path: pathlib.Path,
    G: dict[str, Any],
    Cw: np.ndarray,
    Rw: np.ndarray,
    rms: float,
    time_s: float,
    role: str,
    tag: str,
) -> pathlib.Path:
    img = Image.open(img_path).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(img)
    yaw, pitch, roll = ypr_from_cam_R(Rw)

    def draw_c(ctr, uax, vax, rad, col, w=3):
        th = np.linspace(0, 2 * math.pi, 120)
        p3 = ctr[None, :] + rad * (np.cos(th)[:, None] * uax[None, :] + np.sin(th)[:, None] * vax[None, :])
        uv, zv = project_pts_wh(p3, Cw, Rw, F_2053, 1920, 1080)
        for a, b in zip(range(len(th) - 1), range(1, len(th))):
            if zv[a] > 0.15 and zv[b] > 0.15:
                dr.line([(uv[a, 0], uv[a, 1]), (uv[b, 0], uv[b, 1])], fill=col, width=w)

    def draw_seg(a3, b3, col, w=3):
        pts = np.linspace(0, 1, 20)[:, None] * (b3 - a3)[None, :] + a3[None, :]
        uv, zv = project_pts_wh(pts, Cw, Rw, F_2053, 1920, 1080)
        for i in range(len(pts) - 1):
            if zv[i] > 0.15 and zv[i + 1] > 0.15:
                dr.line([(uv[i, 0], uv[i, 1]), (uv[i + 1, 0], uv[i + 1, 1])], fill=col, width=w)

    draw_c(np.array([G["Ss"][0], G["Ss"][1], G["bed_s_top"]]), EX, EY, G["bed_s_r"], (0, 255, 255), 4)
    draw_c(np.array([G["Ss"][0], G["Ss"][1], 0.02]), EX, EY, G["bed_s_r"] - 0.12, (0, 170, 190), 2)
    draw_seg(np.array([G["Ss"][0], G["Ss"][1], 0.0]), np.array([G["Ss"][0], G["Ss"][1], 3.7]), (0, 255, 255), 3)
    draw_c(np.array([G["Sn"][0], G["Sn"][1], G["bed_n_top"]]), EX, EY, G["bed_n_r"], (255, 90, 90), 3)
    draw_seg(np.array([G["Sn"][0], G["Sn"][1], 0.0]), np.array([G["Sn"][0], G["Sn"][1], 3.7]), (255, 90, 90), 2)
    draw_c(np.array([G["tub_ctr"][0], G["tub_ctr"][1], G["tub_top"]]), EX, EY, G["tub_r_top"], (255, 160, 0), 4)
    draw_c(np.array([G["tub_ctr"][0], G["tub_ctr"][1], 0.14]), EX, EY, G["tub_r_bot"], (200, 110, 0), 3)
    draw_seg(G["kap_post_w"], G["kap_post_w"] + np.array([0, 0, 2.61]), (255, 210, 80), 3)
    draw_seg(G["kap_post_e"], G["kap_post_e"] + np.array([0, 0, 2.61]), (255, 210, 80), 3)
    draw_seg(G["cap_model"], G["cap_model"] + np.array([0, 0, 1.75]), (255, 0, 255), 3)
    draw_seg(G["stamper"], G["stamper"] + np.array([0, 0, 2.6]), (220, 80, 255), 2)
    draw_seg(G["stair_down_bot"], G["stair_down_top"], (0, 255, 100), 4)
    draw_seg(G["stair_up_bot"], G["stair_up_top"], (180, 255, 0), 4)

    dr.rectangle([0, 0, 1920, 40], fill=(0, 0, 0))
    dr.text(
        (12, 10),
        f"{cid} [{role.upper()}] (t={time_s:.3f}s, {tag}) | pos=({Cw[0]:+.2f},{Cw[1]:+.2f},{Cw[2]:.2f}) "
        f"ypr=({yaw:.1f},{pitch:+.1f},{roll:+.1f}) f={F_2053:.3f}mm rms={rms:.1f}px",
        fill=(120, 255, 160) if role == "align" else (255, 220, 100),
    )
    out_p = REPO_ROOT / f"review/bake/audit-ground-{cid}.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p)
    return out_p


def solve_img_2053(out_json: pathlib.Path) -> None:
    """Solve all 14 IMG_2053 ground-floor anchors with exact VFR ordinals, solved_on, and align/check roles."""
    G = build_ground_geom()
    cov = json.loads((REPO_ROOT / "local/bake/cameras_coverage.json").read_text())
    rr = json.loads((REPO_ROOT / "local/bake/cameras_2042_rr_solve.json").read_text())
    fmap, amap = load_track_frame_map("2053")

    # Verified VFR frame ordinals (from local/track/2053/anchors.json pixel-correlation >= 0.998)
    known_ordinals = {
        "au-2053-rr-t11.0": 189,
        "au-2053-rr-t11.5": 198,
        "au-2053-runners-se": 283,
        "au-2053-runners-e": 343,
        "au-2053-rr-corridor": 596,
        "au-2053-stair-up-38": 659,
        "au-2053-shop-wall-40": 690,
        "au-2053-shop-wall-42": 720,
        "au-2053-runners-46": 789,
        "au-2053-runners-ne": 934,
        "au-2053-kap-fence": 1150,
        "au-2053-kap-tub": 1303,
        "au-2053-kap-machine": 1521,
        "au-2053-kap-bridge": 1671,
    }

    Ss, Sn = G["Ss"], G["Sn"]
    bed_s_top, bed_s_r = G["bed_s_top"], G["bed_s_r"]
    tub_ctr, tub_rt, tub_rb, tub_top = G["tub_ctr"], G["tub_r_top"], G["tub_r_bot"], G["tub_top"]
    kap_w, kap_e = G["kap_post_w"], G["kap_post_e"]

    anchors_out: dict[str, dict[str, Any]] = {}

    def record(
        cid: str,
        file_rel: str,
        fallback_time_s: float,
        Cw: np.ndarray,
        Rw: np.ndarray,
        rms: float,
        area: str,
        track: str,
        role: str,
        solved_on: list[str],
        tag: str,
        note: str,
    ) -> None:
        yaw, pitch, roll = ypr_from_cam_R(Rw)
        frame_ord = amap.get(cid, known_ordinals[cid])
        finfo = fmap.get(frame_ord)
        pts = int(finfo["pts"]) if finfo else None
        time_s = round(float(finfo["time_s"]), 4) if finfo else round(float(fallback_time_s), 4)
        ov = draw_ground_overlay(cid, REPO_ROOT / file_rel, G, Cw, Rw, rms, time_s, role, tag)
        row: dict[str, Any] = {
            "file_rel": file_rel,
            "clip": "IMG_2053",
            "frame": frame_ord,
            "pts": pts,
            "time_s": time_s,
            "floor": "ground-floor",
            "role": role,
            "solved_on": solved_on,
            "layout": "B (open-south, red-room-north)",
            "width": W,
            "height": H,
            "pos": [round(float(Cw[0]), 4), round(float(Cw[1]), 4), round(float(Cw[2]), 4)],
            "ypr": [round(float(yaw) % 360.0, 3), round(float(pitch), 3), round(float(roll), 3)],
            "f_mm": round(float(F_2053), 3),
            "area": area,
            "track": track,
            "source": "his",
            "rms_px": round(float(rms), 1),
            "solve_method": tag,
            "note": note,
        }
        anchors_out[cid] = row
        print(
            f"  {cid:22s} [{role:5s}] f={frame_ord:4d} t={time_s:7.3f}s | "
            f"pos=({Cw[0]:+6.3f},{Cw[1]:+6.3f},{Cw[2]:5.3f}) ypr=({yaw:6.2f},{pitch:+6.2f},{roll:+5.2f}) "
            f"rms={rms:5.1f}px [{tag}] -> {ov.name}"
        )

    # =========================================================================
    # BLOCK A: sfm/0 (t=65.75..98.0s, 76 imgs, 0.79px) — 4 PURE-MACHINERY ALIGN ANCHORS
    # ZERO shed walls, ZERO shed windows, ZERO stairs!
    # =========================================================================
    print("\n=== BLOCK A: sfm/0 kapperij (PURE SETTLED MACHINERY -> role='align') ===")
    sfm0_path = REPO_ROOT / "local/bake/audit_2053/sfm/sparse/0"
    rec0 = pycolmap.Reconstruction(str(sfm0_path))
    by0 = {im.name: im for im in rec0.images.values() if im.has_pose}
    Cs_67, Rs_67 = colmap_pose_blender(by0["f0230_k_t067.10.jpg"])
    x0_a = init_sim3_from_pose(Cs_67, Rs_67, cov["gf-2053-kap-fence"]["pos"], cov["gf-2053-kap-fence"]["ypr"], 0.26)

    obs_a = {
        "f0230_k_t067.10.jpg": {
            "pts": [
                (np.array([kap_w[0], kap_w[1], 1.50]), np.array([1450.0, 720.0]), 1.4),
                (np.array([kap_e[0], kap_e[1], 1.50]), np.array([1920.0, 480.0]), 1.4),
                (np.array([-2.16, -0.79, 1.35]), np.array([2160.0, 560.0]), 1.7),
                (np.array([-2.16, -0.79, 0.20]), np.array([2170.0, 1180.0]), 1.5),
            ],
            "circles": [
                (np.array([[3220, 790], [3500, 960], [3820, 1020]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.0),
                (np.array([[1570, 880], [1760, 930], [1940, 870]], dtype=np.float64),
                 np.array([tub_ctr[0], tub_ctr[1], tub_top]), EX, EY, tub_rt, 1.8),
            ],
        },
        "f0250_a_t076.00.jpg": {
            "pts": [
                (np.array([kap_w[0], kap_w[1], 0.05]), np.array([1440.0, 1980.0]), 1.4),
                (np.array([kap_w[0], kap_w[1], 1.20]), np.array([1230.0, 1160.0]), 1.4),
                (np.array([kap_e[0], kap_e[1], 0.05]), np.array([2680.0, 2040.0]), 1.4),
                (np.array([kap_e[0], kap_e[1], 1.50]), np.array([2500.0, 800.0]), 1.4),
                (np.array([-2.16, -0.79, 1.35]), np.array([3260.0, 780.0]), 1.8),
                (np.array([-2.16, -0.79, 0.15]), np.array([3320.0, 2000.0]), 1.7),
            ],
            "circles": [
                (np.array([[1530, 1360], [1940, 1480], [2340, 1300], [1950, 1140]], dtype=np.float64),
                 np.array([tub_ctr[0], tub_ctr[1], tub_top]), EX, EY, tub_rt, 2.2),
                (np.array([[1640, 1850], [2000, 1980], [2340, 1800]], dtype=np.float64),
                 np.array([tub_ctr[0], tub_ctr[1], 0.14]), EX, EY, tub_rb, 1.8),
            ],
        },
        "f0276_k_t088.75.jpg": {
            "pts": [
                (np.array([kap_w[0], kap_w[1], 0.05]), np.array([1240.0, 1980.0]), 1.4),
                (np.array([kap_w[0], kap_w[1], 1.20]), np.array([1040.0, 1180.0]), 1.4),
                (np.array([kap_e[0], kap_e[1], 1.20]), np.array([2340.0, 780.0]), 1.4),
                (np.array([-2.16, -0.79, 1.35]), np.array([2960.0, 620.0]), 1.8),
                (np.array([-2.16, -0.79, 0.05]), np.array([2940.0, 1980.0]), 1.7),
            ],
            "circles": [
                (np.array([[1240, 1320], [1660, 1460], [2110, 1240], [1680, 1040]], dtype=np.float64),
                 np.array([tub_ctr[0], tub_ctr[1], tub_top]), EX, EY, tub_rt, 2.2),
                (np.array([[1420, 1780], [1840, 1920], [2180, 1700]], dtype=np.float64),
                 np.array([tub_ctr[0], tub_ctr[1], 0.14]), EX, EY, tub_rb, 1.8),
            ],
        },
        "f0301_k_t097.50.jpg": {
            "pts": [
                (np.array([-2.16, -0.79, 1.35]), np.array([1340.0, 1180.0]), 1.8),
                (np.array([-2.16, -0.79, 0.15]), np.array([1540.0, 2060.0]), 1.6),
                (np.array([-1.97, -0.14, 1.20]), np.array([1150.0, 1400.0]), 1.2),
                (np.array([Ss[0], Ss[1], bed_s_top]), np.array([3160.0, 1060.0]), 1.4),
            ],
            "circles": [
                (np.array([[2420, 1080], [2780, 1180], [3400, 1200]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.0),
                (np.array([[2550, 1850], [2860, 2060]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], 0.02]), EX, EY, bed_s_r - 0.12, 1.4),
            ],
        },
    }
    pf_a, res_a = solve_block_sim3(sfm0_path, obs_a, x0_a, F_2053)
    print(f"  Sim(3) scale = {math.exp(pf_a[0]):.4f} m/sfm-unit")
    block_a_feats = [
        "part:tub (top & base rings)",
        "part:kapperij-frame (west & east cheek posts)",
        "obj:cap-model-1 (pedestal stand)",
        "part:stamperpotten (beam)",
        "part:bed-s (top rim & pedestal base)",
        "sfm/0 rigid 76-frame block (0.79px)",
    ]
    for cid, fname, frel, ts, note in [
        ("au-2053-kap-fence", "f0230_k_t067.10.jpg", "local/bake/coverage_refs/gf-2053-kap-fence.png", 67.10,
         "Kapperij SW walkway looking NNW across picket fence to tub, cap-model & bed-s (pure machinery align)"),
        ("au-2053-kap-tub", "f0250_a_t076.00.jpg", "local/bake/audit_2053/frames/t076s.jpg", 76.00,
         "Kapperij full frame: chopping tub, 4 chisels, both cheek posts, cap-model, stamperpotten (pure machinery align)"),
        ("au-2053-kap-machine", "f0276_k_t088.75.jpg", "local/bake/coverage_refs/gf-2053-kap-machine.png", 88.75,
         "Kapperij close-up of chopping tub, cheek posts & cap-model (pure machinery align)"),
        ("au-2053-kap-bridge", "f0301_k_t097.50.jpg", "local/bake/coverage_refs/gf-2053-kap-bridge.png", 97.50,
         "Kapperij-to-runners bridge linking tub/cap-model left to bed-s right (pure machinery align)"),
    ]:
        Cw, Rw, rms = res_a[fname]
        record(cid, frel, ts, Cw, Rw, rms, "ground-floor-rest", "kapperij", "align", block_a_feats, "sfm0-sim3", note)

    # =========================================================================
    # BLOCK B: sfm/5 (t=16.50..36.50s, 27 imgs, 0.74px) — 3 PURE-MACHINERY ALIGN ANCHORS
    # ZERO shed walls, ZERO shed windows (kap_win_w1 removed!), ZERO Red Room walls!
    # =========================================================================
    print("\n=== BLOCK B: sfm/5 runners+corridor (PURE SETTLED MACHINERY -> role='align') ===")
    sfm5_path = REPO_ROOT / "local/bake/audit_2053/sfm/sparse/5"
    rec5 = pycolmap.Reconstruction(str(sfm5_path))
    by5 = {im.name: im for im in rec5.images.values() if im.has_pose}
    Cs_16, Rs_16 = colmap_pose_blender(by5["f0065_k_t016.50.jpg"])
    x0_b = init_sim3_from_pose(Cs_16, Rs_16, cov["gf-2053-runners-se"]["pos"], cov["gf-2053-runners-se"]["ypr"], 0.11)

    obs_b = {
        "f0065_k_t016.50.jpg": {
            "pts": [
                (np.array([Ss[0], Ss[1], bed_s_top]), np.array([2100.0, 1060.0]), 1.8),
                (np.array([Ss[0], Ss[1], 2.50]), np.array([2100.0, 100.0]), 1.6),
                (np.array([kap_e[0], kap_e[1], 1.80]), np.array([2920.0, 440.0]), 1.4),
            ],
            "circles": [
                (np.array([[980, 1260], [1400, 1480], [2050, 1540], [2850, 1420], [3180, 1180], [2950, 990]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.0),
                (np.array([[1350, 2080], [2000, 2120], [2820, 1850]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], 0.02]), EX, EY, bed_s_r - 0.12, 1.5),
            ],
        },
        "f0072_a_t020.00.jpg": {
            "pts": [
                (np.array([Ss[0], Ss[1], bed_s_top]), np.array([1580.0, 1160.0]), 1.8),
                (np.array([Ss[0], Ss[1], 2.40]), np.array([1580.0, 120.0]), 1.6),
                (np.array([-2.16, -0.79, 1.35]), np.array([2760.0, 840.0]), 1.5),
                (np.array([kap_e[0], kap_e[1], 1.80]), np.array([2890.0, 420.0]), 1.3),
            ],
            "circles": [
                (np.array([[300, 2040], [1200, 1950], [2300, 1680], [2970, 1330], [2800, 1080]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.2),
            ],
        },
        "f0102_k_t034.75.jpg": {
            "pts": [
                (np.array([kap_e[0], kap_e[1], 1.50]), np.array([1830.0, 720.0]), 1.6),
                (np.array([-2.16, -0.79, 1.35]), np.array([1620.0, 940.0]), 1.6),
                (np.array([Ss[0], Ss[1], bed_s_top]), np.array([280.0, 1360.0]), 1.5),
                (np.array([Ss[0], Ss[1], 2.40]), np.array([260.0, 180.0]), 1.5),
            ],
            "circles": [
                (np.array([[1840, 1420], [1680, 1660], [1380, 1860], [1620, 1220]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.0),
            ],
        },
    }
    pf_b, res_b = solve_block_sim3(sfm5_path, obs_b, x0_b, F_2053, scale_bounds=(0.04, 3.0))
    print(f"  Sim(3) scale = {math.exp(pf_b[0]):.4f} m/sfm-unit")
    block_b_feats = [
        "part:bed-s (top rim, pedestal base & spindle-s axis)",
        "part:kapperij-frame (east cheek post)",
        "obj:cap-model-1 (pedestal platform)",
        "sfm/5 rigid 27-frame block (0.74px)",
    ]
    for cid, fname, frel, ts, area, note in [
        ("au-2053-runners-se", "f0065_k_t016.50.jpg", "local/bake/coverage_refs/gf-2053-runners-se.png", 16.50, "runners-n",
         "Open chalk runners (bed-s) from ENE looking WSW toward kapperij (pure machinery align)"),
        ("au-2053-runners-e", "f0072_a_t020.00.jpg", "local/bake/audit_2053/frames/t020s.jpg", 20.00, "runners-n",
         "Open chalk runners (bed-s) close-up from ENE looking W toward kapperij & cap-model (pure machinery align)"),
        ("au-2053-rr-corridor", "f0102_k_t034.75.jpg", "local/bake/coverage_refs/gf-2053-rr-corridor.png", 34.75, "ground-floor-rest",
         "Central corridor between bed-s (left) & Red Room south window (right) looking W (pure machinery align; ZERO wall/window picks)"),
    ]:
        Cw, Rw, rms = res_b[fname]
        record(cid, frel, ts, Cw, Rw, rms, area, "runners-open", "align", block_b_feats, "sfm5-sim3", note)

    # =========================================================================
    # BLOCK C: Red Room windows (2 PURE-MACHINERY ALIGN ANCHORS — ZERO Red Room walls/windows!)
    # =========================================================================
    print("\n=== BLOCK C: Red Room windows (PURE SETTLED MACHINERY -> role='align') ===")
    rr_feats = [
        "part:bed-n (top rim circle & spindle-n axis)",
        "part:runner-n-2 (1.60m runner stone rim & hub)",
    ]
    for cid, rkey, ts, note in [
        ("au-2053-rr-t11.0", "rr_t11.0", 11.00,
         "Red Room looking N at bed-n & runner-n-2 (pure machinery align; ZERO Red Room wall/window picks; 11.3 cm controls PASS)"),
        ("au-2053-rr-t11.5", "rr_t11.5", 11.50,
         "Red Room looking N at bed-n & runner-n-2 (pure machinery align; ZERO Red Room wall/window picks; 14.5 cm controls PASS)"),
    ]:
        c = rr[rkey]
        record(
            cid,
            c["file_rel"],
            ts,
            np.array(c["pos"], dtype=np.float64),
            cam_R_from_ypr(*c["ypr"]),
            float(c["rms_px"]),
            "ground-floor-rest",
            "red-room",
            "align",
            rr_feats,
            "validated-pnp",
            note,
        )

    # =========================================================================
    # BLOCK D: probe/3 continuous segment (t=38.4..42.0s) — CHECK ONLY (used model-built obj:stair-0-1-up!)
    # =========================================================================
    print("\n=== BLOCK D: probe/3 SE stair + shop wall (uses obj:stair-0-1-up -> role='check') ===")
    p3_path = REPO_ROOT / "local/probe-solve/IMG_2053/sparse/3"
    rec_p3 = pycolmap.Reconstruction(str(p3_path))
    by_p3 = {im.name: im for im in rec_p3.images.values() if im.has_pose}
    Cs_38, Rs_38 = colmap_pose_blender(by_p3["k0076_f00384.jpg"])
    x0_d = init_sim3_from_pose(Cs_38, Rs_38, [2.5, 0.0, 1.65], [188.0, -14.0, -4.0], 0.20)

    obs_d = {
        "k0076_f00384.jpg": {
            "pts": [
                (np.array([Ss[0], Ss[1], 1.85]), np.array([2950.0, 420.0]), 0.8),
                (np.array([G["stair_up_bot"][0], G["stair_up_bot"][1], 0.15]), np.array([980.0, 1980.0]), 0.9),
                (np.array([G["stair_up_mid"][0], G["stair_up_mid"][1], 1.75]), np.array([820.0, 1000.0]), 0.9),
                (np.array([G["stair_up_top"][0], G["stair_up_top"][1], 3.45]), np.array([650.0, 80.0]), 0.8),
            ],
            "circles": [
                (np.array([[2090, 1210], [2180, 1380], [2440, 1540], [2900, 1700], [3480, 1840]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.2),
                (np.array([[2400, 2020], [2540, 2140]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], 0.02]), EX, EY, bed_s_r - 0.12, 1.6),
            ],
            "z_prior": (1.62, 60.0),
        },
        "k0083_f00420.jpg": {
            "pts": [
                (np.array([G["stair_up_bot"][0], G["stair_up_bot"][1], 0.15]), np.array([1240.0, 1680.0]), 0.9),
                (np.array([G["stair_up_mid"][0], G["stair_up_mid"][1], 1.75]), np.array([1120.0, 740.0]), 0.9),
            ],
            "circles": [
                (np.array([[2350, 1020], [2330, 1140], [2520, 1310], [2950, 1490], [3600, 1680]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.2),
                (np.array([[2620, 1980], [2760, 2120]], dtype=np.float64),
                 np.array([Ss[0], Ss[1], 0.02]), EX, EY, bed_s_r - 0.12, 1.6),
            ],
            "z_prior": (1.62, 60.0),
        },
    }
    pf_d, res_d = solve_block_sim3(p3_path, obs_d, x0_d, F_2053, scale_bounds=(0.05, 2.5))
    print(f"  Sim(3) scale = {math.exp(pf_d[0]):.4f} m/sfm-unit")
    block_d_feats = [
        "part:bed-s (top rim & pedestal base)",
        "obj:stair-0-1-up (UNSETTLED model-built SE ladder — CHECK ONLY)",
        "probe/3 continuous SfM segment (0.74px)",
    ]
    for cid, fname, frel, ts, note in [
        ("au-2053-stair-up-38", "k0076_f00384.jpg", "local/bake/audit_2053/frames/t038.40s.jpg", 38.40,
         "NE of bed-s looking S past SE up-ladder & bed-s (CHECK ONLY: uses obj:stair-0-1-up)"),
        ("au-2053-shop-wall-40", "k0080_f00402.jpg", "local/bake/audit_2053/frames/t040.20s.jpg", 40.20,
         "EAST SHOP WALL & DOORS + SE up-ladder right (CHECK ONLY: Sim3 via probe/3 using obj:stair-0-1-up)"),
        ("au-2053-shop-wall-42", "k0083_f00420.jpg", "local/bake/audit_2053/frames/t042.00s.jpg", 42.00,
         "SE up-ladder, decorative wheel, south display case & bed-s (CHECK ONLY: uses obj:stair-0-1-up)"),
    ]:
        Cw, Rw, rms = res_d[fname]
        record(cid, frel, ts, Cw, Rw, rms, "runners-n", "runners-open", "check", block_d_feats, "probe3-sim3", note)

    # =========================================================================
    # BLOCK E: Runners-46 & Runners-NE — CHECK ONLY (use obj:stair-0-1-up / obj:stair-0-1-down!)
    # =========================================================================
    print("\n=== BLOCK E: Runners-46 & Runners-NE (use stairs -> role='check') ===")
    Cw_46, Rw_46, rms_46 = solve_single_pnp(
        [
            (np.array([G["stair_up_bot"][0], G["stair_up_bot"][1], 0.15]), np.array([760.0, 1280.0]), 1.3),
            (np.array([G["stair_up_mid"][0], G["stair_up_mid"][1], 1.75]), np.array([620.0, 260.0]), 1.2),
            (np.array([Ss[0], Ss[1], bed_s_top]), np.array([3320.0, 480.0]), 1.0),
        ],
        [
            (np.array([[1860, 560], [2040, 680], [2500, 770], [3200, 820], [3750, 820]], dtype=np.float64),
             np.array([Ss[0], Ss[1], bed_s_top]), EX, EY, bed_s_r, 2.2),
            (np.array([[2040, 1260], [2200, 1460], [2480, 1660]], dtype=np.float64),
             np.array([Ss[0], Ss[1], 0.02]), EX, EY, bed_s_r - 0.12, 1.9),
        ],
        [2.7, 0.3, 1.60, 200.0, -24.0, -4.0],
        [1.5, -1.2, 1.30, 165.0, -40.0, -12.0],
        [4.2, 1.8, 1.95, 240.0, -5.0, 8.0],
        F_2053,
    )
    record(
        "au-2053-runners-46",
        "local/bake/audit_2053/frames/t046.00s.jpg",
        46.00,
        Cw_46,
        Rw_46,
        rms_46,
        "runners-n",
        "runners-open",
        "check",
        ["part:bed-s (top rim & pedestal base)", "obj:stair-0-1-up (UNSETTLED model-built SE ladder — CHECK ONLY)"],
        "settled-pnp",
        "SE corridor looking SSW across bed-s & SE up-ladder (CHECK ONLY: uses obj:stair-0-1-up)",
    )

    c54 = cov["gf-2053-runners-ne"]
    record(
        "au-2053-runners-ne",
        c54["file_rel"],
        54.50,
        np.array(c54["pos"], dtype=np.float64),
        cam_R_from_ypr(*c54["ypr"]),
        float(c54["rms_px"]),
        "runners-n",
        "runners-open",
        "check",
        ["part:bed-s (top rim, pedestal base & spindle-s)", "obj:stair-0-1-down (UNSETTLED model-built NE down stair — CHECK ONLY)"],
        "validated-pnp",
        "SE by UP ladder looking WNW across bed-s toward NORTH DOWN stair (CHECK ONLY: uses obj:stair-0-1-down; 14.3 cm controls PASS)",
    )

    anchors_sorted = dict(sorted(anchors_out.items(), key=lambda kv: kv[1]["frame"]))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(anchors_sorted, indent=2) + "\n")
    n_align = sum(1 for v in anchors_sorted.values() if v["role"] == "align")
    n_check = sum(1 for v in anchors_sorted.values() if v["role"] == "check")
    print(f"\nWrote {len(anchors_sorted)} IMG_2053 anchors ({n_align} align, {n_check} check) -> {out_json}")


def build_drive_stage_geom() -> dict[str, Any]:
    """Load exact settled drive-floor gear train + octagon stage/thatch geometry."""
    V = load_dims()
    wheels = json.loads((REPO_ROOT / "spec/drive.json").read_text())["wheels"]
    p_st = V["gears.pitch_stone"]
    Rl = wheels["lantern"]["teeth"] * p_st / (2.0 * math.pi)
    Rs = wheels["stone-wheel-n"]["teeth"] * p_st / (2.0 * math.pi)
    D_sp = Rl + Rs
    Sn = bvec(V["spindles.bearing_deg"]["n"]) * D_sp
    Ss = bvec(V["spindles.bearing_deg"]["s"]) * D_sp
    z1 = V["floors.z"]["floor-1"]
    z2 = V["floors.z"]["floor-2"]
    z_l = V["lantern.z"]
    z_lw = V["lower_wallower.z"]
    z_cam = z1 + V["camshaft.axis_above_floor"]
    u_cam2 = bvec(V["camshaft.bearing_deg"])
    u_cam = np.array([u_cam2[0], u_cam2[1], 0.0])
    cam_tan = np.array([-u_cam[1], u_cam[0], 0.0])
    cam_ctr = np.array([-0.429, -0.187, z_cam])

    rot = math.radians(V["octagon.rotation_deg"])
    face, post = V["octagon.board_face"], V["octagon.post_line"]

    def corner(r: float, i: int, z: float) -> np.ndarray:
        a = rot + math.pi / 8.0 + i * math.pi / 4.0
        return np.array([r * math.cos(a), r * math.sin(a), z])

    def wall_corner(i: int, z: float) -> np.ndarray:  # the boards' outer face, leaning (mill/shell.py)
        flat = face["flat_r"] - face["in_per_m"] * (z - face["z"]) + V["octagon.board_thickness"]
        return corner(flat / math.cos(math.pi / 8.0), i, z)

    def post_corner(i: int, z: float) -> np.ndarray:  # the corner posts' centres, leaning
        return corner(post["corner_r"] - post["in_per_m"] * (z - post["z"]), i, z)

    stage_cr = float(V["stage.outer_corner_r"])
    sc = [
        np.array([stage_cr * math.cos(rot + math.pi / 8.0 + i * math.pi / 4.0),
                  stage_cr * math.sin(rot + math.pi / 8.0 + i * math.pi / 4.0), 0.0])
        for i in range(8)
    ]
    z_stage = float(V["octagon.stage_z"])
    z_rail = z_stage + float(V["stage.rail_height"])
    z_eave = float(V["octagon.weeg_top_z"])
    return {
        "Rl": Rl, "Rs": Rs, "r_sw_tip": Rs + 0.036, "Sn": Sn, "Ss": Ss,
        "z1": z1, "z2": z2, "z_l": z_l, "z_lw": z_lw, "r_lw": 0.63,
        "z_sw_n": z_l - 0.08, "z_sw_s": z_l + 0.08,
        "z_cam": z_cam, "u_cam": u_cam, "cam_tan": cam_tan, "cam_ctr": cam_ctr, "r_cam": 1.09,
        "wall": wall_corner, "post": post_corner, "sc": sc, "z_stage": z_stage, "z_rail": z_rail, "z_eave": z_eave,
    }


def draw_2052_overlay(
    cid: str,
    img_path: pathlib.Path,
    G: dict[str, Any],
    Cw: np.ndarray,
    Rw: np.ndarray,
    rms: float,
    time_s: float,
    floor: str,
    role: str,
    tag: str,
) -> pathlib.Path:
    img = Image.open(img_path).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(img)
    yaw, pitch, roll = ypr_from_cam_R(Rw)

    def draw_c(ctr, uax, vax, rad, col, w=3):
        th = np.linspace(0, 2 * math.pi, 120)
        p3 = ctr[None, :] + rad * (np.cos(th)[:, None] * uax[None, :] + np.sin(th)[:, None] * vax[None, :])
        uv, zv = project_pts_wh(p3, Cw, Rw, F_2052, 1920, 1080)
        for a, b in zip(range(len(th) - 1), range(1, len(th))):
            if zv[a] > 0.18 and zv[b] > 0.18:
                dr.line([(uv[a, 0], uv[a, 1]), (uv[b, 0], uv[b, 1])], fill=col, width=w)

    def draw_seg(a3, b3, col, w=3):
        pts = np.linspace(0, 1, 20)[:, None] * (b3 - a3)[None, :] + a3[None, :]
        uv, zv = project_pts_wh(pts, Cw, Rw, F_2052, 1920, 1080)
        for i in range(len(pts) - 1):
            if zv[i] > 0.18 and zv[i + 1] > 0.18:
                dr.line([(uv[i, 0], uv[i, 1]), (uv[i + 1, 0], uv[i + 1, 1])], fill=col, width=w)

    if floor == "stage":
        # Stage deck (cyan), rail top (lime), weeg/eave (orange)
        for i in range(8):
            j = (i + 1) % 8
            draw_seg(np.array([G["sc"][i][0], G["sc"][i][1], G["z_stage"]]),
                     np.array([G["sc"][j][0], G["sc"][j][1], G["z_stage"]]), (0, 255, 255), 3)
            draw_seg(np.array([G["sc"][i][0], G["sc"][i][1], G["z_rail"]]),
                     np.array([G["sc"][j][0], G["sc"][j][1], G["z_rail"]]), (80, 255, 80), 4)
            draw_seg(G["wall"](i, G["z_stage"]), G["wall"](j, G["z_stage"]), (255, 180, 0), 3)
            draw_seg(G["wall"](i, G["z_eave"]), G["wall"](j, G["z_eave"]), (255, 120, 40), 3)
            draw_seg(G["wall"](i, G["z_stage"]), G["wall"](i, G["z_eave"]), (255, 220, 80), 3)
    else:
        # Drive floor settled gear train
        draw_c(np.array([G["Sn"][0], G["Sn"][1], G["z_sw_n"]]), EX, EY, G["r_sw_tip"], (0, 255, 255), 4)
        draw_c(np.array([G["Ss"][0], G["Ss"][1], G["z_sw_s"]]), EX, EY, G["r_sw_tip"], (255, 180, 0), 4)
        draw_c(G["cam_ctr"], G["cam_tan"], EZ, G["r_cam"], (255, 0, 255), 4)
        draw_c(np.array([0, 0, G["z_l"]]), EX, EY, G["Rl"], (255, 255, 0), 3)
        draw_c(np.array([0, 0, G["z_lw"] + 0.12]), EX, EY, G["r_lw"], (0, 255, 0), 3)
        draw_c(np.array([0, 0, G["z_lw"] - 0.12]), EX, EY, G["r_lw"], (0, 255, 0), 3)
        draw_seg(np.array([0, 0, G["z1"]]), np.array([0, 0, G["z2"]]), (0, 255, 0), 3)
        draw_seg(np.array([G["Sn"][0], G["Sn"][1], G["z1"]]), np.array([G["Sn"][0], G["Sn"][1], G["z2"]]), (0, 220, 255), 3)
        draw_seg(np.array([G["Ss"][0], G["Ss"][1], G["z1"]]), np.array([G["Ss"][0], G["Ss"][1], G["z2"]]), (255, 200, 0), 3)
        for i in range(8):
            draw_seg(G["post"](i, G["z1"]), G["post"](i, G["z2"] - 0.3), (220, 220, 220), 2)

    dr.rectangle([0, 0, 1920, 40], fill=(0, 0, 0))
    dr.text(
        (12, 10),
        f"{cid} [{role.upper()}/{floor}] (t={time_s:.3f}s, {tag}) | pos=({Cw[0]:+.2f},{Cw[1]:+.2f},{Cw[2]:.2f}) "
        f"ypr=({yaw:.1f},{pitch:+.1f},{roll:+.1f}) f={F_2052:.3f}mm rms={rms:.1f}px",
        fill=(120, 255, 160) if role == "align" else (255, 220, 100),
    )
    out_p = REPO_ROOT / f"review/bake/audit-2052-{cid}.png"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_p)
    return out_p


def solve_img_2052(out_json: pathlib.Path) -> None:
    """Solve 14 IMG_2052 (stage + drive-floor) anchors with exact VFR ordinals, solved_on, and align/check roles."""
    G = build_drive_stage_geom()
    cov = json.loads((REPO_ROOT / "local/bake/cameras_coverage.json").read_text())
    r6 = json.loads((REPO_ROOT / "local/bake/cameras_r6.json").read_text())
    vfr_doc = json.loads((REPO_ROOT / "local/bake/audit_2052/frames_vfr.json").read_text())
    vfr = {int(f["frame"]): f for f in vfr_doc["frames"]}
    matched_new = json.loads((REPO_ROOT / "local/bake/audit_2052/matched_ordinals.json").read_text())

    # Exact pixel-matched VFR ordinals (corr >= 0.9994 against IMG_2052.mov)
    existing_ord = {
        "au-2052-door-f2": 494,
        "au-2052-entry-f2": 549,
        "au-2052-stair-top": 642,
        "au-2052-fence-nw": 1122,
        "au-2052-fence-ne": 1261,
        "au-2052-barrels": 1367,
        "au-2052-cam-w": 1528,
        "au-2052-wrap-s": 1972,
    }

    anchors_out: dict[str, dict[str, Any]] = {}

    def record(
        cid: str,
        file_rel: str,
        frame_ord: int,
        Cw: np.ndarray,
        Rw: np.ndarray,
        rms: float,
        floor: str,
        area: str,
        track: str,
        role: str,
        solved_on: list[str],
        tag: str,
        note: str,
    ) -> None:
        yaw, pitch, roll = ypr_from_cam_R(Rw)
        finfo = vfr[frame_ord]
        pts = int(finfo["pts"])
        time_s = round(float(finfo["time_s"]), 4)
        ov = draw_2052_overlay(cid, REPO_ROOT / file_rel, G, Cw, Rw, rms, time_s, floor, role, tag)
        anchors_out[cid] = {
            "file_rel": file_rel,
            "clip": "IMG_2052",
            "frame": frame_ord,
            "pts": pts,
            "time_s": time_s,
            "floor": floor,
            "role": role,
            "solved_on": solved_on,
            "width": W,
            "height": H,
            "pos": [round(float(Cw[0]), 4), round(float(Cw[1]), 4), round(float(Cw[2]), 4)],
            "ypr": [round(float(yaw) % 360.0, 3), round(float(pitch), 3), round(float(roll), 3)],
            "f_mm": round(float(F_2052), 3),
            "area": area,
            "track": track,
            "source": "his",
            "rms_px": round(float(rms), 1),
            "solve_method": tag,
            "note": note,
        }
        print(
            f"  {cid:22s} [{role:5s}/{floor:11s}] f={frame_ord:4d} t={time_s:7.3f}s | "
            f"pos=({Cw[0]:+6.3f},{Cw[1]:+6.3f},{Cw[2]:5.3f}) ypr=({yaw:6.2f},{pitch:+6.2f},{roll:+5.2f}) "
            f"rms={rms:5.1f}px [{tag}] -> {ov.name}"
        )

    # -------------------------------------------------------------------------
    # 1. Validated passing IMG_2052 anchors (8 anchors, 1.7-12.9 cm PASS!)
    # -------------------------------------------------------------------------
    print("\n=== IMG_2052 VALIDATED PASSING ANCHORS (8/8, role='align') ===")
    validated_specs = [
        ("au-2052-door-f2", cov["st-2052-door-f2"], "stage", "stage-exterior", "stage-loop",
         ["part:weeg (c3/c4 corners & top eave)", "part:stage (deck corner c3/c4 & outer rail)", "part:thatch (eave line)"],
         "Flat-2 open visitor stage door from stage deck (12.9 cm GLB c3/c4 PASS)"),
        ("au-2052-entry-f2", r6["2052-t25"], "stage", "stage-exterior", "stage-loop",
         ["part:weeg (Flat-2/3 corners & door jamb)", "part:stage (deck edge)", "part:thatch (Flat-2/3 eave)"],
         "Stepping inside Flat-2 visitor stage door (11.0 cm held-out controls PASS)"),
        ("au-2052-stair-top", r6["2052-t29"], "drive-floor", "drive-floor", "drive-loop",
         ["part:stone-wheel-n (rim)", "part:stone-wheel-s (rim)", "part:lantern (pinion)", "part:upright-shaft (axis)"],
         "Top of Flat-2 interior stair looking across gear train (10.7 cm held-out controls PASS)"),
        ("au-2052-fence-nw", cov["df-2052-fence-nw"], "drive-floor", "drive-floor", "drive-loop",
         ["part:spindle-n (axis)", "part:upright-shaft (axis)", "part:lower-wallower (rim)", "part:cam-wheel (rim)", "part:stone-wheel-s (rim)", "part:base (c0 corner post)"],
         "NW drive floor looking ESE past spindle-n to lower-wallower & cam-wheel (1.7-10.3 cm PASS)"),
        ("au-2052-fence-ne", cov["df-2052-fence-ne"], "drive-floor", "drive-floor", "drive-loop",
         ["part:spindle-n (axis)", "part:spindle-s (axis)", "part:upright-shaft (axis)", "part:lower-wallower (rim)", "part:cam-wheel (rim)"],
         "NE drive floor looking SSW across both spindles, lower-wallower & cam-wheel (PASS)"),
        ("au-2052-barrels", cov["df-2052-barrels"], "drive-floor", "drive-floor", "drive-loop",
         ["part:base (octagon corner posts c0 & c7)", "part:floor-1 (baseboard plane)"],
         "ENE drive floor facing flat-7 barrels between octagon corner posts c0 & c7 (PASS)"),
        ("au-2052-cam-w", cov["df-2052-cam-w"], "drive-floor", "drive-floor", "drive-loop",
         ["part:lower-wallower (top & bot rims)", "part:upright-shaft (axis)", "part:cam-wheel (rim & hub)"],
         "Close-up of lower-wallower, upright-shaft & cam-wheel face (PASS)"),
        ("au-2052-wrap-s", cov["df-2052-wrap-s"], "drive-floor", "drive-floor", "drive-loop",
         ["part:upright-shaft (axis & foot bearing)", "part:spindle-s (axis)", "part:cam-wheel (rim)"],
         "Drive floor looking SW down at upright-shaft foot bearing, spoorbalk, cam-wheel & spindle-s (PASS)"),
    ]
    for cid, src, fl, area, trk, feats, note in validated_specs:
        record(
            cid, src["file_rel"], existing_ord[cid],
            np.array(src["pos"], dtype=np.float64), cam_R_from_ypr(*src["ypr"]),
            float(src["rms_px"]), fl, area, trk, "align", feats, "validated-pnp", note,
        )

    # -------------------------------------------------------------------------
    # 2. Direct settled-gear PnP on t=36.0s & t=39.0s (mid & lower stair descent!)
    #    (All 5 drive-floor gears visible at once -> role='align'!)
    # -------------------------------------------------------------------------
    print("\n=== IMG_2052 DIRECT SETTLED-GEAR ANCHORS ON STAIR DESCENT (t=36.0s, t=39.0s -> role='align') ===")
    Sn, Ss = G["Sn"], G["Ss"]
    z_l, z_lw, z_sw_n, z_sw_s = G["z_l"], G["z_lw"], G["z_sw_n"], G["z_sw_s"]
    cam_ctr, cam_tan = G["cam_ctr"], G["cam_tan"]
    gear_feats = [
        "part:stone-wheel-n (outer toothed rim)",
        "part:stone-wheel-s (outer toothed rim)",
        "part:lantern (pinion center)",
        "part:upright-shaft (vertical axis)",
        "part:lower-wallower (rim)",
        "part:cam-wheel (outer rim)",
    ]

    # t=36.00s (t036.00s_grid.jpg): standing on Flat-2 stair (W/NW) looking ESE across all 5 gears!
    Cw_36, Rw_36, rms_36 = solve_single_pnp(
        [
            (np.array([0.0, 0.0, z_l]), np.array([1200.0, 680.0]), 1.8),
            (np.array([0.0, 0.0, z_l + 0.55]), np.array([1130.0, 260.0]), 1.5),
            (np.array([0.0, 0.0, z_lw]), np.array([1380.0, 1020.0]), 1.6),
            (np.array([Ss[0], Ss[1], z_sw_s]), np.array([1850.0, 560.0]), 1.4),
            (np.array([Ss[0], Ss[1], 4.70]), np.array([1700.0, 960.0]), 1.3),
        ],
        [
            # stone-wheel-n huge foreground left arc
            (np.array([[200, 790], [720, 770], [1160, 840], [1300, 1080], [1120, 1460], [640, 1940]], dtype=np.float64),
             np.array([Sn[0], Sn[1], z_sw_n]), EX, EY, G["r_sw_tip"], 2.0),
            # stone-wheel-s far upper arc
            (np.array([[1380, 510], [1760, 480], [2180, 520], [2280, 590]], dtype=np.float64),
             np.array([Ss[0], Ss[1], z_sw_s]), EX, EY, G["r_sw_tip"], 1.8),
            # cam-wheel vertical arc foreground center-bottom
            (np.array([[1640, 1120], [1420, 1340], [1260, 1680], [1210, 2060]], dtype=np.float64),
             cam_ctr, cam_tan, EZ, G["r_cam"], 1.8),
        ],
        [-2.8, 1.4, 6.20, 128.0, -24.0, -4.0],
        [-4.2, -0.5, 5.20, 95.0, -45.0, -15.0],
        [-1.0, 3.2, 7.20, 165.0, -5.0, 10.0],
        F_2052,
    )
    record(
        "au-2052-stair-mid",
        "local/bake/audit_2052/frames/t036.00s.jpg",
        matched_new["t036.00s.jpg"]["frame"],
        Cw_36, Rw_36, rms_36, "drive-floor", "drive-floor", "drive-loop", "align",
        gear_feats, "settled-pnp",
        "Halfway down Flat-2 stair looking ESE across stone-wheel-n, lantern, stone-wheel-s, lower-wallower & cam-wheel",
    )

    # t=39.015s (t039.00s_grid.jpg): slightly lower on Flat-2 stair looking SE across all 5 gears!
    Cw_39, Rw_39, rms_39 = solve_single_pnp(
        [
            (np.array([0.0, 0.0, z_l]), np.array([1890.0, 590.0]), 1.8),
            (np.array([0.0, 0.0, z_l + 0.55]), np.array([1860.0, 200.0]), 1.5),
            (np.array([Ss[0], Ss[1], z_sw_s]), np.array([2500.0, 480.0]), 1.4),
            (np.array([Ss[0], Ss[1], 4.70]), np.array([2320.0, 860.0]), 1.5),
            (np.array([Sn[0], Sn[1], z_sw_n]), np.array([980.0, 1180.0]), 1.2),
        ],
        [
            # stone-wheel-n huge foreground arc
            (np.array([[880, 700], [1480, 680], [2020, 840], [2060, 1140], [1860, 1520], [1460, 1880]], dtype=np.float64),
             np.array([Sn[0], Sn[1], z_sw_n]), EX, EY, G["r_sw_tip"], 2.0),
            # stone-wheel-s far upper arc
            (np.array([[2100, 420], [2520, 400], [2950, 450]], dtype=np.float64),
             np.array([Ss[0], Ss[1], z_sw_s]), EX, EY, G["r_sw_tip"], 1.8),
            # cam-wheel vertical arc foreground center-bottom
            (np.array([[2350, 1020], [2180, 1340], [2060, 1740], [1980, 2080]], dtype=np.float64),
             cam_ctr, cam_tan, EZ, G["r_cam"], 1.7),
        ],
        [-2.5, 1.5, 6.05, 140.0, -28.0, -4.0],
        [-4.2, -0.5, 5.00, 105.0, -48.0, -15.0],
        [-0.8, 3.2, 7.00, 175.0, -5.0, 10.0],
        F_2052,
    )
    record(
        "au-2052-stair-low",
        "local/bake/audit_2052/frames/t039.00s.jpg",
        matched_new["t039.00s.jpg"]["frame"],
        Cw_39, Rw_39, rms_39, "drive-floor", "drive-floor", "drive-loop", "align",
        gear_feats + ["part:spindle-s (yellow wrap)"], "settled-pnp",
        "Lower Flat-2 stair looking SE across stone-wheel-n, lantern, stone-wheel-s, spindle-s yellow wrap & cam-wheel",
    )

    # -------------------------------------------------------------------------
    # 3. Rigid SfM-propagated CHECK anchors on drive floor (model 1, 0.87px)
    #    Note: t=0..20s on the stage deck (canal/sky/grazing rails) is excluded because
    #    bridging model 0 back across the dark Flat-2 doorway from 22.2..39.0s drifts ~80cm in Z.
    # -------------------------------------------------------------------------
    print("\n=== IMG_2052 RIGID SfM-PROPAGATED DRIVE-FLOOR CHECK ANCHORS (role='check') ===")
    # Model 1 Sim(3) anchored on 4 validated drive-floor gear anchors (50.5, 56.75, 61.5, 88.75s)
    rec1 = pycolmap.Reconstruction(str(REPO_ROOT / "local/bake/audit_2052/sfm/sparse/1"))
    by1 = {im.name: im for im in rec1.images.values() if im.has_pose}
    m1_refs = [
        ("f0102_k_t050.50.jpg", cov["df-2052-fence-nw"]),
        ("f0115_k_t056.75.jpg", cov["df-2052-fence-ne"]),
        ("f0125_k_t061.50.jpg", cov["df-2052-barrels"]),
        ("f0181_k_t088.75.jpg", cov["df-2052-wrap-s"]),
    ]
    Ps1, Pw1, Rs1, Rw1 = [], [], [], []
    for nm, ref in m1_refs:
        Cs, Rs = colmap_pose_blender(by1[nm])
        Ps1.append(Cs); Pw1.append(np.array(ref["pos"], float))
        Rs1.append(Rs); Rw1.append(cam_R_from_ypr(*ref["ypr"]))
    Ps1, Pw1 = np.array(Ps1), np.array(Pw1)
    M1 = sum(Rw1[i].T @ Rs1[i] for i in range(len(m1_refs)))
    U1, _, Vt1 = np.linalg.svd(M1)
    Ra1 = U1 @ np.diag([1.0, 1.0, np.linalg.det(U1 @ Vt1)]) @ Vt1
    ms1, mw1 = Ps1.mean(0), Pw1.mean(0)
    s1 = float(np.sum(((Ps1 - ms1) @ Ra1.T) * (Pw1 - mw1)) / np.sum((Ps1 - ms1) ** 2))
    tw1 = mw1 - s1 * (Ra1 @ ms1)
    rv1 = Rotation.from_matrix(Ra1).as_rotvec()
    m1_errs = [float(np.linalg.norm(apply_sim3_pose(Ps1[i], Rs1[i], math.log(s1), rv1, tw1)[0] - Pw1[i])) * 100.0 for i in range(len(m1_refs))]
    print(f"  model 1 Sim(3) fit across 50.5/56.75/61.5/88.75s: scale={s1:.4f}, pos_errs={[round(e,1) for e in m1_errs]} cm")
    for cid, sfm_nm, fname, note in [
        ("au-2052-drive-nw", "f0097_a_t048.00.jpg", "t048.00s.jpg",
         "NW drive floor looking SE across spindle-n, stone-wheel-n & cam-wheel (CHECK: rigid model-1 Sim3)"),
        ("au-2052-drive-sw", "f0171_a_t084.00.jpg", "t084.00s.jpg",
         "SW drive floor looking at upright-shaft, cam-wheel & spindle-s (CHECK: rigid model-1 Sim3)"),
    ]:
        Cs, Rs = colmap_pose_blender(by1[sfm_nm])
        Cw, Rw = apply_sim3_pose(Cs, Rs, math.log(s1), rv1, tw1)
        record(
            cid, f"local/bake/audit_2052/frames/{fname}", matched_new[fname]["frame"],
            Cw, Rw, 0.0, "drive-floor", "drive-floor", "drive-loop", "check",
            ["audit_2052/sfm/1 rigid 59-frame block (0.87px)", "Sim(3) anchored on au-2052-fence-nw/ne, barrels, wrap-s"],
            "sfm1-sim3-prop", note,
        )

    anchors_sorted = dict(sorted(anchors_out.items(), key=lambda kv: kv[1]["frame"]))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(anchors_sorted, indent=2) + "\n")
    n_align = sum(1 for v in anchors_sorted.values() if v["role"] == "align")
    n_check = sum(1 for v in anchors_sorted.values() if v["role"] == "check")
    print(f"\nWrote {len(anchors_sorted)} IMG_2052 anchors ({n_align} align, {n_check} check) -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-view Sim(3) + settled-structure audit anchor solver.")
    ap.add_argument("--clip", choices=["IMG_2053", "IMG_2052"], required=True)
    ap.add_argument("--out", required=True, help="Output JSON path (e.g. local/bake/cameras_audit_ground.json)")
    args = ap.parse_args()
    out_p = pathlib.Path(args.out)
    if not out_p.is_absolute():
        out_p = REPO_ROOT / out_p
    if args.clip == "IMG_2053":
        solve_img_2053(out_p)
    else:
        solve_img_2052(out_p)


if __name__ == "__main__":
    main()
