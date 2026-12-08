"""Landmark-based camera solver and wireframe-overlay prover for IMG_2037 (drive floor)
and IMG_2053 (kapperij chopping tub / ground floor rest).

Usage:
  1. Pure Python solve (no Blender / no GPU needed):
       python3 blender/bake/solve_interior_cameras.py --solve --only 2037,2053
  2. Wireframe alignment proof in Blender:
       blender -b --factory-startup -P blender/bake/solve_interior_cameras.py -- \
           --overlay --only 2037,2053 --glb blender/out/mill.glb --out-dir review/bake
       python3 blender/bake/solve_interior_cameras.py --composite --only 2037,2053 --out-dir review/bake
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
BLENDER_DIR = REPO_ROOT / "blender"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from solve_2036_camera import (
    H_4K,
    W_4K,
    bvec,
    cam_R_from_ypr,
    circle_distance_residuals,
    load_dims,
    project_pts,
    rot_matrix_to_rodrigues,
)


def solve_2037(out_path: Path) -> dict:
    """Solve IMG_2037 drive-floor camera (WEST camshaft 246.4°, stone-wheel-s UPPER +0.08 m,
    stone-wheel-n LOWER -0.08 m, per docs/decisions.md#the-interior-layout and review/bake/handedness_verdict_evidence.png)."""
    from scipy.optimize import least_squares

    V = load_dims()
    wheels = json.loads((REPO_ROOT / "spec/drive.json").read_text())["wheels"]
    p_st = V["gears.pitch_stone"]
    Rl = wheels["lantern"]["teeth"] * p_st / (2.0 * math.pi)
    Rs = wheels["stone-wheel-n"]["teeth"] * p_st / (2.0 * math.pi)
    D_sp = Rl + Rs
    Sn = bvec(V["spindles.bearing_deg"]["n"]) * D_sp
    Ss = bvec(V["spindles.bearing_deg"]["s"]) * D_sp
    z_l = V["lantern.z"]  # 5.84 m
    # Verified layout (docs/decisions.md#the-interior-layout): stone-wheel-s (Red Room, yellow+grey wrap) is UPPER (+0.08 m, 5.92 m)
    # and stone-wheel-n (Open Chalk Runners) is LOWER (-0.08 m, 5.76 m); camshaft runs WEST (246.4°).
    z_sw_s = z_l + 0.08   # 5.92 m (right wheel in IMG_2037, above orange Red Room)
    z_sw_n = z_l - 0.08   # 5.76 m (left background wheel in IMG_2037)
    sw_thick = V["stone_wheel.rim"][1]    # 0.20 m
    z_lw = V["lower_wallower.z"]          # 5.1172 m
    z_cam = V["floors.z"]["floor-1"] + V["camshaft.axis_above_floor"]  # 4.07 m

    u_cam = bvec(246.4)  # WEST / WSW (Zaan water side)
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    cam_tan = np.array([-u_cam[1], u_cam[0], 0.0], dtype=np.float64)
    cam_ctr = np.array([-0.429, -0.187, z_cam], dtype=np.float64)
    sw_s_rim_bot = np.array([Ss[0], Ss[1], z_sw_s - sw_thick / 2.0], dtype=np.float64)
    sw_s_rim_top = np.array([Ss[0], Ss[1], z_sw_s + sw_thick / 2.0], dtype=np.float64)
    sw_n_rim_top = np.array([Sn[0], Sn[1], z_sw_n + sw_thick / 2.0], dtype=np.float64)
    r_sw_rim = Rs - 0.038   # ~1.49 m outer rim face
    r_sw_tip = Rs + 0.036   # ~1.564 m cog tips

    # 4K observations read directly from _grid_2037.png (local/material-refs/ref_2037_drive.png)
    # Right spindle (x=2430..2460) is spindle-s (yellow+grey wrap, Red Room directly below per IMG_2037 t=14-17.5s).
    obs_pts = [
        # (3D world point, observed 2D 4K pixel, weight, label)
        (np.array([0.0, 0.0, z_l + 0.32]),  np.array([1100.0,  540.0]), 1.5, "lantern_top_ctr"),
        (np.array([0.0, 0.0, z_l]),         np.array([1120.0,  710.0]), 1.5, "lantern_mid_ctr"),
        (np.array([0.0, 0.0, z_l - 0.32]),  np.array([1145.0,  885.0]), 1.5, "lantern_bot_ctr"),
        (np.array([0.0, 0.0, z_lw + 0.14]), np.array([1130.0, 1190.0]), 1.5, "lower_wallower_ctr"),
        (np.array([0.0, 0.0, 7.00]),        np.array([1135.0,  220.0]), 1.0, "upright_shaft_top"),
        (np.array([Ss[0], Ss[1], z_sw_s]),        np.array([2430.0,  650.0]), 1.5, "spindle_s_hub"),
        (np.array([Ss[0], Ss[1], z_sw_s - 0.88]), np.array([2435.0, 1280.0]), 1.5, "spindle_s_braces"),
        (np.array([Ss[0], Ss[1], 4.55]),          np.array([2460.0, 1690.0]), 1.3, "spindle_s_wrap"),
    ]
    obs_cam_wheel_uv = np.array([
        [90, 1550], [420, 1340], [880, 1265], [1320, 1390], [1660, 1680], [1840, 2060],
    ], dtype=np.float64)
    obs_sw_s_bot_uv = np.array([
        [1410, 780], [1700, 910], [2200, 945], [2800, 850], [3400, 650],
    ], dtype=np.float64)
    obs_sw_s_top_uv = np.array([
        [1330, 380], [1600, 220], [2000, 100], [2500, 65],
    ], dtype=np.float64)
    obs_sw_n_uv = np.array([
        [100, 580], [450, 680], [800, 760],
    ], dtype=np.float64)
    obs_lw_rim_uv = np.array([
        [740, 1185], [1135, 1150], [1505, 1195],
    ], dtype=np.float64)

    def residuals(p: np.ndarray) -> np.ndarray:
        x, y, z, yaw, pitch, roll, f_mm = p
        cam_pos = np.array([x, y, z], dtype=np.float64)
        R_wc = cam_R_from_ypr(yaw, pitch, roll)
        res = []
        # Very gentle focal prior allowing both 0.5x (~15.6mm) and 1x (~24mm) iPhone lenses
        res.append(np.array([(f_mm - 21.5) * 4.0]))
        for pt3, uv_obs, w, _ in obs_pts:
            pr, pz = project_pts(pt3[None, :], cam_pos, R_wc, f_mm)
            err = (pr[0] - uv_obs) * w if pz[0] > 0.15 else np.array([2000.0, 2000.0])
            res.append(err)
        res.append(circle_distance_residuals(obs_cam_wheel_uv, cam_ctr, cam_tan, ez, 1.09, cam_pos, R_wc, f_mm) * 1.6)
        res.append(circle_distance_residuals(obs_sw_s_bot_uv, sw_s_rim_bot, ex, ey, r_sw_rim, cam_pos, R_wc, f_mm) * 1.4)
        res.append(circle_distance_residuals(obs_sw_s_top_uv, sw_s_rim_top, ex, ey, r_sw_tip, cam_pos, R_wc, f_mm) * 1.1)
        res.append(circle_distance_residuals(obs_sw_n_uv, sw_n_rim_top, ex, ey, r_sw_tip, cam_pos, R_wc, f_mm) * 0.9)
        res.append(circle_distance_residuals(obs_lw_rim_uv, np.array([0.0, 0.0, z_lw + 0.14]), ex, ey, 0.634, cam_pos, R_wc, f_mm) * 1.2)
        return np.concatenate(res)

    # Initial guess: WSW side of cam-wheel looking ENE slightly up under stone-wheel-s (Red Room)
    x0 = np.array([-2.50, -2.20, 5.10, 70.0, 5.0, 0.0, 21.5], dtype=np.float64)
    lb = np.array([-4.0, -3.6, 4.10, 10.0, -15.0, -8.0, 13.5])
    ub = np.array([-0.8,  1.5, 5.75, 130.0, 30.0,  8.0, 28.0])

    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=30.0, max_nfev=4000)
    x, y, z, yaw, pitch, roll, f_mm = [float(v) for v in sol.x]
    cam_pos = np.array([x, y, z], dtype=np.float64)
    R_wc = cam_R_from_ypr(yaw, pitch, roll)

    # Unweighted 4K RMS breakdown
    pt_errs = []
    for pt3, uv_obs, _, lbl in obs_pts:
        pr, _ = project_pts(pt3[None, :], cam_pos, R_wc, f_mm)
        pt_errs.append(float(np.linalg.norm(pr[0] - uv_obs)))
    cw_e = circle_distance_residuals(obs_cam_wheel_uv, cam_ctr, cam_tan, ez, 1.09, cam_pos, R_wc, f_mm)
    sws_e = circle_distance_residuals(obs_sw_s_bot_uv, sw_s_rim_bot, ex, ey, r_sw_rim, cam_pos, R_wc, f_mm)
    sws_t = circle_distance_residuals(obs_sw_s_top_uv, sw_s_rim_top, ex, ey, r_sw_tip, cam_pos, R_wc, f_mm)
    swn_e = circle_distance_residuals(obs_sw_n_uv, sw_n_rim_top, ex, ey, r_sw_tip, cam_pos, R_wc, f_mm)
    lw_e = circle_distance_residuals(obs_lw_rim_uv, np.array([0.0, 0.0, z_lw + 0.14]), ex, ey, 0.634, cam_pos, R_wc, f_mm)
    all_e = np.concatenate([pt_errs, cw_e, sws_e, sws_t, swn_e, lw_e])
    rms_4k = float(np.sqrt(np.mean(all_e ** 2)))

    fx_4k = f_mm * (W_4K / 36.0)
    R_cv = np.diag([1.0, -1.0, -1.0]) @ R_wc
    t_cv = -R_cv @ cam_pos
    rvec = rot_matrix_to_rodrigues(R_cv)

    doc = {
        "about": "IMG_2037 drive-floor landmark camera solve (WEST camshaft 246.4°, stone-wheel-s UPPER +0.08 m, docs/decisions.md#the-interior-layout).",
        "clip": "IMG_2037.mov",
        "width": W_4K,
        "height": H_4K,
        "sensor_width_mm": 36.0,
        "f_mm": round(f_mm, 4),
        "hfov_deg": round(2.0 * math.degrees(math.atan(18.0 / f_mm)), 2),
        "K": [[fx_4k, 0.0, W_4K * 0.5], [0.0, fx_4k, H_4K * 0.5], [0.0, 0.0, 1.0]],
        "distCoeffs": [0, 0, 0, 0, 0],
        "referenceFrame": 1,
        "frames": [
            {
                "key": "2037",
                "frame": 1,
                "file": "ref_2037_drive.png",
                "file_rel": "local/material-refs/ref_2037_drive.png",
                "status": "director-landmark-solved",
                "pos": [round(x, 5), round(y, 5), round(z, 5)],
                "ypr": [round(yaw % 360.0, 4), round(pitch, 4), round(roll, 4)],
                "f_mm": round(f_mm, 4),
                "rvec": [round(float(v), 6) for v in rvec],
                "tvec": [round(float(v), 6) for v in t_cv],
                "rms_px_4k": round(rms_4k, 2),
                "rms_px_breakdown_4k": {
                    "axes_pts": round(float(np.sqrt(np.mean(np.array(pt_errs) ** 2))), 2),
                    "cam_wheel": round(float(np.sqrt(np.mean(cw_e ** 2))), 2),
                    "stone_wheel_s_bot": round(float(np.sqrt(np.mean(sws_e ** 2))), 2),
                    "stone_wheel_s_top": round(float(np.sqrt(np.mean(sws_t ** 2))), 2),
                    "stone_wheel_n": round(float(np.sqrt(np.mean(swn_e ** 2))), 2),
                    "lower_wallower": round(float(np.sqrt(np.mean(lw_e ** 2))), 2),
                },
            }
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(
        f"[solve 2037] pos={doc['frames'][0]['pos']} ypr={doc['frames'][0]['ypr']} f={f_mm:.2f}mm "
        f"| RMS_4K={rms_4k:.1f}px {doc['frames'][0]['rms_px_breakdown_4k']}"
    )
    return doc


def solve_2053(out_path: Path) -> dict:
    """Solve IMG_2053 kapperij (chopping tub) camera on the proven WEST layout (246.4°,
    next to Zaan west wall o_w=-5.98 m, looking NNW toward tub & open runners, docs/decisions.md#the-interior-layout)."""
    from scipy.optimize import least_squares

    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])

    # Exact WEST (246.4°) kapperij coordinates on Drop 2 (52b57af resized tapered tub: 0.98m top dia -> r=0.49m, z_top=0.90m,
    # 0.22m chisel pitch, 1.52m front guide breast):
    tub_ctr_top = np.array([-3.05, -0.51, 0.90], dtype=np.float64)
    tub_r = 0.49

    obs_tub_rim_uv = np.array([
        [2735, 1695], [2820, 1850], [2980, 2000], [3200, 2120],
        [2830, 1595], [3050, 1565], [3350, 1580], [3650, 1630],
    ], dtype=np.float64)

    # 3 visible vertical chisels (exact Drop-2 mill.glb centers) + west frame post & 1.52m guide breast
    obs_chisel_x = [
        (np.array([-3.33, -0.73, 1.25]), 3010.0, 1.5, "chisel4_x"),
        (np.array([-3.12, -0.65, 1.25]), 3330.0, 1.5, "chisel3_x"),
        (np.array([-2.92, -0.56, 1.25]), 3660.0, 1.5, "chisel2_x"),
        (np.array([-3.831, -0.659, 1.20]), 2540.0, 1.3, "west_post_x"),
    ]
    obs_pts = [
        (np.array([-3.33, -0.73, 1.52]), np.array([3010.0,  900.0]), 1.0, "guide_beam_bot_left"),
        (np.array([-2.92, -0.56, 1.52]), np.array([3660.0,  860.0]), 1.0, "guide_beam_bot_right"),
        (np.array([-3.831, -0.659, 1.83]), np.array([2530.0,  620.0]), 1.0, "west_post_beam_top"),
    ]

    f_lock = 36.0 * 1670.0 / 3840.0  # 15.65625 mm (~15.7 mm, pycolmap SfM locked 0.5x video)

    def residuals(p: np.ndarray) -> np.ndarray:
        x, y, z, yaw, pitch, roll = p
        cam_pos = np.array([x, y, z], dtype=np.float64)
        R_wc = cam_R_from_ypr(yaw, pitch, roll)
        res = [np.array([(z - 1.45) * 30.0])]
        res.append(circle_distance_residuals(obs_tub_rim_uv, tub_ctr_top, ex, ey, tub_r, cam_pos, R_wc, f_lock) * 1.6)
        for pt3, u_obs, w, _ in obs_chisel_x:
            pr, pz = project_pts(pt3[None, :], cam_pos, R_wc, f_lock)
            res.append(np.array([(pr[0, 0] - u_obs) * w if pz[0] > 0.15 else 2000.0]))
        for pt3, uv_obs, w, _ in obs_pts:
            pr, pz = project_pts(pt3[None, :], cam_pos, R_wc, f_lock)
            err = (pr[0] - uv_obs) * w if pz[0] > 0.15 else np.array([2000.0, 2000.0])
            res.append(err)
        return np.concatenate(res)

    # Initial guess: SW walkway (~y=-2.2) looking NNW (yaw ~334 deg) toward tub + west Zaan windows on left
    x0 = np.array([-3.50, -2.20, 1.55, 334.0, -7.0, 0.0], dtype=np.float64)
    lb = np.array([-5.5, -3.8, 1.00, 280.0, -30.0, -8.0])
    ub = np.array([-1.2, -1.0, 2.00, 390.0,  15.0,  8.0])

    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=25.0, max_nfev=4000)
    x, y, z, yaw, pitch, roll = [float(v) for v in sol.x]
    f_mm = float(f_lock)
    cam_pos = np.array([x, y, z], dtype=np.float64)
    R_wc = cam_R_from_ypr(yaw, pitch, roll)

    tub_e = circle_distance_residuals(obs_tub_rim_uv, tub_ctr_top, ex, ey, tub_r, cam_pos, R_wc, f_mm)
    cx_errs = [abs(float(project_pts(pt3[None, :], cam_pos, R_wc, f_mm)[0][0, 0] - u_obs)) for pt3, u_obs, _, _ in obs_chisel_x]
    pt_errs = [float(np.linalg.norm(project_pts(pt3[None, :], cam_pos, R_wc, f_mm)[0][0] - uv_obs)) for pt3, uv_obs, _, _ in obs_pts]
    all_e = np.concatenate([tub_e, cx_errs, pt_errs])
    rms_4k = float(np.sqrt(np.mean(all_e ** 2)))

    fx_4k = f_mm * (W_4K / 36.0)
    R_cv = np.diag([1.0, -1.0, -1.0]) @ R_wc
    t_cv = -R_cv @ cam_pos
    rvec = rot_matrix_to_rodrigues(R_cv)

    doc = {
        "about": "IMG_2053 kapperij chopping-tub landmark camera solve (WEST kapperij 246.4°, Zaan wall o_w=-5.98 m, docs/decisions.md#the-interior-layout).",
        "clip": "IMG_2053.mov",
        "width": W_4K,
        "height": H_4K,
        "sensor_width_mm": 36.0,
        "f_mm": round(f_mm, 4),
        "hfov_deg": round(2.0 * math.degrees(math.atan(18.0 / f_mm)), 2),
        "K": [[fx_4k, 0.0, W_4K * 0.5], [0.0, fx_4k, H_4K * 0.5], [0.0, 0.0, 1.0]],
        "distCoeffs": [0, 0, 0, 0, 0],
        "referenceFrame": 1,
        "frames": [
            {
                "key": "2053",
                "frame": 1,
                "file": "ref_2053_kapperij.png",
                "file_rel": "local/material-refs/ref_2053_kapperij.png",
                "status": "director-landmark-solved",
                "pos": [round(x, 5), round(y, 5), round(z, 5)],
                "ypr": [round(yaw % 360.0, 4), round(pitch, 4), round(roll, 4)],
                "f_mm": round(f_mm, 4),
                "rvec": [round(float(v), 6) for v in rvec],
                "tvec": [round(float(v), 6) for v in t_cv],
                "rms_px_4k": round(rms_4k, 2),
                "rms_px_breakdown_4k": {
                    "tub_rim": round(float(np.sqrt(np.mean(tub_e ** 2))), 2),
                    "chisels_and_frame": round(float(np.sqrt(np.mean(np.array(pt_errs) ** 2))), 2),
                },
            }
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(
        f"[solve 2053] pos={doc['frames'][0]['pos']} ypr={doc['frames'][0]['ypr']} f={f_mm:.2f}mm "
        f"| RMS_4K={rms_4k:.1f}px {doc['frames'][0]['rms_px_breakdown_4k']}"
    )
    return doc


def solve_2037_rfree(out_path: Path) -> dict:
    """Solve IMG_2037 with stone-wheel outer radius R_tip completely free (WEST camshaft 246.4°, stone-wheel-s UPPER)."""
    from scipy.optimize import least_squares

    V = load_dims()
    wheels = json.loads((REPO_ROOT / "spec/drive.json").read_text())["wheels"]
    p_st = V["gears.pitch_stone"]
    Rl = wheels["lantern"]["teeth"] * p_st / (2.0 * math.pi)
    Rs = wheels["stone-wheel-n"]["teeth"] * p_st / (2.0 * math.pi)
    D_sp = Rl + Rs
    Sn = bvec(V["spindles.bearing_deg"]["n"]) * D_sp
    Ss = bvec(V["spindles.bearing_deg"]["s"]) * D_sp
    z_l = V["lantern.z"]
    z_sw_s = z_l + 0.08
    z_sw_n = z_l - 0.08
    sw_thick = V["stone_wheel.rim"][1]
    z_lw = V["lower_wallower.z"]
    z_cam = V["floors.z"]["floor-1"] + V["camshaft.axis_above_floor"]
    u_cam = bvec(246.4)

    ex, ey, ez = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    cam_tan = np.array([-u_cam[1], u_cam[0], 0.0], dtype=np.float64)
    cam_ctr = np.array([-0.429, -0.187, z_cam], dtype=np.float64)
    sw_s_bot = np.array([Ss[0], Ss[1], z_sw_s - sw_thick / 2.0], dtype=np.float64)
    sw_s_top = np.array([Ss[0], Ss[1], z_sw_s + sw_thick / 2.0], dtype=np.float64)
    sw_n_top = np.array([Sn[0], Sn[1], z_sw_n + sw_thick / 2.0], dtype=np.float64)

    obs_pts = [
        (np.array([0.0, 0.0, z_l + 0.32]),  np.array([1100.0,  540.0]), 1.5),
        (np.array([0.0, 0.0, z_l]),         np.array([1120.0,  710.0]), 1.5),
        (np.array([0.0, 0.0, z_l - 0.32]),  np.array([1145.0,  885.0]), 1.5),
        (np.array([0.0, 0.0, z_lw + 0.14]), np.array([1130.0, 1190.0]), 1.5),
        (np.array([0.0, 0.0, 7.00]),        np.array([1135.0,  220.0]), 1.0),
        (np.array([Ss[0], Ss[1], z_sw_s]),        np.array([2430.0,  650.0]), 1.5),
        (np.array([Ss[0], Ss[1], z_sw_s - 0.88]), np.array([2435.0, 1280.0]), 1.5),
        (np.array([Ss[0], Ss[1], 4.55]),          np.array([2460.0, 1690.0]), 1.3),
    ]
    obs_cw  = np.array([[90, 1550], [420, 1340], [880, 1265], [1320, 1390], [1660, 1680], [1840, 2060]], dtype=np.float64)
    obs_ssb = np.array([[1410, 780], [1700, 910], [2200, 945], [2800, 850], [3400, 650]], dtype=np.float64)
    obs_sst = np.array([[1330, 380], [1600, 220], [2000, 100], [2500, 65]], dtype=np.float64)
    obs_swn = np.array([[100, 580], [450, 680], [800, 760]], dtype=np.float64)
    obs_lw  = np.array([[740, 1185], [1135, 1150], [1505, 1195]], dtype=np.float64)

    def residuals(p: np.ndarray) -> np.ndarray:
        x, y, z, yaw, pitch, roll, f_mm, r_sw = p
        cp = np.array([x, y, z], dtype=np.float64)
        R = cam_R_from_ypr(yaw, pitch, roll)
        res = [np.array([(f_mm - 21.5) * 2.0])]
        for pt3, uv, w in obs_pts:
            pr, pz = project_pts(pt3[None, :], cp, R, f_mm)
            res.append((pr[0] - uv) * w if pz[0] > 0.15 else np.array([2000.0, 2000.0]))
        res.append(circle_distance_residuals(obs_cw, cam_ctr, cam_tan, ez, 1.09, cp, R, f_mm) * 1.6)
        res.append(circle_distance_residuals(obs_ssb, sw_s_bot, ex, ey, r_sw - 0.07, cp, R, f_mm) * 1.4)
        res.append(circle_distance_residuals(obs_sst, sw_s_top, ex, ey, r_sw, cp, R, f_mm) * 1.1)
        res.append(circle_distance_residuals(obs_swn, sw_n_top, ex, ey, r_sw, cp, R, f_mm) * 0.9)
        res.append(circle_distance_residuals(obs_lw, np.array([0.0, 0.0, z_lw + 0.14]), ex, ey, 0.634, cp, R, f_mm) * 1.2)
        return np.concatenate(res)

    x0 = np.array([-2.4, -2.2, 5.15, 68.0, 4.0, 0.0, 21.0, 1.56], dtype=np.float64)
    lb = np.array([-4.0, -3.6, 4.10, 10.0, -15.0, -8.0, 13.5, 1.0])
    ub = np.array([-0.8,  1.5, 5.75, 130.0, 30.0,  8.0, 28.0, 2.5])
    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=30.0, max_nfev=5000)
    x, y, z, yaw, pitch, roll, f_mm, r_sw = [float(v) for v in sol.x]
    cp = np.array([x, y, z], dtype=np.float64)
    R = cam_R_from_ypr(yaw, pitch, roll)
    pt_errs = [float(np.linalg.norm(project_pts(pt3[None, :], cp, R, f_mm)[0][0] - uv)) for pt3, uv, _ in obs_pts]
    cw_e = circle_distance_residuals(obs_cw, cam_ctr, cam_tan, ez, 1.09, cp, R, f_mm)
    ssb_e = circle_distance_residuals(obs_ssb, sw_s_bot, ex, ey, r_sw - 0.07, cp, R, f_mm)
    sst_e = circle_distance_residuals(obs_sst, sw_s_top, ex, ey, r_sw, cp, R, f_mm)
    swn_e = circle_distance_residuals(obs_swn, sw_n_top, ex, ey, r_sw, cp, R, f_mm)
    lw_e = circle_distance_residuals(obs_lw, np.array([0.0, 0.0, z_lw + 0.14]), ex, ey, 0.634, cp, R, f_mm)
    rms_4k = float(np.sqrt(np.mean(np.concatenate([pt_errs, cw_e, ssb_e, sst_e, swn_e, lw_e]) ** 2)))
    fx_4k = f_mm * (W_4K / 36.0)
    R_cv = np.diag([1.0, -1.0, -1.0]) @ R
    t_cv = -R_cv @ cp
    rvec = rot_matrix_to_rodrigues(R_cv)
    doc = {
        "about": f"IMG_2037 R_out-free candidate solve (WEST camshaft 246.4°, fitted R_tip={r_sw:.3f}m vs model R_tip={Rs+0.036:.3f}m).",
        "clip": "IMG_2037.mov",
        "width": W_4K,
        "height": H_4K,
        "sensor_width_mm": 36.0,
        "f_mm": round(f_mm, 4),
        "r_tip_free_m": round(r_sw, 4),
        "K": [[fx_4k, 0.0, W_4K * 0.5], [0.0, fx_4k, H_4K * 0.5], [0.0, 0.0, 1.0]],
        "distCoeffs": [0, 0, 0, 0, 0],
        "referenceFrame": 1,
        "frames": [{
            "key": "2037-rfree",
            "frame": 1,
            "file": "ref_2037_drive.png",
            "file_rel": "local/material-refs/ref_2037_drive.png",
            "status": "candidate-rfree",
            "pos": [round(x, 5), round(y, 5), round(z, 5)],
            "ypr": [round(yaw % 360.0, 4), round(pitch, 4), round(roll, 4)],
            "f_mm": round(f_mm, 4),
            "r_tip_free_m": round(r_sw, 4),
            "rvec": [round(float(v), 6) for v in rvec],
            "tvec": [round(float(v), 6) for v in t_cv],
            "rms_px_4k": round(rms_4k, 2),
        }],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[solve 2037-rfree] pos={doc['frames'][0]['pos']} ypr={doc['frames'][0]['ypr']} f={f_mm:.2f}mm R_tip={r_sw:.3f}m | RMS_4K={rms_4k:.1f}px")
    return doc


def solve_2053_south(out_path: Path) -> dict:
    """Solve mirrored south-side IMG_2053 candidate on cd52900 for visual evidence comparison against north walkway."""
    from scipy.optimize import least_squares

    ex, ey = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    tub_ctr_top = np.array([3.049, 0.514, 0.85], dtype=np.float64)
    tub_r = 0.575
    obs_tub_rim_uv = np.array([
        [2735, 1695], [2820, 1850], [2980, 2000], [3200, 2120],
        [2830, 1595], [3050, 1565], [3350, 1580], [3650, 1630],
    ], dtype=np.float64)
    # Viewed from south looking NNW: west post (r_lo=2.25) is on left, chisels 1..3 left-to-right
    obs_chisel_x = [
        (np.array([2.637, 0.334, 1.25]), 3010.0, 1.5),
        (np.array([2.912, 0.454, 1.25]), 3330.0, 1.5),
        (np.array([3.187, 0.574, 1.25]), 3660.0, 1.5),
        (np.array([2.434, 0.049, 1.20]), 2540.0, 1.3),
    ]
    obs_pts = [
        (np.array([2.637, 0.334, 1.47]), np.array([3010.0, 900.0]), 1.0),
        (np.array([3.187, 0.574, 1.47]), np.array([3660.0, 860.0]), 1.0),
        (np.array([2.434, 0.049, 1.83]), np.array([2530.0, 620.0]), 1.0),
    ]

    def residuals(p: np.ndarray) -> np.ndarray:
        x, y, z, yaw, pitch, roll, f_mm = p
        cp = np.array([x, y, z], dtype=np.float64)
        R = cam_R_from_ypr(yaw, pitch, roll)
        res = [np.array([(f_mm - 15.8) * 20.0]), np.array([(z - 1.45) * 30.0])]
        res.append(circle_distance_residuals(obs_tub_rim_uv, tub_ctr_top, ex, ey, tub_r, cp, R, f_mm) * 1.6)
        for pt3, u_obs, w in obs_chisel_x:
            pr, pz = project_pts(pt3[None, :], cp, R, f_mm)
            res.append(np.array([(pr[0, 0] - u_obs) * w if pz[0] > 0.15 else 2000.0]))
        for pt3, uv_obs, w in obs_pts:
            pr, pz = project_pts(pt3[None, :], cp, R, f_mm)
            res.append((pr[0] - uv_obs) * w if pz[0] > 0.15 else np.array([2000.0, 2000.0]))
        return np.concatenate(res)

    x0 = np.array([2.75, -1.25, 1.40, 327.0, 2.0, -2.0, 16.5], dtype=np.float64)
    lb = np.array([1.5, -3.0, 0.95, 250.0, -30.0, -8.0, 13.5])
    ub = np.array([5.5,  0.2, 2.00, 360.0,  15.0,  8.0, 20.0])
    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=25.0, max_nfev=4000)
    x, y, z, yaw, pitch, roll, f_mm = [float(v) for v in sol.x]
    cp = np.array([x, y, z], dtype=np.float64)
    R = cam_R_from_ypr(yaw, pitch, roll)
    tub_e = circle_distance_residuals(obs_tub_rim_uv, tub_ctr_top, ex, ey, tub_r, cp, R, f_mm)
    cx_errs = [abs(float(project_pts(pt3[None, :], cp, R, f_mm)[0][0, 0] - u_obs)) for pt3, u_obs, _ in obs_chisel_x]
    pt_errs = [float(np.linalg.norm(project_pts(pt3[None, :], cp, R, f_mm)[0][0] - uv_obs)) for pt3, uv_obs, _ in obs_pts]
    rms_4k = float(np.sqrt(np.mean(np.concatenate([tub_e, cx_errs, pt_errs]) ** 2)))
    fx_4k = f_mm * (W_4K / 36.0)
    R_cv = np.diag([1.0, -1.0, -1.0]) @ R
    t_cv = -R_cv @ cp
    rvec = rot_matrix_to_rodrigues(R_cv)
    doc = {
        "about": "IMG_2053 south-side mirrored candidate solve (rejected: puts red-room/stamperpotten in place of exterior shed windows).",
        "clip": "IMG_2053.mov",
        "width": W_4K,
        "height": H_4K,
        "sensor_width_mm": 36.0,
        "f_mm": round(f_mm, 4),
        "K": [[fx_4k, 0.0, W_4K * 0.5], [0.0, fx_4k, H_4K * 0.5], [0.0, 0.0, 1.0]],
        "distCoeffs": [0, 0, 0, 0, 0],
        "referenceFrame": 1,
        "frames": [{
            "key": "2053-south",
            "frame": 1,
            "file": "ref_2053_kapperij.png",
            "file_rel": "local/material-refs/ref_2053_kapperij.png",
            "status": "candidate-south-mirrored",
            "pos": [round(x, 5), round(y, 5), round(z, 5)],
            "ypr": [round(yaw, 4), round(pitch, 4), round(roll, 4)],
            "f_mm": round(f_mm, 4),
            "rvec": [round(float(v), 6) for v in rvec],
            "tvec": [round(float(v), 6) for v in t_cv],
            "rms_px_4k": round(rms_4k, 2),
            "rms_px_breakdown_4k": {
                "tub_rim": round(float(np.sqrt(np.mean(tub_e ** 2))), 2),
                "chisels_and_frame": round(float(np.sqrt(np.mean(np.array(pt_errs) ** 2))), 2),
            },
        }],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"[solve 2053-south] pos={doc['frames'][0]['pos']} ypr={doc['frames'][0]['ypr']} f={f_mm:.2f}mm | RMS_4K={rms_4k:.1f}px {doc['frames'][0]['rms_px_breakdown_4k']}")
    return doc


def render_overlays_blender(only: set[str], glb_path: Path, out_dir: Path) -> None:
    import bpy
    from mathutils import Matrix

    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    sc.display.shading.light = "FLAT"
    sc.display.shading.color_type = "MATERIAL"
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 100

    m_hero = bpy.data.materials.new("wire_hero"); m_hero.diffuse_color = (0.95, 0.78, 0.0, 1.0)
    m_sec  = bpy.data.materials.new("wire_sec");  m_sec.diffuse_color  = (0.0, 0.75, 0.95, 1.0)
    m_env  = bpy.data.materials.new("wire_env");  m_env.diffuse_color  = (0.85, 0.35, 0.65, 1.0)

    cam_data = bpy.data.cameras.new("match_int_cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("match_int_cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    configs = {
        "2037": (
            REPO_ROOT / "local/bake/cameras_2037_director.json",
            {"part:cam-wheel", "part:camshaft", "part:lantern", "part:lower-wallower", "part:upright-shaft"},
            {"part:stone-wheel-n", "part:stone-wheel-s", "part:spindle-n", "part:spindle-s"},
            {"part:floor-1", "part:floor-2", "part:stair-1-2"},
        ),
        "2037-rfree": (
            REPO_ROOT / "local/bake/cameras_2037_rfree.json",
            {"part:cam-wheel", "part:camshaft", "part:lantern", "part:lower-wallower", "part:upright-shaft"},
            {"part:stone-wheel-n", "part:stone-wheel-s", "part:spindle-n", "part:spindle-s"},
            {"part:floor-1", "part:floor-2", "part:stair-1-2"},
        ),
        "2053": (
            REPO_ROOT / "local/bake/cameras_2053_director.json",
            {"part:tub", "part:tub-ratchet", "part:chisel-1", "part:chisel-2", "part:chisel-3", "part:chisel-4"},
            {"part:kapperij-frame", "part:stamperpotten", "part:pestle-1", "part:pestle-2"},
            {"part:floor-0", "part:red-room", "part:shed"},
        ),
        "2053-south": (
            REPO_ROOT / "local/bake/cameras_2053_south.json",
            {"part:tub", "part:tub-ratchet", "part:chisel-1", "part:chisel-2", "part:chisel-3", "part:chisel-4"},
            {"part:kapperij-frame", "part:stamperpotten", "part:pestle-1", "part:pestle-2"},
            {"part:floor-0", "part:red-room", "part:shed"},
        ),
    }

    for key in ("2037", "2037-rfree", "2053", "2053-south"):
        if key not in only:
            continue
        cam_file, hero_set, sec_set, env_set = configs[key]
        doc = json.loads(cam_file.read_text())
        entry = doc["frames"][0]
        keep = hero_set | sec_set | env_set

        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            if obj.name not in keep:
                obj.hide_render = True
                continue
            obj.hide_render = False
            obj.data.materials.clear()
            if obj.name in hero_set:
                obj.data.materials.append(m_hero)
            elif obj.name in sec_set:
                obj.data.materials.append(m_sec)
            else:
                obj.data.materials.append(m_env)
            if "Wire" not in obj.modifiers:
                mod = obj.modifiers.new("Wire", "WIREFRAME")
                mod.thickness = 0.010
                mod.use_replace = True
                mod.use_even_offset = False
                mod.use_relative_offset = False

        R_wc = cam_R_from_ypr(*entry["ypr"])
        R_cw = R_wc.T
        pos = entry["pos"]
        cam.matrix_world = Matrix(
            (
                (R_cw[0, 0], R_cw[0, 1], R_cw[0, 2], pos[0]),
                (R_cw[1, 0], R_cw[1, 1], R_cw[1, 2], pos[1]),
                (R_cw[2, 0], R_cw[2, 1], R_cw[2, 2], pos[2]),
                (0.0, 0.0, 0.0, 1.0),
            )
        )
        cam_data.lens = float(entry["f_mm"])
        bpy.context.view_layer.update()

        wire_png = out_dir / f"_wire_{key}.png"
        sc.render.filepath = str(wire_png)
        bpy.ops.render.render(write_still=True)
        print(f"[overlay] Rendered wireframe -> {wire_png}")


def composite_overlays(only: set[str], out_dir: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    RW, RH = 1920, 1080
    font = None
    for p in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(p).exists():
            try:
                font = ImageFont.truetype(p, 22)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    legend = {
        "2037": "yellow=cam-wheel/lantern/wallower, cyan=stone-wheels/spindles",
        "2037-rfree": "R_out FREE candidate; yellow=cam-wheel/lantern, cyan=stone-wheels",
        "2053": "NORTH walkway -> SSE; yellow=tub/chisels, cyan=frame/stamperpotten, pink=shed",
        "2053-south": "SOUTH candidate -> NNW; yellow=tub/chisels, cyan=frame/stamperpotten, pink=red-room",
    }
    cam_files = {
        "2037": REPO_ROOT / "local/bake/cameras_2037_director.json",
        "2037-rfree": REPO_ROOT / "local/bake/cameras_2037_rfree.json",
        "2053": REPO_ROOT / "local/bake/cameras_2053_director.json",
        "2053-south": REPO_ROOT / "local/bake/cameras_2053_south.json",
    }

    for key in ("2037", "2037-rfree", "2053", "2053-south"):
        if key not in only:
            continue
        cam_file = cam_files[key]
        doc = json.loads(cam_file.read_text())
        entry = doc["frames"][0]
        wire_png = out_dir / f"_wire_{key}.png"
        photo = Image.open(REPO_ROOT / entry["file_rel"]).convert("RGBA").resize((RW, RH), Image.Resampling.LANCZOS)
        wire = Image.open(wire_png).convert("RGBA")
        p_arr = np.asarray(photo, dtype=np.float32)
        p_arr[..., :3] *= 0.82
        w_arr = np.asarray(wire, dtype=np.float32)
        alpha = (w_arr[..., 3:4] / 255.0) * 0.90
        comp = p_arr[..., :3] * (1.0 - alpha) + w_arr[..., :3] * alpha
        im_out = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im_out)
        dr.rectangle([(0, 0), (RW, 40)], fill=(18, 18, 22))
        lbl = (
            f"IMG_{key}  pos=({entry['pos'][0]:+.2f},{entry['pos'][1]:+.2f},{entry['pos'][2]:+.2f})m  "
            f"ypr=({entry['ypr'][0]:.1f},{entry['ypr'][1]:.1f},{entry['ypr'][2]:.1f})deg  "
            f"f={entry['f_mm']:.2f}mm  RMS_4K={entry['rms_px_4k']:.1f}px  [{legend[key]}]"
        )
        dr.text((12, 8), lbl, fill=(245, 245, 245), font=font)
        final_png = out_dir / f"match-{key}.png"
        im_out.save(final_png, optimize=True)
        wire_png.unlink(missing_ok=True)
        print(f"[overlay] Saved proof -> {final_png}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--solve", action="store_true")
    p.add_argument("--overlay", action="store_true")
    p.add_argument("--composite", action="store_true")
    p.add_argument("--only", default="2037,2053")
    p.add_argument("--glb", default=str(REPO_ROOT / "blender/out/mill.glb"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "review/bake"))
    args = p.parse_args(argv)
    only = set(args.only.split(","))

    if args.solve:
        if "2037" in only:
            solve_2037(REPO_ROOT / "local/bake/cameras_2037_director.json")
        if "2037-rfree" in only:
            solve_2037_rfree(REPO_ROOT / "local/bake/cameras_2037_rfree.json")
        if "2053" in only:
            solve_2053(REPO_ROOT / "local/bake/cameras_2053_director.json")
        if "2053-south" in only:
            solve_2053_south(REPO_ROOT / "local/bake/cameras_2053_south.json")
    if args.overlay:
        render_overlays_blender(only, Path(args.glb), Path(args.out_dir))
    if args.composite:
        composite_overlays(only, Path(args.out_dir))


if __name__ == "__main__":
    main()
