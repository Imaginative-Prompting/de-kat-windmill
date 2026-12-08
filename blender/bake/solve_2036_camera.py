"""Landmark-based camera solver and wireframe-overlay prover for IMG_2036 (frames 57 and 3).

Modeled directly on blender/camera_match.py (RMS ~24-32 px bar), using real 3D model landmarks from
blender/dimensions.json (bed-n curb outer rim ellipse, pedestal floor ellipse, runner-n-2 wheel rim &
axle hub parameterized by spindle_deg, stair-0-1 centerline, and base corner-1 foreground post).

Usage:
  1. Pure Python solve (no Blender / no GPU needed):
       python3 blender/bake/solve_2036_camera.py --solve --out local/bake/cameras_2036_director.json
  2. Wireframe alignment proof in Blender:
       blender -b --factory-startup -P blender/bake/solve_2036_camera.py -- \
           --overlay --cameras local/bake/cameras_2036_director.json \
           --glb blender/out/mill.glb --out-dir review/bake
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
BLENDER_DIR = REPO_ROOT / "blender"
if str(BLENDER_DIR) not in sys.path:
    sys.path.insert(0, str(BLENDER_DIR))

W_4K, H_4K = 3840, 2160


def load_dims() -> dict:
    d = json.loads((BLENDER_DIR / "dimensions.json").read_text())["dims"]
    return {k: v["value"] for k, v in d.items()}


def bvec(deg: float) -> np.ndarray:
    r = math.radians(deg)
    return np.array([math.sin(r), math.cos(r)], dtype=np.float64)


def cam_R_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """World-to-camera rotation matching blender/camera_match.py (-Z forward, +Y up, +X right)."""
    yb = math.radians(yaw_deg)
    pt = math.radians(pitch_deg)
    rl = math.radians(roll_deg)
    fwd = np.array([math.sin(yb) * math.cos(pt), math.cos(yb) * math.cos(pt), math.sin(pt)], dtype=np.float64)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right0 = np.cross(fwd, world_up)
    right0 /= np.linalg.norm(right0)
    up0 = np.cross(right0, fwd)
    c, s = math.cos(rl), math.sin(rl)
    right = c * right0 + s * up0
    up = -s * right0 + c * up0
    return np.vstack([right, up, -fwd])


def project_pts(pts_w: np.ndarray, cam_pos: np.ndarray, R_wc: np.ndarray, f_mm: float) -> tuple[np.ndarray, np.ndarray]:
    fx = f_mm * (W_4K / 36.0)
    rel = pts_w - cam_pos[None, :]
    pc = rel @ R_wc.T
    z = -pc[:, 2]
    u = W_4K * 0.5 + fx * (pc[:, 0] / np.maximum(z, 1e-4))
    v = H_4K * 0.5 - fx * (pc[:, 1] / np.maximum(z, 1e-4))
    return np.stack([u, v], axis=-1), z


def circle_distance_residuals(
    obs_uv: np.ndarray,
    center_w: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    radius: float,
    cam_pos: np.ndarray,
    R_wc: np.ndarray,
    f_mm: float,
    n_samples: int = 180,
) -> np.ndarray:
    """For each observed 2D pixel on a 3D circle, compute signed/Euclidean distance (px) to the projected ellipse."""
    angs = np.linspace(0.0, 2.0 * math.pi, n_samples, endpoint=False)
    pts3d = (
        center_w[None, :]
        + radius * (np.cos(angs)[:, None] * u_axis[None, :] + np.sin(angs)[:, None] * v_axis[None, :])
    )
    proj, z = project_pts(pts3d, cam_pos, R_wc, f_mm)
    valid = z > 0.1
    proj = proj[valid]
    if len(proj) == 0:
        return np.full(len(obs_uv), 2000.0)
    # Nearest projected point on dense polyline (vectorized)
    diff = obs_uv[:, None, :] - proj[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return np.sqrt(np.min(d2, axis=1))


def rot_matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to OpenCV Rodrigues rotation vector without cv2."""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-8:
        return np.zeros(3, dtype=np.float64)
    rx = (R[2, 1] - R[1, 2]) / (2.0 * math.sin(theta))
    ry = (R[0, 2] - R[2, 0]) / (2.0 * math.sin(theta))
    rz = (R[1, 0] - R[0, 1]) / (2.0 * math.sin(theta))
    return np.array([rx, ry, rz], dtype=np.float64) * theta


# 4K (3840x2160) landmark observations read directly from _grid_f57.png and _grid_f03.png
OBSERVATIONS = {
    "57": {
        "frame": 57,
        "seconds": 1.9,
        "file": "local/projection/2036/frame-00057.png",
        # Bed curb outer top rim (z = 0.96 m, R = 1.37 m)
        "curb_rim_uv": [
            [875, 1235], [950, 1295], [1100, 1340], [1300, 1370], [1500, 1383],
            [1700, 1385], [1900, 1375], [2100, 1355], [2300, 1320], [2460, 1275], [2540, 1225],
        ],
        # Masonry pedestal meeting floorboards (z = 0.00 m, R = 1.11 m in build_mill.py)
        "pedestal_floor_uv": [
            [1210, 1805], [1380, 1885], [1580, 1925], [1780, 1935],
            [1980, 1915], [2180, 1865], [2340, 1795],
        ],
        # Outer front runner (part:runner-n-2, track_r=0.78m, width=0.45m, R=0.90m, axle_z=1.70m):
        # Iron axle pin on outer face (r = 0.78 + 0.225 = 1.005 m, z = 1.70 m)
        "runner_hub_uv": [885, 655],
        # Observed points on runner outer flat circular face (r = 1.005 m, where flat red-X face meets cylindrical tread)
        "runner_rim_uv": [
            [1150, 1265],  # bottom of outer face
            [1240, 260],   # top of outer face
            [1490, 690],   # rightmost edge of outer flat face
            [1400, 1070],  # lower-right edge of outer flat face
            [1410, 390],   # upper-right edge of outer flat face
        ],
        # Observed points on runner INNER circular face edge (r = 0.78 - 0.225 = 0.555 m, visible across the 0.45 m tread!)
        "runner_inner_rim_uv": [
            [1810, 680],   # rightmost silhouette of cylindrical tread
            [1700, 1070],  # lower-right inner edge
            [1680, 370],   # upper-right inner edge
        ],
        # Staircase stair-0-1 visible centerline x (at mid height z=1.85m)
        "stair_mid_x": 2630.0,
        # Right foreground octagon corner post (part:base corner 1) centerline x
        "post_c1_x": 3240.0,
        # Info plaque 4 corners (for record/reference; plaque mesh not yet in pre-hero GLB)
        "plaque_corners_uv": [[3035, 1005], [3680, 1045], [3565, 1825], [3005, 1555]],
    },
    "3": {
        "frame": 3,
        "seconds": 0.1,
        "file": "local/projection/2036/frame-00003.png",
        "curb_rim_uv": [
            [975, 1215], [1040, 1275], [1200, 1320], [1400, 1348], [1600, 1360],
            [1800, 1360], [2000, 1348], [2200, 1320], [2400, 1280], [2540, 1235], [2620, 1190],
        ],
        "pedestal_floor_uv": [
            [1320, 1790], [1500, 1865], [1700, 1900], [1900, 1898],
            [2100, 1865], [2280, 1805], [2420, 1735],
        ],
        "runner_hub_uv": [1430, 595],
        "runner_rim_uv": [
            [1560, 1290],  # bottom contact
            [1000, 650],   # left rim
            [1160, 1080],  # lower-left rim
            [2060, 1080],  # lower-right rim
            [2280, 620],   # right rim
        ],
        "stair_mid_x": 2690.0,
        "post_c1_x": 3320.0,
        "plaque_corners_uv": [[3120, 990], [3740, 1030], [3650, 1810], [3090, 1540]],
    },
}


def build_model_geometry(V: dict) -> dict:
    """Extract exact 3D model geometry for Layout B (OPEN chalk pair SOUTH at Ss, Red Room NORTH at Sn)."""
    wheels = json.loads((REPO_ROOT / "spec/drive.json").read_text())["wheels"]
    teeth = wheels["lantern"]["teeth"] + wheels["stone-wheel-s"]["teeth"]
    dist_sp = teeth * V["gears.pitch_stone"] / (2.0 * math.pi)
    sp_brg = V["spindles.bearing_deg"]["s"]  # 156.4 deg SOUTH (open chalk pair in Layout B!)
    S_xy = bvec(sp_brg) * dist_sp

    bed_r = V["beds.diameter"] / 2.0
    bed_top = V["beds.top_z"]
    curb_w, curb_h = V["beds.curb"]
    curb_r = bed_r + curb_w
    curb_top_z = bed_top + curb_h
    ped_r = bed_r - 0.12

    # Open chalk pair uses the 1.8 m runners (stored under runners.n pre-swap and runners.s post-swap)
    rn, rs = V["runners.n"], V["runners.s"]
    rv = rn if rn["diameter"] >= rs["diameter"] else rs
    R_run = rv["diameter"] / 2.0
    w_run = rv["width"]
    track_outer = rv["track_radii"][1]  # outer runner = 0.78 m
    axle_z = bed_top + R_run

    # Settled NORTH DOWN stair (part:stair-0-1 bbox center from mill.glb: (+0.09, +3.51, 2.03))
    stair_mid = np.array([0.09, 3.51, 2.03], dtype=np.float64)

    # Octagon corner posts (c6 = (+3.12, -2.90) is the SE foreground plaque post in Layout B!)
    rot = math.radians(V["octagon.rotation_deg"])
    bcr = V["octagon.base_flat_r"] / math.cos(math.pi / 8.0)
    corners = [
        np.array([bcr * math.cos(rot + (i + 0.5) * math.pi / 4.0), bcr * math.sin(rot + (i + 0.5) * math.pi / 4.0), 1.4])
        for i in range(8)
    ]

    return {
        "S_xy": S_xy,
        "curb_center": np.array([S_xy[0], S_xy[1], curb_top_z]),
        "curb_r": curb_r,
        "ped_center": np.array([S_xy[0], S_xy[1], 0.0]),
        "ped_r": ped_r,
        "R_run": R_run,
        "w_run": w_run,
        "track_outer": track_outer,
        "axle_z": axle_z,
        "stair_mid": stair_mid,
        "post_c6": corners[6],
        "post_c1": corners[6],  # alias for downstream compatibility
        "corners": corners,
    }


def solve_cameras(out_path: Path) -> dict:
    from scipy.optimize import least_squares

    V = load_dims()
    G = build_model_geometry(V)
    S_xy = G["S_xy"]

    # Jointly solve: shared f_mm + per-frame (distance, eye_z, az_deg, pan_deg, pitch_deg, roll_deg, phi_run_deg)
    # for frames ["57", "3"]
    frame_keys = ["57", "3"]
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.array([0.0, 0.0, 1.0])

    def unpack_frame(p_f: np.ndarray):
        dist, eye_z, az_deg, pan_deg, pitch_deg, roll_deg, phi_run_deg = p_f
        cam_pos = np.array([*(S_xy + dist * bvec(az_deg)), eye_z], dtype=np.float64)
        yaw_deg = (az_deg + 180.0 + pan_deg) % 360.0
        R_wc = cam_R_from_ypr(yaw_deg, pitch_deg, roll_deg)
        return cam_pos, R_wc, yaw_deg, pitch_deg, roll_deg, phi_run_deg

    def residuals(params: np.ndarray) -> np.ndarray:
        f_mm = params[0]
        res_all = []
        # Wide-bound FREE focal length [10, 25] mm (zero focal prior, docs/decisions.md#measuring-rules)
        c6_obs_x = {"57": 3480.0, "3": 3560.0}
        for fi, key in enumerate(frame_keys):
            obs = OBSERVATIONS[key]
            p_f = params[1 + fi * 7 : 1 + (fi + 1) * 7]
            cam_pos, R_wc, _, _, _, phi_run_deg = unpack_frame(p_f)

            # 1. Curb outer top rim ellipse (weight 1.5x — sharpest static reference)
            curb_res = circle_distance_residuals(
                np.array(obs["curb_rim_uv"], dtype=np.float64),
                G["curb_center"], ex, ey, G["curb_r"], cam_pos, R_wc, f_mm
            )
            res_all.append(curb_res * 1.5)

            # 2. Pedestal floor contact ellipse (weight 1.0x)
            ped_res = circle_distance_residuals(
                np.array(obs["pedestal_floor_uv"], dtype=np.float64),
                G["ped_center"], ex, ey, G["ped_r"], cam_pos, R_wc, f_mm
            )
            res_all.append(ped_res * 1.0)

            # 3. Open chalk outer runner (part:runner-s-2 in Layout B) outer face rim + iron axle pin
            pr = math.radians(phi_run_deg)
            er = np.array([math.sin(pr), math.cos(pr), 0.0], dtype=np.float64)
            tan_r = np.array([-er[1], er[0], 0.0], dtype=np.float64)
            r_outer = G["track_outer"] + G["w_run"] * 0.5
            r_hub_pin = r_outer + 0.14
            face_ctr_w = np.array([S_xy[0], S_xy[1], G["axle_z"]]) + er * r_outer
            hub_pin_w = np.array([S_xy[0], S_xy[1], G["axle_z"]]) + er * r_hub_pin
            hub_proj, hub_z = project_pts(hub_pin_w[None, :], cam_pos, R_wc, f_mm)
            hub_err = (hub_proj[0] - np.array(obs["runner_hub_uv"], dtype=np.float64)) * 1.2
            if hub_z[0] <= 0.1:
                hub_err = np.array([2000.0, 2000.0])
            res_all.append(hub_err)

            rim_res = circle_distance_residuals(
                np.array(obs["runner_rim_uv"], dtype=np.float64),
                face_ctr_w, tan_r, ez, G["R_run"], cam_pos, R_wc, f_mm
            )
            res_all.append(rim_res * 1.2)

            if "runner_inner_rim_uv" in obs:
                r_inner = G["track_outer"] - G["w_run"] * 0.5
                hub_in = np.array([S_xy[0], S_xy[1], G["axle_z"]]) + er * r_inner
                in_res = circle_distance_residuals(
                    np.array(obs["runner_inner_rim_uv"], dtype=np.float64),
                    hub_in, tan_r, ez, G["R_run"], cam_pos, R_wc, f_mm
                )
                res_all.append(in_res * 1.2)

            # 4. Settled NORTH DOWN stair (x=2630/2690) & SE foreground plaque post c6 (+3.12,-2.90, x=3480/3560)
            st_proj, st_z = project_pts(G["stair_mid"][None, :], cam_pos, R_wc, f_mm)
            res_all.append(np.array([(st_proj[0, 0] - obs["stair_mid_x"]) * 0.8 if st_z[0] > 0.2 else 1500.0]))
            p6_proj, p6_z = project_pts(G["post_c6"][None, :], cam_pos, R_wc, f_mm)
            res_all.append(np.array([(p6_proj[0, 0] - c6_obs_x[key]) * 0.6 if p6_z[0] > 0.2 else 1500.0]))

        # Mild handheld coupling between f57 and f03 (1.8s apart)
        p57 = params[1:8]
        p03 = params[8:15]
        res_all.append((p57[:3] - p03[:3]) * np.array([40.0, 40.0, 4.0]))
        return np.concatenate(res_all)

    # Initial guess: Layout B SE visitor floor (az ~128 deg from Ss=(+0.73,-1.66) -> pos ~(+3.1,-3.6,1.76)), looking NW
    x0 = np.array([
        15.8,
        2.9, 1.70, 128.0, 5.0, -16.0, -1.0, 185.0,  # f57
        2.9, 1.70, 128.0, 5.0, -16.0, -1.0, 150.0,  # f03
    ], dtype=np.float64)
    lb = np.array([
        10.0,
        2.0, 1.20,  90.0, -25.0, -30.0, -8.0, -360.0,
        2.0, 1.20,  90.0, -25.0, -30.0, -8.0, -360.0,
    ])
    ub = np.array([
        25.0,
        4.8, 1.95, 180.0,  25.0,  10.0,  8.0,  360.0,
        4.8, 1.95, 180.0,  25.0,  10.0,  8.0,  360.0,
    ])

    sol = least_squares(residuals, x0, bounds=(lb, ub), loss="soft_l1", f_scale=25.0, max_nfev=4000)
    f_mm = float(sol.x[0])
    fx_4k = f_mm * (W_4K / 36.0)
    K_4k = [[fx_4k, 0.0, W_4K * 0.5], [0.0, fx_4k, H_4K * 0.5], [0.0, 0.0, 1.0]]

    out_doc = {
        "about": "IMG_2036 director-verified landmark camera solve (frames 57 and 3), matching blender/camera_match.py & OpenCV conventions.",
        "clip": "IMG_2036.mov",
        "width": W_4K,
        "height": H_4K,
        "sensor_width_mm": 36.0,
        "f_mm": round(f_mm, 4),
        "hfov_deg": round(2.0 * math.degrees(math.atan(18.0 / f_mm)), 2),
        "K": K_4k,
        "distCoeffs": [0, 0, 0, 0, 0],
        "referenceFrame": 57,
        "frames": [],
        "by_key": {},
    }

    # Rest-pose runner-n-2 radial direction in mill.glb (let's record phi_run_deg AND compute exact spindle_z_deg in Blender!)
    for fi, key in enumerate(frame_keys):
        obs = OBSERVATIONS[key]
        p_f = sol.x[1 + fi * 7 : 1 + (fi + 1) * 7]
        cam_pos, R_wc, yaw_deg, pitch_deg, roll_deg, phi_run_deg = unpack_frame(p_f)

        # Compute raw unweighted pixel RMS across all geometric landmarks
        curb_e = circle_distance_residuals(np.array(obs["curb_rim_uv"], float), G["curb_center"], ex, ey, G["curb_r"], cam_pos, R_wc, f_mm)
        ped_e = circle_distance_residuals(np.array(obs["pedestal_floor_uv"], float), G["ped_center"], ex, ey, G["ped_r"], cam_pos, R_wc, f_mm)
        pr = math.radians(phi_run_deg)
        er = np.array([math.sin(pr), math.cos(pr), 0.0])
        tan_r = np.array([-er[1], er[0], 0.0])
        r_outer = G["track_outer"] + G["w_run"] * 0.5
        face_ctr_w = np.array([S_xy[0], S_xy[1], G["axle_z"]]) + er * r_outer
        hub_pin_w = np.array([S_xy[0], S_xy[1], G["axle_z"]]) + er * (r_outer + 0.14)
        hub_proj, _ = project_pts(hub_pin_w[None, :], cam_pos, R_wc, f_mm)
        hub_dist = float(np.linalg.norm(hub_proj[0] - np.array(obs["runner_hub_uv"], float)))
        rim_e = circle_distance_residuals(np.array(obs["runner_rim_uv"], float), face_ctr_w, tan_r, ez, G["R_run"], cam_pos, R_wc, f_mm)
        in_e = (
            circle_distance_residuals(
                np.array(obs["runner_inner_rim_uv"], float),
                np.array([S_xy[0], S_xy[1], G["axle_z"]]) + er * (G["track_outer"] - G["w_run"] * 0.5),
                tan_r, ez, G["R_run"], cam_pos, R_wc, f_mm,
            )
            if "runner_inner_rim_uv" in obs
            else np.array([], dtype=np.float64)
        )
        st_proj, _ = project_pts(G["stair_mid"][None, :], cam_pos, R_wc, f_mm)
        st_dx = float(st_proj[0, 0] - obs["stair_mid_x"])
        p1_proj, _ = project_pts(G["post_c1"][None, :], cam_pos, R_wc, f_mm)
        p1_dx = float(p1_proj[0, 0] - obs["post_c1_x"])

        all_geom = np.concatenate([curb_e, ped_e, [hub_dist], rim_e, in_e])
        rms_4k = float(np.sqrt(np.mean(all_geom ** 2)))
        curb_rms = float(np.sqrt(np.mean(curb_e ** 2)))
        ped_rms = float(np.sqrt(np.mean(ped_e ** 2)))
        rim_rms = float(np.sqrt(np.mean(rim_e ** 2)))

        # OpenCV (R_cv, t_cv): x_cv = diag(1,-1,-1) @ R_wc @ (X - C)
        R_cv = np.diag([1.0, -1.0, -1.0]) @ R_wc
        t_cv = -R_cv @ cam_pos
        rvec = rot_matrix_to_rodrigues(R_cv)

        entry = {
            "key": key,
            "layout": "B (open-south, red-room-north)",
            "frame": obs["frame"],
            "seconds": obs["seconds"],
            "file": Path(obs["file"]).name,
            "file_rel": obs["file"],
            "status": "director-landmark-solved",
            "pos": [round(float(v), 5) for v in cam_pos],
            "ypr": [round(float(yaw_deg), 4), round(float(pitch_deg), 4), round(float(roll_deg), 4)],
            "f_mm": round(f_mm, 4),
            "rvec": [round(float(v), 6) for v in rvec],
            "tvec": [round(float(v), 6) for v in t_cv],
            "front_runner": "part:runner-s-2",
            "runner_s2_bearing_deg": round(float(phi_run_deg % 360.0), 2),
            "runner_s1_bearing_deg": round(float((phi_run_deg + 180.0) % 360.0), 2),
            "runner_n2_bearing_deg": round(float(phi_run_deg % 360.0), 2),
            "rms_px_4k": round(rms_4k, 2),
            "rms_px_breakdown_4k": {
                "curb_rim": round(curb_rms, 2),
                "pedestal_floor": round(ped_rms, 2),
                "runner_hub": round(hub_dist, 2),
                "runner_rim": round(rim_rms, 2),
                "stair_dx": round(st_dx, 1),
                "post_c6_dx": round(p1_dx, 1),
            },
            "plaque_corners_uv_4k": obs["plaque_corners_uv"],
        }
        out_doc["frames"].append(entry)
        out_doc["by_key"][key] = entry
        dist_bed = float(np.linalg.norm(cam_pos[:2] - S_xy))
        print(
            f"[solve] frame {obs['frame']:2d}: pos={entry['pos']} (D={dist_bed:.2f}m, eyeZ={cam_pos[2]:.2f}m) "
            f"ypr={entry['ypr']} f={f_mm:.2f}mm (HFOV={out_doc['hfov_deg']}deg) "
            f"runner_n2_brg={entry['runner_n2_bearing_deg']:.1f}deg | "
            f"RMS_4K={rms_4k:.1f}px (curb={curb_rms:.1f}, ped={ped_rms:.1f}, hub={hub_dist:.1f}, rim={rim_rms:.1f}, stair_dx={st_dx:+.0f}, post_dx={p1_dx:+.0f})"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, indent=2) + "\n")
    print(f"[solve] Saved -> {out_path}")
    return out_doc


def render_wireframe_overlays_blender(cameras_path: Path, glb_path: Path, out_dir: Path) -> None:
    """Render wireframe overlays of mill.glb onto IMG_2036 frames 57 and 3 (like review/model/match-*.png)."""
    import bpy
    from mathutils import Matrix, Vector

    doc = json.loads(cameras_path.read_text())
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

    RW, RH = 1920, 1080
    sc.render.resolution_x, sc.render.resolution_y = RW, RH
    sc.render.resolution_percentage = 100

    # Measure runner-n-2's rest-pose bearing around spindle-n so we set exact spindle Z rotation!
    spindle = bpy.data.objects["part:spindle-n"]
    runner2 = bpy.data.objects["part:runner-n-2"]
    bpy.context.view_layer.update()
    s_pos = spindle.matrix_world.translation
    r2_pos = runner2.matrix_world.translation
    d_r2 = Vector((r2_pos.x - s_pos.x, r2_pos.y - s_pos.y, 0.0))
    rest_brg_deg = math.degrees(math.atan2(d_r2.x, d_r2.y)) % 360.0
    print(f"[overlay] part:runner-n-2 rest bearing = {rest_brg_deg:.2f} deg")
    sp_rest_basis = spindle.matrix_basis.copy()

    # Color-coded wireframe materials (Okabe-Ito color-blind-safe palette!)
    m_bed = bpy.data.materials.new("wire_bed"); m_bed.diffuse_color = (0.0, 0.75, 0.95, 1.0)      # sky-blue: bed-n, stair-0-1, base
    m_run = bpy.data.materials.new("wire_run"); m_run.diffuse_color = (0.95, 0.78, 0.0, 1.0)      # yellow-orange: runners, frame, sweeps, spindle
    m_env = bpy.data.materials.new("wire_env"); m_env.diffuse_color = (0.85, 0.35, 0.65, 1.0)     # magenta: floor-1, red-room

    KEEP = {
        "part:bed-n", "part:runner-n-1", "part:runner-n-2", "part:runner-frame-n",
        "part:sweeps-n", "part:spindle-n", "part:stair-0-1", "part:base",
        "part:floor-1", "part:red-room",
    }
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if obj.name not in KEEP:
            obj.hide_render = True
            continue
        obj.hide_render = False
        obj.data.materials.clear()
        if obj.name in ("part:runner-n-1", "part:runner-n-2", "part:runner-frame-n", "part:sweeps-n", "part:spindle-n"):
            obj.data.materials.append(m_run)
        elif obj.name in ("part:bed-n", "part:stair-0-1", "part:base"):
            obj.data.materials.append(m_bed)
        else:
            obj.data.materials.append(m_env)
        mod = obj.modifiers.new("Wire", "WIREFRAME")
        mod.thickness = 0.012 if obj.name != "part:base" else 0.018
        mod.use_replace = True
        mod.use_even_offset = False
        mod.use_relative_offset = False

    cam_data = bpy.data.cameras.new("match_2036_cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("match_2036_cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    # Also update cameras_2036_director.json with exact runner_spindle_deg!
    # CRITICAL: glTF imports nodes in QUATERNION rotation_mode, so rotate via matrix_basis @ Matrix.Rotation(..., 'Z')!
    # Also (docs/contract.md): part:spindle-n local +Z points DOWN (-Z_world), so positive local Z rotation
    # rotates CLOCKWISE seen from above (+compass bearing)!
    for entry in doc["frames"]:
        delta_cw_deg = (entry["runner_n2_bearing_deg"] - rest_brg_deg) % 360.0
        if delta_cw_deg > 180.0:
            delta_cw_deg -= 360.0
        entry["runner_spindle_deg"] = round(delta_cw_deg, 2)
        spindle.matrix_basis = sp_rest_basis @ Matrix.Rotation(math.radians(delta_cw_deg), 4, "Z")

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

        wire_png = out_dir / f"_wire_2036_f{entry['frame']:02d}.png"
        sc.render.filepath = str(wire_png)
        bpy.ops.render.render(write_still=True)
        print(f"[overlay] Rendered wireframe -> {wire_png} (spindle_deg={delta_cw_deg:+.2f})")

    cameras_path.write_text(json.dumps(doc, indent=2) + "\n")


def composite_overlays(cameras_path: Path, out_dir: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    doc = json.loads(cameras_path.read_text())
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

    for entry in doc["frames"]:
        wire_png = out_dir / f"_wire_2036_f{entry['frame']:02d}.png"
        photo_path = REPO_ROOT / entry["file_rel"]
        photo = Image.open(photo_path).convert("RGBA").resize((RW, RH), Image.Resampling.LANCZOS)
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
            f"IMG_2036 f{entry['frame']}  pos=({entry['pos'][0]:+.2f},{entry['pos'][1]:+.2f},{entry['pos'][2]:+.2f})m  "
            f"ypr=({entry['ypr'][0]:.1f},{entry['ypr'][1]:.1f},{entry['ypr'][2]:.1f})deg  "
            f"f={entry['f_mm']:.2f}mm  spindle={entry.get('runner_spindle_deg',0):+.1f}deg  "
            f"RMS_4K={entry['rms_px_4k']:.1f}px  [cyan=bed/stair/posts, yellow=runners/frame]"
        )
        dr.text((12, 8), lbl, fill=(245, 245, 245), font=font)
        final_png = out_dir / f"match-2036-f{entry['frame']:02d}.png"
        im_out.save(final_png, optimize=True)
        wire_png.unlink(missing_ok=True)
        print(f"[overlay] Saved proof -> {final_png}")


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--solve", action="store_true")
    p.add_argument("--overlay", action="store_true")
    p.add_argument("--composite", action="store_true")
    p.add_argument("--out", default=str(REPO_ROOT / "local/bake/cameras_2036_director.json"))
    p.add_argument("--cameras", default=str(REPO_ROOT / "local/bake/cameras_2036_director.json"))
    p.add_argument("--glb", default=str(REPO_ROOT / "blender/out/mill.glb"))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "review/bake"))
    args = p.parse_args(argv)

    if args.solve:
        solve_cameras(Path(args.out))
    if args.overlay:
        render_wireframe_overlays_blender(Path(args.cameras), Path(args.glb), Path(args.out_dir))
    if args.composite:
        composite_overlays(Path(args.cameras), Path(args.out_dir))


if __name__ == "__main__":
    main()
