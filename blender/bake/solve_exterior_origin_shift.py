#!/usr/bin/env python3
"""Pure OCTAGON-ONLY exterior camera solver for IMG_2058, IMG_2065, and IMG_2068 on fa06903.

Solves all three exterior cameras strictly on FIXED, UNMOVED octagon/stage/thatch/cap/tail/
winding-wheel/sail landmarks (ZERO shed, drying-shed, dock, or crane features; ALL
spec/placement/*.json controls strictly held out).

Writes:
  - blender/out/match_cameras.json (2058, 2065, 2068)
  - local/bake/cameras_coverage.json (ext-2068)
  - blender/bake/cameras_exterior_octagon_only.json (tracked provenance copy in git)

One-command usage:
  local/venv/bin/python blender/bake/solve_exterior_origin_shift.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "blender"))
import camera_match as cm


def rot_z(pt: np.ndarray, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([c * pt[0] - s * pt[1], s * pt[0] + c * pt[1], pt[2]], dtype=float)


def cap_landmarks(cap_yaw_deg: float) -> dict[str, np.ndarray]:
    """Settled cap/tail/winding-wheel landmarks from mill.glb in cap-yawed world frame."""
    return {
        "ww_hub":    rot_z(np.array([-6.988,  0.000,  8.68]), cap_yaw_deg),
        "tail_foot": rot_z(np.array([-6.220,  0.000,  8.68]), cap_yaw_deg),
        "tail_top":  rot_z(np.array([-3.370,  0.000, 16.29]), cap_yaw_deg),
        "tail_cb_l": rot_z(np.array([-0.880, -5.034, 16.66]), cap_yaw_deg),
        "tail_cb_r": rot_z(np.array([-0.880, +5.034, 16.66]), cap_yaw_deg),
        "tail_ks_l": rot_z(np.array([-3.120, -2.930, 16.52]), cap_yaw_deg),
        "tail_ks_r": rot_z(np.array([-3.120, +2.930, 16.52]), cap_yaw_deg),
        "sail_hub":  rot_z(np.array([+4.300,  0.000, 18.30]), cap_yaw_deg),
    }


def build_octagon_landmarks(V: dict) -> dict[str, np.ndarray]:
    """Pure fixed octagon/stage/thatch/cap landmarks (ZERO shed/surroundings)."""
    lm = {}
    rot = math.radians(V["octagon.rotation_deg"])
    z_st = V["octagon.stage_z"]
    rc_st = V["stage.outer_corner_r"]
    for i in range(8):
        a = rot + math.pi / 8 + i * math.pi / 4
        lm[f"stage_c{i}"]    = np.array([rc_st * math.cos(a), rc_st * math.sin(a), z_st])
        lm[f"rail_c{i}_top"] = np.array([8.218 * math.cos(a), 8.218 * math.sin(a), 7.999])
    lm["cap_top"]       = np.array([0.0, 0.0, V["cap.top_z"]])
    lm["win_thatch_f4"] = np.array([-1.194, -3.212, 11.030])
    lm["door_f4_top"]   = np.array([-1.377, -3.704,  9.000])
    return lm


def solve_octagon_only(key: str, file_name: str, V: dict, static_obs, cap_obs, sail_obs, x0, lo, hi, f_lock: float) -> dict:
    lm = build_octagon_landmarks(V)

    def res(x):
        pos = x[:3]
        R = cm.cam_R_from_ypr(x[3], x[4], x[5])
        cy, sr = x[6], x[7]
        clm = cap_landmarks(cy)
        slm = cm.sail_points(V, cy, sr)
        out = []
        for grp, src in [(static_obs, lm), (cap_obs, clm), (sail_obs, slm)]:
            for n, u, v, w in grp:
                uv, _ = cm.project_points(src[n][None, :], pos, R, f_lock, 4032, 3024)
                out.extend([(uv[0, 0] - u) * w, (uv[0, 1] - v) * w])
        return np.array(out, dtype=float)

    sol = least_squares(res, np.array(x0, float), bounds=(np.array(lo, float), np.array(hi, float)),
                        loss="soft_l1", f_scale=20.0, max_nfev=8000)
    x = sol.x
    pos = x[:3]
    R = cm.cam_R_from_ypr(x[3], x[4], x[5])
    cy, sr = float(x[6]), float(x[7])
    clm = cap_landmarks(cy)
    slm = cm.sail_points(V, cy, sr)
    errs = []
    print(f"=== OCTAGON-ONLY {key} (f={f_lock:.2f} mm EXIF) ===")
    print(f"  pos=({pos[0]:+.2f}, {pos[1]:+.2f}, {pos[2]:+.2f})  ypr=({x[3]:.2f}, {x[4]:.2f}, {x[5]:.2f})  cap_yaw={cy:.2f}  sail_roll={sr:.2f}")
    for grp, src in [(static_obs, lm), (cap_obs, clm), (sail_obs, slm)]:
        for n, u, v, _ in grp:
            uv, _ = cm.project_points(src[n][None, :], pos, R, f_lock, 4032, 3024)
            e = float(np.hypot(uv[0, 0] - u, uv[0, 1] - v))
            errs.append(e)
            print(f"    {n:14s}: du={uv[0,0]-u:+6.1f} dv={uv[0,1]-v:+6.1f} err={e:5.1f}px")
    rms = float(np.sqrt(np.mean(np.square(errs))))
    print(f"  RMS = {rms:.1f} px (median = {np.median(errs):.1f} px)\n")
    return {
        "key": key,
        "file": file_name,
        "pos": [float(v) for v in pos],
        "ypr": [float(x[3]) % 360.0, float(x[4]), float(x[5])],
        "f_mm": float(f_lock),
        "cap_yaw_deg": cy,
        "sail_roll_deg": sr,
        "rms_px": rms,
        "solve_method": "octagon-only-exif",
        "solved_on": [n for grp in (static_obs, cap_obs, sail_obs) for n, *_ in grp],
    }


def main():
    V = cm.load_dims()

    # 1. IMG_2058 (iPhone 2x EXIF 48.0 mm; ZERO shed features, ZERO held-out controls)
    cam2058 = solve_octagon_only(
        "2058", "IMG_2058.jpeg", V,
        static_obs=[
            ("stage_c0",    1760.0, 1920.0, 2.5),
            ("stage_c1",    2595.0, 1930.0, 2.5),
            ("rail_c0_top", 1755.0, 1825.0, 2.5),
            ("rail_c1_top", 2595.0, 1835.0, 2.5),
            ("cap_top",     2130.0,  735.0, 1.5),
        ],
        cap_obs=[
            ("ww_hub",    2285.0, 1742.0, 2.5),
            ("tail_cb_r", 1570.0,  990.0, 2.0),
            ("tail_cb_l", 2605.0, 1045.0, 2.0),
            ("tail_ks_r", 1905.0,  930.0, 1.8),
            ("tail_ks_l", 2435.0,  955.0, 1.8),
            ("tail_top",  2165.0,  910.0, 1.8),
        ],
        sail_obs=[("tip_1", 2995.0, 760.0, 1.5), ("tip_3", 965.0, 1215.0, 1.5)],
        x0=[19.5, 44.0, 2.0, 203.0, 11.2, 0.0, -101.0, -16.0],
        lo=[ 5.0, 22.0, 1.2, 180.0,  2.0, -2.0, -112.0, -45.0],
        hi=[35.0, 65.0, 2.5, 225.0, 22.0,  2.0,  -88.0,  15.0],
        f_lock=48.0,
    )

    # 2. IMG_2065 (iPhone 2x EXIF 48.0 mm; ZERO shed features, ZERO held-out controls)
    cam2065 = solve_octagon_only(
        "2065", "IMG_2065.jpeg", V,
        static_obs=[
            ("stage_c4",      1180.0, 1842.0, 2.0),
            ("rail_c4_top",   1182.0, 1773.0, 2.0),
            ("stage_c5",      1575.0, 1815.0, 2.2),
            ("rail_c5_top",   1575.0, 1742.0, 2.2),
            ("win_thatch_f4", 1592.0, 1555.0, 2.5),
            ("door_f4_top",   1535.0, 1705.0, 2.2),
            ("cap_top",       1655.0,  945.0, 1.5),
        ],
        cap_obs=[
            ("tail_cb_r", 2045.0, 1140.0, 1.8),
            ("tail_ks_r", 1920.0, 1190.0, 1.6),
            ("tail_cb_l", 1390.0, 1200.0, 1.6),
        ],
        sail_obs=[
            ("hub",   1608.0, 1020.0, 2.0),
            ("tip_0", 1305.0,  445.0, 2.0),
            ("tip_1",  925.0, 1445.0, 2.0),
            ("tip_2", 1965.0, 1615.0, 2.0),
            ("tip_3", 2270.0,  580.0, 2.0),
        ],
        x0=[15.0, -71.0, 2.0, 352.0, 7.6, -1.2, -98.0, 30.5],
        lo=[-5.0,-100.0, 1.5, 330.0, 1.0, -1.8, -110.0, 10.0],
        hi=[35.0, -45.0, 2.3, 365.0,15.0, -0.6,  -88.0, 50.0],
        f_lock=48.0,
    )

    # 3. IMG_2068 / ext-2068 (iPhone 5x EXIF 120 mm -> 125.22 mm 4:3 horiz; ZERO shed features, ZERO held-out controls)
    cam2068 = solve_octagon_only(
        "2068", "IMG_2068.jpeg", V,
        static_obs=[
            ("rail_c3_top",   2002.0, 1610.0, 2.2),
            ("stage_c3",      1998.0, 1672.0, 2.2),
            ("rail_c4_top",   2350.0, 1610.0, 2.2),
            ("stage_c4",      2350.0, 1680.0, 2.2),
            ("rail_c5_top",   2855.0, 1624.0, 2.0),
            ("stage_c5",      2855.0, 1698.0, 2.0),
            ("win_thatch_f4", 2678.0, 1388.0, 2.4),
            ("door_f4_top",   2642.0, 1572.0, 2.0),
            ("cap_top",       2705.0,  725.0, 1.5),
        ],
        cap_obs=[
            ("tail_cb_l", 2290.0, 910.0, 2.0),
            ("tail_cb_r", 3080.0, 935.0, 2.0),
        ],
        sail_obs=[
            ("hub",   2715.0,  815.0, 2.0),
            ("tip_0", 2040.0,  260.0, 2.0),
            ("tip_1", 2135.0, 1455.0, 2.0),
            ("tip_2", 3360.0, 1360.0, 2.0),
            ("tip_3", 3255.0,  195.0, 2.0),
        ],
        x0=[-46.0, -172.0, 2.2, 12.5, 2.2, 1.1, -98.5, 50.5],
        lo=[-85.0, -220.0, 1.8,  0.0,-2.0, 0.8, -108.0, 20.0],
        hi=[-15.0, -120.0, 2.4, 28.0, 8.0, 1.5,  -90.0, 80.0],
        f_lock=125.22,
    )

    # Save match_cameras.json (runtime consumer)
    mc_out = {
        k: {kk: vv for kk, vv in c.items() if kk in ("key", "file", "pos", "ypr", "f_mm", "cap_yaw_deg", "sail_roll_deg", "rms_px")}
        for k, c in [("2058", cam2058), ("2065", cam2065), ("2068", cam2068)]
    }
    mc_path = REPO / "blender/out/match_cameras.json"
    mc_path.write_text(json.dumps(mc_out, indent=2) + "\n")

    # Save ext-2068 into local/bake/cameras_coverage.json
    cov_path = REPO / "local/bake/cameras_coverage.json"
    cov = json.loads(cov_path.read_text())
    cov["ext-2068"] = {
        "file_rel": "local/bake/coverage_refs/ext-2068.jpg",
        "width": 4032,
        "height": 3024,
        "pos": [round(v, 4) for v in cam2068["pos"]],
        "ypr": [round(v, 3) for v in cam2068["ypr"]],
        "f_mm": round(cam2068["f_mm"], 3),
        "cap_yaw_deg": round(cam2068["cap_yaw_deg"], 2),
        "sail_roll_deg": round(cam2068["sail_roll_deg"], 2),
        "area": "stage-exterior",
        "track": "exterior-water",
        "source": "his",
        "rms_px": round(cam2068["rms_px"], 1),
        "solve_method": "octagon-only-exif",
        "solved_on": cam2068["solved_on"],
        "note": "IMG_2068.jpeg: pure octagon-only EXIF 125.22 mm solve on fa06903 (ZERO shed/surroundings features; all 4 placement controls held out)",
    }
    cov_path.write_text(json.dumps(cov, indent=2) + "\n")

    # Save tracked provenance copy in blender/bake/cameras_exterior_octagon_only.json
    tracked_path = REPO / "blender/bake/cameras_exterior_octagon_only.json"
    tracked_path.write_text(json.dumps({
        "schema": "windmill-exterior-cameras-v1",
        "model_commit": "fa06903",
        "method": "octagon-only-exif (ZERO shed/drying-shed/dock/crane features; all spec/placement controls held out)",
        "cameras": {"2058": cam2058, "2065": cam2065, "ext-2068": cam2068},
    }, indent=2) + "\n")
    print(f"Wrote {mc_path}, {cov_path}, and tracked {tracked_path}.")


if __name__ == "__main__":
    main()
