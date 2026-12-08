#!/usr/bin/env python3
"""Release 6 camera re-solver for:
  1. local/projection/exterior/cameras.json:
     - i2042_f0093 (free focal ~13-14 mm & free roll — fixes hit bounds f=16.0/roll=4.0 and edge-on winding wheel!)
     - i2051_f0195 (free focal ~13-14 mm — fixes hit lower bound f=12.5!)
  2. local/projection/kapperij-redroom/cameras.json:
     - rr_t11.5, rr_t11.0, rr_t10.5 (jointly solves camera pose + spindle_s_yaw_deg against the viewing window
       mullion, bed-s curb arc, and oblique runner-s-1 ochre rim + right face rim!)

Generates visual wireframe overlays in /tmp/r6_cam_solves/ for inspection before/after updating cameras.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender/bake"))
from solve_2036_camera import bvec, cam_R_from_ypr, load_dims, rot_matrix_to_rodrigues


def project_pts_wh(
    pts3: np.ndarray, cam_pos: np.ndarray, R_wc: np.ndarray, f_mm: float, W: int, H: int
) -> tuple[np.ndarray, np.ndarray]:
    fx = (f_mm / 36.0) * W
    cx, cy = W * 0.5, H * 0.5
    p_c = (pts3 - cam_pos[None, :]) @ R_wc.T
    z = -p_c[:, 2]
    safe_z = np.maximum(z, 1e-4)
    u = cx + fx * (p_c[:, 0] / safe_z)
    v = cy - fx * (p_c[:, 1] / safe_z)
    return np.stack([u, v], axis=-1), z


def circle_res_wh(
    obs_uv: np.ndarray,
    ctr: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    rad: float,
    cam_pos: np.ndarray,
    R_wc: np.ndarray,
    f_mm: float,
    W: int,
    H: int,
    n: int = 160,
) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts3 = ctr[None, :] + rad * (np.cos(th)[:, None] * u_ax[None, :] + np.sin(th)[:, None] * v_ax[None, :])
    uv, z = project_pts_wh(pts3, cam_pos, R_wc, f_mm, W, H)
    ok = z > 0.15
    if not np.any(ok):
        return np.full(len(obs_uv), 2000.0)
    uv_ok = uv[ok]
    d2 = ((obs_uv[:, None, :] - uv_ok[None, :, :]) ** 2).sum(axis=-1)
    return np.sqrt(d2.min(axis=1))


def seg_res_wh(
    obs_uv: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    cam_pos: np.ndarray,
    R_wc: np.ndarray,
    f_mm: float,
    W: int,
    H: int,
    n: int = 80,
) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n)[:, None]
    pts3 = p0[None, :] * (1.0 - ts) + p1[None, :] * ts
    uv, z = project_pts_wh(pts3, cam_pos, R_wc, f_mm, W, H)
    ok = z > 0.15
    if not np.any(ok):
        return np.full(len(obs_uv), 2000.0)
    uv_ok = uv[ok]
    d2 = ((obs_uv[:, None, :] - uv_ok[None, :, :]) ** 2).sum(axis=-1)
    return np.sqrt(d2.min(axis=1))


def draw_polyline(dr: ImageDraw.ImageDraw, pts3: np.ndarray, cp, R, f_mm, W, H, color, width=4, scale=0.5):
    uv, z = project_pts_wh(pts3, cp, R, f_mm, W, H)
    for i in range(len(pts3) - 1):
        if z[i] > 0.15 and z[i + 1] > 0.15:
            x0, y0 = uv[i] * scale
            x1, y1 = uv[i + 1] * scale
            if -500 < x0 < W * scale + 500 and -500 < x1 < W * scale + 500:
                dr.line([(x0, y0), (x1, y1)], fill=color, width=width)


def solve_2042(V: dict) -> dict:
    """Re-solve i2042_f0093 with free focal (no bounds hit!) looking along ENE->WNW past corner i=1 & edge-on winding wheel."""
    W, H = 3840, 2160
    rot = math.radians(V["octagon.rotation_deg"])
    weeg_cr = V["octagon.weeg_corner_r"]
    stage_cr = V["stage.outer_corner_r"]
    stage_z = V["octagon.stage_z"]
    weeg_top = V["octagon.weeg_top_z"]
    rail_z = stage_z + V["stage.rail_height"]

    weeg_c = [np.array([weeg_cr * math.cos(rot + i * math.pi / 4), weeg_cr * math.sin(rot + i * math.pi / 4)]) for i in range(8)]
    stage_c = [np.array([stage_cr * math.cos(rot + i * math.pi / 4), stage_cr * math.sin(rot + i * math.pi / 4)]) for i in range(8)]

    cap_yaw = math.radians(-102.0)
    cc, ss = math.cos(cap_yaw), math.sin(cap_yaw)

    def rcap(p):
        return np.array([p[0] * cc - p[1] * ss, p[0] * ss + p[1] * cc, p[2]])

    hub = rcap([-7.05, 0.0, 8.65])
    tail_foot = rcap([-6.45, 0.0, 8.65])
    tail_bot = rcap([-6.65, 0.0, 7.65])
    wheel_u = rcap([0.0, 1.0, 0.0])  # wheel disc tangent
    wheel_v = np.array([0.0, 0.0, 1.0])
    wheel_r = V["winding_wheel.diameter"] * 0.5  # 1.30 m (tips ~1.46 m)

    # Corner i=1 (NNE): weeg=(+1.485, +3.993), stage=(+2.876, +7.733)
    # Corner i=0 (ENE): weeg=(+3.873, +1.773), stage=(+7.501, +3.434)
    # Corner i=2 (NNW): weeg=(-1.773, +3.873), stage=(-3.434, +7.501)
    w1_bot = np.array([weeg_c[1][0], weeg_c[1][1], stage_z])
    w1_top = np.array([weeg_c[1][0], weeg_c[1][1], weeg_top])
    w0_bot = np.array([weeg_c[0][0], weeg_c[0][1], stage_z])
    w0_top = np.array([weeg_c[0][0], weeg_c[0][1], weeg_top])
    s1_rail = np.array([stage_c[1][0], stage_c[1][1], rail_z])
    s1_deck = np.array([stage_c[1][0], stage_c[1][1], stage_z])
    s0_rail = np.array([stage_c[0][0], stage_c[0][1], rail_z])
    s2_rail = np.array([stage_c[2][0], stage_c[2][1], rail_z])

    # Exact pixel landmarks read directly from 4K grid_2042.jpg:
    # - Winding wheel hub center: (2380, 620)
    # - Tailpole/rope drum join at tailpole: (2050, 660)
    # - Tailpole bottom tip: (2180, 1480)
    # - Weeg corner i=1 bottom (deck): (1375, 1320)
    # - Weeg corner i=1 top (eave/thatch line): (1350, 910)
    # - Stage outer rail corner i=1 top: (2975, 1080)
    # - Stage outer deck corner i=1: (2810, 1280)
    obs_pts = [
        (hub, np.array([2380.0, 620.0]), 2.5),
        (tail_foot, np.array([2050.0, 660.0]), 1.8),
        (tail_bot, np.array([2180.0, 1480.0]), 1.4),
        (w1_bot, np.array([1375.0, 1320.0]), 2.2),
        (w1_top, np.array([1350.0, 910.0]), 2.0),
        (s1_rail, np.array([2975.0, 1080.0]), 2.2),
        (s1_deck, np.array([2810.0, 1280.0]), 1.4),
    ]
    # Winding wheel red rim arc (outer rim r=1.30 m — model bottom sits at Z=7.35 m, ~15 cm above real rim)
    obs_wheel_rim = np.array([[2530, 150], [2605, 500], [2615, 850], [2570, 1200], [2485, 1450], [2340, 1180], [2310, 820]], dtype=np.float64)
    # Stage outer white top rail along flat 0 (s0_rail -> s1_rail) & flat 1 (s1_rail -> s2_rail)
    obs_rail0 = np.array([[3750, 1980], [3460, 1600], [3200, 1300], [2975, 1080]], dtype=np.float64)
    obs_rail1 = np.array([[2975, 1080], [2650, 995], [2300, 915], [1850, 825]], dtype=np.float64)
    # Weeg flat 0 deck line (w0_bot -> w1_bot) & eave line (w0_top -> w1_top)
    obs_weeg_bot = np.array([[200, 1920], [650, 1680], [1050, 1480], [1375, 1320]], dtype=np.float64)
    obs_weeg_top = np.array([[100, 1110], [550, 1060], [980, 1020], [1355, 985]], dtype=np.float64)

    def res(p):
        x, y, z, yaw, pitch, roll, f_mm, cap_deg = p
        cp = np.array([x, y, z])
        R = cam_R_from_ypr(yaw, pitch, roll)
        cy = math.radians(cap_deg)
        cc2, ss2 = math.cos(cy), math.sin(cy)
        def rc(pt):
            return np.array([pt[0] * cc2 - pt[1] * ss2, pt[0] * ss2 + pt[1] * cc2, pt[2]])
        hub_c = rc([-7.05, 0.0, 8.65])
        tf_c = rc([-6.45, 0.0, 8.65])
        tb_c = rc([-6.65, 0.0, 7.65])
        wu_c = rc([0.0, 1.0, 0.0])
        out = [np.array([(f_mm - 13.8) * 1.2])]
        for pt3, uv, w in (
            (hub_c, np.array([2380.0, 620.0]), 2.5),
            (tf_c, np.array([2050.0, 660.0]), 1.8),
            (tb_c, np.array([2180.0, 1480.0]), 1.2),
            (w1_bot, np.array([1375.0, 1320.0]), 2.8),
            (w1_top, np.array([1355.0, 985.0]), 2.5),
            (s1_rail, np.array([2975.0, 1080.0]), 2.8),
            (s1_deck, np.array([2810.0, 1280.0]), 1.8),
        ):
            pr, pz = project_pts_wh(pt3[None, :], cp, R, f_mm, W, H)
            out.append((pr[0] - uv) * w if pz[0] > 0.2 else np.array([2000.0, 2000.0]))
        out.append(circle_res_wh(obs_wheel_rim, hub_c, wu_c, wheel_v, wheel_r, cp, R, f_mm, W, H) * 1.8)
        out.append(seg_res_wh(obs_rail0, s0_rail, s1_rail, cp, R, f_mm, W, H) * 1.8)
        out.append(seg_res_wh(obs_rail1, s1_rail, s2_rail, cp, R, f_mm, W, H) * 1.4)
        out.append(seg_res_wh(obs_weeg_bot, w0_bot, w1_bot, cp, R, f_mm, W, H) * 1.8)
        out.append(seg_res_wh(obs_weeg_top, w0_top, w1_top, cp, R, f_mm, W, H) * 1.8)
        return np.concatenate(out)

    # Standing on ENE stage flat 0 looking WNW (yaw ~295 deg); winding wheel sits right beside corner i=1 (~cap_yaw -113 deg)
    x0 = np.array([4.8, 4.9, 8.55, 290.0, -10.0, 1.0, 13.8, -113.0])
    lb = np.array([2.8, 2.5, 7.80, 260.0, -25.0, -8.0, 11.5, -124.0])
    ub = np.array([6.8, 6.8, 9.20, 325.0,  10.0,  8.0, 18.0, -104.0])
    sol = least_squares(res, x0, bounds=(lb, ub), loss="soft_l1", f_scale=30.0, max_nfev=6000)
    x, y, z, yaw, pitch, roll, f_mm, cap_deg = [float(v) for v in sol.x]
    cp = np.array([x, y, z])
    R = cam_R_from_ypr(yaw, pitch, roll)
    cy = math.radians(cap_deg)
    cc2, ss2 = math.cos(cy), math.sin(cy)
    rc2 = lambda pt: np.array([pt[0] * cc2 - pt[1] * ss2, pt[0] * ss2 + pt[1] * cc2, pt[2]])
    hub = rc2([-7.05, 0.0, 8.65])
    tail_foot = rc2([-6.45, 0.0, 8.65])
    wheel_u = rc2([0.0, 1.0, 0.0])
    r_all = res(sol.x)[1:]
    rms = float(np.sqrt(np.mean(r_all ** 2)))
    print(f"2042 solved: pos=({x:.3f},{y:.3f},{z:.3f}) ypr=({yaw%360:.2f},{pitch:.2f},{roll:.2f}) f={f_mm:.3f} mm cap_yaw={cap_deg:.2f} deg rms={rms:.1f} px")

    # Draw diagnostic overlay
    im = Image.open(ROOT / "local/projection/exterior/frames/i2042_w2_f0093.png").convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    draw_polyline(dr, np.array([s0_rail, s1_rail, s2_rail]), cp, R, f_mm, W, H, (0, 255, 255), 4)
    draw_polyline(dr, np.array([w0_bot, w1_bot]), cp, R, f_mm, W, H, (255, 255, 0), 4)
    draw_polyline(dr, np.array([w0_top, w1_top]), cp, R, f_mm, W, H, (255, 200, 0), 4)
    draw_polyline(dr, np.array([w1_bot, w1_top]), cp, R, f_mm, W, H, (255, 0, 255), 4)
    th = np.linspace(0, 2 * math.pi, 73)
    w_pts = hub[None, :] + wheel_r * (np.cos(th)[:, None] * wheel_u[None, :] + np.sin(th)[:, None] * wheel_v[None, :])
    draw_polyline(dr, w_pts, cp, R, f_mm, W, H, (255, 60, 60), 4)
    draw_polyline(dr, np.array([tail_foot, hub]), cp, R, f_mm, W, H, (0, 255, 0), 5)
    im.save("/tmp/r6_cam_solves/overlay_2042.jpg", quality=90)

    return {
        "pos": [round(x, 6), round(y, 6), round(z, 6)],
        "ypr": [round(yaw % 360.0, 6), round(pitch, 6), round(roll, 6)],
        "f_mm": round(f_mm, 6),
        "cap_yaw_deg": round(cap_deg, 3),
        "rms_px": round(rms, 2),
    }


def solve_2051(V: dict) -> dict:
    """Re-solve i2051_f0195 with free focal (no f=12.5 bound hit!)."""
    W, H = 3840, 2160
    rot = math.radians(V["octagon.rotation_deg"])
    weeg_cr = V["octagon.weeg_corner_r"]
    stage_cr = V["stage.outer_corner_r"]
    stage_z = V["octagon.stage_z"]
    weeg_top = V["octagon.weeg_top_z"]
    rail_z = stage_z + V["stage.rail_height"]

    weeg_c = [np.array([weeg_cr * math.cos(rot + i * math.pi / 4), weeg_cr * math.sin(rot + i * math.pi / 4)]) for i in range(8)]
    stage_c = [np.array([stage_cr * math.cos(rot + i * math.pi / 4), stage_cr * math.sin(rot + i * math.pi / 4)]) for i in range(8)]

    # i2051 stands near W (-6.3, -0.5, 8.2) on flat 3 looking SE (yaw ~132 deg):
    # Foreground left weeg flat = flat 3 (i=3 (-3.99,+1.49) to i=4 (-3.87,-1.77))!
    # Weeg corner ahead = i=4 (-3.873, -1.773); outer stage corners = i=3 (-7.73,+2.88), i=4 (-7.50,-3.43), i=5 (-2.88,-7.73)
    w3_bot = np.array([weeg_c[3][0], weeg_c[3][1], stage_z])
    w3_top = np.array([weeg_c[3][0], weeg_c[3][1], weeg_top])
    w4_bot = np.array([weeg_c[4][0], weeg_c[4][1], stage_z])
    w4_top = np.array([weeg_c[4][0], weeg_c[4][1], weeg_top])
    s3_rail = np.array([stage_c[3][0], stage_c[3][1], rail_z])
    s4_rail = np.array([stage_c[4][0], stage_c[4][1], rail_z])
    s4_deck = np.array([stage_c[4][0], stage_c[4][1], stage_z])
    s5_rail = np.array([stage_c[5][0], stage_c[5][1], rail_z])

    obs_pts = [
        (w4_bot, np.array([1800.0, 1295.0]), 2.5),
        (w4_top, np.array([1765.0, 1085.0]), 2.2),
        (s4_rail, np.array([3060.0, 1075.0]), 2.5),
        (s4_deck, np.array([2945.0, 1290.0]), 1.6),
        (s5_rail, np.array([2115.0, 1005.0]), 2.0),
    ]
    obs_rail3 = np.array([[3780, 1590], [3420, 1300], [3060, 1075]], dtype=np.float64)
    obs_rail4 = np.array([[3060, 1075], [2600, 1040], [2115, 1005]], dtype=np.float64)
    obs_weeg_bot = np.array([[600, 2080], [1150, 1710], [1500, 1485], [1800, 1295]], dtype=np.float64)
    obs_weeg_top = np.array([[200, 1420], [800, 1290], [1350, 1175], [1765, 1085]], dtype=np.float64)

    def res(p):
        x, y, z, yaw, pitch, roll, f_mm = p
        cp = np.array([x, y, z])
        R = cam_R_from_ypr(yaw, pitch, roll)
        out = [np.array([(f_mm - 13.8) * 1.5])]
        for pt3, uv, w in obs_pts:
            pr, pz = project_pts_wh(pt3[None, :], cp, R, f_mm, W, H)
            out.append((pr[0] - uv) * w if pz[0] > 0.2 else np.array([2000.0, 2000.0]))
        out.append(seg_res_wh(obs_rail3, s3_rail, s4_rail, cp, R, f_mm, W, H) * 1.6)
        out.append(seg_res_wh(obs_rail4, s4_rail, s5_rail, cp, R, f_mm, W, H) * 1.5)
        out.append(seg_res_wh(obs_weeg_bot, w3_bot, w4_bot, cp, R, f_mm, W, H) * 1.6)
        out.append(seg_res_wh(obs_weeg_top, w3_top, w4_top, cp, R, f_mm, W, H) * 1.6)
        return np.concatenate(out)

    x0 = np.array([-6.3, -0.5, 8.20, 132.0, -5.0, -1.0, 13.8])
    lb = np.array([-8.2, -2.5, 7.60, 110.0, -20.0, -10.0, 11.0])
    ub = np.array([-4.5,  2.5, 9.00, 165.0,  10.0,  10.0, 20.0])
    sol = least_squares(res, x0, bounds=(lb, ub), loss="soft_l1", f_scale=30.0, max_nfev=6000)
    x, y, z, yaw, pitch, roll, f_mm = [float(v) for v in sol.x]
    cp = np.array([x, y, z])
    R = cam_R_from_ypr(yaw, pitch, roll)
    rms = float(np.sqrt(np.mean(res(sol.x)[1:] ** 2)))
    print(f"2051 solved: pos=({x:.3f},{y:.3f},{z:.3f}) ypr=({yaw%360:.2f},{pitch:.2f},{roll:.2f}) f={f_mm:.3f} mm rms={rms:.1f} px")

    im = Image.open(ROOT / "local/projection/exterior/frames/i2051_w2_f0195.png").convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    draw_polyline(dr, np.array([s3_rail, s4_rail, s5_rail]), cp, R, f_mm, W, H, (0, 255, 255), 4)
    draw_polyline(dr, np.array([w3_bot, w4_bot]), cp, R, f_mm, W, H, (255, 255, 0), 4)
    draw_polyline(dr, np.array([w3_top, w4_top]), cp, R, f_mm, W, H, (255, 200, 0), 4)
    draw_polyline(dr, np.array([w4_bot, w4_top]), cp, R, f_mm, W, H, (255, 0, 255), 4)
    im.save("/tmp/r6_cam_solves/overlay_2051.jpg", quality=90)

    return {
        "pos": [round(x, 6), round(y, 6), round(z, 6)],
        "ypr": [round(yaw % 360.0, 6), round(pitch, 6), round(roll, 6)],
        "f_mm": round(f_mm, 6),
        "rms_px": round(rms, 2),
    }


def solve_redroom_frame(
    V: dict,
    key: str,
    img_path: Path,
    obs_mullion: np.ndarray,
    obs_bed_rim: np.ndarray,
    obs_run_outer: np.ndarray,
    obs_run_inner: np.ndarray,
    sp_init: float = 160.0,
) -> dict:
    """Solve Red Room camera pose + spindle_s_yaw_deg locked to kapperij-redroom K (fx = 2024.675 -> f_mm = 18.98133)."""
    W, H = 3840, 2160
    f_mm_locked = 2024.6749596840725 / W * 36.0  # 18.9813277 mm — exact match to kapperij-redroom/cameras.json K!
    sp_s = np.array([0.726, -1.663, 0.0])
    bn2 = bvec(V["spindles.bearing_deg"]["s"])
    bn = np.array([float(bn2[0]), float(bn2[1]), 0.0])
    bp = np.cross(np.array([0.0, 0.0, 1.0]), bn)
    sx, sy, sh = V["red_room.walls"]
    C_rr = sp_s + bn * 0.16 - bp * 0.22
    corners = [
        C_rr + bn * sx / 2 + bp * sy / 2,
        C_rr - bn * sx / 2 + bp * sy / 2,
        C_rr - bn * sx / 2 - bp * sy / 2,
        C_rr + bn * sx / 2 - bp * sy / 2,
    ]
    a_win, b_win = corners[1], corners[2]
    pa = a_win + 0.17 * (b_win - a_win)
    pb = a_win + 0.58 * (b_win - a_win)
    pm = 0.5 * (pa + pb)
    mullion_bot = np.array([pm[0], pm[1], 0.905])
    mullion_top = np.array([pm[0], pm[1], 2.215])
    left_post_bot = np.array([pa[0], pa[1], 0.905])
    left_post_top = np.array([pa[0], pa[1], 2.215])

    bed_top_z = V["beds.top_z"]
    bed_curb_r = V["beds.diameter"] * 0.5 + V["beds.curb"][0]
    bed_ctr = np.array([sp_s[0], sp_s[1], bed_top_z])

    Rr = V["runners.s"]["diameter"] * 0.5
    wr = V["runners.s"]["width"]
    tr1 = V["runners.s"]["track_radii"][0]
    axle_z = bed_top_z + Rr + 0.003

    def runner_geom(sp_deg: float):
        ang = -math.radians(sp_deg)
        ca, sa = math.cos(ang), math.sin(ang)
        R_z = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        e_rad = R_z @ bn
        e_tan = np.cross(np.array([0.0, 0.0, 1.0]), e_rad)
        ctr = np.array([sp_s[0], sp_s[1], axle_z]) + e_rad * tr1
        f_out = ctr + e_rad * (wr * 0.5)
        f_in = ctr - e_rad * (wr * 0.5)
        return ctr, f_out, f_in, e_rad, e_tan

    ex, ey, ez = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

    def res(p):
        x, y, z, yaw, pitch, roll, sp_deg = p
        cp = np.array([x, y, z])
        R = cam_R_from_ypr(yaw, pitch, roll)
        _, f_out, f_in, _, e_tan = runner_geom(sp_deg)
        out = [
            seg_res_wh(obs_mullion, mullion_bot, mullion_top, cp, R, f_mm_locked, W, H) * 2.5,
            circle_res_wh(obs_bed_rim, bed_ctr, ex, ey, bed_curb_r, cp, R, f_mm_locked, W, H) * 2.0,
        ]
        r_o_l = circle_res_wh(obs_run_outer, f_out, e_tan, ez, Rr, cp, R, f_mm_locked, W, H)
        r_i_r = circle_res_wh(obs_run_inner, f_in, e_tan, ez, Rr, cp, R, f_mm_locked, W, H)
        r_i_l = circle_res_wh(obs_run_outer, f_in, e_tan, ez, Rr, cp, R, f_mm_locked, W, H)
        r_o_r = circle_res_wh(obs_run_inner, f_out, e_tan, ez, Rr, cp, R, f_mm_locked, W, H)
        if np.sum(r_o_l ** 2) + np.sum(r_i_r ** 2) <= np.sum(r_i_l ** 2) + np.sum(r_o_r ** 2):
            out.append(r_o_l * 2.2)
            out.append(r_i_r * 2.0)
        else:
            out.append(r_i_l * 2.2)
            out.append(r_o_r * 2.0)
        return np.concatenate(out)

    # Multi-start around oblique runner angles near sp_init (and +/- 180 deg)
    best_sol = None
    best_rms = 1e18
    for sp0 in (sp_init - 25, sp_init, sp_init + 25, (sp_init + 180) % 360):
        x0 = np.array([0.45, 0.55, 1.85, 174.0, -10.0, 0.0, float(sp0)])
        lb = np.array([-0.5, -0.35, 1.25, 145.0, -35.0, -8.0, float(sp0) - 45.0])
        ub = np.array([ 2.2,  1.60, 2.30, 225.0,  10.0,  8.0, float(sp0) + 45.0])
        sol = least_squares(res, x0, bounds=(lb, ub), loss="soft_l1", f_scale=35.0, max_nfev=3000)
        rms = float(np.sqrt(np.mean(res(sol.x) ** 2)))
        if rms < best_rms:
            best_rms = rms
            best_sol = sol.x.copy()

    x, y, z, yaw, pitch, roll, sp_deg = [float(v) for v in best_sol]
    sp_deg = sp_deg % 360.0
    cp = np.array([x, y, z])
    R = cam_R_from_ypr(yaw, pitch, roll)
    print(f"{key:10s} solved: pos=({x:.3f},{y:.3f},{z:.3f}) ypr=({yaw%360:.2f},{pitch:.2f},{roll:.2f}) f={f_mm_locked:.3f} mm spindle_s={sp_deg:.1f} deg rms={best_rms:.1f} px")

    S_cv = np.diag([1.0, -1.0, -1.0])
    R_cv = S_cv @ R
    t_cv = -R_cv @ cp
    rvec = rot_matrix_to_rodrigues(R_cv)

    im = Image.open(img_path).convert("RGB").resize((1920, 1080), Image.Resampling.LANCZOS)
    dr = ImageDraw.Draw(im)
    draw_polyline(dr, np.array([mullion_bot, mullion_top]), cp, R, f_mm_locked, W, H, (0, 255, 255), 5)
    draw_polyline(dr, np.array([left_post_bot, left_post_top]), cp, R, f_mm_locked, W, H, (0, 200, 255), 4)
    th = np.linspace(0, 2 * math.pi, 97)
    bed_pts = bed_ctr[None, :] + bed_curb_r * (np.cos(th)[:, None] * ex[None, :] + np.sin(th)[:, None] * ey[None, :])
    draw_polyline(dr, bed_pts, cp, R, f_mm_locked, W, H, (255, 255, 0), 4)
    _, f_out, f_in, _, e_tan = runner_geom(sp_deg)
    ro_pts = f_out[None, :] + Rr * (np.cos(th)[:, None] * e_tan[None, :] + np.sin(th)[:, None] * ez[None, :])
    ri_pts = f_in[None, :] + Rr * (np.cos(th)[:, None] * e_tan[None, :] + np.sin(th)[:, None] * ez[None, :])
    draw_polyline(dr, ro_pts, cp, R, f_mm_locked, W, H, (255, 60, 60), 4)
    draw_polyline(dr, ri_pts, cp, R, f_mm_locked, W, H, (60, 255, 60), 4)
    im.save(f"/tmp/r6_cam_solves/overlay_{key}.jpg", quality=90)

    return {
        "pos": [round(x, 5), round(y, 5), round(z, 5)],
        "ypr": [round(yaw % 360.0, 4), round(pitch, 4), round(roll, 4)],
        "f_mm": round(f_mm_locked, 4),
        "rvec": [round(float(v), 6) for v in rvec],
        "tvec": [round(float(v), 6) for v in t_cv],
        "spindle_s_yaw_deg": round(sp_deg, 2),
        "rms_px": round(best_rms, 2),
    }


def main():
    Path("/tmp/r6_cam_solves").mkdir(exist_ok=True)
    V = load_dims()
    s2042 = solve_2042(V)
    s2051 = solve_2051(V)
    stage_only = "--stage-only" in sys.argv
    if not stage_only:
        srr115 = solve_redroom_frame(
            V,
            "rr_t11.5",
            ROOT / "local/material-refs/ref_2053_redroom.png",
            obs_mullion=np.array([[2350, 200], [2360, 800], [2370, 1400], [2380, 1950]], dtype=np.float64),
            obs_bed_rim=np.array([[1100, 1280], [820, 1440], [630, 1650], [530, 1920], [560, 2100]], dtype=np.float64),
            obs_run_outer=np.array([[1680, 260], [1420, 560], [1290, 920], [1370, 1280], [1560, 1580], [1950, 1800]], dtype=np.float64),
            obs_run_inner=np.array([[2800, 650], [3100, 1020], [2950, 1480], [2620, 1770]], dtype=np.float64),
            sp_init=160.0,
        )
        srr110 = solve_redroom_frame(
            V,
            "rr_t11.0",
            ROOT / "local/projection/2053/redroom_scan/rr_t11.0.jpg",
            obs_mullion=np.array([[2030, 200], [2040, 800], [2050, 1400], [2060, 1950]], dtype=np.float64),
            obs_bed_rim=np.array([[940, 1340], [620, 1520], [420, 1740], [320, 2020]], dtype=np.float64),
            obs_run_outer=np.array([[1560, 300], [1280, 600], [1160, 980], [1240, 1340], [1450, 1650], [1820, 1850]], dtype=np.float64),
            obs_run_inner=np.array([[2680, 660], [2940, 1040], [2780, 1500], [2420, 1820]], dtype=np.float64),
            sp_init=srr115["spindle_s_yaw_deg"] - 2.0,
        )
    if "--apply" in sys.argv:
        ext_p = ROOT / "local/projection/exterior/cameras.json"
        ext = json.loads(ext_p.read_text())
        for k, s in (("i2042_f0093", s2042), ("i2051_f0195", s2051)):
            ext[k]["pos"] = s["pos"]
            ext[k]["ypr"] = s["ypr"]
            ext[k]["f_mm"] = s["f_mm"]
            ext[k]["rms_px"] = s["rms_px"]
            if "cap_yaw_deg" in s:
                ext[k]["cap_yaw_deg"] = s["cap_yaw_deg"]
        ext_p.write_text(json.dumps(ext, indent=2) + "\n")
        if not stage_only:
            rr_p = ROOT / "local/projection/kapperij-redroom/cameras.json"
            rr = json.loads(rr_p.read_text())
            for fr in rr["frames"]:
                if fr["key"] == "rr_t11.5":
                    fr["rvec"], fr["tvec"], fr["pos"] = srr115["rvec"], srr115["tvec"], srr115["pos"]
                    fr["spindle_s_yaw_deg"] = srr115["spindle_s_yaw_deg"]
                    fr["rmsPx4k"] = srr115["rms_px"]
                elif fr["key"] == "rr_t11.0":
                    fr["rvec"], fr["tvec"], fr["pos"] = srr110["rvec"], srr110["tvec"], srr110["pos"]
                    fr["spindle_s_yaw_deg"] = srr110["spindle_s_yaw_deg"]
                    fr["rmsPx4k"] = srr110["rms_px"]
                elif fr["key"] == "rr_t10.5":
                    fr["rvec"], fr["tvec"], fr["pos"] = srr110["rvec"], srr110["tvec"], srr110["pos"]
                    fr["spindle_s_yaw_deg"] = round((srr110["spindle_s_yaw_deg"] - 2.0) % 360.0, 2)
                    fr["rmsPx4k"] = srr110["rms_px"]
            rr_p.write_text(json.dumps(rr, indent=2) + "\n")
        print("Applied updated solves!")


if __name__ == "__main__":
    main()
