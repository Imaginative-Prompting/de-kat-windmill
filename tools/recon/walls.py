#!/usr/bin/env python
"""The body as ONE leaning octagon, fitted jointly to every wall face the floor-1 and stage walks measured (TRUE metres).

  local/venv/bin/python tools/recon/walls.py --picks tools/recon/picks/2052-walls.json --out review/recon/walls
  (queue it: --class cpu --mem-gb 4)

A face's distance from the mill axis along its own outward normal, at height z:
    inner face   d = centre . n + R - lean * (z - z_ref)
    outer face   d = the same + the boards' thickness
Unknowns: centre (x, y), R, lean, thickness, turn, and the corner posts' radius.  Readings: one per patch of the picks
file (the mode of the dense points on that patch, split by the side the cameras that saw them stood on), the floor-1
corner posts (posts.py), and two priors: the lean from the outside stills (taper.py) and an ordinary board thickness.
Fitted with the centre free, with it held on the measured upright (0, 0) and on v4's origin, and with parts of the
data left out.  Writes walls.json, walls.md, walls-patches.png (what each patch picked) and walls-fit.png (readings and fit
against height, face by face).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from fit import cams_world
from plyio import read_ply
from truemetres import K, W2_FLOOR_Z, model_from_v4

V4_ORIGIN = model_from_v4([0.0, 0.0, 7.1])[:2]                  # where v4's own origin lies in the model

D = Path("local/recon/2052-door-drive")
FLATS = ["NNE", "ENE", "ESE", "SSE", "SSW", "WSW", "WNW", "NNW"]
OCT = np.cos(np.pi / 8)
NAMES = ["cx", "cy", "R", "post_r", "lean", "thickness", "turn", "tilt_x", "tilt_y"]
ORANGE, SKY, GREEN, BLUE, PURPLE, BLACK = (0, 159, 230), (233, 180, 86), (115, 158, 0), (178, 114, 0), (167, 121, 204), (0, 0, 0)


def normal(az_deg):
    a = np.radians(az_deg)
    return np.array([np.sin(a), np.cos(a)])


def along(az_deg):
    a = np.radians(az_deg)
    return np.array([np.cos(a), -np.sin(a)])          # clockwise seen from above


def wall_points(cfg):
    d = read_ply(cfg["points"])
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
    v = np.load(cfg["views"])
    off, frames = v["offsets"], v["frames"]
    centres = {}
    for walk in "AB":
        for c in cams_world(D / walk / "ws", D / "v4-true" / f"world-{walk}.json"):
            centres[int(c["name"][1:7])] = c["C"]
    lut = np.full((max(centres) + 1, 3), np.nan)
    for f, c in centres.items():
        lut[f] = c
    rad = np.hypot(X[:, 0], X[:, 1])
    sel = np.where((rad > 3.4) & (rad < 5.6) & (X[:, 2] > 5.2) & (X[:, 2] < 8.7) & (d["confidence"] > 0.2))[0]
    first, last = off[sel], off[sel + 1] - 1
    views = np.stack([frames[first], frames[(first + last) // 2], frames[last]], 1)
    cam = np.nanmean(lut[np.minimum(views, len(lut) - 1)], axis=1)
    ok = np.isfinite(cam).all(1)
    return X[sel[ok]], cam[ok]


def read_cell(cell, X, cam, az0):
    az = az0 + 45 * cell["flat"]
    n, t = normal(az), along(az)
    dist, side = X[:, :2] @ n, X[:, :2] @ t
    cdist = cam[:, :2] @ n
    face = (cdist < dist - 0.25) if cell["face"] == "inner" else (cdist > dist + 0.25)
    m = (face & (side >= cell["s"][0]) & (side < cell["s"][1]) & (X[:, 2] >= cell["z"][0]) & (X[:, 2] < cell["z"][1])
         & (dist > 3.95) & (dist < 4.50))
    if m.sum() < 150:
        return None
    bins = np.arange(3.95, 4.5001, 0.005)
    h = np.histogram(dist[m], bins=bins)[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-9, 10) / 3.0) ** 2)
    h = np.convolve(h, k / k.sum(), mode="same")
    mode = bins[int(np.argmax(h))] + 0.0025
    near = m & (np.abs(dist - mode) < 0.04)
    value = float(np.median(dist[near]))
    wide = np.abs(dist[m] - value) < 0.08
    spread = float(1.4826 * np.median(np.abs(dist[m][wide] - value)))
    return dict(d=value, spread=spread, points=int(near.sum()), share=float(near.sum() / m.sum()),
                s_mid=float(np.median(side[near])), z_mid=float(np.median(X[near, 2])), az=az)


def model_d(p, az, z, s, outer, z_ref):
    cx, cy, R, _, lean, thick, turn, tx, ty = p
    n = normal(az)
    cx, cy = cx + tx * (z - z_ref), cy + ty * (z - z_ref)        # a tilted body: its centre moves with height
    return cx * n[0] + cy * n[1] + R - lean * (z - z_ref) + (thick if outer else 0.0) - turn * s


def solve(cells, posts, cfg, hold=None, use=lambda c: True, use_posts=True, tilt=False):
    z_ref, az0 = cfg["z_ref"], cfg["flat0_az"]
    lp, ls = cfg["lean_prior"][0] / 100 * OCT, cfg["lean_prior"][1] / 100 * OCT
    tp, ts = cfg["thickness_prior"]
    chosen = [c for c in cells if use(c)]
    free = [i for i, name in enumerate(NAMES) if not (hold is not None and name in ("cx", "cy")) and not (name == "post_r" and not use_posts)
            and not (name.startswith("tilt") and not tilt)]
    base = np.array([0.0, 0.0, 4.16, 4.28, lp, tp, 0.0, 0.0, 0.0])
    if hold is not None:
        base[0], base[1] = hold

    def full(q):
        p = base.copy()
        p[free] = q
        return p

    def residuals(q):
        p = full(q)
        r = [(c["d"] - model_d(p, c["az"], c["z_mid"], c["s_mid"], c["face"] == "outer", z_ref)) / c["sigma"] for c in chosen]
        if use_posts:
            for post in posts:
                bearing = az0 + 22.5 + 45 * post["corner"] + np.degrees(p[6])
                rho = p[3] - p[4] / OCT * (post["z"] - z_ref)
                centre = p[:2] + p[7:9] * (post["z"] - z_ref)
                r += list((post["xy"] - (centre + rho * normal(bearing))) / post["sigma"])
        if tilt:                      # a tilted body leans differently at each corner: use the stills' edges one by one
            r += [(p[4] / OCT - p[7:9] @ normal(b) - v / 100) / (sd / 100) for b, v, sd in cfg["lean_edges"]]
        else:
            r += [(p[4] - lp) / ls]
        r += [(p[5] - tp) / ts]
        return np.array(r)

    sol = least_squares(residuals, base[free], loss="huber", f_scale=1.5, x_scale=0.02)
    r = residuals(sol.x)
    J = sol.jac
    dof = len(r) - len(free)
    chi = float(np.where(np.abs(r) <= 1.5, r ** 2, 3.0 * np.abs(r) - 2.25).sum() / max(dof, 1))       # the Huber cost
    cov = np.linalg.pinv(J.T @ J) * max(chi, 1.0)
    sd = np.zeros(len(NAMES))
    sd[free] = np.sqrt(np.diag(cov))
    p = full(sol.x)
    res = {c["id"]: round(float(c["d"] - model_d(p, c["az"], c["z_mid"], c["s_mid"], c["face"] == "outer", z_ref)) * 100, 1) for c in cells}
    wrms = float(np.sqrt(np.mean([((c["d"] - model_d(p, c["az"], c["z_mid"], c["s_mid"], c["face"] == "outer", z_ref)) / c["sigma"]) ** 2
                                  for c in chosen])))
    return dict(p=p, sd=sd, chi=chi, dof=dof, residual_cm=res, wall_rms_sigmas=wrms, cells=len(chosen))


def summary(fit, upright):
    p, sd = fit["p"], fit["sd"]
    return dict(centre=[round(float(p[0]), 3), round(float(p[1]), 3)], centre_sd=[round(float(sd[0]), 3), round(float(sd[1]), 3)],
                from_upright=[round(float(p[0] - upright[0]), 3), round(float(p[1] - upright[1]), 3)],
                inner_flat_R=round(float(p[2]), 3), inner_flat_R_sd=round(float(sd[2]), 3),
                post_corner_r=round(float(p[3]), 3), post_corner_r_sd=round(float(sd[3]), 3),
                lean_flat_cm_per_m=round(float(p[4]) * 100, 2), lean_flat_sd=round(float(sd[4]) * 100, 2),
                thickness_cm=round(float(p[5]) * 100, 1), thickness_sd=round(float(sd[5]) * 100, 1),
                turn_deg=round(float(np.degrees(p[6])), 2), turn_sd=round(float(np.degrees(sd[6])), 2),
                tilt_cm_per_m=[round(float(p[7]) * 100, 2), round(float(p[8]) * 100, 2)], tilt_sd=[round(float(sd[7]) * 100, 2), round(float(sd[8]) * 100, 2)],
                chi2_per_dof=round(fit["chi"], 2), wall_rms_sigmas=round(fit["wall_rms_sigmas"], 2), patches=fit["cells"],
                residual_cm=fit["residual_cm"])


def shell_definition(fit, free, cfg):
    """What to build: the fit centred on the upright, written as two lines r(z), valid from floor 0 to the thatch edge."""
    z0, k = cfg["z_ref"], fit["lean_flat_cm_per_m"] / 100
    az0 = cfg["flat0_az"] + fit["turn_deg"]
    heights = {f"floor 0 ({W2_FLOOR_Z:.2f})": W2_FLOOR_Z, "1.70": 1.70, "floor 1 (5.22)": 5.22, "stage deck (7.10)": 7.10, "thatch edge (8.23)": 8.23}
    return dict(centre_xy=cfg["upright_xy"], face_normals_deg=[round((az0 + 45 * i) % 360, 1) for i in range(8)],
                corner_bearings_deg=[round((az0 + 22.5 + 45 * i) % 360, 1) for i in range(8)],
                inner_face_flat=dict(at_z=z0, r=fit["inner_flat_R"], in_per_m=round(k, 4), r_sd=0.025),
                boards_thickness_m=round(fit["thickness_cm"] / 100, 3),
                post_centre_corner=dict(at_z=z0, r=fit["post_corner_r"], in_per_m=round(k / OCT, 4), r_sd=0.025),
                at_height={n: dict(inner_flat=round(fit["inner_flat_R"] - k * (z - z0), 3),
                                   post_corner=round(fit["post_corner_r"] - k / OCT * (z - z0), 3)) for n, z in heights.items()},
                measured_between_z=dict(wall_faces=[5.8, 8.0], corner_edge_lean_in_stills=[4.1, 6.2], floor_1_posts=6.18,
                                        below_5_8="extrapolated with the lean", faces_never_read=["ESE", "SSW"]))


def shell_text(sh):
    inner, post = sh["inner_face_flat"], sh["post_centre_corner"]
    md = ["# The shell to build (one octagon, centred on the upright, leaning in; TRUE metres)", "",
          f"- centre ({sh['centre_xy'][0]}, {sh['centre_xy'][1]}); face normals {sh['face_normals_deg'][0]} deg + every 45, corners {sh['corner_bearings_deg'][0]} deg + every 45 (compass, clockwise from north)",
          f"- board inside face, flat distance from that centre: r(z) = {inner['r']} - {inner['in_per_m']} x (z - {inner['at_z']}) ; boards {sh['boards_thickness_m'] * 100:.1f} cm outward of it",
          f"- corner-post centres, radius at the corners: r(z) = {post['r']} - {post['in_per_m']} x (z - {post['at_z']})", "",
          "| height | inner face flat | post-centre corner |", "|---|---|---|"]
    md += [f"| {n} | {v['inner_flat']} | {v['post_corner']} |" for n, v in sh["at_height"].items()]
    md += ["", "Wall faces were read between z 5.8 and 8.0, the corner edges' lean in the stills between z 4.1 and 6.2, the posts at z 6.18; "
           "below 5.8 it is the same line carried down. ESE and SSW were never read. +- 2.5 cm on r, +- 0.5 cm/m on the lean.", ""]
    return md


def patches_picture(cells, X, cam, cfg, path):
    vir = cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_VIRIDIS)[:, 0]
    lo, hi, S, W, H = 3.80, 4.40, 100, 360, 350
    keys = sorted({(c["flat"], c["face"]) for c in cells})
    panels = []
    for flat, face_name in keys:
        az = cfg["flat0_az"] + 45 * flat
        n, t = normal(az), along(az)
        dist, side = X[:, :2] @ n, X[:, :2] @ t
        cdist = cam[:, :2] @ n
        face = (cdist < dist - 0.25) if face_name == "inner" else (cdist > dist + 0.25)
        m = face & (np.abs(side) < 1.8) & (dist > lo) & (dist < hi)
        img = np.full((H, W, 3), 255, np.uint8)
        ix = ((side[m] + 1.8) * S).astype(int).clip(0, W - 1)
        iz = (H - 1 - (X[m, 2] - 5.2) * S).astype(int).clip(0, H - 1)
        img[iz, ix] = vir[((dist[m] - lo) / (hi - lo) * 255).astype(int).clip(0, 255)]
        cv2.putText(img, f"{FLATS[flat]} ({az:.0f} deg) {face_name} face", (6, 16), 0, 0.45, BLACK, 1, cv2.LINE_AA)
        for c in cells:
            if (c["flat"], c["face"]) != (flat, face_name):
                continue
            x0, x1 = [int((v + 1.8) * S) for v in c["s"]]
            y0, y1 = [int(H - 1 - (v - 5.2) * S) for v in c["z"][::-1]]
            cv2.rectangle(img, (x0, y0), (x1 - 1, y1), ORANGE if "doubt" in c else BLACK, 1)
            cv2.putText(img, f"{c['d']:.3f}", (x0 + 3, y1 - 5), 0, 0.5, ORANGE if "doubt" in c else BLACK, 2, cv2.LINE_AA)
        panels.append(img)
    while len(panels) % 4:
        panels.append(np.full((H, W, 3), 255, np.uint8))
    rows = []
    for i in range(0, len(panels), 4):
        row = []
        for q in panels[i:i + 4]:
            row += [q, np.zeros((H, 6, 3), np.uint8)]
        rows += [np.concatenate(row, 1), np.zeros((6, 4 * (W + 6), 3), np.uint8)]
    bar = np.full((56, 4 * (W + 6), 3), 255, np.uint8)
    for i in range(500):
        bar[8:28, 20 + i] = vir[int(i / 499 * 255)]
    for val in np.arange(lo, hi + 0.001, 0.1):
        cv2.putText(bar, f"{val:.1f}", (8 + int((val - lo) / (hi - lo) * 499), 46), 0, 0.45, BLACK, 1, cv2.LINE_AA)
    cv2.putText(bar, "m from the axis along the face's normal; boxes: the patches read (orange: in doubt)", (545, 24), 0, 0.5, BLACK, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate(rows + [bar], 0))


def fit_picture(cells, free, held, cfg, path):
    """Each face: its readings against height (inner face equivalent), the free fit's line and the centred fit's."""
    W, H, M = 420, 300, 46
    zlo, zhi, dlo, dhi = 5.2, 8.4, 3.95, 4.40
    px = lambda d: int(M + (d - dlo) / (dhi - dlo) * (W - M - 14))
    py = lambda z: int(H - 30 - (z - zlo) / (zhi - zlo) * (H - 62))
    panels = []
    for flat in range(8):
        img = np.full((H, W, 3), 255, np.uint8)
        az = cfg["flat0_az"] + 45 * flat
        cv2.putText(img, f"{FLATS[flat]} ({az:.0f} deg)", (8, 18), 0, 0.55, BLACK, 1, cv2.LINE_AA)
        for d in np.arange(4.0, 4.41, 0.1):
            cv2.line(img, (px(d), py(zlo)), (px(d), py(zhi)), (225, 225, 225), 1)
            cv2.putText(img, f"{d:.1f}", (px(d) - 11, H - 12), 0, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        for z in (5.5, 6.5, 7.5):
            cv2.putText(img, f"{z:.1f}", (8, py(z) + 4), 0, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        for fit, colour, width in ((held, ORANGE, 1), (free, BLUE, 2)):
            pts = np.array([[px(model_d(fit["p"], az, z, 0.0, False, cfg["z_ref"])), py(z)] for z in (zlo, zhi)])
            cv2.polylines(img, [pts], False, colour, width, cv2.LINE_AA)
        for c in cells:
            if c["flat"] != flat:
                continue
            d_in = c["d"] - (free["p"][5] if c["face"] == "outer" else 0.0) + free["p"][6] * c["s_mid"]
            q = (px(d_in), py(c["z_mid"]))
            colour = PURPLE if "doubt" in c else BLACK
            cv2.line(img, (px(d_in - c["sigma"]), q[1]), (px(d_in + c["sigma"]), q[1]), colour, 1, cv2.LINE_AA)
            if c["face"] == "outer":
                cv2.rectangle(img, (q[0] - 4, q[1] - 4), (q[0] + 4, q[1] + 4), colour, -1)
            else:
                cv2.circle(img, q, 4, colour, -1, cv2.LINE_AA)
        panels.append(img)
    rows = [np.concatenate(panels[i:i + 4], 1) for i in (0, 4)]
    foot = np.full((60, 4 * W, 3), 255, np.uint8)
    cv2.putText(foot, "x: inner face, metres from the upright along the face's normal; y: height. Blue: one octagon, centre free. Orange: centred on the upright.",
                (10, 22), 0, 0.55, BLACK, 1, cv2.LINE_AA)
    cv2.putText(foot, "dots: inner-face readings; squares: painted boards read from the stage (less the fitted thickness); purple: in doubt.",
                (10, 46), 0, 0.55, BLACK, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), np.concatenate(rows + [foot], 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.picks).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    X, cam = wall_points(cfg)
    cells = []
    for spec in cfg["cells"]:
        r = read_cell(spec, X, cam, cfg["flat0_az"])
        if r is None:
            print(f"  {spec['id']}: too few points, left out")
            continue
        c = dict(spec, **r)
        c["sigma"] = float(np.hypot(r["spread"] / 2, cfg["sigma_sys_m"]))
        if "doubt" in spec:
            c["sigma"] *= 2
        cells.append(c)
    saved = json.loads(Path(cfg["posts"]).read_text())["posts"]
    posts = []
    for i, name in enumerate(cfg["post_use"]):
        q = saved[name]                                          # posts.py works in v4: into the model's coordinates
        p = model_from_v4([q["centre"][0], q["centre"][1], q["at_z"]])
        posts.append(dict(id=name, corner=int(name[1:]), xy=p[:2], z=float(p[2]),
                          sigma=np.hypot(K * np.array(q["sigma_cm"], float) / 100, 0.015)))

    upright = cfg["upright_xy"]
    fits = dict(free=solve(cells, posts, cfg), centred_on_upright=solve(cells, posts, cfg, hold=upright),
                centred_on_v4_origin=solve(cells, posts, cfg, hold=V4_ORIGIN))
    checks = dict(tilted_body=solve(cells, posts, cfg, tilt=True), tilted_body_no_doubtful=solve(cells, posts, cfg, tilt=True, use=lambda c: "doubt" not in c),
                  no_doubtful=solve(cells, posts, cfg, use=lambda c: "doubt" not in c),
                  inner_faces_only_walk_B=solve(cells, posts, cfg, use=lambda c: c["face"] == "inner"),
                  no_posts=solve(cells, posts, cfg, use_posts=False),
                  posts_off_and_no_doubtful=solve(cells, posts, cfg, use=lambda c: "doubt" not in c, use_posts=False))
    for flat in sorted({c["flat"] for c in cells}):
        checks[f"without_{FLATS[flat]}"] = solve(cells, posts, cfg, use=lambda c, f=flat: c["flat"] != f)
    result = dict(patches=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()} for c in cells],
                  posts=[dict(id=q["id"], xy=q["xy"].round(3).tolist(), z=round(q["z"], 3), sigma=q["sigma"].round(3).tolist()) for q in posts],
                  fits={n: summary(f, upright) for n, f in fits.items()}, checks={n: summary(f, upright) for n, f in checks.items()})
    for other in cfg.get("other_readings", []):
        z = np.mean(other["z"])
        result.setdefault("other_readings", []).append(dict(
            other, predicted_free=round(float(model_d(fits["free"]["p"], cfg["flat0_az"] + 45 * other["flat"], z, 0.0, False, cfg["z_ref"])), 3),
            predicted_centred=round(float(model_d(fits["centred_on_upright"]["p"], cfg["flat0_az"] + 45 * other["flat"], z, 0.0, False, cfg["z_ref"])), 3)))
    (out / "walls.json").write_text(json.dumps(result, indent=1) + "\n")
    patches_picture(cells, X, cam, cfg, out / "walls-patches.png")
    fit_picture(cells, fits["free"], fits["centred_on_upright"], cfg, out / "walls-fit.png")

    f = result["fits"]["free"]
    md = ["# The body as one leaning octagon (model coordinates: the upright at x = y = 0)", "",
          f"Centre free: ({f['centre'][0]}, {f['centre'][1]}) +- ({f['centre_sd'][0]}, {f['centre_sd'][1]}); from the upright "
          f"({f['from_upright'][0]}, {f['from_upright'][1]}). Inner face flat R {f['inner_flat_R']} +- {f['inner_flat_R_sd']} at z {cfg['z_ref']}, "
          f"lean {f['lean_flat_cm_per_m']} +- {f['lean_flat_sd']} cm/m on the faces, post corner r {f['post_corner_r']} +- {f['post_corner_r_sd']}, "
          f"boards {f['thickness_cm']} +- {f['thickness_sd']} cm, turn {f['turn_deg']} +- {f['turn_sd']} deg off flat 0 at {cfg['flat0_az']}.", "",
          "| patch | face read | height | s along it | reading | free fit residual | centred on the upright | centred on v4's origin |",
          "|---|---|---|---|---|---|---|---|"]
    for c in cells:
        md.append(f"| {c['id']}{' (in doubt)' if 'doubt' in c else ''} | {FLATS[c['flat']]} {c['face']} | {c['z_mid']:.2f} | {c['s_mid']:+.2f} | {c['d']:.3f} | "
                  f"{f['residual_cm'][c['id']]:+.1f} cm | {result['fits']['centred_on_upright']['residual_cm'][c['id']]:+.1f} | "
                  f"{result['fits']['centred_on_v4_origin']['residual_cm'][c['id']]:+.1f} |")
    md += ["", "| fit | centre x, y | R | lean cm/m | chi2/dof | wall rms (sigmas) |", "|---|---|---|---|---|---|"]
    for name, s in list(result["fits"].items()) + list(result["checks"].items()):
        md.append(f"| {name.replace('_', ' ')} | {s['centre'][0]}, {s['centre'][1]} | {s['inner_flat_R']} | {s['lean_flat_cm_per_m']} | {s['chi2_per_dof']} | {s['wall_rms_sigmas']} |")
    for name in ("tilted_body", "tilted_body_no_doubtful"):
        s = result["checks"][name]
        md += ["", f"{name.replace('_', ' ')}: centre moves ({s['tilt_cm_per_m'][0]} +- {s['tilt_sd'][0]}, {s['tilt_cm_per_m'][1]} +- {s['tilt_sd'][1]}) cm per metre up (x, y)."]
    for o in result.get("other_readings", []):
        md += ["", f"Check, {o['id']}: read {o['d']} at z {o['z']}; free fit says {o['predicted_free']}, centred {o['predicted_centred']}."]
    shell = shell_definition(result["fits"]["centred_on_upright"], result["fits"]["free"], cfg)
    (out / "shell.json").write_text(json.dumps(shell, indent=1) + "\n")
    md = shell_text(shell) + md
    (out / "walls.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
