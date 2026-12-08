#!/usr/bin/env python
"""Taper of the body under the stage, from our own stills, and what it says about walk 2 (IMG_2053).

Scale-free.  For each still:
  1. fit the picked reference lines to sub-pixel: true verticals, and horizontals grouped by direction
     (a wall's weatherboards can be given as a patch: its board lines are found and tracked);
  2. solve the camera's pitch and roll (focal length from EXIF), one unknown azimuth per horizontal group,
     with a loose pitch prior from where the stage deck sits in the picture;
  3. turn each picked corner edge of the body into an inward lean (cm per metre of height):
     lean = (n . up) / (n . outward), n = the plane through the camera and the edge.

Then: the ground floor's octagon = floor 1's (true metres) plus the lean times the height between them, and walk 2's
three unboxed corner posts are fitted to that octagon (scale, turn, shift) to read walk 2's scale.

  OMP_NUM_THREADS=1 tools/recon/taper.py --picks tools/recon/picks/outside-taper.json --out review/recon/taper
The ground-floor step assumes one straight corner from the stage down to the ground (the stills see it down to about
4 m); walk 2's own posts, lean left free, are the check on that.  Writes taper.json, taper.md and one overlay per still.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Okabe-Ito, as BGR
ORANGE, SKY, GREEN, PURPLE, YELLOW = (0, 159, 230), (233, 180, 86), (115, 158, 0), (167, 121, 204), (66, 228, 240)


# ------------------------------------------------------------------ sub-pixel lines

def fit_line(gray, kind, p0, p1, half):
    """x = x_mid + slope * (y - y_mid) along a near-vertical feature.  kind: rise / fall (an edge going dark->light or
    light->dark, left to right), ridge / valley (a bright or dark thin line).  Pass gray.T and (y, x) pairs for a
    near-horizontal one."""
    (x0, y0), (x1, y1) = p0, p1
    xs, ys = [], []
    for y in range(int(min(y0, y1)), int(max(y0, y1)) + 1):
        xp = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
        xi = int(round(xp))
        win = gray[y, xi - half - 3:xi + half + 4]
        if len(win) < 2 * half + 7:
            continue
        g = np.gradient(win) if kind in ("rise", "fall") else win.copy()
        if kind in ("fall", "valley"):
            g = -g
        k = int(np.argmax(g[3:-3])) + 3
        if k <= 3 or k >= len(g) - 4:
            continue                                    # the extreme sits on the window's edge: not a peak
        a, b, c = g[k - 1], g[k], g[k + 1]
        den = a - 2 * b + c
        if kind in ("rise", "fall") and b < 2.0:
            continue                                    # no edge here
        ys.append(y)
        xs.append(xi - half - 3 + k + (0.0 if den == 0 else 0.5 * (a - c) / den))
    if len(ys) < 12:
        raise SystemExit(f"line {kind} {p0} -> {p1}: only {len(ys)} points")
    xs, ys = np.array(xs, float), np.array(ys, float)
    w = np.ones_like(ys)
    A = np.stack([np.ones_like(ys), ys - ys.mean()], 1)
    for _ in range(30):
        coef = np.linalg.lstsq(A * w[:, None], xs * w, rcond=None)[0]
        res = xs - A @ coef
        s = max(1.4826 * np.median(np.abs(res)), 0.15)
        w = np.where(np.abs(res) < 1.5 * s, 1.0, np.sqrt(1.5 * s / np.maximum(np.abs(res), 1e-9)))
    keep = np.abs(res) < 3 * s
    rms = float(np.sqrt((res[keep] ** 2).mean()))
    sy = float(((ys[keep] - ys[keep].mean()) ** 2).sum())
    return dict(slope=float(coef[1]), x_mid=float(coef[0]), y_mid=float(ys.mean()), n=int(keep.sum()), rms=rms,
                slope_sd=rms / np.sqrt(sy), xs=xs, ys=ys, keep=keep)


def board_lines(gray, box):
    """The dark joints between a wall's weatherboards inside box = [x0, x1, y0, y1]: their common slope by shearing,
    then each one fitted on its own."""
    x0, x1, y0, y1 = box
    patch = gray[y0 - 60:y1 + 60, x0:x1].astype(np.float32)
    best = None
    for s in np.arange(-0.15, 0.1501, 0.001):
        M = np.float32([[1, 0, 0], [-s, 1, s * (x1 - x0) / 2]])
        sh = cv2.warpAffine(patch, M, (patch.shape[1], patch.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        prof = np.median(sh[60:-60], axis=1).astype(np.float32)
        hp = prof - cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), 12).ravel()
        v = float((hp ** 2).sum())
        if best is None or v > best[0]:
            best = (v, s, hp)
    _, s, hp = best
    out = []
    for i in range(2, len(hp) - 2):
        if hp[i] != hp[i - 2:i + 3].min() or hp[i] >= -1.5:
            continue
        ym, xm = y0 + i, (x0 + x1) / 2
        try:
            r = fit_line(gray.T, "valley", (ym + s * (x0 - xm), x0), (ym + s * (x1 - xm), x1 - 1), 3)
        except SystemExit:
            continue
        if r["n"] > 0.6 * (x1 - x0) and r["rms"] < 0.8:
            out.append(r)
    if len(out) < 3:
        raise SystemExit(f"boards {box}: only {len(out)} joints found")
    return out


# ------------------------------------------------------------------ camera level

class Still:
    def __init__(self, cfg):
        self.cfg = cfg
        self.path = cfg["image"]
        self.img = cv2.imread(self.path)                 # OpenCV applies the EXIF rotation
        self.h, self.w = self.img.shape[:2]
        self.gray = cv2.GaussianBlur(cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY), (0, 0), 0.8).astype(float)
        ex = Image.open(self.path).getexif()
        f35 = float(ex.get_ifd(0x8769)[41989])
        self.f = f35 / np.hypot(36, 24) * np.hypot(self.w, self.h)       # the EXIF figure is diagonal based
        self.f35 = f35
        gps = ex.get_ifd(0x8825)
        deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        self.lat, self.lon = deg(gps[2]), deg(gps[4])

    def ray(self, x, y):
        return np.array([(x - self.w / 2) / self.f, (y - self.h / 2) / self.f, 1.0])

    def normal(self, x_mid, y_mid, slope, vertical, half=100.0):
        if vertical:
            a, b = (x_mid - slope * half, y_mid - half), (x_mid + slope * half, y_mid + half)
        else:
            a, b = (x_mid - half, y_mid - slope * half), (x_mid + half, y_mid + slope * half)
        n = np.cross(self.ray(*a), self.ray(*b))
        return n / np.linalg.norm(n)


def basis(theta, rho):
    """World up, level forward and level right in camera coordinates (x right, y down, z along the lens)."""
    up = np.array([-np.sin(rho) * np.cos(theta), -np.cos(rho) * np.cos(theta), np.sin(theta)])
    z = np.array([0.0, 0.0, 1.0])
    fwd = z - (z @ up) * up
    fwd /= np.linalg.norm(fwd)
    return up, fwd, np.cross(fwd, up)


def residuals(p, lines, fams, prior):
    up, fwd, right = basis(p[0], p[1])
    az = dict(zip(fams, p[2:]))
    out = []
    for ln in lines:
        d = up if ln["family"] == "V" else np.cos(az[ln["family"]]) * fwd + np.sin(az[ln["family"]]) * right
        n = ln["n"]
        scale = max(np.linalg.norm(np.cross(np.cross(n, d), n)), 0.2)       # as an angle in the picture
        out.append((n @ d) / scale / np.radians(ln["sigma"]))
    out.append((p[0] - np.radians(prior[0])) / np.radians(prior[1]))
    return np.array(out)


def solve_level(lines, prior):
    fams = sorted({ln["family"] for ln in lines if ln["family"] != "V"})
    p = np.array([np.radians(prior[0]), 0.0] + [0.0] * len(fams))
    for i, fam in enumerate(fams):                      # start each group's azimuth from a scan
        sub = [ln for ln in lines if ln["family"] == fam]
        scan = np.radians(np.arange(-90, 90, 0.5))
        cost = [np.minimum(np.abs(residuals(np.array([p[0], p[1], a]), sub, [fam], prior)[:-1]), 5).sum() for a in scan]
        p[2 + i] = scan[int(np.argmin(cost))]
    huber = 1.5
    for _ in range(80):
        r = residuals(p, lines, fams, prior)
        J = np.stack([(residuals(p + 1e-6 * e, lines, fams, prior) - r) / 1e-6 for e in np.eye(len(p))], 1)
        w = np.where(np.abs(r) < huber, 1.0, np.sqrt(huber / np.maximum(np.abs(r), 1e-9)))
        step = np.linalg.lstsq(J * w[:, None], -r * w, rcond=None)[0]
        p += step
        if np.abs(step).max() < 1e-10:
            break
    r = residuals(p, lines, fams, prior)
    J = np.stack([(residuals(p + 1e-6 * e, lines, fams, prior) - r) / 1e-6 for e in np.eye(len(p))], 1)
    w = np.where(np.abs(r) < huber, 1.0, np.sqrt(huber / np.maximum(np.abs(r), 1e-9)))
    chi = float((w ** 2 * r ** 2).sum() / max(len(r) - len(p), 1))
    cov = np.linalg.pinv((J * w[:, None]).T @ (J * w[:, None])) * max(chi, 1.0)
    return dict(theta=p[0], rho=p[1], cov=cov[:2, :2], chi=chi, azimuths={f: float(np.degrees(a)) for f, a in zip(fams, p[2:])})


def lean_of(still, edge, phi, theta, rho, slope=None):
    up, fwd, right = basis(theta, rho)
    out = np.cos(phi) * fwd + np.sin(phi) * right
    n = still.normal(edge["x_mid"], edge["y_mid"], edge["slope"] if slope is None else slope, True)
    return (n @ up) / (n @ out)


# ------------------------------------------------------------------ site

def rd_to_wgs(X, Y):
    dX, dY = (X - 155000) * 1e-5, (Y - 463000) * 1e-5
    K = {(0, 1): 3235.65389, (2, 0): -32.58297, (0, 2): -0.24750, (2, 1): -0.84978, (0, 3): -0.06550, (2, 2): -0.01709,
         (1, 0): -0.00738, (4, 0): 0.00530, (2, 3): -0.00039, (4, 1): 0.00033, (1, 1): -0.00012}
    L = {(1, 0): 5260.52916, (1, 1): 105.94684, (1, 2): 2.45656, (3, 0): -0.81885, (1, 3): 0.05594, (3, 1): -0.05607,
         (0, 1): 0.01199, (3, 2): -0.00256, (1, 4): 0.00128, (0, 2): 0.00022, (2, 0): -0.00022, (5, 0): 0.00026}
    lat = 52.15517440 + sum(v * dX ** p * dY ** q for (p, q), v in K.items()) / 3600
    lon = 5.38720621 + sum(v * dX ** p * dY ** q for (p, q), v in L.items()) / 3600
    return lat, lon


def to_mill(still, origin_rd):
    mlat, mlon = rd_to_wgs(*origin_rd)
    north = (mlat - still.lat) * 111320
    east = (mlon - still.lon) * 111320 * np.cos(np.radians(mlat))
    return float(np.degrees(np.arctan2(east, north)) % 360), float(np.hypot(east, north))


# ------------------------------------------------------------------ one still

def run_still(cfg, site, out_dir, rng):
    st = Still(cfg)
    bearing_gps, dist = to_mill(st, site["origin_rd"])
    # the optical axis' bearing: the mill's axis sits at image column axis_x
    view = bearing_gps - float(np.degrees(np.arctan((cfg["axis_x"] - st.w / 2) / st.f)))
    deck_y, deck_z, cam_z = cfg["stage_deck_y"], site["stage_deck_z"], cfg["camera_z"]
    prior = (float(np.degrees(np.arctan((deck_z - cam_z) / dist) + np.arctan((deck_y - st.h / 2) / st.f))), 0.8)

    lines, fits = [], []
    for name, kind, p0, p1, half, sigma in cfg["verticals"]:
        r = fit_line(st.gray, kind, p0, p1, half)
        lines.append(dict(name=name, family="V", n=st.normal(r["x_mid"], r["y_mid"], r["slope"], True),
                          sigma=float(np.hypot(sigma, np.degrees(r["slope_sd"])))))
        fits.append((name, "V", r, False))
    for name, kind, p0, p1, half, family, sigma in cfg["horizontals"]:
        r = fit_line(st.gray.T, kind, (p0[1], p0[0]), (p1[1], p1[0]), half)
        lines.append(dict(name=name, family=family, n=st.normal(r["y_mid"], r["x_mid"], r["slope"], False),
                          sigma=float(np.hypot(sigma, np.degrees(r["slope_sd"])))))
        fits.append((name, family, r, True))
    for name, family, box, sigma in cfg.get("boards", []):
        found = board_lines(st.gray, box)
        for r in found:                                  # a patch counts as one observation of sigma, not one per joint
            lines.append(dict(name=name, family=family, n=st.normal(r["y_mid"], r["x_mid"], r["slope"], False),
                              sigma=sigma * np.sqrt(len(found))))
            fits.append((name, family, r, True))
    level = solve_level(lines, prior)
    drop = {}
    for group in sorted({ln["family"] for ln in lines}):
        keep = [ln for ln in lines if ln["family"] != group]
        if len(keep) >= 4:
            q = solve_level(keep, prior)
            drop[group] = [round(float(np.degrees(q["theta"])), 2), round(float(np.degrees(q["rho"])), 3)]

    sd = np.sqrt(np.diag(level["cov"]))
    theta, rho = level["theta"], level["rho"]
    chol = np.linalg.cholesky(level["cov"] + 1e-15 * np.eye(2))
    edges = []
    for name, kind, p0, p1, half, bearing in cfg["corners"]:
        r = fit_line(st.gray, kind, p0, p1, half)
        phi = np.radians((bearing - view + 180) % 360 - 180)
        value = lean_of(st, r, phi, theta, rho) * 100
        draws = []
        for _ in range(4000):
            t, q = np.array([theta, rho]) + chol @ rng.standard_normal(2)
            slope = r["slope"] + rng.standard_normal() * np.hypot(r["slope_sd"], 0.004)   # 4 px/1000: board ends, edge definition
            draws.append(lean_of(st, r, phi + np.radians(rng.standard_normal() * 5.0), t, q, slope) * 100)
        heights = [float(deck_z - (y - deck_y) * dist / st.f) for y in (p0[1], p1[1])]      # read down from the stage deck
        edges.append(dict(name=name, lean_cm_per_m=round(float(value), 2), sd=round(float(np.std(draws)), 2),
                          image_slope_px_per_1000=round(r["slope"] * 1000, 1), points=r["n"], rms_px=round(r["rms"], 2),
                          corner_bearing=bearing, height_m=[round(min(heights), 1), round(max(heights), 1)]))
        fits.append((name, "corner", r, False))

    overlay(st, fits, cfg, edges, out_dir / f"taper-{Path(st.path).stem.split('_')[-1]}.png")
    return dict(image=st.path, focal_px=round(float(st.f)), distance_to_mill_m=round(dist, 1), view_bearing=round(view, 1),
                pitch_deg=round(float(np.degrees(theta)), 2), pitch_sd=round(float(np.degrees(sd[0])), 2),
                pitch_prior_deg=round(prior[0], 2), roll_deg=round(float(np.degrees(rho)), 3),
                roll_sd=round(float(np.degrees(sd[1])), 3), chi2_per_dof=round(level["chi"], 2), lines=len(lines),
                without_group=drop, edges=edges)


def overlay(st, fits, cfg, edges, path):
    img = st.img.copy()
    for name, family, r, horizontal in fits:
        colour = ORANGE if family == "corner" else (SKY if family == "V" else GREEN)
        for a, b, k in zip(r["xs"], r["ys"], r["keep"]):
            p = (int(round(b)), int(round(a))) if horizontal else (int(round(a)), int(round(b)))
            cv2.circle(img, p, 3 if family != "corner" else 0, colour if k else PURPLE, -1 if family != "corner" else 1)
    x0, y0, x1, y1 = cfg["view_box"]
    wide = img[y0:y1, x0:x1]
    wide = cv2.resize(wide, (1600, int(1600 * wide.shape[0] / wide.shape[1])), interpolation=cv2.INTER_AREA)
    cx, cy, cw, ch, s = cfg["corner_box"]
    zoom = cv2.resize(img[cy:cy + ch, cx:cx + cw], (cw * s, ch * s), interpolation=cv2.INTER_NEAREST)
    H = max(wide.shape[0], zoom.shape[0]) + 70
    sheet = np.full((H, wide.shape[1] + zoom.shape[1] + 20, 3), 24, np.uint8)
    sheet[70:70 + wide.shape[0], :wide.shape[1]] = wide
    sheet[70:70 + zoom.shape[0], wide.shape[1] + 20:] = zoom
    text = f"{Path(st.path).name}: orange = body corner edge, blue = verticals, green = horizontals"
    cv2.putText(sheet, text, (10, 28), 0, 0.8, (235, 235, 235), 2)
    text = "   ".join(f"{e['name']}: leans in {e['lean_cm_per_m']:.1f} +- {e['sd']:.1f} cm/m" for e in edges)
    cv2.putText(sheet, text, (10, 58), 0, 0.8, YELLOW, 2)
    cv2.imwrite(str(path), sheet)


# ------------------------------------------------------------------ the ground floor and walk 2

def combine(values, sds):
    w = 1 / np.array(sds) ** 2
    mean = float((w * values).sum() / w.sum())
    chi = float((w * (np.array(values) - mean) ** 2).sum() / max(len(values) - 1, 1))
    return mean, float(np.sqrt(max(chi, 1.0) / w.sum())), chi


def similarity(src, dst):
    """Complex least squares: dst - mean = z (src - mean).  Returns |z|, arg z and the residual lengths."""
    a = src[:, 0] + 1j * src[:, 1]
    b = dst[:, 0] + 1j * dst[:, 1]
    a, b = a - a.mean(), b - b.mean()
    z = (np.conj(a) * b).sum() / (np.abs(a) ** 2).sum()
    return float(np.abs(z)), float(np.degrees(np.angle(z))), np.abs(b - z * a)


def ground(cfg, lean, lean_sd, rng):
    f1, g = cfg["floor1"], cfg["ground"]
    dz = f1["z"] - g["z"]
    posts = json.loads(Path(g["posts"]).read_text())["posts"]
    ids = list(g["use"])
    walk = np.array([posts[i]["centre"] for i in ids], float)
    walk_sd = np.array([posts[i]["sigma_cm"] for i in ids], float) / 100
    bearings = np.radians([f1["bearing0"] + 45 * g["use"][i] for i in ids])

    def octagon(r):
        return np.array(f1["centre"], float) + np.stack([r * np.sin(bearings), r * np.cos(bearings)], 1)

    spread = g["lean_corner_spread"]                     # the stills see two corners, the scale uses three others
    r_g = f1["post_r"] + lean / 100 * dz
    s, turn, res = similarity(walk, octagon(r_g))
    # the same fit written as true = s * turn(walk - axis): axis = the mill axis in walk 2's coordinates (truemetres.py)
    axis = complex(*walk.mean(0)) - complex(*octagon(r_g).mean(0)) / (s * np.exp(1j * np.radians(turn)))
    draws, radii = [], []
    for _ in range(4000):
        lean_here = lean + rng.standard_normal() * np.hypot(lean_sd, spread)
        r = f1["post_r"] + rng.standard_normal() * f1["post_r_sd"] + lean_here / 100 * (dz + rng.standard_normal() * g["z_sd"])
        radii.append(r)
        target = octagon(r) * (1 + rng.standard_normal((len(ids), 1)) * g["regularity"])
        draws.append(similarity(walk + rng.standard_normal(walk.shape) * walk_sd, target)[0])
    return dict(post_centre_corner_r=round(float(r_g), 3), post_centre_corner_r_sd=round(float(np.std(radii)), 3),
                board_flat=round(float(f1["board_flat"] + lean / 100 * dz * np.cos(np.pi / 8)), 3),
                height_above_floor1_measurement_m=round(dz, 2),
                walk2_to_true=round(float(s), 3), walk2_to_true_sd=round(float(np.std(draws)), 3),
                walk2_turn_deg=round(turn, 2), walk2_axis=[round(float(axis.real), 3), round(float(axis.imag), 3)], residual_cm=[round(float(v) * 100, 1) for v in res], posts_used=ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = json.loads(Path(a.picks).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    stills = [run_still(c, cfg["site"], out, rng) for c in cfg["stills"]]
    edges = [(s["image"], e) for s in stills for e in s["edges"]]
    # edges of one still share its level: combine inside a still first, then between stills
    per_still = []
    for s in stills:
        v, sd, _ = combine([e["lean_cm_per_m"] for e in s["edges"]], [e["sd"] for e in s["edges"]])
        common = np.radians(np.hypot(0.7 * s["roll_sd"], cfg["roll_systematic_deg"])) * 100
        per_still.append((v, float(np.hypot(sd, common))))
    lean, lean_sd, chi = combine([p[0] for p in per_still], [p[1] for p in per_still])
    g = ground(cfg, lean, lean_sd, rng)
    others = cfg["other_walk2_readings"]
    free = json.loads(Path(cfg["ground"]["free_lean_posts"]).read_text())["posts"]
    walk2_leans = {k: free[k]["lean_in_cm_per_m"] for k in free}
    result = dict(stills=stills, lean_cm_per_m=round(lean, 2), lean_sd=round(lean_sd, 2), lean_chi2=round(chi, 2),
                  per_still=[[round(v, 2), round(s, 2)] for v, s in per_still], ground=g,
                  walk2_own_post_leans_cm_per_m=walk2_leans, other_walk2_readings_not_blended=others)
    (out / "taper.json").write_text(json.dumps(result, indent=1) + "\n")
    md = ["# Taper of the body under the stage, from the outside stills", "",
          "| edge | still | height above ground | image slope | lean in |", "|---|---|---|---|---|"]
    md += [f"| {e['name']} | {Path(i).name} | {e['height_m'][0]}–{e['height_m'][1]} m | {e['image_slope_px_per_1000']} px/1000 | {e['lean_cm_per_m']} ± {e['sd']} cm/m |" for i, e in edges]
    md += ["", f"Together: **{lean:.1f} ± {lean_sd:.1f} cm per metre** (chi² {chi:.1f} between stills).", "",
           f"Ground floor, true metres (floor 1 plus the lean over {g['height_above_floor1_measurement_m']} m): post-centre corner radius "
           f"**{g['post_centre_corner_r']} ± {g['post_centre_corner_r_sd']}**, board face flat {g['board_flat']}.", "",
           f"Walk 2 from its three unboxed posts against that octagon: **true = walk × {g['walk2_to_true']} ± {g['walk2_to_true_sd']}** "
           f"(residuals {g['residual_cm']} cm).", "",
           "Walk 2's own posts with the lean left free (posts.py --lean-sigma 0.08), cm per metre: "
           + ", ".join(f"{k} {v[0]} ± {v[1]}" for k, v in walk2_leans.items()) + ".", "",
           "Other readings of walk 2, listed and not blended (they do not all agree):", ""]
    md += [f"- true = walk × {o['true_per_walk']}: {o['what']}" for o in others] + [""]
    if cfg.get("dropped_walk2_readings"):
        md += ["Dropped, not evidence:", ""]
        md += [f"- true = walk × {o['true_per_walk']}: {o['what']}. Dropped: {o['why']}" for o in cfg["dropped_walk2_readings"]] + [""]
    (out / "taper.md").write_text("\n".join(md))
    for s in stills:
        print(f"{Path(s['image']).name}: pitch {s['pitch_deg']} +- {s['pitch_sd']} (prior {s['pitch_prior_deg']}), roll {s['roll_deg']} +- {s['roll_sd']} deg, "
              f"chi2 {s['chi2_per_dof']}, view bearing {s['view_bearing']}, {s['distance_to_mill_m']} m")
        print("   without a group (pitch, roll):", s["without_group"])
        for e in s["edges"]:
            print(f"   {e['name']:12s} {e['lean_cm_per_m']:+.2f} +- {e['sd']:.2f} cm/m   ({e['image_slope_px_per_1000']:+.1f} px/1000, {e['points']} pts, rms {e['rms_px']} px, z {e['height_m']})")
    print(f"lean {lean:.2f} +- {lean_sd:.2f} cm/m (chi2 {chi:.2f})")
    print("ground:", g)
    print(f"walk 2 (posts against that octagon): true = walk x {g['walk2_to_true']} +- {g['walk2_to_true_sd']}")
    print("walk-2 posts, lean left free:", walk2_leans)


if __name__ == "__main__":
    main()
