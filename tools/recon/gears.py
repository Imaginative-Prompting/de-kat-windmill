"""The stone gearing on the drive floor, measured from IMG_2052, in TRUE metres: the upright's and the two stone
spindles' axes, each stone wheel's face and cogs, which wheels turn, and so which pair is in gear.

  gears.py --picks tools/recon/picks/2052-gears.json --out review/recon/gears

Reads the true-metre copy (local/recon/2052-door-drive/v4-true) and the two walk workspaces. Writes gears.json and
gears.png (the fitted circles on the frames: look at it). About a minute, CPU only.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from fit import cams_world
from plyio import read_ply

ROOT = Path("local/recon/2052-door-drive")
FPS = 200 / 9                          # IMG_2052's frame rate
LANTERN_Z = (7.45, 7.83)               # its two discs, from where the silhouette rays pass the axis
COGS_ON_RECORD = 80                    # spec/drive.json, both stone wheels


def load_cams():
    out = {}
    for walk in "AB":
        cams = cams_world(ROOT / walk / "ws", ROOT / "v4-true" / f"world-{walk}.json")
        out[walk] = {int(c["name"][1:7]): c for c in cams}
    return out


def image(walk, frame):
    path = ROOT / walk / "ws" / "images" / f"f{frame:06d}.jpg"
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"{path}: not a keyframe of walk {walk}")
    return img


def ray(cam, px):
    fx, fy, cx, cy = cam["K"]
    return cam["R"].T @ np.array([(px[0] - cx) / fx, (px[1] - cy) / fy, 1.0])


def project(cam, X):
    fx, fy, cx, cy = cam["K"]
    Y = (np.atleast_2d(X) - cam["C"]) @ cam["R"].T
    z = np.where(Y[:, 2] > 0.2, Y[:, 2], np.nan)
    return np.stack([fx * Y[:, 0] / z + cx, fy * Y[:, 1] / z + cy], 1)


def bearing(v):
    return float(np.degrees(np.arctan2(v[0], v[1])) % 360)


# ---------------------------------------------------------------- the upright and its lantern

def upright_ring(X, conf, guess, z0=6.9, z1=7.2):
    """A circle through the dense points on the shaft's round part just under the lantern."""
    guess = np.array(guess)
    r0 = np.hypot(*(X[:, :2] - guess).T)
    Q = X[(X[:, 2] >= z0) & (X[:, 2] < z1) & (r0 > 0.40) & (r0 < 0.60) & (conf >= 0.4)][:, :2]
    rng = np.random.default_rng(2)
    if len(Q) > 20000:
        Q = Q[rng.choice(len(Q), 20000, replace=False)]
    best = None
    for _ in range(400):
        s = Q[rng.choice(len(Q), 3, replace=False)]
        try:
            sol = np.linalg.solve(np.c_[2 * s, np.ones(3)], (s ** 2).sum(1))
        except np.linalg.LinAlgError:
            continue
        c = sol[:2]
        R = np.sqrt(max(sol[2] + c @ c, 0))
        if not (0.40 < R < 0.56) or np.linalg.norm(c - guess) > 0.15:
            continue
        n = int((np.abs(np.hypot(*(Q - c).T) - R) < 0.012).sum())
        if best is None or n > best[0]:
            best = (n, c, R)
    p = np.r_[best[1], best[2]]
    res = lambda q: np.hypot(*(Q - q[:2]).T) - q[2]
    for f_scale in (0.01, 0.006, 0.004):
        m = np.abs(res(p)) < 3 * f_scale
        p = least_squares(lambda q: res(q)[m], p, loss="cauchy", f_scale=f_scale).x
    inl = np.abs(res(p)) < 0.012
    az = np.degrees(np.arctan2(Q[inl, 0] - p[0], Q[inl, 1] - p[1])) % 360
    return dict(centre=p[:2].round(3).tolist(), radius=round(float(p[2]), 3), points=int(inl.sum()),
                azimuth_covered=int(len(np.unique((az // 10).astype(int))) * 10))


def lantern(cams, silhouettes, guess):
    """Each silhouette pixel's ray is tangent to a vertical cylinder about the axis."""
    def dist(axis, ob, px):
        cam = cams[ob["walk"]][ob["frame"]]
        d = ray(cam, px)
        h = d[:2] / np.linalg.norm(d[:2])
        rel = axis - cam["C"][:2]
        return float(h[0] * rel[1] - h[1] * rel[0])

    def res(p, pts):
        return np.array([dist(p[:2], ob, px) - ob["side"] * p[2] for ob, px in zip(silhouettes, pts)]) * 1000

    pts = [np.array(o["px"], float) for o in silhouettes]
    x0 = [guess[0], guess[1], 0.4]
    p = least_squares(res, x0, args=(pts,)).x
    rng = np.random.default_rng(6)
    boot = np.array([least_squares(res, x0, args=([q + rng.normal(0, 2.0, 2) for q in pts],)).x for _ in range(200)])
    return dict(centre=p[:2].round(3).tolist(), radius=round(float(p[2]), 3),
                sigma_cm=(100 * boot.std(0)).round(1).tolist(), misfit_mm=np.abs(res(p, pts)).max().round(1).item())


# ---------------------------------------------------------------- the two stone spindles

def rect_dist(p, Q):
    cx, cy, th, a, b = p
    c, s = np.cos(th), np.sin(th)
    u = (Q[:, 0] - cx) * c + (Q[:, 1] - cy) * s
    v = -(Q[:, 0] - cx) * s + (Q[:, 1] - cy) * c
    du, dv = np.abs(u) - a, np.abs(v) - b
    return np.hypot(np.maximum(du, 0), np.maximum(dv, 0)) + np.minimum(np.maximum(du, dv), 0)


def north_spindle(X, conf, guess):
    """The square spindle's four faces in height slices of the cloud; a slice counts when all four sides agree."""
    base = (conf >= 0.4) & (np.abs(X[:, 0] - guess[0]) < 0.33) & (np.abs(X[:, 1] - guess[1]) < 0.33)
    slices = []
    for z0 in (5.95, 6.15, 6.35, 6.55, 6.75):
        Q = X[base & (X[:, 2] >= z0) & (X[:, 2] < z0 + 0.2)][:, :2]
        if len(Q) < 500:
            continue
        p = np.array([guess[0], guess[1], np.radians(11), 0.195, 0.195])
        for f_scale in (0.03, 0.012, 0.006, 0.004):
            m = np.abs(rect_dist(p, Q)) < max(3 * f_scale, 0.015)
            p = least_squares(rect_dist, p, args=(Q[m],), loss="cauchy", f_scale=f_scale).x
        d = rect_dist(p, Q)
        near = np.abs(d) < 0.012
        sides = 2 * p[3:5]
        good = bool(np.all((sides > 0.36) & (sides < 0.42)) and abs(sides[0] - sides[1]) < 0.03)
        slices.append(dict(z=round(z0 + 0.1, 2), centre=p[:2].round(4).tolist(), sides=sides.round(3).tolist(),
                           points=int(near.sum()), rms_mm=round(float(1000 * np.sqrt(np.mean(d[near] ** 2))), 1),
                           four_faces=good))
    used = [s for s in slices if s["four_faces"]]
    if len(used) < 2:
        raise SystemExit("north spindle: fewer than two slices with four faces")
    Z = np.array([s["z"] for s in used])
    P = np.array([s["centre"] for s in used])
    line = [np.polyfit(Z, P[:, k], 1) for k in (0, 1)]
    at = lambda z: [round(float(np.polyval(line[k], z)), 3) for k in (0, 1)]
    lean = [float(line[k][0]) for k in (0, 1)]
    return dict(slices=slices, at_6_5=at(6.5), at_wheel_from_slices=at(7.55),
                lean_of_slices_cm_per_m=round(100 * float(np.hypot(*lean)), 1), lean_toward=round(bearing(lean)))


def north_axis(north, face):
    """The slices span only 0.6 m; the wheel stands square on its spindle, so its face's tilt is the second reading of
    the lean. The axis is carried from z 6.5 with the mean of the two."""
    toward = np.radians(north["lean_toward"])
    from_slices = north["lean_of_slices_cm_per_m"] / 100 * np.array([np.sin(toward), np.cos(toward)])
    away = np.radians(face["uphill"] + 180)
    from_face = np.tan(np.radians(face["tilt_deg"])) * np.array([np.sin(away), np.cos(away)])
    lean = (from_slices + from_face) / 2
    at = lambda z: (np.array(north["at_6_5"]) + lean * (z - 6.5)).round(3).tolist()
    north.update(lean_of_wheel_face_cm_per_m=round(100 * float(np.linalg.norm(from_face)), 1),
                 lean_cm_per_m=round(100 * float(np.linalg.norm(lean)), 1), at_wheel=at(7.55), at_floor1=at(5.22))


def south_spindle(cams, start):
    """The yellow wrap on the south spindle: the camera and the blob's mid-line give a vertical plane per view."""
    start = np.array(start)
    lines = []
    for walk in "AB":
        for frame, cam in sorted(cams[walk].items()):
            fx, fy, cx, cy = cam["K"]
            Y = cam["R"] @ (start - cam["C"])
            if Y[2] < 0.6:
                continue
            u, v = fx * Y[0] / Y[2] + cx, fy * Y[1] / Y[2] + cy
            if not (60 < u < cam["w"] - 60 and 60 < v < cam["h"] - 60):
                continue
            half = int(np.clip(0.45 * fx / Y[2], 40, 220))
            x0, y0 = max(0, int(u) - half), max(0, int(v) - half)
            crop = image(walk, frame)[y0:int(v) + half, x0:int(u) + half]
            mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (17, 125, 100), (33, 255, 255))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
            cand = [(np.hypot(cen[i][0] + x0 - u, cen[i][1] + y0 - v), i) for i in range(1, n)
                    if st[i, cv2.CC_STAT_AREA] > max(150, (0.18 * fx / Y[2]) ** 2)]
            if not cand:
                continue
            dist, i = min(cand)
            left, top, w, h = st[i, :4]
            if dist > 0.25 * fx / Y[2] or left <= 1 or left + w >= crop.shape[1] - 1 or top <= 1 or top + h >= crop.shape[0] - 1:
                continue
            width = w * Y[2] / fx
            if not (0.22 < width < 0.75) or not (0.5 < h / w < 1.6):
                continue
            mids, rows = [], []
            for r in range(top + h // 5, top + 4 * h // 5):
                cols = np.where(lab[r] == i)[0]
                if len(cols) > 0.5 * w:
                    mids.append(0.5 * (cols.min() + cols.max()))
                    rows.append(r)
            if len(mids) < 8:
                continue
            d = ray(cam, (np.median(mids) + x0, np.median(rows) + y0))
            s = np.linalg.norm(start[:2] - cam["C"][:2]) / np.linalg.norm(d[:2])
            lines.append((walk, frame, cam["C"][:2].copy(), d[:2] / np.linalg.norm(d[:2]), cam["C"][2] + s * d[2], width))
    # keep the views that see the whole wrap, per walk (a half-hidden one pulls the mid-line)
    full = {w: np.percentile([ln[5] for ln in lines if ln[0] == w], 75) for w in "AB" if any(ln[0] == w for ln in lines)}
    lines = [ln for ln in lines if 0.88 * full[ln[0]] <= ln[5] <= 1.15 * full[ln[0]]]

    def intersect(sel):
        A = np.array([[-ln[3][1], ln[3][0]] for ln in sel])
        b = np.array([a @ ln[2] for a, ln in zip(A, sel)])
        w = np.array([1.0 / np.linalg.norm(start[:2] - ln[2]) for ln in sel])
        p = start[:2].copy()
        for _ in range(10):
            rw = w / np.maximum(1, np.abs((A @ p - b) * w) / 0.008)
            p = np.linalg.lstsq(A * rw[:, None], b * rw, rcond=None)[0]
        return p, A @ p - b

    p, e = intersect(lines)
    rng = np.random.default_rng(4)
    boot = np.array([intersect([lines[i] for i in rng.integers(0, len(lines), len(lines))])[0] for _ in range(100)])
    return dict(centre=p.round(3).tolist(), z=round(float(np.median([ln[4] for ln in lines])), 2),
                views=len(lines), sigma_cm=(100 * boot.std(0)).round(1).tolist(),
                misfit_cm_median=round(float(100 * np.median(np.abs(e))), 1),
                frames={w: [min(f), max(f)] for w in "AB" if (f := [ln[1] for ln in lines if ln[0] == w])})


# ---------------------------------------------------------------- the stone wheels

def north_face(X, conf, axis):
    """The north wheel's top face (a tilted plane through the dense points of its outer ring; inside r 1.3 the wheel
    steps down) and its outer radii about the spindle."""
    axis = np.array(axis)
    rel = X[:, :2] - axis
    r = np.hypot(rel[:, 0], rel[:, 1])
    az = np.degrees(np.arctan2(rel[:, 0], rel[:, 1])) % 360
    face = np.where((r > 1.30) & (r < 1.46) & (az > 172) & (az < 262) & (X[:, 2] > 7.55) & (X[:, 2] < 7.74) & (conf > 0.5))[0]
    # the same weight per 6 deg of azimuth, so the densest end does not set the tilt alone
    bins = ((az[face] - 172) // 6).astype(int)
    even = 1.0 / np.sqrt(np.bincount(bins)[bins])
    A = np.c_[np.ones(len(face)), rel[face]]
    w = even
    for _ in range(10):
        sol = np.linalg.lstsq(A * w[:, None], X[face, 2] * w, rcond=None)[0]
        e = X[face, 2] - A @ sol
        w = even / np.maximum(1, np.abs(e) / 0.007)
    dz = X[:, 2] - (sol[0] + rel @ sol[1:])
    band = (r > 1.05) & (r < 1.75) & (conf >= 0.4) & (X[:, 2] > 7.45) & (X[:, 2] < 7.78)

    def envelope(sel):
        az = np.degrees(np.arctan2(rel[sel, 0], rel[sel, 1])) % 360
        vals = [np.percentile(r[sel][(az >= a) & (az < a + 8)], 99) for a in np.arange(184, 252, 8.0)
                if ((az >= a) & (az < a + 8)).sum() > 300]
        return float(np.mean(vals)), float(1000 * np.std(vals)), len(vals)

    tips = envelope(band & (dz < -0.01) & (dz > -0.14))
    felloe = envelope(band & (np.abs(dz) < 0.012))
    return dict(z_at_axis=round(float(sol[0]), 3), tilt_deg=round(float(np.degrees(np.arctan(np.hypot(*sol[1:])))), 2),
                uphill=round(bearing(sol[1:])), face_points=len(face), misfit_mm=round(float(1000 * np.median(np.abs(e))), 1),
                tip_radius=round(tips[0], 3), tip_radius_sd_mm=round(tips[1], 1),
                felloe_radius=round(felloe[0], 3), felloe_radius_sd_mm=round(felloe[1], 1), azimuth_bins=tips[2])


def lattice(cams, wheel, prior_axis, prior_z, tilt_deg, uphill):
    """For each cog count: spindle position (prior), height, tip radius and the lattice phase against the picked cogs."""
    picks = {int(f): np.array(v, float) for f, v in wheel["cogs"].items()}
    frames = list(picks)
    per_frame = wheel["phase_per_frame"]
    cam = {f: cams[wheel["walk"]][f] for f in frames}
    k = np.tan(np.radians(tilt_deg))
    g = np.array([k * np.sin(np.radians(uphill)), k * np.cos(np.radians(uphill))])
    normal = np.array([-g[0], -g[1], 1.0])
    results = []
    for count in range(76, 85):
        pitch = 2 * np.pi / count

        def model(p, ks):
            cx, cy, z, R = p[:4]
            res = []
            for i, f in enumerate(frames):
                az = p[4 + (i if per_frame else 0)] + ks[i] * pitch
                X = np.stack([cx + R * np.sin(az), cy + R * np.cos(az), z + R * (g[0] * np.sin(az) + g[1] * np.cos(az))], 1)
                res.append(project(cam[f], X) - picks[f])
            return np.concatenate(res).ravel() / 2.5

        def assign(p):
            ks = []
            for i, f in enumerate(frames):
                out = []
                for a in picks[f]:
                    d = ray(cam[f], a)
                    s = (p[2] - normal @ (cam[f]["C"] - np.array([p[0], p[1], 0.0]))) / (normal @ d)
                    Q = cam[f]["C"] + s * d
                    az = np.arctan2(Q[0] - p[0], Q[1] - p[1])
                    out.append(np.round(((az - p[4 + (i if per_frame else 0)] + np.pi) % (2 * np.pi) - np.pi) / pitch))
                ks.append(np.array(out))
            return ks

        def cost(p, ks):
            prior = np.array([(p[0] - prior_axis[0]) / 0.025, (p[1] - prior_axis[1]) / 0.025, (p[2] - prior_z) / 0.04])
            return np.concatenate([model(p, ks), prior])

        best = None
        for start in np.linspace(0, 1, 5, endpoint=False):
            p = np.r_[prior_axis, prior_z, 1.59, np.full(len(frames) if per_frame else 1, start * pitch)]
            for _ in range(8):
                sol = least_squares(cost, p, args=(assign(p),), loss="cauchy", f_scale=1.0)
                if np.allclose(sol.x, p, atol=1e-5):
                    break
                p = sol.x
            c = float(np.sum(np.log1p(cost(sol.x, assign(sol.x)) ** 2)))
            if best is None or c < best[0]:
                rms = float(np.sqrt(2 * np.mean((model(sol.x, assign(sol.x)) * 2.5) ** 2)))
                best = (c, sol.x, rms)
        c, p, rms = best
        results.append(dict(cogs=count, cost=round(c, 1), rms_px=round(rms, 1), axis=p[:2].round(3).tolist(),
                            z=round(float(p[2]), 3), tip_radius=round(float(p[3]), 3)))
    results.sort(key=lambda r: r["cost"])
    return results


def turn_vote(cams, walk, a, b, axis, zlo, zhi, features):
    """Which turn about the axis explains the most feature matches from frame a to frame b? A match may lie at any
    depth of its ray inside the wheel's drum. Static things vote for 0; positive = clockwise seen from above."""
    ka, da = features(walk, a)
    kb, db = features(walk, b)
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [x for x, y in (p for p in pairs if len(p) == 2) if x.distance < 0.85 * y.distance]
    pa = np.array([ka[x.queryIdx].pt for x in good])
    pb = np.array([kb[x.trainIdx].pt for x in good])
    ca, cb = cams[walk][a], cams[walk][b]
    fx, fy, cx, cy = ca["K"]
    d = np.c_[(pa[:, 0] - cx) / fx, (pa[:, 1] - cy) / fy, np.ones(len(pa))] @ ca["R"]
    with np.errstate(divide="ignore", invalid="ignore"):
        s0 = (zlo - ca["C"][2]) / d[:, 2]
        s1 = (zhi - ca["C"][2]) / d[:, 2]
    lo, hi = np.maximum(np.minimum(s0, s1), 0.3), np.maximum(s0, s1)
    keep = np.isfinite(lo) & np.isfinite(hi) & (hi > lo) & (hi - lo < 6)
    S = lo[keep][:, None] + (hi[keep] - lo[keep])[:, None] * np.linspace(0, 1, 40)[None]
    P = ca["C"] + S[..., None] * d[keep][:, None, :]
    rel = P[..., :2] - axis
    r = np.hypot(rel[..., 0], rel[..., 1])
    inside = (r < 1.66) & (r > 0.25)
    sel = inside.any(1)
    P, rel, inside, q = P[sel], rel[sel], inside[sel], pb[keep][sel]
    theta = np.arange(-8, 8.01, 0.25)
    fx, fy, cx, cy = cb["K"]
    err = np.full((len(P), len(theta)), np.inf)
    for k, th in enumerate(np.radians(theta)):
        c, s = np.cos(th), np.sin(th)
        Q = np.stack([axis[0] + rel[..., 0] * c + rel[..., 1] * s, axis[1] - rel[..., 0] * s + rel[..., 1] * c, P[..., 2]], -1) - cb["C"]
        Qc = Q @ cb["R"].T
        uv = np.stack([fx * Qc[..., 0] / Qc[..., 2] + cx, fy * Qc[..., 1] / Qc[..., 2] + cy], -1)
        A, B = uv[:, :-1], uv[:, 1:]
        AB, AQ = B - A, q[:, None, :] - A
        t = np.clip((AQ * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-9), 0, 1)
        dist = np.linalg.norm(AQ - t[..., None] * AB, axis=-1)
        err[:, k] = np.where(inside[:, :-1] & inside[:, 1:], dist, np.inf).min(1)
    ok = err < 1.5
    explained = ok.sum(1)
    w = np.where((explained > 0) & (explained < 40), 1.0 / np.sqrt(np.maximum(explained, 1)), 0.0)
    score = (ok * w[:, None]).sum(0)
    peaks = []
    for k in np.argsort(score)[::-1]:
        if all(abs(theta[k] - p["deg"]) > 1.2 for p in peaks):
            peaks.append(dict(deg=float(theta[k]), score=round(float(score[k]), 1), matches=int(ok[w > 0, k].sum())))
        if len(peaks) == 3:
            break
    dt = (b - a) / FPS
    return dict(walk=walk, frames=[a, b], seconds=round(dt, 3), peaks=peaks,
                score_still=round(float(score[np.argmin(np.abs(theta))]), 1))


def turning(cams, pairs, axis, band):
    cache = {}
    sift = cv2.SIFT_create(nfeatures=30000, contrastThreshold=0.003, edgeThreshold=30)
    clahe = cv2.createCLAHE(clipLimit=3.0)

    def features(walk, f):
        if (walk, f) not in cache:
            cache[walk, f] = sift.detectAndCompute(clahe.apply(cv2.cvtColor(image(walk, f), cv2.COLOR_BGR2GRAY)), None)
        return cache[walk, f]

    return [turn_vote(cams, walk, a, b, np.array(axis), band[0], band[1], features) for walk, ab in pairs.items() for a, b in ab]


def figure(cams, frames, upright, lantern_r, wheels, out):
    t = np.linspace(0, 2 * np.pi, 1500)
    tiles = []
    for which, walk, f in frames:
        cam = cams[walk][f]
        img = image(walk, f)

        def circle(c, r, z, colour, tilt=(0.0, 0.0)):
            k = np.tan(np.radians(tilt[0]))
            u = np.radians(tilt[1])
            X = np.stack([c[0] + r * np.sin(t), c[1] + r * np.cos(t),
                          z + k * r * (np.sin(t) * np.sin(u) + np.cos(t) * np.cos(u))], 1)
            uv = project(cam, X)
            for a, b in zip(uv, uv[1:]):
                if np.isfinite(a).all() and np.isfinite(b).all() and np.linalg.norm(a - b) < 40:
                    cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), colour, 2, cv2.LINE_AA)

        for z in LANTERN_Z:
            circle(upright, lantern_r, z, (233, 180, 86))
        circle(wheels["north"]["axis"], wheels["north"]["tip_radius"], wheels["north"]["z"], (0, 159, 230), wheels["north"]["tilt"])
        circle(wheels["south"]["axis"], wheels["south"]["tip_radius"], wheels["south"]["z"], (66, 228, 240))
        axis = np.array(wheels[which]["axis"])
        u = (axis - upright) / np.linalg.norm(axis - upright)
        p = project(cam, np.r_[upright + 0.4 * u, wheels[which]["z"]])[0].astype(int)
        x0 = int(np.clip(p[0] - 320, 0, cam["w"] - 640))
        y0 = int(np.clip(p[1] - 220, 0, cam["h"] - 440))
        c = cv2.resize(img[y0:y0 + 440, x0:x0 + 640], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        cv2.putText(c, f"{which} meshing point, {walk} f{f}: lantern discs (sky blue), north tips (orange), south tips (yellow)",
                    (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        tiles.append(c)
    cv2.imwrite(str(out), np.concatenate(tiles, 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    picks = json.loads(Path(a.picks).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = load_cams()
    d = read_ply(ROOT / "v4-true" / "points.ply")
    X = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    conf = d["confidence"]

    ring = upright_ring(X, conf, picks["upright_guess"])
    lant = lantern(cams, picks["lantern_silhouettes"], picks["upright_guess"])
    upright = np.mean([ring["centre"], lant["centre"]], 0)
    north = north_spindle(X, conf, picks["north_spindle_guess"])
    south = south_spindle(cams, picks["south_wrap_start"])
    face = north_face(X, conf, north["at_wheel_from_slices"])
    north_axis(north, face)
    lat = {
        "north": lattice(cams, picks["wheels"]["north"], np.array(north["at_wheel"]), face["z_at_axis"] - 0.02,
                         face["tilt_deg"], face["uphill"]),
        "south": lattice(cams, picks["wheels"]["south"], np.array(south["centre"]), 7.70, 0.0, 0.0),
    }
    best = {w: lat[w][0] for w in lat}
    on_record = {w: next(r for r in lat[w] if r["cogs"] == COGS_ON_RECORD) for w in lat}
    dist = {"north_at_6_5": np.array(north["at_6_5"]) - upright, "north_at_wheel": np.array(north["at_wheel"]) - upright,
            "south": np.array(south["centre"]) - upright}
    spacing = {k: dict(m=round(float(np.linalg.norm(v)), 3), bearing=round(bearing(v), 1)) for k, v in dist.items()}
    gap = spacing["north_at_wheel"]["m"] - face["tip_radius"] - lant["radius"]
    turns = {
        "north": turning(cams, picks["turn_pairs"], north["at_wheel"], (7.32, 7.66)),
        "south": turning(cams, picks["turn_pairs"], south["centre"], (7.45, 7.76)),
    }
    figure(cams, picks["figure_frames"], upright, lant["radius"],
           {"north": dict(axis=north["at_wheel"], tip_radius=face["tip_radius"], z=face["z_at_axis"],
                          tilt=(face["tilt_deg"], face["uphill"])),
            "south": dict(axis=south["centre"], tip_radius=face["tip_radius"], z=on_record["south"]["z"])},
           out / "gears.png")
    result = dict(units="TRUE metres", upright=dict(axis=upright.round(3).tolist(), ring=ring, lantern=lant),
                  spindle_north=north, spindle_south=south, from_the_upright=spacing, north_wheel_face=face,
                  cog_fits=lat, north_cog_tips_clear_of_lantern_m=round(float(gap), 3), turning=turns)
    (out / "gears.json").write_text(json.dumps(result, indent=1))

    print(f"upright      ({upright[0]:+.3f}, {upright[1]:+.3f})  ring {ring['centre']} R {ring['radius']} ({ring['azimuth_covered']} deg),"
          f" lantern {lant['centre']} r {lant['radius']} +-{lant['sigma_cm']} cm")
    print(f"spindle-n    at 6.5 {north['at_6_5']}, at wheel {north['at_wheel']}, at floor-1 {north['at_floor1']}; leans {north['lean_cm_per_m']} cm/m toward {north['lean_toward']}"
          f" (slices {[s['z'] for s in north['slices'] if s['four_faces']]} {north['lean_of_slices_cm_per_m']}, wheel face {north['lean_of_wheel_face_cm_per_m']})")
    print(f"spindle-s    {south['centre']} at z {south['z']}; {south['views']} views {south['frames']}, +-{south['sigma_cm']} cm")
    print("from upright " + "; ".join(f"{k} {v['m']} m at bearing {v['bearing']}" for k, v in spacing.items()))
    print(f"north wheel  face z {face['z_at_axis']} tilted {face['tilt_deg']} deg up toward {face['uphill']}; cog tips r {face['tip_radius']}"
          f" (sd {face['tip_radius_sd_mm']} mm), felloe r {face['felloe_radius']}; tips clear of the lantern by {100 * gap:.1f} cm")
    for w in lat:
        print(f"cogs {w:7s} best {best[w]['cogs']} (cost {best[w]['cost']}, r {best[w]['tip_radius']}); {COGS_ON_RECORD} on record: cost {on_record[w]['cost']},"
              f" rms {on_record[w]['rms_px']} px, r {on_record[w]['tip_radius']}, z {on_record[w]['z']}")
    for w, rows in turns.items():
        for r in rows:
            print(f"turn {w:6s} {r['walk']} f{r['frames'][0]}-{r['frames'][1]} ({r['seconds']} s): "
                  + ", ".join(f"{p['deg']:+.2f} deg ({p['matches']})" for p in r["peaks"]))
    print(f"{out / 'gears.json'}\n{out / 'gears.png'}")


if __name__ == "__main__":
    main()
