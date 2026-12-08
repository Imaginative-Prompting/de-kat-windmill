"""Measure a rectangle (a printed sheet, a sign) by fitting ONE 3D shape to its edges in many posed views.

A rectangle of known stock size is a ruler that owes nothing to the footage's own metre (an A-series sheet shows itself by
its 1.414 aspect; the sizes differ by 41 %, far more than any doubt about the metre). Paper that curls is modelled as
flat from its top edge to s0, then bent into a cylinder (lengths on the paper are preserved).

  local/venv/bin/python tools/recon/ruler.py <picks.json> --ws <workspace> --world <world.json> --points <cloud.ply> \
      --out <result.json> [--images <dir for per-view overlays>]

picks.json: {"note": ..., "rects": {name: {"frame": f, "corners": [[u, v] x 4: top-left, top-right, bottom-right,
bottom-left, pixels of the workspace image], "bright": true (the rectangle is lighter than its surround),
"channel": "gray" | "r" | "g" | "b" (e.g. "b" for a yellow sign on a white board), "curl": false, "spans": {side: [t0,
t1] clockwise along "top"/"right"/"bottom"/"left"}, "aspect": height/width to hold (e.g. 1.41421 for a portrait A-series
sheet), "skip_frames": []}}}. Edges are located in linear light (BT.709 inverted): in gamma-encoded values a blurred edge's
steepest point sits toward the dark side, which would grow bright shapes and shrink dark ones.
The picks only start the fit: the dense cloud gives the plane, then every view that sees the rectangle contributes
sub-pixel edge points (searched across each projected side) and all the numbers are solved together. Views whose edges do
not agree (median > 1 px: occluded or smeared) are dropped before the last solve. Uncertainty = bootstrap over views.

Second, shape-free measurement ("corners_triangulated"): in each view the two edge lines next to a corner are intersected,
each corner is triangulated on its own, and the sides are the distances between corners (only those seen by 6+ views).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares

from plyio import read_ply
from reproject import project, world_cameras

A_SERIES = {"A6": (0.105, 0.148), "A5": (0.148, 0.210), "A4": (0.210, 0.297), "A3": (0.297, 0.420), "A2": (0.420, 0.594)}
# parameters: top-edge centre (3), rotation vector (3), width, height along the paper, s0 (fraction of the height that
# stays flat), curvature below s0 (1/m)
SCALE = [0.02, 0.02, 0.02, 0.05, 0.05, 0.05, 0.01, 0.01, 0.2, 2.0]


def surface(p, a, b):
    """Points of the sheet at across = a (-0.5 .. 0.5 of the width) and down = b (0 .. 1 of the height)."""
    R, _ = cv2.Rodrigues(p[3:6])
    ex, ey, n = R[:, 0], R[:, 1], R[:, 2]
    w, h, s0, k = p[6], p[7], min(max(p[8], 0.0), 1.0), p[9]
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    s = b * h
    flat = np.minimum(s, s0 * h)
    bent = s - flat
    th = k * bent
    along = flat + bent * np.sinc(th / np.pi)                    # sin(th) / k
    off = bent * np.sin(th / 2) * np.sinc(th / (2 * np.pi))      # (1 - cos th) / k
    return p[:3] + (a * w)[..., None] * ex + along[..., None] * ey + off[..., None] * n


def side_points(p, side, t):
    """Points along side 0 top, 1 right, 2 bottom, 3 left, t in 0 .. 1 going clockwise."""
    t = np.asarray(t, float)
    if side == 0:
        return surface(p, t - 0.5, 0.0)
    if side == 1:
        return surface(p, 0.5, t)
    if side == 2:
        return surface(p, 0.5 - t, 1.0)
    return surface(p, -0.5, 1.0 - t)


def corners3d(p):
    return np.array([surface(p, a, b) for a, b in ((-0.5, 0), (0.5, 0), (0.5, 1), (-0.5, 1))])


def init(pick, cam, P):
    """Plane from the dense points under the picked quad, then the picked corners' rays onto it."""
    q = np.array(pick["corners"], float)
    u, v, z, ok = project(cam, P)
    inner = q.mean(0) + (q - q.mean(0)) * 0.85
    mask = np.zeros((cam["h"], cam["w"]), np.uint8)
    cv2.fillPoly(mask, [inner.astype(np.int32)], 1)
    idx = np.where(ok)[0]
    idx = idx[mask[v[idx].astype(int), u[idx].astype(int)] > 0]
    idx = idx[np.abs(z[idx] - np.percentile(z[idx], 20)) < 0.15]
    X = P[idx]
    rng = np.random.default_rng(0)
    best = (0, None, None)
    for _ in range(500):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n) + 1e-12
        k = int((np.abs((X - a) @ n) < 0.01).sum())
        if k > best[0]:
            best = (k, n, a)
    _, n, a = best
    inl = X[np.abs((X - a) @ n) < 0.012]
    c0 = inl.mean(0)
    n = np.linalg.svd(inl - c0)[2][2]
    fx, fy, cx, cy = cam["K"]
    D = np.stack([(q[:, 0] - cx) / fx, (q[:, 1] - cy) / fy, np.ones(4)], 1) @ cam["R"]
    t = ((c0 - cam["C"]) @ n) / (D @ n)
    Q = cam["C"] + D * t[:, None]
    ex = (Q[1] - Q[0] + Q[2] - Q[3]) / 2
    ey = (Q[3] - Q[0] + Q[2] - Q[1]) / 2
    w, h = np.linalg.norm(ex), np.linalg.norm(ey)
    ex /= w
    ey -= ex * (ex @ ey)
    ey /= np.linalg.norm(ey)
    R = np.stack([ex, ey, np.cross(ex, ey)], 1)
    rvec, _ = cv2.Rodrigues(R)
    return np.r_[(Q[0] + Q[1]) / 2, rvec.ravel(), w, h, 0.5, 0.0]


def usable(cam, p, min_px=900):
    Q = corners3d(p)
    u, v, z, _ = project(cam, Q)
    if not (z > 0.2).all():
        return False
    inside = (u > 4) & (u < cam["w"] - 4) & (v > 4) & (v < cam["h"] - 4)
    if inside.sum() < 2:
        return False
    n = np.cross(Q[1] - Q[0], Q[3] - Q[0])
    d = cam["C"] - Q.mean(0)
    cosv = abs(d @ n) / (np.linalg.norm(d) * np.linalg.norm(n))
    area = 0.5 * abs(np.dot(u, np.roll(v, 1)) - np.dot(v, np.roll(u, 1)))
    return bool(cosv > 0.35 and area > min_px)


def pixels(cam, X):
    u, v, _, _ = project(cam, X)
    return np.stack([u, v], 1)


def quad_side(Q, side, t):
    """Side 0 .. 3 (as side_points) of the straight-sided quad with corners Q (top-left, top-right, bottom-right,
    bottom-left)."""
    a, b = Q[side], Q[(side + 1) % 4]
    return a + np.asarray(t, float)[..., None] * (b - a)


def edges(img, cam, p, reach, bright, spans=None, samples=24, sides=range(4), quad=None):
    """Sub-pixel edge points across each projected side. Returns (side, pixel) rows. spans: per side [t0, t1] to use (a
    curled corner is left out of the sides it bends). quad: search along these four 3D corners instead of the shape p."""
    along = (lambda side, t: side_points(p, side, t)) if quad is None else (lambda side, t: quad_side(quad, side, t))
    centre = pixels(cam, (surface(p, 0.0, 0.5) if quad is None else quad.mean(0))[None])[0]
    out = []
    off = np.arange(-reach, reach + 0.25, 0.25)
    for side in sides:
        t0, t1 = (spans or {}).get(("top", "right", "bottom", "left")[side], (0.0, 1.0))
        t = np.linspace(max(0.05, t0), min(0.95, t1), samples)
        pts = pixels(cam, along(side, t))
        tangent = pixels(cam, along(side, t + 0.01)) - pixels(cam, along(side, t - 0.01))
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
        normal *= np.where(((pts - centre) * normal).sum(1) < 0, -1.0, 1.0)[:, None]  # outward
        grid = pts[:, None, :] + off[None, :, None] * normal[:, None, :]
        inside = ((grid[..., 0] > 1) & (grid[..., 0] < img.shape[1] - 2) & (grid[..., 1] > 1)
                  & (grid[..., 1] < img.shape[0] - 2)).all(1)
        if not inside.any():
            continue
        val = map_coordinates(img, [grid[inside][..., 1], grid[inside][..., 0]], order=3, mode="nearest")
        g = np.gradient(val, 0.25, axis=1) * (-1 if bright else 1)  # positive where we leave the rectangle
        k = np.argmax(g, axis=1)
        for row, (i, ki) in enumerate(zip(np.where(inside)[0], k)):
            if ki == 0 or ki == len(off) - 1 or g[row, ki] < 6.0:
                continue
            y0, y1, y2 = g[row, ki - 1], g[row, ki], g[row, ki + 1]
            den = y0 - 2 * y1 + y2
            sub = 0.5 * (y0 - y2) / den if den < 0 else 0.0
            out.append((side, pts[i] + (off[ki] + 0.25 * sub) * normal[i]))
    return out


def residuals(p, obs, curl):
    """Signed pixel distance of every edge point from its projected side (a polyline), over all views."""
    if not curl:
        p = np.r_[p[:8], 0.5, 0.0]
    res = []
    t = np.linspace(-0.04, 1.04, 41)
    for cam, side, pix in obs:
        line = pixels(cam, side_points(p, side, t))
        a, b = line[:-1], line[1:]
        d = b - a
        ll = (d ** 2).sum(1) + 1e-12
        s = np.clip(((pix[:, None, :] - a[None]) * d[None]).sum(2) / ll[None], 0, 1)
        gap = pix[:, None, :] - (a[None] + s[..., None] * d[None])
        j = np.argmin((gap ** 2).sum(2), 1)
        g = gap[np.arange(len(pix)), j]
        res.append((d[j, 0] * g[:, 1] - d[j, 1] * g[:, 0]) / np.sqrt(ll[j]))
    return np.concatenate(res)


def gather(views, images, p, reach, bright, spans):
    obs, used = [], {}
    for f, cam in views:
        rows = edges(images[f], cam, p, reach, bright, spans)
        n = 0
        for side in range(4):
            pix = np.array([r[1] for r in rows if r[0] == side])
            if len(pix) >= 6:
                obs.append((cam, side, pix))
                n += len(pix)
        if n:
            used[f] = n
    return obs, used


def solve(p0, obs, curl, aspect=None):
    free = list(range(10 if curl else 8))
    if aspect:
        free.remove(7)
    lo = np.array([-np.inf] * 8 + [0.0, -12.0])
    hi = np.array([np.inf] * 8 + [1.0, 12.0])

    def full(q):
        p = p0.copy()
        p[free] = q
        if aspect:
            p[7] = aspect * p[6]
        return p

    s = least_squares(lambda q: residuals(full(q), obs, curl), np.clip(p0, lo, hi)[free], loss="cauchy", f_scale=0.6,
                      x_scale=np.array(SCALE)[free], bounds=(lo[free], hi[free]), max_nfev=200)
    return full(s.x)


SIDES = ("top", "right", "bottom", "left")
# per corner (top-left, top-right, bottom-right, bottom-left): the two sides that meet there and the stretch next to it
AT_CORNER = (((0, (0.05, 0.30)), (3, (0.70, 0.95))), ((0, (0.70, 0.95)), (1, (0.05, 0.30))),
             ((1, (0.70, 0.95)), (2, (0.05, 0.30))), ((2, (0.70, 0.95)), (3, (0.05, 0.30))))


def line_through(pix):
    """Total least squares line (point, unit direction), dropping points more than 0.8 px off after a first pass."""
    keep = np.ones(len(pix), bool)
    for _ in range(3):
        c = pix[keep].mean(0)
        d = np.linalg.svd(pix[keep] - c)[2][0]
        off = np.abs((pix - c) @ np.array([-d[1], d[0]]))
        keep = off < max(0.8, np.percentile(off, 60))
        if keep.sum() < 4:
            return None
    return c, d


def corner_sights(views, images, p, quad, bright, reach):
    """Where each view puts each corner: the intersection of the two edge lines next to it, searched along the quad's
    sides. -> 4 lists of (frame, cam, uv)."""
    out = [[], [], [], []]
    for f, cam in views:
        model = pixels(cam, quad)
        for c, pair in enumerate(AT_CORNER):
            lines = []
            for side, span in pair:
                rows = edges(images[f], cam, p, reach, bright, {SIDES[side]: span}, samples=12, sides=(side,), quad=quad)
                if len(rows) >= 6:
                    lines.append(line_through(np.array([r[1] for r in rows])))
            if len(lines) < 2 or any(x is None for x in lines):
                continue
            (c1, d1), (c2, d2) = lines
            M = np.stack([d1, -d2], 1)
            if abs(np.linalg.det(M)) < 0.5:  # the two sides must meet at more than 30 deg in this view
                continue
            uv = c1 + np.linalg.solve(M, c2 - c1)[0] * d1
            if np.linalg.norm(uv - model[c]) < reach + 2.0:
                out[c].append((f, cam, uv))
    return out


def triangulate(sights, x0):
    def res(x):
        return np.concatenate([pixels(cam, x[None])[0] - uv for _, cam, uv in sights])

    return least_squares(res, x0, loss="cauchy", f_scale=1.0, x_scale=0.01).x


def chords(views, images, p, bright, boot=200):
    """Side lengths between independently triangulated corners: no assumption about the sheet's shape. A side is reported
    when both its corners are seen by 6 views or more (a corner that curls up often is not). A bent side's chord is at most
    its length on the paper."""
    X = corners3d(p)
    for reach in (8.0, 6.0, 4.0, 3.0, 3.0):  # a bent corner starts off the shape: follow it in
        sights = corner_sights(views, images, p, X, bright, reach)
        X = np.array([triangulate(s, x) if len(s) >= 6 else x for s, x in zip(sights, X)])
    err = [np.array([np.linalg.norm(pixels(cam, X[c][None])[0] - uv) for _, cam, uv in s]) for c, s in enumerate(sights)]
    sights = [[t for t, e in zip(s, ee) if e < 3.0] for s, ee in zip(sights, err)]
    seen = [len(s) >= 6 for s in sights]
    names = {k: ij for k, ij in dict(top=(0, 1), right=(1, 2), bottom=(3, 2), left=(0, 3)).items()
             if seen[ij[0]] and seen[ij[1]]}
    if not names:
        return dict(failed="no side has both its corners in 6 views", views_per_corner=[len(s) for s in sights])
    X = np.array([triangulate(s, x) if ok else x for s, x, ok in zip(sights, X, seen)])
    px = [float(np.median([np.linalg.norm(pixels(cam, X[c][None])[0] - uv) for _, cam, uv in s])) if seen[c] else None
          for c, s in enumerate(sights)]
    lengths = {k: float(np.linalg.norm(X[i] - X[j])) for k, (i, j) in names.items()}
    frames = sorted({f for s in sights for f, _, _ in s})
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(boot):
        w = dict.fromkeys(frames, 0)
        for f in rng.choice(frames, len(frames)):
            w[int(f)] += 1
        Y = []
        for c, s in enumerate(sights):
            chosen = [t for t in s for _ in range(w[t[0]])]
            Y.append(triangulate(chosen, X[c]) if len(chosen) >= 3 else X[c])
        draws.append([np.linalg.norm(Y[i] - Y[j]) for i, j in names.values()])
    sd = np.std(draws, 0)
    return dict(lengths_m=lengths, sd_m={k: float(v) for k, v in zip(names, sd)}, corners=X.tolist(),
                views_per_corner=[len(s) for s in sights], median_px_per_corner=px)


def linear_light(v):
    """BT.709 code values (0..255) to linear light (0..255)."""
    x = np.arange(256) / 255.0
    lut = np.where(x < 0.081, x / 4.5, ((x + 0.099) / 1.099) ** (1 / 0.45)) * 255.0
    return lut[v]


def overlay(path, img, cam, p, rows):
    ring = np.concatenate([pixels(cam, side_points(p, s, np.linspace(0, 1, 30))) for s in range(4)])
    lo = np.maximum(ring.min(0) - 30, 0).astype(int)
    hi = np.minimum(ring.max(0) + 30, [img.shape[1], img.shape[0]]).astype(int)
    if (hi - lo).min() < 10:
        return
    k = max(2, int(700 / max(hi - lo)))
    shown = (np.clip(img[lo[1]:hi[1], lo[0]:hi[0]] / 255.0, 0, 1) ** 0.45 * 255).astype(np.uint8)  # back to display
    crop = cv2.resize(shown, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    cv2.polylines(crop, [((ring - lo) * k).astype(np.int32)], True, (0, 159, 230), 1, cv2.LINE_AA)  # Okabe-Ito orange
    for r in rows:
        cv2.circle(crop, tuple(((r[1] - lo) * k).astype(int)), 2, (178, 114, 0), -1)  # Okabe-Ito blue
    cv2.imwrite(str(path), crop)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picks")
    ap.add_argument("--ws", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images")
    a = ap.parse_args()
    picks = json.loads(Path(a.picks).read_text())
    cams = world_cameras(a.ws, a.world)
    d = read_ply(a.points)
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)
    result = {}
    for name, pick in picks["rects"].items():
        bright, curl = pick.get("bright", True), pick.get("curl", False)
        channel, spans, aspect = pick.get("channel", "gray"), pick.get("spans"), pick.get("aspect")
        p = init(pick, cams[pick["frame"]], P)
        skip = set(pick.get("skip_frames", []))
        images = {}
        for step, reach in enumerate((6.0, 4.0, 3.0, 2.5, 2.0, 2.0)):
            views = [(f, c) for f, c in sorted(cams.items()) if f not in skip and usable(c, p)]
            for f, c in views:
                if f not in images:
                    bgr = cv2.imread(str(Path(a.ws) / "images" / c["name"]), cv2.IMREAD_COLOR)
                    plane = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if channel == "gray" else bgr[..., "bgr".index(channel)]
                    images[f] = gaussian_filter(linear_light(plane), 0.7)
            obs, _ = gather(views, images, p, reach, bright, spans)
            p = solve(p, obs, curl and step >= 2, aspect if step >= 1 else None)  # flat first: the curl cannot absorb a bad start
        r = residuals(p, obs, curl)
        per, i = {}, 0
        for cam, side, pix in obs:
            per.setdefault(int(cam["name"][1:7]), []).extend(np.abs(r[i:i + len(pix)]))
            i += len(pix)
        good = {f for f, v in per.items() if np.median(v) < 1.0}
        obs = [o for o in obs if int(o[0]["name"][1:7]) in good]
        p = solve(p, obs, curl, aspect)
        r = residuals(p, obs, curl)
        by_view = {}
        for o in obs:
            by_view.setdefault(int(o[0]["name"][1:7]), []).append(o)
        rng = np.random.default_rng(0)
        keys = sorted(by_view)
        boot = np.array([solve(p, [o for k in rng.choice(keys, len(keys)) for o in by_view[k]], curl, aspect)[6:8]
                         for _ in range(60)])
        w, h = float(p[6]), float(p[7])
        sw, sh = boot.std(0)
        short, long_ = sorted((w, h))
        stock = min(A_SERIES, key=lambda k: abs(np.log(long_ / A_SERIES[k][1])) + abs(np.log(short / A_SERIES[k][0])))
        S, L = A_SERIES[stock]
        out = dict(width_m=w, height_m=h, width_sd_m=float(sw), height_sd_m=float(sh), aspect_long_short=long_ / short,
                   aspect_held=aspect, curl=dict(flat_fraction=float(p[8]), curvature_per_m=float(p[9])) if curl else None,
                   corners=corners3d(p if curl else np.r_[p[:8], 0.5, 0.0]).tolist(), params=p.tolist(),
                   views=len(keys), frames=keys, edge_points=int(len(r)), rms_px=float(np.sqrt(np.mean(r ** 2))),
                   median_abs_px=float(np.median(np.abs(r))), views_seen=len(per),
                   nearest_stock=stock, scale_from_long=long_ / L, scale_from_short=short / S)
        free = chords([(f, cams[f]) for f in keys], images, p if curl else np.r_[p[:8], 0.5, 0.0], bright)
        out["corners_triangulated"] = free
        result[name] = out
        bend = f", flat to {p[8]:.2f} then curvature {p[9]:+.2f}/m" if curl else ""
        print(f"{name}: {w:.4f} x {h:.4f} m (sd {sw * 1000:.1f} / {sh * 1000:.1f} mm), aspect {out['aspect_long_short']:.3f}"
              f"{bend}; {len(keys)}/{len(per)} views, {len(r)} edge points, median {out['median_abs_px']:.2f} px, rms "
              f"{out['rms_px']:.2f}; nearest {stock} ({S} x {L}): this world reads {out['scale_from_short']:.3f} (short) / "
              f"{out['scale_from_long']:.3f} (long) of true")
        if "failed" in free:
            print(f"   corners: {free['failed']} {free['views_per_corner']}")
        else:
            print("   corners triangulated one by one: " + ", ".join(
                f"{k} {v:.4f} ({free['sd_m'][k] * 1000:.1f} mm)" for k, v in free["lengths_m"].items())
                + f"; views per corner {free['views_per_corner']}, median px "
                + "/".join("-" if x is None else f"{x:.2f}" for x in free["median_px_per_corner"]))
        if a.images:
            Path(a.images).mkdir(parents=True, exist_ok=True)
            pp = p if curl else np.r_[p[:8], 0.5, 0.0]
            for f in keys:
                overlay(Path(a.images) / f"{name}-f{f:06d}.png", images[f], cams[f], pp,
                        edges(images[f], cams[f], pp, 2.0, bright, spans))
    Path(a.out).write_text(json.dumps(dict(picks=a.picks, world=a.world, rects=result), indent=1))


if __name__ == "__main__":
    main()
