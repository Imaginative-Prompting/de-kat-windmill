"""Measure from picks on the 4K frames with a chosen camera set: points, straight edges, and face planes. Picks are made on
the source frame (nothing of the model drawn on it) and committed in a text file, so a new camera set is a re-run, not a re-pick.

picks file (JSON): {"cameras": "<cameras.json, relative to the main tree>", "planes": {name: plane}, "features": {label:
spec}} with spec one of
  {"point": [[frame, u, v], ...]}                      one physical point, >= 2 views (4K pixels)
  {"line":  [[frame, u1, v1, u2, v2], ...]}            one straight 3D edge; in each view ANY two points on it (the views'
                                                       points need not correspond), >= 2 views. Each segment is snapped to
                                                       the image edge it marks (snap_edge), unless the view has a 6th item
  {"onplane": {"plane": name, "views": [...]}}         points ([frame, u, v]) or edges ([frame, u1, v1, u2, v2]) on a known
                                                       face plane (solve_plane); one view is enough
  {"track": [frame, u, v]}                             one point, followed by LK through the extracted frames (track_points)
Lines are the intersection of the views' back-projected planes, refined by the picked points' pixel distance to the
reprojected line. Reported per feature: 3D (for a line: a point on it, its direction, and the span [t0, t1] covered by the
picks' own rays), per-view pixel residuals, and the viewing geometry (max angle between rays / between planes).
usage: measure.py <picks.json> <out.json> [--sheets <dir>] [--only label,label]"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).parent))
import cams as C

FR = C.MAIN / "local/entry-r13/f4k"


def load_rows(path):
    return C.load(path=C.MAIN / path)


def undist(cam, uv):
    """4K pixels -> normalised camera coordinates (distortion removed)."""
    return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), cam.K, cam.dist).reshape(-1, 2)


def point(views, rows):
    cs = [C.Cam(rows[f]) for f, _, _ in views]
    uv = [np.array([u, v], float) for _, u, v in views]
    X, res, ang = C.triangulate(cs, uv)
    behind = [int(f) for (f, _, _), c in zip(views, cs) if c.project(X)[1][0] <= 0.05]
    return dict(X=X.round(4).tolist(), res_px=res.round(2).tolist(), ray_angle_deg=round(float(ang), 1), behind=behind)


def line_residuals(p, cs, pts, base, e1, e2, d0):
    P = base + p[0] * e1 + p[1] * e2
    d = d0 + p[2] * e1 + p[3] * e2
    d = d / np.linalg.norm(d)
    out = []
    for cam, uv in zip(cs, pts):
        # the 3D line in this camera: the plane through the camera centre and the line, cut with z = 1
        a = cam.R @ (P - cam.C)
        b = cam.R @ (P + d - cam.C)
        n = np.cross(a, b)
        n = n / np.hypot(n[0], n[1])
        q = undist(cam, uv)
        out.extend(((q @ n[:2] + n[2]) * cam.K[0, 0]).tolist())
    return np.array(out)


_gray = {}


def gray(f):
    if f not in _gray:
        _gray[f] = cv2.GaussianBlur(cv2.imread(str(FR / f"f{f:06d}.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32), (0, 0), 1.0)
    return _gray[f]


def snap_edge(f, p1, p2, reach=8.0, n=60):
    """Move a picked edge segment onto the image edge it marks: sample the segment, find on each perpendicular profile the
    strongest gradient of the segment's dominant polarity (sub-pixel), fit offset = a + b*s robustly. Returns the two moved
    end points, the mean |offset| and the inlier share; unchanged when fewer than 40 % of the samples agree."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    t = p2 - p1
    L = np.linalg.norm(t)
    nrm = np.array([-t[1], t[0]]) / L
    s = np.linspace(0.02, 0.98, n)
    k = np.arange(-reach, reach + 0.5, 0.5)
    base = p1[None, :] + s[:, None] * t[None, :]
    xy = base[:, None, :] + k[None, :, None] * nrm[None, None, :]
    prof = cv2.remap(gray(f), xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    g = np.gradient(prof, axis=1)
    peaks = np.abs(g[:, 1:-1]).argmax(1) + 1
    sign = np.sign(np.median(g[np.arange(n), peaks]))
    if sign == 0:
        sign = 1
    peaks = (g[:, 1:-1] * sign).argmax(1) + 1
    y0, y1, y2 = (g[np.arange(n), peaks + d] * sign for d in (-1, 0, 1))
    den = y0 - 2 * y1 + y2
    off = k[peaks] + np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-9, den, 1), 0) * 0.5
    weight = np.clip(y1, 0, None)
    inl = weight > np.percentile(weight, 15)
    best, best_n = None, 0
    rng = np.random.default_rng(1)
    idx = np.flatnonzero(inl)
    if len(idx) >= 6:
        for _ in range(300):
            i, j = rng.choice(idx, 2, replace=False)
            if abs(s[i] - s[j]) < 0.2:
                continue
            b = (off[j] - off[i]) / (s[j] - s[i])
            a = off[i] - b * s[i]
            m = inl & (np.abs(off - (a + b * s)) < 1.5)
            if m.sum() > best_n:
                best, best_n = m, m.sum()
    if best is None or best_n < 0.4 * n:
        return p1, p2, None, float(best_n) / n
    b, a = np.polyfit(s[best], off[best], 1, w=weight[best])
    q1 = p1 + a * nrm
    q2 = p2 + (a + b) * nrm
    return q1, q2, float(np.mean(np.abs([a, a + b]))), float(best_n) / n


def line(views, rows, snap=True):
    cs, pts, planes, normals, snapped = [], [], [], [], []
    for view in views:
        f, u1, v1, u2, v2 = view[:5]
        cam = C.Cam(rows[f])
        if snap and len(view) < 6:
            q1, q2, shift, share = snap_edge(f, (u1, v1), (u2, v2))
            snapped.append([f, None if shift is None else round(shift, 2), round(share, 2)])
            u1, v1, u2, v2 = (*q1, *q2)
        r = cam.ray([[u1, v1], [u2, v2]])
        n = np.cross(r[0], r[1])
        n /= np.linalg.norm(n)
        cs.append(cam)
        pts.append([[u1, v1], [u2, v2]])
        planes.append(n @ cam.C)
        normals.append(n)
    N = np.array(normals)
    O = np.array(planes)
    # direction = the vector most perpendicular to every plane normal; base = the point on all planes nearest the first camera
    _, S, Vt = np.linalg.svd(N)
    d0 = Vt[-1]
    A = np.vstack([N, d0])
    b = np.r_[O, d0 @ cs[0].C]
    base = np.linalg.lstsq(A, b, rcond=None)[0]
    e1 = np.cross(d0, [0, 0, 1.0] if abs(d0[2]) < 0.9 else [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d0, e1)
    sol = least_squares(line_residuals, np.zeros(4), args=(cs, pts, base, e1, e2, d0), loss="soft_l1", f_scale=3.0)
    P = base + sol.x[0] * e1 + sol.x[1] * e2
    d = d0 + sol.x[2] * e1 + sol.x[3] * e2
    d /= np.linalg.norm(d)
    if d[np.argmax(np.abs(d))] < 0:
        d = -d
    P = P - d * (P @ d)  # the point of the line nearest the origin along d, for a stable parametrisation
    res = line_residuals(sol.x, cs, pts, base, e1, e2, d0)
    # span: for each picked point, the parameter of the line's closest point to that point's ray
    ts = []
    for cam, uv in zip(cs, pts):
        t_view = []
        for r in cam.ray(uv):
            w = P - cam.C
            a, bb, c = d @ d, d @ r, r @ r
            dd, e = d @ w, r @ w
            den = a * c - bb * bb
            t = (bb * e - c * dd) / den if abs(den) > 1e-12 else 0.0
            t_view.append(float(t))
        ts.append([round(t, 4) for t in t_view])
    flat = [t for v in ts for t in v]
    ang = 0.0
    for i in range(len(N)):
        for j in range(i + 1, len(N)):
            ang = max(ang, float(np.degrees(np.arccos(np.clip(abs(N[i] @ N[j]), -1, 1)))))
    az = (np.degrees(np.arctan2(d[0], d[1])) + 360) % 360
    el = np.degrees(np.arcsin(np.clip(d[2], -1, 1)))
    return dict(P=P.round(4).tolist(), d=d.round(5).tolist(), az_deg=round(float(az), 2), el_deg=round(float(el), 2),
                t0=round(min(flat), 4), t1=round(max(flat), 4), t_views=ts,
                res_px=[round(float(abs(v)), 2) for v in res], plane_angle_deg=round(ang, 1), snapped=snapped)


DENSE = C.MAIN / "local/recon/2052-door-drive/v4/points.ply"
DENSE_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                        ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("views", "<u2"), ("angle_deg", "<f4"),
                        ("sharpness", "<f4"), ("confidence", "<f4"), ("piece", "u1")])
_dense = None


def dense_box(box, conf=0.5):
    """recon's dense points (v4 world) inside [x0, x1, y0, y1, z0, z1]."""
    global _dense
    if _dense is None:
        head = b""
        with open(DENSE, "rb") as fh:
            while not head.endswith(b"end_header\n"):
                head += fh.readline()
        n = int([ln for ln in head.split(b"\n") if ln.startswith(b"element vertex")][0].split()[-1])
        _dense = np.memmap(DENSE, dtype=DENSE_DTYPE, mode="r", offset=len(head), shape=(n,))
    d = _dense
    x, y, z = np.asarray(d["x"]), np.asarray(d["y"]), np.asarray(d["z"])
    m = (x > box[0]) & (x < box[1]) & (y > box[2]) & (y < box[3]) & (z > box[4]) & (z < box[5])
    m &= np.asarray(d["confidence"]) >= conf
    return np.c_[x[m], y[m], z[m]].astype(float)


def fit_plane(pts, vertical=False, tol=0.012, iters=1500, seed=3):
    """RANSAC plane (n, d with n.X = d) through points; vertical=True keeps the normal horizontal."""
    rng = np.random.default_rng(seed)
    sub = pts if len(pts) <= 20000 else pts[rng.choice(len(pts), 20000, replace=False)]
    best, best_n = None, -1
    for _ in range(iters):
        i, j, k = rng.choice(len(sub), 3, replace=False)
        if vertical:
            t = sub[j, :2] - sub[i, :2]
            L = np.linalg.norm(t)
            if L < 0.05:
                continue
            n = np.array([-t[1], t[0], 0.0]) / L
        else:
            n = np.cross(sub[j] - sub[i], sub[k] - sub[i])
            L = np.linalg.norm(n)
            if L < 1e-4:
                continue
            n = n / L
        d = n @ sub[i]
        count = int((np.abs(sub @ n - d) < tol).sum())
        if count > best_n:
            best, best_n = (n, d), count
    n, d = best
    for _ in range(3):
        q = pts[np.abs(pts @ n - d) < tol]
        c = q.mean(0)
        if vertical:
            _, _, Vt = np.linalg.svd((q - c)[:, :2], full_matrices=False)
            n = np.r_[Vt[-1], 0.0]
        else:
            _, _, Vt = np.linalg.svd(q - c, full_matrices=False)
            n = Vt[-1]
        d = n @ c
    q = pts[np.abs(pts @ n - d) < tol]
    return n, float(d), dict(inliers=int(len(q)), total=int(len(pts)), rms_mm=round(float(np.sqrt(np.mean((q @ n - d) ** 2)) * 1000), 1),
                             extent=[np.percentile(q, 1, axis=0).round(3).tolist(), np.percentile(q, 99, axis=0).round(3).tolist()])


def corridor_points(spec):
    """Dense points within `w` m (plan) of the segment a->b (+5 cm past its ends), z in spec["z"]: a face seen as a line
    in plan, which an axis box would mix with its neighbours."""
    a, b = np.array(spec["corridor"][0], float), np.array(spec["corridor"][1], float)
    w, L = spec.get("w", 0.06), float(np.linalg.norm(b - a))
    u = (b - a) / L
    nr = np.array([-u[1], u[0]])
    box = [min(a[0], b[0]) - w - 0.05, max(a[0], b[0]) + w + 0.05, min(a[1], b[1]) - w - 0.05, max(a[1], b[1]) + w + 0.05,
           spec["z"][0], spec["z"][1]]
    P = dense_box(box, spec.get("conf", 0.5))
    s, off = (P[:, :2] - a) @ u, (P[:, :2] - a) @ nr
    return P[(np.abs(off) < w) & (s > -0.05) & (s < L + 0.05)]


def solve_plane(spec, done):
    """A face plane: {"dense": box} or {"corridor": [a, b], "w": m, "z": [z0, z1]} (+ "vertical", "tol", "conf") fitted to
    the dense cloud, {"point": X, "normal": n} given, or {"through": [feature labels]} fitted to measured features."""
    if "dense" in spec or "corridor" in spec:
        pts = dense_box(spec["dense"], spec.get("conf", 0.5)) if "dense" in spec else corridor_points(spec)
        assert len(pts) >= 30, ("too few dense points", spec, len(pts))
        n, d, info = fit_plane(pts, spec.get("vertical", False), spec.get("tol", 0.012))
    elif "through" in spec:
        pts = []
        for label in spec["through"]:
            r = done[label]
            if "X" in r:
                pts.append(r["X"])
            else:
                P, dd = np.array(r["P"]), np.array(r["d"])
                pts += [(P + t * dd).tolist() for t in np.linspace(r["t0"], r["t1"], 5)]
        pts = np.array(pts, float)
        c = pts.mean(0)
        _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
        n, d = Vt[-1], float(Vt[-1] @ c)
        info = dict(points=len(pts), max_off_mm=round(float(np.abs(pts @ n - d).max() * 1000), 1))
    else:
        n = np.array(spec["normal"], float)
        n /= np.linalg.norm(n)
        d, info = float(n @ np.array(spec["point"], float)), {}
    return n, d, info


def onplane(spec, rows, planes):
    """Picks intersected with a known face plane: [frame, u, v] a point, [frame, u1, v1, u2, v2] an edge (snapped unless a
    6th item). Reports each view's 3D and how well the views agree (they do only if the plane is the face's plane)."""
    n, d, _ = planes[spec["plane"]]
    per, pts3 = [], []
    for view in spec["views"]:
        f = view[0]
        cam = C.Cam(rows[f])
        if len(view) >= 5:
            u1, v1, u2, v2 = view[1:5]
            if len(view) < 6:
                q1, q2, _, _ = snap_edge(f, (u1, v1), (u2, v2))
                u1, v1, u2, v2 = (*q1, *q2)
            uv = [[u1, v1], [u2, v2]]
        else:
            uv = [view[1:3]]
        X = []
        for r in cam.ray(uv):
            t = (d - n @ cam.C) / (n @ r)
            X.append(cam.C + t * r)
        per.append([f] + [np.round(x, 4).tolist() for x in X])
        pts3 += X
    pts3 = np.array(pts3)
    out = dict(plane=spec["plane"], views=per)
    if all(len(v) >= 5 for v in spec["views"]):
        c = pts3.mean(0)
        _, _, Vt = np.linalg.svd(pts3 - c, full_matrices=False)
        dd = Vt[0]
        if dd[np.argmax(np.abs(dd))] < 0:
            dd = -dd
        P = c - dd * (c @ dd)
        ts = pts3 @ dd
        off = pts3 - (P + ts[:, None] * dd)
        out.update(P=P.round(4).tolist(), d=dd.round(5).tolist(), t0=round(float(ts.min()), 4), t1=round(float(ts.max()), 4),
                   az_deg=round(float((np.degrees(np.arctan2(dd[0], dd[1])) + 360) % 360), 2),
                   el_deg=round(float(np.degrees(np.arcsin(np.clip(dd[2], -1, 1)))), 2),
                   max_off_mm=round(float(np.linalg.norm(off, axis=1).max() * 1000), 1),
                   ends=[(P + dd * ts.min()).round(4).tolist(), (P + dd * ts.max()).round(4).tolist()])
    else:
        c = pts3.mean(0)
        out.update(X=c.round(4).tolist(), max_off_mm=round(float(np.linalg.norm(pts3 - c, axis=1).max() * 1000), 1))
    return out


def track(spec, rows):
    import track_points as T
    f, u, v = spec
    obs = T.track(f, [(u, v)], fb_px=0.8)[0]
    obs[f] = np.array([u, v], float)
    r = T.solve(obs, rows) or dict(X=None)
    r["tracked_frames"] = len(obs)
    return r


def crop_around(img, uv, half=110, zoom=3):
    u, v = int(round(uv[0])), int(round(uv[1]))
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
    c = pad[v:v + 2 * half, u:u + 2 * half]
    return cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)


def sheet(label, spec, res, rows, out_dir):
    """One picture per feature: for each view, a zoomed crop around each picked point (yellow cross = the pick, magenta =
    the solved feature reprojected)."""
    tiles = []
    kind, views = next(iter(spec.items()))
    if kind == "track":
        views = [views]
    if kind == "onplane":
        views = views["views"]
    is_line = "d" in res and "P" in res
    for view in views:
        f = view[0]
        img = cv2.imread(str(FR / f"f{f:06d}.jpg"))
        if img is None:
            continue
        cam = C.Cam(rows[f])
        picks = [view[1:3]] if len(view) < 5 else [view[1:3], view[3:5]]
        over = img.copy()
        if is_line:
            P, d = np.array(res["P"]), np.array(res["d"])
            ts = np.linspace(res["t0"] - 0.05, res["t1"] + 0.05, 200)
            uv, dep = cam.project(P + ts[:, None] * d)
            ok = dep > 0.05
            cv2.polylines(over, [uv[ok].astype(np.int32)], False, (255, 0, 255), 2, cv2.LINE_AA)
        if not is_line and res.get("X") is not None:
            uv, _ = cam.project(res["X"])
            cv2.drawMarker(over, tuple(uv[0].astype(int)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 26, 2, cv2.LINE_AA)
        for p in picks:
            cv2.drawMarker(over, (int(p[0]), int(p[1])), (0, 255, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
            t = crop_around(over, p)
            cv2.putText(t, f"{label} f{f}", (8, 24), 0, 0.7, (0, 255, 255), 2)
            tiles.append(t)
    if not tiles:
        return
    per = 4
    while len(tiles) % per:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + per]) for i in range(0, len(tiles), per)])
    cv2.imwrite(str(Path(out_dir) / f"{label.replace('/', '_')}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def run(picks_path, out_path, sheets=None, only=None):
    spec = json.loads(Path(picks_path).read_text())
    rows = load_rows(spec["cameras"])
    out, planes = {}, {}
    if Path(out_path).exists() and only:
        out = json.loads(Path(out_path).read_text())["features"]
    for label, s in spec["features"].items():
        if only and label not in only:
            continue
        kind, views = next(iter(s.items()))
        view_list = [views] if kind == "track" else views["views"] if kind == "onplane" else views
        missing = [v[0] for v in view_list if v[0] not in rows]
        assert not missing, (label, missing)
        unrel = [v[0] for v in view_list if not rows[v[0]].get("reliable")]
        if kind == "onplane":
            name = views["plane"]
            if name not in planes:
                planes[name] = solve_plane(spec["planes"][name], out)
                n, d, info = planes[name]
                print(f"plane {name}: n {n.round(4).tolist()} d {d:.4f} {info}")
            r = onplane(views, rows, planes)
        else:
            r = {"point": point, "line": line, "track": track}[kind](views, rows)
        if unrel:
            r["unreliable_views"] = unrel
        out[label] = r
        if sheets:
            Path(sheets).mkdir(parents=True, exist_ok=True)
            sheet(label, s, r, rows, sheets)
    solved = {k: dict(n=n.round(6).tolist(), d=round(d, 5), **info) for k, (n, d, info) in planes.items()}
    Path(out_path).write_text(json.dumps(dict(cameras=spec["cameras"], planes=solved, features=out), indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("picks")
    ap.add_argument("out")
    ap.add_argument("--sheets")
    ap.add_argument("--only")
    a = ap.parse_args()
    res = run(a.picks, a.out, a.sheets, set(a.only.split(",")) if a.only else None)
    for k, r in res.items():
        if "plane" in r:
            if "X" in r:
                print(f"{k:14s} on {r['plane']}: X {r['X']}  views differ <= {r['max_off_mm']} mm")
            else:
                print(f"{k:14s} on {r['plane']}: ends {r['ends']} az {r['az_deg']} el {r['el_deg']} off <= {r['max_off_mm']} mm")
        elif "X" in r:
            print(f"{k:14s} X {r['X']}  res {r.get('res_px', r.get('med_px'))}  ang {r.get('ray_angle_deg', r.get('angle_deg'))}")
        else:
            print(f"{k:14s} line P {r['P']} az {r['az_deg']} el {r['el_deg']} t[{r['t0']}, {r['t1']}] res max {max(r['res_px'])} "
                  f"plane ang {r['plane_angle_deg']}")
