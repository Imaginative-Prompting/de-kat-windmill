"""Where the ground floor's corner posts really stand (IMG_2053), and what regular octagon (if any) they make.

  local/venv/bin/python tools/recon/posts.py --picks tools/recon/picks/2053-posts.json --out local/recon/2053-ground/posts

Each picked edge is moved onto the image gradient (a view's "sigma_px" says how blurred it is; default 1.5 px). A picked image line and its camera give a plane that the post's corner
line has to lie in; the dense points give the faces. For every post one rectangular cross-section (centre, width across,
depth outward, turn) and its lean are fitted to all its edges from all its views plus the dense points around it (a point may only lie on a face that
one of those views' cameras faces). A pick file can name a line's corner ("corners": {frame: [names]}) where it was checked
by eye; otherwise it is the nearest corner that camera can see. A thing fixed to a post can be given too ("mount": rough
pixel per frame of a bright lamp or a red extinguisher, the face that carries it, how far its centre stands off that face):
its blob's centre is triangulated and holds the face, which fixes a post that only one direction sees well.
Cameras come from "cameras" (a track's cameras.json) or from "workspace" + "world" (a stereo workspace). Then: a regular octagon through the
post centres, with its centre free and with it held at the mill's axis, and each post's residual (radial = outward,
tangential = clockwise seen from above). Writes posts.json and posts.png (the frames: measured post blue, ours orange).
World frame: the walk's own (the cameras file); z up, bearings clockwise from north. "z_ref" in the pick file is the
height the positions are stated at (1.6 for the ground floor; about 6.2 for the first floor).
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from plyio import read_ply

Z_REF = 1.6                      # the height at which a post's position is stated (the lean moves it elsewhere); "z_ref" overrides
PX_SIGMA = 1.5                   # picking + refinement noise, pixels
POSE_SIGMA = 0.006               # camera pose noise at the post, m
FACE_SIGMA = 0.015               # dense point noise about a face, m
SIDE_SIGMA = 0.07                # how far a post's width or depth may be from the usual 0.34 m, one sigma
FACE_WEIGHT = 40                 # the dense points together count as this many observations
FIT_SIGMA_FLOOR = 0.015          # a hand-hewn post is no better a square than this, m
LEAN_SIGMA = 0.01                # prior on the lean, m per m, one sigma; "lean_sigma" overrides. A fitted lean near zero under a
                                 # tight prior is the prior talking: free it (0.08) before quoting a lean as measured
BLUE, ORANGE, WHITE = (230, 160, 40), (0, 159, 230), (255, 255, 255)     # BGR, Okabe-Ito


class Cam:
    def __init__(self, row, image):
        self.R, _ = cv2.Rodrigues(np.array(row["rvec"], float))
        self.t = np.array(row["tvec"], float)
        self.C = -self.R.T @ self.t
        self.image = image
        h, w = image.shape[:2]
        K = np.array(row["K"], float) * (w / row["width"])
        K[2, 2] = 1
        self.K = K
        self.dist = np.array(row.get("distCoeffs") or [0, 0, 0, 0, 0], float)
        self.f = float(K[0, 0])
        self.w, self.h = w, h

    def rays(self, uv):
        n = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        d = np.c_[n, np.ones(len(n))] @ self.R
        return d / np.linalg.norm(d, axis=1)[:, None]

    def project(self, X):
        Xc = X @ self.R.T + self.t
        z = Xc[:, 2]
        front = z > 0.15
        x, y = Xc[:, 0] / np.where(front, z, 1), Xc[:, 1] / np.where(front, z, 1)
        r2 = x * x + y * y
        d = 1 + self.dist[0] * r2 + self.dist[1] * r2 * r2
        uv = np.stack([self.K[0, 0] * x * d + self.K[0, 2], self.K[1, 1] * y * d + self.K[1, 2]], 1)
        return uv, front & (r2 < 2.0)


def refine(gray, poly, half=8.0):
    """Move a rough polyline onto the strongest edge of one polarity within +-half px, and fit one straight line to it.
    Returns (two end points, rms px of the inliers, share of samples that are inliers)."""
    poly = np.asarray(poly, float)
    offsets = np.arange(-half, half + 0.25, 0.5)
    base, normal = [], []
    for p0, p1 in zip(poly, poly[1:]):
        d = p1 - p0
        length = np.linalg.norm(d)
        n = np.array([-d[1], d[0]]) / length
        for t in np.linspace(0.02, 0.98, max(int(length / 3), 8)):
            base.append(p0 + t * d)
            normal.append(n)
    base, normal = np.array(base), np.array(normal)
    grid = base[:, None, :] + offsets[None, :, None] * normal[:, None, :] - 0.5          # pixel centres at half-integers
    prof = cv2.remap(gray, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    grad = np.gradient(prof, 0.5, axis=1)
    inner = slice(2, len(offsets) - 2)
    first = np.argmax(np.abs(grad[:, inner]), axis=1) + 2
    sign = 1.0 if np.sum(grad[np.arange(len(base)), first]) >= 0 else -1.0
    k = np.argmax(sign * grad[:, inner], axis=1) + 2
    rows = np.arange(len(base))
    a, b, c = sign * grad[rows, k - 1], sign * grad[rows, k], sign * grad[rows, k + 1]
    shift = np.where(np.abs(a - 2 * b + c) > 1e-6, 0.5 * (a - c) / (a - 2 * b + c), 0.0)
    off = offsets[k] + 0.5 * np.clip(shift, -1, 1)
    keep = (b > 2.5) & (k > 2) & (k < len(offsets) - 3)
    P = base[keep] + off[keep, None] * normal[keep]
    if len(P) < 8:
        raise ValueError("no edge found along this pick")
    w = np.ones(len(P))
    # start from the rough pick's own direction, so a second edge in the window cannot swing the line
    centre = P.mean(0)
    direction = (poly[-1] - poly[0]) / np.linalg.norm(poly[-1] - poly[0])
    for it in range(12):
        nn = np.array([-direction[1], direction[0]])
        r = (P - centre) @ nn
        scale = max(6.0 * 0.6 ** it, 1.8)
        w = np.where(np.abs(r) < scale, (1 - (r / scale) ** 2) ** 2, 0.0)
        if w.sum() < 4:
            break
        centre = (w[:, None] * P).sum(0) / w.sum()
        Q = (P - centre) * np.sqrt(w)[:, None]
        direction = np.linalg.svd(Q, full_matrices=False)[2][0]
        if direction @ (poly[-1] - poly[0]) < 0:
            direction = -direction
    nn = np.array([-direction[1], direction[0]])
    r = (P - centre) @ nn
    inl = np.abs(r) < 1.8
    ends = np.array([centre + ((p - centre) @ direction) * direction for p in (poly[0], poly[-1])])
    return ends, float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("nan"), float(inl.sum() / len(base))


def frame_of(az):
    a = np.radians(az)
    return np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])          # outward, clockwise


def corner(params, az, a, b, z):
    cx, cy, width, depth, turn, lx, ly = params
    out, right = frame_of(az + turn)
    return np.array([cx + lx * (z - Z_REF), cy + ly * (z - Z_REF)]) + a * depth / 2 * out + b * width / 2 * right


CORNERS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]          # (in/out, left/right), seen from the axis
NAMES = {(-1, -1): "inner left", (-1, 1): "inner right", (1, -1): "outer left", (1, 1): "outer right"}


def visible(params, az, ab, cam):
    out, right = frame_of(az + params[4])
    to = cam.C[:2] - corner(params, az, *ab, Z_REF)
    return (ab[0] * out) @ to > 0 or (ab[1] * right) @ to > 0


def image_distance(params, az, ab, cam, ends):
    zs = np.linspace(Z_REF - 1.3, Z_REF + 1.8, 60)
    X = np.array([np.r_[corner(params, az, *ab, z), z] for z in zs])
    uv, ok = cam.project(X)
    uv = uv[ok]
    if len(uv) < 2:
        return 1e4
    d = uv[-1] - uv[0]
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    return float(np.mean(np.abs((ends - uv[0]) @ n)))


def assign(params, az, cam, lines):
    """Which corner each picked line of one view is: the one-to-one choice among the corners that camera can see with the
    smallest total distance in the picture."""
    seen = [ab for ab in CORNERS if visible(params, az, ab, cam)]
    if len(seen) < len(lines):
        raise ValueError(f"{len(lines)} edges picked but the camera at {cam.C.round(2)} can see only {len(seen)} corners "
                         f"of a post at {np.round(params[:2], 2)}: check the pick or the starting position")
    best = None
    for combo in itertools.permutations(seen, len(lines)):
        cost = sum(image_distance(params, az, ab, cam, ln) for ab, ln in zip(combo, lines))
        if best is None or cost < best[0]:
            best = (cost, combo)
    return list(best[1]), [image_distance(params, az, ab, cam, ln) for ab, ln in zip(best[1], lines)]


def edge_residuals(params, az, edges):
    res, metres = [], []
    for e in edges:
        cam = e["cam"]
        d1, d2 = e["rays"]
        n = np.cross(d1, d2)
        n /= np.linalg.norm(n)
        for d in (d1, d2):
            xy = corner(params, az, *e["ab"], Z_REF)
            t = (xy - cam.C[:2]) @ d[:2] / (d[:2] @ d[:2])
            z = cam.C[2] + t * d[2]
            X = np.r_[corner(params, az, *e["ab"], z), z]
            dist = np.linalg.norm(X - cam.C)
            r = n @ (X - cam.C)
            metres.append(r)
            res.append(r / np.hypot(dist / cam.f * e.get("sigma_px", PX_SIGMA), POSE_SIGMA))
    return np.array(res), np.array(metres)


FACES = {"inner": (0, -1), "outer": (0, 1), "left": (1, -1), "right": (1, 1)}      # (axis: 0 outward, 1 across; sign)


def seen_faces(params, az, cams):
    """The faces at least one of these cameras is in front of (the only ones its dense points can lie on)."""
    out, right = frame_of(az + params[4])
    half = (params[3] / 2, params[2] / 2)
    seen = []
    for name, (axis, sign) in FACES.items():
        n = sign * (out, right)[axis]
        mid = params[:2] + half[axis] * n
        if any((c.C[:2] - mid) @ n > 0.02 for c in cams):
            seen.append(name)
    return seen


def face_residuals(params, az, P, faces):
    """Signed distance of each point to the nearest of the given faces (a face is a segment: beyond its end counts too)."""
    cx, cy, width, depth, turn, lx, ly = params
    out, right = frame_of(az + turn)
    centre = np.stack([cx + lx * (P[:, 2] - Z_REF), cy + ly * (P[:, 2] - Z_REF)], 1)
    q = P[:, :2] - centre
    along = (q @ out, q @ right)
    half = (depth / 2, width / 2)
    best = np.full(len(P), np.inf)
    for name in faces:
        axis, sign = FACES[name]
        normal = sign * along[axis] - half[axis]
        over = np.maximum(np.abs(along[1 - axis]) - half[1 - axis], 0.0)
        d = np.where(normal >= 0, 1.0, -1.0) * np.hypot(normal, over)
        best = np.where(np.abs(d) < np.abs(best), d, best)
    return best


def blob(image, u, v, kind, half=28):
    """Centre of the bright patch ("bright": weighted by brightness) at or next to (u, v), or of the whole red object under it
    ("red": red by hue, not orange-brown wood, outline filled so a white label does not pull it)."""
    if kind == "bright":
        score = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
    else:
        hsv = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 1.0), cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
        score = (((hue <= 5) | (hue >= 168)) & (sat >= 110) & (val >= 35)).astype(np.float32)
        half = 90
    for _ in range(4):
        x0, y0 = max(int(u - half), 0), max(int(v - half), 0)
        win = score[y0:y0 + 2 * half, x0:x0 + 2 * half]
        if kind == "bright":
            thr = max(float(win.max()) * 0.85, 215.0)
            mask = (win >= thr).astype(np.uint8)
        else:
            mask = cv2.morphologyEx(win.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(mask, contours, -1, 1, -1)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            raise ValueError(f"no {kind} patch at ({u:.0f}, {v:.0f})")
        under = lab[min(int(v) - y0, lab.shape[0] - 1), min(int(u) - x0, lab.shape[1] - 1)]
        best = under if under else max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA] / (4 + np.hypot(*(cent[i] - [u - x0, v - y0]))) ** 2)
        yy, xx = np.nonzero(lab == best)
        w = win[lab == best] - thr + 1 if kind == "bright" else np.ones(len(xx))
        u, v = x0 + float((xx * w).sum() / w.sum()) + 0.5, y0 + float((yy * w).sum() / w.sum()) + 0.5
    return np.array([u, v])


def triangulate(obs):
    """obs: (camera, pixel). The 3D point nearest all the rays (outliers dropped), its covariance and each residual in px."""
    use = list(range(len(obs)))
    for _ in range(5):
        A, b = np.zeros((3, 3)), np.zeros(3)
        for i in use:
            cam, uv = obs[i]
            d = cam.rays([uv])[0]
            M = np.eye(3) - np.outer(d, d)
            A += M
            b += M @ cam.C
        X = np.linalg.solve(A, b)
        px = np.array([np.linalg.norm(cam.project(X[None])[0][0] - uv) for cam, uv in obs])
        use = [i for i, e in enumerate(px) if e < max(6.0, np.median(px) * 2.5)]
    noise = np.mean([(px[i] * np.linalg.norm(X - obs[i][0].C) / obs[i][0].f) ** 2 for i in use]) + POSE_SIGMA ** 2
    return X, np.linalg.inv(A) * noise, px


def anchor_residuals(params, az, anchor):
    """A thing fixed to one face, measured in 3D: it stands `off` metres out from that face, near the face's middle."""
    if anchor is None:
        return np.zeros(0)
    cx, cy, width, depth, turn, lx, ly = params
    out, right = frame_of(az + turn)
    axis, sign = FACES[anchor["face"]]
    n = sign * (out, right)[axis]
    across = (out, right)[1 - axis]
    half = (depth / 2, width / 2)[axis]
    z = anchor["xyz"][2]
    mid = np.array([cx + lx * (z - Z_REF), cy + ly * (z - Z_REF)]) + (half + anchor["off_m"]) * n
    d = np.array(anchor["xyz"][:2]) - mid
    return np.array([d @ n / anchor["sigma_m"][0], d @ across / anchor["sigma_m"][1]])


def fit_post(az, p0, edges, P, side0, anchor=None):
    """Iteratively re-weighted least squares: edges (noise scaled), dense face points (Cauchy), weak priors (width and
    depth side0 +- SIDE_SIGMA, turn +- 10 deg, lean +- LEAN_SIGMA). p0: the starting parameters."""
    params = np.array(p0, float)
    use = P
    cams = list({id(e["cam"]): e["cam"] for e in edges}.values())
    for it in range(14):
        re, _ = edge_residuals(params, az, edges)
        we = np.minimum(1.0, 2.0 / np.maximum(np.abs(re), 1e-9))                          # Huber at 2 sigma
        faces = seen_faces(params, az, cams)
        rf = face_residuals(params, az, use, faces) if len(use) else np.zeros(0)
        gate = np.abs(rf) < max(0.12 * 0.8 ** it, 0.05)
        wf = np.where(gate, 1.0 / (1.0 + (rf / FACE_SIGMA) ** 2), 0.0)
        nf = max(wf.sum(), 1.0)
        scale = np.sqrt(min(FACE_WEIGHT, nf) / nf)

        def fun(x):
            e, _ = edge_residuals(x, az, edges)
            f = face_residuals(x, az, use, faces) if len(use) else np.zeros(0)
            priors = np.array([(x[2] - side0) / SIDE_SIGMA, (x[3] - side0) / SIDE_SIGMA, x[4] / 10.0, x[5] / LEAN_SIGMA, x[6] / LEAN_SIGMA])
            return np.concatenate([e * np.sqrt(we), f / FACE_SIGMA * np.sqrt(wf) * scale, priors, anchor_residuals(x, az, anchor)])

        sol = least_squares(fun, params, x_scale=[0.05, 0.05, 0.02, 0.02, 3.0, 0.005, 0.005])
        moved = np.abs(sol.x[:2] - params[:2]).max()
        params = sol.x
        if it > 6 and moved < 5e-4:
            break
    J = sol.jac
    dof = max(len(sol.fun) - len(params), 1)
    chi = max(float(sol.fun @ sol.fun) / dof, 1.0)
    cov = np.linalg.pinv(J.T @ J) * chi
    re, metres = edge_residuals(params, az, edges)
    faces = seen_faces(params, az, cams)
    rf = face_residuals(params, az, use, faces) if len(use) else np.zeros(0)
    near = np.abs(rf) < 0.04
    return dict(params=params, cov=cov, edge_rms_cm=float(100 * np.sqrt(np.mean(metres ** 2))), chi=chi, faces=faces,
                face_points=int(near.sum()), face_rms_cm=float(100 * np.sqrt(np.mean(rf[near] ** 2))) if near.any() else None)


def octagon_fit(posts, free_centre):
    """posts: list of (index k, xy, 2x2 covariance). Corner k of a regular octagon at bearing az0 + 45 k from its centre."""
    W = [np.linalg.cholesky(np.linalg.inv(cov + np.eye(2) * FIT_SIGMA_FLOOR ** 2)).T for _, _, cov in posts]

    def predict(x, k):
        c = x[2:4] if free_centre else np.zeros(2)
        return c + x[0] * frame_of(x[1] + 45 * k)[0]

    def fun(x):
        return np.concatenate([w @ (xy - predict(x, k)) for w, (k, xy, _) in zip(W, posts)])

    x0 = [4.3, 42.9] + ([0.0, 0.0] if free_centre else [])
    sol = least_squares(fun, x0, x_scale=[0.1, 2.0] + ([0.1, 0.1] if free_centre else []))
    dof = len(sol.fun) - len(sol.x)
    chi = float(sol.fun @ sol.fun) / max(dof, 1)
    cov = np.linalg.pinv(sol.jac.T @ sol.jac) * max(chi, 1.0)
    res = {}
    for k, xy, _ in posts:
        d = xy - predict(sol.x, k)
        out, right = frame_of(sol.x[1] + 45 * k)
        res[f"c{k}"] = dict(radial_cm=float(100 * d @ out), tangential_cm=float(100 * d @ right), cm=float(100 * np.linalg.norm(d)))
    return dict(corner_r=float(sol.x[0]), az0=float(sol.x[1] % 360), centre=[float(v) for v in (sol.x[2:4] if free_centre else (0, 0))],
                sigma=dict(zip(["corner_r", "az0", "cx", "cy"], [float(v) for v in np.sqrt(np.diag(cov))])),
                chi_per_dof=chi, dof=int(dof), residuals=res)


def draw_line(img, cam, xy_of_z, colour, thick=2, z0=None, z1=None):
    zs = np.linspace(Z_REF - 1.15 if z0 is None else z0, Z_REF + 1.6 if z1 is None else z1, 80)
    X = np.array([np.r_[xy_of_z(z), z] for z in zs])
    uv, ok = cam.project(X)
    run = []
    for p, good in zip(uv, ok):
        if good and -200 < p[0] < cam.w + 200 and -200 < p[1] < cam.h + 200:
            run.append(p)
        else:
            if len(run) > 1:
                cv2.polylines(img, [np.array(run, np.int32).reshape(-1, 1, 2)], False, colour, thick, cv2.LINE_AA)
            run = []
    if len(run) > 1:
        cv2.polylines(img, [np.array(run, np.int32).reshape(-1, 1, 2)], False, colour, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lean-sigma", type=float, help="the prior on a post's lean, m per m (0.08 frees it, to quote a lean as measured)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.picks).read_text())
    global Z_REF, LEAN_SIGMA
    Z_REF = float(cfg.get("z_ref", Z_REF))
    LEAN_SIGMA = a.lean_sigma if a.lean_sigma is not None else float(cfg.get("lean_sigma", LEAN_SIGMA))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if "workspace" in cfg:
        from fit import cams_world
        rows = {}
        for c in cams_world(cfg["workspace"], cfg["world"]):
            fx, fy, cx_, cy_ = c["K"]
            rows[int(c["name"][1:7])] = dict(name=c["name"], rvec=cv2.Rodrigues(c["R"])[0].ravel().tolist(), tvec=(-c["R"] @ c["C"]).tolist(),
                                             K=[[fx, 0, cx_], [0, fy, cy_], [0, 0, 1]], distCoeffs=[0, 0, 0, 0, 0], width=c["w"])
    else:
        rows = {r["frame"]: r for r in json.loads(Path(cfg["cameras"]).read_text())["frames"]}
    d = read_ply(cfg["points"])
    P = np.stack([d["x"], d["y"], d["z"]], 1).astype(float)[d["confidence"] >= 0.3]
    cams = {}

    def cam_of(f):
        if f not in cams:
            cams[f] = Cam(rows[f], cv2.imread(f"{cfg['frames']}/{rows[f]['name']}"))
        return cams[f]

    results, posts, tiles = {}, [], []
    model_r, side0 = cfg["model_corner_r"], cfg["model_side"]
    for name, post in cfg["posts"].items():
        k, az = int(name[1:]), post["az"]
        guess = np.array(post["xy0"], float) if "xy0" in post else post["r0"] * frame_of(az)[0]
        edges, report = [], []
        for f, polys in post["views"].items():
            cam = cam_of(int(f))
            gray = cv2.cvtColor(cam.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray = cv2.GaussianBlur(gray, (0, 0), 0.8)
            refined = [refine(gray, p) for p in polys]
            for poly, (ends, rms, share) in zip(polys, refined):
                edges.append(dict(frame=int(f), cam=cam, rays=cam.rays(ends), ends=ends, rough=np.array(poly, float), rms_px=rms,
                                  share=share, sigma_px=post.get("sigma_px", {}).get(f, PX_SIGMA)))
        size0 = post.get("size0", [side0, side0])
        p0 = np.array([guess[0], guess[1], size0[0], size0[1], post.get("turn0", 0.0), 0.0, 0.0])
        z0, z1 = post.get("z", [Z_REF - 0.9, Z_REF + 0.8])
        near = P[(np.linalg.norm(P[:, :2] - guess, axis=1) < 0.45) & (P[:, 2] > z0) & (P[:, 2] < z1)]
        if len(near) > 4000:
            near = near[np.random.default_rng(k).choice(len(near), 4000, replace=False)]
        anchor = None
        if "mount" in post:
            m = post["mount"]
            obs = [(cam_of(int(f)), blob(cam_of(int(f)).image, uv[0], uv[1], m["kind"])) for f, uv in m["views"].items()]
            X, cov_x, px = triangulate(obs)
            anchor = dict(m, xyz=[float(v) for v in X], sigma_cm=[round(float(100 * v), 1) for v in np.sqrt(np.diag(cov_x))],
                          reprojection_px=[round(float(v), 1) for v in px], pixels=[o[1].round(1).tolist() for o in obs])
        for round_ in range(3):                     # corners are re-assigned as the post settles
            for f in {e["frame"] for e in edges}:
                es = [e for e in edges if e["frame"] == f]
                named = post.get("corners", {}).get(str(f))
                if named:
                    if len(named) != len(es):
                        raise ValueError(f"{name} f{f}: {len(named)} corner names for {len(es)} picked lines")
                    abs_ = [{v: k_ for k_, v in NAMES.items()}[n] for n in named]
                    dist = [image_distance(p0, az, ab, es[0]["cam"], e["ends"]) for ab, e in zip(abs_, es)]
                else:
                    abs_, dist = assign(p0, az, es[0]["cam"], [e["ends"] for e in es])
                for e, ab, dd in zip(es, abs_, dist):
                    e["ab"], e["px_off"] = ab, dd
            fit = fit_post(az, p0, edges, near, side0, anchor)
            p0 = fit["params"]
        cx, cy, width, depth, turn, lx, ly = fit["params"]
        _, metres = edge_residuals(fit["params"], az, edges)
        for i, e in enumerate(edges):
            report.append(dict(frame=e["frame"], corner=NAMES[e["ab"]], edge_fit_px=round(e["rms_px"], 2), edge_support=round(e["share"], 2),
                               residual_cm=[round(float(100 * v), 1) for v in metres[2 * i:2 * i + 2]]))
        cov = fit["cov"][:2, :2]
        r = float(np.hypot(cx, cy))
        bearing = float(np.degrees(np.arctan2(cx, cy)) % 360)
        model_xy = model_r * frame_of(az)[0]
        delta = np.array([cx, cy]) - model_xy
        o, t = frame_of(az)
        results[name] = dict(where=post["side"], centre=[round(float(cx), 3), round(float(cy), 3)], at_z=Z_REF,
                             sigma_cm=[round(float(100 * v), 1) for v in np.sqrt(np.diag(cov))],
                             radius_from_axis=round(r, 3), bearing=round(bearing, 2), width=round(float(width), 3), depth=round(float(depth), 3),
                             size_sigma_cm=[round(float(100 * v), 1) for v in np.sqrt(np.diag(fit["cov"]))[2:4]],
                             turn_deg=round(float(turn), 1), lean_cm_per_m=[round(float(100 * lx), 2), round(float(100 * ly), 2)],
                             lean_in_cm_per_m=[round(float(-100 * frame_of(az)[0] @ [lx, ly]), 2),
                                               round(float(100 * np.sqrt(frame_of(az)[0] @ fit["cov"][5:7, 5:7] @ frame_of(az)[0])), 2)],
                             inner_face_radius=round(r - float(depth) / 2, 3),
                             from_model_cm=dict(radial=round(float(100 * delta @ o), 1), tangential=round(float(100 * delta @ t), 1),
                                                distance=round(float(100 * np.linalg.norm(delta)), 1)),
                             edge_rms_cm=round(fit["edge_rms_cm"], 1), faces=fit["faces"], face_points=fit["face_points"],
                             face_rms_cm=None if fit["face_rms_cm"] is None else round(fit["face_rms_cm"], 1), edges=report)
        if anchor:
            results[name]["mount"] = dict(kind=anchor["kind"], xyz=[round(v, 3) for v in anchor["xyz"]], sigma_cm=anchor["sigma_cm"], face=anchor["face"],
                                          views=len(anchor["views"]), reprojection_px=anchor["reprojection_px"], pixels=anchor["pixels"],
                                          off_residual_sigma=[round(float(v), 2) for v in anchor_residuals(fit["params"], az, anchor)])
        posts.append((k, np.array([cx, cy]), cov))
        # picture: the view of this post with the most picked edges (then the largest)
        best = max(post["views"], key=lambda f: (len(post["views"][f]), sum(np.linalg.norm(e["ends"][1] - e["ends"][0]) for e in edges if e["frame"] == int(f))))
        cam = cam_of(int(best))
        img = cam.image.copy()
        for ab in CORNERS:
            if visible(fit["params"], az, ab, cam):
                draw_line(img, cam, lambda z: corner(fit["params"], az, *ab, z), BLUE, 3)
                model_p = np.array([model_xy[0], model_xy[1], side0, side0, 0, 0, 0])
                draw_line(img, cam, lambda z: corner(model_p, az, *ab, z), ORANGE, 2)
        for e in edges:
            if e["frame"] == int(best):
                cv2.line(img, tuple(e["ends"][0].astype(int)), tuple(e["ends"][1].astype(int)), WHITE, 1, cv2.LINE_AA)
        label = f"{name} f{best}: {results[name]['from_model_cm']['distance']:.0f} cm from ours ({r:.2f} m from the axis, ours {model_r:.2f})"
        cv2.rectangle(img, (0, 0), (1500, 66), (0, 0, 0), -1)
        cv2.putText(img, label, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, WHITE, 2, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA))
    free = octagon_fit(posts, True)
    held = octagon_fit(posts, False)
    summary = dict(picks=a.picks, posts=results, octagon_centre_free=free, octagon_centre_on_axis=held,
                   model=dict(corner_r=model_r, az0=42.9, centre=[0, 0], side=side0))
    (out / "posts.json").write_text(json.dumps(summary, indent=1) + "\n")
    while len(tiles) % 2:
        tiles.append(np.zeros((540, 960, 3), np.uint8))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 2], 1) for i in range(0, len(tiles), 2)], 0)
    bar = np.zeros((44, sheet.shape[1], 3), np.uint8)
    cv2.putText(bar, "blue: the post as measured from the frames   orange: our model's post   white: the picked edge", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "posts.png"), np.concatenate([bar, sheet], 0))
    for n, r_ in results.items():
        print(f"{n}: centre {r_['centre']} +-{r_['sigma_cm']} cm, r {r_['radius_from_axis']} bearing {r_['bearing']}, width {r_['width']} depth {r_['depth']} (+-{r_['size_sigma_cm']} cm), turn {r_['turn_deg']}, "
              f"lean {r_['lean_cm_per_m']} cm/m (inward {r_['lean_in_cm_per_m'][0]:+.1f} +-{r_['lean_in_cm_per_m'][1]:.1f}), from ours {r_['from_model_cm']['distance']} cm (radial {r_['from_model_cm']['radial']}, tang {r_['from_model_cm']['tangential']}), "
              f"edges rms {r_['edge_rms_cm']} cm, faces {'+'.join(r_['faces'])} {r_['face_points']} pts rms {r_['face_rms_cm']} cm")
        if "mount" in r_:
            m = r_["mount"]
            print(f"     {m['kind']} thing at {m['xyz']} +-{m['sigma_cm']} cm from {m['views']} views (reprojection {m['reprojection_px']} px), "
                  f"on the {m['face']} face, misfit {m['off_residual_sigma']} sigma")
        for e in r_["edges"]:
            print(f"     f{e['frame']} {e['corner']:<12} line fit {e['edge_fit_px']} px, support {e['edge_support']:.2f}, off the plane {e['residual_cm']} cm")
    for label, o in (("centre free", free), ("centre on the axis", held)):
        print(f"octagon, {label}: corner r {o['corner_r']:.3f} (apothem {o['corner_r'] * np.cos(np.pi / 8):.3f}), c0 bearing {o['az0']:.2f}, centre "
              f"({o['centre'][0]:+.3f}, {o['centre'][1]:+.3f}), sigma {({k: round(v, 3) for k, v in o['sigma'].items()})}, chi2/dof {o['chi_per_dof']:.1f}")
        print("    " + "; ".join(f"{k}: {v['cm']:.1f} cm (radial {v['radial_cm']:+.1f}, tang {v['tangential_cm']:+.1f})" for k, v in o["residuals"].items()))


if __name__ == "__main__":
    main()
