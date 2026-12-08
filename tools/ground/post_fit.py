"""Where are the base octagon's corner posts in the frames? For each of our 8 corner posts (part:base, the 0.34 m squares
from octagon(base_cr, rot)) and every reliable frame of the clip that sees it whole at mid-height within --max-dist m, the
frame's vertical edges are searched in a band of rows at the post's mid-height (z 1.0-2.0) within +-search px of where our
post's left and right silhouette edges project; the strongest vertical-edge column there (|Sobel x| summed down the band,
with the right sign of brightness step not assumed) is taken as the silhouette edge if it stands out (peak / median >= --prom).
Each edge is a plan ray from the camera that the post is tangent to, on the known side. Each post's centre is then fitted to
all its tangents (our square's size and orientation kept), robustly (RANSAC on centre over pairs, then least squares on the
inliers within --tol m). Finally ONE rigid plan motion (rotation about the octagon axis at the origin, plus a shift) is
fitted to the posts' measured-minus-ours, with each post's residual. Writes <out>.json and an edge sheet <out>-edges.jpg.
usage: post_fit.py <model.npz> <out-stem> [--frames a-b:step] [--max-dist 4.5] [--search 300] [--prom 2.5] [--tol 0.04]"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0, str(Path(__file__).parent))
import cams as C

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--frames", default="0-1876:2"); ap.add_argument("--max-dist", type=float, default=4.5)
ap.add_argument("--search", type=int, default=300); ap.add_argument("--prom", type=float, default=2.5)
ap.add_argument("--tol", type=float, default=0.04)
a = ap.parse_args()
M = np.load(a.model)
T = M["part:base"].reshape(-1, 3, 3)
tall = (T[:, :, 2].max(1) > 6.5) & (T[:, :, 2].min(1) < 0.6)
V = T[tall].reshape(-1, 3)
# the 8 posts: cluster tall-triangle vertices at the floor by azimuth
fl = V[V[:, 2] < 0.55][:, :2]
az = np.degrees(np.arctan2(fl[:, 0], fl[:, 1])) % 360
posts = []
for k in range(8):
    m = np.abs(((az - (k * 45 + 2)) + 180) % 360 - 180) < 15
    if m.sum() < 4:
        continue
    P = np.unique(fl[m].round(4), axis=0)
    c = P.mean(0)
    # the 4 outermost corners of the square (largest distance from its centre)
    d = np.hypot(*(P - c).T)
    sq = P[np.argsort(-d)[:4]]
    ang = np.arctan2(sq[:, 1] - c[1], sq[:, 0] - c[0]); sq = sq[np.argsort(ang)]
    posts.append(dict(k=k, centre=c, square=sq - c))
print("posts:", [(p["k"], p["centre"].round(3).tolist()) for p in posts])
rows = C.load()
frames = []
for spec in a.frames.split(","):
    r, _, st = spec.partition(":"); lo, _, hi = r.partition("-")
    frames += list(range(int(lo), int(hi or lo) + 1, int(st or 1)))
obs = {p["k"]: [] for p in posts}
tiles = []
for f in frames:
    if f not in rows or not rows[f].get("reliable") or not (C.FR / f"f{f:06d}.jpg").exists():
        continue
    cam = C.Cam(rows[f])
    img = None
    for p in posts:
        dist = np.hypot(*(p["centre"] - cam.C[:2]))
        if dist > a.max_dist or dist < 0.6:
            continue
        E = np.vstack([np.linspace(p["square"][i], p["square"][(i + 1) % 4], 12) for i in range(4)]) + p["centre"]
        P3 = np.vstack([np.c_[E, np.full(len(E), z)] for z in (1.0, 1.5, 2.0)])
        uv, d = cam.project(P3)
        if (d < 0.3).any():
            continue
        u0, u1 = uv[:, 0].min(), uv[:, 0].max(); v0, v1 = uv[:, 1].min(), uv[:, 1].max()
        if u0 < a.search + 5 or u1 > 3840 - a.search - 5 or v0 < 0 or v1 > 2160:
            continue
        if img is None:
            img = cv2.imread(str(C.FR / f"f{f:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            sob = np.abs(cv2.Sobel(cv2.GaussianBlur(img, (5, 5), 0).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3))
        rr = slice(int(v0), int(v1) + 1)
        prof = sob[rr].sum(0)
        found = []
        wmid = 0.4 * (u1 - u0)
        for side, upred in (("L", u0), ("R", u1)):
            # never reach past the post's middle, where the opposite edge is
            lo_, hi_ = (int(upred - a.search), int(upred + wmid)) if side == "L" else (int(upred - wmid), int(upred + a.search))
            seg = prof[lo_:hi_]
            i = int(np.argmax(seg)); pk = seg[i]; med = np.median(seg) + 1e-6
            if pk / med < a.prom:
                continue
            u = lo_ + i
            ray = cam.ray([u, (v0 + v1) / 2])[0]
            dh = ray[:2] / np.linalg.norm(ray[:2])
            obs[p["k"]].append(dict(f=f, side=side, C=cam.C[:2].tolist(), d=dh.tolist(), u=u, upred=float(upred), prom=float(pk / med)))
            found.append((u, upred))
print({k: len(v) for k, v in obs.items()})


def support(sq, n):
    return np.max(sq @ n)


def fit_centre(p, ob):
    """Square tangent to every ray: for each ray, the post lies on the side opposite the ray's 'outside' normal."""
    rows_ = []
    for o in ob:
        Cc, dh = np.array(o["C"]), np.array(o["d"])
        n = np.array([dh[1], -dh[0]])  # the ray's right-hand normal in plan (image right = plan right, seen from above)
        if o["side"] == "L":
            n = -n  # a left edge has the post on its right: its outward normal (away from the post) is the left normal
        # constraint: max over square of n.(c + s - C) == 0  ->  n.c = n.C - support(sq, n)
        rows_.append((n, n @ Cc - support(p["square"], n)))
    N = np.array([r[0] for r in rows_]); b = np.array([r[1] for r in rows_])
    best = None
    rng = np.random.default_rng(0)
    for _ in range(min(400, len(N) * len(N))):
        i, j = rng.choice(len(N), 2, replace=False)
        A = N[[i, j]]
        if abs(np.linalg.det(A)) < 0.25:
            continue
        c = np.linalg.solve(A, b[[i, j]])
        res = np.abs(N @ c - b); k = (res < a.tol).sum()
        if best is None or k > best[0]:
            best = (k, c)
    if best is None:
        return None
    inl = np.abs(N @ best[1] - b) < a.tol
    c = np.linalg.lstsq(N[inl], b[inl], rcond=None)[0]
    # conditioning: spread of constraint normals among inliers
    ang = np.degrees(np.arctan2(N[inl][:, 1], N[inl][:, 0]))
    return dict(centre=c, n=int(inl.sum()), of=len(N), rms_cm=float(np.sqrt(np.mean((N[inl] @ c - b[inl]) ** 2)) * 100),
                normal_spread_deg=float(np.ptp(np.unwrap(np.radians(ang)) * 180 / np.pi)) if inl.sum() > 1 else 0.0,
                frames=sorted({ob[i]["f"] for i in np.where(inl)[0]}))


out = dict(posts=[])
for p in posts:
    ob = obs[p["k"]]
    r = fit_centre(p, ob) if len(ob) >= 4 else None
    row = dict(k=p["k"], ours=p["centre"].round(4).tolist(), observations=len(ob))
    if r:
        dlt = r["centre"] - p["centre"]
        row.update(his=r["centre"].round(4).tolist(), delta_cm=(dlt * 100).round(1).tolist(), n=r["n"], of=r["of"], rms_cm=round(r["rms_cm"], 2),
                   normal_spread_deg=round(r["normal_spread_deg"], 1), frames=r["frames"][:40],
                   ours_az=round(float(np.degrees(np.arctan2(*p["centre"])) % 360), 2), his_az=round(float(np.degrees(np.arctan2(*r["centre"])) % 360), 2),
                   ours_r=round(float(np.hypot(*p["centre"])), 3), his_r=round(float(np.hypot(*r["centre"])), 3))
    out["posts"].append(row)
    print(row)
good = [r for r in out["posts"] if "his" in r and r["n"] >= 6 and r["normal_spread_deg"] >= 25]
if len(good) >= 2:
    A = np.array([r["ours"] for r in good]); B = np.array([r["his"] for r in good])
    # rigid 2D fit about the origin (rotation th, shift t): B ~ R(th) A + t
    best = None
    for th in np.radians(np.arange(-6, 6.001, 0.05)):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        t = (B - A @ R.T).mean(0)
        e = np.hypot(*(B - A @ R.T - t).T)
        if best is None or e.mean() < best[0]:
            best = (e.mean(), th, t, e)
    _, th, t, e = best
    Rr = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    # rotation-only fit (no shift)
    best0 = min(((np.hypot(*(B - A @ np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]).T).T).mean(), q)
                 for q in np.radians(np.arange(-6, 6.001, 0.05))))
    e0 = np.hypot(*(B - A @ np.array([[np.cos(best0[1]), -np.sin(best0[1])], [np.sin(best0[1]), np.cos(best0[1])]]).T).T)
    out["fit"] = dict(posts_used=[r["k"] for r in good],
                      rigid=dict(rotation_deg_ccw=round(float(np.degrees(th)), 2), compass_turn_deg_cw=round(float(-np.degrees(th)), 2),
                                 shift_cm=(t * 100).round(1).tolist(), residual_cm={r["k"]: round(float(x) * 100, 1) for r, x in zip(good, e)}),
                      rotation_only=dict(rotation_deg_ccw=round(float(np.degrees(best0[1])), 2), compass_turn_deg_cw=round(float(-np.degrees(best0[1])), 2),
                                         residual_cm={r["k"]: round(float(x) * 100, 1) for r, x in zip(good, e0)}),
                      no_change_residual_cm={r["k"]: round(float(np.hypot(*(np.array(r["his"]) - np.array(r["ours"])))) * 100, 1) for r in good})
    print(json.dumps(out["fit"]))
out["observations"] = {str(k): v for k, v in obs.items()}
json.dump(out, open(a.out + ".json", "w"), indent=1)
